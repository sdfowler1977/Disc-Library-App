use super::{
    ingest::{self, Clock, Kind, Marker, Sequence, Track},
    *,
};
use crate::{
    container_recording::{ContainerMediaSink, ExtraAudioTrackConfig, RecordingAudioCodec},
    media_pipeline::{
        aac_lc, ac3, analysis, audio_sync, color, ffv1, h264, mkv, mp2, mp4, mpeg2, prores, ps,
        source,
    },
};
use std::{
    fs::{File, OpenOptions},
    io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
};

static AUDIO_SPOOL_SEQ: AtomicU64 = AtomicU64::new(1);

/// Temporary disk-backed little-endian `f32` PCM stream file.
/// Used for non-seekable or variable-packet audio tracks so arbitrarily long
/// sources never accumulate decoded PCM in RAM.
struct TempPcmSpool {
    path: PathBuf,
    channels: usize,
    total_frames: usize,
}

impl Drop for TempPcmSpool {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

struct PcmSpoolWriter {
    path: PathBuf,
    writer: BufWriter<File>,
    channels: usize,
    samples_written: usize,
}

impl PcmSpoolWriter {
    fn create(channels: usize) -> R<Self> {
        if channels == 0 {
            return Err("Audio track has zero channels".into());
        }
        let seq = AUDIO_SPOOL_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "disc-conv-audio-{}-{seq}.f32pcm",
            std::process::id()
        ));
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
            .map_err(|e| format!("Create audio stream spool {}: {e}", path.display()))?;
        Ok(Self {
            path,
            writer: BufWriter::with_capacity(64 * 1024, file),
            channels,
            samples_written: 0,
        })
    }

    fn write_samples(&mut self, samples: &[f32]) -> R<()> {
        for &s in samples {
            self.writer
                .write_all(&s.to_le_bytes())
                .map_err(|e| e.to_string())?;
        }
        self.samples_written += samples.len();
        Ok(())
    }

    fn finish(mut self) -> R<Arc<TempPcmSpool>> {
        self.writer.flush().map_err(|e| e.to_string())?;
        if self.samples_written % self.channels != 0 {
            let _ = fs::remove_file(&self.path);
            return Err("Incomplete audio frame alignment in stream".into());
        }
        let total_frames = self.samples_written / self.channels;
        Ok(Arc::new(TempPcmSpool {
            path: self.path,
            channels: self.channels,
            total_frames,
        }))
    }
}

#[derive(Clone)]
enum AudioBacking {
    MetadataOnly,
    Mp4Direct {
        path: PathBuf,
        track: mp4::Mp4Track,
        skip_frames: usize,
    },
    Spool {
        spool: Arc<TempPcmSpool>,
        skip_frames: usize,
    },
}

#[derive(Clone)]
struct AudioTrackStream {
    sample_rate: u32,
    channels: usize,
    total_frames: usize,
    language: [u8; 3],
    name: String,
    backing: AudioBacking,
}

impl AudioTrackStream {
    fn open_cursor(&self) -> R<AudioCursor> {
        match &self.backing {
            AudioBacking::MetadataOnly => Err("Audio stream unavailable in metadata-only export".into()),
            AudioBacking::Spool { spool, skip_frames } => {
                let file = File::open(&spool.path).map_err(|e| e.to_string())?;
                Ok(AudioCursor {
                    channels: self.channels,
                    total_frames: self.total_frames,
                    window: Vec::new(),
                    window_start: 0,
                    decoded_raw_frames: 0,
                    skip_frames: *skip_frames,
                    kind: CursorKind::Spool {
                        file,
                        raw_pos: *skip_frames,
                    },
                })
            }
            AudioBacking::Mp4Direct {
                path,
                track,
                skip_frames,
            } => {
                let file = File::open(path).map_err(|e| e.to_string())?;
                let kind = if track.codec == "mp4a" {
                    let dec = aac_lc::AacLcStreamDecoder::new(self.channels, self.sample_rate)?;
                    CursorKind::Mp4Aac {
                        file,
                        track: track.clone(),
                        next_sample: 0,
                        decoder: dec,
                    }
                } else if track.is_ac3 {
                    CursorKind::Mp4Ac3 {
                        file,
                        track: track.clone(),
                        next_sample: 0,
                        decoder: ac3::Ac3StreamDecoder::new(),
                    }
                } else {
                    let bps = pcm_bytes_per_sample(&track.codec)?;
                    let frame_bytes = bps * self.channels;
                    let one_frame_per_sample = !track.sizes.is_empty()
                        && track.sizes.iter().all(|&s| s as usize == frame_bytes);
                    CursorKind::Mp4Pcm {
                        file,
                        track: track.clone(),
                        next_sample: 0,
                        bps,
                        one_frame_per_sample,
                        remainder: Vec::new(),
                    }
                };
                Ok(AudioCursor {
                    channels: self.channels,
                    total_frames: self.total_frames,
                    window: Vec::new(),
                    window_start: 0,
                    decoded_raw_frames: 0,
                    skip_frames: *skip_frames,
                    kind,
                })
            }
        }
    }
}

enum CursorKind {
    Spool {
        file: File,
        raw_pos: usize,
    },
    Mp4Pcm {
        file: File,
        track: mp4::Mp4Track,
        next_sample: usize,
        bps: usize,
        one_frame_per_sample: bool,
        remainder: Vec<u8>,
    },
    Mp4Aac {
        file: File,
        track: mp4::Mp4Track,
        next_sample: usize,
        decoder: aac_lc::AacLcStreamDecoder,
    },
    Mp4Ac3 {
        file: File,
        track: mp4::Mp4Track,
        next_sample: usize,
        decoder: ac3::Ac3StreamDecoder,
    },
}

/// Bounded sliding-window reader over a single source audio track.
/// Advances monotonically on demand using O(1) memory (~64 KiB per track).
struct AudioCursor {
    channels: usize,
    total_frames: usize,
    window: Vec<f32>,
    window_start: usize,
    decoded_raw_frames: usize,
    skip_frames: usize,
    kind: CursorKind,
}

impl AudioCursor {
    fn buffered_frames(&self) -> usize {
        self.window.len() / self.channels
    }

    fn discard_before(&mut self, keep_from: usize) {
        if keep_from > self.window_start {
            let drop_frames = (keep_from - self.window_start).min(self.buffered_frames());
            if drop_frames > 0 {
                self.window.drain(..drop_frames * self.channels);
                self.window_start += drop_frames;
            }
        }
    }

    fn append_raw_frames(&mut self, chunk: &[f32]) {
        let frames = chunk.len() / self.channels;
        if frames == 0 {
            return;
        }
        let chunk_start = self.decoded_raw_frames;
        let chunk_end = chunk_start + frames;
        self.decoded_raw_frames = chunk_end;
        if chunk_end <= self.skip_frames {
            return;
        }
        let start_in_chunk = self.skip_frames.saturating_sub(chunk_start);
        self.window
            .extend_from_slice(&chunk[start_in_chunk * self.channels..frames * self.channels]);
    }

    fn decode_next_chunk(&mut self, target_frame: usize) -> R<bool> {
        match &mut self.kind {
            CursorKind::Spool { file, raw_pos } => {
                let desired_raw = self.skip_frames + target_frame;
                if desired_raw > *raw_pos {
                    *raw_pos = desired_raw;
                    self.window.clear();
                    self.window_start = target_frame;
                }
                let avail_total = self.skip_frames + self.total_frames;
                if *raw_pos >= avail_total {
                    return Ok(false);
                }
                let to_read = (avail_total - *raw_pos).min(4096);
                let byte_off = (*raw_pos as u64) * (self.channels as u64) * 4;
                file.seek(SeekFrom::Start(byte_off))
                    .map_err(|e| e.to_string())?;
                let mut raw = vec![0u8; to_read * self.channels * 4];
                file.read_exact(&mut raw).map_err(|e| e.to_string())?;
                self.window.reserve(to_read * self.channels);
                for b in raw.chunks_exact(4) {
                    self.window
                        .push(f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
                }
                *raw_pos += to_read;
                Ok(true)
            }
            CursorKind::Mp4Pcm {
                file,
                track,
                next_sample,
                bps,
                one_frame_per_sample,
                remainder,
            } => {
                if *one_frame_per_sample {
                    let desired_raw = self.skip_frames + target_frame;
                    if desired_raw > *next_sample {
                        *next_sample = desired_raw;
                        self.decoded_raw_frames = desired_raw;
                        self.window.clear();
                        self.window_start = target_frame;
                        remainder.clear();
                    }
                }
                if *next_sample >= track.sizes.len() {
                    return Ok(false);
                }
                let end_sample = if *one_frame_per_sample {
                    (*next_sample + 4096).min(track.sizes.len())
                } else {
                    *next_sample + 1
                };
                let mut bytes = std::mem::take(remainder);
                let slice = mp4::read_sample_range(file, track, *next_sample..end_sample)?;
                *next_sample = end_sample;
                bytes.extend_from_slice(&slice);
                let frame_bytes = *bps * self.channels;
                let usable = (bytes.len() / frame_bytes) * frame_bytes;
                let mut decoded = Vec::with_capacity((usable / *bps).max(1));
                decode_pcm_bytes(
                    &track.codec,
                    track.pcm_little_endian,
                    &bytes[..usable],
                    &mut decoded,
                )?;
                if usable < bytes.len() {
                    *remainder = bytes[usable..].to_vec();
                }
                self.append_raw_frames(&decoded);
                Ok(true)
            }
            CursorKind::Mp4Aac {
                file,
                track,
                next_sample,
                decoder,
            } => {
                if *next_sample >= track.sizes.len() {
                    return Ok(false);
                }
                let pkt = mp4::read_sample(file, track, *next_sample)?;
                *next_sample += 1;
                let mut decoded = Vec::with_capacity(1024 * self.channels);
                decoder.decode_frame(&pkt, &mut decoded)?;
                self.append_raw_frames(&decoded);
                Ok(true)
            }
            CursorKind::Mp4Ac3 {
                file,
                track,
                next_sample,
                decoder,
            } => {
                if *next_sample >= track.sizes.len() {
                    return Ok(false);
                }
                let pkt = mp4::read_sample(file, track, *next_sample)?;
                *next_sample += 1;
                let mut decoded = Vec::with_capacity(1536 * self.channels);
                decoder.decode_chunk(&pkt, &mut decoded)?;
                self.append_raw_frames(&decoded);
                Ok(true)
            }
        }
    }

    fn ensure_pair(&mut self, at: usize, next: usize) -> R<()> {
        if at > self.window_start + 4096 {
            self.discard_before(at);
        }
        while self.window_start + self.buffered_frames() <= next {
            if !self.decode_next_chunk(at)? {
                break;
            }
            if at > self.window_start + 4096 {
                self.discard_before(at);
            }
        }
        Ok(())
    }

    fn sample(&self, frame: usize, channel_1based: usize) -> f32 {
        if frame < self.window_start {
            return 0.0;
        }
        let rel = frame - self.window_start;
        self.window
            .get(rel * self.channels + channel_1based - 1)
            .copied()
            .unwrap_or(0.0)
    }
}

fn pcm_bytes_per_sample(codec: &str) -> R<usize> {
    match codec {
        "sowt" | "twos" | "lpcm" => Ok(2),
        "in24" => Ok(3),
        "in32" | "fl32" => Ok(4),
        other => Err(format!("Unsupported PCM codec {other}")),
    }
}

fn decode_pcm_bytes(
    codec: &str,
    little_endian: bool,
    raw: &[u8],
    out: &mut Vec<f32>,
) -> R<()> {
    match codec {
        "sowt" => {
            for c in raw.chunks_exact(2) {
                out.push(f32::from(i16::from_le_bytes([c[0], c[1]])) / 32768.0);
            }
        }
        "twos" | "lpcm" => {
            for c in raw.chunks_exact(2) {
                let v = if little_endian {
                    i16::from_le_bytes([c[0], c[1]])
                } else {
                    i16::from_be_bytes([c[0], c[1]])
                };
                out.push(f32::from(v) / 32768.0);
            }
        }
        "in24" => {
            for c in raw.chunks_exact(3) {
                let v = if little_endian {
                    i32::from_le_bytes([0, c[0], c[1], c[2]]) >> 8
                } else {
                    i32::from_be_bytes([c[0], c[1], c[2], 0]) >> 8
                };
                out.push((f64::from(v) / 8_388_608.0) as f32);
            }
        }
        "in32" => {
            for c in raw.chunks_exact(4) {
                let v = if little_endian {
                    i32::from_le_bytes([c[0], c[1], c[2], c[3]])
                } else {
                    i32::from_be_bytes([c[0], c[1], c[2], c[3]])
                };
                out.push(v as f32 / 2_147_483_648.0);
            }
        }
        "fl32" => {
            for c in raw.chunks_exact(4) {
                let v = if little_endian {
                    f32::from_le_bytes([c[0], c[1], c[2], c[3]])
                } else {
                    f32::from_be_bytes([c[0], c[1], c[2], c[3]])
                };
                out.push(if v.is_finite() { v } else { 0.0 });
            }
        }
        other => return Err(format!("Unsupported PCM codec {other}")),
    }
    Ok(())
}

fn open_mp4_audio_stream(
    path: &Path,
    file: &mut File,
    track: &mp4::Mp4Track,
    export: bool,
) -> R<AudioTrackStream> {
    let name = track.name.clone();
    let language = track.language;
    if export {
        let rate = track.sample_rate.max(1);
        let total_frames = if track.duration_ticks > 0 && track.timescale > 0 {
            ((u128::from(track.duration_ticks) * u128::from(rate)) / u128::from(track.timescale))
                as usize
        } else if track.codec == "mp4a" {
            track.sizes.len().saturating_mul(1024)
        } else if track.is_ac3 {
            track.sizes.len().saturating_mul(1536)
        } else if let Ok(bps) = pcm_bytes_per_sample(&track.codec) {
            let fb = (bps * usize::from(track.channels.max(1))) as u64;
            let bytes: u64 = track.sizes.iter().map(|&s| u64::from(s)).sum();
            (bytes / fb.max(1)) as usize
        } else {
            0
        };
        return Ok(AudioTrackStream {
            sample_rate: rate,
            channels: usize::from(track.channels.max(1)),
            total_frames,
            language,
            name,
            backing: AudioBacking::MetadataOnly,
        });
    }
    if track.sizes.is_empty() {
        return Err("Empty audio track".into());
    }
    let compute_skip = |rate: u32, total: usize| -> R<usize> {
        let skip = (u128::from(track.media_start) * u128::from(rate)
            / u128::from(track.timescale.max(1))) as usize;
        if skip > total {
            return Err("Audio edit starts beyond its media".into());
        }
        Ok(skip)
    };

    if track.codec == "mp4a" {
        let (rate, channels) = aac_lc::validate_aac_lc_config(track.aac_config())?;
        let ch = if channels > 0 {
            usize::from(channels)
        } else {
            usize::from(track.channels.max(1))
        };
        let total_raw = track
            .sizes
            .len()
            .checked_mul(1024)
            .ok_or("AAC track length overflow")?;
        let skip = compute_skip(rate, total_raw)?;
        return Ok(AudioTrackStream {
            sample_rate: rate,
            channels: ch,
            total_frames: total_raw - skip,
            language,
            name,
            backing: AudioBacking::Mp4Direct {
                path: path.to_path_buf(),
                track: track.clone(),
                skip_frames: skip,
            },
        });
    }

    if track.is_ac3 {
        let first = mp4::read_sample(file, track, 0)?;
        let info = ac3::parse_frame_header(&first).ok_or("Invalid AC-3 sample header")?;
        let single_syncframe_per_sample = track
            .sizes
            .iter()
            .all(|&s| s as usize == info.frame_bytes);
        if single_syncframe_per_sample {
            let total_raw = track
                .sizes
                .len()
                .checked_mul(1536)
                .ok_or("AC-3 track length overflow")?;
            let skip = compute_skip(info.sample_rate, total_raw)?;
            return Ok(AudioTrackStream {
                sample_rate: info.sample_rate,
                channels: usize::from(info.channels),
                total_frames: total_raw - skip,
                language,
                name,
                backing: AudioBacking::Mp4Direct {
                    path: path.to_path_buf(),
                    track: track.clone(),
                    skip_frames: skip,
                },
            });
        }
        // Variable multi-syncframe AC-3 samples: stream into a disk-backed spool (O(1) RAM).
        let mut dec = ac3::Ac3StreamDecoder::new();
        let mut writer = PcmSpoolWriter::create(usize::from(info.channels))?;
        let mut buf = Vec::new();
        for i in 0..track.sizes.len() {
            let pkt = mp4::read_sample(file, track, i)?;
            buf.clear();
            dec.decode_chunk(&pkt, &mut buf)?;
            writer.write_samples(&buf)?;
        }
        let spool = writer.finish()?;
        let skip = compute_skip(info.sample_rate, spool.total_frames)?;
        return Ok(AudioTrackStream {
            sample_rate: info.sample_rate,
            channels: spool.channels,
            total_frames: spool.total_frames - skip,
            language,
            name,
            backing: AudioBacking::Spool {
                spool,
                skip_frames: skip,
            },
        });
    }

    if matches!(
        track.codec.as_str(),
        "sowt" | "twos" | "fl32" | "in24" | "in32" | "lpcm"
    ) {
        let bps = pcm_bytes_per_sample(&track.codec)?;
        let ch = usize::from(track.channels.max(1));
        let rate = track.sample_rate.max(1);
        let total_bytes: u64 = track.sizes.iter().map(|&s| u64::from(s)).sum();
        let frame_bytes = (bps * ch) as u64;
        if total_bytes % frame_bytes != 0 {
            return Err("Truncated PCM audio sample in track".into());
        }
        let total_raw = usize::try_from(total_bytes / frame_bytes)
            .map_err(|_| "PCM track length overflow")?;
        let skip = compute_skip(rate, total_raw)?;
        return Ok(AudioTrackStream {
            sample_rate: rate,
            channels: ch,
            total_frames: total_raw - skip,
            language,
            name,
            backing: AudioBacking::Mp4Direct {
                path: path.to_path_buf(),
                track: track.clone(),
                skip_frames: skip,
            },
        });
    }

    if track.codec == "fLaC" {
        let policy = crate::memory_budget::shared_system_policy();
        let mut lease: Option<crate::memory_budget::DispatchLease> = None;
        let mut reserved_bytes = 0u64;
        let mut writer: Option<PcmSpoolWriter> = None;
        let mut rate = track.sample_rate.max(1);
        for i in 0..track.sizes.len() {
            let pkt_bytes = u64::from(track.sizes[i]);
            let frame_est = (4096u64)
                .saturating_mul(u64::from(track.channels.max(1)))
                .saturating_mul((std::mem::size_of::<i64>() + std::mem::size_of::<f32>()) as u64);
            let needed = pkt_bytes.saturating_add(frame_est);
            if needed > reserved_bytes {
                drop(lease);
                lease = Some(crate::memory_budget::reserve_dispatch(
                    &policy, needed, None,
                )?);
                reserved_bytes = needed;
            }
            let pkt = mp4::read_sample(file, track, i)?;
            let decoded =
                disc_library::audio_codecs::flac::decode_flac_packets(&track.avcc_record, &[pkt])?;
            rate = decoded.sample_rate;
            if writer.is_none() {
                writer = Some(PcmSpoolWriter::create(decoded.channels)?);
            }
            writer.as_mut().unwrap().write_samples(&decoded.samples)?;
        }
        drop(lease);
        let spool = writer.ok_or("Empty FLAC track")?.finish()?;
        let skip = compute_skip(rate, spool.total_frames)?;
        return Ok(AudioTrackStream {
            sample_rate: rate,
            channels: spool.channels,
            total_frames: spool.total_frames - skip,
            language,
            name,
            backing: AudioBacking::Spool {
                spool,
                skip_frames: skip,
            },
        });
    }

    if track.codec == "alac" {
        let mut writer: Option<PcmSpoolWriter> = None;
        let mut rate = track.sample_rate.max(1);
        for i in 0..track.sizes.len() {
            let pkt = mp4::read_sample(file, track, i)?;
            let decoded =
                disc_library::audio_codecs::alac::decode_alac_packets(&track.alac_cookie, &[pkt])?;
            rate = decoded.sample_rate;
            if writer.is_none() {
                writer = Some(PcmSpoolWriter::create(decoded.channels)?);
            }
            writer.as_mut().unwrap().write_samples(&decoded.samples)?;
        }
        let spool = writer.ok_or("Empty ALAC track")?.finish()?;
        let skip = compute_skip(rate, spool.total_frames)?;
        return Ok(AudioTrackStream {
            sample_rate: rate,
            channels: spool.channels,
            total_frames: spool.total_frames - skip,
            language,
            name,
            backing: AudioBacking::Spool {
                spool,
                skip_frames: skip,
            },
        });
    }

    if matches!(track.codec.as_str(), ".mp2" | ".mp3") {
        let mut mp2_dec = mp2::Mp2Decoder::new();
        let mut writer: Option<PcmSpoolWriter> = None;
        let mut rate = track.sample_rate.max(1);
        let mut pcm = Vec::new();
        for i in 0..track.sizes.len() {
            let pkt = mp4::read_sample(file, track, i)?;
            pcm.clear();
            let (sr, ch) = if mp2::parse_frame_header(&pkt).is_some() {
                let info = mp2_dec.decode_frame(&pkt, &mut pcm)?;
                (info.sample_rate, usize::from(info.channels))
            } else {
                let tr = disc_library::audio_codecs::mpeg_audio::decode_mpeg_audio(&pkt)?;
                pcm.extend_from_slice(&tr.samples);
                (tr.sample_rate, tr.channels)
            };
            rate = sr;
            if writer.is_none() {
                writer = Some(PcmSpoolWriter::create(ch)?);
            }
            writer.as_mut().unwrap().write_samples(&pcm)?;
        }
        let spool = writer.ok_or("Empty MPEG audio track")?.finish()?;
        let skip = compute_skip(rate, spool.total_frames)?;
        return Ok(AudioTrackStream {
            sample_rate: rate,
            channels: spool.channels,
            total_frames: spool.total_frames - skip,
            language,
            name,
            backing: AudioBacking::Spool {
                spool,
                skip_frames: skip,
            },
        });
    }

    Err(format!("Unsupported MP4 audio codec {}", track.codec))
}

/// Count MPEG-2 picture start codes (`00 00 01 00`) across streaming chunks without buffering video.
#[derive(Default)]
struct PictureStartCounter {
    tail: [u8; 3],
    tail_len: usize,
    count: usize,
}

impl PictureStartCounter {
    fn push(&mut self, data: &[u8]) {
        for &b in data {
            if self.tail_len == 3 && self.tail == [0, 0, 1] && b == 0 {
                self.count += 1;
            }
            if self.tail_len < 3 {
                self.tail[self.tail_len] = b;
                self.tail_len += 1;
            } else {
                self.tail[0] = self.tail[1];
                self.tail[1] = self.tail[2];
                self.tail[2] = b;
            }
        }
    }
}

struct PsAudioCollector {
    id: u8,
    pending: Vec<u8>,
    ac3: ac3::Ac3StreamDecoder,
    mp2: mp2::Mp2Decoder,
    writer: Option<PcmSpoolWriter>,
    sample_rate: u32,
    channels: usize,
}

impl PsAudioCollector {
    fn new(id: u8) -> Self {
        Self {
            id,
            pending: Vec::new(),
            ac3: ac3::Ac3StreamDecoder::new(),
            mp2: mp2::Mp2Decoder::new(),
            writer: None,
            sample_rate: 0,
            channels: 0,
        }
    }

    fn is_mp2(&self) -> bool {
        (0xC0..=0xDF).contains(&self.id)
    }

    fn push(&mut self, data: &[u8]) -> R<()> {
        self.pending.extend_from_slice(data);
        let mut pcm = Vec::new();
        if self.is_mp2() {
            loop {
                let mut pos = 0usize;
                while pos + 4 <= self.pending.len() {
                    if let Some(info) = mp2::parse_frame_header(&self.pending[pos..]) {
                        if pos + info.frame_bytes <= self.pending.len() {
                            pcm.clear();
                            self.mp2
                                .decode_frame(&self.pending[pos..pos + info.frame_bytes], &mut pcm)?;
                            self.sample_rate = info.sample_rate;
                            self.channels = usize::from(info.channels);
                            if self.writer.is_none() {
                                self.writer = Some(PcmSpoolWriter::create(self.channels)?);
                            }
                            self.writer.as_mut().unwrap().write_samples(&pcm)?;
                            self.pending.drain(..pos + info.frame_bytes);
                            pos = 0;
                            continue;
                        }
                        break;
                    }
                    pos += 1;
                }
                if pos > 0 && pos < self.pending.len() {
                    self.pending.drain(..pos);
                }
                break;
            }
        } else {
            loop {
                let mut pos = 0usize;
                let mut progressed = false;
                while pos + 7 <= self.pending.len() {
                    if let Some(info) = ac3::parse_frame_header(&self.pending[pos..]) {
                        if pos + info.frame_bytes <= self.pending.len() {
                            pcm.clear();
                            self.ac3
                                .decode_chunk(&self.pending[pos..pos + info.frame_bytes], &mut pcm)?;
                            let (sr, ch) = match (self.ac3.sample_rate(), self.ac3.channels()) {
                                (Some(sr), Some(ch)) => (sr, ch),
                                _ => return Err("AC-3: no frames to decode".into()),
                            };
                            self.sample_rate = sr;
                            self.channels = ch;
                            if self.writer.is_none() {
                                self.writer = Some(PcmSpoolWriter::create(ch)?);
                            }
                            self.writer.as_mut().unwrap().write_samples(&pcm)?;
                            self.pending.drain(..pos + info.frame_bytes);
                            progressed = true;
                            break;
                        }
                        break;
                    }
                    pos += 1;
                }
                if !progressed {
                    if pos > 0 && pos < self.pending.len() {
                        self.pending.drain(..pos);
                    }
                    break;
                }
            }
        }
        Ok(())
    }

    fn finish(self, path: &Path) -> R<AudioTrackStream> {
        let number = if self.is_mp2() {
            self.id - 0xC0 + 1
        } else {
            self.id - 0x80 + 1
        };
        let spool = self.writer.ok_or("Empty MPEG audio stream")?.finish()?;
        Ok(AudioTrackStream {
            sample_rate: self.sample_rate,
            channels: spool.channels,
            total_frames: spool.total_frames,
            language: crate::footage::dvd_language(path, self.id).unwrap_or(*b"und"),
            name: format!("Sound {number}"),
            backing: AudioBacking::Spool {
                spool,
                skip_frames: 0,
            },
        })
    }
}

struct MkvAudioCollector {
    track: mkv::MkvDemuxTrack,
    writer: Option<PcmSpoolWriter>,
    aac: Option<aac_lc::AacLcStreamDecoder>,
    ac3: ac3::Ac3StreamDecoder,
    mp2: mp2::Mp2Decoder,
    sample_rate: u32,
    channels: usize,
}

impl MkvAudioCollector {
    fn new(track: mkv::MkvDemuxTrack) -> Self {
        let sample_rate = track.sample_rate.max(1);
        let channels = usize::from(track.channels.max(1));
        Self {
            track,
            writer: None,
            aac: None,
            ac3: ac3::Ac3StreamDecoder::new(),
            mp2: mp2::Mp2Decoder::new(),
            sample_rate,
            channels,
        }
    }

    fn push(&mut self, data: &[u8]) -> R<()> {
        let mut pcm = Vec::new();
        match self.track.codec_id.as_str() {
            "A_PCM/INT/LIT" => {
                let codec = match self.track.bit_depth {
                    24 => "in24",
                    32 => "in32",
                    _ => "sowt",
                };
                decode_pcm_bytes(codec, true, data, &mut pcm)?;
            }
            "A_PCM/INT/BIG" => {
                let codec = match self.track.bit_depth {
                    24 => "in24",
                    32 => "in32",
                    _ => "twos",
                };
                decode_pcm_bytes(codec, false, data, &mut pcm)?;
            }
            "A_PCM/FLOAT/IEEE" => {
                decode_pcm_bytes("fl32", true, data, &mut pcm)?;
            }
            "A_AAC" | "A_AAC/MPEG4/LC" | "A_AAC/MPEG2/LC" => {
                if self.aac.is_none() {
                    if !self.track.codec_private.is_empty() {
                        if let Ok((sr, ch)) =
                            aac_lc::validate_aac_lc_config(&self.track.codec_private)
                        {
                            self.sample_rate = sr;
                            self.channels = usize::from(ch.max(1));
                        }
                    }
                    self.aac = Some(aac_lc::AacLcStreamDecoder::new(self.channels, self.sample_rate)?);
                }
                self.aac
                    .as_mut()
                    .unwrap()
                    .decode_frame(data, &mut pcm)?;
            }
            "A_AC3" => {
                self.ac3.decode_chunk(data, &mut pcm)?;
                let (sr, ch) = match (self.ac3.sample_rate(), self.ac3.channels()) {
                    (Some(sr), Some(ch)) => (sr, ch),
                    _ => return Err("AC-3: no frames to decode".into()),
                };
                self.sample_rate = sr;
                self.channels = ch;
            }
            "A_FLAC" => {
                let policy = crate::memory_budget::shared_system_policy();
                let est = (data.len() as u64).saturating_add(
                    4096u64
                        .saturating_mul(self.channels.max(1) as u64)
                        .saturating_mul(
                            (std::mem::size_of::<i64>() + std::mem::size_of::<f32>()) as u64,
                        ),
                );
                let _lease = crate::memory_budget::reserve_dispatch(&policy, est, None)?;
                let tr = disc_library::audio_codecs::flac::decode_flac_packets(
                    &self.track.codec_private,
                    &[data.to_vec()],
                )?;
                self.sample_rate = tr.sample_rate;
                self.channels = tr.channels;
                pcm.extend_from_slice(&tr.samples);
            }
            "A_MPEG/L2" => {
                let info = self.mp2.decode_frame(data, &mut pcm)?;
                self.sample_rate = info.sample_rate;
                self.channels = usize::from(info.channels);
            }
            "A_MPEG/L3" => {
                let tr = disc_library::audio_codecs::mpeg_audio::decode_mpeg_audio(data)?;
                self.sample_rate = tr.sample_rate;
                self.channels = tr.channels;
                pcm.extend_from_slice(&tr.samples);
            }
            "A_OPUS" => {
                let tr = disc_library::audio_codecs::opus::decode_opus_packets(
                    &self.track.codec_private,
                    &[data.to_vec()],
                    None,
                )?;
                self.sample_rate = tr.sample_rate;
                self.channels = tr.channels;
                pcm.extend_from_slice(&tr.samples);
            }
            "A_VORBIS" => {
                let [h0, h1, h2] = mkv::unlace_vorbis_headers(&self.track.codec_private)?;
                let tr = disc_library::audio_codecs::ogg::decode_vorbis_packets(
                    &h0,
                    &h1,
                    &h2,
                    &[data.to_vec()],
                    None,
                )?;
                self.sample_rate = tr.sample_rate;
                self.channels = tr.channels;
                pcm.extend_from_slice(&tr.samples);
            }
            other => return Err(format!("Unsupported Matroska audio codec {other}")),
        }
        if !pcm.is_empty() {
            if self.writer.is_none() {
                self.writer = Some(PcmSpoolWriter::create(self.channels)?);
            }
            self.writer.as_mut().unwrap().write_samples(&pcm)?;
        }
        Ok(())
    }

    fn finish(self) -> R<AudioTrackStream> {
        let spool = self.writer.ok_or("Empty Matroska audio track")?.finish()?;
        Ok(AudioTrackStream {
            sample_rate: self.sample_rate,
            channels: spool.channels,
            total_frames: spool.total_frames,
            language: self.track.language,
            name: self.track.name,
            backing: AudioBacking::Spool {
                spool,
                skip_frames: 0,
            },
        })
    }
}

enum Pictures {
    None,
    Movie(mp4::Mp4Track),
    MpegElementary,
    MpegPs,
    Matroska(mkv::MkvDemuxTrack),
}

enum Picture<'a> {
    Planar(&'a [u8], &'a [u8], &'a [u8]),
    ProRes(&'a prores::DecodedProResFrame),
    Vc3(&'a disc_library::time_remap::YuvPicture),
}

struct Source {
    video: Pictures,
    width: usize,
    height: usize,
    rate: (u32, u32),
    scale: u32,
    // Presentation boundaries, in the original integer clock.
    ends: Vec<u64>,
    audio: Vec<AudioTrackStream>,
    delays: Vec<i64>,
}

fn read_file_head(path: &Path, max_len: usize) -> R<Vec<u8>> {
    let mut f = File::open(path).map_err(|e| format!("Open {}: {e}", path.display()))?;
    let mut buf = vec![0u8; max_len];
    let mut filled = 0usize;
    while filled < max_len {
        let n = f
            .read(&mut buf[filled..])
            .map_err(|e| format!("Read {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        filled += n;
    }
    buf.truncate(filled);
    Ok(buf)
}

fn audio_only_source(audio: Vec<AudioTrackStream>, delays: Vec<i64>) -> R<Source> {
    if audio.is_empty() {
        return Err("Source contains no audio tracks".into());
    }
    let dur_ms = audio
        .iter()
        .zip(delays.iter().copied().chain(std::iter::repeat(0)))
        .map(|(t, d)| {
            let base = if t.sample_rate > 0 {
                (u128::from(t.total_frames as u64) * 1000) / u128::from(t.sample_rate)
            } else {
                0
            };
            (base as i128 + i128::from(d)).max(1) as u64
        })
        .max()
        .unwrap_or(1)
        .max(1);
    Ok(Source {
        video: Pictures::None,
        width: 0,
        height: 0,
        rate: (30, 1),
        scale: 1000,
        ends: vec![dur_ms],
        audio,
        delays,
    })
}

fn read_wav_audio_stream(path: &Path, export: bool) -> R<AudioTrackStream> {
    let mut reader = BufReader::with_capacity(
        64 * 1024,
        File::open(path).map_err(|e| format!("Open WAV {}: {e}", path.display()))?,
    );
    let mut riff = [0u8; 12];
    reader
        .read_exact(&mut riff)
        .map_err(|_| "Truncated RIFF WAVE header")?;
    if &riff[0..4] != b"RIFF" || &riff[8..12] != b"WAVE" {
        return Err("Invalid RIFF WAVE header".into());
    }
    let mut fmt_tag = 0u16;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut data_len = None;
    loop {
        let mut hdr = [0u8; 8];
        match reader.read_exact(&mut hdr) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(format!("Read WAV chunk {}: {e}", path.display())),
        }
        let id = [hdr[0], hdr[1], hdr[2], hdr[3]];
        let sz = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as u64;
        if &id == b"fmt " {
            let mut body = vec![0u8; usize::try_from(sz).map_err(|_| "WAV fmt chunk too large")?];
            reader
                .read_exact(&mut body)
                .map_err(|e| format!("Read WAV fmt {}: {e}", path.display()))?;
            if body.len() < 16 {
                return Err("WAV fmt chunk is truncated".into());
            }
            fmt_tag = u16::from_le_bytes([body[0], body[1]]);
            channels = u16::from_le_bytes([body[2], body[3]]);
            sample_rate = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
            bits_per_sample = u16::from_le_bytes([body[14], body[15]]);
            if fmt_tag == 0xFFFE && body.len() >= 26 {
                fmt_tag = u16::from_le_bytes([body[24], body[25]]);
            }
            if (sz & 1) == 1 {
                let _ = reader.seek(SeekFrom::Current(1));
            }
        } else if &id == b"data" {
            data_len = Some(sz);
            break;
        } else {
            let skip = sz.saturating_add(sz & 1);
            reader
                .seek(SeekFrom::Current(
                    i64::try_from(skip).map_err(|_| "WAV chunk size overflow")?,
                ))
                .map_err(|e| format!("Skip WAV chunk {}: {e}", path.display()))?;
        }
    }
    let data_bytes = data_len.ok_or("WAV file has no data chunk")?;
    if channels == 0 || sample_rate == 0 {
        return Err("WAV file has incomplete fmt chunk".into());
    }
    let (codec, bps): (&str, usize) = match (fmt_tag, bits_per_sample) {
        (1, 16) => ("sowt", 2),
        (1, 24) => ("in24", 3),
        (1, 32) => ("in32", 4),
        (3, 32) => ("fl32", 4),
        _ => {
            return Err(format!(
                "Unsupported WAV format tag {fmt_tag} ({bits_per_sample}-bit)"
            ));
        }
    };
    let ch = usize::from(channels);
    let frame_bytes = bps * ch;
    let usable_bytes = (data_bytes / frame_bytes as u64) * frame_bytes as u64;
    let total_frames = usize::try_from(usable_bytes / frame_bytes as u64)
        .map_err(|_| "WAV track length overflow")?;
    if total_frames == 0 {
        return Err("WAV file has no audio samples".into());
    }
    let name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| check_text(s).is_ok())
        .unwrap_or("Audio")
        .to_owned();
    if export {
        return Ok(AudioTrackStream {
            sample_rate,
            channels: ch,
            total_frames,
            language: *b"und",
            name,
            backing: AudioBacking::MetadataOnly,
        });
    }
    let mut writer = PcmSpoolWriter::create(ch)?;
    let block_bytes = (65_536 / frame_bytes).max(1) * frame_bytes;
    let mut raw = vec![0u8; block_bytes];
    let mut carry = 0usize;
    let mut pcm = Vec::with_capacity(block_bytes / bps);
    let mut remaining = usable_bytes;
    while remaining > 0 {
        let want = (remaining as usize).min(block_bytes - carry);
        let n = reader
            .read(&mut raw[carry..carry + want])
            .map_err(|e| format!("Read WAV samples {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        remaining -= n as u64;
        let total = carry + n;
        let aligned = (total / frame_bytes) * frame_bytes;
        if aligned > 0 {
            pcm.clear();
            decode_pcm_bytes(codec, true, &raw[..aligned], &mut pcm)?;
            writer.write_samples(&pcm)?;
        }
        carry = total - aligned;
        if carry > 0 {
            raw.copy_within(aligned..total, 0);
        }
    }
    let spool = writer.finish()?;
    if spool.total_frames == 0 {
        return Err("WAV file has no decodable audio samples".into());
    }
    Ok(AudioTrackStream {
        sample_rate,
        channels: spool.channels,
        total_frames: spool.total_frames,
        language: *b"und",
        name,
        backing: AudioBacking::Spool {
            spool,
            skip_frames: 0,
        },
    })
}

fn read_flac_audio_stream(path: &Path, export: bool) -> R<AudioTrackStream> {
    let mut reader = BufReader::with_capacity(
        64 * 1024,
        File::open(path).map_err(|e| format!("Read FLAC {}: {e}", path.display()))?,
    );
    let header = disc_library::audio_codecs::flac::read_flac_header(&mut reader)?;
    let sample_rate = header.info.sample_rate;
    let channels = header.info.channels;
    if channels == 0 || sample_rate == 0 {
        return Err("FLAC file contains no audio samples".into());
    }
    let name = if check_text(&header.name).is_ok() {
        header.name.clone()
    } else {
        path.file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| check_text(s).is_ok())
            .unwrap_or("Audio")
            .to_owned()
    };
    let policy = crate::memory_budget::shared_system_policy();
    let mut lease: Option<crate::memory_budget::DispatchLease> = None;
    let mut reserved_bytes = 0u64;
    let mut account = |working_bytes: u64| -> R<()> {
        if working_bytes > reserved_bytes {
            lease = None;
            lease = Some(crate::memory_budget::reserve_dispatch(
                &policy,
                working_bytes,
                None,
            )?);
            reserved_bytes = working_bytes;
        }
        Ok(())
    };
    if export {
        let total_frames = if header.info.total_samples > 0 {
            usize::try_from(header.info.total_samples)
                .map_err(|_| "FLAC track length overflow".to_owned())?
        } else {
            let frames = disc_library::audio_codecs::flac::decode_flac_frames_streaming(
                &mut reader,
                &header,
                &mut account,
                |_| Ok(true),
            )?;
            usize::try_from(frames).map_err(|_| "FLAC track length overflow".to_owned())?
        };
        if total_frames == 0 {
            return Err("FLAC file contains no audio samples".into());
        }
        drop(lease);
        return Ok(AudioTrackStream {
            sample_rate,
            channels,
            total_frames,
            language: header.language,
            name,
            backing: AudioBacking::MetadataOnly,
        });
    }
    let mut writer = PcmSpoolWriter::create(channels)?;
    // Account for the bounded spool writer buffer alongside the streaming FLAC decoder buffers.
    const SPOOL_BUF_BYTES: u64 = 64 * 1024;
    let frames = disc_library::audio_codecs::flac::decode_flac_frames_streaming(
        &mut reader,
        &header,
        |working_bytes| account(working_bytes.saturating_add(SPOOL_BUF_BYTES)),
        |block| {
            writer.write_samples(block)?;
            Ok(true)
        },
    )?;
    drop(lease);
    if frames == 0 {
        return Err("FLAC file contains no audio samples".into());
    }
    let spool = writer.finish()?;
    Ok(AudioTrackStream {
        sample_rate,
        channels: spool.channels,
        total_frames: spool.total_frames,
        language: header.language,
        name,
        backing: AudioBacking::Spool {
            spool,
            skip_frames: 0,
        },
    })
}

fn read_ac3_audio_stream(path: &Path, export: bool) -> R<AudioTrackStream> {
    let mut file =
        BufReader::with_capacity(64 * 1024, File::open(path).map_err(|e| e.to_string())?);
    let mut pending = Vec::new();
    let mut chunk = vec![0u8; 64 * 1024];
    let mut dec = ac3::Ac3StreamDecoder::new();
    let mut writer: Option<PcmSpoolWriter> = None;
    let mut pcm = Vec::new();
    let mut sample_rate = 0u32;
    let mut channels = 0usize;
    let mut total_frames = 0usize;
    loop {
        let n = file.read(&mut chunk).map_err(|e| e.to_string())?;
        if n > 0 {
            pending.extend_from_slice(&chunk[..n]);
        }
        loop {
            let mut pos = 0usize;
            let mut progressed = false;
            while pos + 7 <= pending.len() {
                if let Some(info) = ac3::parse_frame_header(&pending[pos..]) {
                    if pos + info.frame_bytes <= pending.len() {
                        if export {
                            sample_rate = info.sample_rate;
                            channels = usize::from(info.channels);
                            total_frames += 1536;
                        } else {
                            pcm.clear();
                            dec.decode_chunk(&pending[pos..pos + info.frame_bytes], &mut pcm)?;
                            let (sr, ch) = match (dec.sample_rate(), dec.channels()) {
                                (Some(sr), Some(ch)) => (sr, ch),
                                _ => return Err("AC-3: no frames to decode".into()),
                            };
                            sample_rate = sr;
                            channels = ch;
                            if writer.is_none() {
                                writer = Some(PcmSpoolWriter::create(ch)?);
                            }
                            writer.as_mut().unwrap().write_samples(&pcm)?;
                        }
                        pending.drain(..pos + info.frame_bytes);
                        progressed = true;
                        break;
                    }
                    break;
                }
                pos += 1;
            }
            if !progressed {
                if pos > 0 && pos < pending.len() {
                    pending.drain(..pos);
                }
                break;
            }
        }
        if n == 0 {
            break;
        }
    }
    let name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| check_text(s).is_ok())
        .unwrap_or("Audio")
        .to_owned();
    if export {
        if total_frames == 0 || sample_rate == 0 || channels == 0 {
            return Err("Empty or invalid AC-3 audio stream".into());
        }
        return Ok(AudioTrackStream {
            sample_rate,
            channels,
            total_frames,
            language: *b"und",
            name,
            backing: AudioBacking::MetadataOnly,
        });
    }
    let spool = writer
        .ok_or("Empty or invalid AC-3 audio stream")?
        .finish()?;
    Ok(AudioTrackStream {
        sample_rate,
        channels: spool.channels,
        total_frames: spool.total_frames,
        language: *b"und",
        name,
        backing: AudioBacking::Spool {
            spool,
            skip_frames: 0,
        },
    })
}

fn read_source(path: &Path, export: bool) -> R<Source> {
    let head = read_file_head(path, 16)?;
    if head.len() >= 12 && &head[0..4] == b"RIFF" && &head[8..12] == b"WAVE" {
        let track = read_wav_audio_stream(path, export)?;
        return audio_only_source(vec![track], vec![0]);
    }
    if head.len() >= 4 && &head[0..4] == b"fLaC" {
        let track = read_flac_audio_stream(path, export)?;
        return audio_only_source(vec![track], vec![0]);
    }
    let kind = match source::detect(path) {
        Ok(k) => k,
        Err(detect_err) => {
            let is_known_audio = (head.len() >= 12
                && &head[0..4] == b"FORM"
                && (&head[8..12] == b"AIFF" || &head[8..12] == b"AIFC"))
                || (head.len() >= 4 && &head[0..4] == b"OggS")
                || head.starts_with(b"ID3")
                || (head.len() >= 2 && head[0] == 0xFF && (head[1] & 0xE0) == 0xE0);
            if is_known_audio {
                let prog = crate::audio_io::read_media(path)?;
                if !prog.has_video() && !prog.audio.is_empty() {
                    let mut streams = Vec::with_capacity(prog.audio.len());
                    for (idx, tr) in prog.audio.into_iter().enumerate() {
                        let frames = tr.frames();
                        let name = if check_text(&tr.name).is_ok() {
                            tr.name
                        } else {
                            format!("Audio {}", idx + 1)
                        };
                        let backing = if export {
                            AudioBacking::MetadataOnly
                        } else {
                            let mut w = PcmSpoolWriter::create(tr.channels)?;
                            w.write_samples(&tr.samples)?;
                            AudioBacking::Spool {
                                spool: w.finish()?,
                                skip_frames: 0,
                            }
                        };
                        streams.push(AudioTrackStream {
                            sample_rate: tr.sample_rate,
                            channels: tr.channels,
                            total_frames: frames,
                            language: tr.language,
                            name,
                            backing,
                        });
                    }
                    let delays = vec![0; streams.len()];
                    return audio_only_source(streams, delays);
                }
            }
            return Err(detect_err);
        }
    };
    if kind == source::SourceKind::Ac3Elementary {
        let track = read_ac3_audio_stream(path, export)?;
        return audio_only_source(vec![track], vec![0]);
    }
    if kind == source::SourceKind::Mpeg2Elementary {
        let info = source::probe(path)?;
        let mut file = BufReader::with_capacity(256 * 1024, File::open(path).map_err(|e| e.to_string())?);
        let mut counter = PictureStartCounter::default();
        let mut chunk = vec![0u8; 256 * 1024];
        loop {
            let n = file.read(&mut chunk).map_err(|e| e.to_string())?;
            if n == 0 {
                break;
            }
            counter.push(&chunk[..n]);
        }
        let ends = (1..=counter.count)
            .map(|n| n as u64 * u64::from(info.fps.1))
            .collect();
        return Ok(Source {
            video: Pictures::MpegElementary,
            width: info.size.0 as usize,
            height: info.size.1 as usize,
            scale: info.fps.0,
            rate: info.fps,
            ends,
            delays: vec![],
            audio: vec![],
        });
    }
    if kind == source::SourceKind::ProgramStream {
        let info = source::probe(path)?;
        let mut demux = ps::PsDemuxer::open(path)?.all_audio();
        let mut counter = PictureStartCounter::default();
        let mut collectors: Vec<PsAudioCollector> = Vec::new();
        while let Some(chunk) = demux.next_chunk()? {
            match chunk.kind {
                ps::EsKind::Video => counter.push(&chunk.data),
                ps::EsKind::Audio => {
                    let id = chunk.substream_id.unwrap_or(chunk.stream_id);
                    if !matches!(id, 0x80..=0x87 | 0xC0..=0xDF) {
                        continue;
                    }
                    let collector = if let Some(existing) =
                        collectors.iter_mut().find(|c| c.id == id)
                    {
                        existing
                    } else {
                        collectors.push(PsAudioCollector::new(id));
                        collectors.last_mut().unwrap()
                    };
                    if !export {
                        collector.push(&chunk.data)?;
                    }
                }
            }
        }
        let audio = if export {
            collectors
                .into_iter()
                .map(|c| {
                    let number = if c.is_mp2() {
                        c.id - 0xC0 + 1
                    } else {
                        c.id - 0x80 + 1
                    };
                    AudioTrackStream {
                        sample_rate: 48_000,
                        channels: 2,
                        total_frames: 0,
                        language: crate::footage::dvd_language(path, c.id).unwrap_or(*b"und"),
                        name: format!("Sound {number}"),
                        backing: AudioBacking::MetadataOnly,
                    }
                })
                .collect::<Vec<_>>()
        } else {
            collectors
                .into_iter()
                .map(|c| c.finish(path))
                .collect::<R<Vec<_>>>()?
        };
        let ends = (1..=counter.count)
            .map(|n| n as u64 * u64::from(info.fps.1))
            .collect();
        return Ok(Source {
            video: Pictures::MpegPs,
            width: info.size.0 as usize,
            height: info.size.1 as usize,
            scale: info.fps.0,
            rate: info.fps,
            ends,
            delays: vec![0; audio.len()],
            audio,
        });
    }
    if kind == source::SourceKind::Mp4 {
        let mut tracks = mp4::read_tracks(path)?;
        let Some(pos) = tracks.iter().position(|t| t.is_video() && !t.sizes.is_empty()) else {
            let sound: Vec<_> = tracks.iter().filter(|t| t.is_audio()).collect();
            if sound.is_empty() {
                return Err("No video or audio track".into());
            }
            let delays: Vec<i64> = sound.iter().map(|t| t.start_delay_ms as i64).collect();
            let mut file = File::open(path).map_err(|e| e.to_string())?;
            let audio = sound
                .iter()
                .map(|t| open_mp4_audio_stream(path, &mut file, t, export))
                .collect::<R<Vec<_>>>()?;
            return audio_only_source(audio, delays);
        };
        let v = tracks.remove(pos);
        if v.timescale == 0
            || v.sizes.is_empty()
            || v.sample_durations.len() != v.sizes.len()
            || v.sample_durations.contains(&0)
        {
            return Err("Missing or inconsistent picture timing".into());
        }
        let mut pts = Vec::with_capacity(v.sizes.len());
        let mut tick = 0i128;
        for (i, d) in v.sample_durations.iter().enumerate() {
            pts.push((
                tick + i128::from(v.composition_offsets.get(i).copied().unwrap_or(0)),
                *d,
            ));
            tick += i128::from(*d);
        }
        pts.sort_by_key(|p| p.0);
        let first = pts[0].0.max(i128::from(v.media_start));
        let mut ends: Vec<u64> = pts
            .windows(2)
            .map(|pair| (pair[1].0 - first).max(0) as u64)
            .collect();
        let &(last, d) = pts.last().unwrap();
        ends.push((last + i128::from(d) - first).max(0) as u64);
        let sound: Vec<_> = tracks.iter().filter(|t| t.is_audio()).collect();
        let delays = sound
            .iter()
            .map(|t| t.start_delay_ms as i64 - v.start_delay_ms as i64)
            .collect();
        let mut file = File::open(path).map_err(|e| e.to_string())?;
        let audio = sound
            .iter()
            .map(|t| open_mp4_audio_stream(path, &mut file, t, export))
            .collect::<R<Vec<_>>>()?;
        return Ok(Source {
            width: v.width as usize,
            height: v.height as usize,
            rate: ingest::source_rate(v.timescale, &v.sample_durations)?,
            scale: v.timescale,
            ends,
            video: Pictures::Movie(v),
            audio,
            delays,
        });
    }
    if kind == source::SourceKind::Matroska {
        let mut video_track: Option<mkv::MkvDemuxTrack> = None;
        let mut video_pts: Vec<(u64, Option<u64>)> = Vec::new();
        let mut audio_collectors: Vec<MkvAudioCollector> = Vec::new();
        let mut collectors_init = false;
        let (dur_ms, tracks, _) = mkv::stream_mkv_file(path, |all_tracks, blk| {
            if !collectors_init {
                video_track = all_tracks.iter().find(|t| t.track_type == 1).cloned();
                for t in all_tracks.iter().filter(|t| t.track_type == 2) {
                    audio_collectors.push(MkvAudioCollector::new(t.clone()));
                }
                collectors_init = true;
            }
            if let Some(ref vt) = video_track {
                if blk.track_number == vt.track_number {
                    video_pts.push((blk.pts_ms, blk.duration_ms));
                    return Ok(());
                }
            }
            if !export {
                if let Some(col) = audio_collectors
                    .iter_mut()
                    .find(|c| c.track.track_number == blk.track_number)
                {
                    col.push(&blk.data)?;
                }
            }
            Ok(())
        })?;
        let Some(vt) = video_track.or_else(|| tracks.into_iter().find(|t| t.track_type == 1)) else {
            if audio_collectors.is_empty() {
                return Err("Matroska file has no video or audio track".into());
            }
            let audio = if export {
                audio_collectors
                    .into_iter()
                    .map(|c| {
                        let est_frames = ((u128::from(dur_ms.max(1)) * u128::from(c.sample_rate))
                            / 1000)
                            .max(1) as usize;
                        AudioTrackStream {
                            sample_rate: c.sample_rate,
                            channels: c.channels,
                            total_frames: est_frames,
                            language: c.track.language,
                            name: c.track.name,
                            backing: AudioBacking::MetadataOnly,
                        }
                    })
                    .collect::<Vec<_>>()
            } else {
                audio_collectors
                    .into_iter()
                    .map(|c| c.finish())
                    .collect::<R<Vec<_>>>()?
            };
            let delays = vec![0; audio.len()];
            return audio_only_source(audio, delays);
        };
        if video_pts.is_empty() || vt.width == 0 || vt.height == 0 {
            return Err("Matroska file has no video pictures".into());
        }
        video_pts.sort_by_key(|&(pts, _)| pts);
        let default_step_ms = if vt.default_duration_ns > 0 {
            (vt.default_duration_ns / 1_000_000).max(1)
        } else if video_pts.len() >= 2 {
            video_pts[1].0.saturating_sub(video_pts[0].0).max(1)
        } else {
            40
        };
        let first_pts = video_pts[0].0;
        let mut durations = Vec::with_capacity(video_pts.len());
        let mut ends = Vec::with_capacity(video_pts.len());
        for pair in video_pts.windows(2) {
            let step = pair[1].0.saturating_sub(pair[0].0).max(1);
            durations.push(step.min(u64::from(u32::MAX)) as u32);
            ends.push(pair[1].0.saturating_sub(first_pts).max(1));
        }
        let last_dur = video_pts
            .last()
            .and_then(|&(_, d)| d)
            .filter(|&d| d > 0)
            .unwrap_or(default_step_ms);
        durations.push(last_dur.min(u64::from(u32::MAX)) as u32);
        let last_end = video_pts
            .last()
            .unwrap()
            .0
            .saturating_sub(first_pts)
            .saturating_add(last_dur);
        ends.push(last_end.max(1));
        let rate = if vt.default_duration_ns > 0 {
            let num = 1_000_000_000u64;
            let den = vt.default_duration_ns;
            let (mut a, mut b) = (num, den);
            while b != 0 {
                (a, b) = (b, a % b);
            }
            let rn = u32::try_from(num / a).unwrap_or(1000);
            let rd = u32::try_from(den / a).unwrap_or(default_step_ms as u32);
            ingest::Clock::new((rn, rd), None)?.fps
        } else {
            ingest::source_rate(1000, &durations)?
        };
        let audio = if export {
            audio_collectors
                .into_iter()
                .map(|c| AudioTrackStream {
                    sample_rate: c.sample_rate,
                    channels: c.channels,
                    total_frames: 0,
                    language: c.track.language,
                    name: c.track.name,
                    backing: AudioBacking::MetadataOnly,
                })
                .collect::<Vec<_>>()
        } else {
            audio_collectors
                .into_iter()
                .map(|c| c.finish())
                .collect::<R<Vec<_>>>()?
        };
        let delays = vec![0; audio.len()];
        return Ok(Source {
            width: vt.width as usize,
            height: vt.height as usize,
            rate,
            scale: 1000,
            ends,
            video: Pictures::Matroska(vt),
            audio,
            delays,
        });
    }

    Err(format!(
        "Streaming conversion profiles do not yet support {:?} input {}",
        kind,
        path.display()
    ))
}

impl Source {
    fn is_audio_only(&self) -> bool {
        matches!(self.video, Pictures::None)
    }

    fn pictures(&self, path: &Path, mut emit: impl FnMut(usize, Picture<'_>) -> R<()>) -> R<()> {
        match &self.video {
            Pictures::None => Ok(()),
            Pictures::MpegElementary => {
                let mut file =
                    BufReader::with_capacity(256 * 1024, File::open(path).map_err(|e| e.to_string())?);
                let mut decoder = mpeg2::Mpeg2Reader::new();
                let mut index = 0;
                let mut buf = vec![0u8; 256 * 1024];
                loop {
                    let n = file.read(&mut buf).map_err(|e| e.to_string())?;
                    if n == 0 {
                        decoder.finish();
                    } else {
                        decoder.push(&buf[..n]);
                    }
                    loop {
                        let pictures = decoder.next_pictures()?;
                        if pictures.is_empty() {
                            break;
                        }
                        for f in pictures {
                            if (f.width, f.height) != (self.width, self.height) {
                                return Err("MPEG picture size changed during conversion".into());
                            }
                            emit(index, Picture::Planar(&f.y, &f.cb, &f.cr))?;
                            index += 1;
                        }
                    }
                    if n == 0 {
                        break;
                    }
                }
                Ok(())
            }
            Pictures::MpegPs => {
                let mut demux = ps::PsDemuxer::open(path)?;
                let mut decoder = mpeg2::Mpeg2Reader::new();
                let mut index = 0;
                while let Some(chunk) = demux.next_chunk()? {
                    if chunk.kind != ps::EsKind::Video {
                        continue;
                    }
                    decoder.push(&chunk.data);
                    loop {
                        let pictures = decoder.next_pictures()?;
                        if pictures.is_empty() {
                            break;
                        }
                        for f in pictures {
                            if (f.width, f.height) != (self.width, self.height) {
                                return Err("MPEG picture size changed during conversion".into());
                            }
                            emit(index, Picture::Planar(&f.y, &f.cb, &f.cr))?;
                            index += 1;
                        }
                    }
                }
                decoder.finish();
                loop {
                    let pictures = decoder.next_pictures()?;
                    if pictures.is_empty() {
                        break;
                    }
                    for f in pictures {
                        if (f.width, f.height) != (self.width, self.height) {
                            return Err("MPEG picture size changed during conversion".into());
                        }
                        emit(index, Picture::Planar(&f.y, &f.cb, &f.cr))?;
                        index += 1;
                    }
                }
                Ok(())
            }
            Pictures::Movie(v) => {
                let mut file = File::open(path).map_err(|e| e.to_string())?;
                match v.codec.as_str() {
                    "avc1" | "avc3" => analysis::stream_ordered_avc_frames(&mut file, v, |i, f| {
                        if (f.width, f.height) != (self.width, self.height) {
                            return Err("Picture size differs from video track".into());
                        }
                        emit(i, Picture::Planar(&f.y, &f.u, &f.v))?;
                        Ok(true)
                    }),
                    "hvc1" | "hev1" => {
                        let mut decoder =
                            crate::legacy_footage::hevc::dec::HvccStreamDecoder::from_hvcc(
                                &v.avcc_record,
                            )?;
                        let mut emitted_idx = 0usize;
                        for i in 0..v.sizes.len() {
                            let sample = mp4::read_sample(&mut file, v, i)?;
                            let frames = match decoder.push_sample(&sample) {
                                Ok(frames) => frames,
                                Err(_) if emitted_idx == 0 => {
                                    // Compatibility fallback for single-sample legacy PCM HEVC.
                                    let (w, h, rgb_frames) =
                                        crate::legacy_footage::hevc::decode_hvcc_samples(
                                            &v.avcc_record,
                                            &[sample],
                                        )?;
                                    if (w, h) != (self.width, self.height) {
                                        return Err(
                                            "HEVC picture size differs from video track".into()
                                        );
                                    }
                                    for rgb in rgb_frames {
                                        let (y, u, w_plane) =
                                            color::rgb24_to_yuv420p(&rgb, self.width, self.height)?;
                                        emit(emitted_idx, Picture::Planar(&y, &u, &w_plane))?;
                                        emitted_idx += 1;
                                    }
                                    continue;
                                }
                                Err(e) => return Err(e),
                            };
                            for f in frames {
                                if (f.width, f.height) != (self.width, self.height) {
                                    return Err(
                                        "HEVC picture size differs from video track".into()
                                    );
                                }
                                emit(emitted_idx, Picture::Planar(&f.y, &f.u, &f.v))?;
                                emitted_idx += 1;
                            }
                        }
                        for f in decoder.flush() {
                            if (f.width, f.height) != (self.width, self.height) {
                                return Err("HEVC picture size differs from video track".into());
                            }
                            emit(emitted_idx, Picture::Planar(&f.y, &f.u, &f.v))?;
                            emitted_idx += 1;
                        }
                        Ok(())
                    }
                    "apco" | "apcs" | "apcn" | "apch" | "AVdh" | "AVdn" | "FFV1" | "vp08" => {
                        for i in 0..v.sizes.len() {
                            let sample = mp4::read_sample(&mut file, v, i)?;
                            if v.codec == "vp08" {
                                let (fw, fh, y, u, w_plane) =
                                    crate::media_pipeline::vp8::decode_vp8_keyframe(&sample)?;
                                if (fw, fh) != (self.width, self.height) {
                                    return Err("VP8 picture size differs from track".into());
                                }
                                emit(i, Picture::Planar(&y, &u, &w_plane))?;
                            } else if v.codec == "FFV1" {
                                let (y, u, w_plane) = ffv1::decode_ffv1_frame(
                                    &v.avcc_record,
                                    &sample,
                                    self.width,
                                    self.height,
                                )?;
                                emit(i, Picture::Planar(&y, &u, &w_plane))?;
                            } else if matches!(v.codec.as_str(), "AVdh" | "AVdn") {
                                let resolved = disc_library::media_pipeline::vc3_mezzanine::probe_vc3_frame(&sample)
                                    .map(|info| {
                                        let (p, t, m, f) = info.resolved_color_tags(v.color_nclx);
                                        disc_library::time_remap::ColorMetadata {
                                            primaries: p,
                                            transfer_characteristics: t,
                                            matrix_coefficients: m,
                                            full_range: f,
                                        }
                                    })
                                    .unwrap_or_else(|_| {
                                        v.color_nclx
                                            .map(|(p, t, m, f)| disc_library::time_remap::ColorMetadata {
                                                primaries: p,
                                                transfer_characteristics: t,
                                                matrix_coefficients: m,
                                                full_range: f,
                                            })
                                            .unwrap_or_else(
                                                disc_library::time_remap::ColorMetadata::bt709,
                                            )
                                    });
                                let picture = disc_library::mezzanine_codecs::decode_vc3_planes(
                                    &sample, self.width, self.height, resolved,
                                )?
                                .into_yuv_with_color(resolved);
                                emit(i, Picture::Vc3(&picture))?;
                            } else {
                                let picture = prores::decode_prores_frame(&sample)?;
                                if (picture.width, picture.height) != (self.width, self.height) {
                                    return Err("ProRes picture size differs from track".into());
                                }
                                emit(i, Picture::ProRes(&picture))?;
                            }
                        }
                        Ok(())
                    }
                    other => Err(format!("Cannot decode video track {other}")),
                }
            }
            Pictures::Matroska(vt) => {
                let mut avc_dec = if vt.codec_id == "V_MPEG4/ISO/AVC" {
                    Some(h264::BaselineH264Decoder::from_avcc(&vt.codec_private)?)
                } else {
                    None
                };
                let mut hevc_dec = if vt.codec_id == "V_MPEGH/ISO/HEVC" {
                    Some(
                        crate::legacy_footage::hevc::dec::HvccStreamDecoder::from_hvcc(
                            &vt.codec_private,
                        )?,
                    )
                } else {
                    None
                };
                let mut index = 0usize;
                mkv::stream_mkv_file(path, |_, blk| {
                    if blk.track_number != vt.track_number {
                        return Ok(());
                    }
                    match vt.codec_id.as_str() {
                        "V_FFV1" => {
                            let (y, u, w_plane) = ffv1::decode_ffv1_frame(
                                &vt.codec_private,
                                &blk.data,
                                self.width,
                                self.height,
                            )?;
                            emit(index, Picture::Planar(&y, &u, &w_plane))?;
                            index += 1;
                        }
                        "V_MPEG4/ISO/AVC" => {
                            let frame = avc_dec.as_mut().unwrap().decode_avcc_sample(&blk.data)?;
                            if (frame.width, frame.height) != (self.width, self.height) {
                                return Err("Matroska AVC picture size differs from track".into());
                            }
                            emit(index, Picture::Planar(&frame.y, &frame.u, &frame.v))?;
                            index += 1;
                        }
                        "V_VP8" => {
                            let (fw, fh, y, u, w_plane) =
                                crate::media_pipeline::vp8::decode_vp8_keyframe(&blk.data)?;
                            if (fw, fh) != (self.width, self.height) {
                                return Err("Matroska VP8 picture size differs from track".into());
                            }
                            emit(index, Picture::Planar(&y, &u, &w_plane))?;
                            index += 1;
                        }
                        "V_MPEGH/ISO/HEVC" => {
                            let frames = hevc_dec.as_mut().unwrap().push_sample(&blk.data)?;
                            for frame in frames {
                                if (frame.width, frame.height) != (self.width, self.height) {
                                    return Err(
                                        "Matroska HEVC picture size differs from track".into()
                                    );
                                }
                                emit(index, Picture::Planar(&frame.y, &frame.u, &frame.v))?;
                                index += 1;
                            }
                        }
                        "V_PRO_RES" | "V_QUICKTIME" | "V_MS/VFW/FOURCC" => {
                            if blk.data.get(4..8) == Some(b"icpf") {
                                let picture = prores::decode_prores_frame(&blk.data)?;
                                if (picture.width, picture.height) != (self.width, self.height) {
                                    return Err("ProRes picture size differs from track".into());
                                }
                                emit(index, Picture::ProRes(&picture))?;
                                index += 1;
                            } else {
                                let resolved = disc_library::media_pipeline::vc3_mezzanine::probe_vc3_frame(&blk.data)
                                    .map(|info| {
                                        let (p, t, m, f) = info.resolved_color_tags(None);
                                        disc_library::time_remap::ColorMetadata {
                                            primaries: p,
                                            transfer_characteristics: t,
                                            matrix_coefficients: m,
                                            full_range: f,
                                        }
                                    })
                                    .unwrap_or_else(|_| disc_library::time_remap::ColorMetadata::bt709());
                                let picture = disc_library::mezzanine_codecs::decode_vc3_planes(
                                    &blk.data, self.width, self.height, resolved,
                                )?
                                .into_yuv_with_color(resolved);
                                emit(index, Picture::Vc3(&picture))?;
                                index += 1;
                            }
                        }
                        other => return Err(format!("Cannot decode Matroska video track {other}")),
                    }
                    Ok(())
                })?;
                if let Some(mut dec) = hevc_dec {
                    for frame in dec.flush() {
                        if (frame.width, frame.height) != (self.width, self.height) {
                            return Err("Matroska HEVC picture size differs from track".into());
                        }
                        emit(index, Picture::Planar(&frame.y, &frame.u, &frame.v))?;
                        index += 1;
                    }
                }
                Ok(())
            }
        }
    }
}

fn routes(s: &Source, p: &Profile, offset: i64, export: bool) -> R<Vec<Track>> {
    let resolved_codec = p.resolved_audio_codec();
    let mut result = vec![];
    let mut route = |i: usize, name: &str, channels: &[usize], delay: i64| -> R<()> {
        let audio = s
            .audio
            .get(i - 1)
            .ok_or_else(|| format!("Missing source audio track {i}"))?;
        let channels = if channels.is_empty() {
            (1..=audio.channels).collect()
        } else {
            channels.to_vec()
        };
        if channels.is_empty() || channels.iter().any(|&c| c == 0 || c > audio.channels) {
            return Err(format!(
                "Invalid channel map on track {i} ({} channels)",
                audio.channels
            ));
        }
        if !export && (audio.total_frames == 0 || audio.sample_rate == 0 || audio.channels == 0) {
            return Err(format!("Empty or incomplete audio on track {i}"));
        }
        let target_rate = p.audio_sample_rate.unwrap_or(audio.sample_rate);
        let rate = if export || resolved_codec == RecordingAudioCodec::Pcm {
            target_rate.max(1)
        } else if resolved_codec == RecordingAudioCodec::Ac3 {
            48_000
        } else if matches!(
            target_rate,
            8000 | 16000 | 22050 | 24000 | 32000 | 44100 | 48000 | 64000 | 88200 | 96000
        ) {
            target_rate
        } else {
            48_000
        };
        let combined_offset = offset
            .saturating_add(delay)
            .saturating_add(s.delays[i - 1]);
        result.push(Track {
            name: if check_text(name).is_err() {
                format!("Track {i}")
            } else {
                name.into()
            },
            channels: channels.len(),
            source_track: i,
            source_channels: channels,
            sample_rate: rate,
            offset_ms: combined_offset,
        });
        Ok(())
    };
    if p.stems.is_empty() {
        for (i, t) in s.audio.iter().enumerate() {
            route(i + 1, &t.name, &[], 0)?;
        }
    } else {
        for t in &p.stems {
            route(t.track, &t.name, &t.channels, t.offset_ms)?;
        }
    }
    Ok(result)
}

fn open_cursors(s: &Source, seq: &Sequence) -> R<Vec<AudioCursor>> {
    seq.tracks
        .iter()
        .map(|t| s.audio[t.source_track - 1].open_cursor())
        .collect()
}

// Evaluate on the destination sample grid using O(1)-RAM streaming cursors.
// Positive offsets insert silence, negative offsets trim pre-roll. The clock
// ratio changes duration without rounding at packet boundaries.
fn audio_stream(
    s: &Source,
    seq: &Sequence,
    cursors: &mut [AudioCursor],
    drift: f64,
    sink: &mut ContainerMediaSink,
    frame: u64,
) -> R<()> {
    for (i, (t, cursor)) in seq.tracks.iter().zip(cursors.iter_mut()).enumerate() {
        let input = &s.audio[t.source_track - 1];
        let (n, d) = seq.clock.fps;
        let boundary = |frame: u64| {
            usize::try_from(
                (u128::from(frame) * u128::from(d) * u128::from(t.sample_rate) + u128::from(n / 2))
                    / u128::from(n),
            )
            .map_err(|_| "Audio duration overflow")
        };
        let start = boundary(frame)?;
        let end = boundary(frame + 1)?;
        let delay = (t.offset_ms as f64 * f64::from(t.sample_rate) / 1000.).round();
        let slope =
            f64::from(input.sample_rate) / (f64::from(t.sample_rate) * (1. + drift / 1_000_000.));
        let mut block = Vec::with_capacity((end - start).min(4096) * t.channels);
        for j in start..end {
            let pos = (j as f64 - delay) * slope;
            if pos < 0. || pos >= input.total_frames as f64 {
                block.resize(block.len() + t.channels, 0.);
            } else {
                let at = pos as usize;
                let next = (at + 1).min(input.total_frames - 1);
                cursor.ensure_pair(at, next)?;
                let f = (pos - at as f64) as f32;
                for &ch in &t.source_channels {
                    let a = cursor.sample(at, ch);
                    let b = cursor.sample(next, ch);
                    block.push(a + (b - a) * f);
                }
            }
            if block.len() == 4096 * t.channels || j + 1 == end {
                if i == 0 {
                    sink.push_audio_exact(&block)?;
                } else {
                    sink.push_extra_audio_exact(i - 1, &block)?;
                }
                block.clear();
            }
        }
    }
    Ok(())
}

/// Own only files created by this job. An existing movie or either companion
/// is never replaced, even when two jobs race for the same name.
#[derive(Default)]
struct Publication {
    created: Vec<PathBuf>,
}
impl Publication {
    fn write(&mut self, path: &Path, data: &str) -> R<()> {
        let mut file =
            fs::File::create_new(path).map_err(|e| format!("Create {}: {e}", path.display()))?;
        self.created.push(path.to_owned());
        file.write_all(data.as_bytes())
            .and_then(|_| file.sync_all())
            .map_err(|e| e.to_string())
    }
    /// Stream a sidecar through the new file so a large marker list never
    /// has to live in memory as one string.
    fn stream(&mut self, path: &Path, write: impl FnOnce(&mut File) -> R<()>) -> R<()> {
        let mut file =
            fs::File::create_new(path).map_err(|e| format!("Create {}: {e}", path.display()))?;
        self.created.push(path.to_owned());
        write(&mut file)?;
        file.sync_all().map_err(|e| e.to_string())
    }
}
impl Drop for Publication {
    fn drop(&mut self) {
        for path in self.created.iter().rev() {
            let _ = fs::remove_file(path);
        }
    }
}

fn reject_case_insensitive_existing_output(path: &Path) -> R<()> {
    let Some(target_name) = path.file_name().and_then(|n| n.to_str()) else {
        return Ok(());
    };
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let target_lower = target_name.to_lowercase();
    let entries = match fs::read_dir(parent) {
        Ok(e) => e,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(_) => return Ok(()),
    };
    for entry in entries.flatten() {
        if let Some(existing) = entry.file_name().to_str() {
            if existing.to_lowercase() == target_lower {
                return Err(format!(
                    "The output {} collides case-insensitively with existing file {}",
                    path.display(),
                    entry.path().display()
                ));
            }
        }
    }
    Ok(())
}

/// Write the marker sidecars one conversion publishes, in the format the
/// request names, and record what was published in the receipt. The XML
/// format keeps the standard XML interchange timeline plus JSON manifest
/// pair; the JSON format publishes the manifest alone; the CSV format streams
/// every marker as one row of a flat table; the EDL format writes an edit
/// decision list on the shared [`crate::timeline_edl`] marker model.
fn write_sidecars(
    publication: &mut Publication,
    out: &Path,
    seq: &Sequence,
    media: &Path,
    receipt: &mut Value,
    format: ExportFormat,
    p: &Profile,
    req: &Request,
) -> R<()> {
    let manifest = ExportFormat::manifest_path(out);
    let sidecar = format.sidecar_path(out);
    match format {
        ExportFormat::Xml => {
            let (doc, json) = seq.render(media, receipt)?;
            publication.write(&sidecar, &doc)?;
            publication.write(&manifest, &json)?;
            receipt["xml"] = json!(sidecar);
            receipt["manifest"] = json!(manifest);
        }
        ExportFormat::Json => {
            let json = seq.render_manifest(media, receipt)?;
            publication.write(&manifest, &json)?;
            receipt["manifest"] = json!(manifest);
        }
        ExportFormat::Csv => {
            let delimiter =
                marker_export::parse_csv_delimiter(req.csv_delimiter.as_deref().unwrap_or("comma"))?;
            publication.stream(&sidecar, |file| {
                let mut buffered = BufWriter::new(file);
                marker_export::write_csv(
                    &mut buffered,
                    &seq.markers,
                    seq.clock,
                    seq.start,
                    delimiter,
                )?;
                buffered.flush().map_err(|e| e.to_string())
            })?;
            receipt["marker_export"] = json!({
                "format": "csv",
                "file": sidecar,
                "markers": seq.markers.len(),
                "frame_rate": [seq.clock.fps.0, seq.clock.fps.1],
                "drop_frame": seq.clock.drop_frame(),
            });
        }
        ExportFormat::Edl => {
            let (frame_rate, drop) =
                marker_export::edl_clock(req.export_frame_rate, seq.clock, p.drop_frame)?;
            let text = marker_export::edl_document(
                media,
                &seq.markers,
                seq.clock,
                seq.start,
                seq.frames,
                req.export_frame_rate,
                p.drop_frame,
            )?;
            publication.write(&sidecar, &text)?;
            receipt["marker_export"] = json!({
                "format": "edl",
                "file": sidecar,
                "markers": seq.markers.len(),
                "frame_rate": [frame_rate.num(), frame_rate.den()],
                "drop_frame": drop,
            });
        }
    }
    Ok(())
}

pub(super) fn run(
    src: &Path,
    out: &Path,
    p: &Profile,
    req: &Request,
    progress: impl FnMut(f32) -> R<()>,
) -> R<Value> {
    let outcome = transcode(src, out, p, req, progress);
    if req.action == "apply" {
        disc_library::job_notifications::conversion(src, &outcome);
    }
    outcome
}

fn transcode(
    src: &Path,
    out: &Path,
    p: &Profile,
    req: &Request,
    mut progress: impl FnMut(f32) -> R<()>,
) -> R<Value> {
    let export = req.action == "export";
    let media = if export { src } else { out };
    let format = req.export_format()?;
    let manifest = ExportFormat::manifest_path(out);
    let sidecar = format.sidecar_path(out);
    if !export
        && !out
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case(&p.container))
    {
        return Err(format!("Expected .{} output for {}", p.container, p.codec));
    }
    let sidecars = export || p.sidecars;
    if !export {
        crate::container_recording::validate_safe_new_output_path(out)?;
        reject_case_insensitive_existing_output(out)?;
    }
    if !sidecars && req.markers.iter().any(|m| m.kind != Kind::Chapter) {
        return Err("Cut and scene markers require sidecars".into());
    }
    if sidecars {
        let planned: Vec<&Path> = match format {
            ExportFormat::Xml => vec![&sidecar, &manifest],
            ExportFormat::Json => vec![&manifest],
            ExportFormat::Csv | ExportFormat::Edl => vec![&sidecar],
        };
        for path in planned {
            crate::container_recording::validate_safe_new_output_path(path)?;
            reject_case_insensitive_existing_output(path)?;
        }
    }
    if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    progress(0.)?;
    let source = read_source(src, export)?;
    if source.is_audio_only() {
        return run_audio_only(src, out, p, req, &source, export, sidecars, format, progress);
    }
    let (w, h) = (source.width, source.height);
    if w == 0 || h == 0 || source.ends.is_empty() {
        return Err("No video pictures in source".into());
    }
    let clock = Clock::new(p.cfr.unwrap_or(source.rate), p.drop_frame)?;
    let frames = clock
        .frame(*source.ends.last().unwrap(), source.scale)?
        .max(1);
    let end = req
        .start_frame
        .checked_add(frames)
        .ok_or("Timeline frame range overflows 64-bit counter")?;
    if sidecars && format.uses_xml_units() {
        // `xmeml` version 5 integer frame/duration fields are 32-bit (0..=u32::MAX).
        clock.xml_units(frames)?;
        clock.xml_units(req.start_frame)?;
        clock.xml_units(end)?;
    }
    let markers = ingest::markers(
        src,
        &crate::file_convert::read_source_chapters(src),
        clock,
        &req.markers,
        frames,
    )?;
    let estimate = req
        .reference
        .as_deref()
        .map(|path| audio_sync::estimate_sync_against_reference(src, path))
        .transpose()?;
    let offset = p
        .audio_offset_ms
        .saturating_add(estimate.as_ref().map_or(0, |a| a.offset_ms));
    let drift = f64::from(p.drift_ppm) + estimate.as_ref().map_or(0., |a| a.drift_ppm);
    if !drift.is_finite() || (1.0 + drift / 1_000_000.0) <= 0.0 {
        return Err("Audio drift produces a non-positive playback clock".into());
    }
    let tracks = routes(&source, p, offset, export)?;
    let mut seq = Sequence {
        clock,
        frames,
        start: req.start_frame,
        width: w,
        height: h,
        markers,
        tracks,
    };
    let mut publication = Publication::default();
    let mut sink = if export {
        None
    } else {
        let mut opts = p.options(w, h, clock)?;
        opts.chapters = ingest::chapters(&seq.markers, clock);
        for (i, track) in seq.tracks.iter().enumerate() {
            let lang = source.audio[track.source_track - 1].language;
            if i == 0 {
                opts.audio_format = Some((track.sample_rate, track.channels));
                opts.primary_audio_name = track.name.clone();
                opts.primary_audio_language = lang;
            } else {
                opts.extra_audio_tracks.push(ExtraAudioTrackConfig {
                    name: track.name.clone(),
                    language: lang,
                    sample_rate: track.sample_rate,
                    channels: track.channels,
                    source: Default::default(),
                });
            }
        }
        let sink = ContainerMediaSink::create(out, opts)?;
        publication.created.push(out.to_owned());
        Some(sink)
    };
    let mut previous = Vec::<u8>::new();
    let mut emitted = 0;
    let detect = p.detect_scenes && sidecars;
    let scene_threshold = usize::try_from(p.scene_threshold.unwrap_or(45)).unwrap_or(45);
    let two_pass = !export && p.rate_control == "vbr_2pass";
    let picture_progress = if two_pass { 0.48 } else { 0.96 };
    let mut pass1_cursors = if !export && !two_pass {
        open_cursors(&source, &seq)?
    } else {
        Vec::new()
    };
    if sink.is_some() || detect {
        let mut decoded = 0;
        source.pictures(src, |i, picture| {
            decoded += 1;
            let end = *source.ends.get(i).ok_or("More pictures than timestamps")?;
            let boundary = if i + 1 == source.ends.len() {
                frames
            } else {
                clock.frame(end, source.scale)?.min(frames)
            };
            let converted;
            let picture = match picture {
                Picture::Vc3(f) if !p.codec.starts_with("prores") && !export => {
                    converted = f.to_yuv420p8();
                    Picture::Planar(&converted.0, &converted.1, &converted.2)
                }
                Picture::ProRes(f) if !p.codec.starts_with("prores") && !export => {
                    converted = f.to_yuv420p_8bit();
                    Picture::Planar(&converted.0, &converted.1, &converted.2)
                }
                original => original,
            };
            let first_frame = emitted;
            while emitted < boundary {
                if let Some(sink) = &mut sink {
                    match picture {
                        Picture::Planar(y, u, v) => sink.push_yuv420p(y, u, v)?,
                        Picture::Vc3(f) => {
                            let planes = f.convert(10, disc_library::time_remap::ChromaSubsampling::Yuv422);
                            sink.push_prores_422(planes.y(), planes.cb(), planes.cr())?;
                        }
                        Picture::ProRes(f) => sink.push_prores_422(&f.y10, &f.cb10, &f.cr10)?,
                    }
                    if !two_pass {
                        audio_stream(&source, &seq, &mut pass1_cursors, drift, sink, emitted)?;
                    }
                }
                emitted += 1;
            }
            if first_frame < boundary && detect {
                let luma;
                let y = match picture {
                    Picture::Planar(y, _, _) => y,
                    Picture::Vc3(f) => {
                        luma = f.to_yuv420p8().0;
                        &luma
                    }
                    Picture::ProRes(f) => {
                        luma = f.y10.iter().map(|&v| (v >> 2) as u8).collect::<Vec<_>>();
                        &luma
                    }
                };
                let gray = analysis::gray_plane(y, w, h, 32, 18);
                if !previous.is_empty() {
                    let change: usize = previous
                        .iter()
                        .zip(&gray)
                        .map(|(a, b)| a.abs_diff(*b) as usize)
                        .sum();
                    if change > gray.len() * scene_threshold {
                        seq.markers.push(Marker {
                            frame: first_frame,
                            end_frame: None,
                            kind: Kind::Scene,
                            label: format!("Scene at frame {first_frame}"),
                        });
                    }
                }
                previous = gray;
            }
            progress(picture_progress * (i + 1) as f32 / source.ends.len() as f32)
        })?;
        if decoded != source.ends.len() || emitted != frames {
            return Err("Decoder did not complete the timeline".into());
        }
    }
    drop(pass1_cursors);
    seq.markers.sort_by_key(|m| m.frame);
    let mut receipt = json!({"media":media,"frames":frames,"rate":clock.fps,"source_frames":source.ends.len(),
        "source_clock":source.scale,"source_ticks":source.ends.last(),"marker_count":seq.markers.len(),"stems":seq.tracks,
        "audio_offset_ms":offset,"drift_ppm":drift,"sync":estimate.map(|e|e.to_json()),
        "scene_detection_applied":detect});
    if let Some(sink) = sink {
        let mut pass2_cursors = if two_pass {
            open_cursors(&source, &seq)?
        } else {
            Vec::new()
        };
        let measured = sink.finish_interleaved(|writer, frame| {
            audio_stream(&source, &seq, &mut pass2_cursors, drift, writer, frame)?;
            progress(0.48 + 0.48 * (frame + 1) as f32 / frames as f32)
        })?;
        receipt["profile"] = json!(p);
        receipt["passes_executed"] = json!(measured.passes_executed);
        receipt["pass1_frames_analyzed"] = json!(measured.pass1_frames_analyzed);
        receipt["achieved_kbps"] = json!(measured.achieved_bitrate_kbps);
    }
    if sidecars {
        write_sidecars(&mut publication, out, &seq, media, &mut receipt, format, p, req)?;
    }
    progress(1.)?;
    publication.created.clear();
    Ok(receipt)
}

#[allow(clippy::too_many_arguments)]
fn run_audio_only(
    src: &Path,
    out: &Path,
    p: &Profile,
    req: &Request,
    source: &Source,
    export: bool,
    sidecars: bool,
    format: ExportFormat,
    mut progress: impl FnMut(f32) -> R<()>,
) -> R<Value> {
    let media = if export { src } else { out };
    let clock = Clock::new(p.cfr.unwrap_or(source.rate), p.drop_frame)?;
    let estimate = req
        .reference
        .as_deref()
        .map(|path| audio_sync::estimate_sync_against_reference(src, path))
        .transpose()?;
    let offset = p
        .audio_offset_ms
        .saturating_add(estimate.as_ref().map_or(0, |a| a.offset_ms));
    let drift = f64::from(p.drift_ppm) + estimate.as_ref().map_or(0., |a| a.drift_ppm);
    if !drift.is_finite() || (1.0 + drift / 1_000_000.0) <= 0.0 {
        return Err("Audio drift produces a non-positive playback clock".into());
    }
    let tracks = routes(source, p, offset, export)?;
    if tracks.is_empty() {
        return Err("No audio tracks in source".into());
    }
    let mut track_out_frames = Vec::with_capacity(tracks.len());
    let mut timeline_secs = 0.0f64;
    for t in &tracks {
        let input = &source.audio[t.source_track - 1];
        let delay = (t.offset_ms as f64 * f64::from(t.sample_rate) / 1000.0).round();
        let slope = f64::from(input.sample_rate)
            / (f64::from(t.sample_rate) * (1.0 + drift / 1_000_000.0));
        let raw_frames = if export && input.total_frames == 0 {
            f64::from(t.sample_rate)
        } else {
            (input.total_frames as f64 / slope) + delay
        };
        if !raw_frames.is_finite() || raw_frames <= 0.0 {
            return Err("Audio offset trims the entire audio track".into());
        }
        let count = raw_frames.round().max(1.0) as usize;
        let secs = count as f64 / f64::from(t.sample_rate.max(1));
        if secs > timeline_secs {
            timeline_secs = secs;
        }
        track_out_frames.push(count);
    }
    if tracks.len() > 1 {
        for (i, t) in tracks.iter().enumerate() {
            let aligned = (timeline_secs * f64::from(t.sample_rate.max(1)))
                .round()
                .max(1.0) as usize;
            if aligned > track_out_frames[i] {
                track_out_frames[i] = aligned;
            }
        }
    }
    let timeline_ms = (timeline_secs * 1000.0).round().max(1.0) as u64;
    let frames = clock.frame(timeline_ms, 1000)?.max(1);
    let end = req
        .start_frame
        .checked_add(frames)
        .ok_or("Timeline frame range overflows 64-bit counter")?;
    if sidecars && format.uses_xml_units() {
        // `xmeml` version 5 integer frame/duration fields are 32-bit (0..=u32::MAX).
        clock.xml_units(frames)?;
        clock.xml_units(req.start_frame)?;
        clock.xml_units(end)?;
    }
    let markers = ingest::markers(
        src,
        &crate::file_convert::read_source_chapters(src),
        clock,
        &req.markers,
        frames,
    )?;
    let seq = Sequence {
        clock,
        frames,
        start: req.start_frame,
        width: 0,
        height: 0,
        markers,
        tracks,
    };
    let mut publication = Publication::default();
    let measured = if export {
        None
    } else {
        let mut opts = p.options(0, 0, clock)?;
        opts.chapters = ingest::chapters(&seq.markers, clock);
        for (i, track) in seq.tracks.iter().enumerate() {
            let lang = source.audio[track.source_track - 1].language;
            if i == 0 {
                opts.audio_format = Some((track.sample_rate, track.channels));
                opts.primary_audio_name = track.name.clone();
                opts.primary_audio_language = lang;
            } else {
                opts.extra_audio_tracks.push(ExtraAudioTrackConfig {
                    name: track.name.clone(),
                    language: lang,
                    sample_rate: track.sample_rate,
                    channels: track.channels,
                    source: Default::default(),
                });
            }
        }
        let mut sink = ContainerMediaSink::create_audio_only(out, opts)?;
        publication.created.push(out.to_owned());
        let mut cursors = open_cursors(source, &seq)?;
        let total_work: usize = track_out_frames.iter().sum::<usize>().max(1);
        let mut done_work = 0usize;
        for (i, ((t, cursor), &end_frames)) in seq
            .tracks
            .iter()
            .zip(cursors.iter_mut())
            .zip(track_out_frames.iter())
            .enumerate()
        {
            let input = &source.audio[t.source_track - 1];
            let delay = (t.offset_ms as f64 * f64::from(t.sample_rate) / 1000.0).round();
            let slope = f64::from(input.sample_rate)
                / (f64::from(t.sample_rate) * (1.0 + drift / 1_000_000.0));
            let mut block = Vec::with_capacity(4096 * t.channels);
            for j in 0..end_frames {
                let pos = (j as f64 - delay) * slope;
                if pos < 0.0 || pos >= input.total_frames as f64 {
                    block.resize(block.len() + t.channels, 0.0);
                } else {
                    let at = pos as usize;
                    let next = (at + 1).min(input.total_frames - 1);
                    cursor.ensure_pair(at, next)?;
                    let f = (pos - at as f64) as f32;
                    for &ch in &t.source_channels {
                        let a = cursor.sample(at, ch);
                        let b = cursor.sample(next, ch);
                        block.push(a + (b - a) * f);
                    }
                }
                if block.len() == 4096 * t.channels || j + 1 == end_frames {
                    let chunk_frames = block.len() / t.channels.max(1);
                    if i == 0 {
                        sink.push_audio_exact(&block)?;
                    } else {
                        sink.push_extra_audio_exact(i - 1, &block)?;
                    }
                    block.clear();
                    done_work = done_work.saturating_add(chunk_frames);
                    progress(0.96 * (done_work as f32 / total_work as f32))?;
                }
            }
        }
        drop(cursors);
        Some(sink.finish_with_telemetry()?)
    };
    let mut receipt = json!({
        "media": media,
        "media_kind": "audio",
        "frames": frames,
        "rate": clock.fps,
        "source_frames": 0,
        "source_clock": source.scale,
        "source_ticks": timeline_ms,
        "audio_frames": track_out_frames[0],
        "audio_sample_rate": seq.tracks[0].sample_rate,
        "audio_channels": seq.tracks[0].channels,
        "marker_count": seq.markers.len(),
        "stems": seq.tracks,
        "audio_offset_ms": offset,
        "drift_ppm": drift,
        "sync": estimate.map(|e| e.to_json()),
        "scene_detection_applied": false
    });
    if let Some(measured) = measured {
        receipt["profile"] = json!(p);
        receipt["passes_executed"] = json!(measured.passes_executed);
        receipt["pass1_frames_analyzed"] = json!(measured.pass1_frames_analyzed);
        receipt["achieved_kbps"] = json!(measured.achieved_bitrate_kbps);
    }
    if sidecars {
        write_sidecars(&mut publication, out, &seq, media, &mut receipt, format, p, req)?;
    }
    progress(1.)?;
    publication.created.clear();
    Ok(receipt)
}
