//! Streaming host media services for two-pass video stabilisation.
//!
//! Supplies bounded-memory, presentation-order frame decoding and streaming
//! rational-timing H.264/container export for MP4, MOV, MKV, and AVI sources
//! while accounting for every live buffer against the active R16 memory budget.

use std::collections::{HashMap, VecDeque};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use disc_library::audio_codecs::{alac, flac, order_english_first, resample_f32, PcmTrack};
use disc_library::memory_budget::{self, AccountedVec, BudgetLease};
use disc_library::video_stabilizer::{
    reduce_rational, FrameReader, ProgramSink, SourceStreamInfo, StreamingHost,
};

use crate::audio_mastering::Soundtrack;
use crate::media_pipeline::{
    aac::{AacEncoder, AacPcmStream},
    color,
    compute::ComputeTopology,
    h264::{BaselineH264Decoder, RealH264Encoder},
    metadata,
    mkv::{self, MkvTrackKind, MkvTrackSpec, MkvWriter},
    mp4::{self, AudioTrackSpec, BudgetedMp4Tracks, Mp4Brand, Mp4Track, Mp4Writer},
    profile::Colour,
    prores,
    source::{self, SourceKind},
    types::MediaTags,
};

type R<T> = Result<T, String>;

const SILENT_AUDIO_SAMPLE_RATE: u32 = 48_000;
const SILENT_AUDIO_CHANNELS: u16 = 2;

fn is_yolo() -> bool {
    memory_budget::shared_config().mode.is_yolo()
}

fn clean_track_name(name: &str) -> String {
    let filtered: String = name.chars().filter(|c| !c.is_control()).collect();
    let trimmed = filtered.trim();
    if trimmed.is_empty()
        || mp4::is_generic_mp4_handler_name(trimmed)
        || metadata::looks_like_provenance(trimmed)
    {
        String::new()
    } else {
        trimmed.to_owned()
    }
}

fn nominal_fps(fps: (u32, u32)) -> u32 {
    let num = u64::from(fps.0.max(1));
    let den = u64::from(fps.1.max(1));
    ((num + den / 2) / den).clamp(1, u64::from(u32::MAX)) as u32
}

/// Computes an exact MP4/MOV `(timescale, default_delta)` pair for a reduced
/// rational frame rate `(num, den)` when the source does not supply its own
/// media clock. Preserves rational ratios like `30000/1001` directly and
/// scales small integer clocks (e.g. `25/1` -> `25000/1000`) for fine tick
/// resolution without rounding.
fn rational_clock(fps: (u32, u32)) -> (u32, u32) {
    let (num, den) = reduce_rational(fps.0, fps.1);
    if num < 1000 {
        if let (Some(ts), Some(delta)) = (num.checked_mul(1000), den.checked_mul(1000)) {
            return (ts, delta);
        }
    }
    (num, den)
}

fn ticks_to_us(ticks: u128, timescale: u32) -> u64 {
    let scale = u128::from(timescale.max(1));
    ((ticks.saturating_mul(1_000_000) + scale / 2) / scale).min(u128::from(u64::MAX)) as u64
}

fn ticks_to_ms(ticks: u128, timescale: u32) -> u64 {
    let scale = u128::from(timescale.max(1));
    ((ticks.saturating_mul(1000) + scale / 2) / scale).min(u128::from(u64::MAX)) as u64
}

fn fps_from_mkv_default_duration_ns(default_dur_ns: u64) -> (u32, u32) {
    // Recognise standard NTSC 1000/1001 rational rates within 2 ns rounding of
    // Matroska's nanosecond DefaultDuration before falling back to exact ratio.
    for (num, den) in [
        (24_000u32, 1001u32),
        (30_000, 1001),
        (48_000, 1001),
        (60_000, 1001),
        (120_000, 1001),
    ] {
        let exact_ns =
            (1_000_000_000u128 * u128::from(den) + u128::from(num) / 2) / u128::from(num);
        if exact_ns.abs_diff(u128::from(default_dur_ns)) <= 2 {
            return (num, den);
        }
    }
    if default_dur_ns <= u64::from(u32::MAX) {
        reduce_rational(1_000_000_000, default_dur_ns as u32)
    } else {
        (1, 1)
    }
}

fn total_output_ticks(info: &SourceStreamInfo, frame_count: usize) -> u128 {
    if info.sample_durations.len() == frame_count && !info.sample_durations.is_empty() {
        info.sample_durations.iter().map(|&d| u128::from(d.max(1))).sum()
    } else {
        (frame_count as u128).saturating_mul(u128::from(info.default_duration.max(1)))
    }
}

fn is_mp4_path(path: &Path) -> bool {
    if path.extension().is_some_and(|ext| {
        ["mp4", "mov", "m4v", "3gp", "3g2"]
            .iter()
            .any(|alias| ext.eq_ignore_ascii_case(alias))
    }) && mp4::inspect_tracks_streaming(path).is_ok()
    {
        return true;
    }
    matches!(source::detect(path), Ok(SourceKind::Mp4))
}

fn is_avi_path(path: &Path) -> bool {
    let Ok(mut file) = File::open(path) else {
        return false;
    };
    let mut header = [0u8; 12];
    file.read_exact(&mut header).is_ok() && &header[..4] == b"RIFF" && &header[8..12] == b"AVI "
}

fn is_mkv_path(path: &Path) -> bool {
    let Ok(mut file) = File::open(path) else {
        return false;
    };
    let mut header = [0u8; 4];
    file.read_exact(&mut header).is_ok() && header == [0x1A, 0x45, 0xDF, 0xA3]
}

// ---------------------------------------------------------------------------
// Streaming MP4 / MOV Reader
// ---------------------------------------------------------------------------

enum Mp4DecoderKind {
    Avc(BaselineH264Decoder),
    Hevc(crate::legacy_footage::hevc::dec::HvccStreamDecoder),
    V210(disc_library::time_remap::ColorMetadata),
    Yuv16(
        disc_library::time_remap::ChromaSubsampling,
        disc_library::time_remap::ColorMetadata,
    ),
    B64a,
    ProRes,
    Png,
}

fn mp4_color_meta(video: &Mp4Track) -> disc_library::time_remap::ColorMetadata {
    video
        .color_nclx
        .map(|(p, t, m, f)| disc_library::time_remap::ColorMetadata {
            primaries: p,
            transfer_characteristics: t,
            matrix_coefficients: m,
            full_range: f,
        })
        .unwrap_or_else(disc_library::time_remap::ColorMetadata::bt709)
}

fn open_mp4_decoder(video: &Mp4Track) -> R<Mp4DecoderKind> {
    match video.codec.as_str() {
        "avc1" | "avc3" => Ok(Mp4DecoderKind::Avc(BaselineH264Decoder::from_avcc(
            &video.avcc_record,
        )?)),
        "hvc1" | "hev1" => Ok(Mp4DecoderKind::Hevc(
            crate::legacy_footage::hevc::dec::HvccStreamDecoder::from_hvcc(&video.avcc_record)?,
        )),
        "v210" => Ok(Mp4DecoderKind::V210(mp4_color_meta(video))),
        "b64a" => Ok(Mp4DecoderKind::B64a),
        "apch" | "apcn" | "apcs" | "apco" => Ok(Mp4DecoderKind::ProRes),
        "png " => Ok(Mp4DecoderKind::Png),
        other => {
            if let Some(chroma) = crate::footage::yuv16_chroma_for_fourcc(other.as_bytes()) {
                Ok(Mp4DecoderKind::Yuv16(chroma, mp4_color_meta(video)))
            } else {
                Err(format!("Video codec {other} is not decodable"))
            }
        }
    }
}

fn probe_mp4(path: &Path) -> R<SourceStreamInfo> {
    let yolo = is_yolo();
    let tracks = mp4::read_tracks_budgeted(path, yolo)?;
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or_else(|| format!("The source at {} carries no video track", path.display()))?;
    // Validate that the video codec is supported before Pass 1 starts.
    let _ = open_mp4_decoder(video)?;
    let width = video.width as usize;
    let height = video.height as usize;
    if video.timescale == 0
        || video.sizes.is_empty()
        || video.sample_durations.len() != video.sizes.len()
        || video.sample_durations.iter().any(|&d| d == 0)
    {
        return Err("The movie has an invalid picture clock".into());
    }

    let has_ctts = video.composition_offsets.iter().any(|&o| o != 0);
    let uniform_raw = video
        .sample_durations
        .iter()
        .all(|&d| d == video.sample_delta && d > 0);

    let (fps, default_duration, sample_durations) = if uniform_raw && !has_ctts {
        (
            reduce_rational(video.timescale, video.sample_delta),
            video.sample_delta,
            Vec::new(),
        )
    } else {
        let mut order: AccountedVec<(i128, usize)> = AccountedVec::try_with_exact_capacity(
            video.sizes.len(),
            "video_stabilizer:probe_order",
            "presentation order table",
            yolo,
        )?;
        let mut decode_tick = 0i128;
        for (index, &delta) in video.sample_durations.iter().enumerate() {
            let offset = video
                .composition_offsets
                .get(index)
                .copied()
                .unwrap_or(0) as i128;
            order.push((decode_tick + offset, index))?;
            decode_tick += i128::from(delta);
        }
        let total_ticks = decode_tick;
        order.sort_unstable();
        let first_pts = order.as_slice().first().map_or(0, |e| e.0);
        let end_pts = first_pts + total_ticks;

        let mut pres_durations = Vec::with_capacity(order.len());
        for i in 0..order.len() {
            let (pts, target) = order.as_slice()[i];
            let next_pts = order.as_slice().get(i + 1).map_or(end_pts, |e| e.0);
            let raw = next_pts - pts;
            let dur = if raw > 0 {
                u32::try_from(raw).unwrap_or(u32::MAX)
            } else {
                video
                    .sample_durations
                    .get(target)
                    .copied()
                    .filter(|&d| d > 0)
                    .unwrap_or(video.sample_delta.max(1))
            };
            pres_durations.push(dur);
        }
        let first_dur = pres_durations.first().copied().unwrap_or(video.sample_delta.max(1));
        let all_equal = pres_durations.iter().all(|&d| d == first_dur);
        if all_equal {
            (
                reduce_rational(video.timescale, first_dur),
                first_dur,
                Vec::new(),
            )
        } else {
            let sum_ticks: u128 = pres_durations.iter().map(|&d| u128::from(d)).sum();
            let mut num = u128::from(video.timescale) * (pres_durations.len() as u128);
            let mut den = sum_ticks.max(1);
            let (mut a, mut b) = (num, den);
            while b != 0 {
                (a, b) = (b, a % b);
            }
            num /= a.max(1);
            den /= a.max(1);
            while num > u128::from(u32::MAX) || den > u128::from(u32::MAX) {
                num = (num / 2).max(1);
                den = (den / 2).max(1);
            }
            (
                (num as u32, den as u32),
                first_dur,
                pres_durations,
            )
        }
    };

    let audio_track_count = tracks.iter().filter(|t| &t.handler == b"soun").count();
    Ok(SourceStreamInfo {
        width,
        height,
        fps,
        timescale: video.timescale,
        default_duration,
        sample_durations,
        audio_track_count,
    })
}

struct Mp4FrameReader {
    source_path: PathBuf,
    file: File,
    tracks: BudgetedMp4Tracks,
    video_track_idx: usize,
    width: usize,
    height: usize,
    frame_count: usize,
    decoder: Mp4DecoderKind,
    _decoder_lease: BudgetLease,
    order: Option<AccountedVec<usize>>,
    display_index: usize,
    next_decode: usize,
    sample_buf: Vec<u8>,
    sample_buf_lease: BudgetLease,
    pending_avc: HashMap<usize, (Vec<u8>, BudgetLease)>,
    ready_hevc: VecDeque<(Vec<u8>, BudgetLease)>,
    yolo: bool,
}

impl Mp4FrameReader {
    fn open(path: &Path) -> R<Self> {
        let yolo = is_yolo();
        let tracks = mp4::read_tracks_budgeted(path, yolo)?;
        let video_track_idx = tracks
            .iter()
            .position(|t| t.is_video())
            .ok_or_else(|| format!("The source at {} carries no video track", path.display()))?;
        let video = &tracks[video_track_idx];
        let width = video.width as usize;
        let height = video.height as usize;
        let frame_count = video.sizes.len();
        let decoder = open_mp4_decoder(video)?;
        let pixels = (width as u64)
            .checked_mul(height as u64)
            .ok_or("MP4 picture dimensions overflow")?;
        let decoder_bytes = pixels
            .checked_mul(match decoder {
                Mp4DecoderKind::Hevc(_) => 24,
                Mp4DecoderKind::Avc(_) => 12,
                _ => 8,
            })
            .ok_or("Decoder working-set byte count overflows")?;
        let decoder_lease = BudgetLease::reserve("video_stabilizer:mp4_decoder", decoder_bytes, yolo)?;

        let has_ctts = video.composition_offsets.iter().any(|&o| o != 0);
        let order = if has_ctts {
            let mut pairs: AccountedVec<(i128, usize)> = AccountedVec::try_with_exact_capacity(
                frame_count,
                "video_stabilizer:mp4_order_pairs",
                "presentation order pairs",
                yolo,
            )?;
            let mut tick = 0i128;
            for (index, &delta) in video.sample_durations.iter().enumerate() {
                let offset = video.composition_offsets.get(index).copied().unwrap_or(0) as i128;
                pairs.push((tick + offset, index))?;
                tick += i128::from(delta);
            }
            pairs.sort_unstable();
            let mut indices: AccountedVec<usize> = AccountedVec::try_with_exact_capacity(
                frame_count,
                "video_stabilizer:mp4_order",
                "presentation order indices",
                yolo,
            )?;
            for &(_, idx) in pairs.as_slice() {
                indices.push(idx)?;
            }
            Some(indices)
        } else {
            None
        };

        let file = File::open(path).map_err(|e| format!("Cannot read {}: {e}", path.display()))?;
        Ok(Self {
            source_path: path.to_path_buf(),
            file,
            tracks,
            video_track_idx,
            width,
            height,
            frame_count,
            decoder,
            _decoder_lease: decoder_lease,
            order,
            display_index: 0,
            next_decode: 0,
            sample_buf: Vec::new(),
            sample_buf_lease: BudgetLease::empty(),
            pending_avc: HashMap::new(),
            ready_hevc: VecDeque::new(),
            yolo,
        })
    }

    fn read_sample_leased(&mut self, sample_index: usize) -> R<()> {
        let video = &self.tracks[self.video_track_idx];
        let needed = video.sizes.get(sample_index).copied().unwrap_or(0) as u64;
        if needed > self.sample_buf.capacity() as u64 {
            self.sample_buf_lease
                .resize("video_stabilizer:mp4_sample_buf", needed, self.yolo)?;
        }
        mp4::read_sample_into(&mut self.file, video, sample_index, &mut self.sample_buf)?;
        self.sample_buf_lease.resize(
            "video_stabilizer:mp4_sample_buf",
            self.sample_buf.capacity() as u64,
            self.yolo,
        )?;
        Ok(())
    }
}

impl FrameReader for Mp4FrameReader {
    fn next_frame(&mut self) -> R<Option<Vec<u8>>> {
        if self.display_index >= self.frame_count {
            return Ok(None);
        }
        let target = self
            .order
            .as_ref()
            .map_or(self.display_index, |ord| ord.as_slice()[self.display_index]);
        self.display_index += 1;

        match &mut self.decoder {
            Mp4DecoderKind::Avc(_) => {
                while self.next_decode <= target {
                    let idx = self.next_decode;
                    self.read_sample_leased(idx)?;
                    let Mp4DecoderKind::Avc(avc) = &mut self.decoder else {
                        unreachable!()
                    };
                    let decoded = avc.decode_avcc_sample(&self.sample_buf)?;
                    if decoded.width != self.width || decoded.height != self.height {
                        return Err("H.264 picture dimensions differ from the track".into());
                    }
                    let rgb = color::yuv420p_to_rgb24(
                        &decoded.y,
                        &decoded.u,
                        &decoded.v,
                        decoded.width,
                        decoded.height,
                    )?;
                    self.next_decode += 1;
                    if idx == target && self.pending_avc.is_empty() {
                        return Ok(Some(rgb));
                    }
                    let lease = BudgetLease::reserve(
                        "video_stabilizer:mp4_reorder",
                        rgb.capacity() as u64,
                        self.yolo,
                    )?;
                    self.pending_avc.insert(idx, (rgb, lease));
                }
                let (rgb, _lease) = self
                    .pending_avc
                    .remove(&target)
                    .ok_or_else(|| "The source video is missing a picture".to_owned())?;
                Ok(Some(rgb))
            }
            Mp4DecoderKind::Hevc(_) => {
                while self.ready_hevc.is_empty() && self.next_decode < self.frame_count {
                    let idx = self.next_decode;
                    self.read_sample_leased(idx)?;
                    let Mp4DecoderKind::Hevc(hevc) = &mut self.decoder else {
                        unreachable!()
                    };
                    let pics = hevc.push_signal(&self.sample_buf)?;
                    self.next_decode += 1;
                    for signal in pics {
                        if signal.width != self.width || signal.height != self.height {
                            return Err("HEVC picture dimensions differ from the track".into());
                        }
                        let rgb = hevc_signal_to_rgb24(&signal)?;
                        let lease = BudgetLease::reserve(
                            "video_stabilizer:hevc_reorder",
                            rgb.capacity() as u64,
                            self.yolo,
                        )?;
                        self.ready_hevc.push_back((rgb, lease));
                    }
                }
                if self.ready_hevc.is_empty() {
                    let Mp4DecoderKind::Hevc(hevc) = &mut self.decoder else {
                        unreachable!()
                    };
                    for signal in hevc.flush_signal() {
                        if signal.width != self.width || signal.height != self.height {
                            return Err("HEVC picture dimensions differ from the track".into());
                        }
                        let rgb = hevc_signal_to_rgb24(&signal)?;
                        let lease = BudgetLease::reserve(
                            "video_stabilizer:hevc_reorder",
                            rgb.capacity() as u64,
                            self.yolo,
                        )?;
                        self.ready_hevc.push_back((rgb, lease));
                    }
                }
                let (rgb, _lease) = self
                    .ready_hevc
                    .pop_front()
                    .ok_or_else(|| "The source video is missing a picture".to_owned())?;
                Ok(Some(rgb))
            }
            Mp4DecoderKind::V210(color_meta) => {
                let meta = *color_meta;
                self.read_sample_leased(target)?;
                let yuv = crate::footage::unpack_v210(&self.sample_buf, self.width, self.height, meta)?;
                Ok(Some(yuv.to_rgb24()))
            }
            Mp4DecoderKind::Yuv16(chroma, color_meta) => {
                let (ch, meta) = (*chroma, *color_meta);
                self.read_sample_leased(target)?;
                let yuv =
                    crate::footage::unpack_yuv16(&self.sample_buf, self.width, self.height, ch, meta)?;
                Ok(Some(yuv.to_rgb24()))
            }
            Mp4DecoderKind::B64a => {
                self.read_sample_leased(target)?;
                let pic = crate::footage::unpack_b64a(&self.sample_buf, self.width, self.height)?;
                Ok(Some(pic.to_rgb24()))
            }
            Mp4DecoderKind::ProRes => {
                self.read_sample_leased(target)?;
                let decoded = prores::decode_prores_frame(&self.sample_buf)?;
                if decoded.width != self.width || decoded.height != self.height {
                    return Err("ProRes picture dimensions differ from the track".into());
                }
                let meta = disc_library::time_remap::ColorMetadata {
                    primaries: u16::from(decoded.color.primaries),
                    transfer_characteristics: u16::from(decoded.color.transfer),
                    matrix_coefficients: u16::from(decoded.color.matrix),
                    full_range: false,
                };
                let yuv = disc_library::time_remap::YuvPicture::new(
                    decoded.width as u32,
                    decoded.height as u32,
                    10,
                    disc_library::time_remap::ChromaSubsampling::Yuv422,
                    meta,
                    decoded.y10,
                    decoded.cb10,
                    decoded.cr10,
                    None,
                )
                .map_err(|e| e.to_string())?;
                Ok(Some(yuv.to_rgb24()))
            }
            Mp4DecoderKind::Png => {
                self.read_sample_leased(target)?;
                let (frame, _) =
                    crate::color_scopes::decode_still_picture(&self.source_path, &self.sample_buf, false)?;
                if frame.width != self.width || frame.height != self.height {
                    return Err("PNG picture dimensions differ from the track".into());
                }
                let mut rgb = vec![0u8; self.width * self.height * 3];
                for i in 0..self.width * self.height {
                    rgb[i * 3] = (frame.red[i] >> 8) as u8;
                    rgb[i * 3 + 1] = (frame.green[i] >> 8) as u8;
                    rgb[i * 3 + 2] = (frame.blue[i] >> 8) as u8;
                }
                Ok(Some(rgb))
            }
        }
    }
}

fn hevc_signal_to_rgb24(signal: &crate::legacy_footage::hevc::SignalPicture) -> R<Vec<u8>> {
    let shift = signal.depth.saturating_sub(8);
    let y8: Vec<u8> = signal
        .y
        .iter()
        .map(|&v| ((u32::from(v) + ((1u32 << shift) >> 1)) >> shift).min(255) as u8)
        .collect();
    let u8p: Vec<u8> = signal
        .u
        .iter()
        .map(|&v| ((u32::from(v) + ((1u32 << shift) >> 1)) >> shift).min(255) as u8)
        .collect();
    let v8p: Vec<u8> = signal
        .v
        .iter()
        .map(|&v| ((u32::from(v) + ((1u32 << shift) >> 1)) >> shift).min(255) as u8)
        .collect();
    color::yuv420p_to_rgb24(&y8, &u8p, &v8p, signal.width, signal.height)
}

// ---------------------------------------------------------------------------
// Streaming AVI Reader (DIB, v210, YUV16, AVCC H.264)
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct AviHeaderInfo {
    video_index: usize,
    width: usize,
    height: usize,
    top_down: bool,
    depth: u16,
    fps: (u32, u32),
    codec: AviVideoCodec,
    expected_bytes: Option<usize>,
    movi_start: u64,
    movi_end: u64,
    audio_stream_count: usize,
}

#[derive(Clone)]
enum AviVideoCodec {
    Dib,
    V210,
    Yuv16(disc_library::time_remap::ChromaSubsampling),
    Avcc(Vec<u8>),
}

fn read_u16_le(data: &[u8], off: usize) -> R<u16> {
    Ok(u16::from_le_bytes(
        data.get(off..off + 2)
            .ok_or("Truncated AVI field")?
            .try_into()
            .map_err(|_| "Truncated AVI field")?,
    ))
}

fn read_u32_le(data: &[u8], off: usize) -> R<u32> {
    Ok(u32::from_le_bytes(
        data.get(off..off + 4)
            .ok_or("Truncated AVI field")?
            .try_into()
            .map_err(|_| "Truncated AVI field")?,
    ))
}

fn avi_walk_chunks(
    file: &mut File,
    start: u64,
    end: u64,
    mut visit: impl FnMut(&mut File, &[u8; 4], u64, u64) -> R<()>,
) -> R<()> {
    let mut pos = start;
    while pos + 8 <= end {
        file.seek(SeekFrom::Start(pos)).map_err(|e| e.to_string())?;
        let mut hdr = [0u8; 8];
        file.read_exact(&mut hdr).map_err(|e| e.to_string())?;
        let size = u64::from(u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]));
        let data_start = pos + 8;
        let data_end = data_start.checked_add(size).ok_or("AVI chunk size overflow")?;
        pos = data_end
            .checked_add(size & 1)
            .ok_or("AVI chunk padding overflow")?;
        if data_end > end {
            return Err("AVI chunk exceeds its parent".into());
        }
        let tag: [u8; 4] = [hdr[0], hdr[1], hdr[2], hdr[3]];
        visit(file, &tag, data_start, data_end)?;
    }
    Ok(())
}

fn parse_avi_headers(path: &Path) -> R<Option<AviHeaderInfo>> {
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    let file_len = file.metadata().map_err(|e| e.to_string())?.len();
    if file_len < 12 {
        return Ok(None);
    }
    let mut riff = [0u8; 12];
    file.read_exact(&mut riff).map_err(|e| e.to_string())?;
    if &riff[..4] != b"RIFF" || &riff[8..12] != b"AVI " {
        return Ok(None);
    }
    let riff_end = (8u64 + u64::from(read_u32_le(&riff, 4)?)).min(file_len);

    struct AviStreamHdr {
        kind: [u8; 4],
        handler: [u8; 4],
        scale: u32,
        rate: u32,
        format: Vec<u8>,
    }

    let mut streams: Vec<AviStreamHdr> = Vec::new();
    let mut movi_span: Option<(u64, u64)> = None;

    avi_walk_chunks(&mut file, 12, riff_end, |file, tag, start, end| {
        if tag != b"LIST" || end - start < 4 {
            return Ok(());
        }
        file.seek(SeekFrom::Start(start)).map_err(|e| e.to_string())?;
        let mut kind = [0u8; 4];
        file.read_exact(&mut kind).map_err(|e| e.to_string())?;
        let body_start = start + 4;
        if &kind == b"hdrl" {
            avi_walk_chunks(file, body_start, end, |file, sub_tag, s_start, s_end| {
                if sub_tag != b"LIST" || s_end - s_start < 4 {
                    return Ok(());
                }
                file.seek(SeekFrom::Start(s_start))
                    .map_err(|e| e.to_string())?;
                let mut sub_kind = [0u8; 4];
                file.read_exact(&mut sub_kind).map_err(|e| e.to_string())?;
                if &sub_kind != b"strl" {
                    return Ok(());
                }
                let mut stream = AviStreamHdr {
                    kind: [0; 4],
                    handler: [0; 4],
                    scale: 0,
                    rate: 0,
                    format: Vec::new(),
                };
                avi_walk_chunks(file, s_start + 4, s_end, |file, c_tag, c_start, c_end| {
                    match c_tag {
                        b"strh" if c_end - c_start >= 32 => {
                            file.seek(SeekFrom::Start(c_start))
                                .map_err(|e| e.to_string())?;
                            let mut buf = [0u8; 32];
                            file.read_exact(&mut buf).map_err(|e| e.to_string())?;
                            stream.kind.copy_from_slice(&buf[..4]);
                            stream.handler.copy_from_slice(&buf[4..8]);
                            stream.scale = read_u32_le(&buf, 20)?;
                            stream.rate = read_u32_le(&buf, 24)?;
                        }
                        b"strf" => {
                            let len = (c_end - c_start).min(65536) as usize;
                            file.seek(SeekFrom::Start(c_start))
                                .map_err(|e| e.to_string())?;
                            let mut buf = vec![0u8; len];
                            file.read_exact(&mut buf).map_err(|e| e.to_string())?;
                            stream.format = buf;
                        }
                        _ => {}
                    }
                    Ok(())
                })?;
                streams.push(stream);
                Ok(())
            })?;
        } else if &kind == b"movi" && movi_span.is_none() {
            movi_span = Some((body_start, end));
        }
        Ok(())
    })?;

    let Some((movi_start, movi_end)) = movi_span else {
        return Ok(None);
    };
    let Some(video_index) = streams.iter().position(|s| s.kind == *b"vids") else {
        return Ok(None);
    };
    let video = &streams[video_index];
    if video.format.len() < 40 || video.scale == 0 || video.rate == 0 {
        return Ok(None);
    }
    let width = read_u32_le(&video.format, 4)? as usize;
    let raw_height = read_u32_le(&video.format, 8)? as i32;
    let height = raw_height.unsigned_abs() as usize;
    let depth = read_u16_le(&video.format, 14)?;
    let bitmap: [u8; 4] = video
        .format
        .get(16..20)
        .and_then(|s| s.try_into().ok())
        .unwrap_or([0; 4]);
    if width == 0 || height == 0 {
        return Ok(None);
    }

    let (codec, expected_bytes) = if matches!(&video.handler, b"v210" | b"V210")
        || matches!(&bitmap, b"v210" | b"V210")
    {
        let expected = width
            .div_ceil(48)
            .checked_mul(128)
            .and_then(|r| r.checked_mul(height))
            .ok_or("AVI v210 picture size overflow")?;
        (AviVideoCodec::V210, Some(expected))
    } else if let Some(chroma) = crate::footage::yuv16_chroma_for_fourcc(&video.handler)
        .or_else(|| crate::footage::yuv16_chroma_for_fourcc(&bitmap))
    {
        let bpp = match chroma {
            disc_library::time_remap::ChromaSubsampling::Yuv420 => 3,
            disc_library::time_remap::ChromaSubsampling::Yuv422 => 4,
            disc_library::time_remap::ChromaSubsampling::Yuv444 => 6,
        };
        let expected = width
            .checked_mul(height)
            .and_then(|p| p.checked_mul(bpp))
            .ok_or("AVI YUV16 picture size overflow")?;
        (AviVideoCodec::Yuv16(chroma), Some(expected))
    } else if matches!(&video.handler, b"H264" | b"h264" | b"AVC1" | b"avc1") {
        let header_len = read_u32_le(&video.format, 0)? as usize;
        let Some(config) = video.format.get(header_len..) else {
            return Ok(None);
        };
        if config.first() != Some(&1) {
            // Annex-B AVI falls back to budgeted legacy reader.
            return Ok(None);
        }
        (AviVideoCodec::Avcc(config.to_vec()), None)
    } else if (video.handler == [0; 4] || video.handler == *b"DIB ")
        && bitmap == [0; 4]
        && matches!(depth, 24 | 32)
    {
        let bpp = usize::from(depth / 8);
        let stride = width
            .checked_mul(bpp)
            .and_then(|r| r.checked_add(3))
            .ok_or("AVI DIB row overflow")?
            & !3;
        let expected = stride
            .checked_mul(height)
            .ok_or("AVI DIB frame size overflow")?;
        (AviVideoCodec::Dib, Some(expected))
    } else {
        // Other legacy AVI codecs fall back to budgeted legacy reader.
        return Ok(None);
    };

    let audio_stream_count = streams.iter().filter(|s| s.kind == *b"auds").count();
    Ok(Some(AviHeaderInfo {
        video_index,
        width,
        height,
        top_down: raw_height < 0,
        depth,
        fps: reduce_rational(video.rate, video.scale),
        codec,
        expected_bytes,
        movi_start,
        movi_end,
        audio_stream_count,
    }))
}

fn avi_dib_to_rgb24(data: &[u8], width: usize, height: usize, depth: u16, top_down: bool) -> R<Vec<u8>> {
    let pixel_bytes = usize::from(depth / 8);
    let stride = (width * pixel_bytes + 3) & !3;
    let needed = stride * height;
    if data.len() < needed {
        return Err("Truncated AVI DIB frame".into());
    }
    let mut rgb = vec![0u8; width * height * 3];
    for y in 0..height {
        let src_y = if top_down { y } else { height - 1 - y };
        for x in 0..width {
            let i = src_y * stride + x * pixel_bytes;
            let o = (y * width + x) * 3;
            rgb[o] = data[i + 2];
            rgb[o + 1] = data[i + 1];
            rgb[o + 2] = data[i];
        }
    }
    Ok(rgb)
}

struct AviFrameReader {
    file: File,
    info: AviHeaderInfo,
    spans: AccountedVec<(u64, usize)>,
    cursor: usize,
    avc_decoder: Option<BaselineH264Decoder>,
    _decoder_lease: BudgetLease,
    packet_buf: Vec<u8>,
    packet_lease: BudgetLease,
    yolo: bool,
}

impl AviFrameReader {
    fn open(path: &Path, info: AviHeaderInfo) -> R<Self> {
        let yolo = is_yolo();
        let mut file = File::open(path).map_err(|e| e.to_string())?;
        let mut spans: AccountedVec<(u64, usize)> =
            AccountedVec::new("video_stabilizer:avi_index", yolo);
        let target_index = info.video_index;
        let expected = info.expected_bytes;

        fn collect_movi(
            file: &mut File,
            start: u64,
            end: u64,
            target_index: usize,
            expected: Option<usize>,
            spans: &mut AccountedVec<(u64, usize)>,
        ) -> R<()> {
            avi_walk_chunks(file, start, end, |file, tag, c_start, c_end| {
                if tag == b"LIST" && c_end - c_start >= 4 {
                    file.seek(SeekFrom::Start(c_start))
                        .map_err(|e| e.to_string())?;
                    let mut kind = [0u8; 4];
                    file.read_exact(&mut kind).map_err(|e| e.to_string())?;
                    if &kind == b"rec " {
                        collect_movi(file, c_start + 4, c_end, target_index, expected, spans)?;
                    }
                    return Ok(());
                }
                let idx = std::str::from_utf8(&tag[..2])
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok());
                if idx == Some(target_index) && (&tag[2..] == b"db" || &tag[2..] == b"dc") {
                    let raw_len = usize::try_from(c_end - c_start)
                        .map_err(|_| "AVI frame size overflows address space")?;
                    if raw_len == 0 || expected.is_some_and(|need| raw_len < need) {
                        return Err("Truncated AVI video frame".into());
                    }
                    let read_len = expected.unwrap_or(raw_len);
                    spans.push((c_start, read_len))?;
                }
                Ok(())
            })
        }

        collect_movi(
            &mut file,
            info.movi_start,
            info.movi_end,
            target_index,
            expected,
            &mut spans,
        )?;

        let avc_decoder = match &info.codec {
            AviVideoCodec::Avcc(cfg) => Some(BaselineH264Decoder::from_avcc(cfg)?),
            _ => None,
        };
        let decoder_bytes = if avc_decoder.is_some() {
            (info.width as u64).saturating_mul(info.height as u64).saturating_mul(12)
        } else {
            0
        };
        let decoder_lease =
            BudgetLease::reserve("video_stabilizer:avi_decoder", decoder_bytes, yolo)?;

        Ok(Self {
            file,
            info,
            spans,
            cursor: 0,
            avc_decoder,
            _decoder_lease: decoder_lease,
            packet_buf: Vec::new(),
            packet_lease: BudgetLease::empty(),
            yolo,
        })
    }
}

impl FrameReader for AviFrameReader {
    fn next_frame(&mut self) -> R<Option<Vec<u8>>> {
        let Some(&(offset, len)) = self.spans.as_slice().get(self.cursor) else {
            return Ok(None);
        };
        self.cursor += 1;
        if len as u64 > self.packet_buf.capacity() as u64 {
            self.packet_lease
                .resize("video_stabilizer:avi_packet", len as u64, self.yolo)?;
        }
        self.packet_buf.resize(len, 0);
        self.packet_lease.resize(
            "video_stabilizer:avi_packet",
            self.packet_buf.capacity() as u64,
            self.yolo,
        )?;
        self.file
            .seek(SeekFrom::Start(offset))
            .map_err(|e| e.to_string())?;
        self.file
            .read_exact(&mut self.packet_buf)
            .map_err(|e| e.to_string())?;

        match &self.info.codec {
            AviVideoCodec::Dib => avi_dib_to_rgb24(
                &self.packet_buf,
                self.info.width,
                self.info.height,
                self.info.depth,
                self.info.top_down,
            )
            .map(Some),
            AviVideoCodec::V210 => {
                let yuv = crate::footage::unpack_v210(
                    &self.packet_buf,
                    self.info.width,
                    self.info.height,
                    disc_library::time_remap::ColorMetadata::bt709(),
                )?;
                Ok(Some(yuv.to_rgb24()))
            }
            AviVideoCodec::Yuv16(chroma) => {
                let yuv = crate::footage::unpack_yuv16(
                    &self.packet_buf,
                    self.info.width,
                    self.info.height,
                    *chroma,
                    disc_library::time_remap::ColorMetadata::bt709(),
                )?;
                Ok(Some(yuv.to_rgb24()))
            }
            AviVideoCodec::Avcc(_) => {
                let dec = self
                    .avc_decoder
                    .as_mut()
                    .ok_or("AVI AVC decoder missing")?;
                let pic = dec.decode_avcc_sample(&self.packet_buf)?;
                if (pic.width, pic.height) != (self.info.width, self.info.height) {
                    return Err("AVI AVC picture dimensions differ from header".into());
                }
                color::yuv420p_to_rgb24(&pic.y, &pic.u, &pic.v, pic.width, pic.height).map(Some)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Budgeted MKV Streaming Decoder & General Budgeted Fallback
// ---------------------------------------------------------------------------

struct MkvAvcFrameReader {
    packets: VecDeque<mkv::MkvPacket>,
    packets_lease: BudgetLease,
    decoder: BaselineH264Decoder,
    _decoder_lease: BudgetLease,
    width: usize,
    height: usize,
    yolo: bool,
}

impl MkvAvcFrameReader {
    fn try_open(path: &Path) -> R<Option<(SourceStreamInfo, Self)>> {
        let yolo = is_yolo();
        let file_len = fs::metadata(path).map_err(|e| e.to_string())?.len();
        let file_lease = BudgetLease::reserve("video_stabilizer:mkv_file", file_len, yolo)?;
        let Some(video) = mkv::extract_mkv_video(path)? else {
            return Ok(None);
        };
        if video.codec_id != "V_MPEG4/ISO/AVC" || video.codec_private.is_empty() {
            return Ok(None);
        }
        let demux = mkv::read_mkv_media(path)?;
        let audio_track_count = demux
            .tracks
            .iter()
            .filter(|t| t.track_type == 2)
            .count();
        let default_dur_ns = demux
            .tracks
            .iter()
            .find(|t| t.track_type == 1 && t.codec_id == "V_MPEG4/ISO/AVC")
            .map(|t| t.default_duration_ns)
            .unwrap_or(0);
        drop(demux);
        drop(file_lease);

        let width = video.width as usize;
        let height = video.height as usize;
        let fps = if default_dur_ns > 0 {
            fps_from_mkv_default_duration_ns(default_dur_ns)
        } else {
            reduce_rational(video.fps.0.max(1), video.fps.1.max(1))
        };
        let (timescale, default_duration) = rational_clock(fps);
        let decoder = BaselineH264Decoder::from_avcc(&video.codec_private)?;
        let decoder_bytes = (width as u64)
            .saturating_mul(height as u64)
            .saturating_mul(12);
        let decoder_lease =
            BudgetLease::reserve("video_stabilizer:mkv_decoder", decoder_bytes, yolo)?;

        let packet_bytes: u64 = video
            .packets
            .iter()
            .map(|p| p.data.capacity() as u64 + std::mem::size_of::<mkv::MkvPacket>() as u64)
            .sum();
        let packets_lease =
            BudgetLease::reserve("video_stabilizer:mkv_packets", packet_bytes, yolo)?;
        let info = SourceStreamInfo {
            width,
            height,
            fps,
            timescale,
            default_duration,
            sample_durations: Vec::new(),
            audio_track_count,
        };
        Ok(Some((
            info,
            Self {
                packets: VecDeque::from(video.packets),
                packets_lease,
                decoder,
                _decoder_lease: decoder_lease,
                width,
                height,
                yolo,
            },
        )))
    }
}

impl FrameReader for MkvAvcFrameReader {
    fn next_frame(&mut self) -> R<Option<Vec<u8>>> {
        let Some(pkt) = self.packets.pop_front() else {
            self.packets_lease.release();
            return Ok(None);
        };
        let remaining: u64 = self
            .packets
            .iter()
            .map(|p| p.data.capacity() as u64 + std::mem::size_of::<mkv::MkvPacket>() as u64)
            .sum();
        let _ = self
            .packets_lease
            .resize("video_stabilizer:mkv_packets", remaining, self.yolo);
        let pic = self.decoder.decode_avcc_sample(&pkt.data)?;
        if pic.width != self.width || pic.height != self.height {
            return Err("MKV AVC picture dimensions differ from track".into());
        }
        color::yuv420p_to_rgb24(&pic.y, &pic.u, &pic.v, pic.width, pic.height).map(Some)
    }
}

struct BudgetedFallbackReader {
    frames: VecDeque<Vec<u8>>,
    lease: BudgetLease,
    yolo: bool,
}

impl BudgetedFallbackReader {
    fn open(path: &Path) -> R<(SourceStreamInfo, Self)> {
        let yolo = is_yolo();
        let file_len = fs::metadata(path).map_err(|e| e.to_string())?.len();
        let mut lease = BudgetLease::reserve("video_stabilizer:fallback_read", file_len, yolo)?;
        let clip = crate::footage::read(path)?;
        let audio_track_count = clip.audio.len();
        let fps = reduce_rational(clip.fps.0.max(1), clip.fps.1.max(1));
        let (timescale, default_duration) = rational_clock(fps);
        let info = SourceStreamInfo {
            width: clip.width,
            height: clip.height,
            fps,
            timescale,
            default_duration,
            sample_durations: Vec::new(),
            audio_track_count,
        };
        drop(clip.audio);
        let live_bytes: u64 = clip.frames.iter().map(|f| f.capacity() as u64).sum();
        lease.resize("video_stabilizer:fallback_frames", live_bytes, yolo)?;
        Ok((
            info,
            Self {
                frames: VecDeque::from(clip.frames),
                lease,
                yolo,
            },
        ))
    }
}

impl FrameReader for BudgetedFallbackReader {
    fn next_frame(&mut self) -> R<Option<Vec<u8>>> {
        let frame = self.frames.pop_front();
        let live_bytes: u64 = self.frames.iter().map(|f| f.capacity() as u64).sum();
        let _ = self
            .lease
            .resize("video_stabilizer:fallback_frames", live_bytes, self.yolo);
        Ok(frame)
    }
}

// ---------------------------------------------------------------------------
// Audio Loading (only when passthrough / streaming silence is not used)
// ---------------------------------------------------------------------------

fn read_source_audio_budgeted(path: &Path, yolo: bool) -> R<(Vec<Soundtrack>, BudgetLease)> {
    let file_len = fs::metadata(path).map_err(|e| e.to_string())?.len();
    let mut lease = BudgetLease::reserve("video_stabilizer:audio_read", file_len, yolo)?;
    let mut tracks = if is_mp4_path(path) {
        read_mp4_audio_only(path, yolo)?
    } else if is_avi_path(path) {
        crate::legacy_footage::read_avi_audio_only(path)?
    } else {
        let clip = crate::footage::read(path)?;
        clip.audio
    };
    for tr in &mut tracks {
        tr.name = clean_track_name(&tr.name);
    }
    order_english_first(
        &mut tracks,
        |t| t.language,
        |t| t.channels,
        |t| t.name.as_str(),
    );
    let live_bytes: u64 = tracks
        .iter()
        .map(|t| (t.samples.capacity() as u64).saturating_mul(std::mem::size_of::<f32>() as u64))
        .sum();
    lease.resize("video_stabilizer:audio_pcm", live_bytes, yolo)?;
    Ok((tracks, lease))
}

fn read_mp4_audio_only(path: &Path, yolo: bool) -> R<Vec<Soundtrack>> {
    let tracks = mp4::read_tracks_budgeted(path, yolo)?;
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    let mut sound_tracks: Vec<&Mp4Track> =
        tracks.iter().filter(|t| &t.handler == b"soun").collect();
    sound_tracks.sort_by_key(|track| {
        let english = track.language.eq_ignore_ascii_case(b"eng");
        match (english, track.enabled) {
            (true, true) => 0,
            (true, false) => 1,
            (false, true) => 2,
            (false, false) => 3,
        }
    });
    let mut out = Vec::with_capacity(sound_tracks.len());
    for track in sound_tracks {
        let mut sound = if track.codec == "mp4a" {
            let (rate, channels) =
                crate::media_pipeline::aac_lc::validate_aac_lc_config(track.aac_config())?;
            let mut samples = Vec::with_capacity(track.sizes.len());
            for index in 0..track.sizes.len() {
                samples.push(mp4::read_sample(&mut file, track, index)?);
            }
            let pcm = if rate == 48_000 {
                crate::media_pipeline::aac_lc::decode_audio(&samples, usize::from(channels))?
            } else {
                crate::media_pipeline::aac_lc::decode_audio_with_rate(
                    &samples,
                    usize::from(channels),
                    rate,
                )?
            };
            Soundtrack::new(rate, usize::from(channels), pcm)
        } else if track.codec == "alac" {
            let mut samples = Vec::with_capacity(track.sizes.len());
            for index in 0..track.sizes.len() {
                samples.push(mp4::read_sample(&mut file, track, index)?);
            }
            let decoded = alac::decode_alac_packets(&track.alac_cookie, &samples)?;
            Soundtrack::new(decoded.sample_rate, decoded.channels, decoded.samples)
        } else {
            // Fall back to unified audio reader for AC-3/PCM/MP2/MP3 in MP4.
            let prog = crate::audio_io::read_media(path)?;
            return Ok(prog.audio);
        };
        sound.language = track.language;
        sound.name = clean_track_name(&track.name);
        out.push(sound);
    }
    Ok(out)
}

fn soundtrack_to_pcm(s: &Soundtrack) -> PcmTrack {
    PcmTrack {
        sample_rate: s.sample_rate,
        channels: s.channels,
        samples: s.samples.clone(),
        language: s.language,
        name: clean_track_name(&s.name),
    }
}

// ---------------------------------------------------------------------------
// Streaming MP4 / MOV Output Sink
// ---------------------------------------------------------------------------

enum IsoAudioPlan {
    /// Video-only source: synthesize exact-duration stereo 48 kHz AAC silence
    /// in 1024-sample streaming blocks (4 KB stack buffer, zero PCM allocation).
    SilentAac {
        track_index: usize,
        encoder: AacEncoder,
        total_samples_per_channel: u64,
    },
    /// MP4/MOV source with compatible audio and default audio bitrate: copy
    /// compressed packets one sample at a time without decoding to PCM.
    Mp4Passthrough {
        source_path: PathBuf,
        tracks: BudgetedMp4Tracks,
        source_track_indices: Vec<usize>,
        out_track_indices: Vec<usize>,
    },
    /// Re-encoded AAC/ALAC audio tracks (budgeted PCM dropped after encoding).
    DecodedTracks {
        tracks: Vec<Soundtrack>,
        _pcm_lease: BudgetLease,
        out_track_indices: Vec<usize>,
        prefer_alac: bool,
        audio_bitrate_kbps: u32,
    },
}

struct IsoStreamingSink {
    writer: Mp4Writer,
    encoder: RealH264Encoder,
    topology: ComputeTopology,
    width: usize,
    height: usize,
    timescale: u32,
    default_duration: u32,
    sample_durations: Vec<u32>,
    frame_index: usize,
    pts_ticks: u128,
    audio_plan: IsoAudioPlan,
    _working_lease: BudgetLease,
    yolo: bool,
}

impl IsoStreamingSink {
    #[allow(clippy::too_many_arguments)]
    fn open(
        source: &Path,
        output: &Path,
        info: &SourceStreamInfo,
        frame_count: usize,
        bitrate_kbps: u32,
        audio_bitrate_kbps: u32,
        workers: usize,
        brand: Mp4Brand,
    ) -> R<Self> {
        let yolo = is_yolo();
        let fps = reduce_rational(info.fps.0, info.fps.1);
        let nominal = nominal_fps(fps);
        let timescale = info.timescale.max(1);
        let default_duration = info.default_duration.max(1);

        // Account for encoder reconstruction buffers + per-frame YUV420p conversion.
        let pixels = (info.width as u64)
            .checked_mul(info.height as u64)
            .ok_or("Output picture dimensions overflow")?;
        let encoder_working_bytes = pixels
            .checked_mul(12)
            .ok_or("Encoder working memory overflows")?;
        let working_lease =
            BudgetLease::reserve("video_stabilizer:h264_encoder", encoder_working_bytes, yolo)?;

        let mut encoder = RealH264Encoder::new(info.width, info.height, nominal, bitrate_kbps);
        encoder.set_frame_rate(fps.0, fps.1);
        let mut topology = crate::media_pipeline::active_topology(false);
        topology.default_workers = workers.max(1);

        let mut writer = Mp4Writer::create(
            output,
            info.width as u32,
            info.height as u32,
            nominal,
            &MediaTags::default(),
            &[],
        )?;
        writer.set_brand(brand);
        writer.set_yolo(yolo)?;
        writer.set_video_codec(*b"avc1", *b"avcC", encoder.avcc_record());
        writer.set_picture_rate(timescale, default_duration)?;

        let prefer_alac = matches!(brand, Mp4Brand::QuickTime);
        let audio_plan = if info.audio_track_count == 0 {
            let br = if audio_bitrate_kbps == 0 {
                192
            } else {
                audio_bitrate_kbps
            };
            let aac = AacEncoder::new(SILENT_AUDIO_SAMPLE_RATE, SILENT_AUDIO_CHANNELS, br);
            let asc = aac.audio_specific_config();
            let track_index = writer.add_audio(AudioTrackSpec::aac(
                "Silent audio",
                *b"eng",
                SILENT_AUDIO_SAMPLE_RATE,
                SILENT_AUDIO_CHANNELS,
                asc,
            ));
            let total_ticks = total_output_ticks(info, frame_count);
            let total_samples = ((total_ticks
                .saturating_mul(u128::from(SILENT_AUDIO_SAMPLE_RATE))
                + u128::from(timescale) / 2)
                / u128::from(timescale))
            .max(1) as u64;
            IsoAudioPlan::SilentAac {
                track_index,
                encoder: aac,
                total_samples_per_channel: total_samples,
            }
        } else if audio_bitrate_kbps == 0 && is_mp4_path(source) {
            let tracks = mp4::read_tracks_budgeted(source, yolo)?;
            let mut src_indices: Vec<usize> = tracks
                .iter()
                .enumerate()
                .filter(|(_, t)| &t.handler == b"soun")
                .map(|(i, _)| i)
                .collect();
            src_indices.sort_by_key(|&i| {
                let track = &tracks[i];
                let english = track.language.eq_ignore_ascii_case(b"eng");
                match (english, track.enabled) {
                    (true, true) => 0,
                    (true, false) => 1,
                    (false, true) => 2,
                    (false, false) => 3,
                }
            });
            let can_passthrough = !src_indices.is_empty()
                && src_indices.iter().all(|&i| {
                    let t = &tracks[i];
                    match t.codec.as_str() {
                        "mp4a" => !t.aac_config().is_empty(),
                        "ac-3" => true,
                        "alac" => !t.alac_cookie.is_empty(),
                        _ => false,
                    }
                });
            if can_passthrough {
                let mut out_indices = Vec::with_capacity(src_indices.len());
                for &src_i in &src_indices {
                    let track = &tracks[src_i];
                    let name = clean_track_name(&track.name);
                    let spec = match track.codec.as_str() {
                        "mp4a" => {
                            let asc = if track.audio_specific_config != [0, 0] {
                                track.audio_specific_config
                            } else {
                                let raw = track.aac_config();
                                [raw[0], raw[1]]
                            };
                            AudioTrackSpec::aac(
                                &name,
                                track.language,
                                track.sample_rate.max(1),
                                track.channels.max(1),
                                asc,
                            )
                        }
                        "ac-3" => AudioTrackSpec::ac3(
                            &name,
                            track.language,
                            track.sample_rate.max(1),
                            track.channels.max(1),
                        ),
                        "alac" => AudioTrackSpec::alac(
                            &name,
                            track.language,
                            track.sample_rate.max(1),
                            track.channels.max(1),
                            track.alac_cookie.clone(),
                        ),
                        _ => unreachable!(),
                    };
                    let out_idx = writer.add_audio(spec);
                    if track.start_delay_ms > 0 {
                        writer.set_audio_lead_ms(out_idx, track.start_delay_ms);
                    }
                    if track.media_start > 0 {
                        writer.set_audio_media_start(out_idx, track.media_start)?;
                    }
                    out_indices.push(out_idx);
                }
                IsoAudioPlan::Mp4Passthrough {
                    source_path: source.to_path_buf(),
                    tracks,
                    source_track_indices: src_indices,
                    out_track_indices: out_indices,
                }
            } else {
                drop(tracks);
                build_decoded_iso_audio_plan(
                    &mut writer,
                    source,
                    prefer_alac,
                    audio_bitrate_kbps,
                    yolo,
                )?
            }
        } else {
            build_decoded_iso_audio_plan(
                &mut writer,
                source,
                prefer_alac,
                audio_bitrate_kbps,
                yolo,
            )?
        };

        Ok(Self {
            writer,
            encoder,
            topology,
            width: info.width,
            height: info.height,
            timescale,
            default_duration,
            sample_durations: info.sample_durations.clone(),
            frame_index: 0,
            pts_ticks: 0,
            audio_plan,
            _working_lease: working_lease,
            yolo,
        })
    }
}

fn build_decoded_iso_audio_plan(
    writer: &mut Mp4Writer,
    source: &Path,
    prefer_alac: bool,
    audio_bitrate_kbps: u32,
    yolo: bool,
) -> R<IsoAudioPlan> {
    let (tracks, pcm_lease) = read_source_audio_budgeted(source, yolo)?;
    let mut out_indices = Vec::with_capacity(tracks.len());
    for tr in &tracks {
        let name = clean_track_name(&tr.name);
        let use_alac = prefer_alac || !matches!(tr.channels, 1 | 2 | 3 | 4 | 5 | 6 | 8);
        if use_alac {
            let probe_pcm = PcmTrack {
                sample_rate: tr.sample_rate,
                channels: tr.channels,
                samples: Vec::new(),
                language: tr.language,
                name: name.clone(),
            };
            let (cookie, _) = alac::encode_alac_packets(&probe_pcm)?;
            let idx = writer.add_audio(AudioTrackSpec::alac(
                &name,
                tr.language,
                tr.sample_rate,
                tr.channels as u16,
                cookie,
            ));
            out_indices.push(idx);
        } else {
            let rate = AacEncoder::nearest_sample_rate(tr.sample_rate);
            let br = if audio_bitrate_kbps == 0 {
                (tr.channels as u32 * 96).max(128)
            } else {
                audio_bitrate_kbps
            };
            let enc = AacEncoder::new(rate, tr.channels as u16, br);
            let asc = enc.audio_specific_config();
            let idx = writer.add_audio(AudioTrackSpec::aac(
                &name,
                tr.language,
                rate,
                tr.channels as u16,
                asc,
            ));
            writer.set_audio_frame_samples(idx, 1024);
            out_indices.push(idx);
        }
    }
    Ok(IsoAudioPlan::DecodedTracks {
        tracks,
        _pcm_lease: pcm_lease,
        out_track_indices: out_indices,
        prefer_alac,
        audio_bitrate_kbps,
    })
}

impl ProgramSink for IsoStreamingSink {
    fn write_frame(&mut self, rgb: &[u8]) -> R<()> {
        let (y, u, v) = color::rgb24_to_yuv420p(rgb, self.width, self.height)?;
        let time_us = ticks_to_us(self.pts_ticks, self.timescale);
        let (encoded, _) = self.encoder.try_encode_yuv420p(
            &self.topology,
            &y,
            &u,
            &v,
            time_us,
            self.frame_index == 0,
        )?;
        self.writer
            .write_video_sample_at(&encoded.avcc_sample, encoded.keyframe, 0)?;
        let dur = self
            .sample_durations
            .get(self.frame_index)
            .copied()
            .filter(|&d| d > 0)
            .unwrap_or(self.default_duration);
        self.pts_ticks = self.pts_ticks.saturating_add(u128::from(dur));
        self.frame_index += 1;
        Ok(())
    }

    fn finish(mut self: Box<Self>) -> R<()> {
        if !self.sample_durations.is_empty() && self.sample_durations.len() == self.frame_index {
            self.writer
                .set_video_durations_budgeted(&self.sample_durations, self.yolo)?;
        }
        match self.audio_plan {
            IsoAudioPlan::SilentAac {
                track_index,
                encoder,
                total_samples_per_channel,
            } => {
                let mut stream = AacPcmStream::new(encoder);
                let zeros = [0i16; 1024 * 2];
                let mut remaining = total_samples_per_channel;
                while remaining > 0 {
                    let take = remaining.min(1024) as usize;
                    let frames = stream.push(&zeros[..1024 * 2]);
                    if let Some(pkt) = frames.into_iter().next() {
                        self.writer.write_audio_sample_with_duration(
                            track_index,
                            &pkt.data,
                            take as u32,
                        )?;
                    }
                    remaining -= take as u64;
                }
            }
            IsoAudioPlan::Mp4Passthrough {
                source_path,
                tracks,
                source_track_indices,
                out_track_indices,
            } => {
                let mut input = File::open(&source_path)
                    .map_err(|e| format!("Cannot read {}: {e}", source_path.display()))?;
                let mut buf = Vec::new();
                let mut buf_lease = BudgetLease::empty();
                for (src_idx, out_idx) in
                    source_track_indices.into_iter().zip(out_track_indices)
                {
                    let track = &tracks[src_idx];
                    let default_spf = match track.codec.as_str() {
                        "ac-3" => 1536,
                        "alac" => 4096,
                        _ => 1024,
                    };
                    let fallback = track.sample_delta.max(default_spf);
                    for sample_idx in 0..track.sizes.len() {
                        let need = track.sizes[sample_idx] as u64;
                        if need > buf.capacity() as u64 {
                            buf_lease.resize("video_stabilizer:audio_pkt", need, self.yolo)?;
                        }
                        mp4::read_sample_into(&mut input, track, sample_idx, &mut buf)?;
                        buf_lease.resize(
                            "video_stabilizer:audio_pkt",
                            buf.capacity() as u64,
                            self.yolo,
                        )?;
                        if track.codec == "mp4a" {
                            mp4::clean_aac_sample(&mut buf)?;
                        }
                        let dur = track
                            .sample_durations
                            .get(sample_idx)
                            .copied()
                            .filter(|&d| d > 0)
                            .unwrap_or(fallback);
                        self.writer
                            .write_audio_sample_with_duration(out_idx, &buf, dur)?;
                    }
                }
            }
            IsoAudioPlan::DecodedTracks {
                tracks,
                _pcm_lease,
                out_track_indices,
                prefer_alac,
                audio_bitrate_kbps,
            } => {
                for (tr, out_idx) in tracks.into_iter().zip(out_track_indices) {
                    let use_alac =
                        prefer_alac || !matches!(tr.channels, 1 | 2 | 3 | 4 | 5 | 6 | 8);
                    if use_alac {
                        let pcm = soundtrack_to_pcm(&tr);
                        let (_cookie, packets) = alac::encode_alac_packets(&pcm)?;
                        for (pkt, frame_samples) in packets {
                            self.writer.write_audio_sample_with_duration(
                                out_idx,
                                &pkt,
                                frame_samples.max(1),
                            )?;
                        }
                    } else {
                        let rate = AacEncoder::nearest_sample_rate(tr.sample_rate);
                        let samples = if rate != tr.sample_rate {
                            resample_f32(&tr.samples, tr.channels, tr.sample_rate, rate)
                        } else {
                            tr.samples
                        };
                        let br = if audio_bitrate_kbps == 0 {
                            (tr.channels as u32 * 96).max(128)
                        } else {
                            audio_bitrate_kbps
                        };
                        let enc = AacEncoder::new(rate, tr.channels as u16, br);
                        let mut stream = AacPcmStream::new(enc);
                        let chunk_len = 1024 * tr.channels;
                        let mut i16_chunk = Vec::with_capacity(chunk_len);
                        for slice in samples.chunks(chunk_len) {
                            i16_chunk.clear();
                            for &s in slice {
                                i16_chunk.push((f64::from(s.clamp(-1.0, 1.0)) * 32767.0).round() as i16);
                            }
                            for frame in stream.push(&i16_chunk) {
                                self.writer.write_audio_sample(out_idx, &frame.data)?;
                            }
                        }
                        for frame in stream.finish() {
                            self.writer.write_audio_sample(out_idx, &frame.data)?;
                        }
                    }
                }
            }
        }
        self.writer.finish()
    }
}

// ---------------------------------------------------------------------------
// Streaming MKV Output Sink
// ---------------------------------------------------------------------------

struct PreparedMkvAudioTrack {
    track_number: u64,
    packets: VecDeque<(u64, Vec<u8>)>, // (pts_ms, data)
}

enum MkvAudioState {
    SilentAac {
        track_number: u64,
        stream: AacPcmStream,
        written_samples: u64,
        total_samples: u64,
    },
    Prepared {
        tracks: Vec<PreparedMkvAudioTrack>,
        _lease: BudgetLease,
    },
}

struct MkvStreamingSink {
    writer: MkvWriter,
    encoder: RealH264Encoder,
    topology: ComputeTopology,
    width: usize,
    height: usize,
    timescale: u32,
    default_duration: u32,
    sample_durations: Vec<u32>,
    frame_index: usize,
    pts_ticks: u128,
    audio: MkvAudioState,
    _working_lease: BudgetLease,
}

impl MkvStreamingSink {
    #[allow(clippy::too_many_arguments)]
    fn open(
        source: &Path,
        output: &Path,
        info: &SourceStreamInfo,
        frame_count: usize,
        bitrate_kbps: u32,
        audio_bitrate_kbps: u32,
        workers: usize,
    ) -> R<Self> {
        let yolo = is_yolo();
        let fps = reduce_rational(info.fps.0, info.fps.1);
        let nominal = nominal_fps(fps);
        let timescale = info.timescale.max(1);
        let default_duration = info.default_duration.max(1);

        let pixels = (info.width as u64)
            .checked_mul(info.height as u64)
            .ok_or("MKV output picture dimensions overflow")?;
        let working_lease = BudgetLease::reserve(
            "video_stabilizer:mkv_encoder",
            pixels.saturating_mul(12),
            yolo,
        )?;

        let mut encoder = RealH264Encoder::new(info.width, info.height, nominal, bitrate_kbps);
        encoder.set_frame_rate(fps.0, fps.1);
        let mut topology = crate::media_pipeline::active_topology(false);
        topology.default_workers = workers.max(1);

        let default_duration_ns =
            ((1_000_000_000u128 * u128::from(fps.1) + u128::from(fps.0) / 2) / u128::from(fps.0))
                as u64;
        let mut specs = vec![MkvTrackSpec {
            track_number: 1,
            codec_id: "V_MPEG4/ISO/AVC".to_owned(),
            codec_private: encoder.avcc_record(),
            language: *b"und",
            name: String::new(),
            default_track: true,
            kind: MkvTrackKind::Video {
                width: info.width as u32,
                height: info.height as u32,
                default_duration_ns,
                colour: Colour::default(),
                bits_per_channel: 8,
            },
        }];

        let audio = if info.audio_track_count == 0 {
            let br = if audio_bitrate_kbps == 0 {
                192
            } else {
                audio_bitrate_kbps
            };
            let aac = AacEncoder::new(SILENT_AUDIO_SAMPLE_RATE, SILENT_AUDIO_CHANNELS, br);
            let asc = aac.audio_specific_config().to_vec();
            specs.push(MkvTrackSpec {
                track_number: 2,
                codec_id: "A_AAC".to_owned(),
                codec_private: asc,
                language: *b"eng",
                name: "Silent audio".to_owned(),
                default_track: true,
                kind: MkvTrackKind::Audio {
                    sample_rate: SILENT_AUDIO_SAMPLE_RATE,
                    channels: SILENT_AUDIO_CHANNELS,
                },
            });
            let total_ticks = total_output_ticks(info, frame_count);
            let total_samples = ((total_ticks
                .saturating_mul(u128::from(SILENT_AUDIO_SAMPLE_RATE))
                + u128::from(timescale) / 2)
                / u128::from(timescale))
            .max(1) as u64;
            MkvAudioState::SilentAac {
                track_number: 2,
                stream: AacPcmStream::new(aac),
                written_samples: 0,
                total_samples,
            }
        } else {
            let (tracks, pcm_lease) = read_source_audio_budgeted(source, yolo)?;
            let mut prepared = Vec::with_capacity(tracks.len());
            let mut total_pkt_bytes = 0u64;
            for (i, tr) in tracks.into_iter().enumerate() {
                let track_number = (i + 2) as u64;
                let pcm = soundtrack_to_pcm(&tr);
                let (codec_private, frames) = flac::encode_flac_packets(&pcm)?;
                specs.push(MkvTrackSpec {
                    track_number,
                    codec_id: "A_FLAC".to_owned(),
                    codec_private,
                    language: tr.language,
                    name: clean_track_name(&tr.name),
                    default_track: i == 0,
                    kind: MkvTrackKind::Audio {
                        sample_rate: tr.sample_rate.max(1),
                        channels: tr.channels.max(1) as u16,
                    },
                });
                let rate = u64::from(tr.sample_rate.max(1));
                let mut pos = 0u64;
                let mut queue = VecDeque::with_capacity(frames.len());
                for (data, frame_samples) in frames {
                    let pts_ms = (pos.saturating_mul(1000)) / rate;
                    pos = pos.saturating_add(u64::from(frame_samples));
                    total_pkt_bytes = total_pkt_bytes.saturating_add(data.capacity() as u64);
                    queue.push_back((pts_ms, data));
                }
                prepared.push(PreparedMkvAudioTrack {
                    track_number,
                    packets: queue,
                });
            }
            drop(pcm_lease);
            let pkt_lease =
                BudgetLease::reserve("video_stabilizer:mkv_audio_pkts", total_pkt_bytes, yolo)?;
            MkvAudioState::Prepared {
                tracks: prepared,
                _lease: pkt_lease,
            }
        };

        let writer = MkvWriter::create(output, "", &specs)?;
        Ok(Self {
            writer,
            encoder,
            topology,
            width: info.width,
            height: info.height,
            timescale,
            default_duration,
            sample_durations: info.sample_durations.clone(),
            frame_index: 0,
            pts_ticks: 0,
            audio,
            _working_lease: working_lease,
        })
    }

    fn flush_audio_up_to(&mut self, up_to_ms: u64, flush_all: bool) -> R<()> {
        match &mut self.audio {
            MkvAudioState::SilentAac {
                track_number,
                stream,
                written_samples,
                total_samples,
            } => {
                let zeros = [0i16; 1024 * 2];
                while *written_samples < *total_samples {
                    let next_ms =
                        (*written_samples * 1000) / u64::from(SILENT_AUDIO_SAMPLE_RATE);
                    if !flush_all && next_ms > up_to_ms {
                        break;
                    }
                    let take = (*total_samples - *written_samples).min(1024);
                    let frames = stream.push(&zeros);
                    if let Some(pkt) = frames.into_iter().next() {
                        self.writer
                            .write_block(*track_number, next_ms, true, &pkt.data)?;
                    }
                    *written_samples += take;
                }
            }
            MkvAudioState::Prepared { tracks, .. } => {
                for tr in tracks.iter_mut() {
                    while let Some(&(pts_ms, _)) = tr.packets.front() {
                        if !flush_all && pts_ms > up_to_ms {
                            break;
                        }
                        let (pts, data) = tr.packets.pop_front().unwrap();
                        self.writer.write_block(tr.track_number, pts, true, &data)?;
                    }
                }
            }
        }
        Ok(())
    }
}

impl ProgramSink for MkvStreamingSink {
    fn write_frame(&mut self, rgb: &[u8]) -> R<()> {
        let (y, u, v) = color::rgb24_to_yuv420p(rgb, self.width, self.height)?;
        let time_us = ticks_to_us(self.pts_ticks, self.timescale);
        let pts_ms = ticks_to_ms(self.pts_ticks, self.timescale);
        let (encoded, _) = self.encoder.try_encode_yuv420p(
            &self.topology,
            &y,
            &u,
            &v,
            time_us,
            self.frame_index == 0,
        )?;
        self.flush_audio_up_to(pts_ms, false)?;
        self.writer
            .write_block(1, pts_ms, encoded.keyframe, &encoded.avcc_sample)?;
        let dur = self
            .sample_durations
            .get(self.frame_index)
            .copied()
            .filter(|&d| d > 0)
            .unwrap_or(self.default_duration);
        self.pts_ticks = self.pts_ticks.saturating_add(u128::from(dur));
        self.frame_index += 1;
        Ok(())
    }

    fn finish(mut self: Box<Self>) -> R<()> {
        self.flush_audio_up_to(u64::MAX, true)?;
        let total_ms = ticks_to_ms(self.pts_ticks, self.timescale).max(1);
        self.writer.finish(Some(total_ms))
    }
}

// ---------------------------------------------------------------------------
// Host Registration
// ---------------------------------------------------------------------------

struct DiscLibraryStabilizerHost;

impl StreamingHost for DiscLibraryStabilizerHost {
    fn probe(&self, source: &Path) -> R<SourceStreamInfo> {
        if is_mp4_path(source) {
            return probe_mp4(source);
        }
        if is_avi_path(source) {
            if let Some(info) = parse_avi_headers(source)? {
                let (timescale, default_duration) = rational_clock(info.fps);
                return Ok(SourceStreamInfo {
                    width: info.width,
                    height: info.height,
                    fps: info.fps,
                    timescale,
                    default_duration,
                    sample_durations: Vec::new(),
                    audio_track_count: info.audio_stream_count,
                });
            }
        }
        if is_mkv_path(source) {
            if let Some((info, _reader)) = MkvAvcFrameReader::try_open(source)? {
                return Ok(info);
            }
        }
        let (info, _reader) = BudgetedFallbackReader::open(source)?;
        Ok(info)
    }

    fn open_reader(&self, source: &Path) -> R<Box<dyn FrameReader>> {
        if is_mp4_path(source) {
            return Ok(Box::new(Mp4FrameReader::open(source)?));
        }
        if is_avi_path(source) {
            if let Some(info) = parse_avi_headers(source)? {
                return Ok(Box::new(AviFrameReader::open(source, info)?));
            }
        }
        if is_mkv_path(source) {
            if let Some((_info, reader)) = MkvAvcFrameReader::try_open(source)? {
                return Ok(Box::new(reader));
            }
        }
        let (_info, reader) = BudgetedFallbackReader::open(source)?;
        Ok(Box::new(reader))
    }

    fn open_sink(
        &self,
        source: &Path,
        output: &Path,
        info: &SourceStreamInfo,
        frame_count: usize,
        bitrate_kbps: u32,
        audio_bitrate_kbps: u32,
        workers: usize,
    ) -> R<Box<dyn ProgramSink>> {
        let ext = output
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .unwrap_or_default();
        match ext.as_str() {
            "mp4" => Ok(Box::new(IsoStreamingSink::open(
                source,
                output,
                info,
                frame_count,
                bitrate_kbps,
                audio_bitrate_kbps,
                workers,
                Mp4Brand::Isom,
            )?)),
            "mov" => Ok(Box::new(IsoStreamingSink::open(
                source,
                output,
                info,
                frame_count,
                bitrate_kbps,
                audio_bitrate_kbps,
                workers,
                Mp4Brand::QuickTime,
            )?)),
            "mkv" => Ok(Box::new(MkvStreamingSink::open(
                source,
                output,
                info,
                frame_count,
                bitrate_kbps,
                audio_bitrate_kbps,
                workers,
            )?)),
            other => Err(format!(
                "The output {} carries .{other}, which is not one of mp4, mov, mkv",
                output.display()
            )),
        }
    }
}

pub fn register_host() {
    disc_library::video_stabilizer::register_streaming_host(Box::new(DiscLibraryStabilizerHost));
}
