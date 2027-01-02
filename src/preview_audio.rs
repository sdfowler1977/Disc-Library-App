//! Preview sound travels through the same bounded queue as the pictures.
//! Only the active transport owns an output device. A replaced decoder has
//! no reference to it and cannot play stale samples after a seek or wrap.

use crate::audio_mastering::{self, Soundtrack};
use crate::media_pipeline::{
    aac_lc, mp4,
    source::{detect, SourceKind},
};
use crate::playback_loops::{frame_at, wav_layout, WavLayout};
use disc_os_ffi::audio_out::AudioOutputSink;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

type R<T> = Result<T, String>;

pub struct Block {
    pub samples: Vec<i16>,
    rate: u32,
    channels: u16,
}

impl Block {
    /// Show the actual sample envelope when the source has no picture.
    pub fn waveform(&self) -> Vec<u32> {
        let mut pixels = vec![0x231d17; 640 * 360];
        let frames = self.samples.len() / usize::from(self.channels);
        for x in 0..640 {
            let from = x * frames / 640 * usize::from(self.channels);
            let to = ((x + 1) * frames).div_ceil(640) * usize::from(self.channels);
            let window = &self.samples[from..to];
            let top = i32::from(*window.iter().max().unwrap_or(&0)).max(0);
            let bottom = i32::from(*window.iter().min().unwrap_or(&0)).min(0);
            for y in 180 - top * 160 / 32768..=180 - bottom * 160 / 32768 {
                pixels[y as usize * 640 + x] = 0xbfc475;
            }
        }
        pixels
    }
}

#[derive(Default)]
pub struct PreviewAudio {
    pub sink: Option<AudioOutputSink>,
    pub samples: u64,
    pub peak: u32,
    pub recent_peak: u32,
    pub error: Option<String>,
    pub enabled: bool,
}

impl PreviewAudio {
    pub fn play(&mut self, block: Block) {
        if block.samples.is_empty() {
            return;
        }
        let sink = self
            .sink
            .get_or_insert_with(|| AudioOutputSink::open_device(block.rate, self.enabled));
        sink.write_pcm_i16(&block.samples, block.rate, block.channels);
        self.recent_peak = block
            .samples
            .iter()
            .map(|v| u32::from(v.unsigned_abs()))
            .max()
            .unwrap_or(0);
        self.samples = self.samples.saturating_add(block.samples.len() as u64);
        self.peak = self.peak.max(self.recent_peak);
    }

    pub fn pause(&mut self) {
        if let Some(output) = &mut self.sink {
            output.pause_and_flush();
        }
        self.recent_peak = 0;
    }

    pub fn db(peak: u32) -> f32 {
        if peak == 0 {
            -96.0
        } else {
            20.0 * (peak as f32 / 32768.0).log10()
        }
    }

    pub fn label(&self) -> String {
        if self.error.is_some() {
            return "Audio unavailable".into();
        }
        let Some(output) = &self.sink else {
            return "No audio".into();
        };
        let mode = if output.stats().hardware_active {
            "Audio"
        } else {
            "Meter"
        };
        let level = Self::db(self.recent_peak);
        format!("{mode} {level:.1} dBFS")
    }
}

/// Absolute sample positions avoid accumulating a rounding error when the
/// picture and audio clocks do not divide evenly. A packet can straddle both
/// marks. Retain its unused suffix until the next presentation interval.
pub struct Reader {
    rate: u32,
    channels: u16,
    next_packet: Box<dyn FnMut() -> R<Vec<i16>>>,
    packet: Vec<i16>,
    packet_start: i128,
    cursor: usize,
    eof: bool,
    pub audio_only: bool,
    pub duration_ms: u64,
}

fn quantize(input: &[f32]) -> Vec<i16> {
    input
        .iter()
        .map(|&v| (v * 32768.0).round() as i16)
        .collect()
}

impl Reader {
    fn new(
        rate: u32,
        channels: u16,
        start: u64,
        packet_start: i128,
        next: impl FnMut() -> R<Vec<i16>> + 'static,
    ) -> R<Self> {
        if rate == 0 || channels == 0 {
            return Err("Invalid preview sample format".into());
        }
        Ok(Self {
            rate,
            channels,
            next_packet: Box::new(next),
            packet: Vec::new(),
            packet_start,
            cursor: frame_at(start, rate),
            eof: false,
            audio_only: false,
            duration_ms: 0,
        })
    }

    fn wave(mut file: File, layout: WavLayout, start: u64) -> R<Self> {
        let stride = audio_mastering::wave_sample_stride(layout.code, layout.bits)?;
        let first = frame_at(start, layout.rate).min(layout.total_frames);
        let offset = layout.data_off + first * layout.frame_bytes;
        file.seek(SeekFrom::Start(offset as u64))
            .map_err(|e| e.to_string())?;
        let mut frames = layout.total_frames - first;
        let mut reader = Self::new(
            layout.rate,
            layout.channels,
            start,
            first as i128,
            move || {
                let count = frames.min((65_536 / layout.frame_bytes).max(1));
                let mut bytes = vec![0; count * layout.frame_bytes];
                file.read_exact(&mut bytes).map_err(|e| e.to_string())?;
                let mut decoded = Vec::with_capacity(count * usize::from(layout.channels));
                audio_mastering::decode_samples_into(
                    &bytes,
                    usize::from(layout.channels),
                    layout.bits,
                    layout.code,
                    stride,
                    &mut decoded,
                    &mut None,
                );
                frames -= count;
                Ok(quantize(&decoded))
            },
        )?;
        reader.audio_only = true;
        reader.duration_ms = layout.total_frames as u64 * 1000 / u64::from(layout.rate);
        Ok(reader)
    }

    fn movie(path: &Path, start: u64, budget: Option<u64>) -> R<Option<Self>> {
        let tracks = mp4::read_tracks_budgeted(
            path,
            crate::memory_budget::effective_config().mode.is_yolo(),
        )?;
        let Some((index, track)) = tracks
            .iter()
            .enumerate()
            .filter(|(_, t)| t.is_audio())
            .min_by_key(|(_, t)| (!t.language.eq_ignore_ascii_case(b"eng"), !t.enabled))
        else {
            return Ok(None);
        };
        let only = !tracks.iter().any(|t| t.is_video());
        let scale = i128::from(track.timescale.max(1));
        let shift = |rate| {
            let rate = i128::from(rate);
            i128::from(track.edit_delay_ticks) * rate / i128::from(track.movie_timescale.max(1))
                - i128::from(track.media_start) * rate / scale
        };
        if track.codec != "mp4a" {
            let (sound, _, _) = crate::footage::read_mp4_audio_track(path, 0, budget)?;
            return Self::decoded(sound, start, only, shift(track.sample_rate)).map(Some);
        }
        let (rate, channels) = aac_lc::validate_aac_lc_config(track.aac_config())?;
        let mut decoder = aac_lc::AacLcStreamDecoder::new(usize::from(channels), rate)?;
        let mut file = File::open(path).map_err(|e| e.to_string())?;
        // One preceding access unit initializes the overlap-add history.
        let offset = shift(rate);
        let desired = (frame_at(start, rate) as i128 - offset).max(0);
        let mut packet = (desired as usize / 1024).saturating_sub(1);
        let position = offset + (packet as i128 * 1024);
        let duration =
            (i128::from(track.duration_ticks) * i128::from(rate) / scale + offset).max(0);
        let mut reader = Self::new(rate, channels, start, position, move || {
            let track = &tracks[index];
            if packet >= track.sizes.len() {
                return Ok(Vec::new());
            }
            let bytes = mp4::read_sample(&mut file, track, packet)?;
            let mut decoded = Vec::new();
            decoder.decode_frame(&bytes, &mut decoded)?;
            packet += 1;
            Ok(quantize(&decoded))
        })?;
        reader.audio_only = only;
        reader.duration_ms = (duration * 1000 / i128::from(rate)) as u64;
        Ok(Some(reader))
    }

    fn decoded(sound: Soundtrack, start: u64, only: bool, offset: i128) -> R<Self> {
        let channels = u16::try_from(sound.channels).map_err(|_| "Invalid channel count")?;
        let duration_ms = sound.frames() as u64 * 1000 / u64::from(sound.sample_rate);
        let first =
            (frame_at(start, sound.sample_rate) as i128 - offset).clamp(0, sound.frames() as i128);
        let mut at = first as usize * sound.channels;
        let mut reader = Self::new(
            sound.sample_rate,
            channels,
            start,
            first + offset,
            move || {
                let end = (at + 4096 * sound.channels).min(sound.samples.len());
                let packet = quantize(&sound.samples[at..end]);
                at = end;
                Ok(packet)
            },
        )?;
        reader.audio_only = only;
        reader.duration_ms = duration_ms;
        Ok(reader)
    }

    pub fn open(path: &Path, start: u64) -> R<Option<Self>> {
        let result = Self::from_source(path, start);
        #[cfg(windows)]
        if result.is_err() {
            if let Ok((rate, channels, next)) = crate::media::system_audio(path) {
                return Self::new(rate, channels, start, 0, next).map(Some);
            }
        }
        result
    }

    fn from_source(path: &Path, start: u64) -> R<Option<Self>> {
        let mut file = File::open(path).map_err(|e| e.to_string())?;
        if let Ok(layout) = wav_layout(&mut file) {
            return Self::wave(file, layout, start).map(Some);
        }
        let budget = disc_library::preview_media_io::active_preview_headroom(0)?;
        let (sound, only) = match detect(path) {
            Ok(SourceKind::Mp4) => return Self::movie(path, start, budget),
            Ok(SourceKind::Matroska) => {
                let meta = crate::media_pipeline::mkv::read_mkv_metadata(path)?;
                if !meta.tracks.iter().any(|t| t.track_type == 2) {
                    return Ok(None);
                }
                let (track, _, _) =
                    crate::legacy_footage::read_matroska_audio_track(path, 0, budget)?;
                (track, !meta.tracks.iter().any(|t| t.track_type == 1))
            }
            Ok(SourceKind::Mpeg2Elementary) => return Ok(None),
            Ok(SourceKind::Avi) => (
                crate::legacy_footage::read_avi_audio_track(path, 0, budget)?.0,
                false,
            ),
            Ok(SourceKind::ProgramStream) => {
                let Some(track) = crate::footage::mpeg_streams(path, true)?
                    .1
                    .into_iter()
                    .next()
                else {
                    return Ok(None);
                };
                (track, false)
            }
            _ => {
                if let Some(tracks) = crate::audio_io::indexed_sound(path)? {
                    return tracks
                        .into_iter()
                        .next()
                        .map(|track| Self::decoded(track, start, false, 0))
                        .transpose();
                }
                let media = crate::audio_io::read_media(path)?;
                let only = !media.has_video();
                let Some(track) = media.audio.into_iter().next() else {
                    return Ok(None);
                };
                (track, only)
            }
        };
        Self::decoded(sound, start, only, 0).map(Some)
    }

    pub fn through(&mut self, end_ms: u64) -> R<Block> {
        let stop = frame_at(end_ms, self.rate);
        let channels = usize::from(self.channels);
        let mut samples = Vec::new();
        while !self.eof && self.cursor < stop {
            let index = self.cursor as i128 - self.packet_start;
            if index < 0 {
                // Empty edits delay the soundtrack relative to the picture.
                let count = (stop - self.cursor).min((-index) as usize);
                samples.resize(samples.len() + count * channels, 0);
                self.cursor += count;
            } else if index as usize >= self.packet.len() / channels {
                self.packet_start += (self.packet.len() / channels) as i128;
                self.packet = (self.next_packet)()?;
                if self.packet.len() % channels != 0 {
                    return Err("Incomplete preview audio frame".into());
                }
                self.eof = self.packet.is_empty();
            } else {
                let from = index as usize * channels;
                let count = (stop - self.cursor).min((self.packet.len() - from) / channels);
                samples.extend_from_slice(&self.packet[from..from + count * channels]);
                self.cursor += count;
            }
        }
        Ok(Block {
            samples,
            rate: self.rate,
            channels: self.channels,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn meter_follows_actual_samples_to_the_selected_end_beyond_thirty_seconds() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("loop-meter");
        let path = data.path.join("long.wav");
        let mut samples = vec![0.125; 32 * 8_000];
        samples[31 * 8_000..31_750 * 8].fill(-0.75);
        let sound = Soundtrack::new(8_000, 1, samples);
        audio_mastering::write_wave(&path, &sound, audio_mastering::WaveFormat::Float32).unwrap();
        let mut reader = Reader::open(&path, 500).unwrap().unwrap();
        let mut output = PreviewAudio::default();
        for end in (501..31_750).step_by(20) {
            output.play(reader.through(end).unwrap());
            if end == 30_981 {
                assert_eq!(output.recent_peak, 4096);
            }
        }
        output.play(reader.through(31_750).unwrap());
        assert_eq!(output.recent_peak, 24576);
        let sink = output.sink.as_ref().unwrap();
        assert_eq!(sink.stats().samples_written, (31_750 - 500) * 8);
        assert_eq!(sink.recent_pcm_i16().last(), Some(&-24576));
        assert!(reader.through(31_750).unwrap().samples.is_empty());
        assert_eq!(reader.through(32_100).unwrap().samples, vec![4096; 2_000]);
    }

    #[test]
    fn reader_preserves_partial_packets_and_empty_edits_on_the_media_clock() {
        let sound = Soundtrack::new(1000, 1, vec![0.25, -0.25, 0.5, -0.5, 0.75]);
        let mut delayed = Reader::decoded(sound.clone(), 1, false, 3).unwrap();
        assert_eq!(delayed.through(4).unwrap().samples, [0, 0, 8192]);
        assert_eq!(delayed.through(6).unwrap().samples, [-8192, 16384]);
        let mut trimmed = Reader::decoded(sound, 1, false, -2).unwrap();
        assert_eq!(trimmed.through(3).unwrap().samples, [-16384, 24576]);
    }

    #[test]
    fn preview_audio_handles_video_only_and_embedded_subtitle_movies_silently() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("preview-audio-subtitles");

        // 1. Video-only MP4 must open cleanly with no audio reader.
        let video_only = data.path.join("video-only.mp4");
        {
            use disc_library::media_pipeline::{
                compute::ComputeTopology,
                h264::RealH264Encoder,
                mp4::Mp4Writer,
                types::{MediaTags, MemoryPolicy},
            };
            let mut writer =
                Mp4Writer::create(&video_only, 128, 80, 10, &MediaTags::default(), &[]).unwrap();
            let mut enc = RealH264Encoder::new(128, 80, 10, 700);
            let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
            writer.set_video_config(enc.avcc_record());
            for frame in 0..4 {
                let y = vec![(50 + frame * 25) as u8; 128 * 80];
                let (pic, _) = enc.encode_yuv420p(
                    &topology,
                    &y,
                    &[128; 2560],
                    &[128; 2560],
                    frame * 100_000,
                    frame == 0,
                );
                writer
                    .write_video_sample(&pic.avcc_sample, pic.keyframe)
                    .unwrap();
            }
            writer.finish().unwrap();
        }
        assert!(Reader::open(&video_only, 0)
            .expect("video-only preview audio reader opens cleanly")
            .is_none());

        // 2. Real H.264 + AAC + tx3g movie decodes video past 200ms and audio PCM silently.
        let av_path = data.path.join("av-sub.mp4");
        {
            use disc_library::media_pipeline::{
                aac::AacEncoder,
                compute::ComputeTopology,
                h264::RealH264Encoder,
                mp4::{AudioTrackSpec, Mp4Writer, SubtitleTrackSpec},
                types::{MediaTags, MemoryPolicy},
            };
            let mut writer =
                Mp4Writer::create(&av_path, 128, 80, 10, &MediaTags::default(), &[]).unwrap();
            let mut enc = RealH264Encoder::new(128, 80, 10, 700);
            let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
            writer.set_video_config(enc.avcc_record());
            for frame in 0..5 {
                let y = vec![(60 + frame * 20) as u8; 128 * 80];
                let (pic, _) = enc.encode_yuv420p(
                    &topology,
                    &y,
                    &[128; 2560],
                    &[128; 2560],
                    frame * 100_000,
                    frame == 0,
                );
                writer
                    .write_video_sample(&pic.avcc_sample, pic.keyframe)
                    .unwrap();
            }
            let aac = AacEncoder::new(48_000, 2, 128);
            let atrack = writer.add_audio(AudioTrackSpec::aac(
                "Stereo",
                *b"eng",
                48_000,
                2,
                aac.audio_specific_config(),
            ));
            let pcm: Vec<i16> = (0..24_000)
                .flat_map(|i| {
                    let s = ((i as f32 * 0.06).sin() * 8000.0) as i16;
                    [s, -s]
                })
                .collect();
            for pkt in aac.encode_pcm(&pcm, 0) {
                writer.write_audio_sample(atrack, &pkt.data).unwrap();
            }
            let sub = writer.add_text_subtitle(SubtitleTrackSpec {
                name: "Subtitles (en)".into(),
                language_iso639_2: *b"eng",
                width: 128,
                height: 80,
                palette_yuv: [0; 64],
                enabled: false,
            });
            writer
                .write_subtitle_sample(sub, 100, 300, b"\x00\x06Hello!")
                .unwrap();
            writer.finish().unwrap();
        }
        let mut last_ms = -1i64;
        crate::media::preview(&av_path, 0, |_buf, _size, ms| {
            last_ms = ms;
            ms < 200
        })
        .expect("preview decodes H.264 + AAC + tx3g movie");
        assert!(last_ms >= 200, "preview clock reached {last_ms}ms");

        let mut reader = Reader::open(&av_path, 0)
            .expect("AV preview audio reader opens cleanly")
            .expect("AV movie exposes audio reader");
        let mut av_stats = PreviewAudio::default();
        assert!(!av_stats.enabled, "test audio output stays muted");
        av_stats.play(
            reader
                .through(400)
                .expect("AV preview audio decodes PCM silently"),
        );
        assert!(av_stats.samples > 0);
        assert!(av_stats.peak > 0);
    }
}
