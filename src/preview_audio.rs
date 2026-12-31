//! In-house preview audio decoding and level statistics.
//!
//! Decodes MPEG-2 Program Stream audio tracks (AC-3, MP2, and 16/20/24-bit
//! DVD-Video LPCM at 48/96 kHz) in pure Rust and accumulates peak/sample
//! statistics with a runtime-configurable duration limit (default unlimited,
//! with no fixed 30,000 ms cutoff).

use serde_json::{json, Value};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::Arc;
use std::time::{Duration, Instant};

type R<T> = Result<T, String>;

/// Runtime setting key controlling preview audio statistics duration in ms.
/// Zero means unlimited (no fixed cutoff).
pub const SETTING_KEY: &str = "audio.preview_stats_duration_ms";

/// Process-local CLI override key set by `--preview-audio-stats-ms`.
pub const CLI_OVERRIDE_KEY: &str = "preview_audio_stats_ms";

/// Decoded preview audio: PCM sample count, peak level, and full-precision normalized peak.
#[derive(Default)]
pub struct PreviewAudio {
    pub samples: AtomicU64,
    pub peak: AtomicU32,
    pub recent_peak: AtomicU32,
    pub peak_bits: AtomicU64,
    pub recent_peak_bits: AtomicU64,
    pub done: AtomicBool,
}

impl PreviewAudio {
    /// Convert a 16-bit full-scale amplitude (0..=32768, where 2^15 = 32768 is
    /// `i16::MIN.unsigned_abs()` per two's-complement 16-bit PCM) to dBFS.
    /// Exact digital silence returns `-96.0` dBFS (16-bit PCM silence floor
    /// matching existing `PreviewAudio::db(0)`, ≈ 6.02 dB/bit × 16 bits, AES17).
    pub fn db(level: u32) -> f32 {
        if level == 0 {
            -96.0
        } else {
            20.0 * (level as f32 / 32768.0).log10()
        }
    }

    /// Convert a normalized full-scale amplitude (0.0..=1.0, where 1.0 = 0 dBFS
    /// per AES17 / IEC 61606-3 digital full scale) to dBFS.
    pub fn norm_db(norm: f64) -> f64 {
        if norm <= 0.0 || !norm.is_finite() {
            -96.0
        } else {
            20.0 * norm.log10()
        }
    }

    /// Exact accumulated peak amplitude normalized to 0.0..=1.0.
    pub fn peak_normalized(&self) -> f64 {
        let bits = self.peak_bits.load(Relaxed);
        if bits != 0 {
            f64::from_bits(bits)
        } else {
            f64::from(self.peak.load(Relaxed)) / 32768.0
        }
    }

    /// Exact most recent chunk peak amplitude normalized to 0.0..=1.0.
    pub fn recent_peak_normalized(&self) -> f64 {
        let bits = self.recent_peak_bits.load(Relaxed);
        if bits != 0 {
            f64::from_bits(bits)
        } else {
            f64::from(self.recent_peak.load(Relaxed)) / 32768.0
        }
    }

    /// Accumulated peak level in dBFS preserving 20-bit and 24-bit dynamic range.
    pub fn peak_dbfs(&self) -> f64 {
        Self::norm_db(self.peak_normalized())
    }

    /// Most recent chunk peak level in dBFS preserving 20-bit and 24-bit dynamic range.
    pub fn recent_peak_dbfs(&self) -> f64 {
        Self::norm_db(self.recent_peak_normalized())
    }

    fn update_peak_norm(&self, norm: f64) {
        // Digital full-scale ceiling: 1.0 == 0 dBFS (AES17 / IEC 61606-3).
        let clamped = if norm.is_finite() && norm > 0.0 {
            norm.min(1.0)
        } else {
            0.0
        };
        self.recent_peak_bits.store(clamped.to_bits(), Relaxed);
        let mut cur = self.peak_bits.load(Relaxed);
        loop {
            let cur_val = f64::from_bits(cur);
            if clamped <= cur_val {
                break;
            }
            match self
                .peak_bits
                .compare_exchange_weak(cur, clamped.to_bits(), Relaxed, Relaxed)
            {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
    }
}

/// Runtime options for preview audio statistics collection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PreviewAudioOptions {
    /// Optional duration limit in milliseconds. `None` means unlimited (no fixed cutoff).
    pub max_duration_ms: Option<u64>,
    /// Pace decoding against wall-clock time for live UI preview playback.
    pub pace_realtime: bool,
}

impl Default for PreviewAudioOptions {
    fn default() -> Self {
        Self {
            max_duration_ms: None,
            pace_realtime: true,
        }
    }
}

/// Structured summary of decoded preview audio statistics.
#[derive(Clone, Debug)]
pub struct PreviewAudioReceipt {
    pub codec: String,
    pub sample_rate: u64,
    pub channels: usize,
    pub bit_depth: u8,
    pub sample_frames: u64,
    pub decoded_samples: u64,
    pub duration_ms: u64,
    pub peak: u32,
    pub peak_dbfs: f64,
    pub recent_peak: u32,
    pub recent_peak_dbfs: f64,
    pub max_duration_ms: Option<u64>,
    pub reached_limit: bool,
}

impl PreviewAudioReceipt {
    pub fn to_json(&self) -> Value {
        json!({
            "codec": self.codec,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "bit_depth": self.bit_depth,
            "sample_frames": self.sample_frames,
            "decoded_samples": self.decoded_samples,
            "duration_ms": self.duration_ms,
            "peak": self.peak,
            "peak_dbfs": self.peak_dbfs,
            "recent_peak": self.recent_peak,
            "recent_peak_dbfs": self.recent_peak_dbfs,
            "max_duration_ms": self.max_duration_ms,
            "reached_limit": self.reached_limit,
        })
    }
}

/// Resolve the runtime preview audio statistics duration limit in milliseconds.
///
/// Precedence:
/// 1. CLI override (`--preview-audio-stats-ms`)
/// 2. Live settings registry (`audio.preview_stats_duration_ms`)
/// 3. Default `0` -> `None` (unlimited, no fixed cutoff)
pub fn configured_max_duration_ms() -> R<Option<u64>> {
    if let Some((flag, raw)) = crate::overrides::get_cli_override(CLI_OVERRIDE_KEY) {
        let parsed = raw.trim().parse::<u64>().map_err(|_| {
            format!("{flag} must be a non-negative integer in milliseconds, not {raw:?}")
        })?;
        return Ok((parsed > 0).then_some(parsed));
    }
    let path = crate::overrides::data_home().join("studio.json");
    if std::fs::symlink_metadata(&path).is_ok_and(|meta| meta.file_type().is_symlink()) {
        return Err("studio.json must not be a symbolic link".into());
    }
    let value = match std::fs::read_to_string(&path) {
        Ok(text) => {
            let document: Value =
                serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
            match disc_library::settings_registry::SettingsRegistry::from_json_value(&document) {
                Ok(registry) => registry.get_int(SETTING_KEY).unwrap_or(0),
                Err(_) => {
                    let raw = document
                        .get("overrides")
                        .and_then(|o| o.get(SETTING_KEY))
                        .or_else(|| document.get("profile").and_then(|p| p.get(SETTING_KEY)));
                    match raw {
                        None => 0,
                        Some(v) => v
                            .as_i64()
                            .ok_or_else(|| format!("{SETTING_KEY} must be an integer"))?,
                    }
                }
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => 0,
        Err(err) => return Err(format!("{}: {err}", path.display())),
    };
    if value < 0 {
        return Err(format!("{SETTING_KEY} cannot be negative"));
    }
    let parsed = u64::try_from(value)
        .map_err(|_| format!("{SETTING_KEY} exceeds the 64-bit millisecond range"))?;
    Ok((parsed > 0).then_some(parsed))
}

/// True when `src` is an MPEG-2 Program Stream or bare MPEG-2 elementary stream
/// handled by the in-house Rust demuxer and decoders.
pub fn uses_in_house_mpeg_ps(src: &Path) -> bool {
    matches!(
        crate::media_pipeline::source::detect(src),
        Ok(crate::media_pipeline::source::SourceKind::ProgramStream
            | crate::media_pipeline::source::SourceKind::Mpeg2Elementary)
    )
}

/// Record a decoded chunk into `stats`, returning `true` when the configured
/// runtime `max_duration_ms` limit has been reached.
pub fn record_preview_stats(
    count: u64,
    channels: usize,
    peak: u32,
    peak_norm: f64,
    hz: u64,
    start: Instant,
    decoded: &mut u64,
    options: PreviewAudioOptions,
    stats: &Arc<PreviewAudio>,
) -> bool {
    if count == 0 {
        return false;
    }
    let channels = channels.max(1);
    *decoded = decoded.saturating_add(count);
    stats
        .samples
        .fetch_add(count.saturating_mul(channels as u64), Relaxed);
    stats.peak.fetch_max(peak, Relaxed);
    stats.recent_peak.store(peak, Relaxed);
    stats.update_peak_norm(peak_norm);
    let media_ms = (*decoded).saturating_mul(1000) / hz.max(1);
    if let Some(limit_ms) = options.max_duration_ms {
        if media_ms >= limit_ms {
            return true;
        }
    }
    if options.pace_realtime {
        let elapsed = start.elapsed().as_millis() as u64;
        if media_ms > elapsed {
            std::thread::sleep(Duration::from_millis(media_ms - elapsed));
        }
    }
    false
}

fn record_preview_f32(
    samples: &[f32],
    channels: usize,
    hz: u64,
    start: Instant,
    decoded: &mut u64,
    options: PreviewAudioOptions,
    stats: &Arc<PreviewAudio>,
) -> bool {
    let channels = channels.max(1);
    let count = (samples.len() / channels) as u64;
    if count == 0 {
        return false;
    }
    let mut peak = 0u32;
    let mut peak_norm = 0.0f64;
    for &s in samples {
        let abs = f64::from(s).abs();
        if abs.is_finite() {
            // Digital full-scale ceiling: 1.0 == 0 dBFS (AES17 / IEC 61606-3).
            peak_norm = peak_norm.max(abs.min(1.0));
        }
        // Signed 16-bit two's-complement range: i16::MIN (-32768) ..= i16::MAX (32767).
        let q = (s * 32768.0).round().clamp(-32768.0, 32767.0) as i16;
        peak = peak.max(q.unsigned_abs() as u32);
    }
    record_preview_stats(
        count, channels, peak, peak_norm, hz, start, decoded, options, stats,
    )
}

fn scaled_peak_u32(peak_norm: f64) -> u32 {
    if !peak_norm.is_finite() || peak_norm <= 0.0 {
        0
    } else {
        // Non-zero 16-bit magnitude range: 1..=32768 (|i16::MIN| = 2^15 = 32768).
        ((peak_norm * 32768.0).round() as u32).clamp(1, 32768)
    }
}

/// Decode a batch of DVD-Video LPCM sample bytes (16-bit, 20-bit, or 24-bit)
/// per DVD-Video Part 3 packing rules and return `(frames_decoded, peak_u32, peak_norm)`.
fn measure_dvd_lpcm_batch(data: &[u8], bit_depth: u8, channels: usize) -> (u64, u32, f64) {
    let mut peak_norm = 0.0f64;
    match bit_depth {
        16 => {
            let frame_bytes = 2 * channels;
            let frames = (data.len() / frame_bytes) as u64;
            let mut peak_u32 = 0u32;
            for s in data[..(frames as usize * frame_bytes)].chunks_exact(2) {
                let v = i16::from_be_bytes([s[0], s[1]]).unsigned_abs() as u32;
                peak_u32 = peak_u32.max(v);
            }
            peak_norm = f64::from(peak_u32) / 32768.0;
            (frames, peak_u32, peak_norm)
        }
        20 => {
            // DVD-Video Part 3 20-bit LPCM packs 2 sample frames (2 * channels samples)
            // into 5 * channels bytes: first 4 * channels bytes hold the top 16 bits of
            // each sample (big-endian i16), followed by `channels` bytes holding pairs
            // of 4-bit LSB nibbles (high nibble first, low nibble second).
            let group_bytes = 5 * channels;
            let hi_bytes = 4 * channels;
            let sample_count = 2 * channels;
            let groups = data.len() / group_bytes;
            for grp in data[..(groups * group_bytes)].chunks_exact(group_bytes) {
                for k in 0..sample_count {
                    let hi = i16::from_be_bytes([grp[2 * k], grp[2 * k + 1]]);
                    let lo_byte = grp[hi_bytes + (k / 2)];
                    let lo_nib = if k % 2 == 0 {
                        (lo_byte >> 4) & 0x0F
                    } else {
                        lo_byte & 0x0F
                    };
                    let val20 = (i32::from(hi) << 4) | i32::from(lo_nib);
                    let norm = f64::from(val20.unsigned_abs()) / 524_288.0;
                    peak_norm = peak_norm.max(norm);
                }
            }
            ((groups * 2) as u64, scaled_peak_u32(peak_norm), peak_norm)
        }
        24 => {
            // DVD-Video Part 3 24-bit LPCM packs 2 sample frames (2 * channels samples)
            // into 6 * channels bytes: first 4 * channels bytes hold the top 16 bits of
            // each sample (big-endian i16), followed by 2 * channels bytes holding the
            // bottom 8 bits of each sample in matching order.
            let group_bytes = 6 * channels;
            let hi_bytes = 4 * channels;
            let sample_count = 2 * channels;
            let groups = data.len() / group_bytes;
            for grp in data[..(groups * group_bytes)].chunks_exact(group_bytes) {
                for k in 0..sample_count {
                    let hi = i16::from_be_bytes([grp[2 * k], grp[2 * k + 1]]);
                    let lo = grp[hi_bytes + k];
                    let val24 = (i32::from(hi) << 8) | i32::from(lo);
                    let norm = f64::from(val24.unsigned_abs()) / 8_388_608.0;
                    peak_norm = peak_norm.max(norm);
                }
            }
            ((groups * 2) as u64, scaled_peak_u32(peak_norm), peak_norm)
        }
        _ => (0, 0, 0.0),
    }
}

/// Decode the audio track of an MPEG-2 Program Stream in pure Rust and accumulate
/// measured PCM levels into `stats`, honouring `options.max_duration_ms`.
pub fn preview_mpeg_ps_audio_with_options(
    src: &Path,
    stats: &Arc<PreviewAudio>,
    options: PreviewAudioOptions,
) -> R<PreviewAudioReceipt> {
    use crate::media_pipeline::{
        ac3::Ac3StreamDecoder,
        mp2::{self, Mp2Decoder},
        ps::{EsKind, PsDemuxer},
        source::{self, SourceKind},
    };

    match source::detect(src)? {
        SourceKind::ProgramStream => {}
        SourceKind::Mpeg2Elementary => return Err("The source has no audio track".into()),
        _ => return Err("Unsupported program stream source".into()),
    }

    let mut demuxer = PsDemuxer::open(src)?;
    let mut ac3_dec = Ac3StreamDecoder::new();
    let mut mp2_dec = Mp2Decoder::new();
    let mut mp2_pending: Vec<u8> = Vec::new();
    let mut lpcm_pending: Vec<u8> = Vec::new();
    let mut lpcm_format: Option<(u8, usize, u64)> = None;
    let mut pcm_f32: Vec<f32> = Vec::new();
    let start = Instant::now();
    let mut decoded = 0u64;
    let mut saw_audio = false;
    let mut saw_ac3 = false;
    let mut reached_limit = false;
    let mut codec_name = String::new();
    let mut last_hz = 48_000u64;
    let mut last_channels = 2usize;
    let mut last_bit_depth = 16u8;

    while let Some(chunk) = demuxer.next_chunk()? {
        if chunk.kind != EsKind::Audio {
            continue;
        }
        saw_audio = true;
        if matches!(chunk.substream_id, Some(0x80..=0x87)) {
            saw_ac3 = true;
            codec_name = "ac3".into();
            last_bit_depth = 16;
            pcm_f32.clear();
            ac3_dec.decode_chunk(&chunk.data, &mut pcm_f32)?;
            if !pcm_f32.is_empty() {
                let channels = ac3_dec.channels().unwrap_or(1).max(1);
                let hz = u64::from(ac3_dec.sample_rate().unwrap_or(48_000).max(1));
                last_channels = channels;
                last_hz = hz;
                let frame_samples = 1536 * channels;
                for frame_pcm in pcm_f32.chunks(frame_samples) {
                    if record_preview_f32(
                        frame_pcm,
                        channels,
                        hz,
                        start,
                        &mut decoded,
                        options,
                        stats,
                    ) {
                        reached_limit = true;
                        break;
                    }
                }
                if reached_limit {
                    break;
                }
            }
        } else if (0xC0..=0xDF).contains(&chunk.stream_id) {
            codec_name = "mp2".into();
            last_bit_depth = 16;
            mp2_pending.extend_from_slice(&chunk.data);
            let split = mp2::split_syncframes(&mp2_pending);
            for frame in &split.frames {
                pcm_f32.clear();
                let info = mp2_dec.decode_frame(frame, &mut pcm_f32)?;
                let channels = usize::from(info.channels).max(1);
                let hz = u64::from(info.sample_rate.max(1));
                last_channels = channels;
                last_hz = hz;
                if record_preview_f32(&pcm_f32, channels, hz, start, &mut decoded, options, stats) {
                    reached_limit = true;
                    break;
                }
            }
            if split.consumed > 0 {
                mp2_pending.drain(..split.consumed);
            }
            if reached_limit {
                break;
            }
        } else if matches!(chunk.substream_id, Some(0xA0..=0xA7)) {
            let flags = chunk
                .lpcm_flags
                .ok_or("Missing DVD LPCM subheader metadata")?;
            let bit_depth = match (flags >> 6) & 0x03 {
                0 => 16u8,
                1 => 20u8,
                2 => 24u8,
                _ => return Err("Preview audio format unavailable (reserved DVD LPCM)".into()),
            };
            let hz = match (flags >> 4) & 0x03 {
                0 => 48_000u64,
                1 => 96_000u64,
                _ => return Err("Unsupported DVD LPCM sample rate".into()),
            };
            let channels = usize::from(flags & 0x07) + 1;
            if let Some((prev_bits, prev_ch, prev_hz)) = lpcm_format {
                if prev_bits != bit_depth || prev_ch != channels || prev_hz != hz {
                    return Err("DVD LPCM audio format changed within the stream".into());
                }
            } else {
                lpcm_format = Some((bit_depth, channels, hz));
            }
            codec_name = "lpcm".into();
            last_bit_depth = bit_depth;
            last_channels = channels;
            last_hz = hz;

            lpcm_pending.extend_from_slice(&chunk.data);
            let (unit_bytes, unit_frames) = match bit_depth {
                16 => (2 * channels, 1u64),
                20 => (5 * channels, 2u64),
                24 => (6 * channels, 2u64),
                _ => unreachable!(),
            };
            // Streaming batch slice (10 ms = hz / 100, 100 Hz UI level cadence);
            // does not truncate output because the loop consumes every complete
            // DVD-Video Part 3 packing unit unless `options.max_duration_ms` is set.
            let target_batch_units = ((hz / 100) / unit_frames).max(1) as usize;
            let mut consumed = 0usize;
            while lpcm_pending.len().saturating_sub(consumed) >= unit_bytes {
                let avail_units = (lpcm_pending.len() - consumed) / unit_bytes;
                let mut take_units = avail_units.min(target_batch_units);
                if let Some(limit_ms) = options.max_duration_ms {
                    let target_frames = limit_ms.saturating_mul(hz).div_ceil(1000);
                    let remaining_frames = target_frames.saturating_sub(decoded).max(1);
                    let remaining_units = remaining_frames.div_ceil(unit_frames) as usize;
                    take_units = take_units.min(remaining_units.max(1));
                }
                let batch_len = take_units * unit_bytes;
                let (count, peak, peak_norm) = measure_dvd_lpcm_batch(
                    &lpcm_pending[consumed..consumed + batch_len],
                    bit_depth,
                    channels,
                );
                consumed += batch_len;
                if record_preview_stats(
                    count,
                    channels,
                    peak,
                    peak_norm,
                    hz,
                    start,
                    &mut decoded,
                    options,
                    stats,
                ) {
                    reached_limit = true;
                    break;
                }
            }
            if consumed > 0 {
                lpcm_pending.drain(..consumed);
            }
            if reached_limit {
                break;
            }
        } else if let Some(sub) = chunk.substream_id {
            return Err(format!(
                "Preview audio format unavailable for program stream substream 0x{sub:02X}"
            ));
        } else {
            return Err(format!(
                "Preview audio format unavailable for program stream 0x{:02X}",
                chunk.stream_id
            ));
        }
    }

    if decoded == 0 {
        if saw_ac3 {
            ac3_dec.finish()?;
        }
        return Err(if saw_audio {
            "The source has no decodable audio frames".into()
        } else {
            "The source has no audio track".into()
        });
    }

    stats.done.store(true, Relaxed);
    let duration_ms = decoded.saturating_mul(1000) / last_hz.max(1);
    Ok(PreviewAudioReceipt {
        codec: codec_name,
        sample_rate: last_hz,
        channels: last_channels,
        bit_depth: last_bit_depth,
        sample_frames: decoded,
        decoded_samples: stats.samples.load(Relaxed),
        duration_ms,
        peak: stats.peak.load(Relaxed),
        peak_dbfs: stats.peak_dbfs(),
        recent_peak: stats.recent_peak.load(Relaxed),
        recent_peak_dbfs: stats.recent_peak_dbfs(),
        max_duration_ms: options.max_duration_ms,
        reached_limit,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media_pipeline::{
        ac3::{self, Ac3Role},
        mp2,
        mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect},
    };
    use crate::overrides::{test_env_lock, TestDataDir};
    use std::path::PathBuf;

    fn scratch(tag: &str) -> PathBuf {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat")
            .join("tmp")
            .join(format!(
                "preview-audio-{tag}-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn mpeg2_pack_header() -> [u8; 14] {
        [
            0x00, 0x00, 0x01, 0xBA, 0x44, 0x00, 0x04, 0x00, 0x04, 0x01, 0x01, 0x89, 0xC3, 0xF8,
        ]
    }

    fn pes_packet(stream_id: u8, payload: &[u8]) -> Vec<u8> {
        let mut out = vec![0x00, 0x00, 0x01, stream_id];
        let len = u16::try_from(payload.len() + 3).expect("PES packet length fits u16");
        out.extend_from_slice(&len.to_be_bytes());
        out.extend_from_slice(&[0x80, 0x00, 0x00]);
        out.extend_from_slice(payload);
        out
    }

    fn sample_video_es() -> Vec<u8> {
        generate_mpeg2_clip(&Mpeg2ClipSpec {
            width: 64,
            height: 48,
            frame_count: 2,
            aspect: VideoAspect::Ratio4x3,
            telecined: false,
            letterboxed: false,
            luma_level: 120,
        })
    }

    /// Pack stereo 20-bit signed samples (pairs of 2 frames: [L0, R0, L1, R1])
    /// using DVD-Video Part 3 20-bit LPCM layout (10 bytes per 2 frames).
    fn pack_dvd_lpcm_20bit_stereo(pairs: &[[i32; 4]]) -> Vec<u8> {
        let mut out = Vec::with_capacity(pairs.len() * 10);
        for &[l0, r0, l1, r1] in pairs {
            for s in [l0, r0, l1, r1] {
                let hi = (s >> 4) as i16;
                out.extend_from_slice(&hi.to_be_bytes());
            }
            out.push((((l0 & 0x0F) as u8) << 4) | ((r0 & 0x0F) as u8));
            out.push((((l1 & 0x0F) as u8) << 4) | ((r1 & 0x0F) as u8));
        }
        out
    }

    /// Pack stereo 24-bit signed samples (pairs of 2 frames: [L0, R0, L1, R1])
    /// using DVD-Video Part 3 24-bit LPCM layout (12 bytes per 2 frames).
    fn pack_dvd_lpcm_24bit_stereo(pairs: &[[i32; 4]]) -> Vec<u8> {
        let mut out = Vec::with_capacity(pairs.len() * 12);
        for &[l0, r0, l1, r1] in pairs {
            for s in [l0, r0, l1, r1] {
                let hi = (s >> 8) as i16;
                out.extend_from_slice(&hi.to_be_bytes());
            }
            for s in [l0, r0, l1, r1] {
                out.push((s & 0xFF) as u8);
            }
        }
        out
    }

    fn write_lpcm_vob(path: &Path, flags: u8, lpcm_bytes: &[u8]) {
        let mut ps = Vec::new();
        ps.extend_from_slice(&mpeg2_pack_header());
        ps.extend(pes_packet(0xE0, &sample_video_es()));
        for chunk in lpcm_bytes.chunks(4080) {
            let mut body = vec![0xA0, 0x01, 0x00, 0x04, 0x00, flags, 0x80];
            body.extend_from_slice(chunk);
            ps.extend(pes_packet(0xBD, &body));
        }
        std::fs::write(path, &ps).unwrap();
    }

    #[test]
    fn preview_audio_decodes_mpeg_ps_dvd_lpcm_20bit_and_preserves_precision() {
        let dir = scratch("lpcm20");
        let path = dir.join("title_lpcm20.vob");
        // 20-bit full-scale is 524_288; half-scale is 262_144 (-6.02 dBFS).
        // Also test 48 kHz (rate=0) and 2 channels (ch-1=1): flags = (1 << 6) | 1 = 0x41.
        let pairs = vec![[262_144, -131_072, -262_144, 131_072]; 240];
        let lpcm_bytes = pack_dvd_lpcm_20bit_stereo(&pairs);
        write_lpcm_vob(&path, (1 << 6) | 1, &lpcm_bytes);

        let stats = Arc::new(PreviewAudio::default());
        let receipt = preview_mpeg_ps_audio_with_options(
            &path,
            &stats,
            PreviewAudioOptions {
                max_duration_ms: None,
                pace_realtime: false,
            },
        )
        .expect("20-bit DVD LPCM preview must decode");
        assert!(stats.done.load(Relaxed));
        assert_eq!(receipt.codec, "lpcm");
        assert_eq!(receipt.bit_depth, 20);
        assert_eq!(receipt.sample_rate, 48_000);
        assert_eq!(receipt.channels, 2);
        assert_eq!(receipt.sample_frames, 480);
        assert_eq!(receipt.decoded_samples, 960);
        assert_eq!(receipt.peak, 16_384);
        assert!((receipt.peak_dbfs - (-6.0206)).abs() < 0.05, "{receipt:?}");
        assert!(!receipt.reached_limit);

        // Sub-16-bit 20-bit signal (only low nibble set, e.g. +15 / 524_288) preserves exact dBFS.
        let quiet_path = dir.join("quiet_lpcm20_96k.vob");
        let quiet_pairs = vec![[15, 0, -15, 0]; 120];
        write_lpcm_vob(
            &quiet_path,
            (1 << 6) | (1 << 4) | 1,
            &pack_dvd_lpcm_20bit_stereo(&quiet_pairs),
        );
        let quiet_stats = Arc::new(PreviewAudio::default());
        let quiet_receipt = preview_mpeg_ps_audio_with_options(
            &quiet_path,
            &quiet_stats,
            PreviewAudioOptions {
                max_duration_ms: None,
                pace_realtime: false,
            },
        )
        .expect("96 kHz quiet 20-bit DVD LPCM must decode");
        assert_eq!(quiet_receipt.sample_rate, 96_000);
        assert_eq!(quiet_receipt.bit_depth, 20);
        let expected_db = 20.0 * (15.0f64 / 524_288.0).log10();
        assert!(
            (quiet_receipt.peak_dbfs - expected_db).abs() < 0.05,
            "expected {expected_db:.2} dBFS, got {:.2}",
            quiet_receipt.peak_dbfs
        );
        assert!(quiet_receipt.peak >= 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn preview_audio_decodes_mpeg_ps_dvd_lpcm_24bit_and_preserves_precision() {
        let dir = scratch("lpcm24");
        let path = dir.join("title_lpcm24_96k.vob");
        // 24-bit full-scale is 8_388_608; 0x400012 = 4_194_322 (~ -6.02 dBFS).
        // 96 kHz stereo: flags = (2 << 6) | (1 << 4) | 1 = 0x91.
        let pairs = vec![[0x40_0012, -0x20_0034, -0x40_0012, 0x20_0056]; 240];
        let lpcm_bytes = pack_dvd_lpcm_24bit_stereo(&pairs);
        write_lpcm_vob(&path, (2 << 6) | (1 << 4) | 1, &lpcm_bytes);

        let stats = Arc::new(PreviewAudio::default());
        let receipt = preview_mpeg_ps_audio_with_options(
            &path,
            &stats,
            PreviewAudioOptions {
                max_duration_ms: None,
                pace_realtime: false,
            },
        )
        .expect("24-bit DVD LPCM preview must decode");
        assert!(stats.done.load(Relaxed));
        assert_eq!(receipt.codec, "lpcm");
        assert_eq!(receipt.bit_depth, 24);
        assert_eq!(receipt.sample_rate, 96_000);
        assert_eq!(receipt.channels, 2);
        assert_eq!(receipt.sample_frames, 480);
        assert_eq!(receipt.decoded_samples, 960);
        let expected_db = 20.0 * (f64::from(0x40_0012u32) / 8_388_608.0).log10();
        assert!(
            (receipt.peak_dbfs - expected_db).abs() < 0.01,
            "expected {expected_db:.4} dBFS, got {:.4}",
            receipt.peak_dbfs
        );

        // Sub-16-bit 24-bit signal (only LSB byte set, e.g. +128 / 8_388_608 = -96.33 dBFS).
        let quiet_path = dir.join("quiet_lpcm24_48k.vob");
        let quiet_pairs = vec![[128, 0, -128, 0]; 120];
        write_lpcm_vob(
            &quiet_path,
            (2 << 6) | 1,
            &pack_dvd_lpcm_24bit_stereo(&quiet_pairs),
        );
        let quiet_stats = Arc::new(PreviewAudio::default());
        let quiet_receipt = preview_mpeg_ps_audio_with_options(
            &quiet_path,
            &quiet_stats,
            PreviewAudioOptions {
                max_duration_ms: None,
                pace_realtime: false,
            },
        )
        .expect("48 kHz quiet 24-bit DVD LPCM must decode");
        assert_eq!(quiet_receipt.sample_rate, 48_000);
        assert_eq!(quiet_receipt.bit_depth, 24);
        let expected_quiet_db = 20.0 * (128.0f64 / 8_388_608.0).log10();
        assert!(
            (quiet_receipt.peak_dbfs - expected_quiet_db).abs() < 0.05,
            "expected {expected_quiet_db:.2} dBFS, got {:.2}",
            quiet_receipt.peak_dbfs
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn preview_audio_has_no_fixed_30s_cutoff_and_honours_runtime_duration_limit() {
        let dir = scratch("cutoff");
        let path = dir.join("long_32s_lpcm.vob");
        // 32 seconds of mono 16-bit 48 kHz LPCM = 1,536,000 frames = 3,072,000 bytes.
        let total_frames = 48_000 * 32usize;
        let mut lpcm_bytes = Vec::with_capacity(total_frames * 2);
        let sample: [u8; 2] = 8192i16.to_be_bytes();
        for _ in 0..total_frames {
            lpcm_bytes.extend_from_slice(&sample);
        }
        // flags = 0x00 (16-bit, 48 kHz, 1 channel).
        write_lpcm_vob(&path, 0x00, &lpcm_bytes);

        // 1. Default unlimited (None) decodes the entire 32,000 ms track past 30,000 ms.
        let unlimited_stats = Arc::new(PreviewAudio::default());
        let unlimited = preview_mpeg_ps_audio_with_options(
            &path,
            &unlimited_stats,
            PreviewAudioOptions {
                max_duration_ms: None,
                pace_realtime: false,
            },
        )
        .expect("unlimited preview must decode full 32s stream");
        assert_eq!(unlimited.duration_ms, 32_000);
        assert_eq!(unlimited.sample_frames, total_frames as u64);
        assert!(!unlimited.reached_limit);

        // 2. Explicit cutoff above 30,000 ms (31,000 ms) decodes past 30,000 ms and stops at 31,000 ms.
        let above_30s_stats = Arc::new(PreviewAudio::default());
        let above_30s = preview_mpeg_ps_audio_with_options(
            &path,
            &above_30s_stats,
            PreviewAudioOptions {
                max_duration_ms: Some(31_000),
                pace_realtime: false,
            },
        )
        .expect("31s preview limit must decode");
        assert_eq!(above_30s.duration_ms, 31_000);
        assert!(above_30s.reached_limit);

        // 3. Explicit short cutoff (120 ms) stops cleanly at 120 ms.
        let short_stats = Arc::new(PreviewAudio::default());
        let short = preview_mpeg_ps_audio_with_options(
            &path,
            &short_stats,
            PreviewAudioOptions {
                max_duration_ms: Some(120),
                pace_realtime: false,
            },
        )
        .expect("120ms preview limit must decode");
        assert_eq!(short.duration_ms, 120);
        assert!(short.reached_limit);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn configured_max_duration_resolves_cli_override_then_setting_then_unlimited() {
        let _lock = test_env_lock();
        let data = TestDataDir::new("preview-audio-setting");
        crate::overrides::remove_cli_override(CLI_OVERRIDE_KEY);

        // Default is 0 => unlimited (None).
        assert_eq!(configured_max_duration_ms().unwrap(), None);

        // Saved studio.json setting is honoured, including values > 30,000 ms.
        let mut reg = disc_library::settings_registry::SettingsRegistry::new();
        reg.set_user(
            SETTING_KEY,
            disc_library::settings_registry::SettingValue::Int(45_000),
        )
        .unwrap();
        std::fs::write(data.path.join("studio.json"), reg.to_json_string()).unwrap();
        assert_eq!(configured_max_duration_ms().unwrap(), Some(45_000));

        // CLI override takes precedence over studio.json (both positive and 0=unlimited).
        crate::overrides::set_cli_override(CLI_OVERRIDE_KEY, "--preview-audio-stats-ms", "250");
        assert_eq!(configured_max_duration_ms().unwrap(), Some(250));
        crate::overrides::set_cli_override(CLI_OVERRIDE_KEY, "--preview-audio-stats-ms", "0");
        assert_eq!(configured_max_duration_ms().unwrap(), None);
        crate::overrides::remove_cli_override(CLI_OVERRIDE_KEY);
    }

    #[test]
    fn preview_audio_decodes_ac3_mp2_and_rejects_reserved_or_invalid_streams() {
        let dir = scratch("codecs");

        // AC-3
        let ac3_path = dir.join("title_ac3.vob");
        let ac3_stream = ac3::generate_ac3_stream(4, Ac3Role::Main);
        let mut ps = Vec::new();
        ps.extend_from_slice(&mpeg2_pack_header());
        ps.extend(pes_packet(0xE0, &sample_video_es()));
        for (idx, chunk) in ac3_stream.chunks(1024).enumerate() {
            let mut body = if idx == 0 {
                vec![0x80, 0x01, 0x00, 0x01]
            } else {
                vec![0x80, 0x00, 0x00, 0x00]
            };
            body.extend_from_slice(chunk);
            ps.extend(pes_packet(0xBD, &body));
        }
        std::fs::write(&ac3_path, &ps).unwrap();
        let ac3_stats = Arc::new(PreviewAudio::default());
        let ac3_rec = preview_mpeg_ps_audio_with_options(
            &ac3_path,
            &ac3_stats,
            PreviewAudioOptions {
                max_duration_ms: None,
                pace_realtime: false,
            },
        )
        .expect("AC-3 preview must decode");
        assert_eq!(ac3_rec.codec, "ac3");
        assert!(ac3_rec.peak > 0);

        // MP2
        let mut mp2_frame = vec![0u8; 576];
        mp2_frame[0] = 0xFF;
        mp2_frame[1] = 0xFD;
        mp2_frame[2] = 0xA4;
        mp2_frame[3] = 0x00;
        let mut bit_pos = 32usize;
        let mut put = |val: u32, width: u8| {
            for shift in (0..width).rev() {
                let b = ((val >> shift) & 1) as u8;
                mp2_frame[bit_pos >> 3] |= b << (7 - (bit_pos & 7));
                bit_pos += 1;
            }
        };
        put(2, 4);
        put(2, 4);
        for sb in 1..27 {
            let nbal = if sb < 11 {
                4
            } else if sb < 23 {
                3
            } else {
                2
            };
            put(0, nbal);
            put(0, nbal);
        }
        put(2, 2);
        put(2, 2);
        put(6, 6);
        put(9, 6);
        for gr in 0..12u32 {
            for _ in 0..3 {
                put((gr + 1) % 7, 3);
            }
            for _ in 0..3 {
                put((6 - (gr % 7)).min(6), 3);
            }
        }
        let expected_mp2 = mp2::decode_pcm(&mp2_frame).expect("reference MP2 decode");
        let mp2_path = dir.join("title_mp2.mpg");
        let mut ps = Vec::new();
        ps.extend_from_slice(&mpeg2_pack_header());
        ps.extend(pes_packet(0xE0, &sample_video_es()));
        ps.extend(pes_packet(0xC0, &mp2_frame));
        std::fs::write(&mp2_path, &ps).unwrap();
        let mp2_stats = Arc::new(PreviewAudio::default());
        let mp2_rec = preview_mpeg_ps_audio_with_options(
            &mp2_path,
            &mp2_stats,
            PreviewAudioOptions {
                max_duration_ms: None,
                pace_realtime: false,
            },
        )
        .expect("MP2 preview must decode");
        assert_eq!(mp2_rec.codec, "mp2");
        assert_eq!(mp2_rec.decoded_samples, expected_mp2.samples.len() as u64);

        // Reserved quant=3 DVD LPCM must fail honestly.
        let reserved_path = dir.join("reserved_lpcm.vob");
        write_lpcm_vob(&reserved_path, (3 << 6) | 1, &[0u8; 24]);
        let err = preview_mpeg_ps_audio_with_options(
            &reserved_path,
            &Arc::new(PreviewAudio::default()),
            PreviewAudioOptions {
                max_duration_ms: None,
                pace_realtime: false,
            },
        )
        .unwrap_err();
        assert!(err.contains("reserved DVD LPCM"), "unexpected error: {err}");

        // Mid-stream bit-depth change (16-bit -> 24-bit) must fail honestly.
        let changed_path = dir.join("changed_lpcm.vob");
        let mut ps = Vec::new();
        ps.extend_from_slice(&mpeg2_pack_header());
        ps.extend(pes_packet(0xE0, &sample_video_es()));
        let mut b1 = vec![0xA0, 0x01, 0x00, 0x04, 0x00, 0x01, 0x80];
        b1.extend_from_slice(&[0x10, 0x00, 0x10, 0x00]);
        ps.extend(pes_packet(0xBD, &b1));
        let mut b2 = vec![0xA0, 0x01, 0x00, 0x04, 0x00, (2 << 6) | 1, 0x80];
        b2.extend_from_slice(&[0x10u8; 12]);
        ps.extend(pes_packet(0xBD, &b2));
        std::fs::write(&changed_path, &ps).unwrap();
        let err = preview_mpeg_ps_audio_with_options(
            &changed_path,
            &Arc::new(PreviewAudio::default()),
            PreviewAudioOptions {
                max_duration_ms: None,
                pace_realtime: false,
            },
        )
        .unwrap_err();
        assert!(err.contains("format changed"), "unexpected error: {err}");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
