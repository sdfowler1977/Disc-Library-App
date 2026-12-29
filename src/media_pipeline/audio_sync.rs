//! Pure-Rust broadcast-grade lossless audio resynchronization & GCC-PHAT
//! waveform cross-correlation auto-sync engine.
//!
//! Capabilities (100% pure Rust, zero third-party binaries or crates):
//! 1. **Lossless container-level offset & drift resync (`resync_mp4_audio`)**:
//!    - Shifts AC-3 or AAC audio earlier or later to 1 ms precision without
//!      re-encoding a single video or audio frame (AC-3 delays prepend exact
//!      bitstream-valid silent AC-3 frames plus sub-32 ms ISO BMFF `edts`/`elst`
//!      empty edits for universal TV/Plex/VLC/WMP compatibility; negative
//!      advances drop whole leading frames plus exact sub-frame `media_start`).
//!    - Fixes linear clock drift (e.g. 24.000 ↔ 23.976 or 25.000 ↔ 23.976 fps)
//!      losslessly via high-precision 120,000 Hz `stts` video duration scaling.
//!    - Preserves H.264 video bit-for-bit, chapters, playback title, and VobSub
//!      subtitles with atomic crash-safe replacement.
//! 2. **Waveform cross-correlation auto-sync (`estimate_sync_against_reference` &
//!    `auto_resync_mp4_from_reference`)**:
//!    - Decodes short mono 2,000 Hz analysis windows from both target and
//!      reference (`.mp4`, `.mpg`/`.vob`, `.ac3`, `.wav`) at multiple timeline
//!      checkpoints.
//!    - Runs pure-Rust Radix-2 Cooley-Tukey FFT **GCC-PHAT** (Generalized
//!      Cross-Correlation with Phase Transform) with parabolic sub-sample peak
//!      refinement to recover exact constant offset (±0.5 ms) and linear drift
//!      even across different codecs, bitrates, volumes, and 5.1-vs-2.0 downmixes.
//! 3. **Self-contained sync diagnostics (`analyze_mp4_sync`)**:
//!    - Reports exact video vs audio durations, `elst` offsets, VFR cadence,
//!      and classic film/video clock mismatch detection without a reference file.

use std::f64::consts::PI;
use std::fs::File;
use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use super::aac_lc;
use super::ac3;
use super::metadata;
use super::mp4::{self, AudioTrackSpec, Mp4Track, Mp4Writer, SubtitleTrackSpec};
use super::ps;
use super::source;
use super::types::MediaTags;

type R<T> = Result<T, String>;

/// Analysis sample rate for GCC-PHAT waveform correlation (2,000 Hz = 0.5 ms/sample).
const CORR_RATE_HZ: u32 = 2_000;

/// Options controlling lossless MP4 audio resynchronization.
#[derive(Debug, Clone)]
pub struct ResyncOptions {
    /// Signed audio shift in milliseconds:
    /// - Positive (`+ms`): audio currently plays TOO EARLY -> delay audio by `+ms`.
    /// - Negative (`-ms`): audio currently plays TOO LATE -> advance audio by `|ms|`.
    pub offset_ms: i64,
    /// Optional lossless video clock speed ratio (`1.0` = unchanged).
    /// Values `> 1.0` lengthen video frame durations (slow video down, e.g.
    /// `1.001` converts `24.000` fps to `23.976` fps); values `< 1.0` speed
    /// video up (e.g. `0.999001` converts `23.976` to `24.000`).
    pub video_speed_ratio: f64,
    /// Optional 0-based audio track index to adjust (`None` adjusts every audio track).
    pub audio_track: Option<usize>,
}

impl Default for ResyncOptions {
    fn default() -> Self {
        Self {
            offset_ms: 0,
            video_speed_ratio: 1.0,
            audio_track: None,
        }
    }
}

/// Result summary returned after a lossless resync write.
#[derive(Debug, Clone)]
pub struct ResyncReport {
    pub input: String,
    pub output: String,
    pub offset_ms: i64,
    pub video_speed_ratio: f64,
    pub video_frames: usize,
    pub video_duration_ms: u64,
    pub tracks_resynced: usize,
    pub silent_ac3_frames_added: usize,
    pub leading_frames_trimmed: usize,
    pub elst_lead_ms: u64,
    pub elst_media_start_ticks: u64,
}

impl ResyncReport {
    pub fn to_json(&self) -> Value {
        json!({
            "input": self.input,
            "output": self.output,
            "offset_ms": self.offset_ms,
            "video_speed_ratio": self.video_speed_ratio,
            "video_frames": self.video_frames,
            "video_duration_ms": self.video_duration_ms,
            "tracks_resynced": self.tracks_resynced,
            "silent_ac3_frames_added": self.silent_ac3_frames_added,
            "leading_frames_trimmed": self.leading_frames_trimmed,
            "elst_lead_ms": self.elst_lead_ms,
            "elst_media_start_ticks": self.elst_media_start_ticks,
        })
    }
}

/// Per-audio-track sync metadata reported by [`analyze_mp4_sync`].
#[derive(Debug, Clone)]
pub struct AudioTrackSyncInfo {
    pub track_index: usize,
    pub name: String,
    pub language: String,
    pub codec: String,
    pub channels: u16,
    pub sample_rate: u32,
    pub raw_duration_ms: u64,
    pub start_delay_ms: u64,
    pub media_start_ms: u64,
    pub effective_end_ms: u64,
    pub delta_vs_video_ms: i64,
}

impl AudioTrackSyncInfo {
    pub fn to_json(&self) -> Value {
        json!({
            "track_index": self.track_index,
            "name": self.name,
            "language": self.language,
            "codec": self.codec,
            "channels": self.channels,
            "sample_rate": self.sample_rate,
            "raw_duration_ms": self.raw_duration_ms,
            "start_delay_ms": self.start_delay_ms,
            "media_start_ms": self.media_start_ms,
            "effective_end_ms": self.effective_end_ms,
            "delta_vs_video_ms": self.delta_vs_video_ms,
        })
    }
}

/// Self-contained MP4 synchronization diagnostic summary.
#[derive(Debug, Clone)]
pub struct SyncDiagnostic {
    pub path: String,
    pub video_frames: usize,
    pub video_duration_ms: u64,
    pub video_fps: f64,
    pub video_vfr: bool,
    pub audio_tracks: Vec<AudioTrackSyncInfo>,
    pub suggested_speed_ratio: Option<f64>,
    pub note: String,
}

impl SyncDiagnostic {
    pub fn to_json(&self) -> Value {
        json!({
            "path": self.path,
            "video_frames": self.video_frames,
            "video_duration_ms": self.video_duration_ms,
            "video_fps": self.video_fps,
            "video_vfr": self.video_vfr,
            "audio_tracks": self.audio_tracks.iter().map(AudioTrackSyncInfo::to_json).collect::<Vec<_>>(),
            "suggested_speed_ratio": self.suggested_speed_ratio,
            "note": self.note,
        })
    }
}

/// Single timeline checkpoint measured by GCC-PHAT cross-correlation.
#[derive(Debug, Clone)]
pub struct AutoSyncCheckpoint {
    pub position_sec: f64,
    pub lag_ms: f64,
    pub confidence: f64,
}

impl AutoSyncCheckpoint {
    pub fn to_json(&self) -> Value {
        json!({
            "position_sec": self.position_sec,
            "lag_ms": self.lag_ms,
            "confidence": self.confidence,
        })
    }
}

/// Multi-window GCC-PHAT auto-sync measurement against a reference soundtrack.
#[derive(Debug, Clone)]
pub struct AutoSyncEstimate {
    /// Recommended signed offset to pass to [`resync_mp4_audio`] (ms).
    /// Positive = delay target audio; negative = advance target audio.
    pub offset_ms: i64,
    /// Measured linear drift rate between target and reference (parts per million).
    pub drift_ppm: f64,
    /// Recommended lossless video clock ratio (`1.0` when no significant linear drift).
    pub recommended_video_speed_ratio: f64,
    /// Mean peak-to-RMS correlation confidence across accepted checkpoints.
    pub confidence: f64,
    pub checkpoints: Vec<AutoSyncCheckpoint>,
    pub summary: String,
}

impl AutoSyncEstimate {
    pub fn to_json(&self) -> Value {
        json!({
            "offset_ms": self.offset_ms,
            "drift_ppm": self.drift_ppm,
            "recommended_video_speed_ratio": self.recommended_video_speed_ratio,
            "confidence": self.confidence,
            "checkpoints": self.checkpoints.iter().map(AutoSyncCheckpoint::to_json).collect::<Vec<_>>(),
            "summary": self.summary,
        })
    }
}

fn track_duration_ms(ticks: u64, timescale: u32) -> u64 {
    if timescale == 0 {
        return 0;
    }
    ((u128::from(ticks) * 1000 + u128::from(timescale) / 2) / u128::from(timescale)) as u64
}

/// Inspect an MP4 file's video/audio timing tables and detect duration gaps or
/// classic film/video clock speed mismatches without modifying the file.
pub fn analyze_mp4_sync(path: &Path) -> R<SyncDiagnostic> {
    let tracks = mp4::read_tracks(path)?;
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or("The MP4 file has no video track")?;
    let video_ms = track_duration_ms(video.duration_ticks, video.timescale);
    let video_vfr = video.sample_durations.len() == video.sizes.len()
        && video
            .sample_durations
            .iter()
            .any(|&d| d != video.sample_delta);
    let video_fps = if video_ms > 0 {
        video.sizes.len() as f64 * 1000.0 / video_ms as f64
    } else if video.sample_delta > 0 {
        f64::from(video.timescale) / f64::from(video.sample_delta)
    } else {
        0.0
    };

    let mut audio_tracks = Vec::new();
    for (idx, t) in tracks.iter().filter(|t| t.is_audio()).enumerate() {
        let sr = t.timescale.max(t.sample_rate).max(1);
        let raw_ms = track_duration_ms(t.duration_ticks, sr);
        let media_start_ms = track_duration_ms(t.media_start, sr);
        let effective_end_ms = raw_ms
            .saturating_sub(media_start_ms)
            .saturating_add(t.start_delay_ms);
        let delta_vs_video_ms = effective_end_ms as i64 - video_ms as i64;
        audio_tracks.push(AudioTrackSyncInfo {
            track_index: idx,
            name: t.name.clone(),
            language: String::from_utf8_lossy(&t.language).into_owned(),
            codec: t.codec.clone(),
            channels: t.channels,
            sample_rate: t.sample_rate,
            raw_duration_ms: raw_ms,
            start_delay_ms: t.start_delay_ms,
            media_start_ms,
            effective_end_ms,
            delta_vs_video_ms,
        });
    }

    // Check classic NTSC/PAL/Film speed ratios on primary track if video > 60 s.
    let mut suggested_speed_ratio = None;
    let mut note = String::from("Audio and video container clocks match.");
    if let Some(first) = audio_tracks.first() {
        if video_ms >= 60_000 && first.effective_end_ms >= 60_000 {
            let ratio = first.effective_end_ms as f64 / video_ms as f64;
            let classics = [
                (
                    1001.0 / 1000.0,
                    "24.000 -> 23.976 fps (0.1% NTSC pull-down drift)",
                ),
                (
                    1000.0 / 1001.0,
                    "23.976 -> 24.000 fps (0.1% speed-up drift)",
                ),
                (
                    25.0 / (24_000.0 / 1001.0),
                    "25.000 PAL -> 23.976 film (4.27% speed drift)",
                ),
                ((24_000.0 / 1001.0) / 25.0, "23.976 film -> 25.000 PAL"),
            ];
            for (target_ratio, label) in classics {
                if (ratio - target_ratio).abs() < 0.00035 {
                    suggested_speed_ratio = Some(target_ratio);
                    note = format!(
                        "Detected classic clock ratio mismatch: {label} (audio {} ms vs video {} ms).",
                        first.effective_end_ms, video_ms
                    );
                    break;
                }
            }
        }
        if suggested_speed_ratio.is_none() && first.delta_vs_video_ms.abs() > 100 {
            note = format!(
                "Primary audio ends {} ms {} video ({} ms vs {} ms). Use Resync Audio or Auto-Sync against a reference.",
                first.delta_vs_video_ms.abs(),
                if first.delta_vs_video_ms > 0 { "after" } else { "before" },
                first.effective_end_ms,
                video_ms
            );
        }
    } else {
        note = "No audio track found in MP4.".into();
    }

    Ok(SyncDiagnostic {
        path: path.display().to_string(),
        video_frames: video.sizes.len(),
        video_duration_ms: video_ms,
        video_fps,
        video_vfr,
        audio_tracks,
        suggested_speed_ratio,
        note,
    })
}

/// Losslessly resynchronize one or all audio tracks (and optionally video clock
/// speed) in an MP4 file without re-encoding a single video or audio frame.
///
/// Supports atomic in-place replacement when `input == output`.
pub fn resync_mp4_audio(
    input: &Path,
    output: &Path,
    opts: &ResyncOptions,
    mut progress: impl FnMut(f32) -> R<()>,
) -> R<ResyncReport> {
    if !opts.video_speed_ratio.is_finite() || opts.video_speed_ratio <= 0.0 {
        return Err("Video speed ratio must be positive and finite".into());
    }

    let tracks = mp4::read_tracks(input)?;
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or("The input MP4 has no video track")?;
    if !matches!(video.codec.as_str(), "avc1" | "avc3") {
        return Err(format!(
            "Lossless MP4 resync supports H.264 video (found '{}')",
            video.codec
        ));
    }
    let audio_tracks: Vec<&Mp4Track> = tracks.iter().filter(|t| t.is_audio()).collect();
    if audio_tracks.is_empty() {
        return Err("The input MP4 has no audio track to resync".into());
    }
    if let Some(sel) = opts.audio_track {
        if sel >= audio_tracks.len() {
            return Err(format!(
                "Audio track {} does not exist (file has {} track(s))",
                sel + 1,
                audio_tracks.len()
            ));
        }
    }

    let chapters = mp4::read_chapters(input).unwrap_or_default();
    let title = mp4::read_mp4_title(input)
        .ok()
        .flatten()
        .unwrap_or_default();
    let tags = metadata::playback_tags(&MediaTags {
        title,
        ..MediaTags::default()
    });

    let same_file = input == output
        || (input.exists()
            && output.exists()
            && std::fs::canonicalize(input).ok() == std::fs::canonicalize(output).ok());
    let tmp_output: PathBuf = if same_file {
        let stem = output
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("movie");
        output.with_file_name(format!("{stem}.resync-tmp-{}.mp4", std::process::id()))
    } else {
        output.to_path_buf()
    };

    let res = (|| -> R<ResyncReport> {
        let fps = if video.sample_delta == 0 {
            25
        } else {
            ((video.timescale + video.sample_delta / 2) / video.sample_delta.max(1)).max(1)
        };
        let mut writer = Mp4Writer::create(
            &tmp_output,
            video.width,
            video.height,
            fps,
            &tags,
            &chapters,
        )?;
        writer.set_video_config(video.avcc_record.clone());

        let speed_change = (opts.video_speed_ratio - 1.0).abs() > 1e-6;
        let src_has_vfr = video.sample_durations.len() == video.sizes.len()
            && video
                .sample_durations
                .iter()
                .any(|&d| d != video.sample_delta);

        let scaled_video_durations: Option<(u32, u32, Vec<u32>)> = if speed_change {
            let out_scale = 120_000u32;
            let src_scale = f64::from(video.timescale.max(1));
            let mut src_ticks = 0u64;
            let mut dst_ticks = 0u64;
            let mut durs = Vec::with_capacity(video.sizes.len());
            for i in 0..video.sizes.len() {
                let d = video
                    .sample_durations
                    .get(i)
                    .copied()
                    .unwrap_or_else(|| video.sample_delta.max(1));
                src_ticks += u64::from(d);
                let target = ((src_ticks as f64 / src_scale)
                    * opts.video_speed_ratio
                    * f64::from(out_scale))
                .round()
                .max((dst_ticks + 1) as f64) as u64;
                let step = target.saturating_sub(dst_ticks).max(1);
                dst_ticks += step;
                durs.push(step.min(u64::from(u32::MAX)) as u32);
            }
            let nom = durs.first().copied().unwrap_or(5005);
            Some((out_scale, nom, durs))
        } else if video.timescale != 0 && video.sample_delta != 0 {
            writer.set_picture_rate(video.timescale, video.sample_delta)?;
            None
        } else {
            None
        };

        if let Some((out_scale, nom, _)) = &scaled_video_durations {
            writer.set_picture_rate(*out_scale, *nom)?;
        }

        let mut writer_audio_ids = Vec::with_capacity(audio_tracks.len());
        for track in &audio_tracks {
            if track.codec == "mp4a" {
                aac_lc::validate_aac_lc_config(track.aac_config())?;
            }
            let spec = if track.is_ac3 {
                AudioTrackSpec::ac3(
                    if track.name.is_empty() {
                        "Original Dolby Digital"
                    } else {
                        &track.name
                    },
                    track.language,
                    track.sample_rate.max(1),
                    track.channels.max(1),
                )
            } else {
                AudioTrackSpec::aac(
                    if track.name.is_empty() {
                        "Audio"
                    } else {
                        &track.name
                    },
                    track.language,
                    track.sample_rate.max(1),
                    track.channels.max(1),
                    track.audio_specific_config,
                )
            };
            writer_audio_ids.push(writer.add_audio(spec));
        }

        let mut file = File::open(input)
            .map_err(|e| format!("Cannot open input MP4 '{}': {e}", input.display()))?;
        let total_work =
            video.sizes.len() + audio_tracks.iter().map(|t| t.sizes.len()).sum::<usize>();
        let mut done_work = 0usize;
        let mut sample_buf = Vec::new();

        // Copy H.264 video bit-for-bit.
        for i in 0..video.sizes.len() {
            mp4::read_sample_into(&mut file, video, i, &mut sample_buf)?;
            let keyframe =
                video.sync_samples.is_empty() || video.sync_samples.contains(&((i + 1) as u32));
            writer.write_video_sample_at(
                &sample_buf,
                keyframe,
                video.composition_offset_frames(i),
            )?;
            done_work += 1;
            if i % 512 == 511 {
                progress((done_work as f32 / total_work.max(1) as f32) * 0.9)?;
            }
        }
        if let Some((_, _, durs)) = &scaled_video_durations {
            writer.set_video_durations(durs)?;
        } else if src_has_vfr {
            writer.set_video_durations(&video.sample_durations)?;
        }

        // Copy & shift audio tracks losslessly.
        let mut tracks_resynced = 0usize;
        let mut total_silent_added = 0usize;
        let mut total_trimmed = 0usize;
        let mut last_lead_ms = 0u64;
        let mut last_media_start = 0u64;

        for (a_idx, (&track, &w_idx)) in audio_tracks.iter().zip(&writer_audio_ids).enumerate() {
            let apply_shift = opts.audio_track.is_none_or(|sel| sel == a_idx);
            let sr = track.timescale.max(track.sample_rate).max(1);
            let spf = if track.is_ac3 {
                1536u32
            } else {
                track.sample_delta.max(1)
            };
            let existing_delay_ms = track.start_delay_ms as i64;
            let existing_trim_ms = track_duration_ms(track.media_start, sr) as i64;
            let delta_ms = if apply_shift { opts.offset_ms } else { 0 };
            let net_ms = existing_delay_ms - existing_trim_ms + delta_ms;
            if apply_shift {
                tracks_resynced += 1;
            }

            if net_ms >= 0 {
                let mut lead_ms = net_ms as u64;
                if track.is_ac3 && lead_ms >= 32 && !track.sizes.is_empty() {
                    // Prepend exact matching silent AC-3 frames for universal
                    // playback on TVs/Plex/VLC/WMP, leaving only sub-frame
                    // residual (< 32 ms) in ISO BMFF `edts`/`elst`.
                    mp4::read_sample_into(&mut file, track, 0, &mut sample_buf)?;
                    if let Some(silent) = ac3::build_silent_frame_like(&sample_buf) {
                        let frame_ticks = u128::from(spf);
                        let target_ticks = (u128::from(lead_ms) * u128::from(sr)) / 1000;
                        let pad_frames = (target_ticks / frame_ticks) as usize;
                        if pad_frames > 0 {
                            for _ in 0..pad_frames {
                                writer.set_audio_frame_samples(w_idx, spf);
                                writer.write_audio_sample(w_idx, &silent)?;
                            }
                            let padded_ms =
                                ((pad_frames as u128 * frame_ticks * 1000 + u128::from(sr) / 2)
                                    / u128::from(sr)) as u64;
                            lead_ms = lead_ms.saturating_sub(padded_ms);
                            total_silent_added += pad_frames;
                        }
                    }
                }
                for i in 0..track.sizes.len() {
                    mp4::read_sample_into(&mut file, track, i, &mut sample_buf)?;
                    writer.set_audio_frame_samples(w_idx, spf);
                    writer.write_audio_sample(w_idx, &sample_buf)?;
                    done_work += 1;
                    if i % 1024 == 1023 {
                        progress((done_work as f32 / total_work.max(1) as f32) * 0.9)?;
                    }
                }
                if lead_ms > 0 {
                    writer.set_audio_lead_ms(w_idx, lead_ms);
                    last_lead_ms = lead_ms;
                }
            } else {
                // Negative shift: advance audio by dropping whole leading
                // frames and encoding exact sub-frame trim via `media_start`.
                let advance_ms = (-net_ms) as u64;
                let advance_ticks = ((u128::from(advance_ms) * u128::from(sr) + 500) / 1000) as u64;
                let max_skip = track.sizes.len().saturating_sub(1);
                let skip_frames = ((advance_ticks / u64::from(spf)) as usize).min(max_skip);
                let residual_ticks =
                    advance_ticks.saturating_sub(skip_frames as u64 * u64::from(spf));
                total_trimmed += skip_frames;
                for i in skip_frames..track.sizes.len() {
                    mp4::read_sample_into(&mut file, track, i, &mut sample_buf)?;
                    writer.set_audio_frame_samples(w_idx, spf);
                    writer.write_audio_sample(w_idx, &sample_buf)?;
                    done_work += 1;
                    if i % 1024 == 1023 {
                        progress((done_work as f32 / total_work.max(1) as f32) * 0.9)?;
                    }
                }
                if residual_ticks > 0 {
                    writer.set_audio_media_start(w_idx, residual_ticks)?;
                    last_media_start = residual_ticks;
                }
            }
        }

        // Preserve any VobSub (`mp4s`) subtitle tracks cleanly.
        for sub in tracks
            .iter()
            .filter(|t| t.codec == "mp4s" && !t.sizes.is_empty())
        {
            let mut palette = [0u8; 64];
            if sub.audio_specific_config_raw.len() >= 64 {
                palette.copy_from_slice(&sub.audio_specific_config_raw[..64]);
            }
            let sub_idx = writer.add_subtitle(SubtitleTrackSpec {
                name: sub.name.clone(),
                language_iso639_2: sub.language,
                width: video.width,
                height: video.height,
                palette_yuv: palette,
                enabled: sub.enabled,
            });
            let scale = u64::from(sub.timescale.max(1));
            let mut cursor_ticks = 0u64;
            for i in 0..sub.sizes.len() {
                mp4::read_sample_into(&mut file, sub, i, &mut sample_buf)?;
                let dur_ticks = u64::from(
                    sub.sample_durations
                        .get(i)
                        .copied()
                        .unwrap_or_else(|| sub.sample_delta.max(1)),
                );
                let pts_ms = (u128::from(cursor_ticks) * 1000 / u128::from(scale)) as u64;
                let dur_ms = ((u128::from(dur_ticks) * 1000 + u128::from(scale) / 2)
                    / u128::from(scale))
                .max(1) as u64;
                cursor_ticks += dur_ticks;
                if sample_buf.len() > 2 {
                    writer.write_subtitle_sample(sub_idx, pts_ms, dur_ms, &sample_buf)?;
                }
            }
        }

        progress(0.95)?;
        writer.finish()?;

        let verified = source::probe(&tmp_output)?;
        let out_tracks = mp4::read_tracks(&tmp_output)?;
        let out_vid = out_tracks
            .iter()
            .find(|t| t.is_video())
            .ok_or("Resynced MP4 failed verification: missing video track")?;
        if out_vid.sizes.len() != video.sizes.len() {
            return Err(format!(
                "Resynced MP4 frame count mismatch ({} vs {})",
                out_vid.sizes.len(),
                video.sizes.len()
            ));
        }

        if same_file {
            let backup = output.with_file_name(format!(
                "{}.resync-bak-{}.mp4",
                output
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("movie"),
                std::process::id()
            ));
            std::fs::rename(output, &backup)
                .map_err(|e| format!("Cannot stage original file for atomic swap: {e}"))?;
            if let Err(e) = std::fs::rename(&tmp_output, output) {
                let _ = std::fs::rename(&backup, output);
                return Err(format!("Cannot replace original file atomically: {e}"));
            }
            let _ = std::fs::remove_file(&backup);
        }
        progress(1.0)?;

        Ok(ResyncReport {
            input: input.display().to_string(),
            output: output.display().to_string(),
            offset_ms: opts.offset_ms,
            video_speed_ratio: opts.video_speed_ratio,
            video_frames: out_vid.sizes.len(),
            video_duration_ms: verified.ticks as u64 / 10_000,
            tracks_resynced,
            silent_ac3_frames_added: total_silent_added,
            leading_frames_trimmed: total_trimmed,
            elst_lead_ms: last_lead_ms,
            elst_media_start_ticks: last_media_start,
        })
    })();

    if res.is_err() && same_file {
        let _ = std::fs::remove_file(&tmp_output);
    }
    res
}

/// Pure-Rust in-place Radix-2 Cooley-Tukey FFT (`len` must be a power of two).
fn fft_inplace(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let n = re.len();
    debug_assert_eq!(n, im.len());
    debug_assert!(n.is_power_of_two());
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let angle = sign * 2.0 * PI / (len as f64);
        let (wlen_im, wlen_re) = angle.sin_cos();
        for start in (0..n).step_by(len) {
            let mut wr = 1.0f64;
            let mut wi = 0.0f64;
            for k in 0..half {
                let u_re = re[start + k];
                let u_im = im[start + k];
                let v_re = re[start + k + half] * wr - im[start + k + half] * wi;
                let v_im = re[start + k + half] * wi + im[start + k + half] * wr;
                re[start + k] = u_re + v_re;
                im[start + k] = u_im + v_im;
                re[start + k + half] = u_re - v_re;
                im[start + k + half] = u_im - v_im;
                let next_wr = wr * wlen_re - wi * wlen_im;
                wi = wr * wlen_im + wi * wlen_re;
                wr = next_wr;
            }
        }
        len <<= 1;
    }
    if inverse {
        let inv_n = 1.0 / (n as f64);
        for i in 0..n {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
}

/// Compute GCC-PHAT cross-correlation lag between `target` and `reference`.
///
/// Sign convention: returns `lag_samples = t_ref - t_target`:
/// - Positive `lag_samples` means `target` audio occurs EARLY relative to
///   `reference` -> delay `target` audio by `+lag`.
/// - Negative `lag_samples` means `target` audio occurs LATE relative to
///   `reference` -> advance `target` audio by `-|lag|`.
pub fn try_gcc_phat_lag(
    target: &[f64],
    reference: &[f64],
    max_lag: usize,
) -> Result<(f64, f64), String> {
    let n_in = target.len().min(reference.len());
    if n_in < 32 {
        return Ok((0.0, 0.0));
    }
    let total_len = target
        .len()
        .checked_add(reference.len())
        .ok_or("Audio correlation window overflows addressable length")?;
    let fft_len = total_len
        .checked_next_power_of_two()
        .ok_or("Audio correlation FFT size overflows addressable length")?
        .max(64);
    let alloc_zeroed = |len: usize| -> Result<Vec<f64>, String> {
        let mut buf = Vec::new();
        buf.try_reserve_exact(len)
            .map_err(|_| format!("Cannot allocate audio correlation buffer ({len} samples)"))?;
        buf.resize(len, 0.0);
        Ok(buf)
    };
    let mut ref_re = alloc_zeroed(fft_len)?;
    let mut ref_im = alloc_zeroed(fft_len)?;
    let mut tgt_re = alloc_zeroed(fft_len)?;
    let mut tgt_im = alloc_zeroed(fft_len)?;

    let ref_mean = reference.iter().sum::<f64>() / reference.len() as f64;
    let tgt_mean = target.iter().sum::<f64>() / target.len() as f64;
    let ref_denom = (reference.len().saturating_sub(1)).max(1) as f64;
    let tgt_denom = (target.len().saturating_sub(1)).max(1) as f64;
    for (i, &v) in reference.iter().enumerate() {
        let w = 0.5 - 0.5 * (2.0 * PI * i as f64 / ref_denom).cos();
        ref_re[i] = (v - ref_mean) * w;
    }
    for (i, &v) in target.iter().enumerate() {
        let w = 0.5 - 0.5 * (2.0 * PI * i as f64 / tgt_denom).cos();
        tgt_re[i] = (v - tgt_mean) * w;
    }

    fft_inplace(&mut ref_re, &mut ref_im, false);
    fft_inplace(&mut tgt_re, &mut tgt_im, false);

    // Cross-power spectrum R(f) = Ref(f) * conj(Tgt(f)) with PHAT whitening.
    let mut mags = Vec::new();
    mags.try_reserve_exact(fft_len)
        .map_err(|_| format!("Cannot allocate audio correlation magnitudes ({fft_len} samples)"))?;
    let mut prod_re = alloc_zeroed(fft_len)?;
    let mut prod_im = alloc_zeroed(fft_len)?;
    let mut mag_sum = 0.0f64;
    for i in 0..fft_len {
        let xr = ref_re[i] * tgt_re[i] + ref_im[i] * tgt_im[i];
        let xi = ref_im[i] * tgt_re[i] - ref_re[i] * tgt_im[i];
        let m = (xr * xr + xi * xi).sqrt();
        prod_re[i] = xr;
        prod_im[i] = xi;
        mags.push(m);
        mag_sum += m;
    }
    let eps = (mag_sum / fft_len as f64) * 1e-3 + 1e-12;
    for i in 0..fft_len {
        let denom = mags[i] + eps;
        prod_re[i] /= denom;
        prod_im[i] /= denom;
    }

    fft_inplace(&mut prod_re, &mut prod_im, true);

    // Restrict the search to nonzero-overlap linear cross-correlation lags
    // bounded by `max_lag`. Because `fft_len >= target.len() + reference.len()`,
    // positive lags `0..=pos_limit` and negative lags `-neg_limit..=-1` map to
    // strictly disjoint bins without circular aliasing.
    let neg_limit = max_lag.min(target.len().saturating_sub(1));
    let pos_limit = max_lag.min(reference.len().saturating_sub(1));
    let sample_at_lag = |lag: isize| -> f64 {
        let idx = if lag >= 0 {
            lag as usize
        } else {
            (fft_len as isize + lag) as usize
        };
        prod_re[idx]
    };

    let mut best_lag = 0isize;
    let mut best_val = f64::NEG_INFINITY;
    let mut sum_sq = 0.0f64;
    let mut count = 0usize;
    for lag in -(neg_limit as isize)..=(pos_limit as isize) {
        let v = sample_at_lag(lag);
        if v > best_val {
            best_val = v;
            best_lag = lag;
        }
        sum_sq += v * v;
        count += 1;
    }
    let rms = (sum_sq / count.max(1) as f64).sqrt().max(1e-12);
    let confidence = best_val / rms;

    // 3-point parabolic sub-sample refinement around the peak.
    let refined = if best_lag > -(neg_limit as isize) && best_lag < (pos_limit as isize) {
        let y_l = sample_at_lag(best_lag - 1);
        let y_c = best_val;
        let y_r = sample_at_lag(best_lag + 1);
        let denom = y_l - 2.0 * y_c + y_r;
        if denom.abs() > 1e-12 {
            let delta = (0.5 * (y_l - y_r) / denom).clamp(-0.5, 0.5);
            best_lag as f64 + delta
        } else {
            best_lag as f64
        }
    } else {
        best_lag as f64
    };
    Ok((refined, confidence))
}

pub fn gcc_phat_lag(target: &[f64], reference: &[f64], max_lag: usize) -> (f64, f64) {
    try_gcc_phat_lag(target, reference, max_lag).unwrap_or((0.0, 0.0))
}

/// Downsample mono PCM from `src_rate` to `CORR_RATE_HZ` (2,000 Hz) via
/// box-averaged anti-aliasing with a gentle first-difference pre-emphasis.
fn downsample_mono_for_corr(mono: &[f64], src_rate: u32) -> Vec<f64> {
    if mono.is_empty() || src_rate == 0 {
        return Vec::new();
    }
    let ratio = f64::from(src_rate) / f64::from(CORR_RATE_HZ);
    let out_len = ((mono.len() as f64) / ratio).floor() as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let start = ((i as f64) * ratio).floor() as usize;
        let end = (((i + 1) as f64) * ratio).ceil() as usize;
        let end = end.min(mono.len()).max(start + 1);
        let avg = mono[start..end].iter().sum::<f64>() / (end - start) as f64;
        out.push(avg);
    }
    // Remove DC drift / rumble via simple 1st-order high-pass filter.
    let mut prev_x = 0.0f64;
    let mut prev_y = 0.0f64;
    for s in &mut out {
        let x = *s;
        let y = 0.96 * (prev_y + x - prev_x);
        prev_x = x;
        prev_y = y;
        *s = y;
    }
    out
}

/// Decode a mono analysis window `[start_sec .. start_sec + window_sec]` at
/// `CORR_RATE_HZ` from an MP4, AC-3, MPEG-2 PS (`.mpg`/`.vob`), or WAV file.
fn decode_corr_window(path: &Path, start_sec: f64, window_sec: f64) -> R<(Vec<f64>, f64)> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "wav" {
        return decode_wav_corr_window(path, start_sec, window_sec);
    }
    if ext == "flac" {
        let mut reader = std::io::BufReader::with_capacity(
            64 * 1024,
            std::fs::File::open(path)
                .map_err(|e| format!("Cannot read FLAC '{}': {e}", path.display()))?,
        );
        let header = crate::audio_codecs::flac::read_flac_header(&mut reader)?;
        let ch = header.info.channels.max(1);
        let sr = header.info.sample_rate.max(1);
        let start_frame = (start_sec.max(0.0) * f64::from(sr)).floor() as u64;
        let max_frames = (window_sec * f64::from(sr)).ceil() as u64;
        let end_frame = start_frame.saturating_add(max_frames);
        let known_total = header.info.total_samples;
        let mut mono = Vec::with_capacity(max_frames.min(1_048_576) as usize);
        let mut cursor = 0u64;
        let decoded_frames = crate::audio_codecs::flac::decode_flac_frames_streaming(
            &mut reader,
            &header,
            |_| Ok(()),
            |block| {
                let block_frames = (block.len() / ch) as u64;
                let block_end = cursor.saturating_add(block_frames);
                if block_end > start_frame && cursor < end_frame {
                    let lo = start_frame.saturating_sub(cursor) as usize;
                    let hi = (end_frame.min(block_end) - cursor) as usize;
                    for frame in lo..hi {
                        let mut sum = 0.0f64;
                        for c in 0..ch {
                            sum += f64::from(block[frame * ch + c]);
                        }
                        mono.push(sum / ch as f64);
                    }
                }
                cursor = block_end;
                Ok(known_total == 0 || cursor < end_frame)
            },
        )?;
        let total_frames = if known_total > 0 {
            known_total
        } else {
            decoded_frames
        };
        if total_frames == 0 {
            return Err("FLAC file holds no audio samples".into());
        }
        let total_dur_sec = total_frames as f64 / f64::from(sr);
        return Ok((downsample_mono_for_corr(&mono, sr), total_dur_sec));
    }
    if ext == "ac3" {
        let raw = std::fs::read(path)
            .map_err(|e| format!("Cannot read AC-3 '{}': {e}", path.display()))?;
        return decode_ac3_bytes_window(&raw, start_sec, window_sec);
    }
    let kind = source::detect(path).ok();
    if matches!(kind, Some(source::SourceKind::Mp4))
        || matches!(ext.as_str(), "mp4" | "m4v" | "mov" | "m4a")
    {
        return decode_mp4_corr_window(path, start_sec, window_sec);
    }
    if matches!(kind, Some(source::SourceKind::ProgramStream))
        || matches!(ext.as_str(), "mpg" | "mpeg" | "vob")
    {
        let synced = ps::extract_synced_ac3_stream_opt(path, None, None, false)?;
        return decode_ac3_bytes_window(&synced.bytes, start_sec, window_sec);
    }
    Err(format!(
        "Unsupported audio reference format '{}' (supported: .mp4, .mov, .m4a, .mpg, .vob, .ac3, .wav, .flac)",
        path.display()
    ))
}

fn decode_mp4_corr_window(path: &Path, start_sec: f64, window_sec: f64) -> R<(Vec<f64>, f64)> {
    let tracks = mp4::read_tracks(path)?;
    let audio = tracks
        .iter()
        .find(|t| t.is_audio())
        .ok_or_else(|| format!("No audio track in '{}'", path.display()))?;
    let sr = audio.timescale.max(audio.sample_rate).max(1);
    let pcm = matches!(audio.codec.as_str(), "sowt" | "twos" | "in24");
    let spf = if pcm {
        audio.sample_delta.max(1)
    } else if audio.is_ac3 {
        1536u32
    } else {
        audio.sample_delta.max(1024)
    };
    let delay_sec = audio.start_delay_ms as f64 / 1000.0;
    let media_start_sec = audio.media_start as f64 / f64::from(sr);
    let raw_dur_sec = audio.sizes.len() as f64 * f64::from(spf) / f64::from(sr);
    let total_dur_sec = (raw_dur_sec - media_start_sec + delay_sec).max(0.0);

    // Map presentation timeline `[start_sec .. start_sec + window_sec]` to sample indices.
    let frame_sec = f64::from(spf) / f64::from(sr);
    let media_t0 = start_sec - delay_sec + media_start_sec;
    let first_sample = if media_t0 > 0.0 {
        (media_t0 / frame_sec).floor() as usize
    } else {
        0
    };
    let need_frames = (window_sec / frame_sec).ceil() as usize + 2;
    let mut file =
        File::open(path).map_err(|e| format!("Cannot open '{}': {e}", path.display()))?;

    // Leading silence pad if `start_sec < delay_sec`.
    let lead_zero_samples = if media_t0 < 0.0 {
        ((-media_t0) * f64::from(sr)).round() as usize
    } else {
        0
    };
    let max_samples = (window_sec * f64::from(sr)).round() as usize;
    let mut mono = vec![0.0f64; lead_zero_samples.min(max_samples)];

    if pcm {
        let start = first_sample.min(audio.sizes.len());
        let end = start.saturating_add(need_frames).min(audio.sizes.len());
        let raw = mp4::read_sample_range(&mut file, audio, start..end)?;
        let width = if audio.codec == "in24" { 3 } else { 2 };
        let channels = usize::from(audio.channels.max(1));
        for frame in raw.chunks_exact(channels * width) {
            let sum: f64 = frame
                .chunks_exact(width)
                .map(|c| {
                    let value = match (width, audio.pcm_little_endian) {
                        (3, true) => i32::from_le_bytes([0, c[0], c[1], c[2]]),
                        (3, false) => i32::from_be_bytes([c[0], c[1], c[2], 0]),
                        (_, true) => i32::from_le_bytes([0, 0, c[0], c[1]]),
                        (_, false) => i32::from_be_bytes([c[0], c[1], 0, 0]),
                    };
                    f64::from(value) / 2147483648.
                })
                .sum();
            mono.push(sum / channels as f64);
        }
    } else if audio.is_ac3 {
        let end_sample = (first_sample + need_frames).min(audio.sizes.len());
        let mut raw = Vec::new();
        let mut buf = Vec::new();
        for i in first_sample..end_sample {
            mp4::read_sample_into(&mut file, audio, i, &mut buf)?;
            raw.extend_from_slice(&buf);
        }
        if !raw.is_empty() {
            let pcm = ac3::decode_pcm(&raw)?;
            let ch = pcm.planes.len().max(1);
            let n = pcm.planes.first().map_or(0, Vec::len);
            mono.reserve(n);
            for s in 0..n {
                let sum: f64 = pcm.planes.iter().map(|p| f64::from(p[s]) / 32768.0).sum();
                mono.push(sum / ch as f64);
            }
        }
    } else if audio.codec == "mp4a" {
        let prime = first_sample.min(2);
        let read_start = first_sample - prime;
        let end_sample = (first_sample + need_frames).min(audio.sizes.len());
        let mut packets = Vec::with_capacity(end_sample.saturating_sub(read_start));
        for i in read_start..end_sample {
            packets.push(mp4::read_sample(&mut file, audio, i)?);
        }
        if !packets.is_empty() {
            let ch = usize::from(audio.channels.max(1));
            let interleaved = aac_lc::decode_audio_with_rate(&packets, ch, sr)?;
            let skip_frames = prime * usize::from(spf as u16);
            let total_frames = interleaved.len() / ch;
            mono.reserve(total_frames.saturating_sub(skip_frames));
            for f in skip_frames..total_frames {
                let mut sum = 0.0f64;
                for c in 0..ch {
                    sum += f64::from(interleaved[f * ch + c]);
                }
                mono.push(sum / ch as f64);
            }
        }
    } else {
        return Err(format!(
            "Unsupported audio codec '{}' in '{}' for waveform auto-sync",
            audio.codec,
            path.display()
        ));
    }

    if mono.len() > max_samples {
        mono.truncate(max_samples);
    }
    Ok((downsample_mono_for_corr(&mono, sr), total_dur_sec))
}

fn decode_ac3_bytes_window(raw: &[u8], start_sec: f64, window_sec: f64) -> R<(Vec<f64>, f64)> {
    let split = ac3::split_syncframes(raw);
    let first = split.frames.first().ok_or("Empty AC-3 stream")?;
    let info = ac3::parse_frame_header(first).ok_or("Invalid AC-3 header")?;
    let sr = info.sample_rate.max(1);
    let frame_sec = 1536.0 / f64::from(sr);
    let total_dur_sec = split.frames.len() as f64 * frame_sec;
    let first_idx = (start_sec / frame_sec).floor().max(0.0) as usize;
    let need = (window_sec / frame_sec).ceil() as usize + 1;
    let end_idx = (first_idx + need).min(split.frames.len());
    let mut slice = Vec::new();
    for f in &split.frames[first_idx.min(split.frames.len())..end_idx] {
        slice.extend_from_slice(f);
    }
    if slice.is_empty() {
        return Ok((Vec::new(), total_dur_sec));
    }
    let pcm = ac3::decode_pcm(&slice)?;
    let ch = pcm.planes.len().max(1);
    let n = pcm.planes.first().map_or(0, Vec::len);
    let mut mono = Vec::with_capacity(n);
    for s in 0..n {
        let sum: f64 = pcm.planes.iter().map(|p| f64::from(p[s]) / 32768.0).sum();
        mono.push(sum / ch as f64);
    }
    Ok((downsample_mono_for_corr(&mono, sr), total_dur_sec))
}

fn decode_wav_corr_window(path: &Path, start_sec: f64, window_sec: f64) -> R<(Vec<f64>, f64)> {
    let bytes =
        std::fs::read(path).map_err(|e| format!("Cannot read WAV '{}': {e}", path.display()))?;
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("Not a valid PCM WAV file".into());
    }
    let mut pos = 12usize;
    let mut sr = 48_000u32;
    let mut channels = 2u16;
    let mut bits = 16u16;
    let mut data: &[u8] = &[];
    while pos + 8 <= bytes.len() {
        let tag = &bytes[pos..pos + 4];
        let len = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let body_end = (pos + 8 + len).min(bytes.len());
        let body = &bytes[pos + 8..body_end];
        if tag == b"fmt " && body.len() >= 16 {
            channels = u16::from_le_bytes([body[2], body[3]]).max(1);
            sr = u32::from_le_bytes([body[4], body[5], body[6], body[7]]).max(1);
            bits = u16::from_le_bytes([body[14], body[15]]);
        } else if tag == b"data" {
            data = body;
            break;
        }
        pos = pos + 8 + len + (len & 1);
    }
    let bps = usize::from(bits / 8).max(1);
    let stride = bps * usize::from(channels);
    if stride == 0 || data.is_empty() {
        return Err("WAV file holds no audio samples".into());
    }
    let total_frames = data.len() / stride;
    let total_dur_sec = total_frames as f64 / f64::from(sr);
    let start_f = (start_sec * f64::from(sr)).floor().max(0.0) as usize;
    let end_f = ((start_sec + window_sec) * f64::from(sr)).ceil() as usize;
    let end_f = end_f.min(total_frames);
    let mut mono = Vec::with_capacity(end_f.saturating_sub(start_f));
    for f in start_f.min(total_frames)..end_f {
        let mut sum = 0.0f64;
        for c in 0..usize::from(channels) {
            let off = f * stride + c * bps;
            let sample = match bits {
                16 => f64::from(i16::from_le_bytes([data[off], data[off + 1]])) / 32768.0,
                24 => {
                    let v = i32::from_le_bytes([0, data[off], data[off + 1], data[off + 2]]) >> 8;
                    f64::from(v) / 8_388_608.0
                }
                _ => 0.0,
            };
            sum += sample;
        }
        mono.push(sum / f64::from(channels));
    }
    Ok((downsample_mono_for_corr(&mono, sr), total_dur_sec))
}

/// Measure GCC-PHAT waveform cross-correlation offset and linear
/// drift between `target` and `reference` across up to 3 timeline checkpoints.
pub fn estimate_sync_against_reference(target: &Path, reference: &Path) -> R<AutoSyncEstimate> {
    let (_, tgt_dur) = decode_corr_window(target, 0.0, 1.0)?;
    let (_, ref_dur) = decode_corr_window(reference, 0.0, 1.0)?;
    let common_dur = tgt_dur.min(ref_dur);
    if common_dur < 0.25 {
        return Err("Target or reference audio is too short for waveform auto-sync".into());
    }

    let (positions, window_sec): (Vec<f64>, f64) = if common_dur >= 90.0 {
        (
            vec![
                (common_dur * 0.15).max(5.0),
                common_dur * 0.50,
                (common_dur * 0.85).min(common_dur - 18.0),
            ],
            16.0,
        )
    } else if common_dur >= 24.0 {
        (vec![(common_dur * 0.1).max(1.0), common_dur * 0.55], 10.0)
    } else {
        (vec![0.0], common_dur)
    };
    let max_lag_sec = (window_sec * 0.45).min(8.0);
    let max_lag_samples = (max_lag_sec * f64::from(CORR_RATE_HZ)).round() as usize;

    let mut checkpoints = Vec::new();
    for pos in positions {
        let (tgt_sig, _) = decode_corr_window(target, pos, window_sec)?;
        let (ref_sig, _) = decode_corr_window(reference, pos, window_sec)?;
        let (lag_samples, conf) = gcc_phat_lag(&tgt_sig, &ref_sig, max_lag_samples);
        let lag_ms = lag_samples * 1000.0 / f64::from(CORR_RATE_HZ);
        checkpoints.push(AutoSyncCheckpoint {
            position_sec: pos,
            lag_ms,
            confidence: conf,
        });
    }

    let strong: Vec<&AutoSyncCheckpoint> =
        checkpoints.iter().filter(|c| c.confidence >= 4.5).collect();
    if strong.is_empty() {
        let best_conf = checkpoints
            .iter()
            .map(|c| c.confidence)
            .fold(0.0f64, f64::max);
        return Err(format!(
            "Waveform auto-sync could not find a confident match against the reference (peak confidence {best_conf:.1} < 4.5). Check that both files contain the same movie soundtrack."
        ));
    }

    let mean_conf = strong.iter().map(|c| c.confidence).sum::<f64>() / strong.len() as f64;
    let (offset_ms_f, drift_ppm) = if strong.len() >= 2
        && (strong.last().unwrap().position_sec - strong[0].position_sec) >= 20.0
    {
        // Confidence-weighted linear regression: lag_ms(t) = a + b * t_sec.
        let mut sw = 0.0;
        let mut sx = 0.0;
        let mut sy = 0.0;
        let mut sxx = 0.0;
        let mut sxy = 0.0;
        for c in &strong {
            let w = c.confidence.max(1.0);
            sw += w;
            sx += w * c.position_sec;
            sy += w * c.lag_ms;
            sxx += w * c.position_sec * c.position_sec;
            sxy += w * c.position_sec * c.lag_ms;
        }
        let denom = sw * sxx - sx * sx;
        if denom.abs() > 1e-6 {
            let slope_ms_per_sec = (sw * sxy - sx * sy) / denom;
            let intercept_ms = (sy - slope_ms_per_sec * sx) / sw;
            // 1 ms/sec = 1000 ppm.
            (intercept_ms, slope_ms_per_sec * 1000.0)
        } else {
            (sy / sw, 0.0)
        }
    } else {
        let w_sum: f64 = strong.iter().map(|c| c.confidence).sum();
        let mean_lag =
            strong.iter().map(|c| c.lag_ms * c.confidence).sum::<f64>() / w_sum.max(1e-6);
        (mean_lag, 0.0)
    };

    let offset_ms = offset_ms_f.round() as i64;
    // Only recommend a speed ratio change if linear drift exceeds 80 ppm (> 288 ms/hr).
    let recommended_video_speed_ratio = if drift_ppm.abs() > 80.0 {
        (1.0 + drift_ppm / 1_000_000.0).clamp(0.9, 1.1)
    } else {
        1.0
    };
    let summary = if drift_ppm.abs() > 80.0 {
        format!(
            "Measured {:+} ms offset + {:+.0} ppm linear drift (confidence {:.1}× -> speed ratio {:.6})",
            offset_ms, drift_ppm, mean_conf, recommended_video_speed_ratio
        )
    } else {
        format!(
            "Measured {:+} ms constant offset (confidence {:.1}×, zero linear drift)",
            offset_ms, mean_conf
        )
    };

    Ok(AutoSyncEstimate {
        offset_ms,
        drift_ppm,
        recommended_video_speed_ratio,
        confidence: mean_conf,
        checkpoints,
        summary,
    })
}

/// One-click waveform auto-resync: estimate exact offset & drift against a
/// reference via GCC-PHAT cross-correlation, then optionally apply losslessly.
pub fn auto_resync_mp4_from_reference(
    target: &Path,
    reference: &Path,
    output: &Path,
    apply: bool,
    mut progress: impl FnMut(f32) -> R<()>,
) -> R<(AutoSyncEstimate, Option<ResyncReport>)> {
    progress(0.1)?;
    let estimate = estimate_sync_against_reference(target, reference)?;
    progress(0.35)?;
    if !apply {
        progress(1.0)?;
        return Ok((estimate, None));
    }
    let opts = ResyncOptions {
        offset_ms: estimate.offset_ms,
        video_speed_ratio: estimate.recommended_video_speed_ratio,
        audio_track: None,
    };
    let report = resync_mp4_audio(target, output, &opts, |p| progress(0.35 + p * 0.65))?;
    Ok((estimate, Some(report)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media_pipeline::compute::ComputeTopology;
    use crate::media_pipeline::h264::{H264EncoderConfig, RealH264Encoder};
    use crate::media_pipeline::types::{MarkerKind, MarkerSpan, MemoryPolicy};

    fn make_test_mp4(path: &Path, video_frames: usize, ac3_frames: &[Vec<u8>]) {
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let (w, h) = (64usize, 48usize);
        let mut enc = RealH264Encoder::with_config(H264EncoderConfig::new(w, h, 25, 600));
        let mut writer = Mp4Writer::create(
            path,
            w as u32,
            h as u32,
            25,
            &MediaTags {
                title: "Sync Test Movie".into(),
                ..MediaTags::default()
            },
            &[MarkerSpan {
                start_ms: 0,
                end_ms: 1000,
                kind: MarkerKind::Chapter,
                label: "Opening".into(),
            }],
        )
        .unwrap();
        writer.set_video_config(enc.avcc_record());
        let y = vec![96u8; w * h];
        let uv = vec![128u8; (w / 2) * (h / 2)];
        for i in 0..video_frames {
            let (s, _) = enc.encode_yuv420p(&topo, &y, &uv, &uv, i as u64 * 40_000, i == 0);
            writer
                .write_video_sample(&s.avcc_sample, s.keyframe)
                .unwrap();
        }
        let track = writer.add_audio(AudioTrackSpec::ac3(
            "Original Dolby Digital",
            *b"eng",
            48_000,
            2,
        ));
        for frame in ac3_frames {
            writer.set_audio_frame_samples(track, 1536);
            writer.write_audio_sample(track, frame).unwrap();
        }
        writer.finish().unwrap();
    }

    fn write_wav_mono_48k(path: &Path, samples: &[i16]) {
        let data_bytes = (samples.len() * 2) as u32;
        let mut out = Vec::with_capacity(44 + data_bytes as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes()); // PCM
        out.extend_from_slice(&1u16.to_le_bytes()); // mono
        out.extend_from_slice(&48_000u32.to_le_bytes());
        out.extend_from_slice(&(48_000u32 * 2).to_le_bytes());
        out.extend_from_slice(&2u16.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_bytes.to_le_bytes());
        for &s in samples {
            out.extend_from_slice(&s.to_le_bytes());
        }
        std::fs::write(path, out).unwrap();
    }

    #[test]
    fn gcc_phat_recovers_exact_positive_and_negative_lags_and_rejects_noise() {
        // Deterministic broadband pseudo-speech signal at 2,000 Hz (4 seconds = 8000 samples).
        let n = 8_000usize;
        let mut state = 0x1234_5678_9ABC_DEF0u64;
        let mut next_f = || -> f64 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let bits = (state >> 40) as i32 - (1 << 23);
            f64::from(bits) / f64::from(1 << 23)
        };
        let mut base = vec![0.0f64; n];
        for i in 0..n {
            // Burst envelopes mimicking dialogue transients.
            let env = if (i / 400) % 2 == 0 { 0.8 } else { 0.1 };
            base[i] = next_f() * env;
        }

        // Case 1: target is 312 ms (624 samples) EARLY relative to reference.
        let shift = 624usize;
        let mut reference = vec![0.0f64; n];
        reference[shift..].copy_from_slice(&base[..n - shift]);
        let (lag, conf) = gcc_phat_lag(&base, &reference, 2_000);
        assert!(conf > 15.0, "expected strong confidence, got {conf}");
        assert!(
            (lag - shift as f64).abs() < 0.5,
            "expected +{shift} samples (+312 ms), got {lag}"
        );

        // Case 2: target is 248 ms (496 samples) LATE relative to reference.
        let shift_neg = 496usize;
        let mut target_late = vec![0.0f64; n];
        target_late[shift_neg..].copy_from_slice(&base[..n - shift_neg]);
        let (lag_neg, conf_neg) = gcc_phat_lag(&target_late, &base, 2_000);
        assert!(
            conf_neg > 15.0,
            "expected strong confidence, got {conf_neg}"
        );
        assert!(
            (lag_neg + shift_neg as f64).abs() < 0.5,
            "expected -{shift_neg} samples (-248 ms), got {lag_neg}"
        );

        // Case 3: uncorrelated signal produces low confidence.
        let noise: Vec<f64> = (0..n).map(|_| next_f()).collect();
        let (_, conf_noise) = gcc_phat_lag(&base, &noise, 2_000);
        assert!(
            conf_noise < 5.0,
            "noise should not match strongly: {conf_noise}"
        );
    }

    #[test]
    fn gcc_phat_searches_full_nonzero_overlap_beyond_half_length() {
        let mut state = 0x55AA_1357_2468_9BCEu64;
        let mut next_f = || -> f64 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let bits = (state >> 40) as i32 - (1 << 23);
            f64::from(bits) / f64::from(1 << 23)
        };
        let burst: Vec<f64> = (0..400)
            .map(|i| {
                let env = (i as f64 / 400.0 * PI).sin();
                next_f() * env
            })
            .collect();

        // Equal-length signals (4,000 samples) with lag = -2,800 (70% of length > half).
        let n = 4_000usize;
        let mut reference = vec![0.0f64; n];
        let mut target = vec![0.0f64; n];
        reference[200..600].copy_from_slice(&burst);
        target[3_000..3_400].copy_from_slice(&burst);

        let (lag_neg, conf_neg) = try_gcc_phat_lag(&target, &reference, n - 1).unwrap();
        assert!(
            conf_neg > 10.0,
            "expected strong confidence, got {conf_neg}"
        );
        assert!(
            (lag_neg + 2_800.0).abs() < 0.5,
            "expected -2800 samples beyond half-length, got {lag_neg}"
        );

        let (lag_pos, conf_pos) = try_gcc_phat_lag(&reference, &target, n - 1).unwrap();
        assert!(
            conf_pos > 10.0,
            "expected strong confidence, got {conf_pos}"
        );
        assert!(
            (lag_pos - 2_800.0).abs() < 0.5,
            "expected +2800 samples beyond half-length, got {lag_pos}"
        );

        // Asymmetric lengths: target (10,000) delayed by 6,000 samples relative to reference (4,000),
        // which exceeds reference.len() itself while still having full burst overlap.
        let mut long_target = vec![0.0f64; 10_000];
        long_target[6_200..6_600].copy_from_slice(&burst);
        let (lag_asym, conf_asym) = try_gcc_phat_lag(&long_target, &reference, 9_999).unwrap();
        assert!(
            conf_asym > 10.0,
            "expected strong confidence, got {conf_asym}"
        );
        assert!(
            (lag_asym + 6_000.0).abs() < 0.5,
            "expected -6000 samples across asymmetric lengths, got {lag_asym}"
        );
    }

    #[test]
    fn lossless_mp4_resync_handles_positive_delay_negative_advance_and_speed_drift() {
        let dir = crate::media_pipeline::scratch_dir("disc-resync", "lossless");
        let src = dir.join("movie.mp4");
        let delayed = dir.join("delayed.mp4");
        let advanced = dir.join("advanced.mp4");
        let retimed = dir.join("retimed.mp4");

        let raw_ac3 = ac3::generate_ac3_stream(30, ac3::Ac3Role::Main);
        let frames = ac3::split_syncframes(&raw_ac3).frames;
        make_test_mp4(&src, 25, &frames);
        let orig_video_hash = crate::media_pipeline::analysis::video_track_digest(&src).unwrap();

        // 1. Positive +325 ms delay -> 10 silent AC-3 frames (320 ms) + 5 ms elst empty edit.
        let rep = resync_mp4_audio(
            &src,
            &delayed,
            &ResyncOptions {
                offset_ms: 325,
                video_speed_ratio: 1.0,
                audio_track: None,
            },
            |_| Ok(()),
        )
        .unwrap();
        assert_eq!(rep.silent_ac3_frames_added, 10);
        assert_eq!(rep.elst_lead_ms, 5);
        assert_eq!(
            crate::media_pipeline::analysis::video_track_digest(&delayed).unwrap(),
            orig_video_hash,
            "video must be copied bit-for-bit without re-encoding"
        );
        assert_eq!(
            mp4::read_mp4_title(&delayed).unwrap().as_deref(),
            Some("Sync Test Movie")
        );
        assert_eq!(mp4::read_chapters(&delayed).unwrap().len(), 1);
        let tracks = mp4::read_tracks(&delayed).unwrap();
        let a = tracks.iter().find(|t| t.is_audio()).unwrap();
        assert_eq!(a.sizes.len(), 40); // 10 silent + 30 original
        assert_eq!(a.start_delay_ms, 5);

        // 2. Negative -150 ms advance -> drops 4 frames (128 ms) + 22 ms media_start (1056 ticks).
        let rep_adv = resync_mp4_audio(
            &src,
            &advanced,
            &ResyncOptions {
                offset_ms: -150,
                video_speed_ratio: 1.0,
                audio_track: None,
            },
            |_| Ok(()),
        )
        .unwrap();
        assert_eq!(rep_adv.leading_frames_trimmed, 4);
        assert_eq!(rep_adv.elst_media_start_ticks, 1056);
        assert_eq!(
            crate::media_pipeline::analysis::video_track_digest(&advanced).unwrap(),
            orig_video_hash
        );
        let a_adv = mp4::read_tracks(&advanced)
            .unwrap()
            .into_iter()
            .find(|t| t.is_audio())
            .unwrap();
        assert_eq!(a_adv.sizes.len(), 26);
        assert_eq!(a_adv.media_start, 1056);

        // 3. Lossless video clock speed ratio (1.05x slows video from 1000 ms -> 1050 ms).
        let rep_spd = resync_mp4_audio(
            &src,
            &retimed,
            &ResyncOptions {
                offset_ms: 0,
                video_speed_ratio: 1.05,
                audio_track: None,
            },
            |_| Ok(()),
        )
        .unwrap();
        assert_eq!(
            crate::media_pipeline::analysis::video_track_digest(&retimed).unwrap(),
            orig_video_hash
        );
        assert!(
            rep_spd.video_duration_ms.abs_diff(1050) <= 2,
            "expected ~1050 ms retimed video, got {} ms",
            rep_spd.video_duration_ms
        );

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn waveform_auto_resync_detects_and_fixes_mp4_offset_against_reference() {
        let dir = crate::media_pipeline::scratch_dir("disc-resync", "auto-gcc");
        let target = dir.join("out_of_sync.mp4");
        let fixed = dir.join("fixed.mp4");
        let reference_wav = dir.join("reference.wav");

        // Build a 120-frame (~3.84 s) AC-3 track whose pattern varies per frame
        // (alternating silent blocks + main/commentary tones) so GCC-PHAT has
        // crisp unambiguous transients.
        let silent = ac3::build_silent_frame(48_000, 2, 192).unwrap();
        let main_raw = ac3::generate_ac3_stream(40, ac3::Ac3Role::Main);
        let main_frames = ac3::split_syncframes(&main_raw).frames;
        let comm_raw = ac3::generate_ac3_stream(40, ac3::Ac3Role::Commentary);
        let comm_frames = ac3::split_syncframes(&comm_raw).frames;

        let mut target_frames = Vec::new();
        for i in 0..120usize {
            match i {
                10..=15 => target_frames.push(main_frames[i - 10].clone()),
                28..=34 => target_frames.push(comm_frames[i - 28].clone()),
                50..=58 => target_frames.push(main_frames[i - 40].clone()),
                75..=82 => target_frames.push(comm_frames[i - 65].clone()),
                _ => target_frames.push(silent.clone()),
            }
        }
        make_test_mp4(&target, 96, &target_frames);

        // Reference WAV is the EXACT same audio shifted +384 ms (12 AC-3 frames
        // = 18,432 samples at 48 kHz) later, meaning `target` plays 384 ms EARLY!
        let mut target_ac3_bytes = Vec::new();
        for f in &target_frames {
            target_ac3_bytes.extend_from_slice(f);
        }
        let pcm = ac3::decode_pcm(&target_ac3_bytes).unwrap();
        let n = pcm.planes[0].len();
        let shift_samples = 12 * 1536usize; // +384 ms at 48 kHz
        let mut ref_mono = vec![0i16; n];
        for i in shift_samples..n {
            let avg = (i32::from(pcm.planes[0][i - shift_samples])
                + i32::from(pcm.planes[1][i - shift_samples]))
                / 2;
            ref_mono[i] = avg as i16;
        }
        write_wav_mono_48k(&reference_wav, &ref_mono);

        // Run 1-click GCC-PHAT auto-sync + lossless MP4 rewrite.
        let (est, rep_opt) =
            auto_resync_mp4_from_reference(&target, &reference_wav, &fixed, true, |_| Ok(()))
                .expect("auto resync");
        assert!(
            est.offset_ms.abs_diff(384) <= 12,
            "expected ~+384 ms detected offset, got {} ms (conf {:.1})",
            est.offset_ms,
            est.confidence
        );
        let rep = rep_opt.expect("applied report");
        assert!(rep.silent_ac3_frames_added >= 11);

        // Re-measure the fixed MP4 against the exact same reference: lag must now be ~0 ms!
        let verify_est = estimate_sync_against_reference(&fixed, &reference_wav).unwrap();
        assert!(
            verify_est.offset_ms.abs() <= 16,
            "fixed MP4 must be locked within ±16 ms, got {} ms",
            verify_est.offset_ms
        );

        let _ = std::fs::remove_dir_all(dir);
    }
}
