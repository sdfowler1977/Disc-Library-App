//! Configurable secure CD-DA extraction with verification rereads, majority
//! sector reconstruction, overlap-based sample-accurate jitter correction, and
//! drive read sample offset compensation.

use super::media::{
    checked_frame_bytes, scoped_err, CddaMedia,
    DEFAULT_TRANSFER_FRAMES as MEDIA_DEFAULT_TRANSFER_FRAMES, READ_BLOCK_FRAMES,
};
use crate::memory_budget::{AccountedVec, BudgetLease};
use serde::Serialize;
use std::sync::atomic::{AtomicBool, Ordering};

fn check_cancelled(cancel: Option<&AtomicBool>) -> Result<(), String> {
    if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
        return Err("cd_rip: extraction cancelled".to_owned());
    }
    Ok(())
}

/// Stereo 16-bit sample frames per 2352-byte CD-DA sector.
pub const SAMPLES_PER_FRAME: usize = 588;
/// Bytes per stereo 16-bit sample frame (L16 + R16).
pub const BYTES_PER_SAMPLE: usize = 4;

/// Supported extraction mode names.
pub const EXTRACTION_MODE_CHOICES: &[&str] = &["burst", "secure"];

/// Default extraction mode.
pub const DEFAULT_EXTRACTION_MODE: &str = "secure";
/// Default number of matching verification reads per block in secure mode.
pub const DEFAULT_VERIFY_READS: u32 = 2;
/// Default maximum additional rereads on mismatch or read error.
pub const DEFAULT_MAX_REREADS: u32 = 8;
/// Default jitter correction toggle.
pub const DEFAULT_JITTER_CORRECTION: bool = true;
/// Default number of overlapping CD-DA frames used for jitter alignment.
pub const DEFAULT_OVERLAP_FRAMES: u32 = 2;
/// Default drive read sample offset compensation (stereo samples).
pub const DEFAULT_READ_OFFSET_SAMPLES: i32 = 0;
/// Default policy when a block returns disagreeing reads without reaching consensus.
pub const DEFAULT_ABORT_ON_UNRECOVERABLE: bool = false;
/// Default frames requested per read block.
pub const DEFAULT_BLOCK_FRAMES: u32 = READ_BLOCK_FRAMES;
/// Default frames transferred per single OS drive I/O call.
pub const DEFAULT_TRANSFER_FRAMES: u32 = MEDIA_DEFAULT_TRANSFER_FRAMES;

/// Extraction strategy for reading CD-DA audio sectors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExtractionMode {
    /// Single-pass sequential extraction without verification rereads.
    Burst,
    /// Multi-pass verification extraction with rereads and consensus recovery.
    Secure,
}

impl ExtractionMode {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "burst" => Ok(ExtractionMode::Burst),
            "secure" => Ok(ExtractionMode::Secure),
            other => Err(format!(
                "cd_rip: unsupported extraction_mode {other:?}; supported modes: {}",
                EXTRACTION_MODE_CHOICES.join(", ")
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            ExtractionMode::Burst => "burst",
            ExtractionMode::Secure => "secure",
        }
    }
}

/// Runtime configuration for CD-DA sector extraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SecureConfig {
    pub mode: ExtractionMode,
    pub verify_reads: u32,
    pub max_rereads: u32,
    pub jitter_correction: bool,
    pub overlap_frames: u32,
    pub read_offset_samples: i32,
    pub abort_on_unrecoverable: bool,
    pub block_frames: u32,
    pub transfer_frames: u32,
}

impl Default for SecureConfig {
    fn default() -> Self {
        Self {
            mode: ExtractionMode::Secure,
            verify_reads: DEFAULT_VERIFY_READS,
            max_rereads: DEFAULT_MAX_REREADS,
            jitter_correction: DEFAULT_JITTER_CORRECTION,
            overlap_frames: DEFAULT_OVERLAP_FRAMES,
            read_offset_samples: DEFAULT_READ_OFFSET_SAMPLES,
            abort_on_unrecoverable: DEFAULT_ABORT_ON_UNRECOVERABLE,
            block_frames: DEFAULT_BLOCK_FRAMES,
            transfer_frames: DEFAULT_TRANSFER_FRAMES,
        }
    }
}

/// Measured extraction report recorded per ripped track.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SecureTrackReport {
    pub mode: String,
    pub verify_reads: u32,
    pub max_rereads: u32,
    pub jitter_correction: bool,
    pub overlap_frames: u32,
    pub read_offset_samples: i32,
    pub block_frames: u32,
    pub transfer_frames: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub effective_transfer_frames: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adapter_limit_frames: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub transfers_issued: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub constraint_reductions: Option<u64>,
    pub blocks_read: u64,
    pub total_read_passes: u64,
    pub rereads: u64,
    pub recovered_blocks: u64,
    pub jitter_corrections: u64,
    pub max_jitter_samples: u32,
    pub unverified_blocks: u64,
    pub verified: bool,
}

impl SecureTrackReport {
    fn new(config: &SecureConfig) -> Self {
        let verifies_reads = config.mode == ExtractionMode::Secure && config.verify_reads >= 2;
        Self {
            mode: config.mode.as_str().to_owned(),
            verify_reads: config.verify_reads,
            max_rereads: config.max_rereads,
            jitter_correction: config.jitter_correction,
            overlap_frames: config.overlap_frames,
            read_offset_samples: config.read_offset_samples,
            block_frames: config.block_frames,
            transfer_frames: config.transfer_frames,
            effective_transfer_frames: None,
            adapter_limit_frames: None,
            transfers_issued: None,
            constraint_reductions: None,
            blocks_read: 0,
            total_read_passes: 0,
            rereads: 0,
            recovered_blocks: 0,
            jitter_corrections: 0,
            max_jitter_samples: 0,
            unverified_blocks: 0,
            verified: verifies_reads,
        }
    }
}

/// Extract one track's PCM stream from `media` using `config`, delivering
/// stereo 16-bit little-endian PCM chunks to `on_pcm`.
///
/// Synthetic `PREGAP` silence (`synthetic_pregap_frames`) is emitted first
/// without reading from `media`, followed by `frame_count` frames starting at
/// `start_frame` (shifted by `config.read_offset_samples` when non-zero).
pub fn extract_track<M, F>(
    media: &mut M,
    start_frame: u64,
    frame_count: u64,
    synthetic_pregap_frames: u64,
    disc_end_frame: Option<u64>,
    config: &SecureConfig,
    on_pcm: F,
) -> Result<SecureTrackReport, String>
where
    M: CddaMedia + ?Sized,
    F: FnMut(&[u8]) -> Result<(), String>,
{
    extract_track_cancellable(
        media,
        start_frame,
        frame_count,
        synthetic_pregap_frames,
        disc_end_frame,
        config,
        None,
        on_pcm,
    )
}

/// Extract one track's PCM stream from `media` using `config` with checked
/// arithmetic, R16 memory-budget accounting, fallible allocations, and
/// cooperative cancellation via `cancel`.
#[allow(clippy::too_many_arguments)]
pub fn extract_track_cancellable<M, F>(
    media: &mut M,
    start_frame: u64,
    frame_count: u64,
    synthetic_pregap_frames: u64,
    disc_end_frame: Option<u64>,
    config: &SecureConfig,
    cancel: Option<&AtomicBool>,
    mut on_pcm: F,
) -> Result<SecureTrackReport, String>
where
    M: CddaMedia + ?Sized,
    F: FnMut(&[u8]) -> Result<(), String>,
{
    check_cancelled(cancel)?;
    let mut report = SecureTrackReport::new(config);
    media.set_transfer_frames(config.transfer_frames.max(1))?;
    let start_transfer_stats = media.transfer_stats();
    let block_frames = u64::from(config.block_frames.max(1));

    // 1. Emit synthetic PREGAP silence (not stored in image/disc audio) in
    // bounded accounted chunks so large block_frames or pregaps never spike RAM.
    if synthetic_pregap_frames > 0 {
        let mut remaining_silence = synthetic_pregap_frames;
        let max_chunk_frames = block_frames
            .min(remaining_silence)
            .min(u64::from(READ_BLOCK_FRAMES));
        let chunk_bytes = checked_frame_bytes(max_chunk_frames, "synthetic pregap silence")?;
        let mut zero_chunk = AccountedVec::<u8>::try_with_exact_capacity(
            chunk_bytes,
            "cd_rip:silence",
            "synthetic pregap silence buffer",
            false,
        )
        .map_err(scoped_err)?;
        zero_chunk
            .resize_filled(chunk_bytes, 0, "synthetic pregap silence buffer")
            .map_err(scoped_err)?;
        while remaining_silence > 0 {
            check_cancelled(cancel)?;
            let chunk_frames = remaining_silence.min(max_chunk_frames);
            let bytes = checked_frame_bytes(chunk_frames, "synthetic pregap silence")?;
            on_pcm(&zero_chunk[..bytes])?;
            remaining_silence -= chunk_frames;
        }
    }

    if frame_count == 0 {
        return Ok(report);
    }

    let total_target_samples = frame_count
        .checked_mul(SAMPLES_PER_FRAME as u64)
        .ok_or_else(|| {
            format!("cd_rip: track sample count for {frame_count} frames overflows u64")
        })?;
    let origin_sample: i128 = i128::from(start_frame)
        .checked_mul(SAMPLES_PER_FRAME as i128)
        .and_then(|s| s.checked_add(i128::from(config.read_offset_samples)))
        .ok_or_else(|| "cd_rip: track origin sample calculation overflows i128".to_owned())?;
    let target_end_sample: i128 = origin_sample
        .checked_add(i128::from(total_target_samples))
        .ok_or_else(|| "cd_rip: track end sample calculation overflows i128".to_owned())?;

    let disc_limit_sample: Option<i128> = match disc_end_frame {
        Some(f) => Some(
            i128::from(f)
                .checked_mul(SAMPLES_PER_FRAME as i128)
                .ok_or_else(|| "cd_rip: disc end sample calculation overflows i128".to_owned())?,
        ),
        None => None,
    };

    // Leading silence if negative read_offset_samples reaches before frame 0.
    let leading_zero_samples: u64 = if origin_sample < 0 {
        (-origin_sample).min(i128::from(total_target_samples)) as u64
    } else {
        0
    };
    if leading_zero_samples > 0 {
        emit_zero_samples(leading_zero_samples, cancel, &mut on_pcm)?;
    }

    let readable_start_sample = origin_sample.max(0) as u64;
    let clamped_end_sample = match disc_limit_sample {
        Some(limit) => target_end_sample
            .min(limit)
            .max(i128::from(readable_start_sample)) as u64,
        None => target_end_sample.max(i128::from(readable_start_sample)) as u64,
    };
    let readable_samples = clamped_end_sample.saturating_sub(readable_start_sample);
    let trailing_zero_samples = total_target_samples
        .saturating_sub(leading_zero_samples)
        .saturating_sub(readable_samples);

    let max_tail_bytes = if config.jitter_correction && config.overlap_frames > 0 {
        let usable_overlap = u64::from(config.overlap_frames).min(frame_count.saturating_sub(1));
        checked_frame_bytes(usable_overlap, "jitter overlap tail")?
    } else {
        0
    };
    let mut prev_tail = AccountedVec::<u8>::try_with_exact_capacity(
        max_tail_bytes,
        "cd_rip:jitter_tail",
        "jitter overlap tail buffer",
        false,
    )
    .map_err(scoped_err)?;
    let mut emitted_readable = 0u64;

    let block_samples = block_frames
        .checked_mul(SAMPLES_PER_FRAME as u64)
        .ok_or_else(|| {
            format!("cd_rip: block_frames ({block_frames}) sample count overflows u64")
        })?;

    while emitted_readable < readable_samples {
        check_cancelled(cancel)?;
        let cur_sample = readable_start_sample
            .checked_add(emitted_readable)
            .ok_or_else(|| "cd_rip: sample cursor overflows u64".to_owned())?;
        let rem_samples = readable_samples - emitted_readable;
        let want_samples_u64 = rem_samples.min(block_samples);
        let want_samples = usize::try_from(want_samples_u64).map_err(|_| {
            format!("cd_rip: block sample count ({want_samples_u64}) exceeds host address space")
        })?;

        let cur_frame = cur_sample / SAMPLES_PER_FRAME as u64;
        let sub_sample = (cur_sample % SAMPLES_PER_FRAME as u64) as usize;

        let overlap_frames =
            if config.jitter_correction && config.overlap_frames > 0 && !prev_tail.is_empty() {
                let max_by_tail = (prev_tail.len() / BYTES_PER_SAMPLE) / SAMPLES_PER_FRAME;
                let want_ov = (config.overlap_frames as usize).min(max_by_tail);
                (want_ov as u64).min(cur_frame) as usize
            } else {
                0
            };

        let read_start_frame = cur_frame - overlap_frames as u64;
        let nominal_new_start = overlap_frames
            .checked_mul(SAMPLES_PER_FRAME)
            .and_then(|s| s.checked_add(sub_sample))
            .ok_or_else(|| {
                "cd_rip: overlap sample offset overflows host address space".to_owned()
            })?;

        let total_block_samples = (nominal_new_start as u64)
            .checked_add(want_samples_u64)
            .ok_or_else(|| "cd_rip: block sample span overflows u64".to_owned())?;
        let mut read_frames_needed = total_block_samples.div_ceil(SAMPLES_PER_FRAME as u64);
        // Request one extra trailing frame when jitter correction is active and
        // the disc has room, so positive jitter shifts still yield a full block.
        if config.jitter_correction && overlap_frames > 0 {
            let extra = match disc_end_frame {
                Some(end) if read_start_frame.saturating_add(read_frames_needed) < end => 1,
                None => 1,
                _ => 0,
            };
            read_frames_needed = read_frames_needed
                .checked_add(extra)
                .ok_or_else(|| "cd_rip: jitter-padded frame count overflows u64".to_owned())?;
        }
        if let Some(end) = disc_end_frame {
            let avail = end.saturating_sub(read_start_frame);
            read_frames_needed = read_frames_needed.min(avail);
        }
        if read_frames_needed == 0 {
            return Err(format!(
                "cd_rip: frame {read_start_frame} is past the end of the disc"
            ));
        }
        let read_frames_u32 = u32::try_from(read_frames_needed)
            .map_err(|_| format!("cd_rip: read block size {read_frames_needed} exceeds u32"))?;

        let anchor_samples = overlap_frames
            .checked_mul(SAMPLES_PER_FRAME)
            .ok_or_else(|| "cd_rip: jitter anchor sample count overflows".to_owned())?;
        let anchor_tail = if anchor_samples > 0 {
            let byte_len = anchor_samples
                .checked_mul(BYTES_PER_SAMPLE)
                .ok_or_else(|| "cd_rip: jitter anchor byte count overflows".to_owned())?;
            &prev_tail[prev_tail.len() - byte_len..]
        } else {
            &[]
        };

        let block_pcm = read_block_with_policy(
            media,
            read_start_frame,
            read_frames_u32,
            nominal_new_start,
            want_samples,
            anchor_tail,
            config,
            cancel,
            &mut report,
        )?;

        if block_pcm.is_empty() {
            return Err(format!(
                "cd_rip: extraction produced zero audio bytes at frame {cur_frame}"
            ));
        }

        on_pcm(&block_pcm)?;
        report.blocks_read += 1;

        if max_tail_bytes > 0 {
            update_tail(&mut prev_tail, &block_pcm, max_tail_bytes)?;
        }
        emitted_readable += (block_pcm.len() / BYTES_PER_SAMPLE) as u64;
    }

    if trailing_zero_samples > 0 {
        emit_zero_samples(trailing_zero_samples, cancel, &mut on_pcm)?;
    }

    if let Some(end_stats) = media.transfer_stats() {
        let base_transfers = start_transfer_stats.map_or(0, |s| s.transfers_issued);
        let base_reductions = start_transfer_stats.map_or(0, |s| s.constraint_reductions);
        report.effective_transfer_frames = Some(end_stats.effective_transfer_frames);
        report.adapter_limit_frames = end_stats.adapter_limit_frames;
        report.transfers_issued = Some(end_stats.transfers_issued.saturating_sub(base_transfers));
        report.constraint_reductions = Some(
            end_stats
                .constraint_reductions
                .saturating_sub(base_reductions),
        );
    }

    Ok(report)
}

fn emit_zero_samples<F>(
    mut samples: u64,
    cancel: Option<&AtomicBool>,
    on_pcm: &mut F,
) -> Result<(), String>
where
    F: FnMut(&[u8]) -> Result<(), String>,
{
    let chunk_samples = u64::from(READ_BLOCK_FRAMES) * (SAMPLES_PER_FRAME as u64);
    let init_samples = chunk_samples.min(samples);
    let init_bytes = usize::try_from(init_samples)
        .ok()
        .and_then(|s| s.checked_mul(BYTES_PER_SAMPLE))
        .ok_or_else(|| "cd_rip: silence buffer size overflows host address space".to_owned())?;
    let mut zeros = AccountedVec::<u8>::try_with_exact_capacity(
        init_bytes,
        "cd_rip:silence",
        "offset padding silence buffer",
        false,
    )
    .map_err(scoped_err)?;
    zeros
        .resize_filled(init_bytes, 0, "offset padding silence buffer")
        .map_err(scoped_err)?;
    while samples > 0 {
        check_cancelled(cancel)?;
        let take = samples.min(chunk_samples) as usize;
        on_pcm(&zeros[..take * BYTES_PER_SAMPLE])?;
        samples -= take as u64;
    }
    Ok(())
}

fn update_tail(tail: &mut AccountedVec<u8>, chunk: &[u8], max_bytes: usize) -> Result<(), String> {
    if max_bytes == 0 {
        return Ok(());
    }
    if chunk.len() >= max_bytes {
        let tail_slice = &chunk[chunk.len() - max_bytes..];
        let keep = tail_slice.len();
        if tail.len() != keep {
            tail.resize_filled(keep, 0, "jitter overlap tail buffer")
                .map_err(scoped_err)?;
        }
        tail.as_mut_slice().copy_from_slice(tail_slice);
    } else {
        let combined = tail
            .len()
            .checked_add(chunk.len())
            .ok_or_else(|| "cd_rip: jitter overlap tail length overflows".to_owned())?;
        let excess = combined.saturating_sub(max_bytes);
        if excess > 0 {
            let keep_old = tail.len() - excess;
            tail.as_mut_slice().copy_within(excess.., 0);
            let new_len = keep_old + chunk.len();
            if new_len > tail.len() {
                tail.resize_filled(new_len, 0, "jitter overlap tail buffer")
                    .map_err(scoped_err)?;
            }
            tail.as_mut_slice()[keep_old..new_len].copy_from_slice(chunk);
        } else {
            tail.extend_from_slice(chunk).map_err(scoped_err)?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn read_block_with_policy<M: CddaMedia + ?Sized>(
    media: &mut M,
    read_start_frame: u64,
    read_frames: u32,
    nominal_new_start: usize,
    want_samples: usize,
    anchor_tail: &[u8],
    config: &SecureConfig,
    cancel: Option<&AtomicBool>,
    report: &mut SecureTrackReport,
) -> Result<AccountedVec<u8>, String> {
    check_cancelled(cancel)?;
    let expected_bytes = checked_frame_bytes(u64::from(read_frames), "CD-DA sector read")?;

    let mut raw = AccountedVec::<u8>::try_with_exact_capacity(
        expected_bytes,
        "cd_rip:read_block",
        "CD-DA sector read buffer",
        false,
    )
    .map_err(scoped_err)?;
    raw.resize_filled(expected_bytes, 0, "CD-DA sector read buffer")
        .map_err(scoped_err)?;

    if config.mode == ExtractionMode::Burst {
        report.total_read_passes += 1;
        media.read_frames_into(read_start_frame, read_frames, raw.as_mut_slice())?;
        let (aligned, shift) = align_and_slice(
            &raw,
            nominal_new_start,
            want_samples,
            anchor_tail,
            None,
            config.jitter_correction,
        )?;
        if shift != 0 {
            report.jitter_corrections += 1;
            report.max_jitter_samples = report.max_jitter_samples.max(shift.unsigned_abs());
        }
        report.unverified_blocks += 1;
        report.verified = false;
        return Ok(aligned);
    }

    // Secure extraction mode: multi-pass verification + rereads + consensus recovery.
    let required_matches = config.verify_reads.max(1) as usize;
    let max_attempts = required_matches
        .checked_add(config.max_rereads as usize)
        .ok_or_else(|| {
            format!(
                "cd_rip: verify_reads ({}) + max_rereads ({}) overflows attempt count",
                config.verify_reads, config.max_rereads
            )
        })?;
    let keep_reference = config.jitter_correction && anchor_tail.is_empty();
    let mut candidates: Vec<(AccountedVec<u8>, i32, usize)> = Vec::new();
    let mut reference_raw: Option<AccountedVec<u8>> = None;
    let mut had_error_or_mismatch = false;
    let mut last_error: Option<String> = None;

    for attempt in 0..max_attempts {
        check_cancelled(cancel)?;
        report.total_read_passes += 1;
        if attempt >= required_matches {
            report.rereads += 1;
        }
        match media.read_frames_into(read_start_frame, read_frames, raw.as_mut_slice()) {
            Ok(()) => {
                let (aligned, shift) = align_and_slice(
                    &raw,
                    nominal_new_start,
                    want_samples,
                    anchor_tail,
                    reference_raw.as_deref(),
                    config.jitter_correction,
                )?;
                if keep_reference && reference_raw.is_none() {
                    let mut saved = AccountedVec::<u8>::try_with_exact_capacity(
                        expected_bytes,
                        "cd_rip:reference_block",
                        "jitter reference block buffer",
                        false,
                    )
                    .map_err(scoped_err)?;
                    saved.extend_from_slice(&raw).map_err(scoped_err)?;
                    reference_raw = Some(saved);
                }

                if let Some(idx) = candidates
                    .iter()
                    .position(|(buf, _, _)| buf.as_slice() == aligned.as_slice())
                {
                    candidates[idx].2 += 1;
                    if candidates[idx].2 >= required_matches {
                        let (chosen, chosen_shift, _) = candidates.swap_remove(idx);
                        if had_error_or_mismatch || attempt >= required_matches {
                            report.recovered_blocks += 1;
                        }
                        if chosen_shift != 0 {
                            report.jitter_corrections += 1;
                            report.max_jitter_samples =
                                report.max_jitter_samples.max(chosen_shift.unsigned_abs());
                        }
                        return Ok(chosen);
                    }
                } else {
                    if !candidates.is_empty() {
                        had_error_or_mismatch = true;
                    }
                    candidates.try_reserve(1).map_err(|e| {
                        format!("cd_rip: cannot allocate verification candidate slot: {e}")
                    })?;
                    candidates.push((aligned, shift, 1));
                    if required_matches == 1 {
                        let (chosen, chosen_shift, _) = candidates.remove(0);
                        if had_error_or_mismatch {
                            report.recovered_blocks += 1;
                        }
                        if chosen_shift != 0 {
                            report.jitter_corrections += 1;
                            report.max_jitter_samples =
                                report.max_jitter_samples.max(chosen_shift.unsigned_abs());
                        }
                        report.unverified_blocks += 1;
                        report.verified = false;
                        return Ok(chosen);
                    }
                }
            }
            Err(err) => {
                had_error_or_mismatch = true;
                last_error = Some(err);
            }
        }
    }

    // Release raw read buffers before allocating the majority reconstruction buffer.
    drop(raw);
    drop(reference_raw);

    if candidates.is_empty() {
        return Err(last_error.unwrap_or_else(|| {
            format!("cd_rip: failed to read audio at frame {read_start_frame}")
        }));
    }

    if config.abort_on_unrecoverable {
        return Err(format!(
            "cd_rip: unrecoverable read mismatch at frame {read_start_frame} after {max_attempts} passes"
        ));
    }

    // Reconstruct per-sample majority/median from the real passes collected
    // and truthfully mark the block unverified.
    let reconstructed = reconstruct_majority_pcm(&candidates, cancel)?;
    report.unverified_blocks += 1;
    report.verified = false;
    Ok(reconstructed)
}

/// Align `raw` against `anchor_tail` (or against `reference_raw` when no
/// preceding tail exists yet) and extract up to `want_samples` stereo samples.
fn align_and_slice(
    raw: &[u8],
    nominal_new_start: usize,
    want_samples: usize,
    anchor_tail: &[u8],
    reference_raw: Option<&[u8]>,
    jitter_correction: bool,
) -> Result<(AccountedVec<u8>, i32), String> {
    let raw_samples = raw.len() / BYTES_PER_SAMPLE;
    let shift = if !jitter_correction {
        0
    } else if !anchor_tail.is_empty() {
        let anchor_samples = anchor_tail.len() / BYTES_PER_SAMPLE;
        let max_shift = (anchor_samples / 2).max(1);
        find_tail_jitter_shift(anchor_tail, raw, nominal_new_start, max_shift)
    } else if let Some(ref_raw) = reference_raw {
        find_self_jitter_shift(ref_raw, raw, nominal_new_start, want_samples)
    } else {
        0
    };

    let start_sample = (nominal_new_start as isize + shift as isize)
        .clamp(0, raw_samples.saturating_sub(1) as isize) as usize;
    let avail = raw_samples.saturating_sub(start_sample);
    let take = want_samples.min(avail);
    let byte_start = start_sample
        .checked_mul(BYTES_PER_SAMPLE)
        .ok_or_else(|| "cd_rip: aligned slice start overflows host address space".to_owned())?;
    let byte_len = take
        .checked_mul(BYTES_PER_SAMPLE)
        .ok_or_else(|| "cd_rip: aligned slice length overflows host address space".to_owned())?;
    let byte_end = byte_start
        .checked_add(byte_len)
        .ok_or_else(|| "cd_rip: aligned slice end overflows host address space".to_owned())?;
    let mut out = AccountedVec::<u8>::try_with_exact_capacity(
        byte_len,
        "cd_rip:aligned_block",
        "aligned CD-DA block buffer",
        false,
    )
    .map_err(scoped_err)?;
    out.extend_from_slice(&raw[byte_start..byte_end])
        .map_err(scoped_err)?;
    Ok((out, shift))
}

/// Find the sample shift `delta` such that `raw[nominal_start + delta - W .. nominal_start + delta]`
/// matches the right end of `anchor_tail`.
pub fn find_tail_jitter_shift(
    anchor_tail: &[u8],
    raw: &[u8],
    nominal_start: usize,
    max_shift: usize,
) -> i32 {
    let anchor_samples = anchor_tail.len() / BYTES_PER_SAMPLE;
    let raw_samples = raw.len() / BYTES_PER_SAMPLE;
    if anchor_samples == 0 || raw_samples == 0 || nominal_start > raw_samples {
        return 0;
    }

    let c0 = anchor_samples.min(nominal_start);
    if c0 == 0 {
        return 0;
    }

    // Fast path: exact match at zero shift.
    if slice_samples(anchor_tail, anchor_samples - c0, c0)
        == slice_samples(raw, nominal_start - c0, c0)
    {
        return 0;
    }

    // Never shift across silent / constant-amplitude overlap regions.
    if is_constant_pcm(anchor_tail) {
        return 0;
    }

    let min_window = (anchor_samples / 2).min(64).max(16).min(anchor_samples);
    let zero_err = mean_abs_diff(
        slice_samples(anchor_tail, anchor_samples - c0, c0),
        slice_samples(raw, nominal_start - c0, c0),
    );

    let mut best_shift = 0i32;
    let mut best_err = zero_err;

    for step in 1..=max_shift {
        for dir in [1isize, -1isize] {
            let shift = dir * step as isize;
            let new_start_signed = nominal_start as isize + shift;
            if new_start_signed < min_window as isize || new_start_signed >= raw_samples as isize {
                continue;
            }
            let new_start = new_start_signed as usize;
            let comp = anchor_samples.min(new_start);
            if comp < min_window {
                continue;
            }
            let a_slice = slice_samples(anchor_tail, anchor_samples - comp, comp);
            let b_slice = slice_samples(raw, new_start - comp, comp);
            if a_slice == b_slice {
                return shift as i32;
            }
            let err = mean_abs_diff(a_slice, b_slice);
            if err < best_err {
                best_err = err;
                best_shift = shift as i32;
            }
        }
    }

    // Accept a non-exact non-zero shift only when it decisively beats shift 0.
    if best_shift != 0 && best_err * 4.0 < zero_err {
        best_shift
    } else {
        0
    }
}

/// Align a reread pass against the first pass of block 0 when no previous tail exists.
fn find_self_jitter_shift(
    reference: &[u8],
    candidate: &[u8],
    nominal_start: usize,
    want_samples: usize,
) -> i32 {
    let ref_samples = reference.len() / BYTES_PER_SAMPLE;
    let cand_samples = candidate.len() / BYTES_PER_SAMPLE;
    let len = want_samples.min(ref_samples.saturating_sub(nominal_start));
    if len < 64 || nominal_start + len > cand_samples {
        return 0;
    }
    let ref_window = slice_samples(reference, nominal_start, len);
    if ref_window == slice_samples(candidate, nominal_start, len) || is_constant_pcm(ref_window) {
        return 0;
    }
    let max_shift = (SAMPLES_PER_FRAME / 2).min(len / 4);
    let zero_err = mean_abs_diff(ref_window, slice_samples(candidate, nominal_start, len));
    let mut best_shift = 0i32;
    let mut best_err = zero_err;

    for step in 1..=max_shift {
        for dir in [1isize, -1isize] {
            let shift = dir * step as isize;
            let c_start = nominal_start as isize + shift;
            if c_start < 0 {
                continue;
            }
            let c_start = c_start as usize;
            let comp = len.min(cand_samples.saturating_sub(c_start));
            if comp < 64 {
                continue;
            }
            let a_slice = slice_samples(reference, nominal_start, comp);
            let b_slice = slice_samples(candidate, c_start, comp);
            if a_slice == b_slice {
                return shift as i32;
            }
            let err = mean_abs_diff(a_slice, b_slice);
            if err < best_err {
                best_err = err;
                best_shift = shift as i32;
            }
        }
    }

    if best_shift != 0 && best_err * 4.0 < zero_err {
        best_shift
    } else {
        0
    }
}

fn slice_samples(pcm: &[u8], start_sample: usize, count_samples: usize) -> &[u8] {
    let start = start_sample * BYTES_PER_SAMPLE;
    let end = (start_sample + count_samples) * BYTES_PER_SAMPLE;
    &pcm[start..end]
}

fn is_constant_pcm(pcm: &[u8]) -> bool {
    let mut chunks = pcm.chunks_exact(BYTES_PER_SAMPLE);
    let Some(first) = chunks.next() else {
        return true;
    };
    chunks.all(|c| c == first)
}

fn mean_abs_diff(a: &[u8], b: &[u8]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut sum = 0u64;
    let mut count = 0u64;
    for (ca, cb) in a.chunks_exact(2).zip(b.chunks_exact(2)) {
        let sa = i16::from_le_bytes([ca[0], ca[1]]) as i32;
        let sb = i16::from_le_bytes([cb[0], cb[1]]) as i32;
        sum += (sa - sb).unsigned_abs() as u64;
        count += 1;
    }
    if count == 0 {
        0.0
    } else {
        sum as f64 / count as f64
    }
}

/// Reconstruct each 16-bit PCM channel sample using weighted mode (majority vote)
/// across all collected read passes, falling back to the weighted median on ties.
fn reconstruct_majority_pcm(
    candidates: &[(AccountedVec<u8>, i32, usize)],
    cancel: Option<&AtomicBool>,
) -> Result<AccountedVec<u8>, String> {
    let target_len = candidates
        .iter()
        .max_by_key(|(buf, _, count)| (*count, buf.len()))
        .map_or(0, |(buf, _, _)| buf.len());
    let total_votes = candidates
        .iter()
        .try_fold(0usize, |acc, (_, _, count)| acc.checked_add(*count))
        .ok_or_else(|| "cd_rip: majority vote count overflows host address space".to_owned())?;
    let mut out = AccountedVec::<u8>::try_with_exact_capacity(
        target_len,
        "cd_rip:majority_pcm",
        "majority reconstruction PCM buffer",
        false,
    )
    .map_err(scoped_err)?;
    out.resize_filled(target_len, 0, "majority reconstruction PCM buffer")
        .map_err(scoped_err)?;
    let votes_bytes = (total_votes as u64)
        .checked_mul(std::mem::size_of::<i16>() as u64)
        .ok_or_else(|| "cd_rip: majority vote byte count overflows u64".to_owned())?;
    let _votes_lease =
        BudgetLease::reserve("cd_rip:majority_votes", votes_bytes, false).map_err(scoped_err)?;
    let mut values: Vec<i16> = Vec::new();
    values.try_reserve_exact(total_votes).map_err(|e| {
        format!("cd_rip: cannot allocate majority vote scratch buffer ({total_votes} samples): {e}")
    })?;
    for offset in (0..target_len).step_by(2) {
        if (offset & 0x3ff) == 0 {
            check_cancelled(cancel)?;
        }
        values.clear();
        for (buf, _, count) in candidates {
            if offset + 2 <= buf.len() {
                let sample = i16::from_le_bytes([buf[offset], buf[offset + 1]]);
                values.extend(std::iter::repeat_n(sample, *count));
            }
        }
        values.sort_unstable();
        let chosen = if values.is_empty() {
            0i16
        } else {
            let mut best_val = values[values.len() / 2];
            let mut best_run = 1usize;
            let mut cur_val = values[0];
            let mut cur_run = 1usize;
            for &v in &values[1..] {
                if v == cur_val {
                    cur_run += 1;
                    if cur_run > best_run {
                        best_run = cur_run;
                        best_val = cur_val;
                    }
                } else {
                    cur_val = v;
                    cur_run = 1;
                }
            }
            best_val
        };
        out[offset..offset + 2].copy_from_slice(&chosen.to_le_bytes());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cd_rip::cdtext::CdText;
    use crate::cd_rip::media::FRAME_BYTES;
    use crate::cd_rip::toc::Toc;
    use std::collections::BTreeMap;

    /// Synthetic CD-DA media for testing rereads, corruption, I/O faults, and jitter.
    struct FaultyMedia {
        pcm: Vec<u8>,
        total_frames: u64,
        call_counts: BTreeMap<u64, usize>,
        /// For a given `read_start_frame` and pass index, optionally inject a sample shift.
        jitter_map: BTreeMap<(u64, usize), i32>,
        /// For a given `read_start_frame` and pass index, corrupt byte indices.
        corrupt_map: BTreeMap<(u64, usize), Vec<usize>>,
        /// For a given `read_start_frame` and pass index, return an I/O error.
        error_map: BTreeMap<(u64, usize), String>,
    }

    impl FaultyMedia {
        fn sine_frames(frames: u64, freq_hz: f64) -> Self {
            let total_samples = (frames as usize) * SAMPLES_PER_FRAME;
            let mut pcm = Vec::with_capacity(total_samples * BYTES_PER_SAMPLE);
            for i in 0..total_samples {
                let t = i as f64 / 44_100.0;
                let left = ((std::f64::consts::TAU * freq_hz * t).sin() * 14000.0).round() as i16;
                let right =
                    ((std::f64::consts::TAU * (freq_hz * 1.25) * t).cos() * 14000.0).round() as i16;
                pcm.extend_from_slice(&left.to_le_bytes());
                pcm.extend_from_slice(&right.to_le_bytes());
            }
            Self {
                pcm,
                total_frames: frames,
                call_counts: BTreeMap::new(),
                jitter_map: BTreeMap::new(),
                corrupt_map: BTreeMap::new(),
                error_map: BTreeMap::new(),
            }
        }
    }

    impl CddaMedia for FaultyMedia {
        fn toc(&mut self) -> Result<Toc, String> {
            Ok(Toc::from_starts(&[(1, 0, None, 1)], self.total_frames))
        }

        fn cd_text(&mut self) -> Result<Option<CdText>, String> {
            Ok(None)
        }

        fn read_frames(&mut self, frame: u64, frames: u32) -> Result<Vec<u8>, String> {
            let pass = {
                let entry = self.call_counts.entry(frame).or_insert(0);
                let current = *entry;
                *entry += 1;
                current
            };
            if let Some(msg) = self.error_map.get(&(frame, pass)) {
                return Err(msg.clone());
            }
            let total_samples = self.pcm.len() / BYTES_PER_SAMPLE;
            let want_samples = frames as usize * SAMPLES_PER_FRAME;
            let base_sample = frame as isize * SAMPLES_PER_FRAME as isize;
            // A positive jitter shift `+s` means the drive started `s` samples early,
            // placing logical sample `base_sample` at index `+s` in the returned buffer.
            let shift = self.jitter_map.get(&(frame, pass)).copied().unwrap_or(0) as isize;
            let mut out = vec![0u8; want_samples * BYTES_PER_SAMPLE];
            for i in 0..want_samples {
                let src_sample = base_sample + (i as isize) - shift;
                if src_sample >= 0 && (src_sample as usize) < total_samples {
                    let s = src_sample as usize * BYTES_PER_SAMPLE;
                    let d = i * BYTES_PER_SAMPLE;
                    out[d..d + BYTES_PER_SAMPLE]
                        .copy_from_slice(&self.pcm[s..s + BYTES_PER_SAMPLE]);
                }
            }
            if let Some(indices) = self.corrupt_map.get(&(frame, pass)) {
                for &idx in indices {
                    if idx < out.len() {
                        out[idx] ^= 0xff;
                    }
                }
            }
            Ok(out)
        }

        fn describe(&self) -> String {
            "faulty synthetic drive".to_owned()
        }

        fn total_frames(&self) -> Option<u64> {
            Some(self.total_frames)
        }
    }

    #[test]
    fn secure_rereads_recover_transient_corruption_and_io_errors() {
        let mut media = FaultyMedia::sine_frames(30, 440.0);
        let expected = media.pcm.clone();
        // Block 0 (frame 0): pass 0 corrupted, passes 1 & 2 clean.
        media.corrupt_map.insert((0, 0), vec![100, 101, 500]);
        // Block 1 (read_start = 10 - 2 = 8): pass 0 I/O error, passes 1 & 2 clean.
        media
            .error_map
            .insert((8, 0), "transient read timeout".to_owned());

        let config = SecureConfig {
            mode: ExtractionMode::Secure,
            verify_reads: 2,
            max_rereads: 6,
            jitter_correction: true,
            overlap_frames: 2,
            read_offset_samples: 0,
            abort_on_unrecoverable: true,
            block_frames: 10,
            transfer_frames: DEFAULT_TRANSFER_FRAMES,
        };
        let mut out = Vec::new();
        let report = extract_track(&mut media, 0, 30, 0, Some(30), &config, |chunk| {
            out.extend_from_slice(chunk);
            Ok(())
        })
        .expect("secure extraction recovers cleanly");

        assert_eq!(out, expected);
        assert!(report.verified);
        assert!(report.rereads >= 2);
        assert_eq!(report.recovered_blocks, 2);
        assert_eq!(report.unverified_blocks, 0);
    }

    #[test]
    fn jitter_correction_realigns_positive_and_negative_shifts_exactly() {
        let mut media = FaultyMedia::sine_frames(30, 523.25);
        let expected = media.pcm.clone();
        // Block 1 starts at frame 10 -> read_start = 8 (2-frame overlap).
        // Inject +17 sample shift on both passes!
        media.jitter_map.insert((8, 0), 17);
        media.jitter_map.insert((8, 1), 17);
        // Block 2 starts at frame 20 -> read_start = 18 (2-frame overlap).
        // Inject -23 sample shift on pass 0 and +9 sample shift on pass 1!
        media.jitter_map.insert((18, 0), -23);
        media.jitter_map.insert((18, 1), 9);

        let config = SecureConfig {
            mode: ExtractionMode::Secure,
            verify_reads: 2,
            max_rereads: 4,
            jitter_correction: true,
            overlap_frames: 2,
            read_offset_samples: 0,
            abort_on_unrecoverable: true,
            block_frames: 10,
            transfer_frames: DEFAULT_TRANSFER_FRAMES,
        };
        let mut out = Vec::new();
        let report = extract_track(&mut media, 0, 30, 0, Some(30), &config, |chunk| {
            out.extend_from_slice(chunk);
            Ok(())
        })
        .expect("jitter correction aligns every block");

        assert_eq!(out, expected);
        assert!(report.verified);
        assert!(report.jitter_corrections >= 2);
        assert_eq!(report.max_jitter_samples, 23);
    }

    #[test]
    fn unrecoverable_mismatch_respects_abort_flag_or_reconstructs_majority() {
        let mut media = FaultyMedia::sine_frames(10, 440.0);
        // Every pass returns a distinct corrupted byte so verify_reads=3 never reaches consensus.
        media.corrupt_map.insert((0, 0), vec![40]);
        media.corrupt_map.insert((0, 1), vec![80]);
        media.corrupt_map.insert((0, 2), vec![120]);
        media.corrupt_map.insert((0, 3), vec![160]);

        let strict = SecureConfig {
            mode: ExtractionMode::Secure,
            verify_reads: 3,
            max_rereads: 1,
            jitter_correction: false,
            overlap_frames: 0,
            read_offset_samples: 0,
            abort_on_unrecoverable: true,
            block_frames: 10,
            transfer_frames: DEFAULT_TRANSFER_FRAMES,
        };
        assert!(extract_track(&mut media, 0, 10, 0, Some(10), &strict, |_| Ok(())).is_err());

        // Reset counters and run with abort_on_unrecoverable = false -> majority recovers original!
        media.call_counts.clear();
        let expected = media.pcm.clone();
        let lenient = SecureConfig {
            abort_on_unrecoverable: false,
            ..strict
        };
        let mut out = Vec::new();
        let report = extract_track(&mut media, 0, 10, 0, Some(10), &lenient, |c| {
            out.extend_from_slice(c);
            Ok(())
        })
        .expect("lenient mode reconstructs majority");
        assert_eq!(out, expected);
        assert!(!report.verified);
        assert_eq!(report.unverified_blocks, 1);
    }

    #[test]
    fn read_offset_samples_shifts_audio_deterministically() {
        let mut media = FaultyMedia::sine_frames(10, 330.0);
        let original = media.pcm.clone();
        let config = SecureConfig {
            mode: ExtractionMode::Burst,
            verify_reads: 1,
            max_rereads: 0,
            jitter_correction: false,
            overlap_frames: 0,
            read_offset_samples: 12,
            abort_on_unrecoverable: false,
            block_frames: 10,
            transfer_frames: DEFAULT_TRANSFER_FRAMES,
        };
        let mut out = Vec::new();
        let report = extract_track(&mut media, 0, 5, 0, Some(10), &config, |c| {
            out.extend_from_slice(c);
            Ok(())
        })
        .expect("offset extraction succeeds");
        let want_bytes = 5 * FRAME_BYTES as usize;
        assert_eq!(out.len(), want_bytes);
        assert_eq!(&out[..], &original[12 * 4..12 * 4 + want_bytes]);
        assert!(!report.verified);
        assert_eq!(report.blocks_read, 1);
        assert_eq!(report.unverified_blocks, 1);
    }

    #[test]
    fn burst_and_single_pass_extraction_report_unverified_truthfully() {
        let mut media = FaultyMedia::sine_frames(20, 440.0);
        let burst = SecureConfig {
            mode: ExtractionMode::Burst,
            verify_reads: 2,
            max_rereads: 8,
            jitter_correction: false,
            overlap_frames: 0,
            read_offset_samples: 0,
            abort_on_unrecoverable: false,
            block_frames: 10,
            transfer_frames: DEFAULT_TRANSFER_FRAMES,
        };
        let mut out = Vec::new();
        let report = extract_track(&mut media, 0, 20, 0, Some(20), &burst, |c| {
            out.extend_from_slice(c);
            Ok(())
        })
        .expect("burst extraction succeeds");
        assert_eq!(out, media.pcm);
        assert_eq!(report.mode, "burst");
        assert!(!report.verified);
        assert_eq!(report.blocks_read, 2);
        assert_eq!(report.unverified_blocks, 2);
        assert_eq!(report.total_read_passes, 2);
        assert_eq!(report.rereads, 0);

        // Zero-frame burst track also never claims verification.
        let empty_report = extract_track(&mut media, 0, 0, 0, Some(20), &burst, |_| Ok(()))
            .expect("empty burst extraction succeeds");
        assert!(!empty_report.verified);

        // Secure mode with verify_reads=1 also never verifies reads.
        let single_secure = SecureConfig {
            mode: ExtractionMode::Secure,
            verify_reads: 1,
            max_rereads: 4,
            jitter_correction: false,
            overlap_frames: 0,
            read_offset_samples: 0,
            abort_on_unrecoverable: false,
            block_frames: 10,
            transfer_frames: DEFAULT_TRANSFER_FRAMES,
        };
        let single_report =
            extract_track(&mut media, 0, 20, 0, Some(20), &single_secure, |_| Ok(()))
                .expect("single-pass secure extraction succeeds");
        assert!(!single_report.verified);
        assert_eq!(single_report.blocks_read, 2);
        assert_eq!(single_report.unverified_blocks, 2);
    }

    #[test]
    fn cooperative_cancellation_stops_extraction_cleanly() {
        let mut media = FaultyMedia::sine_frames(30, 440.0);
        let cancel = AtomicBool::new(false);
        let config = SecureConfig {
            mode: ExtractionMode::Burst,
            block_frames: 5,
            jitter_correction: false,
            overlap_frames: 0,
            ..SecureConfig::default()
        };
        let mut chunks = 0usize;
        let err = extract_track_cancellable(
            &mut media,
            0,
            30,
            0,
            Some(30),
            &config,
            Some(&cancel),
            |_| {
                chunks += 1;
                if chunks == 2 {
                    cancel.store(true, Ordering::Relaxed);
                }
                Ok(())
            },
        )
        .expect_err("cancelled extraction must return scoped error");
        assert!(
            err.contains("cd_rip:") && err.contains("cancelled"),
            "got: {err}"
        );
        assert_eq!(chunks, 2);
    }
}
