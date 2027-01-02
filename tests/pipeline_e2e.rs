//! End-to-end coverage of the eight Core SOTA engines merged into the
//! pipeline: the BWDIF deinterlacer, the motion-compensated temporal
//! denoiser, the SIMD temporal VSR stack, the CAMBI and SSIMULACRA2 quality
//! metrics, the ten-bit P010 encoder negotiation, the DXCore and NPU
//! scheduler, and the multi-monitor capture geometry.
//!
//! Every engine is run against deterministic interlaced or noisy synthetic
//! frames, and the quality or metric improvement it is supposed to produce
//! is asserted. The product modules are compiled into this binary through
//! the same `#[path]` convention the other integration tests use, so the
//! assertions run against the real code, not a re-implementation.

#![allow(dead_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use disc_os_ffi::accel::{Accelerator, ComputePreference, Device, Kind};
use disc_os_ffi::capture_devices::{
    capture_capabilities, enumerate_monitors, scale_from_dpi, CaptureRect, MonitorInfo,
};

use hw_encoder_tuning::{
    negotiate_codec, narrow_picture, narrow_to_eight_bits, nv12_bytes, p010_words, pack_ten_bits,
    unpack_ten_bits, widen_picture, widen_to_ten_bits, CodecAdjustment, CodecProfile, CodecSupport,
    PixelFormat, RateControlMode, VideoCodec, MAX_ADJUSTMENTS,
};
use media_pipeline::cleanup::{clean, deblock_levels, Cleanup, TemporalState};
use media_pipeline::deinterlace::{Deinterlacer, OutputMode, Parity};
use media_pipeline::h264::{H264EncoderConfig, RateControlMode as H264RateControl};
use media_pipeline::quality::{
    banding_score, blocking_index, busy_scene, dark_scene, encode_scene_to_mp4, grain_retention,
    ssim, QualityGate,
};
use memory_budget::{BudgetPolicy, MemoryCapacity, ResourceMode};
use npu_scheduler::{
    device_profiles, engine_for, largest_batch, os_accelerators, ComputeRequest, ComputeRouter,
    DeviceProfile, Engine as NpuEngine, QuantizationDescriptor, RelocationCause, RouteError,
    Scheduler, SkipReason, TensorShape, TensorSpec, TileShape, FORMAT_ALL, FORMAT_INT8,
};
use screen_capture::basic::{
    capture_dimensions, physical_region_dimensions, resolve_capture_region, resolve_focus,
};
use screen_capture::config::MonitorFocus;
use screen_capture::frame::Rect;
use sr_engine::{SrModel, SrTopology, TemporalAccumulator};
use upscale_rust::{Engine as UpscaleEngine, Plan, Route};

// ---------------------------------------------------------------------------
// The product modules, compiled into this test binary.
// ---------------------------------------------------------------------------

mod media_pipeline {
//! Pure-Rust media pipeline: probe, decode, encode, mux.
//!
//! Everything the rip, convert, mux and probe stages need runs inside this
//! process. No stage spawns external media or probe executables; the codecs below are owned
//! Rust implementations and the only operating-system calls live in
//! `disc-os-ffi`, where the unsafe code is isolated.
//!
//! The pipeline reads MPEG-2 video and AC-3 audio out of a program stream or a
//! bare elementary stream, decodes the video to pictures, rescales it, encodes
//! it to H.264 and writes the result into an MP4 with playback-only metadata.
//! AC-3 audio is carried through unchanged, so the soundtrack is bit exact.


    // Each submodule is declared with an explicit path: a module
    // reached through a path attribute looks for its own submodules
    // in the directory of the file it was loaded from, and these
    // submodules sit one directory below their parent file. The
    // parent file's own contents follow, because the submodules'
    // tests and the quality module reach the items it defines.
    #[path = "../../src/media_pipeline/aac.rs"]
    pub mod aac;
    #[path = "../../src/media_pipeline/aac_lc.rs"]
    pub mod aac_lc;
    #[path = "../../src/media_pipeline/ac3.rs"]
    pub mod ac3;
    #[path = "../../src/media_pipeline/analysis.rs"]
    pub mod analysis;
    #[path = "../../src/media_pipeline/cleanup.rs"]
    pub mod cleanup;
    #[path = "../../src/media_pipeline/color.rs"]
    pub mod color;
    #[path = "../../src/media_pipeline/compute.rs"]
    pub mod compute;
    #[path = "../../src/media_pipeline/containers.rs"]
    pub mod containers;
    #[path = "../../src/media_pipeline/deinterlace.rs"]
    pub mod deinterlace;
    #[path = "../../src/media_pipeline/vc3_mezzanine.rs"]
    pub mod vc3_mezzanine;
    #[path = "../../src/media_pipeline/vc3_tables.rs"]
    pub mod vc3_tables;
    #[path = "../../src/media_pipeline/ffv1.rs"]
    pub mod ffv1;
    #[path = "../../src/media_pipeline/h264.rs"]
    pub mod h264;
    #[allow(dead_code)]
    #[path = "../../src/media_pipeline/av1_cdf.rs"]
    pub mod av1_cdf;
    #[allow(dead_code)]
    #[path = "../../src/media_pipeline/av1_dsp.rs"]
    pub mod av1_dsp;
    #[allow(dead_code)]
    #[path = "../../src/media_pipeline/av1.rs"]
    pub mod av1;
    #[path = "../../src/media_pipeline/av1_comparison_codec.rs"]
    pub mod av1_comparison_codec;
    #[path = "../../src/media_pipeline/av1_cpu.rs"]
    pub mod av1_cpu;
    #[path = "../../src/media_pipeline/av1_tables.rs"]
    pub(crate) mod av1_tables;
    #[path = "../../src/media_pipeline/hardware_decode.rs"]
    pub mod hardware_decode;
    #[path = "../../src/media_pipeline/hw_decode.rs"]
    pub mod hw_decode;
    #[path = "../../src/media_pipeline/h264_cabac.rs"]
    mod h264_cabac;
    #[path = "../../src/media_pipeline/h264_deblock.rs"]
    mod h264_deblock;
    #[path = "../../src/media_pipeline/legacy.rs"]
    pub mod legacy;
    #[path = "../../src/media_pipeline/vc3.rs"]
    pub mod vc3;
    #[path = "../../src/media_pipeline/metadata.rs"]
    pub mod metadata;
    #[path = "../../src/media_pipeline/mkv.rs"]
    pub mod mkv;
    #[path = "../../src/media_pipeline/mp2.rs"]
    pub mod mp2;
    #[path = "../../src/media_pipeline/mp4.rs"]
    pub mod mp4;
    #[path = "../../src/media_pipeline/mpeg2.rs"]
    pub mod mpeg2;
    #[path = "../../src/media_pipeline/mux.rs"]
    pub mod mux;
    #[path = "../../src/media_pipeline/opus_celt.rs"]
    pub mod opus_celt;
    #[path = "../../src/media_pipeline/picture_clock.rs"]
    pub mod picture_clock;
    #[path = "../../src/media_pipeline/profile.rs"]
    pub mod profile;
    #[path = "../../src/media_pipeline/rdd36.rs"]
    pub mod rdd36;
    pub use rdd36 as prores;
    #[path = "../../src/media_pipeline/ps.rs"]
    pub mod ps;
    #[path = "../../src/media_pipeline/quality.rs"]
    pub mod quality;
    #[path = "../../src/media_pipeline/reframe.rs"]
    pub mod reframe;
    #[path = "../../src/media_pipeline/scale.rs"]
    pub mod scale;
    #[path = "../../src/media_pipeline/transport.rs"]
    pub mod transport;
    #[path = "../../src/media_pipeline/source.rs"]
    pub mod source;
    #[path = "../../src/media_pipeline/types.rs"]
    pub mod types;
    #[path = "../../src/media_pipeline/video_track.rs"]
    pub mod video_track;
    #[path = "../../src/media_pipeline/vorbis.rs"]
    pub mod vorbis;
    #[path = "../../src/media_pipeline/vp8.rs"]
    pub mod vp8;
    #[cfg(test)]
    #[path = "../../src/media_pipeline/tests.rs"]
    mod tests;

#[allow(unused_imports)]
pub use source::{probe, target_size_with_par, SourceKind};
pub use types::{MarkerSpan, MediaTags};
// The legacy footage shim decodes AAC through the pipeline-level name.
#[allow(unused_imports)]
pub use aac_lc::decode_audio;

use types::MemoryPolicy;

use std::path::Path;

/// A scratch directory for a test, emptied before the test uses it.
///
/// The name carries a stamp, so two test runs on the same machine never share
/// a directory and one run cannot pull the ground from under another.
#[cfg(test)]
pub(crate) fn scratch_dir(prefix: &str, tag: &str) -> std::path::PathBuf {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::SystemTime::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!("{prefix}-{stamp}-{tag}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("scratch");
    dir
}

use crate::grain_dither;

use compute::ComputeTopology;
use h264::{BaselineH264Decoder, H264EncoderConfig, RealH264Encoder};
use mp4::{AudioTrackSpec, Mp4Writer};
use mpeg2::Mpeg2Reader;
use ps::{EsKind, PsDemuxer};

#[path = "../../src/media_pipeline/topology.rs"]
mod topology;
pub use topology::{active_memory_policy, active_topology};

type R<T> = Result<T, String>;

/// The engine that treats each decoded picture.
///
/// The engine is handed the luma, the two chroma planes and the geometry of
/// the picture at the size of the source, and answers with the three planes
/// that are written. It is the directional relief, and it keeps the size of
/// the picture it is handed.
pub type PictureHook = Box<
    dyn FnMut(&[u8], &[u8], &[u8], usize, usize) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>), String>,
>;

/// What to encode and how.
pub struct EncodeRequest<'a> {
    /// The file to read.
    pub source: &'a Path,
    /// The file to write.
    pub output: &'a Path,
    /// The output height in pixels, or zero to keep the source height.
    pub height: u32,
    /// The target bitrate in kilobits per second.
    pub bitrate_kbps: u32,
    /// The playback-only tags to write.
    pub tags: MediaTags,
    /// The chapters to write.
    pub chapters: Vec<MarkerSpan>,
    /// The clean-up to apply to the decoded pictures.
    pub cleanup: cleanup::Cleanup,
    /// Take the combing out of the pictures when the source is interlaced.
    pub deinterlace: Option<deinterlace::Parity>,
    /// The kernel the picture is rescaled with.
    pub resampler: scale::Resampler,
    /// The frame rate to write, overriding the rate of the source.
    pub frame_rate: Option<(u32, u32)>,
    /// The exact size of the pictures to write, overriding the size that
    /// the output height would give.
    pub target: Option<(u32, u32)>,
    /// The size to pad the picture to, with black bars at the sides or at
    /// the top and the bottom.
    ///
    /// The picture keeps the shape it was scaled to and sits in the middle
    /// of the padded frame.
    pub pad: Option<(u32, u32)>,
    /// Run the self-supervised detail restoration over the pictures.
    pub detail: bool,
    /// Break up the banding the delivery scale leaves in the pictures.
    ///
    /// The clean-up debands on the grid of the source, and the scale
    /// quantises the picture a second time at the size it is delivered at.
    /// These settings run the precision-domain deband and dither over the
    /// delivered picture, so the banding that second quantisation leaves is
    /// broken up before the picture is written.
    pub grain: Option<grain_dither::Settings>,
    /// The sound track to take from the source, by its packet identifier.
    ///
    /// A DVD title carries several sound tracks, each in a stream of its
    /// own. When no stream is named, the first one is taken.
    pub audio_stream: Option<u8>,
    /// The file to write the chosen sound track to, unchanged.
    ///
    /// The track is written beside the finished file so that it can be
    /// compared with the track of the disc and put into other files.
    pub audio_out: Option<&'a Path>,
    /// The neural engine.
    ///
    /// The engine is given each picture in colour, at the size of the
    /// source, and returns the picture that is encoded. The picture it
    /// returns sets the size of the output.
    pub neural: Option<&'a mut dyn FnMut(&[u8], usize, usize, usize, usize) -> R<Vec<u8>>>,
    /// The engine that decides what part of each picture is kept.
    ///
    /// The engine is given each decoded picture at the size of the source and
    /// answers with the part of it the delivery keeps. It is the automatic
    /// reframe, and it never lets the delivery carry a black bar.
    pub reframe: Option<reframe::ReframeHook>,
    /// The engine that treats each decoded picture.
    ///
    /// The engine is given each decoded picture at the size of the source and
    /// answers with the picture that is written. It is the directional
    /// relief, and it keeps the size of the picture it is handed.
    pub picture_hook: Option<PictureHook>,
    /// Called with the fraction of the source that has been read.
    pub progress: &'a mut dyn FnMut(f32) -> R<()>,
}

impl<'a> EncodeRequest<'a> {
    fn progress(&mut self, fraction: f32) -> R<()> {
        (self.progress)(fraction.clamp(0.0, 1.0))
    }
}

/// The output picture size for a source of the given geometry.
pub fn target_size(size: (u32, u32), height: u32) -> R<(u32, u32)> {
    target_size_with_par(size, (1, 1), height)
}

/// The output picture size for a request.
///
/// A request that names the size it wants is taken at its word. Otherwise the
/// size follows from the output height and the shape of the source.
fn output_size_with_par(
    request: &EncodeRequest,
    source: (u32, u32),
    par: (u32, u32),
) -> R<(u32, u32)> {
    match request.target {
        Some((width, height)) => {
            if width < 16 || height < 16 || width > 8192 || height > 4320 {
                return Err("Unsupported picture size".into());
            }
            Ok((width & !1, height & !1))
        }
        None => target_size_with_par(source, par, request.height),
    }
}

/// The size the pictures are written at, and the bars they sit in.
///
/// A request that names a padded size keeps the shape it was scaled to and
/// sits in the middle of the padded frame.
fn padded_size(
    request: &EncodeRequest,
    scaled: (u32, u32),
) -> ((u32, u32), Option<(usize, usize)>) {
    match request.pad {
        Some((width, height))
            if width >= scaled.0
                && height >= scaled.1
                && (width > scaled.0 || height > scaled.1) =>
        (
            (width & !1, height & !1),
            Some((width as usize, height as usize)),
        ),
        _ => (scaled, None),
    }
}

/// The state the picture clean-up carries between pictures.
struct PictureState<'a> {
    temporal: cleanup::TemporalState,
    detail: crate::detail::Filter,
    detail_enabled: bool,
    grain: Option<grain_dither::Settings>,
    neural: Option<&'a mut dyn FnMut(&[u8], usize, usize, usize, usize) -> R<Vec<u8>>>,
    reframe: Option<reframe::ReframeHook>,
    picture_hook: Option<PictureHook>,
    rescale: scale::Scratch,
    out_y: Vec<u8>,
    out_u: Vec<u8>,
    out_v: Vec<u8>,
}

impl<'a> PictureState<'a> {
    fn new(detail: bool, grain: Option<grain_dither::Settings>, neural: Option<&'a mut dyn FnMut(&[u8], usize, usize, usize, usize) -> R<Vec<u8>>>) -> Self {
        Self {
            temporal: cleanup::TemporalState::default(),
            detail: crate::detail::Filter::default(),
            detail_enabled: detail,
            grain,
            neural,
            reframe: None,
            picture_hook: None,
            rescale: scale::Scratch::new(),
            out_y: Vec::new(),
            out_u: Vec::new(),
            out_v: Vec::new(),
        }
    }

    /// Carry a reframe engine with the pictures.
    ///
    /// The engine decides what part of each picture is kept. It is given the
    /// picture at the size of the source and answers before the picture is
    /// cleaned up, scaled or written.
    fn with_reframe(mut self, reframe: Option<reframe::ReframeHook>) -> Self {
        self.reframe = reframe;
        self
    }

    /// Carry a picture engine with the pictures.
    ///
    /// The engine treats each decoded picture. It is given the picture at
    /// the size of the source and answers before the picture is cleaned up,
    /// scaled or written, so the treatment it casts lands on the picture the
    /// delivery carries.
    fn with_picture_hook(mut self, picture_hook: Option<PictureHook>) -> Self {
        self.picture_hook = picture_hook;
        self
    }
}

/// The pictures that are ready to be encoded.
///
/// When the source is interlaced the pictures are held one back, because the
/// field that comes second in a picture can only be rebuilt once the picture
/// after it is known.
struct Pictures {
    deinterlacer: Option<deinterlace::Deinterlacer>,
    pending_fields: Option<u8>,
}

impl Pictures {
    fn new(parity: Option<deinterlace::Parity>) -> Self {
        Self {
            deinterlacer: parity.map(deinterlace::Deinterlacer::new),
            pending_fields: None,
        }
    }

    /// Give the pictures a decoded picture and take back the picture that is
    /// ready to be encoded, paired with its MPEG-2 field duration (`2` or `3`).
    fn push(
        &mut self,
        picture: mpeg2::DecodedFrame,
    ) -> Option<(Vec<u8>, Vec<u8>, Vec<u8>, usize, usize, u8)> {
        let width = picture.width;
        let height = picture.height;
        let fields = if picture.repeat_first_field { 3u8 } else { 2u8 };
        match &mut self.deinterlacer {
            Some(deinterlacer) => {
                let prev_fields = self.pending_fields.replace(fields);
                deinterlacer
                    .push_adaptive(
                        picture.y,
                        picture.cb,
                        picture.cr,
                        width,
                        height,
                        picture.top_field_first,
                        picture.progressive_frame,
                    )
                    .map(|out| {
                        (
                            out.y,
                            out.cb,
                            out.cr,
                            out.width,
                            out.height,
                            prev_fields.unwrap_or(fields),
                        )
                    })
            }
            None => Some((picture.y, picture.cb, picture.cr, width, height, fields)),
        }
    }

    /// Take back the picture still held for deinterlacing at the end of the stream.
    ///
    /// The held picture has no picture after it, so the deinterlacer rebuilds it
    /// against itself and returns it with both fields intact. Without this the
    /// final picture of every interlaced source would be dropped.
    fn flush(&mut self) -> Option<(Vec<u8>, Vec<u8>, Vec<u8>, usize, usize, u8)> {
        let held_fields = self.pending_fields.take().unwrap_or(2);
        self.deinterlacer
            .as_mut()
            .and_then(|deinterlacer| deinterlacer.flush())
            .map(|out| (out.y, out.cb, out.cr, out.width, out.height, held_fields))
    }
}

/// Build judder-free `120,000 Hz` per-picture durations from MPEG-2 field counts
/// (`2` or `3` fields per picture at `60000/1001` fields/sec).
///
/// `120,000` is the exact LCM of `24000`, `30000`, and `60000`:
/// - `29.97` frames (`2` fields) become exact `4004` ticks.
/// - `23.976` soft-telecine frames (`2,3,2,3` fields) average to exact `5005` ticks.
/// - Total sum equals `sum(fields) * 2002` with zero cumulative A/V drift.
fn build_mixed_ntsc_durations_120k(fields: &[u8]) -> Vec<u32> {
    let mut out = Vec::with_capacity(fields.len());
    for chunk in fields.chunks(12) {
        let n = chunk.len() as u64;
        let total_ticks: u64 = chunk.iter().map(|&f| u64::from(f.clamp(2, 3)) * 2002).sum();
        let base = (total_ticks / n) as u32;
        let rem = (total_ticks % n) as usize;
        for idx in 0..chunk.len() {
            out.push(if idx < rem { base + 1 } else { base });
        }
    }
    out
}

/// Apply exact `120,000 Hz` variable `stts` durations when an NTSC MPEG-2
/// program stream mixes `23.976p` soft-telecine and `29.97i/p` sections so
/// playback matches the true DVD field clock and AC-3 soundtrack with zero drift.
fn apply_mixed_ntsc_field_clock(
    writer: &mut Mp4Writer,
    rate_num: u32,
    rate_den: u32,
    frame_fields: &[u8],
) -> R<bool> {
    if rate_den != 1001 || !(rate_num == 24_000 || rate_num == 30_000) || frame_fields.is_empty() {
        return Ok(false);
    }
    let total_fields: u64 = frame_fields
        .iter()
        .map(|&f| u64::from(f.clamp(2, 3)))
        .sum();
    let field_ms = (total_fields * 1001 + 30) / 60;
    let cfr_ms = (frame_fields.len() as u64 * 1001 * 1000) / u64::from(rate_num);
    if field_ms.abs_diff(cfr_ms) <= 1500 {
        return Ok(false);
    }
    let durations = build_mixed_ntsc_durations_120k(frame_fields);
    let nominal_delta = if rate_num == 30_000 { 4004 } else { 5005 };
    writer.set_picture_rate(120_000, nominal_delta)?;
    writer.set_video_durations(&durations)?;
    Ok(true)
}

/// Clean up a decoded picture and bring it to the output size.
///
/// The clean-up runs at the size of the source, because that is where the
/// blocking and the noise are. The picture is then scaled to the output
/// size.
fn prepare<'s>(
    luma_in: &[u8],
    cb_in: &[u8],
    cr_in: &[u8],
    mut source_width: usize,
    mut source_height: usize,
    width: usize,
    height: usize,
    pad: Option<(usize, usize)>,
    topology: &ComputeTopology,
    cleanup: &cleanup::Cleanup,
    resampler: scale::Resampler,
    state: &'s mut PictureState,
) -> R<(&'s [u8], &'s [u8], &'s [u8])> {
    // The reframe engine decides what part of the picture is kept before
    // anything else looks at it, so the clean-up, the scale and the write all
    // work on the part of the picture the delivery carries.
    let plan = match state.reframe.as_mut() {
        Some(reframe) => reframe(luma_in, cb_in, cr_in, source_width, source_height)?,
        None => reframe::ReframePlan::Keep,
    };
    let mut cut_planes: Option<(Vec<u8>, Vec<u8>, Vec<u8>)> = None;
    if let reframe::ReframePlan::Crop {
        x,
        y,
        width: cut_width,
        height: cut_height,
    } = plan
    {
        cut_planes = Some(reframe::crop_yuv420(
            luma_in,
            cb_in,
            cr_in,
            source_width,
            source_height,
            x,
            y,
            cut_width,
            cut_height,
        )?);
        source_width = cut_width;
        source_height = cut_height;
    }
    let (luma_in, cb_in, cr_in): (&[u8], &[u8], &[u8]) = match &cut_planes {
        Some((luma, cb, cr)) => (luma, cb, cr),
        None => (luma_in, cb_in, cr_in),
    };
    // The picture engine treats the picture before the clean-up, the scale
    // and the write, so the treatment it casts lands on the picture the
    // delivery carries.
    let mut treated_planes: Option<(Vec<u8>, Vec<u8>, Vec<u8>)> = None;
    let mut hook = state.picture_hook.take();
    if let Some(picture_hook) = hook.as_mut() {
        treated_planes = Some(picture_hook(
            luma_in,
            cb_in,
            cr_in,
            source_width,
            source_height,
        )?);
    }
    state.picture_hook = hook;
    let (luma_in, cb_in, cr_in): (&[u8], &[u8], &[u8]) = match &treated_planes {
        Some((luma, cb, cr)) => (luma, cb, cr),
        None => (luma_in, cb_in, cr_in),
    };
    // Avoid pre-upscale sharpening halos when upscaling (neural SR or HD/4K CAS
    // restores crisp edges cleanly at the target resolution after scaling).
    let post_cas_active =
        cleanup.sharpen > 0.0 && (state.neural.is_some() || (height >= 720 && width > source_width));
    let mut effective_cleanup = *cleanup;
    if state.neural.is_some() || post_cas_active {
        effective_cleanup.sharpen = 0.0;
    }
    let cleaned = cleanup::clean(
        &effective_cleanup,
        luma_in,
        cb_in,
        cr_in,
        source_width,
        source_height,
        &mut state.temporal,
    );
    let mut luma = cleaned.luma;
    let mut cb = cleaned.cb;
    let mut cr = cleaned.cr;
    if state.detail_enabled {
        // The detail filter only restores luma; hand it the plane directly
        // instead of packing a colour picture around it and copying back.
        let _ = state
            .detail
            .process_plane(&mut luma, source_width, source_height);
    }
    let pad_bars = matches!(
        pad,
        Some((padded_width, padded_height))
            if padded_width >= width
                && padded_height >= height
                && (padded_width > width || padded_height > height)
    );
    let (final_w, final_h, off_x, off_y) = match pad {
        Some((padded_width, padded_height)) if pad_bars => (
            padded_width,
            padded_height,
            (padded_width - width) / 2,
            (padded_height - height) / 2,
        ),
        _ => (width, height, 0, 0),
    };
    let filled_blur_radius = match plan {
        reframe::ReframePlan::Filled => Some(0usize),
        reframe::ReframePlan::FilledWithRadius { radius } => Some(radius),
        _ => None,
    };
    if let Some(blur_radius) = filled_blur_radius {
        // The picture keeps its own shape and the shape it is written at is
        // filled around it with a blurred copy of the picture, so the delivery
        // never carries a black bar.
        if source_height < 720 && final_h >= 720 {
            color::bt601_to_bt709_yuv420p(&mut luma, &mut cb, &mut cr, source_width, source_height);
        }
        let (active_width, active_height) =
            reframe::fit_inside(source_width, source_height, width, height);
        let (active_luma, active_cb, active_cr) = if let Some(neural) = state.neural.as_mut() {
            let rgb = if source_height >= 720 {
                color::yuv420p_bt709_to_rgb24(&luma, &cb, &cr, source_width, source_height)?
            } else {
                color::yuv420p_to_rgb24(&luma, &cb, &cr, source_width, source_height)?
            };
            let raised = neural(&rgb, source_width, source_height, active_width, active_height)?;
            if raised.len() != active_width * active_height * 3 {
                return Err("The neural engine returned the wrong picture size".into());
            }
            if active_height >= 720 {
                color::rgb24_to_yuv420p_bt709(&raised, active_width, active_height)?
            } else {
                color::rgb24_to_yuv420p(&raised, active_width, active_height)?
            }
        } else {
            scale::rescale_yuv420p(
                topology,
                resampler,
                &luma,
                &cb,
                &cr,
                source_width,
                source_height,
                active_width,
                active_height,
            )
        };
        let PictureState {
            rescale,
            out_y,
            out_u,
            out_v,
            ..
        } = state;
        reframe::compose_filled_with_radius(
            rescale,
            resampler,
            &luma,
            &cb,
            &cr,
            source_width,
            source_height,
            (&active_luma, &active_cb, &active_cr),
            active_width,
            active_height,
            final_w,
            final_h,
            blur_radius,
            out_y,
            out_u,
            out_v,
        );
        return Ok((&state.out_y, &state.out_u, &state.out_v));
    }
    if let Some(neural) = state.neural.as_mut() {
        // The neural engine works in colour, so the picture is turned into
        // colour for it and turned back again afterwards. Use BT.709 decode for
        // HD/Blu-ray inputs (height >= 720) and BT.601 for SD/DVD inputs so
        // Blu-ray -> 4K and DVD -> 1080p/4K both preserve exact colours.
        let rgb = if source_height >= 720 {
            color::yuv420p_bt709_to_rgb24(&luma, &cb, &cr, source_width, source_height)?
        } else {
            color::yuv420p_to_rgb24(&luma, &cb, &cr, source_width, source_height)?
        };
        let raised = neural(&rgb, source_width, source_height, width, height)?;
        if raised.len() != width * height * 3 {
            return Err("The neural engine returned the wrong picture size".into());
        }
        let (mut ny, ncb, ncr) = if final_h >= 720 {
            color::rgb24_to_yuv420p_bt709(&raised, width, height)?
        } else {
            color::rgb24_to_yuv420p(&raised, width, height)?
        };
        if cleanup.sharpen > 0.0 {
            // Post-SR Contrast-Adaptive Sharpening on the active picture before
            // pillarbox padding so fine details stay crisp with zero edge halos.
            let cas_strength = (cleanup.sharpen * 2.0).clamp(0.15, 0.30);
            cleanup::cas_luma(&mut ny, width, height, cas_strength);
        }
        let (ny, ncb, ncr) = if pad_bars {
            pad_picture(&ny, &ncb, &ncr, width, height, final_w, final_h)
        } else {
            (ny, ncb, ncr)
        };
        state.out_y = ny;
        state.out_u = ncb;
        state.out_v = ncr;
        return Ok((&state.out_y, &state.out_u, &state.out_v));
    }
    // Non-neural SD -> HD/4K path: convert BT.601 source planes to BT.709 at
    // source resolution (<0.4 ms parallel) so output pixels match HD/4K SPS VUI.
    if source_height < 720 && final_h >= 720 {
        color::bt601_to_bt709_yuv420p(&mut luma, &mut cb, &mut cr, source_width, source_height);
    }
    let grain_settings = state.grain.take();
    if let Some(settings) = grain_settings {
        // The precision-domain band breaker runs on the delivered picture
        // before it is fitted into its frame. This is not the path a film
        // without the setting takes, so it keeps the straightforward
        // allocation-per-frame shape.
        let (l, u, v) = if source_width == width && source_height == height {
            (luma, cb, cr)
        } else {
            scale::rescale_yuv420p(
                topology,
                resampler,
                &luma,
                &cb,
                &cr,
                source_width,
                source_height,
                width,
                height,
            )
        };
        let (l, u, v) = break_up_bands(width, height, &l, &u, &v, &settings)?;
        let (l, u, v) = if pad_bars {
            pad_picture(&l, &u, &v, width, height, final_w, final_h)
        } else {
            (l, u, v)
        };
        state.out_y = l;
        state.out_u = u;
        state.out_v = v;
        return Ok((&state.out_y, &state.out_u, &state.out_v));
    }
    let luma_len = final_w * final_h;
    let chroma_w = final_w / 2;
    let chroma_h = final_h / 2;
    let chroma_len = chroma_w * chroma_h;
    let PictureState {
        rescale,
        out_y,
        out_u,
        out_v,
        ..
    } = state;
    if out_y.len() != luma_len {
        *out_y = vec![16u8; luma_len];
    }
    if out_u.len() != chroma_len {
        *out_u = vec![128u8; chroma_len];
        *out_v = vec![128u8; chroma_len];
    }
    rescale.rescale_yuv_into(
        resampler,
        &luma,
        &cb,
        &cr,
        source_width,
        source_height,
        width,
        height,
        out_y,
        out_u,
        out_v,
        final_w,
        off_y,
        off_x,
        chroma_w,
        off_y / 2,
        off_x / 2,
    );
    if post_cas_active && !pad_bars {
        let cas_strength = (cleanup.sharpen * 2.0).clamp(0.15, 0.30);
        cleanup::cas_luma(out_y, final_w, final_h, cas_strength);
    } else if post_cas_active {
        // Apply CAS inside the active picture region only so pillarbox bars stay pure black.
        let mut active = vec![0u8; width * height];
        for row in 0..height {
            let src_off = (off_y + row) * final_w + off_x;
            active[row * width..(row + 1) * width].copy_from_slice(&out_y[src_off..src_off + width]);
        }
        let cas_strength = (cleanup.sharpen * 2.0).clamp(0.15, 0.30);
        cleanup::cas_luma(&mut active, width, height, cas_strength);
        for row in 0..height {
            let dst_off = (off_y + row) * final_w + off_x;
            out_y[dst_off..dst_off + width].copy_from_slice(&active[row * width..(row + 1) * width]);
        }
    }
    Ok((&state.out_y, &state.out_u, &state.out_v))
}

/// Break up the banding the delivery scale leaves in a picture.
///
/// The clean-up debands on the grid of the source; the scale quantises the
/// picture again at the size it is delivered at, and that second
/// quantisation is what a viewer sees. The deband pass works in the precision
/// domain, so a band step below one level is smoothed instead of being
/// rounded away, the grain pass restores the grain the delivery carries, and
/// the dither pass writes the result back to the storage depth without
/// rounding the smoothing away.
///
/// A picture whose chroma planes do not carry the half resolution the
/// four-two-zero layout defines is handed over unchanged: the pass checks its
/// geometry, and a picture that does not match the layout is not the picture
/// the layout describes.
fn break_up_bands(
    width: usize,
    height: usize,
    luma: &[u8],
    cb: &[u8],
    cr: &[u8],
    settings: &grain_dither::Settings,
) -> R<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    let chroma_width = (width + 1) / 2;
    let chroma_height = (height + 1) / 2;
    if cb.len() != chroma_width * chroma_height || cr.len() != chroma_width * chroma_height {
        return Ok((luma.to_vec(), cb.to_vec(), cr.to_vec()));
    }
    let picture = grain_dither::Yuv::new(
        grain_dither::Plane::new(width, height, luma.to_vec()),
        grain_dither::Plane::new(chroma_width, chroma_height, cb.to_vec()),
        grain_dither::Plane::new(chroma_width, chroma_height, cr.to_vec()),
    );
    let out = grain_dither::process(&picture, settings)?;
    Ok((out.luma.samples, out.cb.samples, out.cr.samples))
}

/// Put a picture in the middle of a larger frame, with black bars.
///
/// The bars are black in the limited range the picture uses, so a player
/// shows the same black the picture carries.
fn pad_picture(
    luma: &[u8],
    cb: &[u8],
    cr: &[u8],
    width: usize,
    height: usize,
    padded_width: usize,
    padded_height: usize,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let offset_x = (padded_width - width) / 2;
    let offset_y = (padded_height - height) / 2;
    let mut padded_luma = vec![16u8; padded_width * padded_height];
    if height >= 256 {
        let band = 32usize;
        let bands = height.div_ceil(band);
        let dst_ptr = compute::SyncPtr(padded_luma.as_mut_ptr());
        compute::parallel_for(bands, |b| {
            let y0 = b * band;
            let y1 = (y0 + band).min(height);
            for row in y0..y1 {
                let from = row * width;
                let to = (row + offset_y) * padded_width + offset_x;
                // SAFETY: row bands [y0..y1) write disjoint rows in padded_luma.
                unsafe {
                    std::ptr::copy_nonoverlapping(luma.as_ptr().add(from), dst_ptr.offset(to), width);
                }
            }
        });
    } else {
        for row in 0..height {
            let from = row * width;
            let to = (row + offset_y) * padded_width + offset_x;
            padded_luma[to..to + width].copy_from_slice(&luma[from..from + width]);
        }
    }
    let chroma_width = padded_width / 2;
    let chroma_height = padded_height / 2;
    let mut padded_cb = vec![128u8; chroma_width * chroma_height];
    let mut padded_cr = vec![128u8; chroma_width * chroma_height];
    let source_chroma_width = width / 2;
    let source_chroma_height = height / 2;
    let chroma_x = offset_x / 2;
    let chroma_y = offset_y / 2;
    if source_chroma_height >= 128 {
        let band = 32usize;
        let bands = source_chroma_height.div_ceil(band);
        let cb_ptr = compute::SyncPtr(padded_cb.as_mut_ptr());
        let cr_ptr = compute::SyncPtr(padded_cr.as_mut_ptr());
        compute::parallel_for(bands, |b| {
            let y0 = b * band;
            let y1 = (y0 + band).min(source_chroma_height);
            for row in y0..y1 {
                let from = row * source_chroma_width;
                let to = (row + chroma_y) * chroma_width + chroma_x;
                // SAFETY: row bands [y0..y1) write disjoint rows in padded_cb/cr.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        cb.as_ptr().add(from),
                        cb_ptr.offset(to),
                        source_chroma_width,
                    );
                    std::ptr::copy_nonoverlapping(
                        cr.as_ptr().add(from),
                        cr_ptr.offset(to),
                        source_chroma_width,
                    );
                }
            }
        });
    } else {
        for row in 0..source_chroma_height {
            let from = row * source_chroma_width;
            let to = (row + chroma_y) * chroma_width + chroma_x;
            padded_cb[to..to + source_chroma_width].copy_from_slice(&cb[from..from + source_chroma_width]);
            padded_cr[to..to + source_chroma_width].copy_from_slice(&cr[from..from + source_chroma_width]);
        }
    }
    (padded_luma, padded_cb, padded_cr)
}

/// Choose the strength of the deblocker for a source.
///
/// The pictures are decoded and the step across the block boundaries is
/// compared with the step elsewhere in the picture. A source that shows its
/// block boundaries strongly needs a stronger deblocker.
pub fn calibrate_block(source: &Path) -> R<usize> {
    calibrate_block_at(source, 1, 0, 16)
}

/// Choose the strength of the deblocker for one part of a source.
///
/// The measurement starts at the given place in the source and uses the
/// given number of pictures, so the part of the film that is known to be the
/// worst can be looked at on its own.
pub fn calibrate_block_at(source: &Path, step: usize, offset: u64, frames: usize) -> R<usize> {
    match source::detect(source)? {
        SourceKind::Mp4 => calibrate_block_in_movie(source, step, frames),
        _ => calibrate_block_in_stream(source, step, offset, frames),
    }
}

/// Choose the strength of the deblocker for a movie file.
///
/// The measurement looks at the pictures of the file, every step-th one is
/// left out, so the measurement sees pictures spread through the film.
fn calibrate_block_in_movie(source: &Path, step: usize, frames: usize) -> R<usize> {
    let tracks = mp4::read_tracks(source)?;
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or("The file has no picture track")?;
    if !matches!(video.codec.as_str(), "avc1" | "avc3" | "av01") {
        return Err("The file does not hold H.264 or AV1 video".into());
    }
    let mut file = std::fs::File::open(source).map_err(|e| format!("Cannot read the file: {e}"))?;
    let mut samples: Vec<u8> = Vec::new();
    let mut taken = 0usize;
    let mut index = 0usize;
    analysis::stream_ordered_video_frames(&mut file, video, |_, frame| {
        index += 1;
        if step > 1 && index % step == 0 {
            return Ok(true);
        }
        measure_block(&mut samples, &frame.y, frame.width, frame.height);
        taken += 1;
        Ok(!(taken >= frames.max(1) || samples.len() >= 320 * 240 * 4 * 4))
    })?;
    if samples.len() < 320 * 240 * 4 {
        return Err("No frames available to check for blocking".into());
    }
    Ok(crate::restoration::pick_block(&samples))
}

/// Choose the strength of the deblocker for an elementary stream.
///
/// The measurement starts at the given place in the source and uses the
/// given number of pictures, so the part of the film that is known to be the
/// worst can be looked at on its own.
fn calibrate_block_in_stream(
    source: &Path,
    step: usize,
    offset: u64,
    frames: usize,
) -> R<usize> {
    let es = read_video(source)?;
    let start = (offset as usize).min(es.len());
    let mut reader = Mpeg2Reader::new();
    reader.push(&es[start..]);
    reader.finish();
    let mut samples: Vec<u8> = Vec::new();
    let mut taken = 0usize;
    let mut index = 0usize;
    loop {
        let pictures = reader.next_pictures()?;
        if pictures.is_empty() {
            break;
        }
        for picture in pictures {
            index += 1;
            // Every step-th picture is left out, so the measurement looks at
            // pictures that are spread through the part of the film.
            if step > 1 && index % step == 0 {
                continue;
            }
            let Some((crop, width, height)) = crop_luma(&picture, 320, 240) else {
                continue;
            };
            samples.extend_from_slice(&cleanup::deblock_levels(&crop, width, height));
            taken += 1;
            if taken >= frames.max(1) || samples.len() >= 320 * 240 * 4 * 4 {
                break;
            }
        }
        if taken >= frames.max(1) || samples.len() >= 320 * 240 * 4 * 4 {
            break;
        }
    }
    if samples.len() < 320 * 240 * 4 {
        return Err("No frames available to check for blocking".into());
    }
    Ok(crate::restoration::pick_block(&samples))
}

/// Add the blocking measurements of one picture to the samples.
///
/// The area the measurement uses is cut out of the picture, so the block
/// boundaries of the source stay in step with the picture that is measured.
fn measure_block(samples: &mut Vec<u8>, luma: &[u8], width: usize, height: usize) {
    if width < 320 || height < 240 {
        return;
    }
    let x = (width - 320) / 16 * 8;
    let top = (height - 240) / 16 * 8;
    let mut crop = Vec::with_capacity(320 * 240);
    for row in 0..240 {
        let start = (top + row) * width + x;
        crop.extend_from_slice(&luma[start..start + 320]);
    }
    samples.extend_from_slice(&cleanup::deblock_levels(&crop, 320, 240));
}

/// Cut a luma plane out of a picture at the place the measurement uses.///
/// The cut is placed on a multiple of eight so that the block boundaries of
/// the source stay in step with the picture that is measured.
fn crop_luma(picture: &mpeg2::DecodedFrame, width: usize, height: usize) -> Option<(Vec<u8>, usize, usize)> {
    if picture.width < width || picture.height < height {
        return None;
    }
    let x = (picture.width - width) / 16 * 8;
    let y = (picture.height - height) / 16 * 8;
    let mut out = Vec::with_capacity(width * height);
    for row in 0..height {
        let start = (y + row) * picture.width + x;
        out.extend_from_slice(&picture.y[start..start + width]);
    }
    Some((out, width, height))
}

/// Encode a source into an MP4 file.
///
/// The video is decoded, rescales and encoded to H.264 in process. The audio
/// is carried through unchanged when it is AC-3, so no generation loss is
/// added to the soundtrack. The finished file is checked against the
/// playback-only metadata rule before it is accepted.
pub fn encode(request: &mut EncodeRequest) -> R<String> {
    encode_with_pool_inner(request, None)
}

/// Encode a source using a pre-opened multi-accelerator neural pool when
/// encoding an MPEG-2 program stream (e.g. NPU + Adreno GPU in
/// parallel, or multi-GPU RTX 3090/4090/5090 desktops).
pub fn encode_with_neural_pool(
    request: &mut EncodeRequest,
    pool: &crate::upscale_rust::ParallelNeuralPool,
) -> R<String> {
    encode_with_pool_inner(request, Some(pool))
}

fn encode_with_pool_inner(
    request: &mut EncodeRequest,
    pool: Option<&crate::upscale_rust::ParallelNeuralPool>,
) -> R<String> {
    let kind = source::detect(request.source)?;
    match kind {
        SourceKind::ProgramStream => encode_program_stream(request, pool),
        SourceKind::TransportStream => encode_transport_stream(request, pool),
        SourceKind::Mpeg2Elementary => encode_mpeg2_elementary(request),
        SourceKind::Mp4 => {
            let needs_transcode = request.neural.is_some()
                || pool.is_some()
                || request.detail
                || request.grain.is_some()
                || request.cleanup != cleanup::Cleanup::default()
                || request.pad.is_some()
                || request.reframe.is_some()
                || mp4::read_tracks(request.source).ok().is_some_and(|tracks| {
                    tracks.iter().find(|t| t.is_video()).is_some_and(|v| {
                        output_size_with_par(
                            request,
                            (v.width, v.height),
                            v.pixel_aspect.unwrap_or((1, 1)),
                        )
                        .is_ok_and(|out| out != (v.width & !1, v.height & !1))
                    })
                });
            if needs_transcode {
                encode_movie(request, pool)
            } else {
                remux_mp4(request)
            }
        }
        SourceKind::Matroska => encode_matroska(request, pool),
        SourceKind::Avi | SourceKind::Asf => {
            Err("This container holds video that cannot be decoded in process".into())
        }
        SourceKind::Ac3Elementary => Err("The source has no video".into()),
        SourceKind::Legacy(kind) => Err(match kind {
            legacy::Legacy::Bink1 | legacy::Legacy::Bink2 => {
                "This Bink video cannot be decoded in process"
            }
            legacy::Legacy::Smacker => "This Smacker video cannot be decoded in process",
            legacy::Legacy::Flv => "This Flash video cannot be decoded in process",
            legacy::Legacy::Dv => "This DV footage cannot be decoded in process",
        }
        .into()),
    }
}

/// Copy a finished movie into a new container without re-encoding.
///
/// Supports `.mp4`/`.mov` ↔ `.mkv` and Blu-ray `.m2ts`/`.ts` → `.mkv`/`.mp4`
/// (preserving Blu-ray `S_HDMV/PGS` bit-for-bit in `.mkv` or converting to
/// selectable DVD VobSub `mp4s` in `.mp4`).
pub fn remux(request: &mut EncodeRequest) -> R<String> {
    let kind = source::detect(request.source)?;
    let out_is_mkv = request
        .output
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("mkv"));
    if out_is_mkv {
        let title = request.tags.title.clone();
        return match kind {
            SourceKind::Mp4 => {
                let (frames, _) = mkv::remux_mp4_to_mkv(
                    request.source,
                    request.output,
                    &title,
                    &profile::Colour::default(),
                    |f| request.progress(f),
                )?;
                Ok(format!("{frames} pictures  ·  lossless MP4 -> MKV"))
            }
            SourceKind::TransportStream => {
                let info = source::probe(request.source)?;
                let (frames, _) = mkv::remux_transport_to_mkv(
                    request.source,
                    request.output,
                    &title,
                    &profile::Colour::default(),
                    info.size.0,
                    info.size.1,
                    info.fps,
                    8,
                    |f| request.progress(f),
                )?;
                Ok(format!("{frames} pictures  ·  lossless TS -> MKV"))
            }
            SourceKind::Matroska => {
                std::fs::copy(request.source, request.output)
                    .map_err(|e| format!("Copy MKV: {e}"))?;
                request.progress(1.0)?;
                Ok("Lossless MKV copy".into())
            }
            _ => Err("This container cannot be carried into MKV in process".into()),
        };
    }
    match kind {
        SourceKind::Mp4 => remux_mp4(request),
        SourceKind::Matroska => {
            let tags = request.tags.clone();
            mkv::remux_mkv_to_mp4(request.source, request.output, &tags, |f| request.progress(f))
        }
        SourceKind::TransportStream => {
            let tags = request.tags.clone();
            mkv::remux_transport_to_mp4(request.source, request.output, &tags, |f| {
                request.progress(f)
            })
        }
        _ => Err("This container cannot be carried into MP4 in process".into()),
    }
}

/// Encode a source into an MP4 file, encoding the pictures again.
///
/// This is the way a source that already holds H.264 is handled: the
/// pictures are decoded, cleaned up and encoded again, so a new size, a new
/// rate or a new clean-up can be given to a finished movie. The soundtrack
/// is copied across as it stands, so it stays bit exact.
pub fn transcode(request: &mut EncodeRequest) -> R<String> {
    transcode_with_pool_inner(request, None)
}

/// Transcode a source using a multi-accelerator neural pool when available.
pub fn transcode_with_neural_pool(
    request: &mut EncodeRequest,
    pool: &crate::upscale_rust::ParallelNeuralPool,
) -> R<String> {
    transcode_with_pool_inner(request, Some(pool))
}

fn transcode_with_pool_inner(
    request: &mut EncodeRequest,
    pool: Option<&crate::upscale_rust::ParallelNeuralPool>,
) -> R<String> {
    let kind = source::detect(request.source)?;
    match kind {
        SourceKind::Mp4 => encode_movie(request, pool),
        SourceKind::Matroska => encode_matroska(request, pool),
        SourceKind::ProgramStream => encode_program_stream(request, pool),
        SourceKind::TransportStream => encode_transport_stream(request, pool),
        SourceKind::Mpeg2Elementary => encode_mpeg2_elementary(request),
        SourceKind::Avi | SourceKind::Asf => {
            Err("This container holds video that cannot be decoded in process".into())
        }
        SourceKind::Ac3Elementary => Err("The source has no video".into()),
        SourceKind::Legacy(kind) => Err(match kind {
            legacy::Legacy::Bink1 | legacy::Legacy::Bink2 => {
                "This Bink video cannot be decoded in process"
            }
            legacy::Legacy::Smacker => "This Smacker video cannot be decoded in process",
            legacy::Legacy::Flv => "This Flash video cannot be decoded in process",
            legacy::Legacy::Dv => "This DV footage cannot be decoded in process",
        }
        .into()),
    }
}

/// The picture work a restoration plan asks for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PictureWork {
    /// The clean-up to apply to the decoded pictures.
    pub cleanup: cleanup::Cleanup,
    /// The kernel the picture is rescaled with.
    pub resampler: scale::Resampler,
    /// The size the picture is scaled to.
    pub scaled: (u32, u32),
}

/// Carry out the planned work on the pictures of a source.
///
/// The pictures are decoded and the planned clean-up and scaling are put
/// on them, so a plan that cannot be carried out is refused before a film
/// is encoded. The number of pictures that were worked on is returned.
pub fn check_pictures(source: &Path, work: &PictureWork, frames: usize) -> R<u64> {
    let topology = active_topology(false);
    let mut state = PictureState::new(false, None, None);
    let mut checked = 0u64;
    let wanted = frames.max(1) as u64;
    let kind = source::detect(source)?;
    match kind {
        SourceKind::ProgramStream => {
            analysis::program_pictures(source, 0, |frame| {
                if checked >= wanted {
                    return Ok(false);
                }
                apply_work(frame, work, &topology, &mut state)?;
                checked += 1;
                Ok(true)
            })?;
        }
        SourceKind::Mpeg2Elementary => {
            analysis::elementary_pictures(source, |frame| {
                if checked >= wanted {
                    return Ok(false);
                }
                apply_work(frame, work, &topology, &mut state)?;
                checked += 1;
                Ok(true)
            })?;
        }
        _ => return Err("The source cannot be worked on in process".into()),
    }
    if checked == 0 {
        return Err("The source holds no pictures".into());
    }
    Ok(checked)
}

/// Put the planned work on one decoded picture.
fn apply_work(
    frame: &mpeg2::DecodedFrame,
    work: &PictureWork,
    topology: &ComputeTopology,
    state: &mut PictureState,
) -> R<()> {
    prepare(
        &frame.y,
        &frame.cb,
        &frame.cr,
        frame.width,
        frame.height,
        work.scaled.0 as usize,
        work.scaled.1 as usize,
        None,
        topology,
        &work.cleanup,
        work.resampler,
        state,
    )?;
    Ok(())
}

/// The frame rate to encode at, as a whole number of frames per second.
fn frame_rate(fps: (u32, u32)) -> u32 {
    if fps.0 == 0 {
        return 25;
    }
    let rate = fps.0 as f64 / fps.1.max(1) as f64;
    if rate < 1.0 || rate > 240.0 {
        25
    } else {
        rate.round() as u32
    }
}
/// Encode an MPEG-2 program stream, the shape a DVD video is stored in.
fn encode_program_stream(
    request: &mut EncodeRequest,
    neural_pool: Option<&crate::upscale_rust::ParallelNeuralPool>,
) -> R<String> {
    let stream_info = PsDemuxer::probe(request.source)?;
    let (audio_info, effective_audio_stream) = match request.audio_stream {
        Some(stream) => {
            let info = PsDemuxer::probe_audio(request.source, stream)?;
            if !info.has_ac3 && !info.has_mp2 {
                return Err("The selected audio stream could not be read".into());
            }
            (info, Some(stream))
        }
        None => {
            if stream_info.has_ac3 || stream_info.has_mp2 {
                (stream_info.clone(), None)
            } else {
                // `PsDemuxer::probe` locks onto the first audio packet encountered,
                // which on DTS+AC3 DVDs can be DTS (0x88) or LPCM (0xA0), masking
                // decodable AC-3 (0x80..=0x87) or MP2 (0xC0..=0xDF) tracks.
                // Perform one bounded scan across all audio substreams and pin the
                // lowest-ID valid AC-3 (preferred) or MP2 track.
                let mut ac3_ids: Vec<u8> = Vec::new();
                let mut mp2_ids: Vec<u8> = Vec::new();
                if let Ok(mut scan) = PsDemuxer::open(request.source).map(PsDemuxer::all_audio) {
                    while scan.bytes_read() < (4 << 20) {
                        match scan.next_chunk() {
                            Ok(Some(chunk)) if chunk.kind == EsKind::Audio => {
                                if let Some(sub) = chunk.substream_id {
                                    if (0x80..=0x87).contains(&sub) && !ac3_ids.contains(&sub) {
                                        ac3_ids.push(sub);
                                    }
                                } else if (0xC0..=0xDF).contains(&chunk.stream_id)
                                    && !mp2_ids.contains(&chunk.stream_id)
                                {
                                    mp2_ids.push(chunk.stream_id);
                                }
                            }
                            Ok(Some(_)) => {}
                            _ => break,
                        }
                    }
                }
                ac3_ids.sort_unstable();
                mp2_ids.sort_unstable();
                let mut chosen = None;
                for id in ac3_ids {
                    if let Ok(info) = PsDemuxer::probe_audio(request.source, id) {
                        if info.has_ac3 {
                            chosen = Some((info, Some(id)));
                            break;
                        }
                    }
                }
                if chosen.is_none() {
                    for id in mp2_ids {
                        if let Ok(info) = PsDemuxer::probe_audio(request.source, id) {
                            if info.has_mp2 {
                                chosen = Some((info, Some(id)));
                                break;
                            }
                        }
                    }
                }
                chosen.unwrap_or((stream_info.clone(), None))
            }
        }
    };
    if !stream_info.has_video {
        return Err("The program stream has no video".into());
    }
    let (rate_num, rate_den) = {
        let (n, d) = request.frame_rate.unwrap_or(stream_info.fps);
        let n = if n == 0 { 25 } else { n };
        let d = if d == 0 { 1 } else { d };
        let rate = n as f64 / d as f64;
        if rate < 1.0 || rate > 240.0 {
            (25, 1)
        } else {
            (n, d)
        }
    };
    let fps = frame_rate((rate_num, rate_den));
    let (scaled_width, scaled_height) = output_size_with_par(
        request,
        (stream_info.width, stream_info.height),
        stream_info.par,
    )?;
    let ((width, height), pad) = padded_size(request, (scaled_width, scaled_height));
    let total = std::fs::metadata(request.source)
        .map(|m| m.len())
        .unwrap_or(0)
        .max(1);
    // The source is read, decoded and deinterlaced on a thread of its own.
    // The pictures are handed over a bounded channel while the previous ones
    // are being prepared and encoded, so the serial decode work overlaps the
    // parallel stages instead of leaving the cores idle between them.
    enum StreamItem {
        Video {
            y: Vec<u8>,
            cb: Vec<u8>,
            cr: Vec<u8>,
            width: usize,
            height: usize,
            fields: u8,
            bytes: u64,
        },
        Audio {
            data: Vec<u8>,
            bytes: u64,
        },
        Error(String),
    }

    let topology = active_topology(false);
    let mut enc_cfg = H264EncoderConfig::new(
        width as usize,
        height as usize,
        fps,
        request.bitrate_kbps,
    );
    crate::temporal_vsr::ProTuning::load_active().apply_to_h264(&mut enc_cfg);
    let mut encoder = RealH264Encoder::with_config(enc_cfg);
    let tags = metadata::playback_tags(&request.tags);
    let mut writer = Mp4Writer::create(
        request.output,
        width,
        height,
        fps,
        &tags,
        &request.chapters,
    )?;
    writer.set_picture_rate(rate_num, rate_den)?;
    writer.set_video_config(encoder.avcc_record());
    if request.height == 0 && request.target.is_none() && pad.is_none() && stream_info.par != (1, 1)
    {
        writer.set_pixel_aspect(stream_info.par.0, stream_info.par.1);
    }
    let (audio_track, mut mp2_transcode) = if audio_info.has_ac3 {
        (
            Some(writer.add_audio(AudioTrackSpec::ac3(
                "English",
                *b"eng",
                audio_info.sample_rate.max(1),
                audio_info.channels.max(1),
            ))),
            None,
        )
    } else if audio_info.has_mp2 {
        let out_channels = if audio_info.channels == 1 { 1 } else { 2 };
        let out_rate = if matches!(
            audio_info.sample_rate,
            32_000 | 44_100 | 48_000 | 64_000 | 88_200 | 96_000
        ) {
            audio_info.sample_rate
        } else {
            48_000
        };
        let aac_enc = aac::AacEncoder::new(out_rate, out_channels, 192);
        let track_idx = writer.add_audio(AudioTrackSpec::aac(
            "English",
            *b"eng",
            aac_enc.sample_rate,
            aac_enc.channels,
            aac_enc.audio_specific_config(),
        ));
        (
            Some(track_idx),
            Some((
                mp2::Mp2Decoder::new(),
                aac::AacPcmStream::new(aac_enc),
                out_rate,
                usize::from(out_channels),
                Vec::<f32>::new(),
            )),
        )
    } else {
        (None, None)
    };

    let mut state = PictureState::new(request.detail, request.grain.clone(), request.neural.take())
        .with_reframe(request.reframe.take())
        .with_picture_hook(request.picture_hook.take());
    let source_path = request.source.to_path_buf();
    let audio_stream = effective_audio_stream;
    let deinterlace = request.deinterlace;
    let (source_tx, source_rx) = std::sync::mpsc::sync_channel::<StreamItem>(4);
    let producer = std::thread::Builder::new()
        .name("disc-source".to_string())
        .spawn(move || {
            let result = (|| -> R<()> {
                let mut demuxer = PsDemuxer::open(&source_path)?;
                if let Some(stream) = audio_stream {
                    demuxer = demuxer.only_audio(stream);
                }
                let mut reader = Mpeg2Reader::new();
                let mut pictures = Pictures::new(deinterlace);
                let mut last_bytes = 0u64;
                let mut decoded_any = false;
                loop {
                    let Some(chunk) = demuxer.next_chunk()? else {
                        break;
                    };
                    let bytes = demuxer.bytes_read();
                    last_bytes = bytes;
                    match chunk.kind {
                        EsKind::Video => {
                            reader.push(&chunk.data);
                            loop {
                                let decoded = reader.next_pictures()?;
                                if decoded.is_empty() {
                                    break;
                                }
                                decoded_any = true;
                                for picture in decoded {
                                    if let Some((y, cb, cr, width, height, fields)) = pictures.push(picture) {
                                        if source_tx
                                            .send(StreamItem::Video { y, cb, cr, width, height, fields, bytes })
                                            .is_err()
                                        {
                                            return Ok(());
                                        }
                                    }
                                }
                            }
                        }
                        EsKind::Audio => {
                            let data = chunk.data;
                            if source_tx.send(StreamItem::Audio { data, bytes }).is_err() {
                                return Ok(());
                            }
                        }
                    }
                }
                reader.finish();
                loop {
                    let decoded = reader.next_pictures_eof_tolerant(decoded_any)?;
                    if decoded.is_empty() {
                        break;
                    }
                    decoded_any = true;
                    for picture in decoded {
                        if let Some((y, cb, cr, width, height, fields)) = pictures.push(picture) {
                            if source_tx
                                .send(StreamItem::Video { y, cb, cr, width, height, fields, bytes: last_bytes })
                                .is_err()
                            {
                                return Ok(());
                            }
                        }
                    }
                }
                if let Some((y, cb, cr, width, height, fields)) = pictures.flush() {
                    if source_tx
                        .send(StreamItem::Video { y, cb, cr, width, height, fields, bytes: last_bytes })
                        .is_err()
                    {
                        return Ok(());
                    }
                }
                Ok(())
            })();
            if let Err(message) = result {
                let _ = source_tx.send(StreamItem::Error(message));
            }
        })
        .map_err(|e| format!("Cannot start the decode thread: {e}"))?;
    let mut audio_pending: Vec<u8> = Vec::new();
    let mut audio_file = match request.audio_out {
        Some(path) => Some(
            std::fs::File::create(path).map_err(|e| format!("Cannot write the sound track: {e}"))?,
        ),
        None => None,
    };
    let mut frame_index = 0u64;
    let mut pictures_written = 0u64;
    let mut frame_fields: Vec<u8> = Vec::new();

    if let Some(pool) = neural_pool {
        // Heterogeneous 3-stage ordered pipeline (supporting both every-frame
        // Deep Neural AI and DLSS/BasicVSR-style Temporal Neural VSR):
        // Stage 1 (producer + calling thread): MPEG-2 decode + deinterlace + cleanup + YUV->RGB + duplicate skip + optional optical-flow anchor planning.
        // Stage 2 (N accelerator workers): concurrent fused SR across all verified accelerators with zero-loss active letterbox crop.
        // Stage 3 (encoder thread): exact-order BTreeMap reassembly + neural detail propagation / NPU raw finish + temporal stabilization + BT.709 YUV + post-SR CAS + pad + parallel CABAC H.264 + MP4 muxing.
        struct SrTask {
            seq: u64,
            rgb: Vec<u8>,
            sw: usize,
            sh: usize,
            pts_us: u64,
            keyframe: bool,
            keep_sd: bool,
            diffusion_detail: Option<Vec<f32>>,
        }
        enum PendingVideo {
            Frame {
                output: crate::upscale_rust::WorkerFrameOutput,
                sd_rgb: Option<(Vec<u8>, usize, usize)>,
                pts_us: u64,
                keyframe: bool,
                diffusion_detail: Option<(Vec<f32>, usize, usize)>,
            },
            Propagate {
                cur_rgb: Vec<u8>,
                sw: usize,
                sh: usize,
                flow: crate::temporal_vsr::FlowField,
                pts_us: u64,
                keyframe: bool,
            },
            Duplicate {
                pts_us: u64,
                keyframe: bool,
            },
        }
        enum CompletedItem {
            Video {
                seq: u64,
                item: PendingVideo,
            },
            Audio {
                seq: u64,
                data: Vec<u8>,
            },
            Error(String),
        }

        let sw_target = scaled_width as usize;
        let sh_target = scaled_height as usize;
        let pad_bars = matches!(
            pad,
            Some((pw, ph)) if pw >= sw_target && ph >= sh_target && (pw > sw_target || ph > sh_target)
        );
        let (final_w, final_h) = match pad {
            Some((pw, ph)) if pad_bars => (pw, ph),
            _ => (sw_target, sh_target),
        };
        let temporal_span = pool.temporal_vsr_span;
        let in_flight_limit = temporal_span.map_or((pool.worker_count() * 2).max(4), |s| s + 8);
        let work_queue = std::sync::Mutex::new((std::collections::VecDeque::<SrTask>::new(), false));
        let not_empty = std::sync::Condvar::new();
        let in_flight = std::sync::Mutex::new(0usize);
        let in_flight_cv = std::sync::Condvar::new();
        let abort = std::sync::atomic::AtomicBool::new(false);
        // Unbounded completion channel paired with `in_flight_limit` makes
        // Stage 1 -> Stage 2 -> Stage 3 mathematically deadlock-free while
        // keeping memory strictly bounded to `in_flight_limit` frames.
        let (done_tx, done_rx) = std::sync::mpsc::channel::<CompletedItem>();
        let cleanup_cfg = request.cleanup;
        let mut effective_cleanup = cleanup_cfg;
        effective_cleanup.sharpen = 0.0;

        let pipeline_result: R<()> = std::thread::scope(|scope| {
            let enc_ref = &mut encoder;
            let writer_ref = &mut writer;
            let mp2_ref = &mut mp2_transcode;
            let audio_file_ref = &mut audio_file;
            let audio_pending_ref = &mut audio_pending;
            let topo_ref = &topology;
            let abort_ref = &abort;
            let in_flight_ref = &in_flight;
            let in_flight_cv_ref = &in_flight_cv;

            let mut worker_handles = Vec::with_capacity(pool.worker_count());
            for &(backend, ref device_id) in &pool.workers {
                let q_ref = &work_queue;
                let ne_ref = &not_empty;
                let tx = done_tx.clone();
                let dev = device_id.clone();
                worker_handles.push(scope.spawn(move || {
                    let npu_scope = (backend == crate::sr_engine::ModelBackend::Npu)
                        .then(disc_os_ffi::compute::npu_session_scope);
                    loop {
                        let task = {
                            let mut guard = q_ref.lock().unwrap();
                            while guard.0.is_empty()
                                && !guard.1
                                && !abort_ref.load(std::sync::atomic::Ordering::Acquire)
                            {
                                guard = ne_ref.wait(guard).unwrap();
                            }
                            if abort_ref.load(std::sync::atomic::Ordering::Acquire) {
                                break;
                            }
                            match guard.0.pop_front() {
                                Some(t) => t,
                                None => break,
                            }
                        };
                        match pool.run_worker_frame(
                            &task.rgb,
                            task.sw,
                            task.sh,
                            sw_target,
                            sh_target,
                            backend,
                            dev.as_deref(),
                        ) {
                            Ok(output) => {
                                let sd_rgb = task.keep_sd.then_some((task.rgb, task.sw, task.sh));
                                let diffusion_detail = task
                                    .diffusion_detail
                                    .map(|dm| (dm, task.sw, task.sh));
                                if tx
                                    .send(CompletedItem::Video {
                                        seq: task.seq,
                                        item: PendingVideo::Frame {
                                            output,
                                            sd_rgb,
                                            pts_us: task.pts_us,
                                            keyframe: task.keyframe,
                                            diffusion_detail,
                                        },
                                    })
                                    .is_err()
                                {
                                    abort_ref.store(true, std::sync::atomic::Ordering::Release);
                                    break;
                                }
                            }
                            Err(e) => {
                                abort_ref.store(true, std::sync::atomic::Ordering::Release);
                                let _ = tx.send(CompletedItem::Error(e));
                                break;
                            }
                        }
                    }
                    if let Some(sc) = npu_scope {
                        let _ = sc.close();
                    }
                }));
            }

            let encoder_handle = scope.spawn(move || -> R<()> {
                let mut temporal = pool.new_temporal();
                let mut last_raw_rgb: Vec<u8> = Vec::new();
                let mut anchor_detail: Vec<i16> = Vec::new();
                let mut pending_video = std::collections::BTreeMap::<u64, PendingVideo>::new();
                let mut pending_audio = std::collections::BTreeMap::<u64, Vec<Vec<u8>>>::new();
                let mut next_seq = 0u64;

                let flush_audio_up_to = |limit_seq: u64,
                                         pending_audio: &mut std::collections::BTreeMap<u64, Vec<Vec<u8>>>,
                                         writer_ref: &mut Mp4Writer,
                                         mp2_ref: &mut Option<(
                                             mp2::Mp2Decoder,
                                             aac::AacPcmStream,
                                             u32,
                                             usize,
                                             Vec<f32>,
                                         )>,
                                         audio_file_ref: &mut Option<std::fs::File>,
                                         audio_pending_ref: &mut Vec<u8>|
                 -> R<()> {
                    let keys: Vec<u64> = pending_audio
                        .range(..=limit_seq)
                        .map(|(&k, _)| k)
                        .collect();
                    for k in keys {
                        if let Some(chunks) = pending_audio.remove(&k) {
                            let Some(track) = audio_track else {
                                continue;
                            };
                            for data in chunks {
                                audio_pending_ref.extend_from_slice(&data);
                                if let Some((mp2_dec, aac_stream, out_rate, out_ch, pcm_buf)) =
                                    mp2_ref.as_mut()
                                {
                                    let split = mp2::split_syncframes(audio_pending_ref);
                                    for frame in &split.frames {
                                        if let Some(file) = audio_file_ref.as_mut() {
                                            use std::io::Write;
                                            file.write_all(frame).map_err(|e| {
                                                format!("Cannot write the sound track: {e}")
                                            })?;
                                        }
                                        pcm_buf.clear();
                                        let info = mp2_dec.decode_frame(frame, pcm_buf)?;
                                        let in_ch = usize::from(info.channels).max(1);
                                        let mut pcm_i16 =
                                            Vec::with_capacity((pcm_buf.len() / in_ch) * *out_ch);
                                        for sample_frame in pcm_buf.chunks_exact(in_ch) {
                                            if in_ch == *out_ch {
                                                for &s in sample_frame {
                                                    pcm_i16.push(
                                                        (s.clamp(-1.0, 1.0) * 32767.0).round()
                                                            as i16,
                                                    );
                                                }
                                            } else if in_ch == 1 && *out_ch == 2 {
                                                let v = (sample_frame[0].clamp(-1.0, 1.0)
                                                    * 32767.0)
                                                    .round()
                                                    as i16;
                                                pcm_i16.push(v);
                                                pcm_i16.push(v);
                                            } else {
                                                let avg =
                                                    sample_frame.iter().copied().sum::<f32>()
                                                        / in_ch as f32;
                                                pcm_i16.push(
                                                    (avg.clamp(-1.0, 1.0) * 32767.0).round() as i16,
                                                );
                                            }
                                        }
                                        if info.sample_rate != *out_rate {
                                            pcm_i16 = aac::resample_pcm_i16(
                                                &pcm_i16,
                                                *out_ch,
                                                info.sample_rate,
                                                *out_rate,
                                            );
                                        }
                                        for encoded in aac_stream.push(&pcm_i16) {
                                            writer_ref.set_audio_frame_samples(
                                                track,
                                                encoded.samples_per_channel,
                                            );
                                            writer_ref.write_audio_sample(track, &encoded.data)?;
                                        }
                                    }
                                    if split.consumed > 0 {
                                        audio_pending_ref.drain(..split.consumed);
                                    }
                                } else {
                                    let split = ac3::split_syncframes(audio_pending_ref);
                                    for frame in &split.frames {
                                        writer_ref.set_audio_frame_samples(track, 1536);
                                        writer_ref.write_audio_sample(track, frame)?;
                                        if let Some(file) = audio_file_ref.as_mut() {
                                            use std::io::Write;
                                            file.write_all(frame).map_err(|e| {
                                                format!("Cannot write the sound track: {e}")
                                            })?;
                                        }
                                    }
                                    if split.consumed > 0 {
                                        audio_pending_ref.drain(..split.consumed);
                                    }
                                }
                            }
                        }
                    }
                    Ok(())
                };

                while let Ok(item) = done_rx.recv() {
                    match item {
                        CompletedItem::Error(e) => {
                            abort_ref.store(true, std::sync::atomic::Ordering::Release);
                            in_flight_cv_ref.notify_all();
                            return Err(e);
                        }
                        CompletedItem::Audio { seq, data } => {
                            pending_audio.entry(seq).or_default().push(data);
                        }
                        CompletedItem::Video { seq, item } => {
                            pending_video.insert(seq, item);
                        }
                    }
                    loop {
                        flush_audio_up_to(
                            next_seq,
                            &mut pending_audio,
                            writer_ref,
                            mp2_ref,
                            audio_file_ref,
                            audio_pending_ref,
                        )?;
                        let Some(vid) = pending_video.remove(&next_seq) else {
                            break;
                        };
                        let (pts_us, keyframe, raw_rgb) = match vid {
                            PendingVideo::Frame {
                                output,
                                sd_rgb,
                                pts_us,
                                keyframe,
                                diffusion_detail,
                            } => {
                                let mut raised_rgb =
                                    pool.finalize_worker_frame(output, sw_target, sh_target)?;
                                if let Some((ref dm, dsw, dsh)) = diffusion_detail {
                                    raised_rgb =
                                        crate::vsr_engine::VsrSession::refine_stage3_diffusion(
                                            &raised_rgb,
                                            sw_target,
                                            sh_target,
                                            dsw,
                                            dsh,
                                            dm,
                                            pool.pro.frequency_lock,
                                        );
                                }
                                if let Some((sd, sw, sh)) = sd_rgb {
                                    let base = crate::temporal_vsr::resize_rgb24_bicubic(
                                        &sd, sw, sh, sw_target, sh_target,
                                    );
                                    anchor_detail = crate::temporal_vsr::extract_detail_residual(
                                        &raised_rgb,
                                        &base,
                                    );
                                }
                                last_raw_rgb.clear();
                                last_raw_rgb.extend_from_slice(&raised_rgb);
                                (pts_us, keyframe, raised_rgb)
                            }
                            PendingVideo::Propagate {
                                cur_rgb,
                                sw,
                                sh,
                                flow,
                                pts_us,
                                keyframe,
                            } => {
                                let mut synth = crate::temporal_vsr::synthesize_propagated_frame_with_crop(
                                    &cur_rgb,
                                    sw,
                                    sh,
                                    sw_target,
                                    sh_target,
                                    &anchor_detail,
                                    &flow,
                                    pool.pro.letterbox_crop,
                                );
                                crate::denoise_grain::process_rgb24(
                                    sw_target,
                                    sh_target,
                                    &mut synth,
                                    pool.grain_mode,
                                )?;
                                last_raw_rgb.clear();
                                last_raw_rgb.extend_from_slice(&synth);
                                (pts_us, keyframe, synth)
                            }
                            PendingVideo::Duplicate { pts_us, keyframe } => {
                                (pts_us, keyframe, last_raw_rgb.clone())
                            }
                        };
                        {
                            let mut n = in_flight_ref.lock().unwrap();
                            *n = n.saturating_sub(1);
                            in_flight_cv_ref.notify_one();
                        }
                        if raw_rgb.len() != sw_target * sh_target * 3 {
                            return Err("The neural engine returned the wrong picture size".into());
                        }
                        let mut stabilised = if pool.pro.temporal_strength > 0.0 {
                            temporal.accumulate(&raw_rgb, sw_target, sh_target)
                        } else {
                            raw_rgb
                        };
                        let cas_strength: f64 = match pool.pro.cas_strength {
                            Some(s) => f64::from(s),
                            None if cleanup_cfg.sharpen > 0.0 => {
                                (cleanup_cfg.sharpen * 2.0).clamp(0.15, 0.30)
                            }
                            None => 0.0,
                        };
                        // When post-SR Contrast-Adaptive Sharpening (`cas_luma`) is active,
                        // skip the redundant binomial unsharp mask to avoid double-sharpening
                        // edge halos and save an extra full-frame RGB pass.
                        if cas_strength <= 0.0 {
                            pool.post_sharpen(&mut stabilised, sw_target, sh_target)?;
                        }
                        let (mut ny, ncb, ncr) = if final_h >= 720 {
                            color::rgb24_to_yuv420p_bt709(&stabilised, sw_target, sh_target)?
                        } else {
                            color::rgb24_to_yuv420p(&stabilised, sw_target, sh_target)?
                        };
                        if cas_strength > 0.0 {
                            cleanup::cas_luma(&mut ny, sw_target, sh_target, cas_strength);
                        }
                        let (ny, ncb, ncr) = if pad_bars {
                            pad_picture(&ny, &ncb, &ncr, sw_target, sh_target, final_w, final_h)
                        } else {
                            (ny, ncb, ncr)
                        };
                        let (sample, _receipt) =
                            enc_ref.encode_yuv420p(topo_ref, &ny, &ncb, &ncr, pts_us, keyframe);
                        writer_ref.write_video_sample(&sample.avcc_sample, sample.keyframe)?;
                        next_seq += 1;
                    }
                }
                flush_audio_up_to(
                    u64::MAX,
                    &mut pending_audio,
                    writer_ref,
                    mp2_ref,
                    audio_file_ref,
                    audio_pending_ref,
                )?;
                Ok(())
            });

            let mut prepare_err: Option<String> = None;
            let mut prev_rgb: Vec<u8> = Vec::new();
            let mut anchor_luma: Vec<u8> = Vec::new();
            let mut anchor_dims: (usize, usize) = (0, 0);
            let mut prev_flow: Option<crate::temporal_vsr::FlowField> = None;
            let mut frames_since_anchor: usize = 0;
            let mut vsr_stage1 = pool.open_vsr_session(false);

            while let Ok(item) = source_rx.recv() {
                if abort.load(std::sync::atomic::Ordering::Acquire) {
                    break;
                }
                let progress_bytes;
                match item {
                    StreamItem::Error(message) => {
                        prepare_err = Some(message);
                        abort.store(true, std::sync::atomic::Ordering::Release);
                        break;
                    }
                    StreamItem::Video {
                        y: luma,
                        cb,
                        cr,
                        width: source_width,
                        height: source_height,
                        fields,
                        bytes,
                    } => {
                        frame_fields.push(fields);
                        let cleaned = cleanup::clean(
                            &effective_cleanup,
                            &luma,
                            &cb,
                            &cr,
                            source_width,
                            source_height,
                            &mut state.temporal,
                        );
                        let mut cluma = cleaned.luma;
                        if state.detail_enabled {
                            let _ = state
                                .detail
                                .process_plane(&mut cluma, source_width, source_height);
                        }
                        let rgb = match if source_height >= 720 {
                            color::yuv420p_bt709_to_rgb24(
                                &cluma,
                                &cleaned.cb,
                                &cleaned.cr,
                                source_width,
                                source_height,
                            )
                        } else {
                            color::yuv420p_to_rgb24(
                                &cluma,
                                &cleaned.cb,
                                &cleaned.cr,
                                source_width,
                                source_height,
                            )
                        } {
                            Ok(r) => r,
                            Err(e) => {
                                prepare_err = Some(e);
                                abort.store(true, std::sync::atomic::Ordering::Release);
                                break;
                            }
                        };
                        // Acquire one in-flight slot so memory stays strictly bounded.
                        {
                            let mut n = in_flight.lock().unwrap();
                            while *n >= in_flight_limit
                                && !abort.load(std::sync::atomic::Ordering::Acquire)
                            {
                                n = in_flight_cv.wait(n).unwrap();
                            }
                            if abort.load(std::sync::atomic::Ordering::Acquire) {
                                break;
                            }
                            *n += 1;
                        }
                        let seq = frame_index;
                        let keyframe = frame_index % 48 == 0;
                        let pts_us = (frame_index * 1_000_000 * u64::from(rate_den))
                            / u64::from(rate_num.max(1));
                        if !prev_rgb.is_empty() && prev_rgb.as_slice() == rgb.as_slice() {
                            if done_tx
                                .send(CompletedItem::Video {
                                    seq,
                                    item: PendingVideo::Duplicate { pts_us, keyframe },
                                })
                                .is_err()
                            {
                                abort.store(true, std::sync::atomic::Ordering::Release);
                                break;
                            }
                        } else {
                            prev_rgb.clear();
                            prev_rgb.extend_from_slice(&rgb);
                            let propagate_flow = if let Some(max_span) = temporal_span {
                                let cur_y = crate::temporal_vsr::rgb24_to_luma(
                                    &rgb,
                                    source_width,
                                    source_height,
                                );
                                if !anchor_luma.is_empty()
                                    && anchor_dims == (source_width, source_height)
                                    && frames_since_anchor < max_span
                                {
                                    let flow = crate::temporal_vsr::estimate_flow(
                                        &anchor_luma,
                                        &cur_y,
                                        source_width,
                                        source_height,
                                        prev_flow.as_ref(),
                                    );
                                    if !flow.needs_fresh_anchor_with_threshold(pool.pro.motion_threshold) {
                                        frames_since_anchor += 1;
                                        prev_flow = Some(flow.clone());
                                        Some(flow)
                                    } else {
                                        anchor_luma = cur_y;
                                        anchor_dims = (source_width, source_height);
                                        prev_flow = None;
                                        frames_since_anchor = 0;
                                        None
                                    }
                                } else {
                                    anchor_luma = cur_y;
                                    anchor_dims = (source_width, source_height);
                                    prev_flow = None;
                                    frames_since_anchor = 0;
                                    None
                                }
                            } else {
                                None
                            };
                            if let Some(flow) = propagate_flow {
                                if done_tx
                                    .send(CompletedItem::Video {
                                        seq,
                                        item: PendingVideo::Propagate {
                                            cur_rgb: rgb,
                                            sw: source_width,
                                            sh: source_height,
                                            flow,
                                            pts_us,
                                            keyframe,
                                        },
                                    })
                                    .is_err()
                                {
                                    abort.store(true, std::sync::atomic::Ordering::Release);
                                    break;
                                }
                            } else {
                                let (fused_rgb, diffusion_detail) = match vsr_stage1
                                    .prepare_stage1_input(&rgb, source_width, source_height)
                                {
                                    Ok(pair) => pair,
                                    Err(e) => {
                                        prepare_err = Some(e);
                                        abort.store(true, std::sync::atomic::Ordering::Release);
                                        break;
                                    }
                                };
                                let mut guard = work_queue.lock().unwrap();
                                guard.0.push_back(SrTask {
                                    seq,
                                    rgb: fused_rgb,
                                    sw: source_width,
                                    sh: source_height,
                                    pts_us,
                                    keyframe,
                                    keep_sd: temporal_span.is_some(),
                                    diffusion_detail,
                                });
                                not_empty.notify_one();
                            }
                        }
                        frame_index += 1;
                        pictures_written += 1;
                        progress_bytes = bytes;
                    }
                    StreamItem::Audio { data, bytes } => {
                        if done_tx
                            .send(CompletedItem::Audio {
                                seq: frame_index,
                                data,
                            })
                            .is_err()
                        {
                            abort.store(true, std::sync::atomic::Ordering::Release);
                            break;
                        }
                        progress_bytes = bytes;
                    }
                }
                if let Err(e) = request.progress(progress_bytes as f32 / total as f32) {
                    prepare_err = Some(e);
                    abort.store(true, std::sync::atomic::Ordering::Release);
                    break;
                }
            }
            {
                let mut guard = work_queue.lock().unwrap();
                guard.1 = true;
                not_empty.notify_all();
            }
            in_flight_cv.notify_all();
            for handle in worker_handles {
                let _ = handle.join();
            }
            drop(done_tx);
            let enc_result = encoder_handle
                .join()
                .map_err(|_| "The H.264 encoder thread stopped unexpectedly".to_string())?;
            if let Some(err) = prepare_err {
                return Err(err);
            }
            enc_result
        });
        pipeline_result?;
    } else if state.neural.is_some() {
        // Overlap neural NPU super-resolution on the calling thread (which owns
        // the thread-local QNN HTP session) with 10-core parallel CABAC H.264
        // encoding and MP4 muxing on a dedicated scoped thread via a bounded
        // 2-frame channel. At 1080p and 4K, H.264 encoding hides completely
        // behind the NPU frame window.
        enum PreparedItem {
            Video {
                y: Vec<u8>,
                u: Vec<u8>,
                v: Vec<u8>,
                pts_us: u64,
                keyframe: bool,
            },
            Audio {
                data: Vec<u8>,
            },
        }
        let (enc_tx, enc_rx) = std::sync::mpsc::sync_channel::<PreparedItem>(2);
        let pipeline_result: R<()> = std::thread::scope(|scope| {
            let enc_ref = &mut encoder;
            let writer_ref = &mut writer;
            let mp2_ref = &mut mp2_transcode;
            let audio_file_ref = &mut audio_file;
            let audio_pending_ref = &mut audio_pending;
            let topo_ref = &topology;
            let encoder_handle = scope.spawn(move || -> R<()> {
                while let Ok(item) = enc_rx.recv() {
                    match item {
                        PreparedItem::Video {
                            y,
                            u,
                            v,
                            pts_us,
                            keyframe,
                        } => {
                            let (sample, _receipt) =
                                enc_ref.encode_yuv420p(topo_ref, &y, &u, &v, pts_us, keyframe);
                            writer_ref.write_video_sample(&sample.avcc_sample, sample.keyframe)?;
                        }
                        PreparedItem::Audio { data } => {
                            let Some(track) = audio_track else {
                                continue;
                            };
                            audio_pending_ref.extend_from_slice(&data);
                            if let Some((mp2_dec, aac_stream, out_rate, out_ch, pcm_buf)) =
                                mp2_ref.as_mut()
                            {
                                let split = mp2::split_syncframes(audio_pending_ref);
                                for frame in &split.frames {
                                    if let Some(file) = audio_file_ref.as_mut() {
                                        use std::io::Write;
                                        file.write_all(frame).map_err(|e| {
                                            format!("Cannot write the sound track: {e}")
                                        })?;
                                    }
                                    pcm_buf.clear();
                                    let info = mp2_dec.decode_frame(frame, pcm_buf)?;
                                    let in_ch = usize::from(info.channels).max(1);
                                    let mut pcm_i16 =
                                        Vec::with_capacity((pcm_buf.len() / in_ch) * *out_ch);
                                    for sample_frame in pcm_buf.chunks_exact(in_ch) {
                                        if in_ch == *out_ch {
                                            for &s in sample_frame {
                                                pcm_i16.push(
                                                    (s.clamp(-1.0, 1.0) * 32767.0).round() as i16,
                                                );
                                            }
                                        } else if in_ch == 1 && *out_ch == 2 {
                                            let v = (sample_frame[0].clamp(-1.0, 1.0) * 32767.0)
                                                .round()
                                                as i16;
                                            pcm_i16.push(v);
                                            pcm_i16.push(v);
                                        } else {
                                            let avg = sample_frame.iter().copied().sum::<f32>()
                                                / in_ch as f32;
                                            pcm_i16.push(
                                                (avg.clamp(-1.0, 1.0) * 32767.0).round() as i16,
                                            );
                                        }
                                    }
                                    if info.sample_rate != *out_rate {
                                        pcm_i16 = aac::resample_pcm_i16(
                                            &pcm_i16,
                                            *out_ch,
                                            info.sample_rate,
                                            *out_rate,
                                        );
                                    }
                                    for encoded in aac_stream.push(&pcm_i16) {
                                        writer_ref.set_audio_frame_samples(
                                            track,
                                            encoded.samples_per_channel,
                                        );
                                        writer_ref.write_audio_sample(track, &encoded.data)?;
                                    }
                                }
                                if split.consumed > 0 {
                                    audio_pending_ref.drain(..split.consumed);
                                }
                            } else {
                                let split = ac3::split_syncframes(audio_pending_ref);
                                for frame in &split.frames {
                                    writer_ref.set_audio_frame_samples(track, 1536);
                                    writer_ref.write_audio_sample(track, frame)?;
                                    if let Some(file) = audio_file_ref.as_mut() {
                                        use std::io::Write;
                                        file.write_all(frame).map_err(|e| {
                                            format!("Cannot write the sound track: {e}")
                                        })?;
                                    }
                                }
                                if split.consumed > 0 {
                                    audio_pending_ref.drain(..split.consumed);
                                }
                            }
                        }
                    }
                }
                Ok(())
            });

            let mut prepare_err: Option<String> = None;
            while let Ok(item) = source_rx.recv() {
                let progress_bytes;
                match item {
                    StreamItem::Error(message) => {
                        prepare_err = Some(message);
                        break;
                    }
                    StreamItem::Video {
                        y: luma,
                        cb,
                        cr,
                        width: source_width,
                        height: source_height,
                        fields,
                        bytes,
                    } => {
                        frame_fields.push(fields);
                        match prepare(
                            &luma,
                            &cb,
                            &cr,
                            source_width,
                            source_height,
                            scaled_width as usize,
                            scaled_height as usize,
                            pad,
                            &topology,
                            &request.cleanup,
                            request.resampler,
                            &mut state,
                        ) {
                            Ok(_) => {}
                            Err(e) => {
                                prepare_err = Some(e);
                                break;
                            }
                        }
                        let y = std::mem::take(&mut state.out_y);
                        let u = std::mem::take(&mut state.out_u);
                        let v = std::mem::take(&mut state.out_v);
                        let keyframe = frame_index % 48 == 0;
                        let pts_us = (frame_index * 1_000_000 * u64::from(rate_den))
                            / u64::from(rate_num.max(1));
                        if enc_tx
                            .send(PreparedItem::Video {
                                y,
                                u,
                                v,
                                pts_us,
                                keyframe,
                            })
                            .is_err()
                        {
                            break;
                        }
                        frame_index += 1;
                        pictures_written += 1;
                        progress_bytes = bytes;
                    }
                    StreamItem::Audio { data, bytes } => {
                        if enc_tx.send(PreparedItem::Audio { data }).is_err() {
                            break;
                        }
                        progress_bytes = bytes;
                    }
                }
                if let Err(e) = request.progress(progress_bytes as f32 / total as f32) {
                    prepare_err = Some(e);
                    break;
                }
            }
            drop(enc_tx);
            let enc_result = encoder_handle
                .join()
                .map_err(|_| "The H.264 encoder thread stopped unexpectedly".to_string())?;
            if let Some(err) = prepare_err {
                return Err(err);
            }
            enc_result
        });
        pipeline_result?;
    } else {
        'source: loop {
            let item = match source_rx.recv() {
                Ok(item) => item,
                Err(_) => break 'source,
            };
            let progress_bytes;
            match item {
                StreamItem::Error(message) => return Err(message),
                StreamItem::Video {
                    y: luma,
                    cb,
                    cr,
                    width: source_width,
                    height: source_height,
                    fields,
                    bytes,
                } => {
                    frame_fields.push(fields);
                    let (y, u, v) = prepare(
                        &luma,
                        &cb,
                        &cr,
                        source_width,
                        source_height,
                        scaled_width as usize,
                        scaled_height as usize,
                        pad,
                        &topology,
                        &request.cleanup,
                        request.resampler,
                        &mut state,
                    )?;
                    let keyframe = frame_index % 48 == 0;
                    let pts_us = (frame_index * 1_000_000 * u64::from(rate_den))
                        / u64::from(rate_num.max(1));
                    let (sample, _receipt) =
                        encoder.encode_yuv420p(&topology, y, u, v, pts_us, keyframe);
                    writer.write_video_sample(&sample.avcc_sample, sample.keyframe)?;
                    frame_index += 1;
                    pictures_written += 1;
                    progress_bytes = bytes;
                }
                StreamItem::Audio { data, bytes } => {
                    let Some(track) = audio_track else {
                        continue;
                    };
                    audio_pending.extend_from_slice(&data);
                    progress_bytes = bytes;
                    if let Some((mp2_dec, aac_stream, out_rate, out_ch, pcm_buf)) =
                        mp2_transcode.as_mut()
                    {
                        let split = mp2::split_syncframes(&audio_pending);
                        for frame in &split.frames {
                            if let Some(file) = audio_file.as_mut() {
                                use std::io::Write;
                                file.write_all(frame)
                                    .map_err(|e| format!("Cannot write the sound track: {e}"))?;
                            }
                            pcm_buf.clear();
                            let info = mp2_dec.decode_frame(frame, pcm_buf)?;
                            let in_ch = usize::from(info.channels).max(1);
                            let mut pcm_i16 =
                                Vec::with_capacity((pcm_buf.len() / in_ch) * *out_ch);
                            for sample_frame in pcm_buf.chunks_exact(in_ch) {
                                if in_ch == *out_ch {
                                    for &s in sample_frame {
                                        pcm_i16.push(
                                            (s.clamp(-1.0, 1.0) * 32767.0).round() as i16,
                                        );
                                    }
                                } else if in_ch == 1 && *out_ch == 2 {
                                    let v = (sample_frame[0].clamp(-1.0, 1.0) * 32767.0).round()
                                        as i16;
                                    pcm_i16.push(v);
                                    pcm_i16.push(v);
                                } else {
                                    let avg = sample_frame.iter().copied().sum::<f32>()
                                        / in_ch as f32;
                                    pcm_i16.push(
                                        (avg.clamp(-1.0, 1.0) * 32767.0).round() as i16,
                                    );
                                }
                            }
                            if info.sample_rate != *out_rate {
                                pcm_i16 = aac::resample_pcm_i16(
                                    &pcm_i16,
                                    *out_ch,
                                    info.sample_rate,
                                    *out_rate,
                                );
                            }
                            for encoded in aac_stream.push(&pcm_i16) {
                                writer.set_audio_frame_samples(track, encoded.samples_per_channel);
                                writer.write_audio_sample(track, &encoded.data)?;
                            }
                        }
                        if split.consumed > 0 {
                            audio_pending.drain(..split.consumed);
                        }
                    } else {
                        let split = ac3::split_syncframes(&audio_pending);
                        for frame in &split.frames {
                            writer.set_audio_frame_samples(track, 1536);
                            writer.write_audio_sample(track, frame)?;
                            if let Some(file) = audio_file.as_mut() {
                                use std::io::Write;
                                file.write_all(frame)
                                    .map_err(|e| format!("Cannot write the sound track: {e}"))?;
                            }
                        }
                        if split.consumed > 0 {
                            audio_pending.drain(..split.consumed);
                        }
                    }
                }
            }
            request.progress(progress_bytes as f32 / total as f32)?;
        }
    }

    if producer.join().is_err() {

        return Err("The decode thread stopped unexpectedly".into());

    }



    if let (Some(track), Some((mp2_dec, aac_stream, out_rate, out_ch, pcm_buf))) =
        (audio_track, mp2_transcode.as_mut())
    {
        while let Some(pos) = (0..audio_pending.len().saturating_sub(3))
            .find(|&p| mp2::parse_frame_header(&audio_pending[p..]).is_some())
        {
            let Some(info_hdr) = mp2::parse_frame_header(&audio_pending[pos..]) else {
                break;
            };
            if pos + info_hdr.frame_bytes > audio_pending.len() {
                break;
            }
            let frame = &audio_pending[pos..pos + info_hdr.frame_bytes];
            if let Some(file) = audio_file.as_mut() {
                use std::io::Write;
                file.write_all(frame)
                    .map_err(|e| format!("Cannot write the sound track: {e}"))?;
            }
            pcm_buf.clear();
            if let Ok(info) = mp2_dec.decode_frame(frame, pcm_buf) {
                let in_ch = usize::from(info.channels).max(1);
                let mut pcm_i16 = Vec::with_capacity((pcm_buf.len() / in_ch) * *out_ch);
                for sample_frame in pcm_buf.chunks_exact(in_ch) {
                    if in_ch == *out_ch {
                        for &s in sample_frame {
                            pcm_i16.push((s.clamp(-1.0, 1.0) * 32767.0).round() as i16);
                        }
                    } else if in_ch == 1 && *out_ch == 2 {
                        let v = (sample_frame[0].clamp(-1.0, 1.0) * 32767.0).round() as i16;
                        pcm_i16.push(v);
                        pcm_i16.push(v);
                    } else {
                        let avg = sample_frame.iter().copied().sum::<f32>() / in_ch as f32;
                        pcm_i16.push((avg.clamp(-1.0, 1.0) * 32767.0).round() as i16);
                    }
                }
                if info.sample_rate != *out_rate {
                    pcm_i16 =
                        aac::resample_pcm_i16(&pcm_i16, *out_ch, info.sample_rate, *out_rate);
                }
                for encoded in aac_stream.push(&pcm_i16) {
                    writer.set_audio_frame_samples(track, encoded.samples_per_channel);
                    writer.write_audio_sample(track, &encoded.data)?;
                }
            }
            audio_pending.drain(..pos + info_hdr.frame_bytes);
        }
        for encoded in aac_stream.finish() {
            writer.set_audio_frame_samples(track, encoded.samples_per_channel);
            writer.write_audio_sample(track, &encoded.data)?;
        }
    }

    if pictures_written == 0 {
        return Err("No pictures could be decoded from the source".into());
    }
    let _ = apply_mixed_ntsc_field_clock(&mut writer, rate_num, rate_den, &frame_fields)?;
    writer.finish()?;
    request.progress(1.0)?;
    let audio_label = if audio_info.has_ac3 {
        "H.264 / AC-3"
    } else if audio_info.has_mp2 {
        "H.264 / AAC"
    } else {
        "H.264"
    };
    Ok(format!(
        "{width} × {height}   ·   {audio_label}   ·   {} pictures",
        pictures_written
    ))
}

/// Encode a bare MPEG-2 video elementary stream.
fn encode_mpeg2_elementary(request: &mut EncodeRequest) -> R<String> {
    let info = source::probe(request.source)?;
    let (rate_num, rate_den) = {
        let (n, d) = request.frame_rate.unwrap_or(info.fps);
        let n = if n == 0 { 25 } else { n };
        let d = if d == 0 { 1 } else { d };
        let rate = n as f64 / d as f64;
        if rate < 1.0 || rate > 240.0 {
            (25, 1)
        } else {
            (n, d)
        }
    };
    let fps = frame_rate((rate_num, rate_den));
    let (scaled_width, scaled_height) = output_size_with_par(request, info.size, info.par)?;
    let ((width, height), pad) = padded_size(request, (scaled_width, scaled_height));
    let topology = active_topology(false);
    let mut enc_cfg = H264EncoderConfig::new(
        width as usize,
        height as usize,
        fps,
        request.bitrate_kbps,
    );
    crate::temporal_vsr::ProTuning::load_active().apply_to_h264(&mut enc_cfg);
    let mut encoder = RealH264Encoder::with_config(enc_cfg);
    let tags = metadata::playback_tags(&request.tags);
    let mut writer = Mp4Writer::create(
        request.output,
        width,
        height,
        fps,
        &tags,
        &request.chapters,
    )?;
    writer.set_picture_rate(rate_num, rate_den)?;
    writer.set_video_config(encoder.avcc_record());
    if request.height == 0 && request.target.is_none() && pad.is_none() && info.par != (1, 1) {
        writer.set_pixel_aspect(info.par.0, info.par.1);
    }

    let mut reader = Mpeg2Reader::new();
    let mut state = PictureState::new(request.detail, request.grain.clone(), request.neural.take())
        .with_reframe(request.reframe.take())
        .with_picture_hook(request.picture_hook.take());
    let mut pictures = Pictures::new(request.deinterlace);
    let mut frame_index = 0u64;
    let mut pictures_written = 0u64;
    let mut frame_fields: Vec<u8> = Vec::new();
    let mut file = std::fs::File::open(request.source).map_err(|e| format!("Cannot open the source: {e}"))?;
    let mut buffer = vec![0u8; 4 << 20];
    let total = file
        .metadata()
        .map(|m| m.len())
        .unwrap_or(0)
        .max(1);
    let mut read_total = 0u64;
    // The clean-up and the resampler are carried as values, so the draining
    // step below holds no borrow of the request and the progress of the read
    // can be reported while it runs.
    let cleanup = request.cleanup;
    let resampler = request.resampler;
    // The decoder holds a group of pictures back until it knows no more are
    // coming, so the pictures of the last group are only handed over after
    // the stream is closed. Draining is therefore a step of its own, taken
    // after every read and once more after the stream is closed, so the tail
    // of the source is delivered with the rest of it.
    let mut drain = |reader: &mut Mpeg2Reader, end: bool| -> R<()> {
        let mut ready: Vec<(Vec<u8>, Vec<u8>, Vec<u8>, usize, usize, u8)> = Vec::new();
        loop {
            let decoded = if end {
                reader.next_pictures_eof_tolerant(pictures_written > 0 || !ready.is_empty())?
            } else {
                reader.next_pictures()?
            };
            if decoded.is_empty() {
                break;
            }
            for picture in decoded {
                if let Some(out) = pictures.push(picture) {
                    ready.push(out);
                }
            }
        }
        if end {
            if let Some(out) = pictures.flush() {
                ready.push(out);
            }
        }
        for (luma, cb, cr, source_width, source_height, fields) in ready {
            frame_fields.push(fields);
            let (y, u, v) = prepare(
                &luma,
                &cb,
                &cr,
                source_width,
                source_height,
                scaled_width as usize,
                scaled_height as usize,
                pad,
                &topology,
                &cleanup,
                resampler,
                &mut state,
            )?;
            let keyframe = frame_index % 48 == 0;
            let pts_us = (frame_index * 1_000_000 * u64::from(rate_den)) / u64::from(rate_num.max(1));
            let (sample, _receipt) =
                encoder.encode_yuv420p(&topology, &y, &u, &v, pts_us, keyframe);
            writer.write_video_sample(&sample.avcc_sample, sample.keyframe)?;
            frame_index += 1;
            pictures_written += 1;
        }
        Ok(())
    };
    loop {
        use std::io::Read;
        let read = file
            .read(&mut buffer)
            .map_err(|e| format!("Cannot read the source: {e}"))?;
        if read == 0 {
            break;
        }
        reader.push(&buffer[..read]);
        read_total += read as u64;
        drain(&mut reader, false)?;
        request.progress(read_total as f32 / total as f32)?;
    }
    reader.finish();
    drain(&mut reader, true)?;
    if pictures_written == 0 {
        return Err("No pictures could be decoded from the source".into());
    }
    let _ = apply_mixed_ntsc_field_clock(&mut writer, rate_num, rate_den, &frame_fields)?;
    writer.finish()?;
    request.progress(1.0)?;
    Ok(format!(
        "{width} × {height}   ·   H.264   ·   {pictures_written} pictures"
    ))
}

/// Encode the pictures of a finished movie again.
///
/// The pictures are decoded with the owned decoder, cleaned up and encoded
/// again at the size the request names. The soundtrack is copied into the
/// finished file as it stands, so it stays bit exact.
fn encode_movie(
    request: &mut EncodeRequest,
    pool: Option<&crate::upscale_rust::ParallelNeuralPool>,
) -> R<String> {
    let tracks = mp4::read_tracks(request.source)?;
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or("The movie has no video track")?;
    if !matches!(video.codec.as_str(), "avc1" | "avc3" | "av01") {
        return Err("The movie does not hold H.264 or AV1 video".into());
    }
    // Every sound track is carried over, so a movie that holds more than one
    // language keeps all of them.
    let sounds: Vec<&mp4::Mp4Track> = tracks.iter().filter(|t| t.is_audio()).collect();
    for track in &sounds {
        if track.codec == "mp4a" {
            aac_lc::validate_aac_lc_config(track.aac_config())?;
        }
    }
    let fps = frame_rate((
        video.timescale.max(1),
        video.sample_delta.max(1),
    ));
    let (scaled_width, scaled_height) = output_size_with_par(
        request,
        (video.width, video.height),
        video.pixel_aspect.unwrap_or((1, 1)),
    )?;
    let ((width, height), pad) = padded_size(request, (scaled_width, scaled_height));
    let topology = active_topology(false);
    let mut enc_cfg = H264EncoderConfig::new(
        width as usize,
        height as usize,
        fps,
        request.bitrate_kbps,
    );
    crate::temporal_vsr::ProTuning::load_active().apply_to_h264(&mut enc_cfg);
    let mut encoder = RealH264Encoder::with_config(enc_cfg);
    let tags = metadata::playback_tags(&request.tags);
    let src_chapters = if request.chapters.is_empty() {
        mp4::read_chapters(request.source).unwrap_or_default()
    } else {
        request.chapters.clone()
    };
    let mut writer = Mp4Writer::create(
        request.output,
        width,
        height,
        fps,
        &tags,
        &src_chapters,
    )?;
    writer.set_picture_rate(video.timescale, video.sample_delta)?;
    writer.set_video_config(encoder.avcc_record());
    if request.height == 0 && request.target.is_none() && pad.is_none() {
        if let Some((h_spacing, v_spacing)) = video.pixel_aspect {
            writer.set_pixel_aspect(h_spacing, v_spacing);
        }
    }
    let mut mp2_aac_encoders: Vec<Option<aac::AacEncoder>> = Vec::new();
    let mut audio_tracks: Vec<usize> = Vec::new();
    for track in &sounds {
        let mut mp2_aac_encoder: Option<aac::AacEncoder> = None;
        let spec = if track.is_ac3 {
            AudioTrackSpec::ac3(
                "Stereo",
                track.language,
                track.sample_rate.max(1),
                track.channels.max(1),
            )
        } else if matches!(track.codec.as_str(), ".mp2" | ".mp3") {
            let out_ch = if track.channels == 1 { 1 } else { 2 };
            let out_rate = if matches!(
                track.sample_rate,
                32_000 | 44_100 | 48_000 | 64_000 | 88_200 | 96_000
            ) {
                track.sample_rate
            } else {
                48_000
            };
            let enc = aac::AacEncoder::new(out_rate, out_ch, 192);
            let asc = enc.audio_specific_config();
            mp2_aac_encoder = Some(enc);
            AudioTrackSpec::aac("Stereo", track.language, out_rate, out_ch, asc)
        } else {
            AudioTrackSpec::aac(
                "Stereo",
                track.language,
                track.sample_rate.max(1),
                track.channels.max(1),
                track.audio_specific_config,
            )
        };
        mp2_aac_encoders.push(mp2_aac_encoder);
        audio_tracks.push(writer.add_audio(spec));
    }
    let mut file = std::fs::File::open(request.source)
        .map_err(|e| format!("Cannot read the movie: {e}"))?;
    let mut pool_temporal = pool.map(|p| p.new_temporal());
    let mut pool_vsr = pool.map(|p| p.open_vsr_session(false));
    let mut pool_fn = |rgb: &[u8], sw: usize, sh: usize, tw: usize, th: usize| -> R<Vec<u8>> {
        let p = pool.ok_or_else(|| "Neural pool unavailable".to_string())?;
        let t = pool_temporal
            .as_mut()
            .ok_or_else(|| "Temporal state unavailable".to_string())?;
        let v = pool_vsr
            .as_mut()
            .ok_or_else(|| "VSR session unavailable".to_string())?;
        p.upscale_frame_ordered(rgb, sw, sh, tw, th, t, v)
    };
    let explicit_neural = request.neural.take();
    let neural_cb: Option<&mut dyn FnMut(&[u8], usize, usize, usize, usize) -> R<Vec<u8>>> =
        if let Some(cb) = explicit_neural {
            Some(cb)
        } else if pool.is_some() {
            Some(&mut pool_fn)
        } else {
            None
        };
    let mut state = PictureState::new(request.detail, request.grain.clone(), neural_cb)
        .with_reframe(request.reframe.take())
        .with_picture_hook(request.picture_hook.take());
    let total = video.sizes.len().max(1) as f32;
    let mut pictures_written = 0u64;
    let cleanup = request.cleanup;
    let resampler = request.resampler;
    analysis::stream_ordered_video_frames(&mut file, video, |index, frame| {
        let (y, u, v) = prepare(
            &frame.y,
            &frame.u,
            &frame.v,
            frame.width,
            frame.height,
            scaled_width as usize,
            scaled_height as usize,
            pad,
            &topology,
            &cleanup,
            resampler,
            &mut state,
        )?;
        let keyframe = index % 48 == 0;
        let pts_us = index as u64 * 1_000_000 / u64::from(fps.max(1));
        let (encoded, _receipt) =
            encoder.encode_yuv420p(&topology, &y, &u, &v, pts_us, keyframe);
        writer.write_video_sample(&encoded.avcc_sample, encoded.keyframe)?;
        pictures_written += 1;
        request.progress((index as f32 / total).min(1.0))?;
        Ok(true)
    })?;
    if pictures_written == 0 {
        return Err("No pictures could be decoded from the source".into());
    }
    for (position, track) in sounds.iter().enumerate() {
        let track = *track;
        let track_index = audio_tracks[position];
        if let Some(aac_enc) = mp2_aac_encoders[position].take() {
            let mut bytes = Vec::new();
            for index in 0..track.sizes.len() {
                bytes.extend(mp4::read_sample(&mut file, track, index)?);
            }
            let decoded = mp2::decode_pcm(&bytes)?;
            let out_ch = usize::from(aac_enc.channels).max(1);
            let mut pcm_i16 = Vec::with_capacity((decoded.samples.len() / decoded.channels.max(1)) * out_ch);
            for sample_frame in decoded.samples.chunks_exact(decoded.channels.max(1)) {
                if decoded.channels == out_ch {
                    for &s in sample_frame {
                        pcm_i16.push((s.clamp(-1.0, 1.0) * 32767.0).round() as i16);
                    }
                } else if decoded.channels == 1 && out_ch == 2 {
                    let v = (sample_frame[0].clamp(-1.0, 1.0) * 32767.0).round() as i16;
                    pcm_i16.push(v);
                    pcm_i16.push(v);
                } else {
                    let avg = sample_frame.iter().copied().sum::<f32>() / decoded.channels as f32;
                    pcm_i16.push((avg.clamp(-1.0, 1.0) * 32767.0).round() as i16);
                }
            }
            if decoded.sample_rate != aac_enc.sample_rate {
                pcm_i16 = aac::resample_pcm_i16(
                    &pcm_i16,
                    out_ch,
                    decoded.sample_rate,
                    aac_enc.sample_rate,
                );
            }
            let frame_len = 1024 * out_ch;
            if pcm_i16.len() % frame_len != 0 {
                pcm_i16.resize(pcm_i16.len().div_ceil(frame_len) * frame_len, 0);
            }
            for sample in aac_enc.encode_pcm(&pcm_i16, 0) {
                writer.set_audio_frame_samples(track_index, sample.samples_per_channel);
                writer.write_audio_sample(track_index, &sample.data)?;
            }
        } else {
            let samples_per_frame = if track.is_ac3 {
                1536
            } else {
                track.sample_delta.max(1)
            };
            for index in 0..track.sizes.len() {
                let sample = mp4::read_sample(&mut file, track, index)?;
                writer.set_audio_frame_samples(track_index, samples_per_frame);
                writer.write_audio_sample(track_index, &sample)?;
            }
        }
    }
    writer.finish()?;
    request.progress(1.0)?;
    Ok(format!(
        "{width} × {height}   ·   H.264   ·   {pictures_written} pictures"
    ))
}

/// Transcode/upscale a Matroska (`.mkv`) file (H.264 or MPEG-2 video + AC-3/AAC/MP2 audio
/// + optional Blu-ray PGS subtitles) through cleanup, `ParallelNeuralPool`, and H.264 encoding.
fn encode_matroska(
    request: &mut EncodeRequest,
    pool: Option<&crate::upscale_rust::ParallelNeuralPool>,
) -> R<String> {
    let source_path = request.source.to_path_buf();
    encode_matroska_from(&source_path, request, pool)
}

fn encode_matroska_from(
    source_path: &Path,
    request: &mut EncodeRequest,
    pool: Option<&crate::upscale_rust::ParallelNeuralPool>,
) -> R<String> {
    let demuxed = mkv::read_mkv_media(source_path)?;
    let video = demuxed
        .tracks
        .iter()
        .find(|t| t.track_type == 1)
        .ok_or("Matroska source has no video track")?;
    let is_h264 = video.codec_id.starts_with("V_MPEG4/ISO/AVC");
    let is_mpeg2 = video.codec_id.starts_with("V_MPEG2");
    if !is_h264 && !is_mpeg2 {
        return Err(format!(
            "Matroska video codec {} cannot be re-encoded in process; use lossless MKV preservation",
            video.codec_id
        ));
    }
    let fps = if video.default_duration_ns > 0 {
        ((1_000_000_000u64 + video.default_duration_ns / 2) / video.default_duration_ns)
            .clamp(1, 120) as u32
    } else {
        24
    };
    let (scaled_width, scaled_height) = output_size_with_par(
        request,
        (video.width.max(16), video.height.max(16)),
        video.pixel_aspect.unwrap_or((1, 1)),
    )?;
    let ((width, height), pad) = padded_size(request, (scaled_width, scaled_height));
    let topology = active_topology(false);
    let mut enc_cfg = H264EncoderConfig::new(
        width as usize,
        height as usize,
        fps,
        request.bitrate_kbps,
    );
    crate::temporal_vsr::ProTuning::load_active().apply_to_h264(&mut enc_cfg);
    let mut encoder = RealH264Encoder::with_config(enc_cfg);
    let tags = metadata::playback_tags(&request.tags);
    let chapters = if request.chapters.is_empty() {
        &demuxed.chapters
    } else {
        &request.chapters
    };
    let mut writer = Mp4Writer::create(
        request.output,
        width,
        height,
        fps,
        &tags,
        chapters,
    )?;
    writer.set_video_config(encoder.avcc_record());
    if request.height == 0 && request.target.is_none() && pad.is_none() {
        if let Some((h_spacing, v_spacing)) = video.pixel_aspect {
            writer.set_pixel_aspect(h_spacing, v_spacing);
        }
    }

    // Preserve AC-3 and AAC audio tracks directly; transcode MP2 audio to AAC-LC.
    let mut audio_map: std::collections::BTreeMap<u64, (usize, String)> =
        std::collections::BTreeMap::new();
    let mut mp2_buffers: std::collections::BTreeMap<u64, (usize, u32, u16, Vec<u8>)> =
        std::collections::BTreeMap::new();
    for tr in demuxed.tracks.iter().filter(|t| t.track_type == 2) {
        if tr.codec_id == "A_AC3" {
            let idx = writer.add_audio(AudioTrackSpec::ac3(
                if tr.name.is_empty() { "Dolby Digital" } else { &tr.name },
                tr.language,
                tr.sample_rate.max(1),
                tr.channels.max(1),
            ));
            audio_map.insert(tr.track_number, (idx, "ac3".into()));
        } else if tr.codec_id.starts_with("A_AAC") {
            let asc = if tr.codec_private.len() >= 2 {
                [tr.codec_private[0], tr.codec_private[1]]
            } else {
                [0x11, 0x90]
            };
            let idx = writer.add_audio(AudioTrackSpec::aac(
                if tr.name.is_empty() { "AAC" } else { &tr.name },
                tr.language,
                tr.sample_rate.max(1),
                tr.channels.max(1),
                asc,
            ));
            audio_map.insert(tr.track_number, (idx, "aac".into()));
        } else if tr.codec_id == "A_MPEG/L2" || tr.codec_id == "A_MPEG/L1" {
            let out_ch = if tr.channels == 1 { 1 } else { 2 };
            let out_rate = if matches!(tr.sample_rate, 32_000 | 44_100 | 48_000) {
                tr.sample_rate
            } else {
                48_000
            };
            let enc = aac::AacEncoder::new(out_rate, out_ch, 192);
            let idx = writer.add_audio(AudioTrackSpec::aac(
                if tr.name.is_empty() { "Stereo" } else { &tr.name },
                tr.language,
                out_rate,
                out_ch,
                enc.audio_specific_config(),
            ));
            mp2_buffers.insert(tr.track_number, (idx, out_rate, out_ch, Vec::new()));
        }
    }

    let mut pgs_tracks: std::collections::BTreeMap<u64, Vec<crate::pgs_subtitles::PgsDisplaySet>> =
        std::collections::BTreeMap::new();
    for tr in demuxed
        .tracks
        .iter()
        .filter(|t| t.track_type == 17 && t.codec_id == "S_HDMV/PGS")
    {
        pgs_tracks.insert(tr.track_number, Vec::new());
    }

    let mut pool_temporal = pool.map(|p| p.new_temporal());
    let mut pool_vsr = pool.map(|p| p.open_vsr_session(false));
    let mut pool_fn = |rgb: &[u8], sw: usize, sh: usize, tw: usize, th: usize| -> R<Vec<u8>> {
        let p = pool.ok_or_else(|| "Neural pool unavailable".to_string())?;
        let t = pool_temporal
            .as_mut()
            .ok_or_else(|| "Temporal state unavailable".to_string())?;
        let v = pool_vsr
            .as_mut()
            .ok_or_else(|| "VSR session unavailable".to_string())?;
        p.upscale_frame_ordered(rgb, sw, sh, tw, th, t, v)
    };
    let explicit_neural = request.neural.take();
    let neural_cb: Option<&mut dyn FnMut(&[u8], usize, usize, usize, usize) -> R<Vec<u8>>> =
        if let Some(cb) = explicit_neural {
            Some(cb)
        } else if pool.is_some() {
            Some(&mut pool_fn)
        } else {
            None
        };
    let mut state = PictureState::new(request.detail, request.grain.clone(), neural_cb)
        .with_reframe(request.reframe.take())
        .with_picture_hook(request.picture_hook.take());
    let cleanup = request.cleanup;
    let resampler = request.resampler;

    let mut h264_dec = if is_h264 {
        Some(h264::BaselineH264Decoder::from_avcc(&video.codec_private)?)
    } else {
        None
    };
    let mut mpeg2_stream = Vec::new();
    let total_blocks = demuxed.blocks.len().max(1);
    let mut pictures_written = 0u64;

    for (bi, blk) in demuxed.blocks.into_iter().enumerate() {
        if blk.track_number == video.track_number {
            if let Some(dec) = h264_dec.as_mut() {
                let frame = dec.decode_avcc_sample(&blk.data)?;
                let (y, u, v) = prepare(
                    &frame.y,
                    &frame.u,
                    &frame.v,
                    frame.width,
                    frame.height,
                    scaled_width as usize,
                    scaled_height as usize,
                    pad,
                    &topology,
                    &cleanup,
                    resampler,
                    &mut state,
                )?;
                let keyframe = pictures_written % 48 == 0;
                let pts_us = pictures_written * 1_000_000 / u64::from(fps.max(1));
                let (encoded, _) =
                    encoder.encode_yuv420p(&topology, &y, &u, &v, pts_us, keyframe);
                writer.write_video_sample(&encoded.avcc_sample, encoded.keyframe)?;
                pictures_written += 1;
            } else {
                mpeg2_stream.extend_from_slice(&blk.data);
            }
        } else if let Some((aidx, kind)) = audio_map.get(&blk.track_number) {
            if kind == "ac3" {
                let split = ac3::split_syncframes(&blk.data);
                if split.frames.is_empty() {
                    writer.set_audio_frame_samples(*aidx, 1536);
                    writer.write_audio_sample(*aidx, &blk.data)?;
                } else {
                    for f in &split.frames {
                        writer.set_audio_frame_samples(*aidx, 1536);
                        writer.write_audio_sample(*aidx, f)?;
                    }
                }
            } else {
                writer.set_audio_frame_samples(*aidx, 1024);
                writer.write_audio_sample(*aidx, &blk.data)?;
            }
        } else if let Some((_, _, _, buf)) = mp2_buffers.get_mut(&blk.track_number) {
            buf.extend_from_slice(&blk.data);
        } else if let Some(sets) = pgs_tracks.get_mut(&blk.track_number) {
            sets.push(crate::pgs_subtitles::PgsDisplaySet {
                pts_ms: blk.pts_ms,
                raw_segments: blk.data,
            });
        }
        if bi % 32 == 0 {
            request.progress((bi as f32 / total_blocks as f32) * 0.95)?;
        }
    }

    if is_mpeg2 && !mpeg2_stream.is_empty() {
        let mut reader = Mpeg2Reader::new();
        let mut pictures = Pictures::new(request.deinterlace);
        reader.push(&mpeg2_stream);
        reader.finish();
        let mut ready: Vec<(Vec<u8>, Vec<u8>, Vec<u8>, usize, usize, u8)> = Vec::new();
        loop {
            let decoded = reader.next_pictures_eof_tolerant(true)?;
            if decoded.is_empty() {
                break;
            }
            for picture in decoded {
                if let Some(out) = pictures.push(picture) {
                    ready.push(out);
                }
            }
        }
        if let Some(out) = pictures.flush() {
            ready.push(out);
        }
        let n = ready.len().max(1);
        for (i, (luma, cb, cr, sw, sh, _fields)) in ready.into_iter().enumerate() {
            let (y, u, v) = prepare(
                &luma,
                &cb,
                &cr,
                sw,
                sh,
                scaled_width as usize,
                scaled_height as usize,
                pad,
                &topology,
                &cleanup,
                resampler,
                &mut state,
            )?;
            let keyframe = pictures_written % 48 == 0;
            let pts_us = pictures_written * 1_000_000 / u64::from(fps.max(1));
            let (encoded, _) = encoder.encode_yuv420p(&topology, &y, &u, &v, pts_us, keyframe);
            writer.write_video_sample(&encoded.avcc_sample, encoded.keyframe)?;
            pictures_written += 1;
            if i % 8 == 0 {
                request.progress(i as f32 / n as f32)?;
            }
        }
    }

    // Flush transcoded MP2 -> AAC tracks.
    for (_tnum, (aidx, out_rate, out_ch, bytes)) in mp2_buffers {
        if bytes.is_empty() {
            continue;
        }
        if let Ok(decoded) = mp2::decode_pcm(&bytes) {
            let ch = usize::from(out_ch).max(1);
            let mut pcm_i16 = Vec::with_capacity((decoded.samples.len() / decoded.channels.max(1)) * ch);
            for frame in decoded.samples.chunks_exact(decoded.channels.max(1)) {
                for c in 0..ch {
                    let s = frame[c.min(frame.len() - 1)];
                    pcm_i16.push((s.clamp(-1.0, 1.0) * 32767.0).round() as i16);
                }
            }
            if decoded.sample_rate != out_rate {
                pcm_i16 = aac::resample_pcm_i16(&pcm_i16, ch, decoded.sample_rate, out_rate);
            }
            let frame_len = 1024 * ch;
            if pcm_i16.len() % frame_len != 0 {
                pcm_i16.resize(pcm_i16.len().div_ceil(frame_len) * frame_len, 0);
            }
            let aac_enc = aac::AacEncoder::new(out_rate, out_ch, 192);
            for sample in aac_enc.encode_pcm(&pcm_i16, 0) {
                writer.set_audio_frame_samples(aidx, sample.samples_per_channel);
                writer.write_audio_sample(aidx, &sample.data)?;
            }
        }
    }

    // Carry any Blu-ray PGS subtitles into selectable MP4 VobSub tracks.
    for tr in demuxed
        .tracks
        .iter()
        .filter(|t| t.track_type == 17 && t.codec_id == "S_HDMV/PGS")
    {
        if let Some(sets) = pgs_tracks.get(&tr.track_number) {
            let sub = crate::pgs_subtitles::pgs_track_to_vobsub(
                if tr.name.is_empty() { "Blu-ray PGS".into() } else { tr.name.clone() },
                tr.language,
                false,
                sets,
            );
            if !sub.samples.is_empty() {
                let sidx = writer.add_subtitle(mp4::SubtitleTrackSpec {
                    name: sub.name,
                    language_iso639_2: sub.language,
                    width: sub.width,
                    height: sub.height,
                    palette_yuv: sub.palette_yuv,
                    enabled: sub.enabled,
                });
                for cue in &sub.samples {
                    writer.write_subtitle_sample(sidx, cue.pts_ms, cue.duration_ms, &cue.data)?;
                }
            }
        }
    }

    if pictures_written == 0 {
        return Err("No pictures could be decoded from the Matroska source".into());
    }
    writer.finish()?;
    request.progress(1.0)?;
    Ok(format!(
        "{width} × {height}   ·   H.264   ·   {pictures_written} pictures"
    ))
}

/// Transcode/upscale a Blu-ray `.m2ts` or broadcast `.ts` transport stream
/// through streaming MKV staging + `encode_matroska_from` (supporting H.264/MPEG-2,
/// AC-3/AAC/MP2, PGS subtitles, and `ParallelNeuralPool` AI upscaling).
fn encode_transport_stream(
    request: &mut EncodeRequest,
    pool: Option<&crate::upscale_rust::ParallelNeuralPool>,
) -> R<String> {
    let stage_mkv = request.output.with_extension("ts-stage.mkv");
    let info = source::probe(request.source)?;
    let title = request.tags.title.clone();
    let stage_res = mkv::remux_transport_to_mkv(
        request.source,
        &stage_mkv,
        &title,
        &profile::Colour::default(),
        info.size.0,
        info.size.1,
        info.fps,
        8,
        |f| request.progress(f * 0.15),
    );
    let res = match stage_res {
        Ok(_) => encode_matroska_from(&stage_mkv, request, pool),
        Err(e) => Err(e),
    };
    let _ = std::fs::remove_file(&stage_mkv);
    res
}

/// Copy an MP4 file into a new one with playback-only metadata.
///
/// The samples are carried across unchanged, so nothing is re-encoded and no
/// generation loss is added.
fn remux_mp4(request: &mut EncodeRequest) -> R<String> {
    let tracks = mp4::read_tracks(request.source)?;
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or_else(|| "The MP4 file has no video track".to_string())?;
    let audio = tracks.iter().find(|t| !t.is_video());
    if let Some(track) = audio {
        if track.codec == "mp4a" {
            aac_lc::validate_aac_lc_config(track.aac_config())?;
        }
    }
    let fps = if video.sample_delta == 0 {
        25
    } else {
        (video.timescale / video.sample_delta.max(1)).max(1)
    };
    let (width, height) = output_size_with_par(
        request,
        (video.width, video.height),
        video.pixel_aspect.unwrap_or((1, 1)),
    )?;
    let tags = metadata::playback_tags(&request.tags);
    let src_chapters = if request.chapters.is_empty() {
        mp4::read_chapters(request.source).unwrap_or_default()
    } else {
        request.chapters.clone()
    };
    let mut writer = Mp4Writer::create(
        request.output,
        width,
        height,
        fps,
        &tags,
        &src_chapters,
    )?;
    if video.timescale > 0 && video.sample_delta > 0 {
        writer.set_picture_rate(video.timescale, video.sample_delta)?;
    }
    if request.height == 0 && request.target.is_none() {
        if let Some((h_spacing, v_spacing)) = video.pixel_aspect {
            writer.set_pixel_aspect(h_spacing, v_spacing);
        }
    }
    match video.codec.as_str() {
        "av01" => writer.set_video_codec(*b"av01", *b"av1C", video.avcc_record.clone()),
        "hvc1" => writer.set_video_codec(*b"hvc1", *b"hvcC", video.avcc_record.clone()),
        "hev1" => writer.set_video_codec(*b"hev1", *b"hvcC", video.avcc_record.clone()),
        _ => writer.set_video_config(video.avcc_record.clone()),
    }
    let audio_track = audio.map(|track| {
        let spec = if track.is_ac3 {
            AudioTrackSpec::ac3(
                "English",
                *b"eng",
                track.sample_rate.max(1),
                track.channels.max(1),
            )
        } else {
            AudioTrackSpec::aac(
                "English",
                *b"eng",
                track.sample_rate.max(1),
                track.channels.max(1),
                track.audio_specific_config,
            )
        };
        writer.add_audio(spec)
    });

    let mut file = std::fs::File::open(request.source)
        .map_err(|e| format!("Cannot open the source: {e}"))?;
    let total = video.sizes.len().max(1) as u32;
    for index in 0..video.sizes.len() {
        let sample = mp4::read_sample(&mut file, video, index)?;
        let keyframe = video.sync_samples.is_empty()
            || video.sync_samples.contains(&((index + 1) as u32));
        writer.write_video_sample(&sample, keyframe)?;
        if index % 32 == 0 {
            request.progress(index as f32 / total as f32)?;
        }
    }
    if let (Some(track_index), Some(track)) = (audio_track, audio) {
        let spf = if track.is_ac3 {
            1536
        } else {
            track.sample_delta.max(1)
        };
        for sample_index in 0..track.sizes.len() {
            let sample = mp4::read_sample(&mut file, track, sample_index)?;
            writer.set_audio_frame_samples(track_index, spf);
            writer.write_audio_sample(track_index, &sample)?;
        }
    }
    writer.finish()?;
    request.progress(1.0)?;
    Ok(format!(
        "{width} × {height}   ·   copied   ·   {} video samples",
        video.sizes.len()
    ))
}

fn stream_preview_video_frames(
    file: &mut std::fs::File,
    video: &mp4::Mp4Track,
    start: usize,
    on_frame: impl FnMut(usize, h264::DecodedYuvFrame) -> R<bool>,
) -> R<()> {
    if matches!(video.codec.as_str(), "avc1" | "avc3") {
        analysis::stream_ordered_avc_frames_from(file, video, start, on_frame)
    } else {
        analysis::stream_ordered_video_frames(file, video, on_frame)
    }
}

include!("../src/media_pipeline/preview_stream.rs");

/// Read the video of a source into one elementary stream.
fn read_video(source: &Path) -> R<Vec<u8>> {
    let kind = source::detect(source)?;
    match kind {
        SourceKind::ProgramStream => {
            let mut demuxer = PsDemuxer::open(source)?;
            let mut video = Vec::new();
            while let Some(chunk) = demuxer.next_chunk()? {
                if chunk.kind == EsKind::Video {
                    video.extend_from_slice(&chunk.data);
                    if video.len() > 8 << 20 {
                        break;
                    }
                }
            }
            Ok(video)
        }
        SourceKind::Mpeg2Elementary => {
            use std::io::Read;
            let mut file = std::fs::File::open(source)
                .map_err(|e| format!("Cannot open the source: {e}"))?;
            let mut buffer = Vec::new();
            let mut block = vec![0u8; 4 << 20];
            loop {
                let read = file
                    .read(&mut block)
                    .map_err(|e| format!("Cannot read the source: {e}"))?;
                if read == 0 {
                    break;
                }
                buffer.extend_from_slice(&block[..read]);
                if buffer.len() > 8 << 20 {
                    break;
                }
            }
            Ok(buffer)
        }
        _ => Err("The source cannot be previewed".into()),
    }
}

/// The size a picture is scaled to inside a 640 by 360 frame.
fn fit(width: usize, height: usize) -> (usize, usize) {
    let scale = (640.0 / width as f64).min(360.0 / height as f64).min(1.0);
    let even = |x: f64| ((x * 0.5).round() as usize * 2).max(2);
    (even(width as f64 * scale), even(height as f64 * scale))
}

/// Convert a YUV420p picture to packed RGBA pixels.
fn to_rgba(y: &[u8], u: &[u8], v: &[u8], width: usize, height: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(width * height);
    for row in 0..height {
        let luma_row = &y[row * width..(row + 1) * width];
        let chroma_row = &u[(row / 2) * (width / 2)..(row / 2 + 1) * (width / 2)];
        let chroma_v_row = &v[(row / 2) * (width / 2)..(row / 2 + 1) * (width / 2)];
        for x in 0..width {
            let yy = i32::from(luma_row[x]) - 16;
            let uu = i32::from(chroma_row[x / 2]) - 128;
            let vv = i32::from(chroma_v_row[x / 2]) - 128;
            let c = 298 * yy;
            let r = ((c + 409 * vv + 128) >> 8).clamp(0, 255) as u32;
            let g = ((c - 100 * uu - 208 * vv + 128) >> 8).clamp(0, 255) as u32;
            let b = ((c + 516 * uu + 128) >> 8).clamp(0, 255) as u32;
            out.push(r | (g << 8) | (b << 16) | 0xFF00_0000);
        }
    }
    out
}

#[cfg(test)]
mod active_topology_tests {
    use super::*;
    use crate::memory_budget::{BudgetConfig, ResourceMode};

    #[test]
    fn active_topology_follows_standard_performance_and_yolo() {
        let _lock = crate::overrides::test_env_lock();
        let _budget_lock = crate::memory_budget::shared_budget_test_lock();
        let saved = crate::memory_budget::shared_config();
        struct Restore(BudgetConfig);
        impl Drop for Restore {
            fn drop(&mut self) {
                crate::memory_budget::apply_shared_config(self.0);
            }
        }
        let _restore = Restore(saved);

        crate::memory_budget::apply_shared_config(BudgetConfig::new(ResourceMode::Standard));
        let std_topo = active_topology(false);
        assert_eq!(std_topo.memory.policy, MemoryPolicy::Standard);
        assert_eq!(
            std_topo.memory.resident_ceiling_bytes,
            crate::memory_budget::shared_system_policy().system_ceiling()
        );

        crate::memory_budget::apply_shared_config(BudgetConfig::new(ResourceMode::Performance));
        let perf_topo = active_topology(false);
        assert_eq!(perf_topo.memory.policy, MemoryPolicy::Performance);
        let expected_perf = perf_topo
            .memory
            .total_system_bytes
            .saturating_sub(crate::memory_budget::DEFAULT_RESERVE_BYTES)
            .max(perf_topo.memory.total_system_bytes / 2);
        assert_eq!(perf_topo.memory.resident_ceiling_bytes, expected_perf);
        assert_eq!(
            perf_topo.memory.resident_ceiling_bytes,
            crate::memory_budget::shared_system_policy().system_ceiling()
        );
        assert!(perf_topo.memory.resident_ceiling_bytes > std_topo.memory.resident_ceiling_bytes);
        assert!(perf_topo.memory.resident_ceiling_bytes < perf_topo.memory.total_system_bytes);

        crate::memory_budget::apply_shared_config(BudgetConfig::new(ResourceMode::Yolo));
        let yolo_topo = active_topology(false);
        assert_eq!(yolo_topo.memory.policy, MemoryPolicy::Yolo);
        assert_eq!(yolo_topo.memory.resident_ceiling_bytes, u64::MAX);
    }
}
}
#[path = "../src/detail.rs"]
mod detail;
// Share the production memory-mode singleton with the streaming backend.
// Path-loading the file here creates a distinct ResourceMode type and policy.
use disc_library::memory_budget;
#[path = "../src/denoise_grain.rs"]
mod denoise_grain;
#[path = "../src/pgs_subtitles.rs"]
mod pgs_subtitles;
#[path = "../src/npu_scheduler.rs"]
mod npu_scheduler;
#[path = "../src/hw_encoder_tuning.rs"]
mod hw_encoder_tuning;
#[path = "../src/accel_kernels.rs"]
mod accel_kernels;
#[path = "../src/sr_engine.rs"]
mod sr_engine;
#[path = "../src/temporal_vsr.rs"]
mod temporal_vsr;
#[path = "../src/vsr_engine.rs"]
mod vsr_engine;
#[path = "../src/aacs.rs"]
mod aacs;
#[path = "../src/accelerator.rs"]
mod accelerator;
#[path = "../src/net.rs"]
mod net;
#[path = "../src/upscale_rust.rs"]
mod upscale_rust;
#[path = "../src/disc.rs"]
mod disc;
#[path = "../src/disc_optical/mod.rs"]
mod disc_optical;
// The Blu-ray structure reader, loaded through a shim copy of the source
// file: the copy names the reader's own test file with an explicit path,
// because a bare file-form declaration here would land on the crate-level
// test file instead, and that file needs a module closure this test does
// not carry.
#[path = "support/bdmv_shim.rs"]
mod bdmv_reader;
#[path = "../src/restoration.rs"]
mod restoration;
#[path = "../src/grain_dither.rs"]
mod grain_dither;
#[path = "../src/quality.rs"]
mod quality;
#[path = "../src/overrides.rs"]
mod overrides;
#[path = "../src/snapshot_png.rs"]
mod snapshot_png;
#[cfg(windows)]
#[path = "../src/media.rs"]
mod media;
#[cfg(target_os = "linux")]
#[path = "../src/linux_media.rs"]
mod media;
#[cfg(windows)]
#[path = "../src/win_platform.rs"]
mod native;
#[cfg(target_os = "linux")]
#[path = "../src/linux_platform.rs"]
mod native;
#[cfg(windows)]
#[path = "../src/capture.rs"]
mod capture;
#[allow(dead_code)]
#[path = "../src/comparison.rs"]
mod comparison;
#[allow(dead_code)]
#[path = "../src/post_save_verification.rs"]
mod post_save_verification;
#[path = "../src/capture_select.rs"]
mod capture_select;
#[path = "../src/mp4_mux.rs"]
mod mp4_mux;
#[path = "../src/streaming_backend/camera.rs"]
mod streaming_backend;
#[cfg(windows)]
use disc_library::replay_buffer;

#[cfg(windows)]
#[test]
fn legacy_hevc_intake_rejects_incomplete_parameter_sets() {
    let incomplete = [0, 0, 0, 1, 0x40, 1];
    assert!(legacy_footage::hevc::decode_annexb_timed(&incomplete).is_err());
    assert!(legacy_footage::hevc::decode_hvcc_samples(&[1, 1], &[]).is_err());
}

static LIVE_VCAM_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(windows)]
#[test]
fn recorder_frames_reach_the_streaming_camera_ring() {
    let _guard = LIVE_VCAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    streaming_outputs::reset_live_vcam_ring();
    let bgra = [11, 22, 33, 255].repeat(64 * 48);
    let receipt = streaming_backend::publish_live_recorder_vcam_frame(1, 64, 48, 25, 40, &bgra)
        .expect("recorder frame publishes through shared streaming camera ring");
    assert!(receipt.accepted);
    assert_eq!(receipt.frames_published, 1);
    assert_eq!(receipt.width, 64);
    assert_eq!(receipt.height, 48);
    assert_eq!(receipt.pts_ms, 40);
    streaming_outputs::reset_live_vcam_ring();
}

// The planner's full tree reaches the queue, playback and provider stack,
// which this standalone harness does not carry. The weights lookup the
// quality module needs is copied verbatim from the source file.
mod planner {
    use crate::disc::R;
    use std::{fs, path::PathBuf};

    include!("../src/audio_loudness.rs");

    #[cfg(windows)]
    pub fn classify(_prompt: &str) -> Result<serde_json::Value, String> {
        Err("planner unavailable in standalone e2e test".into())
    }

    pub(crate) fn optional_model_weights() -> Option<PathBuf> {
        dvd_model_weights().ok()
    }

    pub(crate) fn dvd_model_weights() -> R<PathBuf> {
        let mut extra = crate::overrides::ExtraSettings::default();
        if std::env::var_os("DISC_LIBRARY_DATA").is_none() {
            if let Ok(text) = fs::read_to_string(crate::overrides::default_data_dir().join("settings")) {
                extra.load_from_lines(text.lines().skip(16));
            }
        }
        let resolved = crate::overrides::resolve_node_weights(&extra);
        let bundled = std::env::current_exe().ok().and_then(|path| {
            let beside = path.with_file_name("general.safetensors");
            if beside.is_file() {
                return Some(beside);
            }
            let parent = path
                .parent()
                .and_then(|dir| dir.parent())
                .map(|dir| dir.join("general.safetensors"));
            if parent.as_ref().is_some_and(|p| p.is_file()) {
                return parent;
            }
            Some(beside)
        });
        let path = if matches!(resolved.source, crate::overrides::OverrideSource::Default) {
            bundled.unwrap_or_else(|| PathBuf::from(resolved.value))
        } else {
            PathBuf::from(resolved.value)
        };
        if !path.is_file() {
            return Err(format!("Built-in AI model weights are missing: {}", path.display()));
        }
        Ok(path)
    }
}

/// The one crate reference the capture tree consumes.
mod queue {
    pub fn home() -> std::path::PathBuf {
        std::env::var_os("DISC_LIBRARY_DATA")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::env::temp_dir().join("disc-library-sota-e2e-capture-data"))
    }

    #[cfg(windows)]
    pub struct Config {
        pub device: String,
    }

    #[cfg(windows)]
    impl Config {
        pub fn load() -> Self {
            let saved = std::fs::read_to_string(home().join("settings")).unwrap_or_default();
            let device = saved.lines().nth(12).filter(|value| !value.is_empty()).unwrap_or("cpu");
            Self { device: device.to_owned() }
        }
    }
}

#[cfg(windows)]
#[path = "../src/queue_device.rs"]
mod queue_device;

// The capture tree reports its per-frame cost through the performance
// monitor, which reads its levels from the settings registry through the
// engine_cli stub this harness carries.
#[path = "../src/capture_performance.rs"]
mod capture_performance;

pub use disc_library::{
    audio_track_splitter, interchange_atoms, layout_scaling, live_chapter_markers, media_organizer,
    monitor_picker, settings_registry, studio_compositor, tape_media, vhs_restore, web_page,
};
// The browser source resolves a redirect with the product's own URL rules,
// and a camera layer registers the capture device behind it. The capture
// studio sources are shared with the product, so the test build carries the
// same two modules the product carries.
pub use disc_library::stream_ingest;
#[cfg(windows)]
#[path = "../src/video_capture_device.rs"]
mod video_capture_device;
#[cfg(windows)]
pub use disc_library::{
    captions_engine, motion_graphics, playback_loops, streaming_outputs, transport_rist,
    transport_srt,
};

#[cfg(windows)]
#[path = "../src/captions_operation.rs"]
mod captions_operation;
#[cfg(windows)]
#[path = "../src/caption_burn_in.rs"]
mod caption_burn_in;
#[cfg(windows)]
#[path = "../src/private_data_redaction/live.rs"]
mod private_data_redaction;

#[cfg(windows)]
#[path = "../src/stream.rs"]
mod stream;
// The recording sink derives an extra speech-boost track from the primary
// audio, so the derivation ships with the container on every platform.
#[allow(dead_code)]
#[path = "../src/audio_mastering.rs"]
mod audio_mastering;
// The capture studio sources are shared with the product, and on Windows
// the shared studio module reaches the dereverberation operation and its
// media writer. The test build carries the same modules the product
// carries, so the shared sources resolve exactly as they do in the app.
// The dereverberation operation is carried by the readers module below,
// and the memory budget comes from the library so both sides share one
// ResourceMode type instead of a second path-loaded copy.
#[allow(dead_code)]
#[cfg(windows)]
#[path = "../src/audio_io.rs"]
mod audio_io;
#[allow(dead_code)]
#[cfg(windows)]
#[path = "../src/conversion_resources.rs"]
mod conversion_resources;
#[allow(dead_code)]
#[path = "../src/speech_boost.rs"]
mod speech_boost;

#[path = "../src/output_audit.rs"]
mod output_audit;
#[path = "../src/hevc_av1.rs"]
mod hevc_av1;
// The video track reaches the legacy HEVC syntax and decoder through the
// library's hevc_root, so this harness carries the same root.
#[path = "../src/legacy_footage"]
mod hevc_root {
    pub mod hevc;
}
#[path = "../src/crash_safe_mp4.rs"]
mod crash_safe_mp4;
#[path = "../src/container_recording.rs"]
mod container_recording;
#[path = "../src/recording_recovery_prompt.rs"]
mod recording_recovery_prompt;
use disc_library::recording_pause;

#[allow(dead_code)]
mod playback {
    use crate::disc::R;
    use serde_json::json;
    use std::{fs, path::Path};
    include!("../src/audio_route.rs");
}
#[allow(dead_code)]
#[path = "../src/dvd_reader.rs"]
mod dvd_reader;
#[allow(dead_code)]
#[path = "../src/css.rs"]
mod css;
// The legacy footage decoder uses explicit paths for its path-loaded children.
// The dereverberation operation is carried here too: a module declared with a
// file path resolves its children from that file's own directory, which would
// send the media child to src/media.rs, while a directory-path module with
// inline children keeps the product's stem-based child resolution, so the
// media child lands in src/dereverberation exactly as it does in the app.
#[path = "../src"]
mod readers {
    #[cfg(windows)]
    pub mod ad_breaks;
    #[cfg(windows)]
    pub mod dereverberation;
    #[allow(dead_code)]
    pub mod legacy_footage;
}
#[cfg(windows)]
use readers::{ad_breaks, dereverberation};
use readers::legacy_footage;
#[allow(dead_code)]
#[path = "../src/color_scopes.rs"]
mod color_scopes;
#[allow(dead_code)]
#[path = "../src/footage.rs"]
mod footage;
#[cfg(windows)]
#[path = "../src/subtitles_chapters.rs"]
mod subtitles_chapters;
#[cfg(windows)]
mod scene_qc {
    use crate::disc::R;

    fn chroma_area(width: u32, height: u32) -> usize {
        ((width + 1) as usize / 2) * ((height + 1) as usize / 2)
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Picture {
        pub width: u32,
        pub height: u32,
        pub luma: Vec<u8>,
        pub cb: Vec<u8>,
        pub cr: Vec<u8>,
    }

    impl Picture {
        pub fn new(width: u32, height: u32, luma: Vec<u8>, cb: Vec<u8>, cr: Vec<u8>) -> R<Self> {
            if width == 0 || height == 0 {
                return Err("A picture needs a width and a height".into());
            }
            let area = width as usize * height as usize;
            if luma.len() != area {
                return Err(format!(
                    "The luma plane carries {} bytes, the picture needs {area}",
                    luma.len()
                ));
            }
            let chroma = chroma_area(width, height);
            if cb.len() != chroma || cr.len() != chroma {
                return Err(format!(
                    "A colour plane carries {} bytes, the picture needs {chroma}",
                    cb.len().min(cr.len())
                ));
            }
            Ok(Self {
                width,
                height,
                luma,
                cb,
                cr,
            })
        }

        pub fn solid(width: u32, height: u32, luma: u8) -> Self {
            Self {
                width,
                height,
                luma: vec![luma; width as usize * height as usize],
                cb: vec![128; chroma_area(width, height)],
                cr: vec![128; chroma_area(width, height)],
            }
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Run {
        pub first: u32,
        pub frames: u32,
    }

    impl Run {
        pub fn last(&self) -> u32 {
            self.first + self.frames - 1
        }
    }
}
#[cfg(windows)]
mod scene_chapters {
    use crate::scene_qc::{Picture, Run};

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct ChapterSettings {
        pub histogram_bins: u32,
        pub block_step: u32,
        pub block_change_level: u8,
        pub cut_distance_percent: u32,
        pub cut_change_percent: u32,
        pub cut_dominant_percent: u32,
        pub fade_distance_percent: u32,
        pub fade_min_frames: u32,
        pub fade_total_level: u8,
        pub window: u32,
        pub cut_gap_frames: u32,
        pub black_luma: u8,
        pub black_spread: u8,
        pub black_chroma: u8,
        pub black_min_frames: u32,
        pub silence_level: u32,
        pub silence_min_frames: u32,
        pub min_chapter_frames: u32,
        pub trim_interior_black: bool,
    }

    impl Default for ChapterSettings {
        fn default() -> Self {
            Self {
                histogram_bins: 32,
                block_step: 8,
                block_change_level: 12,
                cut_distance_percent: 55,
                cut_change_percent: 30,
                cut_dominant_percent: 70,
                fade_distance_percent: 12,
                fade_min_frames: 3,
                fade_total_level: 24,
                window: 4,
                cut_gap_frames: 4,
                black_luma: 24,
                black_spread: 12,
                black_chroma: 12,
                black_min_frames: 12,
                silence_level: 1_000,
                silence_min_frames: 188,
                min_chapter_frames: 60,
                trim_interior_black: false,
            }
        }
    }

    fn round_div(value: u64, count: u64) -> u32 {
        if count == 0 {
            return 0;
        }
        ((value * 2 + count) / (count * 2)) as u32
    }

    pub fn histogram(picture: &Picture, bins: u32) -> Vec<u32> {
        let bins = bins.clamp(2, 256) as usize;
        let mut counts = vec![0u32; bins];
        for &value in &picture.luma {
            let band = (value as usize) * bins / 256;
            counts[band.min(bins - 1)] += 1;
        }
        counts
    }

    pub fn histogram_distance(first: &[u32], second: &[u32]) -> u32 {
        let total_first: u64 = first.iter().map(|&v| u64::from(v)).sum();
        let total_second: u64 = second.iter().map(|&v| u64::from(v)).sum();
        if total_first == 0 || total_second == 0 {
            return 0;
        }
        let shared: u64 = first
            .iter()
            .zip(second)
            .map(|(&a, &b)| u64::from(a.min(b)))
            .sum();
        let ceiling = total_first.max(total_second);
        round_div((ceiling - shared.min(ceiling)) * 100, ceiling)
    }

    pub fn mean_luma(picture: &Picture) -> u32 {
        let sum: u64 = picture.luma.iter().map(|&v| u64::from(v)).sum();
        round_div(sum, picture.luma.len() as u64)
    }

    pub fn is_black_picture(picture: &Picture, settings: &ChapterSettings) -> bool {
        let mut floor = u8::MAX;
        let mut ceiling = 0u8;
        for &value in &picture.luma {
            floor = floor.min(value);
            ceiling = ceiling.max(value);
        }
        if mean_luma(picture) > u32::from(settings.black_luma)
            || u32::from(ceiling) - u32::from(floor) > u32::from(settings.black_spread)
        {
            return false;
        }
        let du: u64 = picture
            .cb
            .iter()
            .map(|&v| u64::from(v).abs_diff(128))
            .sum();
        let dv: u64 = picture
            .cr
            .iter()
            .map(|&v| u64::from(v).abs_diff(128))
            .sum();
        let deviation = round_div(du + dv, (picture.cb.len() + picture.cr.len()) as u64);
        deviation <= u32::from(settings.black_chroma)
    }

    pub(crate) fn runs_of(flags: impl Iterator<Item = bool>) -> Vec<Run> {
        let mut runs = Vec::new();
        let mut start: Option<u32> = None;
        let mut len = 0;
        for (index, flag) in flags.enumerate() {
            len = index as u32 + 1;
            if flag {
                if start.is_none() {
                    start = Some(index as u32);
                }
            } else if let Some(first) = start.take() {
                runs.push(Run {
                    first,
                    frames: index as u32 - first,
                });
            }
        }
        if let Some(first) = start {
            runs.push(Run {
                first,
                frames: len - first,
            });
        }
        runs
    }
}
#[cfg(all(test, windows))]
#[path = "support/recorded_break.rs"]
mod recorded_break;
#[cfg(windows)]
mod per_app_audio {
    #[path = "../../src/per_app_audio/source.rs"]
    mod source;
    pub(crate) use source::AppStream;
    type R<T> = Result<T, String>;
    fn text<'a>(input: &'a serde_json::Value, key: &str) -> R<Option<&'a str>> {
        match input.get(key) {
            None => Ok(None),
            Some(serde_json::Value::String(s)) if !s.trim().is_empty() && !s.contains('\0') => {
                Ok(Some(s.trim()))
            }
            Some(serde_json::Value::String(_)) => {
                Err(format!("The {key} must not be blank or contain NUL."))
            }
            _ => Err(format!("The {key} must be text.")),
        }
    }
}

#[cfg(windows)]
#[path = "../src/game_capture.rs"]
mod game_capture;

mod engine_cli {
    pub fn runtime_settings() -> Result<disc_library::settings_registry::SettingsRegistry, String> {
        let path = crate::queue::home().join("studio.json");
        if path.is_file() {
            let text = std::fs::read_to_string(&path).map_err(|e| e.to_string())?;
            let doc: serde_json::Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
            disc_library::settings_registry::SettingsRegistry::from_json_value(&doc)
                .map_err(|e| e.to_string())
        } else {
            Ok(disc_library::settings_registry::SettingsRegistry::new())
        }
    }

    pub fn sync_memory_budget_settings() -> Result<(), String> {
        let _ = runtime_settings()?;
        Ok(())
    }

    pub(crate) fn load_streaming_outputs_secrets_snapshot(
    ) -> Result<std::collections::BTreeMap<String, String>, String> {
        Ok(std::collections::BTreeMap::new())
    }

    pub(crate) fn operation_input(
        name: &str,
        input: &str,
        _gui: bool,
    ) -> Result<serde_json::Value, String> {
        let mut parsed: serde_json::Value =
            serde_json::from_str(input).map_err(|e| e.to_string())?;
        let prefix = match name {
            crate::post_save_verification::OPERATION => Some(crate::post_save_verification::SETTINGS_PREFIX),
            "ad_breaks" => Some("ad_breaks."),
            _ => None,
        };
        if let (Some(prefix), Some(fields)) = (prefix, parsed.as_object_mut()) {
            if let Ok(settings) = runtime_settings() {
                for descriptor in settings.descriptors() {
                    if let Some(field) = descriptor.key.strip_prefix(prefix) {
                        if !fields.contains_key(field) {
                            if let Ok(value) = settings.get(descriptor.key) {
                                fields.insert(field.to_owned(), value.to_json());
                            }
                        }
                    }
                }
            }
        }
        Ok(parsed)
    }

    #[cfg(windows)]
    pub(crate) fn operation(name: &str, payload: &str) -> Result<serde_json::Value, String> {
        let mut parsed: serde_json::Value =
            serde_json::from_str(payload).map_err(|e| e.to_string())?;
        match name {
            "ad_breaks" => {
                if let Some(fields) = parsed.as_object_mut() {
                    if let Ok(settings) = runtime_settings() {
                        for descriptor in settings.descriptors() {
                            if let Some(field) = descriptor.key.strip_prefix("ad_breaks.") {
                                if !fields.contains_key(field) {
                                    if let Ok(value) = settings.get(descriptor.key) {
                                        fields.insert(field.to_owned(), value.to_json());
                                    }
                                }
                            }
                        }
                    }
                }
                crate::ad_breaks::operation(&parsed)
            }
            "audio_dereverberation" => {
                sync_memory_budget_settings()?;
                crate::dereverberation::validate_request(&parsed)?;
                if let Some(fields) = parsed.as_object_mut() {
                    let settings = runtime_settings()?;
                    let raw = settings
                        .get_text("audio_dereverberation")
                        .map_err(|e| e.to_string())?;
                    let defaults: serde_json::Map<String, serde_json::Value> =
                        serde_json::from_str(&raw).map_err(|e| e.to_string())?;
                    crate::dereverberation::validate_defaults(&defaults)?;
                    for (k, v) in defaults {
                        fields.entry(k).or_insert(v);
                    }
                }
                crate::dereverberation::operation(&parsed, None)
            }
            other => Err(format!("Unsupported standalone test operation: {other}")),
        }
    }

    #[cfg(windows)]
    pub fn settings_command(args: &[String]) -> Result<String, String> {
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .args(args)
            .env("DISC_LIBRARY_DATA", crate::queue::home())
            .output()
            .map_err(|error| error.to_string())?;
        if output.status.success() {
            String::from_utf8(output.stdout).map_err(|error| error.to_string())
        } else {
            Err(String::from_utf8_lossy(&output.stderr).into_owned())
        }
    }

    #[cfg(windows)]
    pub(crate) fn stream_passphrase() -> Result<Option<String>, String> {
        use std::io::Read;
        if let Some((_, value)) = crate::overrides::studio_environment("srt.passphrase")? {
            return Ok(Some(value));
        }
        let file = match crate::overrides::studio_environment("srt.passphrase_file")? {
            Some((_, value)) => value,
            None => runtime_settings()?
                .get_text("srt.passphrase_file")
                .map_err(|e| e.to_string())?,
        };
        if file.is_empty() {
            return Ok(None);
        }
        let mut input =
            std::fs::File::open(file).map_err(|_| "Unable to open the stream passphrase file")?;
        let meta = input
            .metadata()
            .map_err(|_| "Unable to inspect the stream passphrase file")?;
        if !meta.is_file() {
            return Err("Expected a regular stream passphrase file".into());
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if meta.permissions().mode() & 0o077 != 0 {
                return Err("Stream passphrase file must be private to its owner".into());
            }
        }
        let mut text = String::new();
        input
            .read_to_string(&mut text)
            .map_err(|_| "Unable to read the stream passphrase")?;
        Ok(Some(text.trim_end_matches(['\r', '\n']).to_owned()))
    }

    #[cfg(windows)]
    pub(crate) fn rist_passphrase() -> Result<Option<String>, String> {
        use std::io::Read;
        if let Some((_, value)) = crate::overrides::studio_environment("rist.passphrase")? {
            return Ok(Some(value));
        }
        let file = match crate::overrides::studio_environment("rist.passphrase_file")? {
            Some((_, value)) => value,
            None => runtime_settings()?
                .get_text("rist.passphrase_file")
                .map_err(|e| e.to_string())?,
        };
        if file.is_empty() {
            return Ok(None);
        }
        let mut input =
            std::fs::File::open(file).map_err(|_| "Unable to open the RIST passphrase file")?;
        let meta = input
            .metadata()
            .map_err(|_| "Unable to inspect the RIST passphrase file")?;
        if !meta.is_file() {
            return Err("Expected a regular RIST passphrase file".into());
        }
        let mut text = String::new();
        input
            .read_to_string(&mut text)
            .map_err(|_| "Unable to read the RIST passphrase")?;
        Ok(Some(text.trim_end_matches(['\r', '\n']).to_owned()))
    }

    pub(crate) fn save_studio_settings(
        registry: &disc_library::settings_registry::SettingsRegistry,
    ) -> Result<(), String> {
        let path = crate::queue::home().join("studio.json");
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        std::fs::write(&path, registry.to_json_string()).map_err(|e| e.to_string())
    }

    // The dereverberation studio action holds the shared settings lock and
    // saves under it, mirroring the product's engine_cli contract.
    #[cfg(windows)]
    pub(crate) fn lock_studio_settings() -> Result<std::fs::File, String> {
        let dir = crate::queue::home();
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let lock = std::fs::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .open(dir.join("studio.lock"))
            .map_err(|e| e.to_string())?;
        lock.lock().map_err(|e| e.to_string())?;
        Ok(lock)
    }

    #[cfg(windows)]
    pub(crate) fn save_studio_settings_unlocked(
        registry: &disc_library::settings_registry::SettingsRegistry,
        dir: &std::path::Path,
    ) -> Result<(), String> {
        let path = dir.join("studio.json");
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        std::fs::write(&path, registry.to_json_string()).map_err(|e| e.to_string())
    }
}

/// The capture leaf modules the multi-monitor geometry lives in.
mod screen_capture {
    #[path = "../../src/capture/frame.rs"]
    pub mod frame;
    #[cfg(windows)]
    #[path = "../../src/settings.rs"]
    pub mod settings;
    #[path = "../../src/capture/analysis.rs"]
    pub mod analysis;
    #[path = "../../src/capture/config.rs"]
    pub mod config;
    #[path = "../../src/capture/automation.rs"]
    pub mod automation;
    #[cfg(windows)]
    #[path = "../../src/capture/ai.rs"]
    pub mod ai;
    #[path = "../../src/capture/upscale.rs"]
    pub mod upscale;
    #[cfg(windows)]
    #[path = "../../src/capture/replay.rs"]
    pub mod replay;
    #[path = "../../src/capture/basic.rs"]
    pub mod basic;
    #[cfg(windows)]
    #[path = "../../src/capture/studio.rs"]
    pub mod studio;
    #[cfg(windows)]
    #[path = "../../src/capture/engine.rs"]
    pub mod engine;
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// The project root, from the manifest directory cargo sets.
fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).to_path_buf()
}

/// A unique scratch directory inside the work tree, removed when dropped.
///
/// The name carries the process id, a per-process counter and the clock, so
/// two runs never collide and a name built from a clock alone never does.
struct ScratchDir {
    path: PathBuf,
}

impl ScratchDir {
    fn new(label: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = SEQ.fetch_add(1, Ordering::SeqCst);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .subsec_nanos();
        let path = root()
            .join("bloat").join("tmp")
            .join("sota-e2e-scratch")
            .join(format!("{label}-{}-{seq}-{nanos}", std::process::id()));
        fs::create_dir_all(&path).unwrap_or_else(|e| panic!("create scratch {}: {e}", path.display()));
        ScratchDir { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// A deterministic pseudo-random value in `[-amp, amp]` for (seed, x, y).
fn noise(seed: u32, x: usize, y: usize, amp: i32) -> i32 {
    let mut h = seed
        .wrapping_mul(0x9E37_79B1)
        ^ (x as u32).wrapping_mul(0x85EB_CA6B)
        ^ (y as u32).wrapping_mul(0xC2B2_AE3D);
    h = h.wrapping_mul(h | 1);
    h ^= h >> 13;
    h = h.wrapping_mul(h | 7);
    h ^= h >> 17;
    let scaled = (h >> 8) % (2 * amp as u32 + 1);
    scaled as i32 - amp
}

/// The total absolute vertical difference between adjacent rows: a woven
/// (comb-like) picture scores high, a progressive picture scores low.
fn combing(y: &[u8], w: usize, h: usize) -> u64 {
    let mut sum = 0u64;
    for r in 0..h.saturating_sub(1) {
        for x in 0..w {
            sum += (i64::from(y[(r + 1) * w + x]) - i64::from(y[r * w + x])).unsigned_abs() as u64;
        }
    }
    sum
}

/// The total absolute per-sample difference between two planes.
fn plane_error(a: &[u8], b: &[u8]) -> u64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (i64::from(*x) - i64::from(*y)).unsigned_abs() as u64)
        .sum()
}

/// One monitor as the operating system reports it.
fn monitor(index: usize, x: i32, y: i32, w: u32, h: u32, primary: bool, scale: u32) -> MonitorInfo {
    MonitorInfo {
        id: format!("monitor:{index}"),
        index,
        name: format!("Display {index}"),
        bounds: CaptureRect::new(x, y, w, h),
        primary,
        scale_percent: scale,
        dpi_x1000: scale * 960,
    }
}

/// The zero-weight two times model the sr_engine tests use: a conv with zero
/// weights and zero bias, so the output is the two times nearest-neighbour
/// skip connection of the input.
fn write_mini_model(dir: &Path) -> PathBuf {
    let w_bytes = vec![0u8; 12 * 3 * 3 * 3 * 4];
    let b_bytes = vec![0u8; 12 * 4];
    let hdr = serde_json::json!({
        "body.0.weight": { "dtype": "F32", "shape": [12, 3, 3, 3], "data_offsets": [0, w_bytes.len()] },
        "body.0.bias": { "dtype": "F32", "shape": [12], "data_offsets": [w_bytes.len(), w_bytes.len() + b_bytes.len()] }
    })
    .to_string();
    let path = dir.join("mini.safetensors");
    let mut blob = Vec::new();
    blob.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    blob.extend_from_slice(hdr.as_bytes());
    blob.extend_from_slice(&w_bytes);
    blob.extend_from_slice(&b_bytes);
    fs::write(&path, blob).expect("write the mini model");
    path
}

/// A deterministic RGB24 frame: every channel follows a ramp.
fn synthetic_rgb(w: usize, h: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            out.push(((x * 7 + y * 3) % 256) as u8);
            out.push(((x * 3 + y * 11) % 256) as u8);
            out.push(((x * 13 + y * 5) % 256) as u8);
        }
    }
    out
}

/// Write an executable script into a directory.
#[cfg(unix)]
fn script(dir: &Path, name: &str, body: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let path = dir.join(name);
    fs::write(&path, body).unwrap();
    fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
    path
}

/// A Standard-mode policy over a 32GB system and an 8GB accelerator: the
/// system ceiling is 16GB and the accelerator ceiling is 4GB.
fn standard_policy() -> BudgetPolicy {
    BudgetPolicy::new(
        ResourceMode::Standard,
        MemoryCapacity::new(32u64 << 30, 16u64 << 30, 8u64 << 30, 4u64 << 30, false),
    )
}

fn int8_spec(width: u32, height: u32, scale: f32) -> TensorSpec {
    TensorSpec::new(
        TensorShape::new(vec![width, height]),
        QuantizationDescriptor::int8(scale).unwrap(),
    )
}

fn fp16_spec(width: u32, height: u32) -> TensorSpec {
    TensorSpec::new(
        TensorShape::new(vec![width, height]),
        QuantizationDescriptor::float16(),
    )
}

fn compute_request(input: TensorSpec, output: TensorSpec) -> ComputeRequest {
    ComputeRequest {
        id: 7,
        input,
        output,
        max_batch: 8,
        preferred: None,
    }
}

/// One accelerator as the operating system reports it.
fn os_accelerator(kind: Kind, preference: ComputePreference, compute: bool, device_bytes: u64) -> Accelerator {
    Accelerator {
        device: Device {
            kind,
            name: "adapter".to_string(),
            path: "node".to_string(),
        },
        vendor_id: 0,
        device_id: 0,
        device_bytes,
        available_bytes: 0,
        shared_bytes: 0,
        dispatch_identity: None,
        headroom_bytes: None,
        backing: disc_os_ffi::accel::MemoryBacking::Device,
        vector_bytes: 0,
        workgroup: (0, 0, 0),
        unified: false,
        compute,
        preference,
        ml: None,
    }
}

// ---------------------------------------------------------------------------
// 1. BWDIF deinterlacer
// ---------------------------------------------------------------------------

#[test]
fn bwdif_rebuilds_a_static_interlaced_picture_line_for_line() {
    // A structured still scene: ramps and a hard edge on every row.
    let w = 32usize;
    let h = 16usize;
    let interlaced: Vec<u8> = (0..w * h)
        .map(|i| {
            let x = i % w;
            let y = i / w;
            if x < 16 {
                20 + ((x * 3 + y) % 60) as u8
            } else {
                180 + ((y * 5) % 40) as u8
            }
        })
        .collect();
    let cb = vec![128u8; (w / 2) * (h / 2)];
    let cr = vec![128u8; (w / 2) * (h / 2)];

    let mut deint = Deinterlacer::new(Parity::Auto);
    // The first picture has no picture before it, so nothing comes back
    // until the second one arrives. The rebuilt picture is the first one,
    // and the held picture leaves on the flush.
    assert!(
        deint
            .push(interlaced.clone(), cb.clone(), cr.clone(), w, h, true)
            .is_none(),
        "the first picture is held"
    );
    let last = deint
        .push(interlaced.clone(), cb.clone(), cr.clone(), w, h, true)
        .expect("the rebuilt picture");
    let flushed = deint.flush().expect("the held picture");

    // A static stream needs no reconstruction: every line is the reading it
    // arrived with, and the combing of the output is the combing of the
    // input.
    assert_eq!(last.height, h);
    assert_eq!(&last.y[..], &interlaced[..]);
    assert_eq!(&flushed.y[..], &interlaced[..]);
    assert_eq!(combing(&flushed.y, w, h), combing(&interlaced, w, h));
    assert_eq!(&flushed.cb[..], &cb[..]);
    assert_eq!(&flushed.cr[..], &cr[..]);
}

#[test]
fn bwdif_removes_combing_from_a_moving_picture() {
    // The scene moves one column to the right between the two field periods:
    // picture A carries the edge at column 8 in its top field and column 9
    // in its bottom field, picture B one column further.
    let w = 16usize;
    let h = 8usize;
    let picture = |edge: usize| -> Vec<u8> {
        (0..w * h)
            .map(|i| {
                let row = i / w;
                let second_field = row % 2 == 1;
                let cut = edge + usize::from(second_field);
                if i % w < cut {
                    60
                } else {
                    200
                }
            })
            .collect()
    };
    let a = picture(8);
    let b = picture(9);

    // The ground truth progressive picture is the scene as the first field
    // saw it: every row carries the edge at column 8.
    let truth: Vec<u8> = (0..w * h)
        .map(|i| if i % w < 8 { 60 } else { 200 })
        .collect();

    let cb = vec![128u8; (w / 2) * (h / 2)];
    let cr = vec![128u8; (w / 2) * (h / 2)];
    let mut deint = Deinterlacer::new(Parity::Auto);
    assert!(
        deint
            .push(a.clone(), cb.clone(), cr.clone(), w, h, true)
            .is_none(),
        "the first picture is held"
    );
    let out = deint.push(b.clone(), cb.clone(), cr.clone(), w, h, true).expect("rebuilt");

    // The first field is preserved exactly: the even rows are the reading
    // they arrived with.
    for row in (0..h).step_by(2) {
        assert_eq!(&out.y[row * w..(row + 1) * w], &a[row * w..(row + 1) * w]);
    }

    // The combing came out: the woven picture scored 980, the rebuilt one
    // scores far less, and the rebuilt picture sits far closer to the
    // ground truth than the woven one did.
    let combing_before = combing(&a, w, h);
    let combing_after = combing(&out.y, w, h);
    assert_eq!(combing_before, 980);
    assert!(combing_after < combing_before / 4, "combing {combing_after} against {combing_before}");
    let error_before = plane_error(&a, &truth);
    let error_after = plane_error(&out.y, &truth);
    assert_eq!(error_before, 560);
    assert_eq!(error_after, 68);
    assert!(error_after * 4 < error_before);

    // The edge-directed reconstruction of the moving row is pinned: the
    // pixel at the edge of the rebuilt row reads 183, the weighted blend of
    // the bracketing rows and the next picture.
    assert_eq!(out.y[1 * w + 8], 183);

    // Deterministic: the same two pictures rebuild the same way.
    let mut again = Deinterlacer::new(Parity::Auto);
    assert!(
        again
            .push(a.clone(), cb.clone(), cr.clone(), w, h, true)
            .is_none(),
        "the first picture is held"
    );
    let out2 = again.push(b, cb, cr, w, h, true).expect("rebuilt");
    assert_eq!(out.y, out2.y);
}

#[test]
fn bwdif_field_order_follows_the_parity_choice() {
    // A picture whose even rows read 200 and odd rows 30, followed by a
    // flat 128 picture. With the bottom field first, the odd rows are the
    // first field and are kept; the even rows are rebuilt against the next
    // picture. With the top field explicitly declared, the opposite holds.
    let w = 16usize;
    let h = 8usize;
    let alternating: Vec<u8> = (0..w * h)
        .map(|i| if (i / w) % 2 == 0 { 200 } else { 30 })
        .collect();
    let flat = vec![128u8; w * h];
    let cb = vec![128u8; (w / 2) * (h / 2)];
    let cr = vec![128u8; (w / 2) * (h / 2)];

    let mut bottom = Deinterlacer::new(Parity::Bottom);
    assert!(
        bottom
            .push(alternating.clone(), cb.clone(), cr.clone(), w, h, false)
            .is_none(),
        "the first picture is held"
    );
    let out = bottom.push(flat.clone(), cb.clone(), cr.clone(), w, h, false).expect("rebuilt");
    // The odd rows are the first field and survive untouched; the even rows
    // are rebuilt to 42 against the flat next picture.
    for row in (1..h).step_by(2) {
        assert_eq!(&out.y[row * w..(row + 1) * w], &alternating[row * w..(row + 1) * w]);
    }
    assert_eq!(out.y[0], 42);
    assert_eq!(out.y[2 * w], 42);

    let mut top = Deinterlacer::new(Parity::Top);
    assert!(
        top.push(alternating.clone(), cb.clone(), cr.clone(), w, h, false)
            .is_none(),
        "the first picture is held"
    );
    let out = top.push(flat, cb, cr, w, h, false).expect("rebuilt");
    // The even rows are the first field and survive untouched; the odd rows
    // are rebuilt to 191 against the flat next picture.
    for row in (0..h).step_by(2) {
        assert_eq!(&out.y[row * w..(row + 1) * w], &alternating[row * w..(row + 1) * w]);
    }
    assert_eq!(out.y[w], 191);
    assert_eq!(out.y[3 * w], 191);
}

#[test]
fn bwdif_bob_mode_doubles_a_static_stream() {
    // A static stream in bob mode comes back as two copies of the picture,
    // at twice the height: the field cadence is restored without inventing
    // a single sample.
    let w = 16usize;
    let h = 8usize;
    let still: Vec<u8> = (0..w * h)
        .map(|i| if (i / w) % 2 == 0 { 100 } else { 200 })
        .collect();
    let cb = vec![64u8; (w / 2) * (h / 2)];
    let cr = vec![192u8; (w / 2) * (h / 2)];

    let mut deint = Deinterlacer::new(Parity::Auto).with_output_mode(OutputMode::Bob);
    assert!(
        deint
            .push(still.clone(), cb.clone(), cr.clone(), w, h, true)
            .is_none(),
        "the first picture is held"
    );
    let out = deint.push(still.clone(), cb.clone(), cr.clone(), w, h, true).expect("bobbled");

    assert_eq!(out.height, 2 * h);
    assert_eq!(out.y.len(), 2 * w * h);
    assert_eq!(&out.y[..w * h], &still[..]);
    assert_eq!(&out.y[w * h..], &still[..]);
    assert_eq!(&out.cb[..(w / 2) * (h / 2)], &cb[..]);
    assert_eq!(&out.cb[(w / 2) * (h / 2)..], &cb[..]);
    assert_eq!(&out.cr[..(w / 2) * (h / 2)], &cr[..]);
    assert_eq!(&out.cr[(w / 2) * (h / 2)..], &cr[..]);
}

// ---------------------------------------------------------------------------
// 2. Motion-compensated temporal denoise
// ---------------------------------------------------------------------------

#[test]
fn mc_temporal_denoise_removes_static_noise_and_keeps_the_edge() {
    let w = 64usize;
    let h = 64usize;
    // A hard vertical edge at column 32 under a deterministic noise field.
    let base: Vec<u8> = (0..w * h).map(|i| if i % w < 32 { 60 } else { 200 }).collect();
    let frames: Vec<Vec<u8>> = (0..4u32)
        .map(|seed| {
            base.iter()
                .enumerate()
                .map(|(i, value)| {
                    let n = noise(seed, i % w, i / w, 20);
                    ((*value as i32) + n).clamp(0, 255) as u8
                })
                .collect()
        })
        .collect();
    let cb = vec![128u8; (w / 2) * (h / 2)];
    let cr = vec![128u8; (w / 2) * (h / 2)];

    let cleanup = Cleanup::from_settings("balanced", 1);
    let mut state = TemporalState::default();
    let mut cleaned = None;
    for frame in &frames {
        cleaned = Some(clean(&cleanup, frame, &cb, &cr, w, h, &mut state));
    }
    let cleaned = cleaned.expect("the last cleaned picture");

    // The noise came out: the cleaned picture sits closer to the clean base
    // than the noisy frame it was built from.
    let raw_error = plane_error(&frames[frames.len() - 1], &base);
    let cleaned_error = plane_error(&cleaned.luma, &base);
    assert!(
        cleaned_error * 5 < raw_error * 4,
        "the denoiser did not reduce the noise: raw {raw_error}, cleaned {cleaned_error}"
    );

    // The edge stayed an edge: on the middle rows the strongest horizontal
    // step sits at the edge, and the step across it is large.
    for row in [16usize, 32, 48] {
        let at = row * w;
        let mut best = (0usize, 0i64);
        for x in 1..w {
            let step = i64::from(cleaned.luma[at + x]) - i64::from(cleaned.luma[at + x - 1]);
            if step > best.1 {
                best = (x, step);
            }
        }
        assert_eq!(best.0, 32, "the edge moved on row {row}");
        assert!(best.1 >= 90, "the edge softened on row {row}: {}", best.1);
    }
}

#[test]
fn mc_temporal_denoise_follows_a_moving_edge() {
    let w = 64usize;
    let h = 64usize;
    // The scene moved two samples to the left between the two pictures: the
    // reference carries the edge at column 18, the current picture at
    // column 16.
    let edge_at = |column: usize, seed: u32| -> Vec<u8> {
        (0..w * h)
            .map(|i| {
                let n = noise(seed, i % w, i / w, 8);
                let value = if i % w < column { 60 } else { 160 };
                ((value as i32) + n).clamp(0, 255) as u8
            })
            .collect()
    };
    let reference = edge_at(18, 3);
    let current = edge_at(16, 4);
    let cb = vec![128u8; (w / 2) * (h / 2)];
    let cr = vec![128u8; (w / 2) * (h / 2)];

    let cleanup = Cleanup::from_settings("balanced", 1);
    let mut state = TemporalState::default();
    // The reference arrives first and is cleaned into the state; then the
    // current picture is cleaned against the reference the state carries.
    clean(&cleanup, &reference, &cb, &cr, w, h, &mut state);
    let out = clean(&cleanup, &current, &cb, &cr, w, h, &mut state);

    // The moving edge is followed, not smeared: columns 16 and 17 sit on
    // the bright side of the current edge and keep the reading the current
    // picture carries (about 160). A plain average of the two pictures
    // would land them near the middle (about 110), which this bounds out.
    let at = 1 * w;
    assert!(
        (i32::from(out.luma[at + 16]) - 160).unsigned_abs() <= 20,
        "the edge was smeared: {}",
        out.luma[at + 16]
    );
    assert!(
        (i32::from(out.luma[at + 17]) - 160).unsigned_abs() <= 20,
        "the edge was smeared: {}",
        out.luma[at + 17]
    );
    // And the picture as a whole sits closer to the current scene than a
    // plain average of the two would.
    let out_error = plane_error(&out.luma, &current);
    let blend_error = plane_error(
        &current
            .iter()
            .zip(reference.iter())
            .map(|(a, b)| ((i32::from(*a) + i32::from(*b)) / 2) as u8)
            .collect::<Vec<u8>>(),
        &current,
    );
    assert!(out_error < blend_error, "the blend scored {blend_error}, the output {out_error}");
}

#[test]
fn cleanup_profiles_set_the_strengths_and_empty_passes_through() {
    let grain = Cleanup::from_settings("grain", 9);
    // The block level is clamped to what exists.
    assert_eq!(grain.block, 3);
    assert!((grain.denoise_luma - 2.2).abs() < 1e-9);
    assert!((grain.denoise_temporal - 3.0).abs() < 1e-9);
    // Grainy film is denoised harder and not sharpened.
    assert_eq!(grain.sharpen, 0.0);
    assert!(!grain.is_empty());

    let film = Cleanup::from_settings("film", 1);
    assert_eq!(film.block, 1);
    assert!((film.denoise_luma - 1.25).abs() < 1e-9);
    assert!((film.denoise_temporal - 1.8).abs() < 1e-9);
    assert!((film.sharpen - 0.12).abs() < 1e-9);

    let empty = Cleanup::default();
    assert!(empty.is_empty());

    // An empty clean-up hands the picture back untouched.
    let w = 32usize;
    let h = 32usize;
    let luma = vec![77u8; w * h];
    let cb = vec![99u8; (w / 2) * (h / 2)];
    let cr = vec![111u8; (w / 2) * (h / 2)];
    let mut state = TemporalState::default();
    let out = clean(&empty, &luma, &cb, &cr, w, h, &mut state);
    assert_eq!(out.luma, luma);
    assert_eq!(out.cb, cb);
    assert_eq!(out.cr, cr);

    // The deblock levels stack four pictures side by side.
    let levels = deblock_levels(&luma, w, h);
    assert_eq!(levels.len(), w * h * 4);
}

// ---------------------------------------------------------------------------
// 3. CAMBI and SSIMULACRA2 quality metrics
// ---------------------------------------------------------------------------

#[test]
fn ssim_and_banding_rank_picture_quality() {
    let w = 192usize;
    let h = 128usize;

    // SSIM: identical pictures read one, and every degradation reads below
    // one.
    let reference: Vec<u8> = (0..w * h)
        .map(|i| {
            let x = i % w;
            let y = i / w;
            (40 + ((x * 5 + y * 3) % 180)) as u8
        })
        .collect();
    assert!((ssim(&reference, &reference, w, h) - 1.0).abs() < 1e-12);
    let softened: Vec<u8> = reference
        .iter()
        .map(|value| ((*value as i32) / 2 + 20).clamp(0, 255) as u8)
        .collect();
    let softened_score = ssim(&reference, &softened, w, h);
    assert!(softened_score < 1.0, "the degraded picture read {softened_score}");
    let shifted: Vec<u8> = reference.iter().map(|value| value.saturating_sub(8)).collect();
    let shifted_score = ssim(&reference, &shifted, w, h);
    // A pure shift keeps every local structure, so it reads far above the
    // contrast cut: the metric follows structure, not level alone.
    assert!(shifted_score < 1.0, "the shifted picture read {shifted_score}");
    assert!(shifted_score > softened_score, "{shifted_score} against {softened_score}");
    // A size the window cannot fit reads zero rather than dividing by zero.
    assert_eq!(ssim(&reference, &reference, 4, 4), 0.0);
    assert_eq!(ssim(&reference, &reference[..reference.len() - 1], w, h), 0.0);

    // Banding: the diagonal ramp the metric reads, cut into plateaus of
    // eight code values, scores sharply higher than the same ramp spread
    // over an ordered dither.
    let first = 16.0f64;
    let last = 220.0f64;
    let smooth: Vec<u8> = (0..w * h)
        .map(|i| {
            let across = (i % w) as f64 / (w - 1) as f64;
            let down = (i / w) as f64 / (h - 1) as f64;
            (first + (last - first) * (across + down) / 2.0) as u8
        })
        .collect();
    const ORDER: [i32; 16] = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5];
    let dithered: Vec<u8> = (0..w * h)
        .map(|i| {
            let column = i % w;
            let row = i / w;
            let step = ORDER[(row % 4) * 4 + column % 4];
            let dither = (f64::from(step) + 0.5) / 8.0 - 1.0;
            (f64::from(smooth[i]) + dither).clamp(0.0, 255.0).round() as u8
        })
        .collect();
    let plateaus: Vec<u8> = smooth.iter().map(|value| value / 8 * 8).collect();

    let banded = banding_score(&plateaus, w, h);
    let dithered_score = banding_score(&dithered, w, h);
    assert!(banded > 0.5, "a gradient cut into plateaus of 8 scored only {banded:.3}");
    assert!(dithered_score < 0.15, "a dithered gradient scored {dithered_score:.3}");
    assert!(banded > dithered_score + 0.35, "banded {banded:.3} against dithered {dithered_score:.3}");

    // Blocking and grain: a hard step on a block boundary reads as
    // blocking, a flat picture reads as none, and grain retention measures
    // the texture the encode kept.
    let mut luma = vec![100u8; 64 * 64];
    for row in 0..64 {
        for col in 32..64 {
            luma[row * 64 + col] = 160;
        }
    }
    assert!(blocking_index(&luma, 64, 64) > 2.0);
    let flat = vec![100u8; 64 * 64];
    assert!(blocking_index(&flat, 64, 64) < 0.01);
    assert!(grain_retention(&reference, &reference, w, h) > 0.99);
}

#[test]
fn watch_state_preview_starts_on_the_saved_picture_and_preserves_timing() {
    let dir = ScratchDir::new("watch-preview");
    let path = dir.path().join("clip.mp4");
    let config = H264EncoderConfig::new(160, 128, 25, 600);
    encode_scene_to_mp4(&busy_scene, 12, 160, 128, config, &path).unwrap();
    let mut all = Vec::new();
    media_pipeline::preview_stream(&path, |pixels, size, ms| {
        all.push((pixels, size, ms));
        true
    })
    .unwrap();
    assert_eq!(all.len(), 12);
    assert_eq!(all[5].2 - all[4].2, 40);
    let mut resumed = Vec::new();
    media_pipeline::preview_stream_from(&path, all[5].2 as u64 + 3, |pixels, size, ms| {
        resumed.push((pixels, size, ms));
        resumed.len() < 3
    })
    .unwrap();
    assert_eq!(resumed.len(), 3);
    for (actual, expected) in resumed.iter().zip(&all[5..8]) {
        assert_eq!(actual.2, expected.2);
        assert_eq!(actual.1, expected.1);
        assert!(actual.0 == expected.0);
    }
}

#[test]
fn cambi_ssimulacra2_measure_a_full_encode_end_to_end() {
    let dir = ScratchDir::new("quality-e2e");
    let config = H264EncoderConfig::new(160, 128, 25, 600);

    // The busy scene clears the busy gate: the worst one percent of the
    // frames hold up, the banding stays under its ceiling and the grain
    // stays within the share the gate allows.
    let busy_target = dir.path().join("busy.mp4");
    let busy = encode_scene_to_mp4(&busy_scene, 12, 160, 128, config.clone(), &busy_target).expect("run");
    assert_eq!(busy.decoded.len(), 12);
    assert_eq!(busy.source.len(), 12);
    assert!(busy.report.frames.len() == 12);
    let busy_gate = QualityGate {
        min_psnr_p01_db: 31.0,
        min_ssim_p01: 0.98,
        max_banding_p99: 0.25,
        min_perceptual_p01: 40.0,
        max_blocking_growth: 1.25,
        min_grain_retention: 0.60,
        max_grain_retention: 1.20,
    };
    busy_gate.check(&busy.report, "busy").expect("busy gate");
    assert!(busy.report.mean_ssim > 0.98);
    assert!(busy.report.worst_banding < busy_gate.max_banding_p99);

    // The dark scene clears the dark gate, and the two scenes are measured
    // apart: the crushed dark scene bands more than the busy one, and keeps
    // less grain than it.
    let dark_target = dir.path().join("dark.mp4");
    let dark = encode_scene_to_mp4(&dark_scene, 12, 160, 128, config, &dark_target).expect("run");
    let dark_gate = QualityGate {
        min_psnr_p01_db: 34.0,
        min_ssim_p01: 0.85,
        max_banding_p99: 0.25,
        min_perceptual_p01: 28.0,
        max_blocking_growth: 1.10,
        min_grain_retention: 0.05,
        max_grain_retention: 1.20,
    };
    dark_gate.check(&dark.report, "dark").expect("dark gate");
    assert!(
        dark.report.worst_banding >= busy.report.worst_banding,
        "dark {} against busy {}",
        dark.report.worst_banding,
        busy.report.worst_banding
    );
    assert!(
        dark.report.grain_retention < busy.report.grain_retention,
        "dark {} against busy {}",
        dark.report.grain_retention,
        busy.report.grain_retention
    );

    // A floor that nothing can fail proves nothing: the dark scene is put
    // through a quantiser coarse enough to take the structure of the
    // shadows with it, and the gate is shown to refuse that picture.
    let coarse_target = dir.path().join("dark-coarse.mp4");
    let mut coarse = H264EncoderConfig::new(160, 128, 25, 600);
    coarse.rate_control = H264RateControl::Cqp { qp: 46 };
    coarse.qp_min = 46;
    coarse.qp_max = 46;
    let crushed =
        encode_scene_to_mp4(&dark_scene, 12, 160, 128, coarse, &coarse_target).expect("run");
    assert!(
        crushed.report.perceptual_p01 < dark_gate.min_perceptual_p01,
        "a picture crushed to {} still cleared the floor of {}",
        crushed.report.perceptual_p01,
        dark_gate.min_perceptual_p01
    );

    // The scene helpers produce what they claim: frames of the size asked
    // for, and a dark scene darker than a busy one.
    let frame = busy_scene(160, 128, 3);
    assert_eq!(frame.y.len(), 160 * 128);
    assert_eq!(frame.u.len(), 80 * 64);
    let dark_frame = dark_scene(160, 128, 3);
    let mean = |plane: &Vec<u8>| plane.iter().map(|v| *v as u64).sum::<u64>() / plane.len() as u64;
    assert!(mean(&dark_frame.y) < mean(&frame.y));
}

// ---------------------------------------------------------------------------
// 4. Ten-bit P010 encoder negotiation
// ---------------------------------------------------------------------------

#[test]
fn ten_bit_p010_negotiation_honors_what_the_machine_offers() {
    // A machine that offers everything the product can ask for.
    let full = [
        CodecSupport {
            codec: VideoCodec::Av1,
            max_bit_depth: 10,
            rate_control_modes: &[
                RateControlMode::ConstantBitrate,
                RateControlMode::VariableBitrate,
                RateControlMode::ConstantQuality,
            ],
            max_lookahead_frames: 32,
            hardware: true,
        },
        CodecSupport {
            codec: VideoCodec::Hevc,
            max_bit_depth: 10,
            rate_control_modes: &[RateControlMode::VariableBitrate],
            max_lookahead_frames: 16,
            hardware: true,
        },
    ];
    let request = CodecProfile {
        codec: VideoCodec::Av1,
        bit_depth: 10,
        rate_control: RateControlMode::ConstantQuality,
        lookahead_frames: 12,
        hardware: true,
    };
    let negotiated = negotiate_codec(&request, &full);
    assert!(
        negotiated.adjustments.is_empty(),
        "a full machine should need no adjustment: {:?}",
        negotiated.adjustments
    );
    assert_eq!(negotiated.codec, VideoCodec::Av1);
    assert_eq!(negotiated.bit_depth, 10);
    assert_eq!(negotiated.pixel_format, PixelFormat::P010);
    assert_eq!(negotiated.rate_control, RateControlMode::ConstantQuality);
    assert_eq!(negotiated.lookahead_frames, 12);
    assert!(negotiated.hardware);

    // A machine that only offers the baseline: every part of the request the
    // baseline cannot carry is recorded as an adjustment, and the picture
    // lands on the path the machine actually has.
    let baseline_only = [CodecSupport::baseline()];
    let negotiated = negotiate_codec(&request, &baseline_only);
    assert_eq!(negotiated.codec, VideoCodec::H264);
    assert_eq!(negotiated.bit_depth, 8);
    assert_eq!(negotiated.pixel_format, PixelFormat::Nv12);
    assert_eq!(negotiated.rate_control, RateControlMode::ConstantQuality);
    assert_eq!(negotiated.lookahead_frames, 0);
    assert!(!negotiated.hardware);
    assert!(
        negotiated
            .adjustments
            .iter()
            .any(|a| matches!(a, CodecAdjustment::Codec { asked: VideoCodec::Av1, allowed: VideoCodec::H264 })),
        "the codec move was not recorded: {:?}",
        negotiated.adjustments
    );
    assert!(
        negotiated
            .adjustments
            .iter()
            .any(|a| matches!(a, CodecAdjustment::BitDepth { asked: 10, allowed: 8 })),
        "the depth cut was not recorded: {:?}",
        negotiated.adjustments
    );
    assert!(
        negotiated
            .adjustments
            .iter()
            .any(|a| matches!(a, CodecAdjustment::Lookahead { asked: 12, allowed: 0 })),
        "the lookahead cut was not recorded: {:?}",
        negotiated.adjustments
    );
    assert!(
        negotiated
            .adjustments
            .iter()
            .any(|a| matches!(a, CodecAdjustment::SoftwarePath)),
        "the software path was not recorded: {:?}",
        negotiated.adjustments
    );

    // A machine that offers the codec but not the rate control mode or the
    // lookahead: the request is lowered to what the codec does, and every
    // lowering is recorded.
    let limited = [CodecSupport {
        codec: VideoCodec::Av1,
        max_bit_depth: 10,
        rate_control_modes: &[RateControlMode::ConstantBitrate],
        max_lookahead_frames: 4,
        hardware: true,
    }];
    let negotiated = negotiate_codec(&request, &limited);
    assert_eq!(negotiated.codec, VideoCodec::Av1);
    assert_eq!(negotiated.rate_control, RateControlMode::ConstantBitrate);
    assert_eq!(negotiated.lookahead_frames, 4);
    assert!(
        negotiated
            .adjustments
            .iter()
            .any(|a| matches!(a, CodecAdjustment::RateControl { asked: RateControlMode::ConstantQuality, allowed: RateControlMode::ConstantBitrate })),
        "the rate control move was not recorded: {:?}",
        negotiated.adjustments
    );
    assert!(
        negotiated
            .adjustments
            .iter()
            .any(|a| matches!(a, CodecAdjustment::Lookahead { asked: 12, allowed: 4 })),
        "the lookahead cut was not recorded: {:?}",
        negotiated.adjustments
    );

    // A machine that reports nothing lands on the baseline, in process, and
    // says so.
    let negotiated = negotiate_codec(&request, &[]);
    assert_eq!(negotiated.codec, VideoCodec::H264);
    assert_eq!(negotiated.bit_depth, 8);
    assert_eq!(negotiated.pixel_format, PixelFormat::Nv12);
    assert!(!negotiated.hardware);
    assert!(negotiated.adjustments.iter().any(|a| matches!(a, CodecAdjustment::SoftwarePath)));

    // The negotiation is deterministic: the same machine and the same
    // request always land the same way.
    let first = negotiate_codec(&request, &full);
    let second = negotiate_codec(&request, &full);
    assert_eq!(first.codec, second.codec);
    assert_eq!(first.pixel_format, second.pixel_format);
    assert_eq!(first.bit_depth, second.bit_depth);
    assert_eq!(first.rate_control, second.rate_control);
    assert_eq!(first.lookahead_frames, second.lookahead_frames);
    assert_eq!(first.adjustments.len(), second.adjustments.len());

    // Every adjustment describes itself, and the list never outgrows its cap.
    let mut count = 0;
    for support in [&full[..], &baseline_only[..], &limited[..]] {
        let negotiated = negotiate_codec(&request, support);
        assert!(negotiated.adjustments.len() <= MAX_ADJUSTMENTS);
        for adjustment in &negotiated.adjustments {
            assert!(!adjustment.describe().is_empty());
            count += 1;
        }
    }
    assert!(count > 0);
}

#[test]
fn p010_picture_layout_round_trips() {
    // A ten-bit picture holds the same number of samples as the eight-bit
    // one it came from.
    assert_eq!(p010_words(16, 8), nv12_bytes(16, 8));
    assert_eq!(nv12_bytes(16, 8), 16 * 8 + (16 * 8) / 2);
    assert_eq!(PixelFormat::for_bit_depth(8), PixelFormat::Nv12);
    assert_eq!(PixelFormat::for_bit_depth(10), PixelFormat::P010);

    // The widening and narrowing are exact inverses over the whole range.
    for sample in 0..=255u8 {
        assert_eq!(narrow_to_eight_bits(widen_to_ten_bits(sample)), sample);
        assert_eq!(widen_to_ten_bits(sample), u16::from(sample) << 2);
        assert_eq!(unpack_ten_bits(pack_ten_bits(u16::from(sample) << 2)), u16::from(sample) << 2);
    }
    // The packing keeps the sample in the top ten bits of the word.
    assert_eq!(pack_ten_bits(0x3FF), 0xFFC0);
    assert_eq!(unpack_ten_bits(0xFFC0), 0x3FF);

    // A whole picture round-trips through the ten-bit layout.
    let w = 16u32;
    let h = 8u32;
    let picture: Vec<u8> = (0..nv12_bytes(w, h)).map(|i| (i % 251) as u8).collect();
    let widened = widen_picture(&picture, w, h).expect("widened");
    assert_eq!(widened.len(), p010_words(w, h) as usize);
    let narrowed = narrow_picture(&widened, w, h).expect("narrowed");
    assert_eq!(narrowed, picture);
    // A picture that is too short for the declared size is refused rather
    // than padded.
    assert!(widen_picture(&picture[..picture.len() - 1], w, h).is_none());
}

#[cfg(target_os = "linux")]
#[test]
fn the_machine_negotiates_against_its_real_encoders() {
    let families = media::encoder_families();
    assert!(!families.is_empty(), "the machine offers no encoder families");
    assert!(
        families.iter().any(|f| f.codec == VideoCodec::H264 && !f.hardware),
        "the software baseline is missing from the offered families"
    );

    // A request for the highest the product can ask for lands somewhere the
    // machine actually offers, and every adjustment it had to make is
    // recorded.
    let request = CodecProfile {
        codec: VideoCodec::Av1,
        bit_depth: 10,
        rate_control: RateControlMode::ConstantQuality,
        lookahead_frames: 12,
        hardware: true,
    };
    let negotiated = media::negotiate(&request, &families);
    assert!(
        families.iter().any(|f| f.codec == negotiated.codec),
        "the landed codec {} is not among the offered families",
        negotiated.codec.label()
    );
    assert_eq!(
        negotiated.pixel_format,
        PixelFormat::for_bit_depth(negotiated.bit_depth)
    );
    assert!(negotiated.bit_depth <= request.bit_depth);
    assert!(negotiated.lookahead_frames <= request.lookahead_frames);
    assert!(negotiated.adjustments.len() <= MAX_ADJUSTMENTS);
    for adjustment in &negotiated.adjustments {
        assert!(!adjustment.describe().is_empty());
    }

    // The same request twice lands the same way.
    let again = media::negotiate(&request, &families);
    assert_eq!(negotiated.codec, again.codec);
    assert_eq!(negotiated.pixel_format, again.pixel_format);
    assert_eq!(negotiated.bit_depth, again.bit_depth);
    assert_eq!(negotiated.rate_control, again.rate_control);
    assert_eq!(negotiated.lookahead_frames, again.lookahead_frames);
}

// ---------------------------------------------------------------------------
// 5. SIMD temporal VSR
// ---------------------------------------------------------------------------

#[test]
fn simd_vsr_model_upscales_two_times_over_a_skip_connection() {
    let dir = ScratchDir::new("sr-model");
    let model_path = write_mini_model(dir.path());
    let model = SrModel::load(&model_path).expect("the mini model loads");
    assert_eq!(model.scale, 2);
    assert_eq!(model.out_channels, 3);
    let kernel = model.kernel_plan();
    assert_eq!(kernel.in_channels, 3);
    assert_eq!(kernel.out_channels, 3);
    assert_eq!(kernel.scale, 2);
    assert_eq!(kernel.layers.len(), 1);

    // A deterministic two-colour checker.
    let (w, h) = (8usize, 6usize);
    let rgb: Vec<u8> = (0..w * h)
        .flat_map(|i| {
            let x = i % w;
            let y = i / w;
            if (x + y) % 2 == 0 {
                [30u8, 200, 90]
            } else {
                [210, 40, 160]
            }
        })
        .collect();

    let float_out = model
        .upscale_rgb24(&rgb, w, h, w * 2, h * 2)
        .expect("the float run");
    let int_out = model
        .upscale_rgb24_int8(&rgb, w, h, w * 2, h * 2)
        .expect("the integer run");
    assert_eq!(float_out.len(), w * 2 * h * 2 * 3);
    assert_eq!(int_out.len(), float_out.len());

    // The zero-weight model is an exact two times nearest neighbour: every
    // 2x2 output block carries its source pixel.
    for y in 0..h {
        for x in 0..w {
            let at = (y * w + x) * 3;
            let source = [rgb[at], rgb[at + 1], rgb[at + 2]];
            for oy in 0..2 {
                for ox in 0..2 {
                    let out_at = ((y * 2 + oy) * w * 2 + (x * 2 + ox)) * 3;
                    assert_eq!(float_out[out_at..out_at + 3], source);
                    assert_eq!(int_out[out_at..out_at + 3], source);
                }
            }
        }
    }

    // The two executions agree on every sample, and the run is
    // deterministic.
    let worst = float_out
        .iter()
        .zip(int_out.iter())
        .map(|(a, b)| (i32::from(*a) - i32::from(*b)).unsigned_abs())
        .max()
        .unwrap_or(0);
    assert!(worst <= 1, "the executions differ by {worst} levels");
    let again = model
        .upscale_rgb24(&rgb, w, h, w * 2, h * 2)
        .expect("the float run again");
    assert_eq!(float_out, again);
}

#[test]
fn simd_vsr_temporal_accumulator_stabilises_a_flickering_sequence() {
    let (w, h) = (32usize, 24usize);
    let mut accumulator = TemporalAccumulator::new(0.75);
    let mut plain = Vec::new();
    let mut stable = Vec::new();
    for step in 0..12 {
        // The same scene, lit a little differently in every frame.
        let offset = [0i32, 4, -3, 2, -5, 6, -2, 3, -4, 1, -6, 5][step];
        let mut frame = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let base = (y * w + x) * 3;
                let edge = if x < w / 2 { 40 } else { 190 };
                frame[base] = (edge + offset).clamp(0, 255) as u8;
                frame[base + 1] = (edge + offset).clamp(0, 255) as u8;
                frame[base + 2] = (edge + offset).clamp(0, 255) as u8;
            }
        }
        let out = accumulator.accumulate(&frame, w, h);
        if step == 0 {
            // The first frame comes back untouched: there is nothing to
            // carry forward yet.
            assert_eq!(out, frame);
        }
        plain.push(frame);
        stable.push(out);
    }

    // The frame-to-frame change of the plain frames, and of the stabilised
    // frames: the stabiliser takes more than half of the flicker out.
    let mean_change = |frames: &[Vec<u8>]| -> f32 {
        let mut total = 0.0f32;
        let mut count = 0.0f32;
        for pair in frames.windows(2) {
            for (a, b) in pair[0].iter().zip(pair[1].iter()) {
                total += (*a as f32 - *b as f32).abs();
                count += 1.0;
            }
        }
        total / count.max(1.0)
    };
    let plain_change = mean_change(&plain);
    let stable_change = mean_change(&stable);
    assert!(
        stable_change < plain_change * 0.5,
        "the flicker was not taken out: {stable_change} against {plain_change}"
    );
}

#[test]
fn simd_vsr_engine_routes_and_describes_truthfully() {
    let dir = ScratchDir::new("sr-engine");
    let model_path = write_mini_model(dir.path());
    let plan = Plan::validate(16, 12, 32, 24).expect("the plan is valid");
    assert_eq!((plan.sw, plan.sh, plan.ow, plan.oh), (16, 12, 32, 24));
    let frame = synthetic_rgb(16, 12);

    // With weights, the built-in model takes the frame.
    let mut model_engine =
        UpscaleEngine::open("", Some(&model_path), plan, false, false).expect("model engine");
    assert_eq!(model_engine.route(), Route::Model);
    let out = model_engine.upscale_frame(&frame).expect("the model upscales");
    assert_eq!(out.len(), plan.out_bytes());
    let text = model_engine.describe();
    assert!(text.contains("built-in model"), "{text}");
    assert!(text.contains("temporal stabilisation on"), "{text}");
    assert!(text.contains("weights"), "{text}");

    // Without weights or a program, the software baseline takes the frame
    // and the honest report names it.
    let mut baseline = UpscaleEngine::open("", None, plan, false, false).expect("baseline engine");
    assert_eq!(baseline.route(), Route::Software);
    let out = baseline.upscale_frame(&frame).expect("the baseline upscales");
    assert_eq!(out.len(), plan.out_bytes());
    let text = baseline.describe();
    if let Some(backend) = baseline.enlargement_backend() {
        assert!(matches!(backend, "gpu" | "npu" | "dsp"));
        assert!(text.contains(&format!("2x enlargement ran on {backend}")), "{text}");
    } else {
        assert!(text.contains("software baseline"), "{text}");
        assert_eq!(out, upscale_rust::resample(&frame, &plan).unwrap());
    }
    assert!(text.contains("16x12 -> 32x24"), "{text}");

    // A frame of the wrong size is refused before any work is done.
    assert!(baseline.upscale_frame(&vec![0u8; 10]).is_err());

    #[cfg(unix)]
    {
        // With a backend program, the AI route is taken and the frames go
        // through it.
        let echo = script(
            dir.path(),
            "echo-backend",
            "#!/bin/sh\n# Ignore the four size arguments; copy frames through.\ncat\n",
        );
        let identity = Plan::validate(8, 6, 8, 6).expect("the plan is valid");
        let small = synthetic_rgb(8, 6);
        let mut backend =
            UpscaleEngine::open(echo.to_str().unwrap(), None, identity, false, false)
                .expect("backend engine");
        assert_eq!(backend.route(), Route::AiBackend);
        let out = backend.upscale_frame(&small).expect("the backend upscales");
        assert_eq!(out, small);
        assert!(backend.describe().contains("AI backend"));

        // A program that is not there does not block the frame. Nothing is
        // started, so the configured command is answered by the product's own
        // upscaler and the report names the command it was given. The
        // fall-through note belongs to the model route, which did not run
        // here, so no note may be carried.
        let mut missing = UpscaleEngine::open("no-such-program-anywhere", None, plan, false, false)
            .expect("missing engine");
        assert_eq!(missing.route(), Route::AiBackend);
        let out = missing.upscale_frame(&frame).expect("the fallback upscales");
        assert_eq!(out.len(), plan.out_bytes());
        let text = missing.describe();
        assert!(text.contains("AI backend"), "{text}");
        assert!(text.contains("no-such-program-anywhere"), "{text}");
        assert!(!text.contains("took the frame"), "{text}");
    }
}

#[test]
fn sr_topology_bounds_workers_by_cores_and_memory() {
    let topology = SrTopology {
        cores: 4,
        memory_ceiling_bytes: 1024 * 1024 * 1024,
    };
    // No work, no workers; one job, one worker.
    assert_eq!(topology.workers(0, 1_048_576), 0);
    assert_eq!(topology.workers(0, 0), 0);
    assert_eq!(topology.workers(1, 1_048_576), 1);
    // The cores bound the count, not the item count.
    assert_eq!(topology.workers(4, 1_048_576), 4);
    assert_eq!(topology.workers(8, 1_048_576), 4);

    // The memory ceiling bounds it too.
    let tight = SrTopology {
        cores: 8,
        memory_ceiling_bytes: 4 * 1024 * 1024,
    };
    assert_eq!(tight.workers(64, 1_048_576), 4);

    // It never falls below one while there is work to do.
    let tiny = SrTopology {
        cores: 8,
        memory_ceiling_bytes: 1024,
    };
    assert_eq!(tiny.workers(64, 1_048_576), 1);

    // The discovered topology is sane on any machine.
    let discovered = SrTopology::discover();
    assert!(discovered.cores >= 1);
    assert!(discovered.memory_ceiling_bytes > 0);
    assert_eq!(discovered.workers(0, 1), 0);
    assert!(discovered.workers(4, 1) >= 1);
}

// ---------------------------------------------------------------------------
// 6. DXCore / NPU scheduler
// ---------------------------------------------------------------------------

#[test]
fn npu_scheduler_routes_deterministically_and_relocates() {
    let devices = vec![
        DeviceProfile::accelerator(NpuEngine::Npu, FORMAT_INT8, 8u64 << 30, false),
        DeviceProfile::accelerator(NpuEngine::Vulkan, FORMAT_ALL, 4u64 << 30, false),
    ];
    let router = ComputeRouter::new(devices, standard_policy());

    // The quantized job lands on the neural path, the first engine that
    // carries it, and the same inputs always produce the same decision.
    let quantized = compute_request(int8_spec(8, 6, 0.5), int8_spec(8, 6, 0.25));
    let first = router.route(&quantized).expect("routes");
    assert_eq!(first.engine, NpuEngine::Npu);
    assert_eq!(first.per_sample_bytes, quantized.per_sample_bytes().unwrap());
    assert!(!first.preferred_honored);
    assert_eq!(first.budget_bytes, 4u64 << 30);
    assert!(first.batch >= 1 && first.batch <= 8);
    let second = router.route(&quantized).expect("routes");
    assert_eq!(first.describe(), second.describe());

    // The neural path carries quantized tensors only, so a half-precision
    // output falls through to the graphics-compute path.
    let half = router
        .route(&compute_request(int8_spec(8, 6, 0.5), fp16_spec(8, 6)))
        .expect("routes");
    assert_eq!(half.engine, NpuEngine::Vulkan);

    // A preferred engine is honored when it is eligible.
    let mut preferred = compute_request(int8_spec(8, 6, 0.5), int8_spec(8, 6, 0.25));
    preferred.preferred = Some(NpuEngine::Vulkan);
    let decision = router.route(&preferred).expect("routes");
    assert_eq!(decision.engine, NpuEngine::Vulkan);
    assert!(decision.preferred_honored);

    // A failure relocates the job to the next eligible engine, and the
    // relocation is recorded with its cause.
    let relocated = router
        .route_after_failure(&quantized, NpuEngine::Npu, RelocationCause::ExecutionFailed)
        .expect("relocates");
    assert_eq!(relocated.engine, NpuEngine::Vulkan);
    let relocation = relocated.relocated.expect("the relocation is recorded");
    assert_eq!(relocation.from, NpuEngine::Npu);
    assert_eq!(relocation.to, NpuEngine::Vulkan);
    assert_eq!(relocation.cause, RelocationCause::ExecutionFailed);

    // A budget that cannot hold one sample leaves no eligible engine, and
    // every engine says why it was passed over. The unmeasured pool
    // aggregate stands aside for the device's own measured memory, so the
    // device is made too small to hold a sample as well.
    let tiny = BudgetPolicy::new(
        ResourceMode::Standard,
        MemoryCapacity::new(64, 32, 0, 0, false),
    );
    let tight = ComputeRouter::new(
        vec![DeviceProfile::accelerator(NpuEngine::Npu, FORMAT_INT8, 64, false)],
        tiny,
    );
    match tight.route(&quantized) {
        Err(RouteError::NoEligibleEngine { skipped }) => {
            assert!(
                skipped.iter().any(|s| s.engine == NpuEngine::Cpu && s.reason == SkipReason::OverBudget),
                "the CPU baseline was not reported over budget: {skipped:?}"
            );
        }
        other => panic!("expected no eligible engine, got {other:?}"),
    }

    // The batch sizing is exact.
    assert_eq!(largest_batch(100, 350, 8), Some(3));
    assert_eq!(largest_batch(100, 50, 8), None);
    assert_eq!(largest_batch(0, 0, 4), Some(4));
    assert_eq!(largest_batch(100, 800, 8), Some(8));
}

#[test]
fn npu_scheduler_tiles_and_runs_the_cpu_fallback_deterministically() {
    let router = ComputeRouter::new(vec![], standard_policy());
    let scheduler = Scheduler::new(router, TileShape::new(8, 8).expect("tile"), 2);

    // A rank-three tensor is tiled over its two trailing dimensions; the
    // leading dimension is a slice count.
    let spec = TensorSpec::new(
        TensorShape::new(vec![3, 17, 19]),
        QuantizationDescriptor::int8(0.5).expect("quantization"),
    );
    let tiles = scheduler.tile_plan(&spec).expect("tiles");
    assert_eq!(tiles.columns, 3); // ceil(17 / 8)
    assert_eq!(tiles.rows, 3); // ceil(19 / 8)
    assert_eq!(tiles.slices, 3);
    assert_eq!(tiles.tiles_per_sample, 27); // 3 slices of a 3 by 3 grid
    assert_eq!(tiles.halo, 2);
    assert_eq!(tiles.tile, TileShape::new(8, 8).expect("tile"));

    // The full plan carries the job through to the dispatch count.
    let job = compute_request(int8_spec(8, 6, 0.5), fp16_spec(8, 6));
    let execution = scheduler.plan(&job).expect("plans");
    assert_eq!(execution.job, job.id);
    assert_eq!(execution.tiles.columns, 1); // ceil(8 / 8)
    assert_eq!(execution.tiles.rows, 1); // ceil(6 / 8)
    assert_eq!(execution.total_dispatches, u64::from(execution.batch) * 1);
    assert!(!execution.describe().is_empty());

    // The CPU fallback converts samples deterministically: the same input
    // always produces the same output, and two identical samples convert
    // alike. The target is the job's own output quantization.
    let to = QuantizationDescriptor::float16();
    let sample: Vec<u8> = (0..8 * 6).map(|i| ((i * 37) % 251) as i8 as u8).collect();
    let first = scheduler
        .run_cpu_fallback(&job, &[sample.clone(), sample.clone()], &to)
        .expect("fallback");
    let second = scheduler
        .run_cpu_fallback(&job, &[sample.clone(), sample.clone()], &to)
        .expect("fallback");
    assert_eq!(first.len(), 2);
    assert_eq!(first[0], first[1]);
    assert_eq!(first, second);
    assert_eq!(first[0].len(), job.output.bytes().expect("bytes") as usize);
    // A sample of the wrong size is refused.
    assert!(scheduler
        .run_cpu_fallback(&job, &[vec![0u8; 7]], &to)
        .is_err());
}

#[cfg(target_os = "linux")]
#[test]
fn npu_scheduler_maps_the_operating_systems_adapters() {
    let policy = standard_policy();
    let npu = os_accelerator(Kind::Npu, ComputePreference::HighPerformance, false, 8u64 << 30);
    let gpu = os_accelerator(Kind::Gpu, ComputePreference::HighPerformance, true, 8u64 << 30);
    let idle = os_accelerator(Kind::Gpu, ComputePreference::HighPerformance, false, 8u64 << 30);

    // The report maps onto the product engines: a neural processor drives
    // the quantized path, a graphics device exposed for compute work drives
    // the graphics-compute path, and one that is not exposed for compute
    // work makes no engine.
    assert_eq!(engine_for(&npu), Some(NpuEngine::Npu));
    assert_eq!(engine_for(&gpu), Some(NpuEngine::Graphics));
    assert_eq!(engine_for(&idle), None);

    // The router over the operating system report routes the quantized job
    // to the neural path and the half-precision job to the graphics path.
    let router = ComputeRouter::from_os_report(&[npu, gpu], policy);
    let half = router
        .route(&compute_request(int8_spec(8, 6, 0.5), fp16_spec(8, 6)))
        .expect("routes");
    assert_eq!(half.engine, NpuEngine::Graphics);
    let quantized = router
        .route(&compute_request(int8_spec(8, 6, 0.5), int8_spec(8, 6, 0.25)))
        .expect("routes");
    assert_eq!(quantized.engine, NpuEngine::Npu);

    // A machine without accelerators keeps the CPU baseline, and the report
    // says why the other engines were passed over.
    let bare = ComputeRouter::from_os_report(&[], policy);
    let decision = bare
        .route(&compute_request(int8_spec(8, 6, 0.5), fp16_spec(8, 6)))
        .expect("routes");
    assert_eq!(decision.engine, NpuEngine::Cpu);
    assert!(
        decision
            .skipped
            .iter()
            .any(|s| s.engine == NpuEngine::Npu && s.reason == SkipReason::NotPresent)
    );

    // The system's compute preference puts the discrete adapter ahead of
    // the integrated one.
    let integrated = os_accelerator(Kind::Gpu, ComputePreference::MinimumPower, true, 1u64 << 30);
    let discrete = os_accelerator(Kind::Gpu, ComputePreference::HighPerformance, true, 8u64 << 30);
    let profiles = device_profiles(&[integrated, discrete]);
    assert_eq!(profiles.len(), 2);
    assert_eq!(profiles[0].device_bytes, 8u64 << 30);

    // The scheduler built over the operating system report never panics and
    // always lands somewhere.
    let scheduler = Scheduler::from_operating_system(policy, TileShape::new(16, 16).unwrap(), 0);
    let plan = scheduler
        .plan(&compute_request(int8_spec(8, 6, 0.5), fp16_spec(8, 6)))
        .expect("a plan");
    assert_eq!(plan.job, 7);
    assert!(!plan.describe().is_empty());

    // The real machine's report reads without failing; every accelerator it
    // names carries a device and maps onto an engine or none.
    for accelerator in os_accelerators() {
        assert!(!accelerator.device.name.is_empty());
        match accelerator.device.kind {
            Kind::Npu => {
                assert_eq!(engine_for(&accelerator), Some(NpuEngine::Npu));
            }
            Kind::Gpu if accelerator.compute => {
                assert!(engine_for(&accelerator).is_some());
            }
            Kind::Gpu => {
                assert_eq!(engine_for(&accelerator), None);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 7. Multi-monitor capture geometry
// ---------------------------------------------------------------------------

#[test]
fn capture_geometry_resolves_focus_region_and_physical_size() {
    let monitors = vec![
        monitor(0, 0, 0, 1920, 1080, true, 100),
        monitor(1, 1920, 0, 2560, 1440, false, 150),
        monitor(2, -1280, 200, 1280, 720, false, 125),
    ];

    // Focus resolution: auto detect follows whichever monitor plays video,
    // which is no single monitor; primary and index resolve to positions;
    // an index past the end or an empty desk is refused.
    assert_eq!(resolve_focus(&MonitorFocus::AutoDetect, &monitors).unwrap(), None);
    assert_eq!(resolve_focus(&MonitorFocus::Primary, &monitors).unwrap(), Some(0));
    assert_eq!(resolve_focus(&MonitorFocus::Index(1), &monitors).unwrap(), Some(1));
    assert!(resolve_focus(&MonitorFocus::Index(3), &monitors).is_err());
    assert!(resolve_focus(&MonitorFocus::Primary, &[]).is_err());
    assert!(resolve_focus(&MonitorFocus::Index(0), &[]).is_err());

    // A pinned focus captures that monitor; auto detect captures the union
    // of every monitor.
    let pinned = resolve_capture_region(&MonitorFocus::Index(1), &monitors).expect("region");
    assert_eq!(pinned, CaptureRect::new(1920, 0, 2560, 1440));
    let union = resolve_capture_region(&MonitorFocus::AutoDetect, &monitors).expect("region");
    assert_eq!(union, CaptureRect::new(-1280, 0, 5760, 1440));

    // A saved display ID and the recorder's indexed focus must agree on physical pixels.
    let displays: Vec<_> = monitors
        .iter()
        .map(|m| capture_select::DisplayRecord::from_monitor_with_logical(m, m.index, false))
        .collect();
    let source = capture_select::SourceSelection::DisplayId(monitors[1].id.clone());
    let selected = capture_select::resolve_selection(&source, &displays, &[], None, true).unwrap();
    assert_eq!(selected.grab, pinned);
    assert_eq!(resolve_capture_region(&selected.focus, &monitors).unwrap(), pinned);

    // Capture dimensions follow the DPI awareness: a DPI-aware process
    // captures the logical size, and a non-aware one the scaled size. Odd
    // extents are rounded down to even, as every encoder plane requires.
    let scaled_monitor = &monitors[1];
    assert_eq!(capture_dimensions(scaled_monitor, true), (2560, 1440));
    assert_eq!(capture_dimensions(scaled_monitor, false), (3840, 2160));
    let odd = monitor(3, 0, 0, 101, 99, false, 100);
    assert_eq!(capture_dimensions(&odd, true), (100, 98));

    // The physical region dimensions follow the dominant monitor's scale.
    let region = CaptureRect::new(1920, 0, 2560, 1440);
    assert_eq!(physical_region_dimensions(&region, &monitors, false), (3840, 2160));
    assert_eq!(physical_region_dimensions(&region, &monitors, true), (2560, 1440));
    // A region no monitor overlaps falls back to the unscaled size.
    let alone = CaptureRect::new(9000, 9000, 640, 480);
    assert_eq!(physical_region_dimensions(&alone, &monitors, false), (640, 480));

    // The rectangle primitives the geometry is built on.
    let a = Rect::new(0, 0, 100, 100);
    let b = Rect::new(50, 50, 100, 100);
    assert_eq!(a.intersection(&b).unwrap(), Rect::new(50, 50, 50, 50));
    assert_eq!(a.intersection(&Rect::new(200, 200, 10, 10)), None);
    assert!(a.contains(99, 99));
    assert!(!a.contains(100, 99));
    assert!(!a.contains(-1, 0));
    assert_eq!(Rect::new(1, 1, 101, 99).even(), Rect::new(1, 1, 100, 98));
    assert_eq!(a.area(), 10_000);
    assert_eq!(a.clamp_to(&b).unwrap(), Rect::new(50, 50, 50, 50));
    assert_eq!(a.inset(10), Rect::new(10, 10, 80, 80));
}

#[test]
fn multi_monitor_enumeration_reports_sane_geometry() {
    // The capability report is honest about what the platform can and
    // cannot do.
    let capabilities = capture_capabilities();
    #[cfg(target_os = "linux")]
    {
        assert_eq!(capabilities.platform, "linux");
        assert!(capabilities.monitor_enumeration);
        assert!(capabilities.region_capture);
        assert!(capabilities.camera_capture);
        assert!(capabilities.sdi);
        assert!(capabilities.keep_awake);
        assert!(!capabilities.window_enumeration);
        assert!(!capabilities.microphone_capture);
        assert!(!capabilities.dpi_awareness);
    }

    // Enumeration is headless-safe: a machine without a display reports no
    // monitors rather than failing, and every reported monitor carries
    // sane geometry.
    let monitors = enumerate_monitors();
    for (position, info) in monitors.iter().enumerate() {
        assert_eq!(info.index, position);
        assert!(!info.id.is_empty());
        assert!(!info.name.is_empty());
        assert!(info.bounds.width > 0 && info.bounds.height > 0);
        assert!(info.scale_percent >= 50 && info.scale_percent <= 500);
    }

    // The DPI-to-scale mapping the geometry runs on.
    assert_eq!(scale_from_dpi(96), 100);
    assert_eq!(scale_from_dpi(120), 125);
    assert_eq!(scale_from_dpi(144), 150);
    assert_eq!(scale_from_dpi(72), 75);
    assert_eq!(scale_from_dpi(0), 50);
    assert_eq!(scale_from_dpi(10_000), 500);
}

#[test]
fn production_virtual_camera_wiring_validates_inputs_and_returns_receipts() {
    let _guard = LIVE_VCAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    disc_library::streaming_outputs::reset_live_vcam_ring();
    // Invalid geometry and truncated BGRA payloads must truthfully fail, never silently succeed.
    assert!(
        disc_library::streaming_outputs::publish_live_recorder_vcam_frame(0, 0, 180, 30, 0, &[])
            .is_err(),
        "zero width must return an error"
    );
    assert!(
        disc_library::streaming_outputs::publish_live_recorder_vcam_frame(
            0,
            64,
            36,
            30,
            0,
            &[0u8; 16],
        )
        .is_err(),
        "truncated BGRA payload must return an error"
    );

    let bgra = vec![0x80u8; 64 * 36 * 4];
    let r1 = disc_library::streaming_outputs::publish_live_recorder_vcam_frame(
        0, 64, 36, 30, 0, &bgra,
    )
    .expect("valid production virtual camera frame publishes");
    assert!(r1.accepted);
    assert_eq!(r1.frames_published, 1);
    assert_eq!(r1.ring_depth, 1);
    assert_eq!(r1.width, 64);
    assert_eq!(r1.height, 36);

    let r2 = disc_library::streaming_outputs::publish_live_recorder_vcam_frame(
        1, 64, 36, 30, 33, &bgra,
    )
    .expect("second frame publishes to the same shared production ring");
    assert_eq!(r2.frames_published, 2);
    assert_eq!(r2.ring_depth, 2);
    let last = disc_library::streaming_outputs::live_recorder_vcam_last_receipt()
        .expect("last receipt recorded");
    assert_eq!(last.frames_published, 2);
    assert_eq!(last.pts_ms, 33);
    disc_library::streaming_outputs::reset_live_vcam_ring();
}

#[test]
fn av1_mp4_transcode_and_lossless_remux_end_to_end() {
    let dir = media_pipeline::scratch_dir("av1-convert-e2e", "mp4");
    let src_mp4 = dir.join("input_av1.mp4");
    let transcoded_mp4 = dir.join("transcoded_h264.mp4");
    let remuxed_mp4 = dir.join("remuxed_av1.mp4");

    let (w, h) = (128usize, 128usize);
    let mut enc = media_pipeline::av1::RealAv1Encoder::new(w, h, 30, 16, 1);
    let y0: Vec<u8> = (0..(w * h)).map(|i| (40 + (i % 160)) as u8).collect();
    let y1: Vec<u8> = (0..(w * h)).map(|i| (56 + ((i * 3) % 150)) as u8).collect();
    let uv = vec![128u8; (w / 2) * (h / 2)];
    let tu0 = enc.encode_yuv420p(&y0, &uv, &uv, true, true, 0xFF).unwrap();
    let tu1 = enc.encode_yuv420p(&y1, &uv, &uv, false, true, 1 << 1).unwrap();

    let mut writer = media_pipeline::mp4::Mp4Writer::create(
        &src_mp4,
        w as u32,
        h as u32,
        30,
        &media_pipeline::MediaTags::default(),
        &[],
    )
    .expect("create AV1 input MP4");
    writer.set_video_codec(*b"av01", *b"av1C", enc.av1c_record());
    writer.write_video_sample(&tu0, true).unwrap();
    writer.write_video_sample(&tu1, false).unwrap();
    writer.finish().unwrap();

    // 1. Source probe identifies AV1.
    let info = media_pipeline::source::probe(&src_mp4).expect("probe AV1 MP4");
    assert_eq!(info.video, media_pipeline::source::VIDEO_AV1);
    assert_eq!(info.size, (w as u32, h as u32));

    // 2. Normal transcode path (used by --convert) decodes AV1 and writes valid H.264 MP4.
    let mut progress = |_p: f32| Ok(());
    let mut req = media_pipeline::EncodeRequest {
        source: &src_mp4,
        output: &transcoded_mp4,
        height: 0,
        bitrate_kbps: 800,
        tags: media_pipeline::MediaTags::default(),
        chapters: Vec::new(),
        cleanup: media_pipeline::cleanup::Cleanup::default(),
        deinterlace: None,
        resampler: media_pipeline::scale::Resampler::Lanczos,
        frame_rate: None,
        target: None,
        pad: None,
        detail: false,
        grain: None,
        audio_stream: None,
        audio_out: None,
        neural: None,
        reframe: None,
        picture_hook: None,
        progress: &mut progress,
    };
    let summary = media_pipeline::transcode(&mut req).expect("AV1 MP4 transcode succeeds");
    assert!(summary.contains("2 pictures"), "unexpected summary: {summary}");
    let decoded = media_pipeline::analysis::decode_video(&transcoded_mp4)
        .expect("transcoded output decodes cleanly");
    assert_eq!(decoded.frames.len(), 2);
    assert_eq!((decoded.width, decoded.height), (w, h));

    // 3. Lossless remux preserves av01 / av1C codec identity.
    let mut remux_progress = |_p: f32| Ok(());
    let mut remux_req = media_pipeline::EncodeRequest {
        source: &src_mp4,
        output: &remuxed_mp4,
        height: 0,
        bitrate_kbps: 0,
        tags: media_pipeline::MediaTags::default(),
        chapters: Vec::new(),
        cleanup: media_pipeline::cleanup::Cleanup::default(),
        deinterlace: None,
        resampler: media_pipeline::scale::Resampler::Lanczos,
        frame_rate: None,
        target: None,
        pad: None,
        detail: false,
        grain: None,
        audio_stream: None,
        audio_out: None,
        neural: None,
        reframe: None,
        picture_hook: None,
        progress: &mut remux_progress,
    };
    media_pipeline::remux(&mut remux_req).expect("AV1 MP4 lossless remux succeeds");
    let remux_tracks = media_pipeline::mp4::read_tracks(&remuxed_mp4).unwrap();
    let remux_video = remux_tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!(remux_video.codec, "av01");
    let remux_decoded = media_pipeline::analysis::decode_video(&remuxed_mp4)
        .expect("remuxed AV1 MP4 decodes cleanly");
    assert_eq!(remux_decoded.frames.len(), 2);

    let _ = fs::remove_dir_all(&dir);
}

#[cfg(windows)]
#[test]
fn pipeline_e2e_wires_real_ad_breaks_tracker_into_studio_recorder() {
    use screen_capture::analysis::FrameAnalysisConfig;
    use screen_capture::frame::Frame;
    use screen_capture::studio::recorder::{AdSkipDebounceConfig, LiveAdSkipTracker};
    use settings_registry::{SettingValue, SettingsRegistry};

    let mut reg = SettingsRegistry::new();
    reg.set_user("ad_breaks.stream_chunk_bytes", SettingValue::Int(16_777_216))
        .unwrap();
    reg.set_user("ad_breaks.audio_working_bytes", SettingValue::Int(4_194_304))
        .unwrap();
    let offline = ad_breaks::thresholds_from_registry(Some(&reg));
    assert_eq!(offline.stream_chunk_bytes, 16_777_216);
    assert_eq!(offline.audio_working_bytes, 4_194_304);

    let mut tracker = LiveAdSkipTracker::with_thresholds(
        AdSkipDebounceConfig {
            enter_frames: 2,
            resume_frames: 2,
        },
        FrameAnalysisConfig::default(),
        offline,
        true,
        true,
    );
    let make_frame = |r: u8, g: u8, b: u8| {
        let mut bgra = Vec::with_capacity(64 * 48 * 4);
        for _ in 0..(64 * 48) {
            bgra.extend_from_slice(&[b, g, r, 255]);
        }
        Frame {
            width: 64,
            height: 48,
            bgra,
            pts_ms: 0,
        }
    };
    let mut markers = Vec::new();
    let prog = make_frame(70, 90, 80);
    let _ = tracker.observe_frame(&prog, None, None, 0, &mut markers);
    assert!(!tracker.in_ad_break());
    let bright_ad_a = make_frame(250, 20, 220);
    let bright_ad_b = make_frame(20, 250, 220);
    let _ = tracker.observe_frame(&bright_ad_a, Some(&prog), None, 33, &mut markers);
    let (_, gate) = tracker.observe_frame(&bright_ad_b, Some(&bright_ad_a), None, 66, &mut markers);
    assert_eq!(gate, Some(true));
    assert!(tracker.in_ad_break());
    assert!(tracker.ads_skipped_frames() >= 1);
}

#[test]
fn pipeline_e2e_planner_exposes_live_loudness_normalizer_and_readings() {
    let settings = planner::LiveLoudnessSettings {
        target_lufs: -23.0,
        ceiling_dbtp: -1.0,
        response_ms: 200.0,
        bypass: false,
        channel_positions: None,
        render_context: None,
    };
    let rate = 48_000u32;
    let channels = 2usize;
    let mut normalizer = planner::LiveLoudnessNormalizer::new(settings.clone(), channels, rate).unwrap();

    // Feed multiple 400 ms momentary blocks of a quiet 1 kHz stereo sine (~-36 LUFS)
    // and confirm the normalizer lifts loudness toward -23 LUFS while staying under -1 dBTP.
    let block_frames = (rate as usize * 400) / 1000;
    let mut reading = planner::LiveLoudnessReading::default();
    let mut phase = 0usize;
    for _ in 0..8 {
        let mut buf = Vec::with_capacity(block_frames * channels);
        for _ in 0..block_frames {
            let s = (2.0 * std::f64::consts::PI * 1000.0 * (phase as f64) / (rate as f64)).sin()
                * (32768.0 * 0.02);
            buf.push(s);
            buf.push(s);
            phase += 1;
        }
        reading = normalizer.process(&mut buf, channels, rate).unwrap();
    }
    let input_lufs = reading.input_lufs.expect("input LUFS reading populated");
    let output_lufs = reading.output_lufs.expect("output LUFS reading populated");
    let output_peak = reading
        .output_peak_dbtp
        .expect("output true-peak reading populated");
    assert!(!reading.bypass);
    assert!(
        output_lufs > input_lufs + 5.0,
        "quiet tone must be lifted toward target: in={input_lufs:.2} out={output_lufs:.2}"
    );
    assert!(
        (output_lufs - (-23.0)).abs() <= 2.5,
        "output LUFS must converge near target -23.0: got {output_lufs:.2}"
    );
    assert!(
        output_peak <= -0.9,
        "output true peak must respect -1.0 dBTP ceiling: got {output_peak:.2}"
    );

    // Bypass passes samples through unmodified while preserving live meter readings.
    let mut bypass_settings = settings;
    bypass_settings.bypass = true;
    normalizer.set_settings(bypass_settings).unwrap();
    let mut dry = Vec::with_capacity(block_frames * channels);
    for i in 0..block_frames {
        let s = (2.0 * std::f64::consts::PI * 1000.0 * (i as f64) / (rate as f64)).sin()
            * (32768.0 * 0.02);
        dry.push(s);
        dry.push(s);
    }
    let original = dry.clone();
    let bypass_reading = normalizer.process(&mut dry, channels, rate).unwrap();
    assert!(bypass_reading.bypass);
    assert_eq!(dry, original, "bypass must preserve samples verbatim");
}

#[test]
fn pipeline_e2e_resolves_studio_compositor_surface_and_blend_modes() {
    assert_eq!(
        studio_compositor::BlendMode::parse("normal"),
        Some(studio_compositor::BlendMode::Normal)
    );
    let work = studio_compositor::surface::Render::new(None);
    let surface = studio_compositor::surface::Surface::new(&work, 4, 4, [0.25, 0.5, 0.75, 1.0])
        .expect("studio_compositor surface allocates cleanly");
    assert_eq!(surface.width, 4);
    assert_eq!(surface.height, 4);
}
