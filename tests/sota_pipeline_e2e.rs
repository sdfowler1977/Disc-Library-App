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
use disc_library::denoise_grain;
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
//! process. No stage spawns `ffmpeg` or `ffprobe`; the codecs below are owned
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
    mod aac_lc;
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
    #[path = "../../src/media_pipeline/h264.rs"]
    pub mod h264;
    #[path = "../../src/media_pipeline/h264_cabac.rs"]
    mod h264_cabac;
    #[path = "../../src/media_pipeline/h264_deblock.rs"]
    mod h264_deblock;
    #[path = "../../src/media_pipeline/legacy.rs"]
    pub mod legacy;
    #[path = "../../src/media_pipeline/metadata.rs"]
    pub mod metadata;
    #[path = "../../src/media_pipeline/mp4.rs"]
    pub mod mp4;
    #[path = "../../src/media_pipeline/mpeg2.rs"]
    pub mod mpeg2;
    #[path = "../../src/media_pipeline/mux.rs"]
    pub mod mux;
    #[path = "../../src/media_pipeline/picture_clock.rs"]
    pub mod picture_clock;
    #[path = "../../src/media_pipeline/profile.rs"]
    pub mod profile;
    #[path = "../../src/media_pipeline/ps.rs"]
    pub mod ps;
    #[path = "../../src/media_pipeline/quality.rs"]
    pub mod quality;
    #[path = "../../src/media_pipeline/scale.rs"]
    pub mod scale;
    #[path = "../../src/media_pipeline/transport.rs"]
    pub mod transport;
    #[path = "../../src/media_pipeline/source.rs"]
    pub mod source;
    #[path = "../../src/media_pipeline/types.rs"]
    pub mod types;
    #[cfg(test)]
    #[path = "../../src/media_pipeline/tests.rs"]
    mod tests;

// The capture tree's footage decoder takes this one through the pipeline
// root; on this platform pair only the Windows capture tree reaches it.
#[cfg(windows)]
pub(crate) use aac_lc::decode_audio;
pub use source::{probe, SourceKind};
pub use types::{MarkerSpan, MediaTags};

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

type R<T> = Result<T, String>;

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
    let (width, source_height) = size;
    if width < 16 || source_height < 16 || width > 8192 || source_height > 4320 {
        return Err("Unsupported picture size".into());
    }
    if height == 0 {
        return Ok((width & !1, source_height & !1));
    }
    let aspect = f64::from(width) / f64::from(source_height);
    if !(0.25..=4.0).contains(&aspect) {
        return Err("Invalid aspect ratio".into());
    }
    let even = |x: f64| (x * 0.5).round() as u32 * 2;
    let out_height = f64::from(height).min(f64::from(height) * 16.0 / 9.0 / aspect);
    Ok((even(out_height * aspect), even(out_height)))
}

/// The output picture size for a request.
///
/// A request that names the size it wants is taken at its word. Otherwise the
/// size follows from the output height and the shape of the source.
fn output_size(request: &EncodeRequest, source: (u32, u32)) -> R<(u32, u32)> {
    match request.target {
        Some((width, height)) => {
            if width < 16 || height < 16 || width > 8192 || height > 4320 {
                return Err("Unsupported picture size".into());
            }
            Ok((width & !1, height & !1))
        }
        None => target_size(source, request.height),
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
        Some((width, height)) if width > scaled.0 && height > scaled.1 => (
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
}

impl<'a> PictureState<'a> {
    fn new(detail: bool, grain: Option<grain_dither::Settings>, neural: Option<&'a mut dyn FnMut(&[u8], usize, usize, usize, usize) -> R<Vec<u8>>>) -> Self {
        Self {
            temporal: cleanup::TemporalState::default(),
            detail: crate::detail::Filter::default(),
            detail_enabled: detail,
            grain,
            neural,
        }
    }
}

/// The pictures that are ready to be encoded.
///
/// When the source is interlaced the pictures are held one back, because the
/// field that comes second in a picture can only be rebuilt once the picture
/// after it is known.
struct Pictures {
    deinterlacer: Option<deinterlace::Deinterlacer>,
}

impl Pictures {
    fn new(parity: Option<deinterlace::Parity>) -> Self {
        Self {
            deinterlacer: parity.map(deinterlace::Deinterlacer::new),
        }
    }

    /// Give the pictures a decoded picture and take back the picture that is
    /// ready to be encoded.
    fn push(&mut self, picture: mpeg2::DecodedFrame) -> Option<(Vec<u8>, Vec<u8>, Vec<u8>, usize, usize)> {
        let width = picture.width;
        let height = picture.height;
        match &mut self.deinterlacer {
            Some(deinterlacer) => deinterlacer
                .push(
                    picture.y,
                    picture.cb,
                    picture.cr,
                    width,
                    height,
                    picture.top_field_first,
                )
                .map(|out| (out.y, out.cb, out.cr, out.width, out.height)),
            None => Some((picture.y, picture.cb, picture.cr, width, height)),
        }
    }
}

/// Clean up a decoded picture and bring it to the output size.
///
/// The clean-up runs at the size of the source, because that is where the
/// blocking and the noise are. The picture is then scaled to the output
/// size.
fn prepare(
    luma_in: &[u8],
    cb_in: &[u8],
    cr_in: &[u8],
    source_width: usize,
    source_height: usize,
    width: usize,
    height: usize,
    pad: Option<(usize, usize)>,
    topology: &ComputeTopology,
    cleanup: &cleanup::Cleanup,
    resampler: scale::Resampler,
    state: &mut PictureState,
) -> R<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    let cleaned = cleanup::clean(
        cleanup,
        luma_in,
        cb_in,
        cr_in,
        source_width,
        source_height,
        &mut state.temporal,
    );
    let mut luma = cleaned.luma;
    let cb = cleaned.cb;
    let cr = cleaned.cr;
    if state.detail_enabled {
        // The detail filter works on a picture with the chroma packed behind
        // the luma, so the planes are joined for it and split apart again.
        let luma_len = source_width * source_height;
        let mut buffer = vec![0u8; luma_len * 3 / 2];
        buffer[..luma_len].copy_from_slice(&luma);
        if state
            .detail
            .process(&mut buffer, source_width, source_height)
            .is_ok()
        {
            luma.copy_from_slice(&buffer[..luma_len]);
        }
    }
    if let Some(neural) = state.neural.as_mut() {
        // The neural engine works in colour, so the picture is turned into
        // colour for it and turned back again afterwards. The picture it
        // returns sets the size of the output.
        let rgb = color::yuv420p_to_rgb24(&luma, &cb, &cr, source_width, source_height)?;
        let raised = neural(&rgb, source_width, source_height, width, height)?;
        let (ny, ncb, ncr) = color::rgb24_to_yuv420p(&raised, width, height)?;
        return Ok((ny, ncb, ncr));
    }
    let (luma, cb, cr) = if source_width == width && source_height == height {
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
    // The scale quantises the picture a second time at the size it is
    // delivered at, and the clean-up debander ran on the grid of the source.
    // The delivery-size pass breaks up the banding that second quantisation
    // leaves before the picture is fitted into its frame.
    let (luma, cb, cr) = match state.grain.take() {
        Some(settings) => break_up_bands(width, height, &luma, &cb, &cr, &settings)?,
        None => (luma, cb, cr),
    };
    match pad {
        Some((padded_width, padded_height))
            if padded_width > width && padded_height > height =>
        {
            Ok(pad_picture(&luma, &cb, &cr, width, height, padded_width, padded_height))
        }
        _ => Ok((luma, cb, cr)),
    }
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
    for row in 0..height {
        let from = row * width;
        let to = (row + offset_y) * padded_width + offset_x;
        padded_luma[to..to + width].copy_from_slice(&luma[from..from + width]);
    }
    let chroma_width = padded_width / 2;
    let chroma_height = padded_height / 2;
    let mut padded_cb = vec![128u8; chroma_width * chroma_height];
    let mut padded_cr = vec![128u8; chroma_width * chroma_height];
    let source_chroma_width = width / 2;
    let source_chroma_height = height / 2;
    let chroma_x = offset_x / 2;
    let chroma_y = offset_y / 2;
    for row in 0..source_chroma_height {
        let from = row * source_chroma_width;
        let to = (row + chroma_y) * chroma_width + chroma_x;
        padded_cb[to..to + source_chroma_width].copy_from_slice(&cb[from..from + source_chroma_width]);
        padded_cr[to..to + source_chroma_width].copy_from_slice(&cr[from..from + source_chroma_width]);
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
    if video.codec != "avc1" {
        return Err("The file does not hold H.264 video".into());
    }
    let mut decoder = BaselineH264Decoder::from_avcc(&video.avcc_record)?;
    let mut file = std::fs::File::open(source).map_err(|e| format!("Cannot read the file: {e}"))?;
    let mut samples: Vec<u8> = Vec::new();
    let mut taken = 0usize;
    let mut index = 0usize;
    for sample_index in 0..video.sizes.len() {
        let sample = mp4::read_sample(&mut file, video, sample_index)?;
        let frame = decoder.decode_avcc_sample(&sample)?;
        index += 1;
        if step > 1 && index % step == 0 {
            continue;
        }
        measure_block(&mut samples, &frame.y, frame.width, frame.height);
        taken += 1;
        if taken >= frames.max(1) || samples.len() >= 320 * 240 * 4 * 4 {
            break;
        }
    }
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
    let kind = source::detect(request.source)?;
    match kind {
        SourceKind::ProgramStream => encode_program_stream(request),
        SourceKind::Mpeg2Elementary => encode_mpeg2_elementary(request),
        SourceKind::Mp4 => remux_mp4(request),
        SourceKind::TransportStream | SourceKind::Matroska | SourceKind::Avi | SourceKind::Asf => {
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

/// Copy a finished movie into a new file without changing it.
///
/// The samples are carried across unchanged, so nothing is re-encoded and no
/// generation loss is added. The soundtrack is copied as it stands, so it
/// stays bit exact.
pub fn remux(request: &mut EncodeRequest) -> R<String> {
    let kind = source::detect(request.source)?;
    match kind {
        SourceKind::Mp4 => remux_mp4(request),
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
    let kind = source::detect(request.source)?;
    match kind {
        SourceKind::Mp4 => encode_movie(request),
        SourceKind::ProgramStream => encode_program_stream(request),
        SourceKind::Mpeg2Elementary => encode_mpeg2_elementary(request),
        SourceKind::TransportStream | SourceKind::Matroska | SourceKind::Avi | SourceKind::Asf => {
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
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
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
fn encode_program_stream(request: &mut EncodeRequest) -> R<String> {
    let stream_info = PsDemuxer::probe(request.source)?;
    if !stream_info.has_video {
        return Err("The program stream has no video".into());
    }
    let fps = frame_rate(request.frame_rate.unwrap_or(stream_info.fps));
    let (scaled_width, scaled_height) =
        output_size(request, (stream_info.width, stream_info.height))?;
    let ((width, height), pad) = padded_size(request, (scaled_width, scaled_height));
    let mut demuxer = PsDemuxer::open(request.source)?;
    if let Some(stream) = request.audio_stream {
        demuxer = demuxer.only_audio(stream);
    }
    let total = std::fs::metadata(request.source)
        .map(|m| m.len())
        .unwrap_or(0)
        .max(1);

    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut encoder = RealH264Encoder::with_config(H264EncoderConfig::new(
        width as usize,
        height as usize,
        fps,
        request.bitrate_kbps.max(200),
    ));
    let tags = metadata::playback_tags(&request.tags);
    let mut writer = Mp4Writer::create(
        request.output,
        width,
        height,
        fps,
        &tags,
        &request.chapters,
    )?;
    writer.set_video_config(encoder.avcc_record());
    let audio_track = if stream_info.has_ac3 {
        Some(writer.add_audio(AudioTrackSpec::ac3(
            "English",
            *b"eng",
            stream_info.sample_rate.max(1),
            stream_info.channels.max(1),
        )))
    } else {
        None
    };

    let mut reader = Mpeg2Reader::new();
    let mut state = PictureState::new(request.detail, request.grain.clone(), request.neural.take());
    let mut pictures = Pictures::new(request.deinterlace);
    let mut audio_pending: Vec<u8> = Vec::new();
    let mut audio_file = match request.audio_out {
        Some(path) => Some(
            std::fs::File::create(path).map_err(|e| format!("Cannot write the sound track: {e}"))?,
        ),
        None => None,
    };
    let mut frame_index = 0u64;
    let mut pictures_written = 0u64;

    loop {
        let Some(chunk) = demuxer.next_chunk()? else {
            break;
        };
        match chunk.kind {
            EsKind::Video => {
                reader.push(&chunk.data);
                loop {
                    let decoded = reader.next_pictures()?;
                    if decoded.is_empty() {
                        break;
                    }
                    for picture in decoded {
                        let Some((luma, cb, cr, source_width, source_height)) =
                            pictures.push(picture)
                        else {
                            continue;
                        };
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
                        let pts_us = frame_index * 1_000_000 / u64::from(fps.max(1));
                        let (sample, _receipt) =
                            encoder.encode_yuv420p(&topology, &y, &u, &v, pts_us, keyframe);
                        writer.write_video_sample(&sample.avcc_sample, sample.keyframe)?;
                        frame_index += 1;
                        pictures_written += 1;
                    }
                }
            }
            EsKind::Audio => {
                let Some(track) = audio_track else {
                    continue;
                };
                audio_pending.extend_from_slice(&chunk.data);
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
        request.progress(demuxer.bytes_read() as f32 / total as f32)?;
    }

    reader.finish();
    loop {
        let decoded = reader.next_pictures()?;
        if decoded.is_empty() {
            break;
        }
        for picture in decoded {
            let Some((luma, cb, cr, source_width, source_height)) = pictures.push(picture) else {
                continue;
            };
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
            let pts_us = frame_index * 1_000_000 / u64::from(fps.max(1));
            let (sample, _receipt) = encoder.encode_yuv420p(&topology, &y, &u, &v, pts_us, keyframe);
            writer.write_video_sample(&sample.avcc_sample, sample.keyframe)?;
            frame_index += 1;
            pictures_written += 1;
        }
    }

    if pictures_written == 0 {
        return Err("No pictures could be decoded from the source".into());
    }
    writer.finish()?;
    request.progress(1.0)?;
    Ok(format!(
        "{width} × {height}   ·   H.264 / AC-3   ·   {} pictures",
        pictures_written
    ))
}

/// Encode a bare MPEG-2 video elementary stream.
fn encode_mpeg2_elementary(request: &mut EncodeRequest) -> R<String> {
    let info = source::probe(request.source)?;
    let fps = frame_rate(request.frame_rate.unwrap_or(info.fps));
    let (scaled_width, scaled_height) = target_size(info.size, request.height)?;
    let ((width, height), pad) = padded_size(request, (scaled_width, scaled_height));
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut encoder = RealH264Encoder::with_config(H264EncoderConfig::new(
        width as usize,
        height as usize,
        fps,
        request.bitrate_kbps.max(200),
    ));
    let tags = metadata::playback_tags(&request.tags);
    let mut writer = Mp4Writer::create(
        request.output,
        width,
        height,
        fps,
        &tags,
        &request.chapters,
    )?;
    writer.set_video_config(encoder.avcc_record());

    let mut reader = Mpeg2Reader::new();
    let mut state = PictureState::new(request.detail, request.grain.clone(), request.neural.take());
    let mut pictures = Pictures::new(request.deinterlace);
    let mut frame_index = 0u64;
    let mut pictures_written = 0u64;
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
    let mut drain = |reader: &mut Mpeg2Reader| -> R<()> {
        loop {
            let decoded = reader.next_pictures()?;
            if decoded.is_empty() {
                break;
            }
            for picture in decoded {
                let Some((luma, cb, cr, source_width, source_height)) = pictures.push(picture)
                else {
                    continue;
                };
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
                let pts_us = frame_index * 1_000_000 / u64::from(fps.max(1));
                let (sample, _receipt) =
                    encoder.encode_yuv420p(&topology, &y, &u, &v, pts_us, keyframe);
                writer.write_video_sample(&sample.avcc_sample, sample.keyframe)?;
                frame_index += 1;
                pictures_written += 1;
            }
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
        drain(&mut reader)?;
        request.progress(read_total as f32 / total as f32)?;
    }
    reader.finish();
    drain(&mut reader)?;
    if pictures_written == 0 {
        return Err("No pictures could be decoded from the source".into());
    }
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
fn encode_movie(request: &mut EncodeRequest) -> R<String> {
    let tracks = mp4::read_tracks(request.source)?;
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or("The movie has no video track")?;
    if video.codec != "avc1" {
        return Err("The movie does not hold H.264 video".into());
    }
    // The owned decoder reads the streams the owned encoder writes. A stream
    // with another profile is reported rather than decoded wrongly.
    if video.avcc_record.len() > 1 && video.avcc_record[1] != 66 {
        return Err("The movie holds a high profile H.264 stream, which this engine cannot read yet".into());
    }
    let fps = frame_rate((
        video.timescale.max(1),
        video.sample_delta.max(1),
    ));
    let (scaled_width, scaled_height) = output_size(request, (video.width, video.height))?;
    let ((width, height), pad) = padded_size(request, (scaled_width, scaled_height));
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut encoder = RealH264Encoder::with_config(H264EncoderConfig::new(
        width as usize,
        height as usize,
        fps,
        request.bitrate_kbps.max(200),
    ));
    let tags = metadata::playback_tags(&request.tags);
    let mut writer = Mp4Writer::create(
        request.output,
        width,
        height,
        fps,
        &tags,
        &request.chapters,
    )?;
    writer.set_video_config(encoder.avcc_record());
    let sound = tracks.iter().find(|t| !t.is_video());
    let audio_track = sound.map(|track| {
        let spec = if track.is_ac3 {
            AudioTrackSpec::ac3(
                "Stereo",
                *b"eng",
                track.sample_rate.max(1),
                track.channels.max(1),
            )
        } else {
            AudioTrackSpec::aac(
                "Stereo",
                *b"eng",
                track.sample_rate.max(1),
                track.channels.max(1),
                track.audio_specific_config,
            )
        };
        writer.add_audio(spec)
    });
    let mut decoder = BaselineH264Decoder::from_avcc(&video.avcc_record)?;
    let mut file = std::fs::File::open(request.source)
        .map_err(|e| format!("Cannot read the movie: {e}"))?;
    let mut state = PictureState::new(request.detail, request.grain.clone(), request.neural.take());
    let total = video.sizes.len().max(1) as f32;
    let mut pictures_written = 0u64;
    for index in 0..video.sizes.len() {
        let sample = mp4::read_sample(&mut file, video, index)?;
        let frame = decoder.decode_avcc_sample(&sample)?;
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
            &request.cleanup,
            request.resampler,
            &mut state,
        )?;
        let keyframe = index % 48 == 0;
        let pts_us = index as u64 * 1_000_000 / u64::from(fps.max(1));
        let (encoded, _receipt) =
            encoder.encode_yuv420p(&topology, &y, &u, &v, pts_us, keyframe);
        writer.write_video_sample(&encoded.avcc_sample, encoded.keyframe)?;
        pictures_written += 1;
        request.progress(index as f32 / total)?;
    }
    if pictures_written == 0 {
        return Err("No pictures could be decoded from the source".into());
    }
    if let (Some(track_index), Some(track)) = (audio_track, sound) {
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
    writer.finish()?;
    request.progress(1.0)?;
    Ok(format!(
        "{width} × {height}   ·   H.264   ·   {pictures_written} pictures"
    ))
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
    let fps = if video.sample_delta == 0 {
        25
    } else {
        (video.timescale / video.sample_delta.max(1)).max(1)
    };
    let (width, height) = output_size(request, (video.width, video.height))?;
    let tags = metadata::playback_tags(&request.tags);
    let mut writer = Mp4Writer::create(
        request.output,
        width,
        height,
        fps,
        &tags,
        &request.chapters,
    )?;
    writer.set_video_config(video.avcc_record.clone());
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

/// Decode the pictures of a source and hand them out one at a time.
///
/// The pictures are scaled to fit a 640 by 360 frame, which is the shape the
/// preview surface expects. The callback is given the picture, the size the
/// picture carries and the time it appears at, and returns false to stop the
/// preview. The size travels with the picture because a picture that keeps a
/// ratio other than the frame's is smaller than the frame, and a surface that
/// does not know the size would read past the end of the picture.
pub fn preview_stream(
    source: &Path,
    mut frame: impl FnMut(Vec<u32>, (u32, u32), i64) -> bool,
) -> R<()> {
    let es = read_video(source)?;
    let fps = frame_rate(source::probe(source)?.fps).max(1);
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut reader = Mpeg2Reader::new();
    reader.push(&es);
    reader.finish();
    let mut index = 0i64;
    loop {
        let pictures = reader.next_pictures()?;
        if pictures.is_empty() {
            break;
        }
        for picture in pictures {
            let (dw, dh) = fit(picture.width, picture.height);
            let (y, u, v) = if dw == picture.width && dh == picture.height {
                (picture.y, picture.cb, picture.cr)
            } else {
                scale::upscale_yuv420p(
                    &topology,
                    &picture.y,
                    &picture.cb,
                    &picture.cr,
                    picture.width,
                    picture.height,
                    dw,
                    dh,
                )
            };
            let pixels = to_rgba(&y, &u, &v, dw, dh);
            let at = index * 1000 / i64::from(fps);
            if !frame(pixels, (dw as u32, dh as u32), at) {
                return Ok(());
            }
            index += 1;
        }
    }
    Ok(())
}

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

}
#[path = "../src/detail.rs"]
mod detail;
#[path = "../src/memory_budget.rs"]
mod memory_budget;
#[path = "../src/npu_scheduler.rs"]
mod npu_scheduler;
#[path = "../src/hw_encoder_tuning.rs"]
mod hw_encoder_tuning;
#[path = "../src/accel_kernels.rs"]
mod accel_kernels;
#[path = "../src/sr_engine.rs"]
mod sr_engine;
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
#[cfg(windows)]
#[path = "../src/mp4_mux.rs"]
mod mp4_mux;
#[cfg(windows)]
#[path = "../src/replay_buffer.rs"]
mod replay_buffer;
#[cfg(windows)]
mod planner {
    pub fn classify(_prompt: &str) -> Result<serde_json::Value, String> {
        Err("planner unavailable in standalone e2e test".into())
    }
}

/// The one crate reference the capture tree consumes.
mod queue {
    pub fn home() -> std::path::PathBuf {
        std::env::temp_dir().join("disc-library-sota-e2e-capture-data")
    }
}

// ---------------------------------------------------------------------------
// The Windows-only product modules the Studio tree and the settings layer
// consume. The bin roots carry them at the crate root; this binary carries
// the capture and settings subtrees, so the same crate references are
// satisfied here with the real modules - the SRT tests drive real handshakes
// over loopback UDP, so the transport is the product code, not a stand-in.
// ---------------------------------------------------------------------------

#[cfg(windows)]
#[path = "../src/transport_srt.rs"]
mod transport_srt;
#[cfg(windows)]
#[path = "../src/stream.rs"]
mod stream;
#[cfg(windows)]
#[path = "../src/streaming_outputs.rs"]
mod streaming_outputs;
#[cfg(windows)]
#[path = "../src/settings_registry.rs"]
mod settings_registry;
#[cfg(windows)]
#[path = "../src/audio_mastering.rs"]
mod audio_mastering;
#[cfg(windows)]
#[path = "../src/hevc_av1.rs"]
mod hevc_av1;
// The real playback module reaches its route table through
// `include!("audio_route.rs")`, and the route file takes its `R`, the
// `json!` macro, `fs` and `Path` from the imports its includer carries.
// This wrapper carries the same imports and the same include, so the route
// table compiles here with its product semantics and the one item the
// footage reader takes from playback - `iso639_2` - resolves.
#[cfg(windows)]
mod playback {
    use crate::disc::R;
    use serde_json::json;
    use std::{fs, path::Path};
    include!("../src/audio_route.rs");
}
#[cfg(windows)]
#[path = "../src/dvd_reader.rs"]
mod dvd_reader;
#[cfg(windows)]
#[path = "../src/css.rs"]
mod css;
// The legacy footage decoder, loaded through a shim copy of the source
// file: a bare child declaration inside a path-loaded module resolves one
// directory up, so the copy names each child with an explicit path instead.
#[cfg(windows)]
#[path = "support/legacy_footage_shim.rs"]
mod legacy_footage;
#[cfg(windows)]
#[path = "../src/footage.rs"]
mod footage;

/// The two CLI entry points the Studio tree consumes. The real engine_cli
/// reaches across a third of the crate root, so this binary carries these
/// two functions with their product bodies copied verbatim: the same saved
/// document read, the same registry fallback, the same passphrase rules.
#[cfg(windows)]
mod engine_cli {
    use serde_json::Value;
    use std::fs::File;
    use std::io::Read;

    const UNIFIED_KEYS: [&str; 5] = [
        "accelerator",
        "accelerator_tile",
        "accelerator_halo",
        "accelerator_budget_ms",
        "denoise_grain.mode",
    ];

    fn remove_unified_overrides(document: &mut Value) {
        if let Some(saved) = document.get_mut("overrides").and_then(Value::as_object_mut) {
            for key in UNIFIED_KEYS {
                saved.remove(key);
            }
        }
    }

    pub fn runtime_settings() -> Result<crate::settings_registry::SettingsRegistry, String> {
        use crate::settings_registry::SettingsRegistry;
        let path = crate::queue::home().join("studio.json");
        match std::fs::read_to_string(&path) {
            Ok(text) => {
                let mut document: Value = serde_json::from_str(&text)
                    .map_err(|e| format!("{}: {e}", path.display()))?;
                remove_unified_overrides(&mut document);
                SettingsRegistry::from_json_value(&document)
                    .map_err(|e| format!("{}: {e}", path.display()))
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(SettingsRegistry::new()),
            Err(e) => Err(format!("{}: {e}", path.display())),
        }
    }

    pub fn stream_passphrase() -> Result<Option<String>, String> {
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
            File::open(file).map_err(|_| "Unable to open the stream passphrase file")?;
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
            .join("target")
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
        shared_bytes: 0,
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
        DeviceProfile::accelerator(NpuEngine::HexagonNpu, FORMAT_INT8, 8u64 << 30, false),
        DeviceProfile::accelerator(NpuEngine::Vulkan, FORMAT_ALL, 4u64 << 30, false),
    ];
    let router = ComputeRouter::new(devices, standard_policy());

    // The quantized job lands on the neural path, the first engine that
    // carries it, and the same inputs always produce the same decision.
    let quantized = compute_request(int8_spec(8, 6, 0.5), int8_spec(8, 6, 0.25));
    let first = router.route(&quantized).expect("routes");
    assert_eq!(first.engine, NpuEngine::HexagonNpu);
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
        .route_after_failure(&quantized, NpuEngine::HexagonNpu, RelocationCause::ExecutionFailed)
        .expect("relocates");
    assert_eq!(relocated.engine, NpuEngine::Vulkan);
    let relocation = relocated.relocated.expect("the relocation is recorded");
    assert_eq!(relocation.from, NpuEngine::HexagonNpu);
    assert_eq!(relocation.to, NpuEngine::Vulkan);
    assert_eq!(relocation.cause, RelocationCause::ExecutionFailed);

    // A budget that cannot hold one sample leaves no eligible engine, and
    // every engine says why it was passed over.
    let tiny = BudgetPolicy::new(
        ResourceMode::Standard,
        MemoryCapacity::new(64, 32, 0, 0, false),
    );
    let tight = ComputeRouter::new(
        vec![DeviceProfile::accelerator(NpuEngine::HexagonNpu, FORMAT_INT8, 8u64 << 30, false)],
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
    assert_eq!(engine_for(&npu), Some(NpuEngine::HexagonNpu));
    assert_eq!(engine_for(&gpu), Some(NpuEngine::Vulkan));
    assert_eq!(engine_for(&idle), None);

    // The router over the operating system report routes the quantized job
    // to the neural path and the half-precision job to the graphics path.
    let router = ComputeRouter::from_os_report(&[npu, gpu], policy);
    let half = router
        .route(&compute_request(int8_spec(8, 6, 0.5), fp16_spec(8, 6)))
        .expect("routes");
    assert_eq!(half.engine, NpuEngine::Vulkan);
    let quantized = router
        .route(&compute_request(int8_spec(8, 6, 0.5), int8_spec(8, 6, 0.25)))
        .expect("routes");
    assert_eq!(quantized.engine, NpuEngine::HexagonNpu);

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
            .any(|s| s.engine == NpuEngine::HexagonNpu && s.reason == SkipReason::NotPresent)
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
                assert_eq!(engine_for(&accelerator), Some(NpuEngine::HexagonNpu));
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
