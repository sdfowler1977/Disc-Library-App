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

// The codec, container and scaler modules live in the library crate so the
// library and the three binaries in this package share one implementation.
pub use disc_library::media_pipeline::*;

#[cfg(test)]
mod tests;

#[allow(unused_imports)]
pub use source::{probe, SourceKind};
pub use types::{MarkerSpan, MediaTags};

#[cfg(test)]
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
use h264::{H264EncoderConfig, RealH264Encoder};
use mp4::{AudioTrackSpec, Mp4Writer};
use mpeg2::Mpeg2Reader;
use ps::{EsKind, PsDemuxer};

type R<T> = Result<T, String>;

pub use disc_library::media_pipeline::reframe::{ReframeHook, ReframePlan};

/// The filter for the eight-bit delivery path. The precision reader and
/// writer handle deep sources separately.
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
    pub reframe: Option<ReframeHook>,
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
pub struct PictureState<'a> {
    temporal: cleanup::TemporalState,
    detail: crate::detail::Filter,
    detail_enabled: bool,
    grain: Option<grain_dither::Settings>,
    preserve_source_color: bool,
    neural: Option<&'a mut dyn FnMut(&[u8], usize, usize, usize, usize) -> R<Vec<u8>>>,
    reframe: Option<ReframeHook>,
    picture_hook: Option<PictureHook>,
    rescale: scale::Scratch,
    out_y: Vec<u8>,
    out_u: Vec<u8>,
    out_v: Vec<u8>,
}

impl<'a> PictureState<'a> {
    pub fn new(detail: bool, grain: Option<grain_dither::Settings>, neural: Option<&'a mut dyn FnMut(&[u8], usize, usize, usize, usize) -> R<Vec<u8>>>) -> Self {
        Self {
            temporal: cleanup::TemporalState::default(),
            detail: crate::detail::Filter::default(),
            detail_enabled: detail,
            grain,
            preserve_source_color: false,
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
    pub fn with_reframe(mut self, reframe: Option<ReframeHook>) -> Self {
        self.reframe = reframe;
        self
    }

    /// Carry a picture engine with the pictures.
    ///
    /// The engine treats each decoded picture. It is given the picture at
    /// the size of the source and answers before the picture is cleaned up,
    /// scaled or written, so the treatment it casts lands on the picture the
    /// delivery carries.
    pub fn with_picture_hook(mut self, picture_hook: Option<PictureHook>) -> Self {
        self.picture_hook = picture_hook;
        self
    }

    /// Preserve source colour matrix unchanged (for sources already tagged
    /// BT.709 or BT.2020 even when below 720 lines) instead of running the
    /// SD BT.601 -> BT.709 matrix transform.
    pub fn with_preserve_source_color(mut self, preserve: bool) -> Self {
        self.preserve_source_color = preserve;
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
    let mut needs_vfr = field_ms.abs_diff(cfr_ms) > 60;
    if !needs_vfr {
        // Also detect local mixed-cadence sections (e.g. a 29.97i studio intro
        // followed by 23.976p film, or alternating segments whose total drift
        // cancels out by the end of the film).
        let mut cum_fields = 0u64;
        for (idx, &f) in frame_fields.iter().enumerate() {
            cum_fields += u64::from(f.clamp(2, 3));
            if (idx + 1) % 120 == 0 {
                let local_field_ms = (cum_fields * 1001 + 30) / 60;
                let local_cfr_ms = ((idx as u64 + 1) * 1001 * 1000) / u64::from(rate_num);
                if local_field_ms.abs_diff(local_cfr_ms) > 50 {
                    needs_vfr = true;
                    break;
                }
            }
        }
    }
    if !needs_vfr {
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
pub fn prepare<'s>(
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
        None => ReframePlan::Keep,
    };
    let mut cut_planes: Option<(Vec<u8>, Vec<u8>, Vec<u8>)> = None;
    if let ReframePlan::Crop {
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
    if state.neural.is_some() {
        // Mirror the DVD neural pool cap on Blu-ray, MKV/MP4 file conversion,
        // and single-worker neural SR so pre-SR temporal cleanup never smears
        // native detail before the neural upscaler runs.
        effective_cleanup.denoise_temporal = effective_cleanup.denoise_temporal.min(1.2);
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
        ReframePlan::Filled => Some(0usize),
        ReframePlan::FilledWithRadius { radius } => Some(radius),
        _ => None,
    };
    if let Some(blur_radius) = filled_blur_radius {
        // The picture keeps its own shape and the shape it is written at is
        // filled around it with a blurred copy of the picture, so the delivery
        // never carries a black bar.
        if !state.preserve_source_color && source_height < 720 && final_h >= 720 {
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
    // source resolution (<0.4 ms parallel) so output pixels match HD/4K SPS VUI,
    // unless the source already carries explicit BT.709/BT.2020 colourimetry.
    if !state.preserve_source_color && source_height < 720 && final_h >= 720 {
        color::bt601_to_bt709_yuv420p(&mut luma, &mut cb, &mut cr, source_width, source_height);
    }
    if let Some(settings) = state.grain.clone() {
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
/// encoding an MPEG-2 program stream (e.g. Hexagon NPU + Adreno GPU in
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
        SourceKind::ProgramStream => encode_program_stream(request, pool, None),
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
                        output_size(request, (v.width, v.height))
                            .is_ok_and(|out| out != (v.width & !1, v.height & !1))
                    })
                });
            if needs_transcode {
                encode_movie(request, pool)
            } else {
                remux_mp4(request, disc_library::hdr_metadata::configured_mode())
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
        SourceKind::Mp4 => remux_mp4(request, disc_library::hdr_metadata::configured_mode()),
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
        SourceKind::ProgramStream => encode_program_stream(request, pool, None),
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
    let topology = active_topology(crate::overrides::accelerators_enabled());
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
pub(crate) fn frame_rate(fps: (u32, u32)) -> u32 {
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
/// Optional sound restoration for a home DVD. AC-3 is also kept bit exact
/// on its own track. MP2 is already decoded for the MP4 writer.
#[derive(Clone, Copy)]
pub(crate) struct DvdSound {
    pub ac3: fn(&mut Mp4Writer, &[Vec<u8>]) -> R<()>,
    pub pcm: fn(&mut [f32], u32, usize) -> R<()>,
}

/// Encode an MPEG-2 program stream, the shape a DVD video is stored in.
pub(crate) fn encode_program_stream(
    request: &mut EncodeRequest,
    neural_pool: Option<&crate::upscale_rust::ParallelNeuralPool>,
    sound: Option<DvdSound>,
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
    let (scaled_width, scaled_height) =
        output_size(request, (stream_info.width, stream_info.height))?;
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

    let topology = active_topology(crate::overrides::accelerators_enabled());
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
    let mut pre_synced_ac3 = false;
    if let Some(restore) = sound.filter(|_| audio_info.has_ac3) {
        let synced = ps::extract_synced_ac3_stream_opt(
            request.source, effective_audio_stream, None, false,
        )?;
        let split = ac3::split_syncframes(&synced.bytes);
        drop(synced);
        (restore.ac3)(&mut writer, &split.frames)?;
        pre_synced_ac3 = true;
    }
    let (audio_track, mut mp2_transcode) = if pre_synced_ac3 {
        (None, None)
    } else if audio_info.has_ac3 {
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

    // For direct/Standard-mode MP4 encodes (`request.audio_out.is_none()`),
    // synchronize AC-3 against the MPEG-2 90 kHz video PTS timeline upfront so
    // initial A/V offsets and mid-movie VOBID/cell silent gaps never cause drift.
    // (When `request.audio_out.is_some()`, `original.ac3` stays raw for disc
    // SHA-256 verification and `planner::verify` applies PTS sync during mux.)
    if let Some(track) = audio_track {
        if audio_info.has_ac3 && request.audio_out.is_none() {
            if let Ok(synced) = ps::extract_synced_ac3_stream_opt(
                request.source,
                effective_audio_stream,
                None,
                false,
            ) {
                if synced.report.modified {
                    let split = ac3::split_syncframes(&synced.bytes);
                    for frame in &split.frames {
                        writer.set_audio_frame_samples(track, 1536);
                        writer.write_audio_sample(track, frame)?;
                    }
                    pre_synced_ac3 = true;
                }
            }
        }
    }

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
                let mut reader = Mpeg2Reader::resilient();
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
                            if pre_synced_ac3 {
                                continue;
                            }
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
                let damage = reader.damage();
                crate::media_pipeline::mpeg2::publish_damage(damage);
                if damage.any() {
                    eprintln!("{damage}");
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
        // Keep pre-SR temporal cleanup conservative so the 34-layer neural SR
        // engine receives crisp, un-smeared native DVD frames while its own
        // occlusion-gated VSR handles multi-frame temporal coherence.
        effective_cleanup.denoise_temporal = effective_cleanup.denoise_temporal.min(1.2);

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
                                        if let Some(restore) = sound {
                                            (restore.pcm)(pcm_buf, info.sample_rate, in_ch)?;
                                        }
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
            let mut last_vsr_anchor_seq: Option<u64> = None;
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
                                // Never fold recurrent state across skipped
                                // propagated frames (e.g. a 6-frame / 0.25s gap)
                                // where fast motion far exceeds recurrent shift range.
                                if last_vsr_anchor_seq.is_some_and(|prev| seq != prev + 1) {
                                    vsr_stage1.reset();
                                }
                                last_vsr_anchor_seq = Some(seq);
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
        // behind the Hexagon NPU frame window.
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
                                    if let Some(restore) = sound {
                                        (restore.pcm)(pcm_buf, info.sample_rate, in_ch)?;
                                    }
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
                            if let Some(restore) = sound {
                                (restore.pcm)(pcm_buf, info.sample_rate, in_ch)?;
                            }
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
                if let Some(restore) = sound {
                    (restore.pcm)(pcm_buf, info.sample_rate, in_ch)?;
                }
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
    let (scaled_width, scaled_height) = target_size(info.size, request.height)?;
    let ((width, height), pad) = padded_size(request, (scaled_width, scaled_height));
    let topology = active_topology(crate::overrides::accelerators_enabled());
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

    let mut reader = Mpeg2Reader::resilient();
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
    let damage = reader.damage();
    mpeg2::publish_damage(damage);
    if damage.any() {
        eprintln!("{damage}");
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
    let (scaled_width, scaled_height) = output_size(request, (video.width, video.height))?;
    let ((width, height), pad) = padded_size(request, (scaled_width, scaled_height));
    let topology = active_topology(crate::overrides::accelerators_enabled());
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
    let mut mp2_aac_encoders: Vec<Option<aac::AacEncoder>> = Vec::new();
    let mut audio_tracks: Vec<usize> = Vec::new();
    for track in &sounds {
        let mut mp2_aac_encoder: Option<aac::AacEncoder> = None;
        let name = if track.name.trim().is_empty() {
            "Stereo"
        } else {
            track.name.as_str()
        };
        let spec = if track.is_ac3 {
            AudioTrackSpec::ac3(
                name,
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
            AudioTrackSpec::aac(name, track.language, out_rate, out_ch, asc)
        } else {
            AudioTrackSpec::aac(
                name,
                track.language,
                track.sample_rate.max(1),
                track.channels.max(1),
                track.audio_specific_config,
            )
        };
        mp2_aac_encoders.push(mp2_aac_encoder);
        let idx = writer.add_audio(spec);
        writer.set_audio_default(idx, track.enabled);
        audio_tracks.push(idx);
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
    video_track::stream_ordered_platform_video_frames(&mut file, video, |index, frame| {
        if state.picture_hook.is_some() && frame.bit_depth() > 8 {
            return Err("The decoded picture exceeds the eight-bit filter depth".into());
        }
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
    let is_vp8 = video.codec_id == "V_VP8";
    if !is_h264 && !is_mpeg2 && !is_vp8 {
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
    let (scaled_width, scaled_height) = output_size(request, (video.width.max(16), video.height.max(16)))?;
    let ((width, height), pad) = padded_size(request, (scaled_width, scaled_height));
    let topology = active_topology(crate::overrides::accelerators_enabled());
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
        Some(hardware_decode::VideoDecoder::from_avcc(&video.codec_private)?)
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
            } else if is_vp8 {
                let (fw, fh, fy, fu, fv) = vp8::decode_vp8_keyframe(&blk.data)?;
                let (y, u, v) = prepare(
                    &fy,
                    &fu,
                    &fv,
                    fw,
                    fh,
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
        let mut reader = Mpeg2Reader::resilient();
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
///
/// The colour and high dynamic range signalling boxes of the source are
/// carried into the output when the mode keeps signalling; an untagged
/// standard dynamic range picture receives no extra signalling boxes.
pub fn remux_mp4(
    request: &mut EncodeRequest,
    mode: disc_library::hdr_metadata::Mode,
) -> R<String> {
    let tracks = mp4::read_tracks(request.source)?;
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or_else(|| "The MP4 file has no video track".to_string())?;
    let all_audio: Vec<&mp4::Mp4Track> = tracks.iter().filter(|t| t.is_audio()).collect();
    let audio_tracks: Vec<&mp4::Mp4Track> = match request.audio_stream {
        Some(index) => all_audio
            .get(usize::from(index))
            .copied()
            .into_iter()
            .collect(),
        None => all_audio,
    };
    for track in &audio_tracks {
        if track.codec == "mp4a" {
            aac_lc::validate_aac_lc_config(track.aac_config())?;
        }
    }
    let subtitle_tracks: Vec<&mp4::Mp4Track> = tracks.iter().filter(|t| t.is_subtitle()).collect();
    let fps = if video.sample_delta == 0 {
        25
    } else {
        (video.timescale / video.sample_delta.max(1)).max(1)
    };
    let (width, height) = output_size(request, (video.width, video.height))?;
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
    match video.codec.as_str() {
        "av01" => writer.set_video_codec(*b"av01", *b"av1C", video.avcc_record.clone()),
        "hvc1" => writer.set_video_codec(*b"hvc1", *b"hvcC", video.avcc_record.clone()),
        "hev1" => writer.set_video_codec(*b"hev1", *b"hvcC", video.avcc_record.clone()),
        "avc3" => writer.set_video_codec(*b"avc3", *b"avcC", video.avcc_record.clone()),
        _ => writer.set_video_config(video.avcc_record.clone()),
    }
    // Carry any colour description and HDR signalling boxes present on the
    // source visual sample entry when signalling preservation is enabled.
    // An untagged SDR picture has empty signalling and receives no extra boxes.
    if mode.keeps_signalling() {
        let signalling = disc_library::hdr_metadata::Signalling::from_boxes(&video.hdr_boxes);
        if !signalling.is_empty() {
            writer.set_hdr_boxes(signalling.boxes(&video.codec));
        }
    }
    let mut written_audio: Vec<(usize, &mp4::Mp4Track)> = Vec::with_capacity(audio_tracks.len());
    for track in &audio_tracks {
        if track.sizes.is_empty() {
            continue;
        }
        let name = if track.name.is_empty() {
            "English"
        } else {
            track.name.as_str()
        };
        let lang = if track.language == [0, 0, 0] {
            *b"eng"
        } else {
            track.language
        };
        let sample_rate = track.sample_rate.max(1);
        let channels = track.channels.max(1);
        let spec = if track.is_ac3 {
            AudioTrackSpec::ac3(name, lang, sample_rate, channels)
        } else if track.codec == "alac" && !track.alac_cookie.is_empty() {
            AudioTrackSpec::alac(name, lang, sample_rate, channels, track.alac_cookie.clone())
        } else if let Some(pcm) = track.pcm {
            AudioTrackSpec::pcm(name, lang, sample_rate, channels, pcm.depth)
        } else {
            AudioTrackSpec::aac(name, lang, sample_rate, channels, track.audio_specific_config)
        };
        let track_index = writer.add_audio(spec);
        writer.set_audio_default(track_index, track.enabled);
        if track.media_start > 0 {
            writer.set_audio_media_start(track_index, track.media_start)?;
        }
        if track.start_delay_ms > 0 {
            writer.set_audio_lead_ms(track_index, track.start_delay_ms);
        }
        written_audio.push((track_index, *track));
    }

    let mut written_subtitles: Vec<(usize, &mp4::Mp4Track)> =
        Vec::with_capacity(subtitle_tracks.len());
    for track in &subtitle_tracks {
        if track.sizes.is_empty() {
            continue;
        }
        let mut palette_yuv = [0u8; 64];
        if track.audio_specific_config_raw.len() == 64 {
            palette_yuv.copy_from_slice(&track.audio_specific_config_raw);
        }
        let name = if track.name.is_empty() {
            "Subtitles"
        } else {
            track.name.as_str()
        };
        let lang = if track.language == [0, 0, 0] {
            *b"und"
        } else {
            track.language
        };
        let spec = mp4::SubtitleTrackSpec {
            name: name.to_string(),
            language_iso639_2: lang,
            width: if track.width > 0 { track.width } else { width },
            height: if track.height > 0 {
                track.height
            } else {
                height
            },
            palette_yuv,
            enabled: track.enabled,
        };
        let sub_index = if track.codec == "tx3g"
            || matches!(&track.handler, b"sbtl" | b"text")
        {
            writer.add_text_subtitle(spec)
        } else {
            writer.add_subtitle(spec)
        };
        written_subtitles.push((sub_index, *track));
    }

    let total = video.sizes.len().max(1) as u32;
    let pictures = (0..video.sizes.len()).map(|i| (video, i, i));
    mp4::visit_samples(request.source, pictures, |index, sample| {
        let keyframe = video.sync_samples.is_empty()
            || video.sync_samples.contains(&((index + 1) as u32));
        if mode.keeps_signalling() {
            writer.write_video_sample_at(&sample, keyframe, video.composition_offset_frames(index))?;
        } else {
            let stripped = disc_library::hdr_metadata::strip_dynamic_metadata_from_sample(
                &sample,
                &video.codec,
            );
            writer.write_video_sample_at(
                &stripped,
                keyframe,
                video.composition_offset_frames(index),
            )?;
        }
        if index % 32 == 0 {
            request.progress(index as f32 / total as f32)?;
        }
        Ok(())
    })?;
    if video.sample_durations.len() == video.sizes.len()
        && video
            .sample_durations
            .iter()
            .any(|&d| d != video.sample_delta)
    {
        writer.set_video_durations(&video.sample_durations)?;
    }
    for (track_index, track) in written_audio {
        if let Some(pcm) = track.pcm {
            if pcm.order != mp4::PcmFormat::output(pcm.depth).order {
                let mut decoded = Vec::new();
                let packets = (0..track.sizes.len()).map(|i| (track, i, ()));
                mp4::visit_samples(request.source, packets, |(), sample| {
                    decoded.clear();
                    pcm.decode_f64(&sample, usize::from(track.channels.max(1)), &mut decoded)?;
                    writer.write_pcm_samples_f64(track_index, &decoded)
                })?;
                continue;
            }
        }
        let variable_durations = track.sample_durations.len() == track.sizes.len()
            && track.sample_durations.iter().all(|&d| d > 0)
            && (track.pcm.is_some()
                || track
                    .sample_durations
                    .iter()
                    .any(|&d| d != track.sample_delta));
        let spf = if track.is_ac3 {
            1536
        } else {
            track.sample_delta.max(1)
        };
        let packets = (0..track.sizes.len()).map(|i| (track, i, i));
        mp4::visit_samples(request.source, packets, |sample_index, sample| {
            if variable_durations {
                writer.write_audio_sample_with_duration(
                    track_index,
                    &sample,
                    track.sample_durations[sample_index],
                )
            } else {
                writer.set_audio_frame_samples(track_index, spf);
                writer.write_audio_sample(track_index, &sample)
            }
        })?;
    }
    for (sub_index, track) in written_subtitles {
        let timescale = u64::from(track.timescale.max(1));
        let mut dts_ticks = 0u64;
        let packets = (0..track.sizes.len()).map(|i| (track, i, i));
        mp4::visit_samples(request.source, packets, |sample_index, sample| {
            let delta_ticks = u64::from(
                track
                    .sample_durations
                    .get(sample_index)
                    .copied()
                    .unwrap_or(track.sample_delta)
                    .max(1),
            );
            let pts_ms = dts_ticks.saturating_mul(1000) / timescale;
            let next_ms = dts_ticks.saturating_add(delta_ticks).saturating_mul(1000) / timescale;
            let dur_ms = next_ms.saturating_sub(pts_ms).max(1);
            dts_ticks = dts_ticks.saturating_add(delta_ticks);
            writer.write_subtitle_sample(sub_index, pts_ms, dur_ms, &sample)
        })?;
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
    #[cfg(windows)]
    {
        video_track::stream_ordered_video_frames_from(file, video, start, on_frame)
    }
    #[cfg(not(windows))]
    {
        if matches!(video.codec.as_str(), "avc1" | "avc3") {
            if hw_decode::disabled_reason().is_none() {
                analysis::stream_ordered_avc_frames_from(file, video, start, on_frame)
            } else {
                video_track::stream_ordered_video_frames_from(file, video, start, on_frame)
            }
        } else {
            video_track::stream_ordered_platform_video_frames(file, video, on_frame)
        }
    }
}

include!("media_pipeline/preview_stream.rs");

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
    use crate::memory_budget::{BudgetConfig, Ceiling, ResourceMode};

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
        let std_policy = crate::memory_budget::shared_config()
            .to_policy(crate::memory_budget::measure_cached());
        assert_eq!(std_topo.memory.policy, MemoryPolicy::Standard);
        assert_eq!(std_topo.memory.total_system_bytes, std_policy.capacity.system_total);
        assert_eq!(std_topo.memory.unified_memory, std_policy.capacity.unified);
        assert_eq!(
            std_topo.memory.resident_ceiling_bytes,
            std_policy.system_ceiling()
        );

        crate::memory_budget::apply_shared_config(BudgetConfig::new(ResourceMode::Performance));
        let perf_topo = active_topology(false);
        let total = perf_topo.memory.total_system_bytes;
        assert_eq!(perf_topo.memory.policy, MemoryPolicy::Performance);
        // The active pipeline overrides the standalone topology estimate
        // with the shared policy's measured capacity and OS reservation.
        let total = perf_topo.memory.total_system_bytes;
        let reserve = crate::memory_budget::shared_policy().reserve;
        assert_eq!(
            perf_topo.memory.resident_ceiling_bytes,
            if total == 0 {
                u64::MAX
            } else {
                total.saturating_sub(reserve).max(total / 2)
            }
        );

        let mut configured = BudgetConfig::new(ResourceMode::Performance);
        configured.ceiling = Ceiling::Bytes(512 * 1024 * 1024);
        crate::memory_budget::apply_shared_config(configured);
        assert_eq!(active_topology(false).memory.resident_ceiling_bytes, 512 * 1024 * 1024);

        crate::memory_budget::apply_shared_config(BudgetConfig {
            mode: ResourceMode::Performance,
            ceiling: Ceiling::Bytes(1 << 30),
            reserve: None,
        });
        assert_eq!(active_topology(false).memory.resident_ceiling_bytes, 1 << 30);

        configured.mode = ResourceMode::Yolo;
        crate::memory_budget::apply_shared_config(configured);
        let yolo_topo = active_topology(crate::overrides::accelerators_enabled());
        assert_eq!(yolo_topo.memory.policy, MemoryPolicy::Yolo);
        assert_eq!(yolo_topo.memory.resident_ceiling_bytes, u64::MAX);
        assert!(
            crate::overrides::accelerators_enabled(),
            "accelerators must default to enabled under R20 unless cpu is explicitly requested"
        );

        crate::memory_budget::apply_shared_config(BudgetConfig::new(ResourceMode::Standard));
        let restored_policy = crate::memory_budget::shared_system_policy();
        assert_eq!(
            active_topology(false).memory.resident_ceiling_bytes,
            restored_policy.system_ceiling()
        );
    }

    #[test]
    fn preview_stream_decodes_real_av1_mp4_with_active_accelerator_topology() {
        let _lock = crate::overrides::test_env_lock();
        let dir = scratch_dir("av1-preview-stream", "mp4");
        let src_mp4 = dir.join("preview_av1.mp4");

        let (w, h) = (128usize, 128usize);
        let mut enc = av1::RealAv1Encoder::new(w, h, 30, 16, 1);
        let y0: Vec<u8> = (0..(w * h)).map(|i| (40 + (i % 160)) as u8).collect();
        let y1: Vec<u8> = (0..(w * h)).map(|i| (64 + ((i * 3) % 140)) as u8).collect();
        let uv = vec![128u8; (w / 2) * (h / 2)];
        let tu0 = enc.encode_yuv420p(&y0, &uv, &uv, true, true, 0xFF).unwrap();
        let tu1 = enc.encode_yuv420p(&y1, &uv, &uv, false, true, 1 << 1).unwrap();

        let mut writer = Mp4Writer::create(
            &src_mp4,
            w as u32,
            h as u32,
            30,
            &MediaTags::default(),
            &[],
        )
        .expect("create AV1 preview MP4");
        writer.set_video_codec(*b"av01", *b"av1C", enc.av1c_record());
        writer.write_video_sample(&tu0, true).unwrap();
        writer.write_video_sample(&tu1, false).unwrap();
        writer.finish().unwrap();

        assert!(
            crate::overrides::accelerators_enabled(),
            "preview_stream must run with accelerators enabled by default"
        );
        let mut frames: Vec<(Vec<u32>, (u32, u32), i64)> = Vec::new();
        preview_stream(&src_mp4, |rgba, dims, ms| {
            frames.push((rgba, dims, ms));
            true
        })
        .expect("preview_stream decodes AV1 MP4");

        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0].1, (w as u32, h as u32));
        assert_eq!(frames[1].1, (w as u32, h as u32));
        assert_eq!(frames[0].0.len(), w * h);
        assert_eq!(frames[1].0.len(), w * h);
        assert_eq!(frames[0].2, 0);
        assert_eq!(frames[1].2, 33);
        assert!(frames[0].0.iter().any(|&p| p != frames[0].0[0]));
        assert_ne!(frames[0].0, frames[1].0);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
