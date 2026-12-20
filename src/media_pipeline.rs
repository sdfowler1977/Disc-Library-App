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

pub mod aac;
mod aac_lc;
pub(crate) use aac_lc::decode_audio;
pub mod ac3;
pub mod analysis;
pub mod cleanup;
pub mod color;
pub mod compute;
pub mod containers;
pub mod deinterlace;
pub mod h264;
mod h264_cabac;
mod h264_deblock;
pub mod legacy;
pub mod metadata;
pub mod mp4;
pub mod mpeg2;
pub mod mux;
pub mod picture_clock;
pub mod profile;
pub mod ps;
pub mod quality;
pub mod scale;
pub mod source;
pub mod transport;
pub mod types;

#[cfg(test)]
mod tests;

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
        SourceKind::TransportStream => Err("Transport source requires the picture and sound footage pipeline".into()),
        SourceKind::Mpeg2Elementary => encode_mpeg2_elementary(request),
        SourceKind::Mp4 => remux_mp4(request),
        SourceKind::Matroska | SourceKind::Avi | SourceKind::Asf => {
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

/// Copy a finished movie into a new MP4 without re-encoding it.
///
/// Coded picture and sound elements are carried without re-encoding. AAC
/// encoder prose in a leading fill element is removed from the copied sample.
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
/// rate or a new clean-up can be given to a finished movie. Coded audio is
/// retained while non-playback AAC fill is removed when present.
pub fn transcode(request: &mut EncodeRequest) -> R<String> {
    let kind = source::detect(request.source)?;
    match kind {
        SourceKind::Mp4 => encode_movie(request),
        SourceKind::ProgramStream => encode_program_stream(request),
        SourceKind::TransportStream => Err("Transport source requires the picture and sound footage pipeline".into()),
        SourceKind::Mpeg2Elementary => encode_mpeg2_elementary(request),
        SourceKind::Matroska | SourceKind::Avi | SourceKind::Asf => {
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
        request.bitrate_kbps,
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
        request.bitrate_kbps,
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
/// again at the size the request names. Coded audio is retained while
/// non-playback AAC fill is removed when present.
fn encode_movie(request: &mut EncodeRequest) -> R<String> {
    let tracks = mp4::read_tracks(request.source)?;
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or("The movie has no video track")?;
    if video.codec != "avc1" {
        return Err("The movie does not hold H.264 video".into());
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
        request.bitrate_kbps,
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
    writer.set_picture_rate(video.timescale, video.sample_delta)?;
    writer.set_video_config(encoder.avcc_record());
    let sound = ordered_audio_tracks(&tracks);
    let audio_tracks: Vec<_> = sound.iter().map(|track| {
        validate_output_audio_codec(request.output, track)?;
        Ok(writer.add_audio(audio_spec(track)?))
    }).collect::<R<Vec<_>>>()?;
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
    for (track_index, track) in audio_tracks.into_iter().zip(sound) {
        for index in 0..track.sizes.len() {
            let sample = mp4::read_sample(&mut file, track, index)?;
            let sample = if track.is_aac { strip_aac_encoder_fill(&sample)? } else { sample };
            writer.write_audio_sample(track_index, &sample)?;
        }
        let durations = rescale_durations(&track.sample_durations, track.timescale, track.sample_rate.max(1))?;
        writer.set_audio_durations(track_index, &durations)?;
        apply_source_audio_edit(&mut writer, track_index, track)?;
    }
    writer.finish()?;
    request.progress(1.0)?;
    Ok(format!(
        "{width} × {height}   ·   H.264   ·   {pictures_written} pictures"
    ))
}

/// Copy an MP4 file into a new one with playback-only metadata.
///
/// Coded picture and sound elements are carried without re-encoding. AAC
/// encoder prose in a leading fill element is removed from the copied sample.
fn remux_mp4(request: &mut EncodeRequest) -> R<String> {
    let tracks = mp4::read_tracks(request.source)?;
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or_else(|| "The MP4 file has no video track".to_string())?;
    let audio = ordered_audio_tracks(&tracks);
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
    let audio_tracks: Vec<_> = audio.iter().map(|track| {
        validate_output_audio_codec(request.output, track)?;
        Ok(writer.add_audio(audio_spec(track)?))
    }).collect::<R<Vec<_>>>()?;

    let mut file = std::fs::File::open(request.source)
        .map_err(|e| format!("Cannot open the source: {e}"))?;
    let total = video.sizes.len().max(1) as u32;
    for index in 0..video.sizes.len() {
        let sample = mp4::read_sample(&mut file, video, index)?;
        let keyframe = video.sync_samples.is_empty()
            || video.sync_samples.contains(&((index + 1) as u32));
        writer.write_video_sample_at(&sample, keyframe, video.composition_offset_frames(index))?;
        if index % 32 == 0 {
            request.progress(index as f32 / total as f32)?;
        }
    }
    if !video.sample_durations.is_empty() {
        writer.set_video_durations(&rescale_durations(
            &video.sample_durations,
            video.timescale,
            fps.saturating_mul(1000),
        )?)?;
    }
    for (track_index, track) in audio_tracks.into_iter().zip(audio) {
        let durations = rescale_durations(
            &track.sample_durations,
            track.timescale,
            track.sample_rate.max(1),
        )?;
        for sample_index in 0..track.sizes.len() {
            let sample = mp4::read_sample(&mut file, track, sample_index)?;
            let sample = if track.is_aac { strip_aac_encoder_fill(&sample)? } else { sample };
            writer.write_audio_sample(track_index, &sample)?;
        }
        writer.set_audio_durations(track_index, &durations)?;
        apply_source_audio_edit(&mut writer, track_index, track)?;
    }
    writer.finish()?;
    request.progress(1.0)?;
    Ok(format!(
        "{width} × {height}   ·   copied   ·   {} video samples",
        video.sizes.len()
    ))
}

fn audio_spec(track: &mp4::Mp4Track) -> R<AudioTrackSpec> {
    let language = track.language_iso639_2;
    let handler = track.handler_name.trim_matches(char::from(0)).trim();
    let name = if !handler.is_empty() && !metadata::looks_like_provenance(handler) {
        metadata::sanitize_text(handler)
    } else if language == *b"eng" {
        "English".to_string()
    } else {
        String::from_utf8_lossy(&language).into_owned()
    };
    if track.is_ac3 {
        Ok(AudioTrackSpec::ac3(name, language, track.sample_rate.max(1), track.channels.max(1)))
    } else if track.is_aac {
        Ok(AudioTrackSpec::aac_full(
            name,
            language,
            track.sample_rate.max(1),
            track.channels.max(1),
            track.audio_specific_config_full.clone(),
        ))
    } else {
        AudioTrackSpec::passthrough(name, language, track.sample_rate.max(1), track.channels.max(1), track.sample_entry.clone())
    }
}

fn validate_output_audio_codec(output: &Path, track: &mp4::Mp4Track) -> R<()> {
    let extension = output.extension().and_then(|value| value.to_str()).unwrap_or("");
    if extension.eq_ignore_ascii_case("m4r") && !track.is_aac {
        return Err(format!("The {} audio track cannot be carried in M4R", track.codec));
    }
    if extension.eq_ignore_ascii_case("m4a") && !track.is_aac && track.codec != "alac" {
        return Err(format!("The {} audio track cannot be carried in M4A", track.codec));
    }
    Ok(())
}

fn ordered_audio_tracks(tracks: &[mp4::Mp4Track]) -> Vec<&mp4::Mp4Track> {
    let mut audio: Vec<_> = tracks.iter().filter(|track| &track.handler == b"soun").collect();
    let is_secondary = |name: &str| {
        let name = name.to_ascii_lowercase();
        ["commentary", "description", "visually impaired", "director"]
            .iter().any(|word| name.contains(word))
    };
    let preferred = audio.iter().enumerate()
        .filter(|(_, track)| track.language_iso639_2 == *b"eng")
        .min_by_key(|(_, track)| (is_secondary(&track.handler_name), !track.default))
        .map(|(index, _)| index)
        .or_else(|| audio.iter().position(|track| track.default));
    if let Some(index) = preferred {
        let main = audio.remove(index);
        audio.insert(0, main);
    }
    audio
}

fn apply_source_audio_edit(writer: &mut Mp4Writer, index: usize, track: &mp4::Mp4Track) -> R<()> {
    let media_start = rescale_tick(
        u128::from(track.edit_media_start_ticks), track.timescale, track.sample_rate.max(1)
    )?;
    let duration_ms = rescale_tick(
        u128::from(track.presented_duration_movie_ticks), track.movie_timescale, 1000
    )?;
    let lead_ms = rescale_tick(
        u128::from(track.edit_lead_movie_ticks), track.movie_timescale, 1000
    )?;
    if media_start > 0 || lead_ms > 0 || duration_ms > 0 {
        writer.set_audio_edit(index, media_start, duration_ms, lead_ms)?;
    }
    Ok(())
}

/// Copy the encoded sound in a time window into an audio-only MP4.
///
/// Each track is cut at its own sample boundary; this keeps AAC and AC-3
/// payloads intact. The first sample's offset is retained as an edit-list lead.
pub fn copy_mp4_audio_window(input: &Path, output: &Path, start_ms: u64, end_ms: u64) -> R<()> {
    if start_ms >= end_ms {
        return Err("The audio window is empty".into());
    }
    let tracks = mp4::read_tracks(input)?;
    let audio = ordered_audio_tracks(&tracks);
    if audio.is_empty() {
        return Err("The source has no audio tracks".into());
    }
    let mut writer = Mp4Writer::create_audio_only(output, &MediaTags::default())?;
    let mut file = std::fs::File::open(input).map_err(|e| format!("Cannot open the source: {e}"))?;
    for track in audio {
        validate_output_audio_codec(output, track)?;
        if track.timescale == 0 || track.sample_durations.len() != track.sizes.len() {
            return Err("The source audio sample times are incomplete".into());
        }
        let index = writer.add_audio(audio_spec(track)?);
        if end_ms > track.presented_duration_ms() {
            return Err("The requested audio window exceeds the source presentation".into());
        }
        let lead_ms = rescale_tick(
            u128::from(track.edit_lead_movie_ticks), track.movie_timescale, 1000
        )?;
        if end_ms <= lead_ms {
            return Err("The requested audio window contains no sound".into());
        }
        let start_movie = u128::from(start_ms) * u128::from(track.movie_timescale) / 1000;
        let end_movie = u128::from(end_ms) * u128::from(track.movie_timescale) / 1000;
        let lead_movie = u128::from(track.edit_lead_movie_ticks);
        let media_start = u128::from(track.edit_media_start_ticks)
            + u128::from(rescale_tick(
                start_movie.saturating_sub(lead_movie), track.movie_timescale, track.timescale
            )?);
        let media_end = u128::from(track.edit_media_start_ticks)
            + u128::from(rescale_tick(
                end_movie.saturating_sub(lead_movie), track.movie_timescale, track.timescale
            )?);
        let mut starts = Vec::with_capacity(track.sample_durations.len());
        let mut clock = 0u128;
        for &duration in &track.sample_durations {
            starts.push(clock);
            clock += u128::from(duration);
        }
        let first = starts.iter().enumerate().position(|(i, &start)| {
            start + u128::from(track.sample_durations[i]) > media_start
        }).ok_or("The requested audio window starts after the source samples")?;
        let last = starts.iter().position(|&start| start >= media_end)
            .unwrap_or(starts.len());
        let first_copied = if track.is_aac { first.saturating_sub(1) } else { first };
        if last <= first_copied {
            return Err("The requested audio window contains no samples".into());
        }
        let selected_times = &track.sample_durations[first_copied..last];
        for sample_index in first_copied..last {
            let sample = mp4::read_sample(&mut file, track, sample_index)?;
            let sample = if track.is_aac { strip_aac_encoder_fill(&sample)? } else { sample };
            writer.write_audio_sample(index, &sample)?;
        }
        let durations = rescale_durations(selected_times, track.timescale, track.sample_rate.max(1))?;
        writer.set_audio_durations(index, &durations)?;
        let relative_start = rescale_tick(
            media_start.saturating_sub(starts[first_copied]), track.timescale, track.sample_rate.max(1)
        )?;
        let active_ms = end_ms - start_ms.max(lead_ms);
        writer.set_audio_edit(index, relative_start, active_ms, lead_ms.saturating_sub(start_ms))?;
    }
    writer.finish()
}

/// Remove a leading AAC fill element only when it carries encoder prose.
/// The remaining raw_data_block is bit-shifted as a whole, so coded channel
/// elements and their order are retained and the sample stays decodable.
fn strip_aac_encoder_fill(sample: &[u8]) -> R<Vec<u8>> {
    let bits = |at: usize, width: usize| -> Option<usize> {
        if at.checked_add(width)? > sample.len().checked_mul(8)? { return None; }
        let mut value = 0usize;
        for offset in at..at + width {
            value = (value << 1) | usize::from((sample[offset / 8] >> (7 - offset % 8)) & 1);
        }
        Some(value)
    };
    if bits(0, 3) != Some(6) { return Ok(sample.to_vec()); }
    let mut count = bits(3, 4).ok_or("Truncated AAC fill element")?;
    let mut header = 7usize;
    if count == 15 {
        count = 14 + bits(7, 8).ok_or("Truncated AAC fill element")?;
        header = 15;
    }
    let end = header.checked_add(count.checked_mul(8).ok_or("AAC fill is too long")?)
        .ok_or("AAC fill is too long")?;
    if end >= sample.len() * 8 { return Ok(sample.to_vec()); }
    let fill_bytes = &sample[..end.div_ceil(8)];
    let carries_encoder = metadata::FORBIDDEN_STRINGS.iter()
        .any(|needle| fill_bytes.windows(needle.len()).any(|part| part == *needle));
    if !carries_encoder { return Ok(sample.to_vec()); }
    let remaining = sample.len() * 8 - end;
    let mut clean = vec![0u8; remaining.div_ceil(8)];
    for bit in 0..remaining {
        if bits(end + bit, 1) == Some(1) {
            clean[bit / 8] |= 1 << (7 - bit % 8);
        }
    }
    Ok(clean)
}

/// Convert a track clock without accumulating per-sample rounding drift.
fn rescale_durations(durations: &[u32], source_scale: u32, target_scale: u32) -> R<Vec<u32>> {
    if source_scale == 0 || target_scale == 0 {
        return Err("The source track has an invalid clock".into());
    }
    let mut elapsed = 0u128;
    let mut last = 0u128;
    let mut converted = Vec::with_capacity(durations.len());
    for &duration in durations {
        elapsed += u128::from(duration);
        let next = (elapsed * u128::from(target_scale) + u128::from(source_scale / 2))
            / u128::from(source_scale);
        let delta = next.saturating_sub(last);
        converted.push(u32::try_from(delta).map_err(|_| "The source sample duration is too long")?);
        last = next;
    }
    Ok(converted)
}

fn rescale_tick(tick: u128, source_scale: u32, target_scale: u32) -> R<u64> {
    if source_scale == 0 || target_scale == 0 {
        return Err("The source track has an invalid clock".into());
    }
    let scaled = (tick * u128::from(target_scale) + u128::from(source_scale / 2))
        / u128::from(source_scale);
    u64::try_from(scaled).map_err(|_| "The source track clock is too long".into())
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
    if matches!(source::detect(source)?, SourceKind::Mp4) {
        let tracks = mp4::read_tracks(source)?;
        let video = tracks.iter().find(|t| t.is_video() && t.codec == "avc1")
            .ok_or("Preview requires an AVC picture track")?;
        if video.sizes.is_empty() || video.timescale == 0 || video.sample_delta == 0 {
            return Err("The movie has no timed pictures".into());
        }
        let mut decoder = BaselineH264Decoder::from_avcc(&video.avcc_record)?;
        let mut file = std::fs::File::open(source).map_err(|e| e.to_string())?;
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        for index in 0..video.sizes.len() {
            let sample = mp4::read_sample(&mut file, video, index)?;
            let picture = decoder.decode_avcc_sample(&sample)?;
            let (w, h) = fit(picture.width, picture.height);
            let (y, u, v) = if (w, h) == (picture.width, picture.height) {
                (picture.y, picture.u, picture.v)
            } else {
                scale::upscale_yuv420p(
                    &topology, &picture.y, &picture.u, &picture.v,
                    picture.width, picture.height, w, h,
                )
            };
            let ticks = index as i128 * i128::from(video.sample_delta)
                + i128::from(video.composition_offsets.get(index).copied().unwrap_or(0));
            let ms = i64::try_from(ticks * 1000 / i128::from(video.timescale))
                .map_err(|_| "Picture time exceeds the preview clock")?;
            if !frame(to_rgba(&y, &u, &v, w, h), (w as u32, h as u32), ms) {
                break;
            }
        }
        return Ok(());
    }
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
