//! The in-house example extensions that ship with the product.
//!
//! Every example is written against exactly the C table a user-installed
//! library exports, so an example exercises the interface the product really
//! reads: the worker resolves the table, opens an instance through it and
//! calls the entry points through it. That keeps the examples honest as
//! documentation and as test fixtures, and it means a third party can copy an
//! example and replace its body with their own code.

use super::abi::{
    DiscExtensionAbi, DiscExtensionAudio, DiscExtensionFrame, DiscExtensionParameter, STATUS_ERROR,
    STATUS_OK,
};
use super::{ExtensionKind, ExtensionManifest, ExtensionParameter, ParameterKind};
use std::cell::Cell;
use std::ffi::c_void;
use std::ffi::CStr;
use std::mem::size_of;

thread_local! {
    /// Stream-wide frame coordinates `(start_frame, total_frames)` active for
    /// the current audio callback inside a worker process.
    static AUDIO_STREAM_CONTEXT: Cell<Option<(u64, u64)>> = const { Cell::new(None) };
}

/// Scoped guard that binds full-stream audio coordinates for one worker
/// `process_audio` invocation and restores the prior state on drop.
pub struct AudioStreamGuard {
    previous: Option<(u64, u64)>,
}

impl Drop for AudioStreamGuard {
    fn drop(&mut self) {
        AUDIO_STREAM_CONTEXT.with(|cell| cell.set(self.previous));
    }
}

/// Binds `(start_frame, total_frames)` so built-in audio filters compute
/// position-dependent envelopes against the complete audio stream rather than
/// a local chunk or worker stripe.
pub fn enter_audio_stream_context(start_frame: u64, total_frames: u64) -> AudioStreamGuard {
    let previous =
        AUDIO_STREAM_CONTEXT.with(|cell| cell.replace(Some((start_frame, total_frames))));
    AudioStreamGuard { previous }
}

/// The identifiers the product ships. An install manifest naming any other
/// identifier with a built-in payload is refused.
pub const BUILT_IN_IDS: [&str; 3] = ["pattern_source", "scanline_filter", "gain_filter"];

/// The manifest a built-in extension carries before the user changes it.
pub fn manifest(id: &str) -> Option<ExtensionManifest> {
    let (name, kind, parameters) = match id {
        "pattern_source" => (
            "Test pattern source",
            ExtensionKind::FrameSource,
            vec![
                ExtensionParameter {
                    name: "pattern".into(),
                    kind: ParameterKind::Integer,
                    default: 0.0,
                    minimum: 0.0,
                    maximum: 4.0,
                    unit: Some("index".into()),
                    description: "0 bars, 1 gradient, 2 checker, 3 ramp, 4 solid".into(),
                },
                ExtensionParameter {
                    name: "intensity".into(),
                    kind: ParameterKind::Float,
                    default: 1.0,
                    minimum: 0.0,
                    maximum: 1.0,
                    unit: Some("ratio".into()),
                    description: "How far the pattern swings away from mid grey".into(),
                },
            ],
        ),
        "scanline_filter" => (
            "Scanline filter",
            ExtensionKind::VideoFilter,
            vec![
                ExtensionParameter {
                    name: "strength".into(),
                    kind: ParameterKind::Float,
                    default: 0.25,
                    minimum: 0.0,
                    maximum: 1.0,
                    unit: Some("ratio".into()),
                    description: "How far a darkened band falls away from the picture".into(),
                },
                ExtensionParameter {
                    name: "period".into(),
                    kind: ParameterKind::Integer,
                    default: 2.0,
                    minimum: 1.0,
                    maximum: 64.0,
                    unit: Some("rows".into()),
                    description: "Rows per band".into(),
                },
            ],
        ),
        "gain_filter" => (
            "Gain filter",
            ExtensionKind::AudioFilter,
            vec![
                ExtensionParameter {
                    name: "gain_db".into(),
                    kind: ParameterKind::Float,
                    default: 0.0,
                    minimum: -24.0,
                    maximum: 24.0,
                    unit: Some("dB".into()),
                    description: "Applied gain".into(),
                },
                ExtensionParameter {
                    name: "fade_ms".into(),
                    kind: ParameterKind::Float,
                    default: 0.0,
                    minimum: 0.0,
                    maximum: 5000.0,
                    unit: Some("ms".into()),
                    description: "Linear fade at the start and end of the block".into(),
                },
            ],
        ),
        _ => return None,
    };
    Some(ExtensionManifest {
        id: id.into(),
        name: name.into(),
        kind,
        payload: super::Payload::BuiltIn,
        library: None,
        abi: super::abi::ABI_VERSION,
        parameters,
        width: 0,
        height: 0,
        frames: 0,
        stateless: None,
    })
}

/// Reads one runtime setting out of the parameter block an extension was
/// opened with, falling back to `fallback` when the setting is absent.
///
/// # Safety
/// `parameters` names `count` entries, each with a NUL-terminated UTF-8 name.
unsafe fn setting(
    parameters: *const DiscExtensionParameter,
    count: u32,
    name: &str,
    fallback: f64,
) -> f64 {
    // SAFETY: the caller guarantees the block is live.
    let block = unsafe { std::slice::from_raw_parts(parameters, usize::try_from(count).unwrap_or(0)) };
    for entry in block {
        // SAFETY: each name is a NUL-terminated UTF-8 string owned by the host.
        let named = unsafe { CStr::from_ptr(entry.name as *const std::os::raw::c_char) }
            .to_str()
            .is_ok_and(|text| text == name);
        if named {
            return entry.value;
        }
    }
    fallback
}

struct PatternSource {
    pattern: i64,
    intensity: f64,
}

/// # Safety
/// `parameters` names `count` runtime settings and `instance` receives the
/// opened instance.
unsafe extern "C" fn open_pattern_source(
    parameters: *const DiscExtensionParameter,
    count: u32,
    instance: *mut *mut c_void,
) -> i32 {
    let pattern = unsafe { setting(parameters, count, "pattern", 0.0) };
    let intensity = unsafe { setting(parameters, count, "intensity", 1.0) };
    let opened = Box::into_raw(Box::new(PatternSource {
        pattern: pattern.round() as i64,
        intensity: intensity.clamp(0.0, 1.0),
    }));
    if instance.is_null() {
        // SAFETY: nobody can close an instance nobody received, so release it.
        unsafe { drop(Box::from_raw(opened)) };
        return STATUS_ERROR;
    }
    // SAFETY: the host supplied a writable out-pointing location.
    unsafe { *instance = opened.cast::<c_void>() };
    STATUS_OK
}

/// # Safety
/// `instance` is a pointer [`open_pattern_source`] produced and `frame`
/// describes a writable RGBA8 buffer.
unsafe extern "C" fn produce_pattern_source(
    instance: *mut c_void,
    frame: *mut DiscExtensionFrame,
) -> i32 {
    if instance.is_null() || frame.is_null() {
        return STATUS_ERROR;
    }
    // SAFETY: the host owns the instance and the frame buffer.
    let source: &PatternSource = unsafe { &*(instance as *const PatternSource) };
    let width = unsafe { (*frame).width } as usize;
    let height = unsafe { (*frame).height } as usize;
    let pixels = unsafe {
        std::slice::from_raw_parts_mut(
            (*frame).pixels as *mut u8,
            width.saturating_mul(height).saturating_mul(4),
        )
    };
    let bars = [
        [192, 192, 192],
        [192, 192, 0],
        [0, 192, 192],
        [0, 192, 0],
        [192, 0, 192],
        [192, 0, 0],
        [0, 0, 192],
        [32, 32, 32],
    ];
    for y in 0..height {
        for x in 0..width {
            let base = match source.pattern {
                1 => [
                    (x * 255 / width.max(1)) as u8,
                    (y * 255 / height.max(1)) as u8,
                    128u8,
                ],
                2 => {
                    let cell = if (x / 32 + y / 32) % 2 == 0 { 235 } else { 20 };
                    [cell, cell, cell]
                }
                3 => [
                    ((x + y) * 255 / (width + height).max(1)) as u8,
                    ((x + 2 * y) * 255 / (2 * width + height).max(1)) as u8,
                    128u8,
                ],
                4 => [128, 128, 128],
                _ => bars[(x * bars.len() / width.max(1)).min(bars.len() - 1)],
            };
            let offset = (y * width + x) * 4;
            for channel in 0..3 {
                let swung = 128.0 + (f64::from(base[channel]) - 128.0) * source.intensity;
                pixels[offset + channel] = swung.clamp(0.0, 255.0) as u8;
            }
            pixels[offset + 3] = 255;
        }
    }
    STATUS_OK
}

/// # Safety
/// `instance` is a pointer [`open_pattern_source`] produced.
unsafe extern "C" fn close_pattern_source(instance: *mut c_void) {
    if !instance.is_null() {
        // SAFETY: the instance was boxed by `open_pattern_source` and is not
        // borrowed anywhere else.
        unsafe { drop(Box::from_raw(instance as *mut PatternSource)) };
    }
}

static PATTERN_SOURCE: DiscExtensionAbi = DiscExtensionAbi {
    abi_version: super::abi::ABI_VERSION,
    table_size: size_of::<DiscExtensionAbi>() as u32,
    kind: 0,
    reserved: [0; 5],
    open: Some(open_pattern_source),
    process_video: None,
    process_audio: None,
    produce_frame: Some(produce_pattern_source),
    close: Some(close_pattern_source),
};

struct Scanline {
    strength: f64,
    period: i64,
}

/// # Safety
/// `parameters` names `count` runtime settings and `instance` receives the
/// opened instance.
unsafe extern "C" fn open_scanline_filter(
    parameters: *const DiscExtensionParameter,
    count: u32,
    instance: *mut *mut c_void,
) -> i32 {
    let strength = unsafe { setting(parameters, count, "strength", 0.25) };
    let period = unsafe { setting(parameters, count, "period", 2.0) };
    let opened = Box::into_raw(Box::new(Scanline {
        strength: strength.clamp(0.0, 1.0),
        period: (period.round() as i64).max(1),
    }));
    if instance.is_null() {
        // SAFETY: nobody can close an instance nobody received, so release it.
        unsafe { drop(Box::from_raw(opened)) };
        return STATUS_ERROR;
    }
    // SAFETY: the host supplied a writable out-pointing location.
    unsafe { *instance = opened.cast::<c_void>() };
    STATUS_OK
}

/// # Safety
/// `instance` is a pointer [`open_scanline_filter`] produced and `frame`
/// describes a writable RGBA8 buffer.
unsafe extern "C" fn process_scanline_filter(
    instance: *mut c_void,
    frame: *const DiscExtensionFrame,
) -> i32 {
    if instance.is_null() || frame.is_null() {
        return STATUS_ERROR;
    }
    // SAFETY: the host owns the instance and the frame buffer.
    let filter: &Scanline = unsafe { &*(instance as *const Scanline) };
    let width = unsafe { (*frame).width } as usize;
    let height = unsafe { (*frame).height } as usize;
    // SAFETY: the frame describes `width * height` RGBA8 pixels.
    let pixels = unsafe {
        std::slice::from_raw_parts_mut(
            (*frame).pixels as *mut u8,
            width.saturating_mul(height).saturating_mul(4),
        )
    };
    for y in 0..height {
        if (y as i64 / filter.period) % 2 != 0 {
            continue;
        }
        for x in 0..width {
            let offset = (y * width + x) * 4;
            for channel in 0..3 {
                let swung =
                    128.0 + (f64::from(pixels[offset + channel]) - 128.0) * (1.0 - filter.strength);
                pixels[offset + channel] = swung.clamp(0.0, 255.0) as u8;
            }
        }
    }
    STATUS_OK
}

/// # Safety
/// `instance` is a pointer [`open_scanline_filter`] produced.
unsafe extern "C" fn close_scanline_filter(instance: *mut c_void) {
    if !instance.is_null() {
        // SAFETY: the instance was boxed by `open_scanline_filter`.
        unsafe { drop(Box::from_raw(instance as *mut Scanline)) };
    }
}

static SCANLINE_FILTER: DiscExtensionAbi = DiscExtensionAbi {
    abi_version: super::abi::ABI_VERSION,
    table_size: size_of::<DiscExtensionAbi>() as u32,
    kind: 1,
    reserved: [0; 5],
    open: Some(open_scanline_filter),
    process_video: Some(process_scanline_filter),
    process_audio: None,
    produce_frame: None,
    close: Some(close_scanline_filter),
};

struct Gain {
    gain: f64,
    fade_ms: f64,
}

/// # Safety
/// `parameters` names `count` runtime settings and `instance` receives the
/// opened instance.
unsafe extern "C" fn open_gain_filter(
    parameters: *const DiscExtensionParameter,
    count: u32,
    instance: *mut *mut c_void,
) -> i32 {
    let gain_db = unsafe { setting(parameters, count, "gain_db", 0.0) };
    let fade_ms = unsafe { setting(parameters, count, "fade_ms", 0.0) };
    let opened = Box::into_raw(Box::new(Gain {
        gain: 10f64.powf(gain_db.clamp(-60.0, 60.0) / 20.0),
        fade_ms: fade_ms.max(0.0),
    }));
    if instance.is_null() {
        // SAFETY: nobody can close an instance nobody received, so release it.
        unsafe { drop(Box::from_raw(opened)) };
        return STATUS_ERROR;
    }
    // SAFETY: the host supplied a writable out-pointing location.
    unsafe { *instance = opened.cast::<c_void>() };
    STATUS_OK
}

/// # Safety
/// `instance` is a pointer [`open_gain_filter`] produced and `audio`
/// describes a writable float32 block.
unsafe extern "C" fn process_gain_filter(
    instance: *mut c_void,
    audio: *const DiscExtensionAudio,
) -> i32 {
    if instance.is_null() || audio.is_null() {
        return STATUS_ERROR;
    }
    // SAFETY: the host owns the instance and the sample block.
    let filter: &Gain = unsafe { &*(instance as *const Gain) };
    let frames = unsafe { (*audio).frames } as usize;
    let channels = unsafe { (*audio).channels } as usize;
    let rate = unsafe { (*audio).sample_rate };
    let channels_nz = channels.max(1);
    // SAFETY: the block describes `frames * channels` float32 samples.
    let samples = unsafe {
        std::slice::from_raw_parts_mut(
            (*audio).samples as *mut f32,
            frames.saturating_mul(channels_nz),
        )
    };
    let (start_frame, total_frames) = AUDIO_STREAM_CONTEXT
        .with(|cell| cell.get())
        .unwrap_or_else(|| {
            let pts = unsafe { (*audio).pts_nanos };
            let inferred_start = if pts > 0 && rate > 0 {
                ((u128::from(pts as u64) * u128::from(rate) + 500_000_000) / 1_000_000_000) as u64
            } else {
                0
            };
            (inferred_start, inferred_start.saturating_add(frames as u64))
        });
    let total_frames = total_frames.max(start_frame.saturating_add(frames as u64));
    let fade = (filter.fade_ms * f64::from(rate) / 1000.0).floor() as u64;
    for frame_offset in 0..frames {
        let edge = if fade > 0 {
            let position = start_frame.saturating_add(frame_offset as u64);
            let raw = if position < fade {
                position as f64 / fade as f64
            } else if position.saturating_add(fade) > total_frames {
                total_frames.saturating_sub(position) as f64 / fade as f64
            } else {
                1.0
            };
            raw.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let base = frame_offset * channels_nz;
        for channel in 0..channels_nz {
            let mut value = f64::from(samples[base + channel]) * filter.gain;
            if fade > 0 {
                value *= edge;
            }
            samples[base + channel] = value.clamp(-1.0, 1.0) as f32;
        }
    }
    STATUS_OK
}

/// # Safety
/// `instance` is a pointer [`open_gain_filter`] produced.
unsafe extern "C" fn close_gain_filter(instance: *mut c_void) {
    if !instance.is_null() {
        // SAFETY: the instance was boxed by `open_gain_filter`.
        unsafe { drop(Box::from_raw(instance as *mut Gain)) };
    }
}

static GAIN_FILTER: DiscExtensionAbi = DiscExtensionAbi {
    abi_version: super::abi::ABI_VERSION,
    table_size: size_of::<DiscExtensionAbi>() as u32,
    kind: 2,
    reserved: [0; 5],
    open: Some(open_gain_filter),
    process_video: None,
    process_audio: Some(process_gain_filter),
    produce_frame: None,
    close: Some(close_gain_filter),
};

/// The C table a built-in extension exports, resolved by identifier.
pub fn table(id: &str) -> Option<&'static DiscExtensionAbi> {
    match id {
        "pattern_source" => Some(&PATTERN_SOURCE),
        "scanline_filter" => Some(&SCANLINE_FILTER),
        "gain_filter" => Some(&GAIN_FILTER),
        _ => None,
    }
}