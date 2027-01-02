//! Camera and microphone effects shared by every Studio channel.
//!
//! The effects are hardware-agnostic in the strictest sense: pure sample and
//! pixel maths that run identically on every channel and every platform, so
//! a camera effect behaves the same whether the pixels come from a USB webcam
//! or an SDI card, and a mic effect behaves the same on every input device.
//! The AI assist may propose effect parameters; with AI off, or unreachable,
//! the effects keep their defaults and everything still works.

use super::super::ai::{render_prompt, Assist, Suggestion};
use super::super::frame::{luma, Frame, R};
use super::filters::colour_distance;

/// Camera effect parameters, applied to every camera channel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraEffects {
    /// Replace the background with a neutral studio backdrop.
    pub background_removal: bool,
    /// Exposure multiplier, 0.25..4.0; 1.0 is neutral.
    pub exposure: f32,
    /// White balance as red and blue channel gains, 0.5..2.0 each; 1.0 is
    /// neutral. Green is the reference channel and stays untouched.
    pub white_balance: [f32; 2],
}

impl Default for CameraEffects {
    fn default() -> Self {
        Self {
            background_removal: false,
            exposure: 1.0,
            white_balance: [1.0, 1.0],
        }
    }
}

impl CameraEffects {
    pub fn validate(&self) -> R<()> {
        if !(0.25..=4.0).contains(&self.exposure) {
            return Err("Camera exposure must be between 0.25 and 4".into());
        }
        for gain in self.white_balance {
            if !(0.5..=2.0).contains(&gain) {
                return Err("Camera white balance gains must be between 0.5 and 2".into());
            }
        }
        Ok(())
    }
}

/// The neutral studio backdrop background removal swaps in: a dim blue-grey
/// that reads as a studio wall on any monitor.
pub const STUDIO_BACKDROP: [u8; 4] = [74, 62, 54, 255];

/// Background removal threshold: pixels within this Chebyshev distance of the
/// border colour are background.
const BACKGROUND_DISTANCE: u32 = 48;

/// The average colour of a frame's border pixels: the dominant colour a real
/// camera setup puts around the subject.
fn border_colour(frame: &Frame) -> [u8; 3] {
    let mut sum = [0u64; 3];
    let mut count = 0u64;
    let mut accumulate = |pixel: [u8; 4]| {
        // BGRA order: blue, green, red.
        sum[0] += pixel[0] as u64;
        sum[1] += pixel[1] as u64;
        sum[2] += pixel[2] as u64;
        count += 1;
    };
    for x in 0..frame.width {
        accumulate(frame.pixel(x, 0));
        accumulate(frame.pixel(x, frame.height - 1));
    }
    for y in 0..frame.height {
        accumulate(frame.pixel(0, y));
        accumulate(frame.pixel(frame.width - 1, y));
    }
    if count == 0 {
        return [0, 0, 0];
    }
    [
        (sum[0] / count) as u8,
        (sum[1] / count) as u8,
        (sum[2] / count) as u8,
    ]
}

/// Apply the camera effects in place: exposure and white balance first, then
/// background removal.
pub fn apply_camera_effects(frame: &mut Frame, fx: &CameraEffects) {
    let exposure = fx.exposure.clamp(0.25, 4.0);
    let red_gain = fx.white_balance[0].clamp(0.5, 2.0);
    let blue_gain = fx.white_balance[1].clamp(0.5, 2.0);
    for pixel in frame.bgra.chunks_exact_mut(4) {
        // BGRA order: blue, green, red.
        pixel[0] = (pixel[0] as f32 * blue_gain * exposure).round().clamp(0.0, 255.0) as u8;
        pixel[1] = (pixel[1] as f32 * exposure).round().clamp(0.0, 255.0) as u8;
        pixel[2] = (pixel[2] as f32 * red_gain * exposure).round().clamp(0.0, 255.0) as u8;
    }
    if fx.background_removal {
        remove_background(frame);
    }
}

/// Deterministic foreground segmentation: the border colour is the backdrop,
/// pixels close to it are replaced with the studio wall, and pixels far from
/// it are the subject. No model and no GPU - the same rule runs everywhere.
fn remove_background(frame: &mut Frame) {
    let border = border_colour(frame);
    let border_bgra = [border[0], border[1], border[2], 255];
    for pixel in frame.bgra.chunks_exact_mut(4) {
        let colour = [pixel[0], pixel[1], pixel[2], pixel[3]];
        if colour_distance(colour, border_bgra) <= BACKGROUND_DISTANCE {
            pixel.copy_from_slice(&STUDIO_BACKDROP);
        }
    }
}

/// Microphone effect parameters, applied to every microphone channel.
/// Levels are dBFS tenths (the same units the audio gate uses): -400 is
/// -40 dB.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MicEffects {
    /// Noise gate: samples quieter than this are muted. -600 is the most
    /// open setting and only mutes digital silence.
    pub noise_gate_dbfs: i32,
    /// Compressor ratio: 1.0 is off; 4.0 squashes everything above the
    /// threshold by four to one.
    pub compressor_ratio: f32,
    /// Compressor threshold in dBFS tenths.
    pub compressor_threshold_dbfs: i32,
    /// Output gain in dB tenths, -200..200; 0 is neutral.
    pub gain_db_tenths: i32,
}

impl Default for MicEffects {
    fn default() -> Self {
        Self {
            noise_gate_dbfs: -400,
            compressor_ratio: 1.0,
            compressor_threshold_dbfs: -120,
            gain_db_tenths: 0,
        }
    }
}

impl MicEffects {
    pub fn validate(&self) -> R<()> {
        if !(-600..=0).contains(&self.noise_gate_dbfs) {
            return Err("The noise gate must be between -600 and 0 dBFS tenths".into());
        }
        if !(1.0..=20.0).contains(&self.compressor_ratio) {
            return Err("The compressor ratio must be between 1 and 20".into());
        }
        if !(-200..=0).contains(&self.compressor_threshold_dbfs) {
            return Err("The compressor threshold must be between -200 and 0 dBFS tenths".into());
        }
        if !(-200..=200).contains(&self.gain_db_tenths) {
            return Err("The mic gain must be between -200 and 200 dB tenths".into());
        }
        Ok(())
    }
}

/// The dBFS level of one 16-bit sample, in tenths. Digital silence reads as
/// the lowest representable level.
fn sample_dbfs_tenths(sample: i16) -> i32 {
    let level = f32::from(sample).abs() / 32_768.0;
    if level <= f32::EPSILON {
        return -1_000;
    }
    (20.0 * level.log10() * 10.0).round() as i32
}

/// Apply the gate, the compressor and the gain to interleaved 16-bit PCM.
/// The gate mutes samples below its threshold, the compressor squashes
/// whatever is above its threshold by the ratio, and the gain scales the
/// result. Pure sample maths: every channel gets identical treatment. With
/// the compressor off and the gain neutral, samples that survive the gate
/// pass through bit-exact, so switching the effects off is transparent.
pub fn apply_mic_effects(pcm: &mut [i16], fx: &MicEffects) {
    let gate = fx.noise_gate_dbfs;
    let threshold = fx.compressor_threshold_dbfs;
    let ratio = fx.compressor_ratio.clamp(1.0, 20.0);
    let transparent = ratio <= 1.0 && fx.gain_db_tenths == 0;
    let gain_factor = 10f64.powf(f64::from(fx.gain_db_tenths.clamp(-200, 200)) / 200.0) as f32;
    for sample in pcm.iter_mut() {
        let dbfs = sample_dbfs_tenths(*sample);
        if dbfs < gate {
            *sample = 0;
            continue;
        }
        if transparent {
            continue;
        }
        let mut level = dbfs as f32;
        if level > threshold as f32 && ratio > 1.0 {
            level = threshold as f32 + (level - threshold as f32) / ratio;
        }
        let amplitude = 10f32.powf(level / 200.0) * 32_768.0 * gain_factor;
        *sample = amplitude.round().clamp(-32_768.0, 32_767.0) as i16;
    }
}

/// Ask the assist for effect suggestions and apply the ones it proposes to
/// the camera and microphone parameters. With AI off (or the backend
/// unreachable) the parameters stay exactly as they are: AI assists, it
/// never gates.
pub fn suggest_effects(
    assist: &dyn Assist,
    camera: &mut CameraEffects,
    mic: &mut MicEffects,
    task: &str,
    context: &str,
) -> R<Suggestion> {
    let prompt = render_prompt(task, context);
    let suggestion = assist.suggest(&prompt)?;
    match suggestion {
        Suggestion::SetNoiseGateDbfs(_) | Suggestion::SetMicGainDb(_) => {
            super::super::ai::apply_to_mic(mic, suggestion)?
        }
        Suggestion::SetCameraExposurePercent(_) => {
            super::super::ai::apply_to_camera(camera, suggestion)?
        }
        _ => {}
    }
    Ok(suggestion)
}

/// The luma of a frame, for channels that need a brightness reading (the
/// engine uses this to decide whether a camera feed deserves attention).
pub fn frame_brightness(frame: &Frame) -> u8 {
    if frame.bgra.is_empty() {
        return 0;
    }
    let mut sum = 0u64;
    for pixel in frame.bgra.chunks_exact(4) {
        sum += u64::from(luma([pixel[0], pixel[1], pixel[2], pixel[3]]));
    }
    (sum / (frame.bgra.len() / 4) as u64) as u8
}

