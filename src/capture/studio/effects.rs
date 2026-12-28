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

/// Floating-point counterpart to [`apply_mic_effects`] that preserves full
/// 24-bit+ precision for high-bit-depth recording sinks.
pub fn apply_mic_effects_f32(pcm: &mut [f32], fx: &MicEffects) {
    let gate = fx.noise_gate_dbfs;
    let threshold = fx.compressor_threshold_dbfs;
    let ratio = fx.compressor_ratio.clamp(1.0, 20.0);
    let transparent = ratio <= 1.0 && fx.gain_db_tenths == 0;
    let gain_factor = 10f64.powf(f64::from(fx.gain_db_tenths.clamp(-200, 200)) / 200.0);
    for sample in pcm.iter_mut() {
        let level_lin = f64::from(*sample).abs();
        let dbfs = if level_lin <= f64::EPSILON {
            -1_000
        } else {
            (20.0 * level_lin.log10() * 10.0).round() as i32
        };
        if dbfs < gate {
            *sample = 0.0;
            continue;
        }
        if transparent {
            continue;
        }
        let sign = if *sample < 0.0 { -1.0 } else { 1.0 };
        let mut level = 200.0 * level_lin.log10();
        if level > f64::from(threshold) && ratio > 1.0 {
            level = f64::from(threshold) + (level - f64::from(threshold)) / f64::from(ratio);
        }
        let amplitude = 10f64.powf(level / 200.0) * gain_factor;
        *sample = (sign * amplitude).clamp(-1.0, 1.0) as f32;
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

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::super::ai::assist_for;

    struct FixedAssist(Suggestion);
    impl Assist for FixedAssist {
        fn suggest(&self, _prompt: &str) -> R<Suggestion> {
            Ok(self.0)
        }
    }

    struct FailingAssist;
    impl Assist for FailingAssist {
        fn suggest(&self, _prompt: &str) -> R<Suggestion> {
            Err("Set up the local AI connection to use AI assistance".into())
        }
    }

    #[test]
    fn camera_effects_validate_their_ranges() {
        let fx = CameraEffects::default();
        assert!(fx.validate().is_ok());
        let mut bad = fx;
        bad.exposure = 5.0;
        assert!(bad.validate().is_err());
        bad.exposure = 1.0;
        bad.white_balance = [0.4, 1.0];
        assert!(bad.validate().is_err());
    }

    #[test]
    fn neutral_camera_effects_are_the_identity() {
        let mut frame = Frame::solid([100, 150, 200, 255], 4, 4, 0);
        let before = frame.clone();
        apply_camera_effects(&mut frame, &CameraEffects::default());
        assert_eq!(frame, before);
    }

    #[test]
    fn exposure_and_white_balance_move_the_pixels() {
        let mut frame = Frame::solid([100, 100, 100, 255], 2, 2, 0);
        apply_camera_effects(
            &mut frame,
            &CameraEffects {
                exposure: 2.0,
                ..CameraEffects::default()
            },
        );
        assert_eq!(frame.pixel(0, 0), [200, 200, 200, 255]);
        // Clamping holds at the extremes.
        apply_camera_effects(
            &mut frame,
            &CameraEffects {
                exposure: 4.0,
                ..CameraEffects::default()
            },
        );
        assert_eq!(frame.pixel(0, 0), [255, 255, 255, 255]);
        // White balance: red gain raises red, blue gain raises blue, green
        // stays the reference.
        let mut frame = Frame::solid([10, 20, 30, 255], 2, 2, 0);
        apply_camera_effects(
            &mut frame,
            &CameraEffects {
                white_balance: [2.0, 1.5],
                ..CameraEffects::default()
            },
        );
        let p = frame.pixel(0, 0);
        assert_eq!(p[0], 15, "blue channel times its gain");
        assert_eq!(p[1], 20, "green is the reference");
        assert_eq!(p[2], 60, "red channel times its gain");
    }

    #[test]
    fn background_removal_swaps_the_wall_and_keeps_the_subject() {
        // A green wall with a distinct subject in the middle.
        let mut frame = Frame::solid([0, 200, 0, 255], 16, 16, 0);
        for y in 5..11 {
            for x in 5..11 {
                frame.set_pixel(x, y, [220, 30, 30, 255]);
            }
        }
        apply_camera_effects(
            &mut frame,
            &CameraEffects {
                background_removal: true,
                ..CameraEffects::default()
            },
        );
        // The wall is now the studio backdrop.
        assert_eq!(frame.pixel(0, 0), STUDIO_BACKDROP);
        assert_eq!(frame.pixel(15, 15), STUDIO_BACKDROP);
        // The subject survives.
        assert_eq!(frame.pixel(8, 8), [220, 30, 30, 255]);
        // The border colour drives the decision: it is the backdrop, so a
        // frame whose border carries one colour has that colour replaced and
        // everything that differs from it kept.
        let mut inverted = Frame::solid([220, 30, 30, 255], 16, 16, 0);
        for y in 5..11 {
            for x in 5..11 {
                inverted.set_pixel(x, y, [0, 200, 0, 255]);
            }
        }
        apply_camera_effects(
            &mut inverted,
            &CameraEffects {
                background_removal: true,
                ..CameraEffects::default()
            },
        );
        assert_eq!(inverted.pixel(0, 0), STUDIO_BACKDROP, "the border goes");
        assert_eq!(inverted.pixel(8, 8), [0, 200, 0, 255], "the inner wall stays");
    }

    #[test]
    fn mic_effects_validate_their_ranges() {
        let fx = MicEffects::default();
        assert!(fx.validate().is_ok());
        let mut bad = fx;
        bad.noise_gate_dbfs = 10;
        assert!(bad.validate().is_err());
        bad.noise_gate_dbfs = -400;
        bad.compressor_ratio = 0.5;
        assert!(bad.validate().is_err());
        bad.compressor_ratio = 4.0;
        bad.compressor_threshold_dbfs = 5;
        assert!(bad.validate().is_err());
        bad.compressor_threshold_dbfs = -120;
        bad.gain_db_tenths = 300;
        assert!(bad.validate().is_err());
    }

    #[test]
    fn the_noise_gate_mutes_quiet_samples_only() {
        let fx = MicEffects {
            noise_gate_dbfs: -400,
            ..MicEffects::default()
        };
        // -40 dBFS is about 328 in 16-bit amplitude.
        let mut pcm = vec![100i16, 1_000, 3_000, 10_000];
        apply_mic_effects(&mut pcm, &fx);
        assert_eq!(pcm[0], 0, "the quietest sample is gated");
        assert!(pcm[1] > 0 && pcm[2] > 0 && pcm[3] > 0, "loud samples survive: {pcm:?}");
        // Digital silence is always gated, even with the gate wide open.
        let open = MicEffects {
            noise_gate_dbfs: -600,
            ..MicEffects::default()
        };
        let mut pcm = vec![0i16, 500];
        apply_mic_effects(&mut pcm, &open);
        assert_eq!(pcm[0], 0);
        assert!(pcm[1] != 0);
    }

    #[test]
    fn the_compressor_squashes_above_its_threshold() {
        let fx = MicEffects {
            compressor_ratio: 4.0,
            compressor_threshold_dbfs: -200,
            ..MicEffects::default()
        };
        // A -6 dBFS sample (about 16384) squashed 4:1 about -20 dBFS lands
        // well below its input; a -30 dBFS sample below the threshold is
        // untouched.
        let mut pcm = vec![16_384i16, 1_638];
        let before = pcm.clone();
        apply_mic_effects(&mut pcm, &fx);
        assert!(pcm[0].abs() < before[0].abs(), "the loud sample is squashed");
        assert!(pcm[0].abs() > 0);
        // The quiet sample sits below the -20 dB threshold: unchanged within
        // the rounding of the dBFS level estimate.
        assert!((pcm[1] - before[1]).unsigned_abs() <= 8, "got {:?}", pcm[1]);
    }

    #[test]
    fn mic_gain_scales_and_off_is_transparent() {
        let boost = MicEffects {
            gain_db_tenths: 60,
            compressor_ratio: 1.0,
            compressor_threshold_dbfs: -200,
            noise_gate_dbfs: -600,
            ..MicEffects::default()
        };
        let mut pcm = vec![3_277i16];
        apply_mic_effects(&mut pcm, &boost);
        // +6 dB doubles the amplitude.
        assert!((6_500..6_600).contains(&pcm[0]), "got {}", pcm[0]);
        // Neutral parameters leave a loud sample essentially untouched.
        let mut pcm = vec![16_384i16];
        apply_mic_effects(&mut pcm, &MicEffects::default());
        assert!(pcm[0].unsigned_abs().abs_diff(16_384) <= 2, "got {}", pcm[0]);
    }

    #[test]
    fn ai_suggestions_reach_the_effects() {
        let mut camera = CameraEffects::default();
        let mut mic = MicEffects::default();
        let assist = FixedAssist(Suggestion::SetNoiseGateDbfs(-450));
        assert_eq!(
            suggest_effects(&assist, &mut camera, &mut mic, "tune", "ctx").unwrap(),
            Suggestion::SetNoiseGateDbfs(-450)
        );
        assert_eq!(mic.noise_gate_dbfs, -450);
        assert_eq!(camera, CameraEffects::default(), "the camera is untouched");

        let assist = FixedAssist(Suggestion::SetCameraExposurePercent(150));
        suggest_effects(&assist, &mut camera, &mut mic, "tune", "ctx").unwrap();
        assert!((camera.exposure - 1.5).abs() < f32::EPSILON);

        // Start/stop suggestions change nothing.
        let before_mic = mic;
        let assist = FixedAssist(Suggestion::StartRecording);
        suggest_effects(&assist, &mut camera, &mut mic, "tune", "ctx").unwrap();
        assert_eq!(mic, before_mic);
    }

    #[test]
    fn ai_off_and_ai_unreachable_keep_the_defaults() {
        let mut camera = CameraEffects::default();
        let mut mic = MicEffects::default();
        let off = assist_for(false);
        assert_eq!(
            suggest_effects(&*off, &mut camera, &mut mic, "tune", "ctx").unwrap(),
            Suggestion::None
        );
        assert_eq!(camera, CameraEffects::default());
        assert_eq!(mic, MicEffects::default());
        // An unreachable backend reports and changes nothing.
        let err = suggest_effects(&FailingAssist, &mut camera, &mut mic, "t", "c").unwrap_err();
        assert!(err.contains("local AI connection"));
        assert_eq!(mic, MicEffects::default());
        assert_eq!(camera, CameraEffects::default());
    }

    #[test]
    fn frame_brightness_reads_the_picture() {
        let dark = Frame::solid([10, 10, 10, 255], 4, 4, 0);
        assert!(frame_brightness(&dark) < 20);
        let bright = Frame::solid([240, 240, 240, 255], 4, 4, 0);
        assert!(frame_brightness(&bright) > 200);
    }
}
