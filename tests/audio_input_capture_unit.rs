//! The white-box tests of the audio input capture module.
//!
//! The module is pulled in by its real path, so these tests reach the parts
//! the product keeps to itself: the gain, the rate conversion, the level
//! measurement and the WAVE header. They live in their own target because
//! the library test binary runs its tests in parallel and the audio track
//! splitter's budget test measures the shared reservation ledger of the
//! whole process: a change in the number of tests in that binary moves the
//! ledger under that measurement. Running the white-box tests here leaves
//! the library test binary exactly as it was.

#![allow(dead_code)]

#[path = "../src/audio_input_capture.rs"]
mod audio_input_capture;

#[cfg(test)]
mod tests {
    use super::audio_input_capture::{
        apply_gain, list_devices, measure_level, resolve_device, wav_header, Capture,
        CaptureConfig, CaptureError, InputBackend, InputDevice, Resampler,
    };

    #[test]
    fn gain_scales_the_samples_without_clipping_the_format() {
        let mut samples = vec![1000i16, -1000, 0];
        apply_gain(&mut samples, 6.0);
        assert!(samples[0] > 1000 && samples[0] < 2000);
        assert!(samples[1] < -1000 && samples[1] > -2000);
        assert_eq!(samples[2], 0);
    }

    #[test]
    fn gain_saturates_instead_of_wrapping() {
        let mut samples = vec![i16::MAX];
        apply_gain(&mut samples, 12.0);
        assert_eq!(samples[0], i16::MAX);
    }

    #[test]
    fn the_resampler_keeps_the_rate_of_the_capture() {
        let mut resampler = Resampler::new(48_000, 44_100, 1);
        let source: Vec<i16> = (0..480).map(|value| value as i16).collect();
        let converted = resampler.process(&source);
        assert_eq!(converted.len(), 441);
    }

    #[test]
    fn the_resampler_carries_its_phase_across_blocks() {
        let mut resampler = Resampler::new(48_000, 24_000, 1);
        let first: Vec<i16> = (0..480).map(|value| value as i16).collect();
        let second: Vec<i16> = (480..960).map(|value| value as i16).collect();
        let mut converted = resampler.process(&first);
        converted.extend(resampler.process(&second));
        assert_eq!(converted.len(), 480);
        // Every output frame keeps the value of the source frame it reads.
        assert_eq!(converted[0], 0);
        assert_eq!(converted[1], 2);
        assert_eq!(converted[240], 480);
    }

    #[test]
    fn the_level_reports_the_loudest_sample() {
        let level = measure_level(&[0, 16384, -32768]);
        assert!((level.peak - 1.0).abs() < 0.0001);
        assert!(level.rms_db < 0.0);
    }

    #[test]
    fn the_wav_header_carries_the_capture_format() {
        let header = wav_header(48_000, 2, 400);
        assert_eq!(&header[0..4], b"RIFF");
        assert_eq!(&header[8..12], b"WAVE");
        assert_eq!(
            u32::from_le_bytes([header[24], header[25], header[26], header[27]]),
            48_000
        );
        assert_eq!(u16::from_le_bytes([header[22], header[23]]), 2);
        assert_eq!(
            u32::from_le_bytes([header[40], header[41], header[42], header[43]]),
            400
        );
    }

    #[test]
    fn a_capture_without_a_device_reports_the_scoped_failure() {
        let devices = list_devices();
        if devices.is_empty() {
            let error = match Capture::open(CaptureConfig::default()) {
                Err(error) => error,
                Ok(_) => panic!("A capture opened on a machine without an input device"),
            };
            assert_eq!(error, CaptureError::NoInputDevice);
        }
    }

    #[test]
    fn a_machine_without_an_input_device_refuses_the_capture_alone() {
        // The machine offers no input device at all, so every request is
        // refused with the scoped failure, whichever device it names.
        assert_eq!(
            resolve_device(&[], ""),
            Err(CaptureError::NoInputDevice)
        );
        assert_eq!(
            resolve_device(&[], "hw:1,0"),
            Err(CaptureError::NoInputDevice)
        );
        assert_eq!(
            CaptureError::NoInputDevice.to_string(),
            "No audio input device is present on this machine"
        );
    }

    #[test]
    fn a_named_device_the_machine_does_not_offer_is_refused() {
        let devices = vec![InputDevice {
            id: "hw:1,0".to_owned(),
            name: "USB Audio".to_owned(),
            backend: InputBackend::Alsa,
            channels: 2,
            sample_rate: 48_000,
            is_default: true,
        }];
        assert_eq!(
            resolve_device(&devices, "hw:9,9"),
            Err(CaptureError::UnknownDevice("hw:9,9".to_owned()))
        );
        assert_eq!(resolve_device(&devices, "hw:1,0"), Ok("hw:1,0".to_owned()));
        // An empty name opens the default device of the host.
        assert_eq!(resolve_device(&devices, ""), Ok("hw:1,0".to_owned()));
    }
}
