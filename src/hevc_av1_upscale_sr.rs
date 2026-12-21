//! The native HEVC/AV1 encoding profile and super-resolution upscaler operation.
//!
//! The operation reads a genuine container through the shared footage reader,
//! super-resolves every decoded picture with the native picture engine, codes
//! the result with the crate's HEVC or AV1 intra coder, keeps every decoded
//! soundtrack as an AAC track, and writes a playback-only MP4.

use crate::crash_safe_mp4::{Recorder, Sample, Track};
use crate::footage;
use crate::hevc_av1::{self, Av1IntraKnobs, DecodedPicture, HevcIntraKnobs};
use crate::media_pipeline::{aac, color, mp4};
use crate::upscale_rust::{Engine, Plan, Route};
use serde_json::{json, Value};
use std::path::Path;

/// The sample rates the AAC encoder names in its AudioSpecificConfig. A
/// soundtrack at any other rate is resampled to 48 kHz rather than coded
/// under a level index that would misname it.
const AAC_SAMPLE_RATES: [u32; 6] = [96_000, 88_200, 64_000, 48_000, 44_100, 32_000];

/// The quantiser an operation codes with when the request names none.
const DEFAULT_QP: i32 = 16;

/// The audio bitrate an operation codes with when the request names none.
const DEFAULT_AUDIO_BITRATE_KBPS: u32 = 128;

/// Run the operation described by `x`.
///
/// The request carries `source` and `output` paths, an optional `scale`
/// (default two), optional explicit `width` and `height` targets, the
/// `codec` profile (`hevc` or `av1`), optional `denoise` and `sharpen`
/// flags, an optional AI `backend` command and `weights` path, the coding
/// `qp`, and the AAC `bitrate_kbps` of the preserved soundtracks.
pub fn operation(x: &Value) -> Result<Value, String> {
    let source = text(x, "source", "The operation needs a source picture")?;
    let output = text(x, "output", "The operation needs an output path")?;
    let scale = match x.get("scale") {
        None => 2.0,
        Some(value) => value
            .as_f64()
            .filter(|number| number.is_finite() && *number > 0.0)
            .ok_or_else(|| "scale must be a positive number".to_owned())?,
    };
    let width = x.get("width").and_then(Value::as_u64).unwrap_or(0);
    let height = x.get("height").and_then(Value::as_u64).unwrap_or(0);
    let av1 = match x.get("codec").and_then(Value::as_str).map(str::trim) {
        None | Some("") | Some("hevc") => false,
        Some("av1") => true,
        Some(other) => {
            return Err(format!(
                "'{other}' is not an encoding profile; the profiles are hevc and av1"
            ))
        }
    };
    let denoise = x.get("denoise").and_then(Value::as_bool).unwrap_or(true);
    let sharpen = x.get("sharpen").and_then(Value::as_bool).unwrap_or(true);
    let backend = x.get("backend").and_then(Value::as_str).unwrap_or("").to_owned();
    let weights = x
        .get("weights")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty());
    let qp = match x.get("qp") {
        None => DEFAULT_QP,
        Some(value) => {
            let qp = value.as_i64().ok_or_else(|| "qp must be an integer".to_owned())?;
            if !(0..=51).contains(&qp) {
                return Err("qp must be between 0 and 51".to_owned());
            }
            qp as i32
        }
    };
    let bitrate_kbps = match x.get("bitrate_kbps") {
        None => DEFAULT_AUDIO_BITRATE_KBPS,
        Some(value) => {
            let bits = value
                .as_u64()
                .ok_or_else(|| "bitrate_kbps must be a non-negative integer".to_owned())?;
            if bits == 0 {
                return Err("bitrate_kbps must be positive".to_owned());
            }
            u32::try_from(bits).map_err(|_| "bitrate_kbps is beyond the encoder".to_owned())?
        }
    };

    let clip = footage::read(Path::new(&source))?;
    let (sw, sh) = (clip.width, clip.height);
    if sw == 0 || sh == 0 || clip.frames.is_empty() {
        return Err("The source carries no pictures".to_owned());
    }

    // The target geometry: explicit dimensions win over the scale factor, and
    // one explicit dimension keeps the source aspect. The planar colour
    // conversion needs even dimensions, so an odd target is aligned up and
    // the engine replicates the edge it has.
    let (target_w, target_h) = if width > 0 && height > 0 {
        (width as usize, height as usize)
    } else if width > 0 {
        (
            width as usize,
            ((width as f64) * (sh as f64) / (sw as f64)).round().max(1.0) as usize,
        )
    } else if height > 0 {
        (
            ((height as f64) * (sw as f64) / (sh as f64)).round().max(1.0) as usize,
            height as usize,
        )
    } else {
        (
            ((sw as f64) * scale).round().max(1.0) as usize,
            ((sh as f64) * scale).round().max(1.0) as usize,
        )
    };
    let (cw, ch) = (target_w + target_w % 2, target_h + target_h % 2);
    let plan = Plan::validate(sw as u64, sh as u64, cw as u64, ch as u64)?;

    let mut engine = Engine::open(&backend, weights.map(Path::new), plan, denoise, sharpen)?;
    let mut hevc_knobs = HevcIntraKnobs::default();
    hevc_knobs.init_qp_minus26 = qp - 26;
    let mut av1_knobs = Av1IntraKnobs::default();
    av1_knobs.slice_qp = qp;

    let mut video_samples: Vec<Vec<u8>> = Vec::with_capacity(clip.frames.len());
    let mut video_bytes = 0u64;
    let mut config: Option<Vec<u8>> = None;
    for (index, frame) in clip.frames.iter().enumerate() {
        if frame.len() != plan.frame_bytes() {
            return Err(format!(
                "The source picture {index} is {} bytes; the plan expects {}",
                frame.len(),
                plan.frame_bytes()
            ));
        }
        let scaled = engine.upscale_frame(frame)?;
        if scaled.len() != plan.out_bytes() {
            return Err("The picture engine returned a picture of the wrong size".to_owned());
        }
        let (y, u, v) = color::rgb24_to_yuv420p(&scaled, cw, ch)?;
        let picture = DecodedPicture { width: cw, height: ch, y, u, v };
        let sample = if av1 {
            let encode = hevc_av1::encode_av1_intra(&picture, &av1_knobs)?;
            if index == 0 {
                config = Some(hevc_av1::build_av1c_from_sequence_header(&encode.sequence_header)?);
            }
            mp4_sample(&encode.frame)?
        } else {
            let encode = hevc_av1::encode_hevc_intra(&picture, &hevc_knobs)?;
            if index == 0 {
                config = Some(hevc_av1::build_hvcc_from_parameter_sets(
                    &encode.video_parameter_set,
                    &encode.sequence_parameter_set,
                    &encode.picture_parameter_set,
                    4,
                )?);
            }
            mp4_sample(&encode.slice)?
        };
        video_bytes += sample.len() as u64;
        video_samples.push(sample);
    }
    let config = config.ok_or_else(|| "The source carries no pictures".to_owned())?;

    // Every decoded soundtrack is coded and carried; none is dropped and
    // none is replaced by silence.
    let mut audio_frames: Vec<Vec<aac::EncodedAudioFrame>> = Vec::new();
    let mut audio_bytes = 0u64;
    let mut tracks = Vec::with_capacity(1 + clip.audio.len());
    let (clock, picture_ticks) =
        mp4::delayed_rate(clip.fps.0.max(1), clip.fps.1.max(1), 0)?;
    let (video_codec, config_box) = if av1 { (*b"av01", *b"av1C") } else { (*b"hvc1", *b"hvcC") };
    tracks.push(Track::picture_with_codec(
        cw as u32,
        ch as u32,
        clock,
        *b"und",
        video_codec,
        config_box,
        &config,
    ));
    for (index, soundtrack) in clip.audio.iter().enumerate() {
        let pcm: Vec<i16> = soundtrack
            .samples
            .iter()
            .map(|value| (f64::from(*value) * 32767.0).round().clamp(-32768.0, 32767.0) as i16)
            .collect();
        let sample_rate = if AAC_SAMPLE_RATES.contains(&soundtrack.sample_rate) {
            soundtrack.sample_rate
        } else {
            48_000
        };
        let pcm = if soundtrack.sample_rate == sample_rate {
            pcm
        } else {
            aac::resample_pcm_i16(&pcm, soundtrack.channels, soundtrack.sample_rate, sample_rate)
        };
        let encoder = aac::AacEncoder::new(sample_rate, u16::try_from(soundtrack.channels).map_err(|_| "The soundtrack has too many channels".to_owned())?, bitrate_kbps);
        let asc = encoder.audio_specific_config();
        let esds = aac_config(&asc, encoder.bitrate_kbps.saturating_mul(1_000));
        let mut track = Track::sound(
            *b"mp4a",
            encoder.sample_rate,
            encoder.channels,
            soundtrack.language,
            &esds,
        );
        track.name = if soundtrack.name.is_empty() {
            format!("Sound {}", index + 1)
        } else {
            soundtrack.name.clone()
        };
        let mut stream = aac::AacPcmStream::new(encoder);
        let mut frames = stream.push(&pcm);
        frames.extend(stream.finish());
        for frame in &frames {
            audio_bytes += frame.data.len() as u64;
        }
        audio_frames.push(frames);
        tracks.push(track);
    }

    let mut recorder = Recorder::create(Path::new(&output), &tracks)?;
    for sample in &video_samples {
        recorder.add_sample(
            0,
            &Sample {
                data: sample.as_slice(),
                duration: picture_ticks,
                is_key: true,
                composition_offset: 0,
            },
        )?;
    }
    for (index, frames) in audio_frames.iter().enumerate() {
        for frame in frames {
            recorder.add_sample(
                index + 1,
                &Sample {
                    data: frame.data.as_slice(),
                    duration: frame.samples_per_channel,
                    is_key: true,
                    composition_offset: 0,
                },
            )?;
        }
    }
    let summary = recorder.finish()?;

    let route = match engine.route() {
        Route::AiBackend => "ai_backend",
        Route::Model => "model",
        Route::Software => "software",
    };
    let (profile, level) = if av1 {
        let record = hevc_av1::parse_av1c(&config)?;
        (format!("av1 profile {}", record.profile), record.level_index as i64)
    } else {
        let record = hevc_av1::parse_hvcc(&config)?;
        (
            format!("hevc {}", record.profile_tier_level.profile_name()),
            record.profile_tier_level.level_idc as i64,
        )
    };
    Ok(json!({
        "operation": "hevc_av1_upscale_sr",
        "source": source,
        "output": output,
        "codec": if av1 { "av1" } else { "hevc" },
        "profile": profile,
        "level": level,
        "route": route,
        "source_width": sw,
        "source_height": sh,
        "width": cw,
        "height": ch,
        "frames": video_samples.len(),
        "audio_tracks": audio_frames.len(),
        "video_bytes": video_bytes,
        "audio_bytes": audio_bytes,
        "duration_ms": summary.tracks.first().map_or(0, |track| track.duration_ms),
    }))
}

/// Read a required text field of the request.
fn text(x: &Value, key: &str, missing: &str) -> Result<String, String> {
    x.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
        .ok_or_else(|| missing.to_owned())
}

/// Frame one network abstraction layer unit the way an MP4 sample carries it:
/// a four-byte big-endian length followed by the unit's bytes.
fn mp4_sample(nal: &[u8]) -> Result<Vec<u8>, String> {
    let length = u32::try_from(nal.len())
        .map_err(|_| "The coded picture is larger than a sample can carry".to_owned())?;
    let mut sample = Vec::with_capacity(nal.len() + 4);
    sample.extend_from_slice(&length.to_be_bytes());
    sample.extend_from_slice(nal);
    Ok(sample)
}

/// Build the `esds` box that describes an AAC track.
fn aac_config(asc: &[u8; 2], bitrate_bps: u32) -> Vec<u8> {
    let mut body = Vec::with_capacity(40);
    body.push(0x03);
    body.push(25);
    body.extend_from_slice(&1u16.to_be_bytes());
    body.push(0x00);
    body.push(0x04);
    body.push(17);
    body.push(0x40);
    body.push(0x15);
    body.extend_from_slice(&[0x00, 0x06, 0x00]);
    body.extend_from_slice(&bitrate_bps.to_be_bytes());
    body.extend_from_slice(&bitrate_bps.to_be_bytes());
    body.push(0x05);
    body.push(asc.len() as u8);
    body.extend_from_slice(asc);
    body.push(0x06);
    body.push(0x01);
    body.push(0x02);
    let mut esds = Vec::with_capacity(body.len() + 12);
    esds.extend_from_slice(&((body.len() + 12) as u32).to_be_bytes());
    esds.extend_from_slice(b"esds");
    esds.push(0);
    esds.extend_from_slice(&[0u8; 3]);
    esds.extend_from_slice(&body);
    esds
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio_mastering::Soundtrack;
    use crate::footage::Clip;
    use crate::media_pipeline::mp4::read_tracks;
    use crate::media_pipeline::types::MediaTags;
    use std::path::PathBuf;

    /// A scratch directory inside the work tree, unique to this process.
    fn scratch_dir(tag: &str) -> PathBuf {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat/tmp")
            .join(format!("upscale-sr-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("the scratch directory is created");
        dir
    }

    /// A real three-picture clip carrying two soundtracks, the shape every
    /// container the operation accepts carries: coded pictures and decoded
    /// sound that the operation must both preserve.
    fn source_clip(width: usize, height: usize) -> Clip {
        let frames: Vec<Vec<u8>> = (0..3)
            .map(|index| {
                let mut frame = vec![0u8; width * height * 3];
                for (at, pixel) in frame.chunks_exact_mut(3).enumerate() {
                    let x = at % width;
                    let y = at / width;
                    pixel[0] = (x * 4 + index * 30) as u8;
                    pixel[1] = (y * 5 + index * 17) as u8;
                    pixel[2] = ((x + y) * 3 + index * 9) as u8;
                }
                frame
            })
            .collect();
        let tone = |rate: u32, channels: usize, frequency: f32| -> Vec<f32> {
            (0..rate as usize / 10)
                .map(|i| {
                    let t = i as f32 / rate as f32;
                    (t * frequency * std::f32::consts::TAU).sin() * 0.5
                })
                .flat_map(|sample| std::iter::repeat_n(sample, channels))
                .collect()
        };
        Clip {
            width,
            height,
            fps: (25, 1),
            frames,
            audio: vec![
                Soundtrack::new(48_000, 2, tone(48_000, 2, 440.0)),
                Soundtrack::new(44_100, 1, tone(44_100, 1, 997.0)),
            ],
        }
    }

    /// Write the source container the operation reads.
    fn write_source(dir: &Path, tag: &str) -> PathBuf {
        let path = dir.join(format!("source-{tag}.mkv"));
        crate::container_input::write(
            &path,
            &source_clip(64, 48),
            400,
            &MediaTags::default(),
        )
        .expect("the source container is written");
        path
    }

    /// Run the operation through the engine dispatch, the way the command
    /// line and the served RPC both reach it.
    fn run(source: &Path, output: &Path, request: Value) -> Value {
        let mut input = request;
        input["source"] = json!(source.display().to_string());
        input["output"] = json!(output.display().to_string());
        crate::engine_cli::operation("hevc_av1_upscale_sr", &input.to_string())
            .expect("the operation runs")
    }

    /// The decoded pictures carry the source pattern rather than a blank fill.
    fn asserts_pattern(frames: &[Vec<u8>]) {
        let mut distinct = std::collections::BTreeSet::new();
        for byte in frames.iter().flatten() {
            distinct.insert(*byte);
        }
        assert!(
            distinct.len() > 16,
            "the decoded pictures carry only {} distinct values",
            distinct.len()
        );
    }

    #[test]
    fn the_hevc_profile_upscales_and_keeps_every_soundtrack() {
        let dir = scratch_dir("hevc");
        let source = write_source(&dir, "hevc");
        let output = dir.join("out-hevc.mp4");
        let result = run(&source, &output, json!({"codec": "hevc", "scale": 2}));

        assert_eq!(result["operation"], "hevc_av1_upscale_sr");
        assert_eq!(result["codec"], "hevc");
        assert_eq!(result["profile"], "hevc main");
        assert_eq!(result["level"], 93);
        assert_eq!(result["route"], "software");
        assert_eq!(result["width"], 128);
        assert_eq!(result["height"], 96);
        assert_eq!(result["frames"], 3);
        assert_eq!(result["audio_tracks"], 2);
        assert!(result["video_bytes"].as_u64().is_some_and(|n| n > 0));
        assert!(result["audio_bytes"].as_u64().is_some_and(|n| n > 0));

        // The file reads back as a real MP4: one HEVC picture track at the
        // upscaled geometry and both soundtracks as AAC with their samples.
        let tracks = read_tracks(&output).expect("the output reads as an MP4");
        let video = tracks.iter().find(|track| track.is_video()).expect("a picture track");
        assert_eq!(video.codec, "hvc1");
        assert_eq!((video.width, video.height), (128, 96));
        assert_eq!(video.sizes.len(), 3);
        let sounds: Vec<_> = tracks.iter().filter(|track| !track.is_video()).collect();
        assert_eq!(sounds.len(), 2);
        assert!(sounds.iter().all(|track| track.codec == "mp4a"));
        assert!(sounds.iter().all(|track| !track.sizes.is_empty()));
        let rates: Vec<u32> = sounds.iter().map(|track| track.sample_rate).collect();
        assert!(rates.contains(&48_000), "the stereo track keeps its rate");
        assert!(rates.contains(&44_100), "the mono track keeps its rate");

        // The product's own footage reader decodes the file end to end: the
        // pictures come back at the upscaled geometry and the sound comes
        // back louder than silence on both tracks.
        let round = crate::footage::read(&output).expect("the output reads as footage");
        assert_eq!((round.width, round.height), (128, 96));
        assert_eq!(round.frames.len(), 3);
        asserts_pattern(&round.frames);
        assert_eq!(round.audio.len(), 2);
        for sound in &round.audio {
            assert!(
                sound.samples.iter().any(|sample| sample.abs() > 0.01),
                "the decoded track {} is silent",
                sound.sample_rate
            );
        }
    }

    #[test]
    fn the_av1_profile_upscales_and_keeps_every_soundtrack() {
        let dir = scratch_dir("av1");
        let source = write_source(&dir, "av1");
        let output = dir.join("out-av1.mp4");
        let result = run(&source, &output, json!({"codec": "av1", "scale": 2}));

        assert_eq!(result["codec"], "av1");
        assert_eq!(result["profile"], "av1 profile 0");
        assert_eq!(result["level"], 8);
        assert_eq!((result["width"].as_u64(), result["height"].as_u64()), (Some(128), Some(96)));
        assert_eq!(result["audio_tracks"], 2);

        let tracks = read_tracks(&output).expect("the output reads as an MP4");
        let video = tracks.iter().find(|track| track.is_video()).expect("a picture track");
        assert_eq!(video.codec, "av01");
        assert_eq!((video.width, video.height), (128, 96));
        assert_eq!(video.sizes.len(), 3);
        let sounds: Vec<_> = tracks.iter().filter(|track| !track.is_video()).collect();
        assert_eq!(sounds.len(), 2);
        assert!(sounds.iter().all(|track| track.codec == "mp4a"));

        let round = crate::footage::read(&output).expect("the output reads as footage");
        assert_eq!((round.width, round.height), (128, 96));
        assert_eq!(round.frames.len(), 3);
        asserts_pattern(&round.frames);
        assert_eq!(round.audio.len(), 2);
    }

    #[test]
    fn an_explicit_width_keeps_the_source_aspect() {
        let dir = scratch_dir("width");
        let source = write_source(&dir, "width");
        let output = dir.join("out-width.mp4");
        let result = run(&source, &output, json!({"width": 96, "codec": "av1"}));
        assert_eq!(result["width"], 96);
        assert_eq!(result["height"], 72);
        let tracks = read_tracks(&output).expect("the output reads as an MP4");
        let video = tracks.iter().find(|track| track.is_video()).expect("a picture track");
        assert_eq!((video.width, video.height), (96, 72));
    }

    #[test]
    fn the_operation_refuses_a_profile_it_does_not_carry() {
        let dir = scratch_dir("refusal");
        let source = write_source(&dir, "refusal");
        let output = dir.join("out.mp4");
        let error = crate::engine_cli::operation(
            "hevc_av1_upscale_sr",
            &json!({
                "source": source.display().to_string(),
                "output": output.display().to_string(),
                "codec": "vp9"
            })
            .to_string(),
        )
        .expect_err("vp9 is not a profile this operation carries");
        assert!(error.contains("vp9"), "{error}");
    }

    #[test]
    fn the_operation_refuses_a_source_that_carries_no_pictures() {
        let dir = scratch_dir("silent");
        let sound_only = dir.join("sound-only.wav");
        let track = Soundtrack::new(
            48_000,
            1,
            (0..4_800)
                .map(|i| (i as f32 / 4_800.0 * std::f32::consts::TAU).sin() * 0.4)
                .collect(),
        );
        crate::audio_mastering::write_wave(
            &sound_only,
            &track,
            crate::audio_mastering::WaveFormat::Float32,
        )
        .expect("the wav is written");
        let output = dir.join("out.mp4");
        let error = crate::engine_cli::operation(
            "hevc_av1_upscale_sr",
            &json!({
                "source": sound_only.display().to_string(),
                "output": output.display().to_string()
            })
            .to_string(),
        )
        .expect_err("a sound-only source carries no pictures");
        assert!(error.contains("pictures"), "{error}");
    }
}