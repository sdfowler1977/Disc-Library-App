//! Run the shipping CLI and authenticated server with no previous project,
//! history or reports, then decode their actual visualization output files.
#[path = "support/movie_rpc.rs"]
mod movie_rpc;
use disc_library::media_pipeline::{h264::BaselineH264Decoder, mp4, rdd36};
use movie_rpc::*;
use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

struct Stage(PathBuf);
impl Stage {
    fn new(name: &str) -> Self {
        let root = std::env::temp_dir().join(format!(
            "audio-visualization-{name}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&root).unwrap();
        Self(root)
    }
    fn cli(&self, args: &[&str]) -> Value {
        let out = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", &self.0)
            .args(args)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice(&out.stdout).unwrap()
    }
}
impl Drop for Stage {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Write one second of a stereo sixteen bit tone and return its interleaved
/// samples, so the test can verify the movie keeps the sound exactly.
fn stereo_tone(path: &Path, rate: u32, frames: usize) -> Vec<i16> {
    let samples: Vec<i16> = (0..frames)
        .flat_map(|i| {
            let t = i as f64 / rate as f64;
            let envelope = (t * 10.0).min(1.0);
            let left = ((t * 440.0 * std::f64::consts::TAU).sin() * 0.40
                + (t * 880.0 * std::f64::consts::TAU).sin() * 0.20)
                * envelope;
            let right = ((t * 660.0 * std::f64::consts::TAU).sin() * 0.40
                + (t * 1320.0 * std::f64::consts::TAU).sin() * 0.20)
                * envelope;
            [(left * 20000.0) as i16, (right * 20000.0) as i16]
        })
        .collect();
    let size = (samples.len() * 2) as u32;
    let mut wave = b"RIFF".to_vec();
    wave.extend((size + 36).to_le_bytes());
    wave.extend(b"WAVEfmt \x10\0\0\0\x01\0\x02\0");
    wave.extend(rate.to_le_bytes());
    wave.extend((rate * 4).to_le_bytes());
    wave.extend(b"\x04\0\x10\0data");
    wave.extend(size.to_le_bytes());
    for sample in &samples {
        wave.extend(sample.to_le_bytes());
    }
    fs::write(path, wave).unwrap();
    samples
}

/// Decode the big endian twenty four bit PCM samples the way the movie
/// stores them, back into the unit range the source carried.
fn decode_in24(raw: &[u8]) -> Vec<f32> {
    raw.chunks_exact(3)
        .map(|b| {
            let v = (i32::from(b[0]) << 16) | (i32::from(b[1]) << 8) | i32::from(b[2]);
            let signed = if v & 0x80_0000 != 0 { v - 0x100_0000 } else { v };
            signed as f32 / 8388608.0
        })
        .collect()
}

#[test]
fn cli_settings_drive_the_render_and_the_sound_survives_exactly() {
    let stage = Stage::new("settings");
    let dir = &stage.0;
    let rate = 44_100u32;
    let frames = rate as usize;
    let tone = dir.join("tone.wav");
    let samples = stereo_tone(&tone, rate, frames);

    let desc = stage.cli(&["--settings-describe"]);
    for key in [
        "audio_visualization",
        "audio_visualization.width",
        "audio_visualization.fft_size",
        "audio_visualization.colors",
        "audio_visualization.show_title",
    ] {
        assert!(
            desc.as_array().unwrap().iter().any(|row| row["key"] == key),
            "{key}"
        );
    }
    let got = stage.cli(&["--settings-get", "audio_visualization"]);
    let defaults: Value = serde_json::from_str(got["value"].as_str().unwrap()).unwrap();
    assert_eq!(defaults["colors"], json!("default"));
    assert_eq!(defaults["fps"], json!(30));
    assert_eq!(defaults["show_title"], json!(true));

    for setting in [
        "audio_visualization.width=64",
        "audio_visualization.height=48",
        "audio_visualization.fps=8",
        "audio_visualization.fft_size=1024",
        "audio_visualization.colors=ocean",
        "audio_visualization.frequency_scale=linear",
        "audio_visualization.title=Lane Test",
    ] {
        stage.cli(&["--settings-set", setting]);
    }

    let output = dir.join("settings.mp4");
    let receipt = stage.cli(&[
        "--audio-visualization",
        tone.to_str().unwrap(),
        output.to_str().unwrap(),
    ]);
    assert_eq!(receipt["width"], 64, "{receipt}");
    assert_eq!(receipt["height"], 48);
    assert_eq!(receipt["fps"], 8);
    assert_eq!(receipt["frames"], 8);
    assert_eq!(receipt["colors"], "ocean");
    assert_eq!(receipt["frequency_scale"], "linear");
    assert_eq!(receipt["fft_size"], 1024);
    assert_eq!(receipt["codec"], "h264");
    assert_eq!(receipt["container"], "mp4");
    assert_eq!(receipt["audio_track"], "in24");
    assert_eq!(receipt["audio_samples"], frames as u64);
    assert_eq!(receipt["sample_rate"], 44100);
    assert_eq!(receipt["channels"], 2);
    assert_eq!(receipt["background"], false);
    assert_eq!(receipt["bytes"], fs::metadata(&output).unwrap().len());

    // An explicit request outranks the saved settings it names, and the
    // fields it leaves unnamed keep the saved values.
    let override_output = dir.join("override.mp4");
    let request = json!({
        "source": tone, "output": override_output,
        "width": 128, "height": 96, "colors": "ember", "show_title": false,
    });
    let receipt = stage.cli(&["--audio-visualization", &request.to_string()]);
    assert_eq!(receipt["width"], 128, "{receipt}");
    assert_eq!(receipt["height"], 96);
    assert_eq!(receipt["colors"], "ember");
    assert_eq!(receipt["fps"], 8);
    assert_eq!(receipt["frames"], 8);

    // The title band only exists while the switch is on, so the two renders
    // of the same picture clock must differ in their bytes.
    let titled = dir.join("titled.mp4");
    let plain = dir.join("plain.mp4");
    let base = json!({"source": tone, "width": 64, "height": 48});
    let mut named = base.clone();
    named["output"] = json!(titled);
    let mut unnamed = base;
    unnamed["output"] = json!(plain);
    unnamed["show_title"] = json!(false);
    stage.cli(&["--audio-visualization", &named.to_string()]);
    stage.cli(&["--audio-visualization", &unnamed.to_string()]);
    assert_ne!(fs::read(&titled).unwrap(), fs::read(&plain).unwrap());

    let tracks = mp4::read_tracks(&output).unwrap();
    let video = tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!(video.codec, "avc1");
    assert_eq!((video.width, video.height, video.timescale), (64, 48, 8));
    assert_eq!(video.sizes.len(), 8);
    assert!(!video.sizes.contains(&0));
    let mut file = fs::File::open(&output).unwrap();
    let mut decoder = BaselineH264Decoder::from_avcc(&video.avcc_record).unwrap();
    for i in 0..8 {
        let sample = mp4::read_sample(&mut file, video, i).unwrap();
        let frame = decoder.decode_avcc_sample(&sample).unwrap();
        let peak = frame.y.iter().copied().max().unwrap();
        let floor = frame.y.iter().copied().min().unwrap();
        assert!(peak > 80, "frame {i} shows nothing: {peak}");
        assert!(floor < 40, "frame {i} lost its background: {floor}");
    }
    // The saved title is drawn in the top band of the settings render.
    let mut file = fs::File::open(&titled).unwrap();
    let titled_video = mp4::read_tracks(&titled)
        .unwrap()
        .into_iter()
        .find(|t| t.is_video())
        .unwrap();
    let mut titled_decoder =
        BaselineH264Decoder::from_avcc(&titled_video.avcc_record).unwrap();
    let first = mp4::read_sample(&mut file, &titled_video, 0).unwrap();
    let frame = titled_decoder.decode_avcc_sample(&first).unwrap();
    let title_band = frame.y[..20 * 64].iter().copied().max().unwrap();
    assert!(title_band > 150, "the title band is empty: {title_band}");

    let sound = tracks.iter().find(|t| t.is_audio()).unwrap();
    assert_eq!(sound.codec, "in24");
    assert_eq!((sound.sample_rate, sound.channels), (44100, 2));
    assert_eq!(sound.duration_ticks - sound.media_start, frames as u64);
    assert_eq!(sound.timescale, 44100);
    let mut raw = Vec::new();
    for i in 0..sound.sizes.len() {
        raw.extend(mp4::read_sample(&mut file, sound, i).unwrap());
    }
    let decoded = decode_in24(&raw);
    assert_eq!(decoded.len(), frames * 2);
    for (got, expected) in decoded.iter().zip(&samples) {
        let want = f32::from(*expected) / 32768.0;
        assert!((got - want).abs() < 1e-6, "{got} against {want}");
    }
}

#[test]
fn rpc_publishes_the_tool_and_refusals_leave_no_partials() {
    let stage = Stage::new("rpc");
    let dir = &stage.0;
    let tone = dir.join("tone.wav");
    stereo_tone(&tone, 44_100, 44_100);
    enable_mcp_settings(dir);
    let (_server, port, key) = start_serve(dir);

    let catalog = rpc_call(port, &key, "tools/list", json!({}));
    let tool = catalog["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "audio_visualization")
        .expect("the visualization tool is published");
    let schema = &tool["inputSchema"];
    assert_eq!(
        schema["properties"]["colors"]["enum"],
        json!(["default", "ember", "ocean", "mono"])
    );
    assert_eq!(
        schema["properties"]["frequency_scale"]["enum"],
        json!(["linear", "log"])
    );
    assert_eq!(
        schema["properties"]["codec"]["enum"],
        json!(["auto", "h264", "rdd36"])
    );
    assert_eq!(
        schema["properties"]["container"]["enum"],
        json!(["auto", "mp4", "mov"])
    );
    assert_eq!(schema["properties"]["fft_size"]["type"], "integer");
    assert_eq!(schema["properties"]["smoothing"]["type"], "number");
    assert_eq!(schema["properties"]["show_title"]["type"], "boolean");
    // The empty title default must round-trip through the published table.
    assert_eq!(schema["properties"]["title"]["minLength"], 0);

    let described = rpc_call(port, &key, "settings.describe", json!({}));
    assert!(described
        .as_array()
        .unwrap()
        .iter()
        .any(|r| r["key"] == "audio_visualization.colors"));

    // A request without a sound file is refused before anything is written.
    let fail = rpc_reply(
        port,
        &key,
        "audio_visualization",
        json!({"output": dir.join("nothing.mp4")}),
    );
    assert!(
        fail["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("sound file"),
        "{fail}"
    );
    assert!(!dir.join("nothing.mp4").exists());

    let movie = dir.join("rpc.mp4");
    let request = json!({
        "source": tone, "output": movie, "width": 64, "height": 48,
        "fps": 5, "title": "RPC Tone", "colors": "ember",
    });
    let reply = rpc_reply(port, &key, "audio_visualization", request.clone());
    let receipt = &reply["result"];
    assert!(receipt.is_object(), "{reply}");
    assert_eq!(receipt["frames"], 5, "{receipt}");
    assert_eq!(receipt["width"], 64);
    assert_eq!(receipt["colors"], "ember");
    let tracks = mp4::read_tracks(&movie).unwrap();
    let video = tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!((video.width, video.height), (64, 48));
    assert_eq!(video.sizes.len(), 5);

    // The wrapped tools/call form produces the same movie bytes.
    let again = dir.join("again.mp4");
    let mut wrapped = request.clone();
    wrapped["output"] = json!(again);
    let wrapped_receipt = tool_call(port, &key, "audio_visualization", json!({"input": wrapped}));
    assert_eq!(wrapped_receipt["frames"], 5);
    assert_eq!(fs::read(&movie).unwrap(), fs::read(&again).unwrap());

    // Re-running over a finished movie is a scoped refusal, not a rewrite.
    let saved = fs::read(&movie).unwrap();
    let repeat = rpc_reply(port, &key, "audio_visualization", request);
    assert!(repeat["error"].is_object(), "{repeat}");
    assert_eq!(fs::read(&movie).unwrap(), saved);
    assert!(fs::read_dir(dir)
        .unwrap()
        .all(|e| !e.unwrap().file_name().to_string_lossy().contains(".tmp-")));
}

#[test]
fn resource_profiles_and_a_background_image_produce_identical_movies_and_refusals_leave_no_partials() {
    let stage = Stage::new("profiles");
    let dir = &stage.0;
    let tone = dir.join("tone.wav");
    stereo_tone(&tone, 44_100, 44_100);
    let background = dir.join("wall.ppm");
    fs::write(
        &background,
        [b"P6\n4 4\n255\n".as_slice(), &[90u8; 48]].concat(),
    )
    .unwrap();

    let mut reference = None;
    for mode in ["standard", "performance", "yolo"] {
        let output = dir.join(format!("{mode}.mp4"));
        let request = json!({
            "source": tone, "output": output, "width": 64, "height": 48,
            "fps": 5, "background": background, "colors": "mono",
        });
        let receipt = stage.cli(&[
            "--audio-visualization",
            &request.to_string(),
            "--memory-budget-mode",
            mode,
        ]);
        assert_eq!(receipt["frames"], 5, "{receipt}");
        assert_eq!(receipt["background"], true);
        assert_eq!(receipt["colors"], "mono");
        assert!(receipt["workers"].as_u64().unwrap() >= 1, "{receipt}");
        let bytes = fs::read(&output).unwrap();
        match &reference {
            Some(original) => assert_eq!(&bytes, original, "{mode}"),
            None => reference = Some(bytes),
        }
    }

    let target = dir.join("bad.mp4");
    for error in [
        json!({"width": 17}),
        json!({"colors": "plaid"}),
        json!({"fps": 0}),
        json!({"source": dir.join("missing.wav")}),
        json!({"plaid": true}),
    ] {
        let mut request = json!({"source": tone, "output": target, "width": 64, "height": 48});
        request
            .as_object_mut()
            .unwrap()
            .extend(error.as_object().unwrap().clone());
        let result = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", dir)
            .args(["--audio-visualization", &request.to_string()])
            .output()
            .unwrap();
        assert!(
            !result.status.success() && !result.stderr.is_empty(),
            "{request}"
        );
        assert!(!target.exists());
        assert!(fs::read_dir(dir)
            .unwrap()
            .all(|e| !e.unwrap().file_name().to_string_lossy().contains(".tmp-")));
    }
}

/// Write a stereo 32-bit IEEE float WAV with full-precision float samples,
/// tiny sub-24-bit magnitudes, headroom above 1.0, and negative zero.
fn stereo_float32_wave(path: &Path, rate: u32, frames: usize) -> Vec<f32> {
    let mut samples: Vec<f32> = (0..frames)
        .flat_map(|i| {
            let t = i as f64 / rate as f64;
            let left = ((t * 440.0 * std::f64::consts::TAU).sin() * 0.4321987
                + (t * 1117.3 * std::f64::consts::TAU).sin() * 0.12345679)
                as f32;
            let right = ((t * 659.25 * std::f64::consts::TAU).cos() * 0.3712345
                + 1.2345679e-5) as f32;
            [left, right]
        })
        .collect();
    if samples.len() >= 6 {
        samples[0] = -0.0;
        samples[1] = 1.25;
        samples[2] = -1.125;
        samples[3] = 1.0e-9;
        samples[4] = 0.12345679;
        samples[5] = -0.9876543;
    }
    let size = (samples.len() * 4) as u32;
    let mut wave = b"RIFF".to_vec();
    wave.extend((size + 36).to_le_bytes());
    wave.extend(b"WAVEfmt \x10\0\0\0\x03\0\x02\0");
    wave.extend(rate.to_le_bytes());
    wave.extend((rate * 8).to_le_bytes());
    wave.extend(b"\x08\0\x20\0data");
    wave.extend(size.to_le_bytes());
    for sample in &samples {
        wave.extend(sample.to_le_bytes());
    }
    fs::write(path, wave).unwrap();
    samples
}

/// Write a stereo 64-bit IEEE float WAV with full 53-bit significand precision,
/// sub-f32 magnitudes, headroom above 1.0, and negative zero.
fn stereo_float64_wave(path: &Path, rate: u32, frames: usize) -> Vec<f64> {
    let mut samples: Vec<f64> = (0..frames)
        .flat_map(|i| {
            let t = i as f64 / rate as f64;
            let left = (t * 440.0 * std::f64::consts::TAU).sin() * 0.43219876543210987
                + (t * 1117.3 * std::f64::consts::TAU).sin() * 0.12345678901234567;
            let right = (t * 659.25 * std::f64::consts::TAU).cos() * 0.37123456789012345
                + 1.2345678901234567e-12;
            [left, right]
        })
        .collect();
    if samples.len() >= 8 {
        samples[0] = -0.0;
        samples[1] = 1.2500000000000002;
        samples[2] = -1.1250000000000002;
        samples[3] = 1.0e-12;
        samples[4] = 1.0e-45;
        samples[5] = 0.12345678901234566;
        samples[6] = -0.9876543210987654;
        samples[7] = std::f64::consts::FRAC_1_SQRT_2;
    }
    let size = (samples.len() * 8) as u32;
    let mut wave = b"RIFF".to_vec();
    wave.extend((size + 36).to_le_bytes());
    wave.extend(b"WAVEfmt \x10\0\0\0\x03\0\x02\0");
    wave.extend(rate.to_le_bytes());
    wave.extend((rate * 16).to_le_bytes());
    wave.extend(b"\x10\0\x40\0data");
    wave.extend(size.to_le_bytes());
    for sample in &samples {
        wave.extend(sample.to_le_bytes());
    }
    fs::write(path, wave).unwrap();
    samples
}

#[test]
fn minimum_height_with_default_title_renders_cleanly_without_panicking() {
    let stage = Stage::new("min-height");
    let dir = &stage.0;
    let tone = dir.join("short.wav");
    stereo_tone(&tone, 44_100, 4_410);

    for (name, w, h) in [("64x16", 64u32, 16u32), ("16x16", 16u32, 16u32)] {
        let output = dir.join(format!("{name}.mp4"));
        let request = json!({
            "source": tone,
            "output": output,
            "width": w,
            "height": h,
            "fps": 10,
        });
        let receipt = stage.cli(&["--audio-visualization", &request.to_string()]);
        assert_eq!(receipt["width"], w, "{receipt}");
        assert_eq!(receipt["height"], h, "{receipt}");
        assert_eq!(receipt["frames"], 1, "{receipt}");

        let tracks = mp4::read_tracks(&output).unwrap();
        let video = tracks.iter().find(|t| t.is_video()).unwrap();
        assert_eq!((video.width, video.height), (w, h));
        assert_eq!(video.sizes.len(), 1);
        let mut file = fs::File::open(&output).unwrap();
        let mut decoder = BaselineH264Decoder::from_avcc(&video.avcc_record).unwrap();
        let sample = mp4::read_sample(&mut file, video, 0).unwrap();
        let frame = decoder.decode_avcc_sample(&sample).unwrap();
        assert_eq!(frame.y.len(), (w * h) as usize);
    }
}

#[test]
fn float32_soundtrack_survives_bitwise_in_mp4_and_mov() {
    let stage = Stage::new("float32");
    let dir = &stage.0;
    let rate = 44_100u32;
    let frames = 4_410usize;
    let source = dir.join("float32.wav");
    let expected = stereo_float32_wave(&source, rate, frames);

    for (filename, expected_codec) in [("out.mp4", "h264"), ("out.mov", "rdd36")] {
        let output = dir.join(filename);
        let request = json!({
            "source": source,
            "output": output,
            "width": 64,
            "height": 48,
            "fps": 10,
        });
        let receipt = stage.cli(&["--audio-visualization", &request.to_string()]);
        assert_eq!(receipt["codec"], expected_codec, "{receipt}");
        assert_eq!(receipt["audio_track"], "fl32", "{receipt}");
        assert_eq!(receipt["audio_samples"], frames as u64);

        let tracks = mp4::read_tracks(&output).unwrap();
        let sound = tracks.iter().find(|t| t.is_audio()).unwrap();
        assert_eq!(sound.codec, "fl32");
        assert_eq!((sound.sample_rate, sound.channels), (rate, 2));
        assert!(!sound.pcm_little_endian);
        let pcm_format = sound.pcm.expect("fl32 track exposes PcmFormat");
        let mut file = fs::File::open(&output).unwrap();
        let mut decoded = Vec::with_capacity(expected.len());
        for i in 0..sound.sizes.len() {
            let raw = mp4::read_sample(&mut file, sound, i).unwrap();
            pcm_format.decode(&raw, 2, &mut decoded).unwrap();
        }
        assert_eq!(decoded.len(), expected.len());
        let mismatches = decoded
            .iter()
            .zip(&expected)
            .filter(|(got, want)| got.to_bits() != want.to_bits())
            .count();
        assert_eq!(
            mismatches, 0,
            "{filename}: Float32 soundtrack must round-trip bitwise identically"
        );
    }
}

#[test]
fn float64_soundtrack_survives_bitwise_in_mp4_mov_and_reingest() {
    let stage = Stage::new("float64");
    let dir = &stage.0;
    let rate = 44_100u32;
    let frames = 4_410usize;
    let source = dir.join("float64.wav");
    let expected = stereo_float64_wave(&source, rate, frames);

    // Confirm the fixture genuinely exercises 64-bit precision beyond f32.
    let f32_truncations = expected
        .iter()
        .filter(|&&v| f64::from(v as f32).to_bits() != v.to_bits())
        .count();
    assert!(
        f32_truncations > frames,
        "fixture must contain samples not representable in f32: {f32_truncations}"
    );

    let mut mp4_out = None;
    for (filename, expected_codec) in [("out.mp4", "h264"), ("out.mov", "rdd36")] {
        let output = dir.join(filename);
        let request = json!({
            "source": source,
            "output": output,
            "width": 64,
            "height": 48,
            "fps": 10,
        });
        let receipt = stage.cli(&["--audio-visualization", &request.to_string()]);
        assert_eq!(receipt["codec"], expected_codec, "{receipt}");
        assert_eq!(receipt["audio_track"], "fl64", "{receipt}");
        assert_eq!(receipt["audio_samples"], frames as u64);

        let tracks = mp4::read_tracks(&output).unwrap();
        let sound = tracks.iter().find(|t| t.is_audio()).unwrap();
        assert_eq!(sound.codec, "fl64");
        assert_eq!((sound.sample_rate, sound.channels), (rate, 2));
        assert!(!sound.pcm_little_endian);
        let pcm_format = sound.pcm.expect("fl64 track exposes PcmFormat");
        assert_eq!(pcm_format.depth, mp4::PcmDepth::Float64);

        let mut file = fs::File::open(&output).unwrap();
        let decoded = sound.read_pcm_samples_f64(&mut file).unwrap();
        assert_eq!(decoded.len(), expected.len());
        let mismatches = decoded
            .iter()
            .zip(&expected)
            .filter(|(got, want)| got.to_bits() != want.to_bits())
            .count();
        assert_eq!(
            mismatches, 0,
            "{filename}: Float64 soundtrack must round-trip bitwise identically"
        );
        if filename == "out.mp4" {
            mp4_out = Some(output);
        }
    }

    // Re-ingesting the emitted fl64 MP4 into a second visualization MOV must
    // preserve every Float64 bit without dropping to f32.
    let reingest_out = dir.join("reingest.mov");
    let request = json!({
        "source": mp4_out.unwrap(),
        "output": reingest_out,
        "width": 64,
        "height": 48,
        "fps": 10,
    });
    let receipt = stage.cli(&["--audio-visualization", &request.to_string()]);
    assert_eq!(receipt["audio_track"], "fl64", "{receipt}");
    let tracks = mp4::read_tracks(&reingest_out).unwrap();
    let sound = tracks.iter().find(|t| t.is_audio()).unwrap();
    assert_eq!(sound.codec, "fl64");
    let mut file = fs::File::open(&reingest_out).unwrap();
    let decoded = sound.read_pcm_samples_f64(&mut file).unwrap();
    assert_eq!(decoded.len(), expected.len());
    let mismatches = decoded
        .iter()
        .zip(&expected)
        .filter(|(got, want)| got.to_bits() != want.to_bits())
        .count();
    assert_eq!(
        mismatches, 0,
        "re-ingested fl64 MOV must preserve Float64 soundtrack bitwise identically"
    );
}

#[test]
fn high_frame_rate_above_240_fps_works_via_settings_and_explicit_request() {
    let stage = Stage::new("high-fps");
    let dir = &stage.0;
    let tone = dir.join("pulse.wav");
    // 0.05 seconds at 44.1 kHz => 15 frames at 300 fps, 24 frames at 480 fps.
    stereo_tone(&tone, 44_100, 2_205);

    // Merged settings registry retains both audio_visualization.* and dlna.* settings.
    let desc = stage.cli(&["--settings-describe"]);
    assert!(desc
        .as_array()
        .unwrap()
        .iter()
        .any(|row| row["key"] == "dlna.http_port"));
    assert!(desc
        .as_array()
        .unwrap()
        .iter()
        .any(|row| row["key"] == "audio_visualization.fps"));

    // Frame rate setting accepts values above both 240 and the old 1,000,000 bound.
    stage.cli(&["--settings-set", "audio_visualization.fps=2000000"]);
    stage.cli(&["--settings-set", "audio_visualization.fps=300"]);
    stage.cli(&["--settings-set", "audio_visualization.width=64"]);
    stage.cli(&["--settings-set", "audio_visualization.height=48"]);

    let saved_out = dir.join("saved_300fps.mp4");
    let receipt = stage.cli(&[
        "--audio-visualization",
        tone.to_str().unwrap(),
        saved_out.to_str().unwrap(),
    ]);
    assert_eq!(receipt["fps"], 300, "{receipt}");
    assert_eq!(receipt["frames"], 15, "{receipt}");
    let tracks = mp4::read_tracks(&saved_out).unwrap();
    let video = tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!(video.timescale, 300);
    assert_eq!(video.sizes.len(), 15);
    let mut file = fs::File::open(&saved_out).unwrap();
    let mut decoder = BaselineH264Decoder::from_avcc(&video.avcc_record).unwrap();
    let first = mp4::read_sample(&mut file, video, 0).unwrap();
    assert_eq!(decoder.decode_avcc_sample(&first).unwrap().y.len(), 64 * 48);

    // Explicit 480 fps override also succeeds cleanly.
    let explicit_out = dir.join("explicit_480fps.mp4");
    let request = json!({
        "source": tone,
        "output": explicit_out,
        "width": 64,
        "height": 48,
        "fps": 480,
    });
    let receipt = stage.cli(&["--audio-visualization", &request.to_string()]);
    assert_eq!(receipt["fps"], 480, "{receipt}");
    assert_eq!(receipt["frames"], 24, "{receipt}");
    let tracks = mp4::read_tracks(&explicit_out).unwrap();
    let video = tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!(video.timescale, 480);
    assert_eq!(video.sizes.len(), 24);
}

#[test]
fn neutral_rdd36_codec_encodes_decodes_and_widget_digest_verifies() {
    use sha2::{Digest, Sha256};

    // 1. Merged operations widget parses, verifies canonical content_digest,
    //    exposes neutral `rdd36` codec choice, and preserves master controls.
    let raw = include_str!("../design/widgets/widget.disc-library.operations.dzv3");
    let mut widget: Value = serde_json::from_str(raw).expect("operations widget parses");
    let declared = widget["content_digest"]
        .as_str()
        .expect("content_digest present")
        .to_owned();
    widget.as_object_mut().unwrap().remove("content_digest");
    let canonical = serde_json::to_string(&widget).expect("canonical widget JSON");
    let computed = format!("sha256:{:x}", Sha256::digest(canonical.as_bytes()));
    assert_eq!(declared, computed, "operations.dzv3 content_digest mismatch");

    let controls = widget["controls"].as_object().expect("controls object");
    for required in [
        "audio_visualization",
        "beat_analysis",
        "adaptive_stream_export",
        "conversion_profiles",
    ] {
        assert!(controls.contains_key(required), "missing control {required}");
    }
    let av_fields: Vec<&str> = controls["audio_visualization"]["fields"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert!(
        av_fields.contains(&"codec:choice:auto|h264|rdd36"),
        "{av_fields:?}"
    );
    assert!(
        av_fields
            .iter()
            .all(|f| !f.to_ascii_lowercase().contains("prores")),
        "vendor codec token leaked into audio_visualization widget fields: {av_fields:?}"
    );

    // 2. Settings registry exposes neutral `rdd36` choice with no vendor token.
    let stage = Stage::new("rdd36");
    let dir = &stage.0;
    let desc = stage.cli(&["--settings-describe"]);
    let codec_row = desc
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["key"] == "audio_visualization.codec")
        .expect("audio_visualization.codec setting");
    let row_text = codec_row.to_string().to_ascii_lowercase();
    assert!(!row_text.contains("prores"), "{codec_row}");

    stage.cli(&["--settings-set", "audio_visualization.codec=rdd36"]);
    let got_codec = stage.cli(&["--settings-get", "audio_visualization.codec"]);
    assert_eq!(got_codec["value"], json!("rdd36"), "{got_codec}");
    let rejected_setting = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", dir)
        .args(["--settings-set", "audio_visualization.codec=prores"])
        .output()
        .unwrap();
    assert!(
        !rejected_setting.status.success(),
        "vendor codec setting value must be rejected"
    );
    stage.cli(&["--settings-set", "audio_visualization.codec=auto"]);

    // 3. Explicit `rdd36` encodes a real 10-bit 4:2:2 intraframe MOV that decodes cleanly.
    let tone = dir.join("tone.wav");
    stereo_tone(&tone, 44_100, 4_410);
    let mov_out = dir.join("vis_rdd36.mov");
    let req = json!({
        "source": tone,
        "output": mov_out,
        "width": 64,
        "height": 48,
        "fps": 10,
        "codec": "rdd36",
        "container": "mov",
    });
    let receipt = stage.cli(&["--audio-visualization", &req.to_string()]);
    assert_eq!(receipt["codec"], "rdd36", "{receipt}");
    assert_eq!(receipt["bit_depth"], 10, "{receipt}");
    assert_eq!(receipt["container"], "mov", "{receipt}");
    assert!(!receipt.to_string().to_ascii_lowercase().contains("prores"));

    let tracks = mp4::read_tracks(&mov_out).unwrap();
    let video = tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!(video.codec, "apch");
    assert_eq!((video.width, video.height), (64, 48));
    assert_eq!(video.sizes.len(), 1);
    let mut file = fs::File::open(&mov_out).unwrap();
    let sample0 = mp4::read_sample(&mut file, video, 0).unwrap();
    let decoded = rdd36::decode_rdd36_frame(&sample0).expect("decode 10-bit RDD 36 frame");
    assert_eq!((decoded.width, decoded.height), (64, 48));
    let luma_peak = decoded.y10.iter().copied().max().unwrap();
    assert!(luma_peak > 200, "decoded RDD 36 frame is blank: {luma_peak}");

    // 4. `rdd36` into `.mp4` is refused with a neutral message, and vendor token is rejected.
    for (filename, codec_value) in [("bad_container.mp4", "rdd36"), ("bad_vendor.mov", "prores")] {
        let out = dir.join(filename);
        let bad = json!({
            "source": tone,
            "output": out,
            "width": 64,
            "height": 48,
            "fps": 10,
            "codec": codec_value,
        });
        let result = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", dir)
            .args(["--audio-visualization", &bad.to_string()])
            .output()
            .unwrap();
        assert!(!result.status.success(), "{bad}");
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(!stderr.is_empty(), "{bad}");
        if codec_value == "rdd36" {
            assert!(
                !stderr.to_ascii_lowercase().contains("prores"),
                "error leaked vendor name: {stderr}"
            );
        }
        assert!(!out.exists());
    }
    assert!(fs::read_dir(dir)
        .unwrap()
        .all(|e| !e.unwrap().file_name().to_string_lossy().contains(".tmp-")));
}

/// Write a real two-track MP4/MOV media file with distinct sample rates,
/// frequencies, and lossless PCM audio tracks so multi-track selection and
/// mixing are verified on real decoded container bytes.
fn write_multitrack_media(path: &Path) -> (Vec<f32>, Vec<f32>) {
    use disc_library::media_pipeline::{
        h264::{H264EncoderConfig, RealH264Encoder},
        mp4::{AudioTrackSpec, Mp4Writer, PcmDepth},
        types::{MediaTags, MemoryPolicy},
        compute::ComputeTopology,
    };

    let rate1 = 44_100u32;
    let frames1 = 4_410usize; // 0.1s
    let track1: Vec<f32> = (0..frames1)
        .flat_map(|i| {
            let t = i as f64 / rate1 as f64;
            let s = ((t * 440.0 * std::f64::consts::TAU).sin() * 0.5) as f32;
            [s, s]
        })
        .collect();

    let rate2 = 48_000u32;
    let frames2 = 4_800usize; // 0.1s
    let track2: Vec<f32> = (0..frames2)
        .flat_map(|i| {
            let t = i as f64 / rate2 as f64;
            let s = ((t * 1_760.0 * std::f64::consts::TAU).sin() * 0.45) as f32;
            [s, -s]
        })
        .collect();

    let mut writer =
        Mp4Writer::create(path, 32, 32, 10, &MediaTags::default(), &[]).unwrap();
    let cfg = H264EncoderConfig::new_rational(32, 32, 10, 1, 800);
    let mut enc = RealH264Encoder::with_config(cfg);
    writer.set_video_config(enc.avcc_record());
    let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let y = vec![32u8; 32 * 32];
    let uv = vec![128u8; 16 * 16];
    let (sample, _) = enc.encode_yuv420p(&topo, &y, &uv, &uv, 0, true);
    writer
        .write_video_sample(&sample.avcc_sample, sample.keyframe)
        .unwrap();

    let idx1 = writer.add_audio(AudioTrackSpec::pcm(
        "Track One",
        *b"eng",
        rate1,
        2,
        PcmDepth::Float32,
    ));
    let idx2 = writer.add_audio(AudioTrackSpec::pcm(
        "Track Two",
        *b"fra",
        rate2,
        2,
        PcmDepth::Float32,
    ));
    writer.write_pcm_samples(idx1, &track1).unwrap();
    writer.write_pcm_samples(idx2, &track2).unwrap();
    writer.finish().unwrap();
    (track1, track2)
}

#[test]
fn fft_size_above_65536_renders_and_workers_are_not_clamped() {
    let stage = Stage::new("fft-unbounded");
    let dir = &stage.0;
    let tone = dir.join("tone.wav");
    stereo_tone(&tone, 44_100, 4_410);

    // Direct CLI settings probe that previously failed at 65536 now succeeds.
    stage.cli(&["--settings-set", "audio_visualization.fft_size=131072"]);
    let got = stage.cli(&["--settings-get", "audio_visualization.fft_size"]);
    assert_eq!(got["value"], json!(131_072), "{got}");

    let out = dir.join("fft_131072.mp4");
    let req = json!({
        "source": tone,
        "output": out,
        "width": 64,
        "height": 48,
        "fps": 10,
        "fft_size": 131_072,
        "workers": 12,
    });
    let receipt = stage.cli(&["--audio-visualization", &req.to_string()]);
    assert_eq!(receipt["fft_size"], 131_072, "{receipt}");
    assert_eq!(receipt["workers"], 12, "explicit workers must not be clamped: {receipt}");
    assert_eq!(receipt["frames"], 1);

    let tracks = mp4::read_tracks(&out).unwrap();
    let video = tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!((video.width, video.height), (64, 48));
    let mut file = fs::File::open(&out).unwrap();
    let mut decoder = BaselineH264Decoder::from_avcc(&video.avcc_record).unwrap();
    let sample = mp4::read_sample(&mut file, video, 0).unwrap();
    let frame = decoder.decode_avcc_sample(&sample).unwrap();
    assert!(frame.y.iter().copied().max().unwrap() > 80);

    // YOLO without explicit workers uses all available CPU cores.
    let yolo_out = dir.join("yolo_auto.mp4");
    let yolo_req = json!({
        "source": tone,
        "output": yolo_out,
        "width": 64,
        "height": 48,
        "fps": 10,
        "fft_size": 131_072,
        "workers": 0,
    });
    let yolo_receipt = stage.cli(&[
        "--audio-visualization",
        &yolo_req.to_string(),
        "--memory-budget-mode",
        "yolo",
    ]);
    let cores = std::thread::available_parallelism()
        .map(|n| n.get() as u64)
        .unwrap_or(1);
    assert_eq!(
        yolo_receipt["workers"].as_u64(),
        Some(cores),
        "YOLO auto workers should use all available CPU cores: {yolo_receipt}"
    );
}

#[test]
fn rdd36_profiles_and_h264_rate_controls_are_configurable_and_decode() {
    let stage = Stage::new("profiles-quality");
    let dir = &stage.0;
    let tone = dir.join("tone.wav");
    stereo_tone(&tone, 44_100, 4_410);

    // 1. RDD 36 profiles (proxy, standard, hq, 4444) emit exact FourCCs & bit depths.
    for (profile, expected_fourcc, expected_bits) in [
        ("proxy", "apco", 10u64),
        ("standard", "apcn", 10u64),
        ("hq", "apch", 10u64),
        ("4444", "ap4h", 12u64),
    ] {
        let out = dir.join(format!("rdd36_{profile}.mov"));
        let req = json!({
            "source": tone,
            "output": out,
            "width": 64,
            "height": 48,
            "fps": 10,
            "codec": "rdd36",
            "container": "mov",
            "rdd36_profile": profile,
        });
        let receipt = stage.cli(&["--audio-visualization", &req.to_string()]);
        assert_eq!(receipt["codec"], "rdd36", "{receipt}");
        assert_eq!(receipt["rdd36_profile"], profile, "{receipt}");
        assert_eq!(receipt["bit_depth"], expected_bits, "{receipt}");

        let tracks = mp4::read_tracks(&out).unwrap();
        let video = tracks.iter().find(|t| t.is_video()).unwrap();
        assert_eq!(video.codec, expected_fourcc);
        let mut file = fs::File::open(&out).unwrap();
        let sample = mp4::read_sample(&mut file, video, 0).unwrap();
        let decoded = rdd36::decode_rdd36_frame(&sample)
            .unwrap_or_else(|e| panic!("decode RDD 36 {profile}: {e}"));
        assert_eq!((decoded.width, decoded.height), (64, 48));
        assert_eq!(u64::from(decoded.bit_depth), expected_bits);
        assert!(decoded.y10.iter().copied().max().unwrap() > 150);
    }

    // 2. H.264 rate control modes & CRF genuinely steer the encoder.
    let crf_high_q = dir.join("h264_crf10.mp4");
    let crf_low_q = dir.join("h264_crf42.mp4");
    let cqp_out = dir.join("h264_cqp22.mp4");
    let cbr_out = dir.join("h264_cbr.mp4");
    let vbr_out = dir.join("h264_vbr.mp4");
    let lossless_out = dir.join("h264_lossless.mp4");

    for (out, mode, crf, kbps) in [
        (&crf_high_q, "crf", 10u64, 0u64),
        (&crf_low_q, "crf", 42u64, 0u64),
        (&cqp_out, "cqp", 22u64, 0u64),
        (&cbr_out, "cbr", 18u64, 1500u64),
        (&vbr_out, "vbr", 18u64, 2200u64),
        (&lossless_out, "lossless", 0u64, 0u64),
    ] {
        let req = json!({
            "source": tone,
            "output": out,
            "width": 64,
            "height": 48,
            "fps": 10,
            "codec": "h264",
            "container": "mp4",
            "h264_rate_control": mode,
            "h264_crf": crf,
            "h264_bitrate_kbps": kbps,
        });
        let receipt = stage.cli(&["--audio-visualization", &req.to_string()]);
        assert_eq!(receipt["h264_rate_control"], mode, "{receipt}");
        assert_eq!(receipt["h264_crf"], crf, "{receipt}");
        if kbps > 0 {
            assert_eq!(receipt["h264_bitrate_kbps"], kbps, "{receipt}");
        }
        let tracks = mp4::read_tracks(out).unwrap();
        let video = tracks.iter().find(|t| t.is_video()).unwrap();
        assert_eq!(video.codec, "avc1");
        assert!(!video.sizes.contains(&0));
        if mode != "lossless" {
            let mut file = fs::File::open(out).unwrap();
            let mut dec = BaselineH264Decoder::from_avcc(&video.avcc_record).unwrap();
            let sample = mp4::read_sample(&mut file, video, 0).unwrap();
            let frame = dec.decode_avcc_sample(&sample).unwrap();
            assert!(frame.y.iter().copied().max().unwrap() > 80);
        }
    }
    assert!(
        fs::metadata(&crf_high_q).unwrap().len() > fs::metadata(&crf_low_q).unwrap().len(),
        "CRF 10 should encode with more bits than CRF 42"
    );

    // 3. Compatibility aliases in disc_library::media_pipeline::prores remain functional.
    let enc = disc_library::media_pipeline::prores::ProResEncoder::new(
        16,
        16,
        disc_library::media_pipeline::prores::ProResProfile::Standard,
    );
    assert_eq!(enc.fourcc(), rdd36::Rdd36Profile::Standard.fourcc());
}

#[test]
fn multi_track_audio_supports_selection_mixing_rpc_and_scoped_refusal() {
    let stage = Stage::new("multitrack");
    let dir = &stage.0;
    let source = dir.join("two_tracks.mp4");
    let (track1_samples, track2_samples) = write_multitrack_media(&source);

    // Track 1 selection via CLI shorthand flags.
    let out1 = dir.join("track1.mp4");
    let r1 = stage.cli(&[
        "--audio-visualization",
        source.to_str().unwrap(),
        out1.to_str().unwrap(),
        "--width",
        "64",
        "--height",
        "48",
        "--fps",
        "10",
        "--audio-track-mode",
        "select",
        "--audio-track",
        "1",
    ]);
    assert_eq!(r1["audio_track_mode"], "select", "{r1}");
    assert_eq!(r1["selected_audio_track"], 1, "{r1}");
    assert_eq!(r1["source_audio_tracks"], 2, "{r1}");
    assert_eq!(r1["sample_rate"], 44_100, "{r1}");
    assert_eq!(r1["audio_track"], "fl32", "{r1}");

    // Track 2 selection via JSON request.
    let out2 = dir.join("track2.mp4");
    let r2 = stage.cli(&[
        "--audio-visualization",
        &json!({
            "source": source,
            "output": out2,
            "width": 64,
            "height": 48,
            "fps": 10,
            "audio_track_mode": "select",
            "audio_track": 2,
        })
        .to_string(),
    ]);
    assert_eq!(r2["audio_track_mode"], "select", "{r2}");
    assert_eq!(r2["selected_audio_track"], 2, "{r2}");
    assert_eq!(r2["source_audio_tracks"], 2, "{r2}");
    assert_eq!(r2["sample_rate"], 48_000, "{r2}");
    assert_eq!(r2["audio_track"], "fl32", "{r2}");

    // Verify Track 1 & Track 2 soundtracks survived bitwise identically.
    for (path, expected, rate) in [
        (&out1, &track1_samples, 44_100u32),
        (&out2, &track2_samples, 48_000u32),
    ] {
        let tracks = mp4::read_tracks(path).unwrap();
        let sound = tracks.iter().find(|t| t.is_audio()).unwrap();
        assert_eq!(sound.sample_rate, rate);
        let fmt = sound.pcm.expect("fl32 PCM format");
        let mut f = fs::File::open(path).unwrap();
        let mut decoded = Vec::new();
        for i in 0..sound.sizes.len() {
            let raw = mp4::read_sample(&mut f, sound, i).unwrap();
            fmt.decode(&raw, 2, &mut decoded).unwrap();
        }
        assert_eq!(decoded.len(), expected.len());
        assert!(decoded
            .iter()
            .zip(expected)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    // Mix mode combines both tracks at max sample rate (48 kHz) and renders cleanly.
    let out_mix = dir.join("mix.mp4");
    let r_mix = stage.cli(&[
        "--audio-visualization",
        &json!({
            "source": source,
            "output": out_mix,
            "width": 64,
            "height": 48,
            "fps": 10,
            "audio_track_mode": "mix",
        })
        .to_string(),
    ]);
    assert_eq!(r_mix["audio_track_mode"], "mix", "{r_mix}");
    assert_eq!(r_mix["source_audio_tracks"], 2, "{r_mix}");
    assert_eq!(r_mix["sample_rate"], 48_000, "{r_mix}");
    assert_eq!(r_mix["channels"], 2, "{r_mix}");
    assert_ne!(fs::read(&out1).unwrap(), fs::read(&out2).unwrap());
    assert_ne!(fs::read(&out2).unwrap(), fs::read(&out_mix).unwrap());

    // Served RPC exposes all new controls, refuses out-of-range track cleanly,
    // and stays online for a subsequent multi-track mix request.
    enable_mcp_settings(dir);
    let (_server, port, key) = start_serve(dir);
    let catalog = rpc_call(port, &key, "tools/list", json!({}));
    let tool = catalog["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "audio_visualization")
        .unwrap();
    let props = &tool["inputSchema"]["properties"];
    for field in [
        "rdd36_profile",
        "h264_rate_control",
        "h264_crf",
        "h264_bitrate_kbps",
        "audio_track_mode",
        "audio_track",
        "workers",
    ] {
        assert!(props.get(field).is_some(), "missing RPC property {field}");
    }

    let bad_out = dir.join("bad_track.mp4");
    let bad_reply = rpc_reply(
        port,
        &key,
        "audio_visualization",
        json!({
            "source": source,
            "output": bad_out,
            "width": 64,
            "height": 48,
            "fps": 10,
            "audio_track_mode": "select",
            "audio_track": 5,
        }),
    );
    assert!(
        bad_reply["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("out of range"),
        "{bad_reply}"
    );
    assert!(!bad_out.exists());

    let rpc_mix_out = dir.join("rpc_mix.mp4");
    let ok_reply = rpc_reply(
        port,
        &key,
        "audio_visualization",
        json!({
            "source": source,
            "output": rpc_mix_out,
            "width": 64,
            "height": 48,
            "fps": 10,
            "audio_track_mode": "mix",
        }),
    );
    assert_eq!(ok_reply["result"]["audio_track_mode"], "mix", "{ok_reply}");
    assert_eq!(ok_reply["result"]["source_audio_tracks"], 2, "{ok_reply}");
    assert!(rpc_mix_out.exists());
}