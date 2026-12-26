//! Run the shipping CLI and authenticated server with no previous project,
//! history or reports, then demux and decode their actual output files.
#[path = "support/movie_rpc.rs"]
mod movie_rpc;
use disc_library::media_pipeline::{
    aac_lc::decode_audio_with_rate, h264::BaselineH264Decoder, mp4, prores::decode_prores_frame,
};
use movie_rpc::*;
use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

struct Album(PathBuf);
impl Album {
    fn new(name: &str) -> Self {
        let root = std::env::temp_dir().join(format!(
            "photo-movie-{name}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&root).unwrap();
        for (name, level) in [("B.ppm", 210u8), ("a.PPM", 40u8)] {
            fs::write(
                root.join(name),
                [b"P6\n2 7\n255\n".as_slice(), &[level; 42]].concat(),
            )
            .unwrap();
        }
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
impl Drop for Album {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn tone(path: &Path) {
    let pcm: Vec<u8> = (0..4410)
        .flat_map(|i| {
            let x = (i as f64 * std::f64::consts::TAU * 400. / 44100.).sin();
            ((x * 16000.) as i16).to_le_bytes()
        })
        .collect();
    let size = pcm.len() as u32;
    let mut wave = b"RIFF".to_vec();
    wave.extend((size + 36).to_le_bytes());
    wave.extend(b"WAVEfmt \x10\0\0\0\x01\0\x01\0");
    wave.extend(44100u32.to_le_bytes());
    wave.extend(88200u32.to_le_bytes());
    wave.extend(b"\x02\0\x10\0data");
    wave.extend(size.to_le_bytes());
    wave.extend(pcm);
    fs::write(path, wave).unwrap();
}

#[test]
fn folder_auto_uses_registry_and_decodes_real_cfr_pictures_and_looped_sound() {
    let album = Album::new("auto");
    let dir = &album.0;
    let desc = album.cli(&["--settings-describe"]);
    for key in [
        "photo_slideshow",
        "slideshow.duration_ms",
        "slideshow.zoom_end",
        "slideshow.fade_in_ms",
    ] {
        assert!(
            desc.as_array().unwrap().iter().any(|row| row["key"] == key),
            "{key}"
        );
    }
    for setting in [
        "slideshow.width=64",
        "slideshow.height=32",
        "slideshow.duration_ms=500",
        "slideshow.fps=30000",
        "slideshow.denominator=1001",
        "slideshow.transition_ms=200",
    ] {
        album.cli(&["--settings-set", setting]);
    }
    let output = dir.join("trip.mp4");
    let sound = dir.join("tone.wav");
    tone(&sound);
    let receipt = album.cli(&[
        "--photo-slideshow",
        dir.to_str().unwrap(),
        output.to_str().unwrap(),
        "--soundtrack",
        sound.to_str().unwrap(),
    ]);
    assert_eq!(receipt["frames"], 30);
    assert_eq!(receipt["audio_frames"], 48048);
    assert_eq!(receipt["bytes"], fs::metadata(&output).unwrap().len());
    let tracks = mp4::read_tracks(&output).unwrap();
    let mut file = fs::File::open(&output).unwrap();
    let video = tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!(
        (video.width, video.height, video.timescale),
        (64, 32, 30000)
    );
    assert_eq!(video.sample_durations, vec![1001; 30]);
    let mut decoder = BaselineH264Decoder::from_avcc(&video.avcc_record).unwrap();
    let mut luma = Vec::new();
    for i in 0..30 {
        let sample = mp4::read_sample(&mut file, video, i).unwrap();
        let frame = decoder.decode_avcc_sample(&sample).unwrap();
        luma.push(frame.y[16 * 64 + 32]);
        assert!(frame.y[0] > 24, "unexpected black border at frame {i}");
    }
    assert!(
        luma[0] < 75 && luma[12] > 90 && luma[12] < 180 && luma[29] > 165,
        "{luma:?}"
    );
    let audio = tracks.iter().find(|t| t.is_audio()).unwrap();
    assert_eq!(audio.duration_ticks - audio.media_start, 48048);
    let packets: Vec<_> = (0..audio.sizes.len())
        .map(|i| mp4::read_sample(&mut file, audio, i).unwrap())
        .collect();
    let pcm = decode_audio_with_rate(&packets, audio.channels as usize, audio.sample_rate).unwrap();
    let peak = |start: usize| {
        pcm[start..start + 2000]
            .iter()
            .map(|s| s.abs())
            .fold(0f32, f32::max)
    };
    assert!(
        peak(24000) > 0.01 && peak(35000) > 0.01,
        "short sound must play again"
    );
    assert!(
        peak(1200) < peak(24000) && peak(46600) < peak(24000),
        "missing fades"
    );
}

#[test]
fn both_mov_encodings_trim_a_longer_track_to_the_last_picture() {
    let album = Album::new("trim");
    let dir = &album.0;
    let sound = dir.join("tone.wav");
    tone(&sound);
    for (codec, fourcc) in [("auto", "apch"), ("h264", "avc1")] {
        let movie = dir.join(format!("{codec}.mov"));
        let request = json!({"images":[dir.join("a.PPM")], "output":movie,
            "width":50,"height":34,"fps":25,"duration_ms":80,"soundtrack":sound,
            "fade_in_ms":0,"fade_out_ms":0,"codec":codec});
        let receipt = album.cli(&["--photo-slideshow", &request.to_string()]);
        assert_eq!(receipt["audio_frames"], 3840);
        assert_eq!(&fs::read(&movie).unwrap()[4..12], b"ftypqt  ");
        let tracks = mp4::read_tracks(&movie).unwrap();
        let video = tracks.iter().find(|t| t.is_video()).unwrap();
        assert_eq!(video.codec, fourcc);
        assert_eq!(video.sample_durations, [1, 1]);
        let audio = tracks.iter().find(|t| t.is_audio()).unwrap();
        assert_eq!(audio.duration_ticks - audio.media_start, 3840);
        let mut file = fs::File::open(&movie).unwrap();
        let packets: Vec<_> = (0..audio.sizes.len())
            .map(|i| mp4::read_sample(&mut file, audio, i).unwrap())
            .collect();
        let samples =
            decode_audio_with_rate(&packets, audio.channels as usize, audio.sample_rate).unwrap();
        assert!(samples[1024..4864].iter().any(|s| s.abs() > 0.01));
    }
}

#[test]
fn rpc_bad_input_is_local_then_ordered_ten_bit_movie_and_wrapped_export_work() {
    let album = Album::new("rpc");
    let dir = &album.0;
    enable_mcp_settings(dir);
    let (_server, port, key) = start_serve(dir);
    let catalog = rpc_call(port, &key, "tools/list", json!({}));
    let schema = &catalog["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "photo_slideshow")
        .unwrap()["inputSchema"];
    assert_eq!(schema["properties"]["images"]["type"], "array");
    let described = rpc_call(port, &key, "settings.describe", json!({}));
    assert!(described
        .as_array()
        .unwrap()
        .iter()
        .any(|r| r["key"] == "slideshow.transition"));
    let movie = dir.join("ordered.mov");
    let mut request = json!({"output":movie,"images":[{"path":dir.join("B.ppm"),"duration_ms":100},dir.join("a.PPM")],
        "fps":10,"width":32,"height":32,"duration_ms":300,"transition":"cut","motion":"still",
        "codec":"prores","container":"mov","soundtrack":dir.join("missing.wav")});
    let fail = rpc_reply(port, &key, "photo_slideshow", request.clone());
    assert!(
        fail["error"]["message"]
            .as_str()
            .unwrap()
            .contains("Soundtrack"),
        "{fail}"
    );
    assert!(!movie.exists());
    assert_eq!(rpc_call(port, &key, "ping", json!({})), json!({}));
    let status = tool_call(port, &key, "memory_budget", json!({"action":"status"}));
    assert!(status["runtime"]["parallel_encodes"].as_u64().unwrap() > 0);
    request.as_object_mut().unwrap().remove("soundtrack");
    let reply = rpc_reply(port, &key, "photo_slideshow", request.clone());
    assert_eq!(reply["result"]["frames"], 4, "{reply}");
    let tracks = mp4::read_tracks(&movie).unwrap();
    assert_eq!(tracks.len(), 1);
    let video = &tracks[0];
    assert_eq!(video.codec, "apch");
    let mut file = fs::File::open(&movie).unwrap();
    for i in 0..4 {
        let frame = decode_prores_frame(&mp4::read_sample(&mut file, video, i).unwrap()).unwrap();
        assert_eq!((frame.width, frame.height), (32, 32));
        assert_eq!(frame.y10[0] > 500, i == 0, "incorrect order at {i}");
    }
    let saved = fs::read(&movie).unwrap();
    assert!(rpc_reply(port, &key, "photo_slideshow", request.clone())["error"].is_object());
    assert_eq!(fs::read(&movie).unwrap(), saved);
    request["output"] = json!(dir.join("again.mov"));
    let receipt = tool_call(port, &key, "photo_slideshow", json!({"input":request}));
    assert_eq!(receipt["frames"], 4);
    assert_eq!(saved, fs::read(dir.join("again.mov")).unwrap());
    assert!(fs::read_dir(dir).unwrap().all(|e| !e
        .unwrap()
        .file_name()
        .to_string_lossy()
        .contains(".tmp-")));
}

#[test]
fn resource_profiles_preserve_movie_bytes_and_failures_leave_no_partials() {
    let album = Album::new("profiles");
    let dir = &album.0;
    let mut reference = None;
    for mode in ["standard", "performance", "yolo"] {
        let output = dir.join(format!("{mode}.mp4"));
        let input = json!({"folder":dir,"output":output,"width":64,"height":48,
            "fps":5,"duration_ms":600,"transition":"wipe","transition_ms":200,
            "motion":"manual","pan_y":-100,"zoom_start":125,"zoom_end":100});
        let receipt = album.cli(&[
            "--photo-slideshow",
            &input.to_string(),
            "--memory-budget-mode",
            mode,
        ]);
        assert_eq!(receipt["frames"], 6);
        assert_eq!(receipt["audio_tracks"], 0);
        let bytes = fs::read(output).unwrap();
        if let Some(original) = &reference {
            assert_eq!(&bytes, original);
        } else {
            reference = Some(bytes);
        }
    }
    let invalid = dir.join("bad.png");
    fs::write(&invalid, b"\x89PNG\r\n\x1a\n").unwrap();
    let target = dir.join("bad.mp4");
    for error in [
        json!({"images":[dir.join("a.PPM"),dir.join("B.ppm"),invalid],"duration_ms":50}),
        json!({"folder":dir,"images":[dir.join("B.ppm")]}),
        json!({"folder":dir,"codec":"prores"}),
        json!({"folder":dir,"soundtrack":invalid}),
        json!({"folder":dir,"duration_ms":0}),
        json!({"folder":dir,"unexpected":true}),
    ] {
        let mut request = json!({"output":target,"width":32,"height":32});
        request
            .as_object_mut()
            .unwrap()
            .extend(error.as_object().unwrap().clone());
        let result = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", dir)
            .args(["--photo-slideshow", &request.to_string()])
            .output()
            .unwrap();
        assert!(
            !result.status.success() && !result.stderr.is_empty(),
            "{request}"
        );
        assert!(!target.exists());
        assert!(fs::read_dir(dir).unwrap().all(|e| !e
            .unwrap()
            .file_name()
            .to_string_lossy()
            .contains(".tmp-")));
    }
}
