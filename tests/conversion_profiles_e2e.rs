use disc_library::media_pipeline::{
    ac3,
    compute::ComputeTopology,
    h264::{H264EncoderConfig, RealH264Encoder},
    mp4::{self, AudioTrackSpec, Mp4Writer},
    types::{MarkerKind, MarkerSpan, MediaTags, MemoryPolicy},
};
use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::Duration,
};
struct Scratch(PathBuf);
impl Scratch {
    fn new(tag: &str) -> Self {
        let data = std::env::temp_dir().join(format!("disc-profiles-{tag}-{}", std::process::id()));
        fs::create_dir(&data).unwrap();
        Self(data)
    }
    fn cli(&self, args: &[&str]) -> Value {
        let out = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", &self.0)
            .args(args)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{args:?}: {} {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice(&out.stdout).unwrap()
    }
    fn action(&self, v: Value) -> Value {
        self.cli(&["--conversion-profiles", &v.to_string()])
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn movie(path: &Path) {
    recording(path, false);
}

fn recording(path: &Path, sync_pattern: bool) {
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut cfg = H264EncoderConfig::new(64, 48, 30, 1500);
    cfg.use_cabac = false;
    let mut enc = RealH264Encoder::with_config(cfg);
    let mut writer = Mp4Writer::create(
        path,
        64,
        48,
        30,
        &MediaTags::default(),
        &[MarkerSpan {
            start_ms: 0,
            end_ms: 100,
            kind: MarkerKind::Chapter,
            label: "Opening".into(),
        }],
    )
    .unwrap();
    writer.set_picture_rate(30000, 1001).unwrap();
    writer.set_video_config(enc.avcc_record());
    for i in 0..8 {
        let y = vec![if i < 4 { 50 } else { 208 }; 64 * 48];
        let uv = vec![128; 32 * 24];
        let (frame, _) = enc.encode_yuv420p(&topology, &y, &uv, &uv, i * 33367, true);
        writer
            .write_video_sample(&frame.avcc_sample, frame.keyframe)
            .unwrap();
    }
    let last = if sync_pattern { 40 * 1001 } else { 1001 };
    writer
        .set_video_durations(&[1001, 2002, 1001, 1001, 1001, 1001, 1001, last])
        .unwrap();
    let a = writer.add_audio(AudioTrackSpec::ac3("Mix", *b"eng", 48000, 2));
    let count = if sync_pattern { 50 } else { 10 };
    let silent = ac3::build_silent_frame(48000, 2, 192).unwrap();
    let packets =
        ac3::split_syncframes(&ac3::generate_ac3_stream(count, ac3::Ac3Role::Main)).frames;
    for (i, packet) in packets.iter().enumerate() {
        let packet = if sync_pattern && !matches!(i, 3..=7 | 20..=26 | 34..=36) {
            &silent
        } else {
            packet
        };
        writer.set_audio_frame_samples(a, 1536);
        writer.write_audio_sample(a, packet).unwrap();
    }
    writer.finish().unwrap();
}

#[test]
fn conversion_profiles_waveform_sync_moves_pcm_to_the_reference() {
    let d = Scratch::new("waveform");
    let src = d.0.join("original.mp4");
    recording(&src, true);
    let early = d.0.join("early.mov");
    let reference = d.0.join("reference.mov");
    let aligned = d.0.join("aligned.mov");
    for (file, delay) in [(&early, 0), (&reference, 128)] {
        d.action(json!({"action":"apply","source":src,"output":file,
            "overrides":{"audio_offset_ms":delay,"sidecars":false}}));
    }
    let report = d.action(json!({"action":"apply","source":early,"output":aligned,
        "reference":reference,"overrides":{"codec":"prores_422"}}));
    assert_eq!(report["frames"], 48);
    assert_eq!(report["audio_offset_ms"], 128, "{report}");
    let samples = |file: &Path| {
        let tracks = mp4::read_tracks(file).unwrap();
        let track = &tracks[1];
        assert!(track.pcm_little_endian);
        mp4::read_sample_range(
            &mut fs::File::open(file).unwrap(),
            track,
            0..track.sizes.len(),
        )
        .unwrap()
    };
    let reference = samples(&reference);
    assert!(reference.iter().any(|&v| v != 0));
    assert!(
        samples(&aligned) == reference,
        "corrected PCM must match the reference"
    );
}

#[test]
fn conversion_profiles_settings_and_action_form_preserve_explicit_choices() {
    let d = Scratch::new("defaults");
    let settings = d.cli(&["--settings-describe"]);
    assert!(settings.as_array().unwrap().iter().any(
        |s| s["key"] == "conversion_profiles" && s["modes"] == json!(["standard", "professional"])
    ));
    d.cli(&[
        "--settings-set",
        r#"conversion_profiles={"profile":"archive"}"#,
    ]);
    assert_eq!(
        d.cli(&["--conversion-profiles", "load"])["profile"]["codec"],
        "ffv1"
    );
    let request = r#"{"profile":"share","overrides":{"rate_control":"crf","quantizer":17}}"#;
    let result = d.cli(&["--conversion-profiles", "validate", request]);
    assert_eq!(result["profile"]["quantizer"], 17);
    assert_eq!(result["profile"]["codec"], "h264");
    for body in [
        r#"{"profile":"edit","profile":"share"}"#,
        r#"{"overrides":{"codec":"h264","codec":"ffv1"}}"#,
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", &d.0)
            .args(["--conversion-profiles", "validate", body])
            .output()
            .unwrap();
        assert!(!out.status.success());
        assert!(String::from_utf8_lossy(&out.stderr)
            .to_ascii_lowercase()
            .contains("duplicate"));
    }
}

#[test]
fn conversion_profiles_timed_ingest_stems_and_saved_goal() {
    let d = Scratch::new("timeline");
    let src = d.0.join("source.mp4");
    let out = d.0.join("A & B #é.mov");
    movie(&src);
    fs::write(
        src.with_extension("chapters.json"),
        r#"{"recording":"source.mp4","chapters":[{"pts_ms":100,"kind":"program_resume","label":"Return"}]}"#,
    )
    .unwrap();
    let p=d.action(json!({"action":"save","name":"studio","profile":"edit","overrides":{
        "stems":[{"track":1,"channels":[2,1],"name":"Bed"},{"track":1,"channels":[1],"name":"Voice","offset_ms":20}]}}));
    assert_eq!(d.action(json!({"action":"load","profile":"studio"})), p);
    let r = d.cli(&[
        "--convert",
        src.to_str().unwrap(),
        out.to_str().unwrap(),
        "--profile",
        "studio",
        "--markers",
        r#"[{"kind":"cut","frame":2,"end_frame":4,"label":"Intro <A> & B"}]"#,
    ]);
    assert_eq!(r["frames"], 9);
    let xml = fs::read_to_string(out.with_extension("xml")).unwrap();
    assert!(xml.contains("A%20%26%20B%20%23%C3%A9.mov") && xml.contains("Intro &lt;A&gt; &amp; B"));
    assert!(
        xml.contains("<in>2</in><out>4</out>") && xml.contains("<displayformat>DF</displayformat>")
    );
    assert!(
        xml.contains("<name>Opening</name>")
            && xml.contains("<name>Return</name>")
            && xml.contains("<trackindex>3</trackindex>")
    );
    let manifest: Value =
        serde_json::from_slice(&fs::read(out.with_extension("ingest.json")).unwrap()).unwrap();
    assert!(manifest["markers"]
        .as_array()
        .unwrap()
        .iter()
        .any(|m| m["kind"] == "cut" && m["frame"] == 3 && m["label"] == "Return"));
    assert!(manifest["markers"]
        .as_array()
        .unwrap()
        .iter()
        .any(|m| m["kind"] == "scene" && m["frame"] == 5));
    let tracks = mp4::read_tracks(&out).unwrap();
    assert_eq!(tracks.len(), 3);
    assert_eq!(
        (
            tracks[0].codec.as_str(),
            tracks[0].timescale,
            tracks[0].sample_delta,
            tracks[0].sizes.len()
        ),
        ("apch", 30000, 1001, 9)
    );
    assert_eq!((tracks[1].channels, tracks[2].channels), (2, 1));
    assert_eq!(tracks[2].duration_ticks, 14414);
    let mut f = fs::File::open(&out).unwrap();
    for i in 0..960 {
        assert!(mp4::read_sample(&mut f, &tracks[2], i)
            .unwrap()
            .iter()
            .all(|b| *b == 0));
    }
    assert!((960..3000).any(|i| mp4::read_sample(&mut f, &tracks[2], i)
        .unwrap()
        .iter()
        .any(|b| *b != 0)));
    assert_eq!(mp4::read_chapters(&out).unwrap()[0].label, "Opening");
}

#[test]
fn conversion_profiles_real_pass_counts_cfr_and_resource_invariance() {
    let d = Scratch::new("passes");
    let src = d.0.join("input.mp4");
    movie(&src);
    let mut bytes = None;
    for mode in ["standard", "performance", "yolo"] {
        d.cli(&["--settings-set", &format!("memory_budget.mode={mode}")]);
        let out = d.0.join(format!("{mode}.mp4"));
        let r = d.action(
            json!({"action":"apply","profile":"share","source":src,"output":out,
            "overrides":{"cfr":[60000,1001],"target_kbps":1500,"max_kbps":2500}}),
        );
        assert_eq!(r["passes_executed"], 2);
        assert_eq!(r["pass1_frames_analyzed"], 18);
        let tracks = mp4::read_tracks(&out).unwrap();
        assert_eq!(
            (
                tracks[0].timescale,
                tracks[0].sample_delta,
                tracks[0].sizes.len()
            ),
            (60000, 1001, 18)
        );
        let data = fs::read(&out).unwrap();
        if let Some(prev) = bytes {
            assert!(prev == data, "resource mode changed the bitstream");
        }
        bytes = Some(data);
    }
    for mode in ["vbr_1pass", "cbr", "cqp", "crf"] {
        let out = d.0.join(format!("{mode}.mp4"));
        let r = d.action(
            json!({"action":"apply","profile":"share","source":src,"output":out,
            "overrides":{"rate_control":mode,"target_kbps":1500,"max_kbps":1500}}),
        );
        assert_eq!(r["passes_executed"], 1);
        assert_eq!(r["pass1_frames_analyzed"], 0);
        assert_eq!(mp4::read_tracks(&out).unwrap()[0].sizes.len(), 9);
    }
}

#[test]
fn conversion_profiles_isolate_bad_files_and_preserve_existing_outputs() {
    let d = Scratch::new("batch");
    let src = d.0.join("incoming");
    fs::create_dir(&src).unwrap();
    movie(&src.join("first.mp4"));
    fs::copy(src.join("first.mp4"), src.join("second.mp4")).unwrap();
    fs::write(src.join("broken.mov"), b"broken").unwrap();
    let dst = d.0.join("edits");
    let r = d.action(
        json!({"action":"apply","source":src,"output":dst,"overrides":{"codec":"dnxhr_hq"}}),
    );
    assert_eq!(
        (r["converted"].as_u64(), r["failed"].as_u64()),
        (Some(2), Some(1)),
        "{r}"
    );
    let file = dst.join("first.mov");
    let tracks = mp4::read_tracks(&file).unwrap();
    assert_eq!(tracks[0].codec, "AVdh");
    let mut f = fs::File::open(&file).unwrap();
    let sample = mp4::read_sample(&mut f, &tracks[0], 0).unwrap();
    assert_eq!(sample.len(), 8192);
    assert_eq!(&sample[40..44], &1272u32.to_be_bytes());
    assert_ne!(sample, mp4::read_sample(&mut f, &tracks[0], 8).unwrap());
    let before = fs::read(&file).unwrap();
    let r = d.action(json!({"action":"apply","source":src,"output":dst}));
    assert_eq!(r["failed"], 3);
    assert_eq!(before, fs::read(file).unwrap());
    assert!(!dst.join("broken.mov").exists());
    let archive = d.0.join("archive.mkv");
    d.action(json!({"action":"apply","source":src.join("first.mp4"),"output":archive,"profile":"archive"}));
    let mkv = disc_library::media_pipeline::mkv::read_mkv_media(&archive).unwrap();
    assert_eq!(mkv.tracks[0].codec_id, "V_FFV1");
    let (_, u, _) = disc_library::media_pipeline::ffv1::decode_ffv1_frame(
        &mkv.tracks[0].codec_private,
        &mkv.blocks
            .iter()
            .find(|b| b.track_number == mkv.tracks[0].track_number)
            .unwrap()
            .data,
        64,
        48,
    )
    .unwrap();
    assert_eq!(u.len(), 768);
}

#[test]
fn conversion_profiles_reads_back_dnxhr_avdh_and_streams_mkv_and_uncapped_settings() {
    let d = Scratch::new("dnxhr-readback-uncapped");
    let src = d.0.join("source.mp4");
    movie(&src);

    // 1. Produce a DNxHR HQ (`AVdh`) MOV and read it back as a conversion input
    //    with automatic scene detection enabled.
    let dnxhr = d.0.join("mezzanine.mov");
    let r1 = d.action(json!({
        "action": "apply",
        "source": src,
        "output": dnxhr,
        "overrides": {"codec": "dnxhr_hq", "container": "mov", "sidecars": false}
    }));
    assert_eq!(r1["frames"], 9);
    let dnx_tracks = mp4::read_tracks(&dnxhr).unwrap();
    assert_eq!(dnx_tracks[0].codec, "AVdh");

    let roundtrip = d.0.join("from_dnxhr.mp4");
    let r2 = d.action(json!({
        "action": "apply",
        "profile": "share",
        "source": dnxhr,
        "output": roundtrip,
        "overrides": {
            "rate_control": "vbr_1pass",
            "target_kbps": 1_500_000,
            "max_kbps": 2_000_000,
            "keyframe_interval": 25_000,
            "sidecars": true,
            "detect_scenes": true,
            "scene_threshold": 40
        }
    }));
    assert_eq!(r2["frames"], 9);
    assert_eq!(r2["scene_detection_applied"], true);
    let manifest: Value = serde_json::from_slice(
        &fs::read(roundtrip.with_extension("ingest.json")).unwrap(),
    )
    .unwrap();
    assert!(
        manifest["markers"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["kind"] == "scene" && m["frame"] == 5),
        "DNxHR AVdh readback must decode real scene cut: {manifest}"
    );
    let rt_tracks = mp4::read_tracks(&roundtrip).unwrap();
    assert_eq!(rt_tracks[0].sizes.len(), 9);
    assert_eq!(rt_tracks.len(), 2);

    // 2. High CFR (> 120 fps), > 8 routed channels (10-ch stem), > 1 hr offset, > 100k ppm drift.
    let uncapped_mov = d.0.join("uncapped.mov");
    let r3 = d.action(json!({
        "action": "apply",
        "source": dnxhr,
        "output": uncapped_mov,
        "overrides": {
            "codec": "prores_proxy",
            "container": "mov",
            "cfr": [240, 1],
            "audio_offset_ms": 4_000_000,
            "drift_ppm": 150_000,
            "audio_codec": "pcm",
            "audio_bit_depth": 16,
            "audio_sample_rate": 96_000,
            "sidecars": false,
            "stems": [{
                "name": "TenChannel",
                "track": 1,
                "channels": [1, 2, 1, 2, 1, 2, 1, 2, 1, 2],
                "offset_ms": -4_000_000
            }]
        }
    }));
    assert!(r3["frames"].as_u64().unwrap() >= 60, "{r3}");
    let uncapped_tracks = mp4::read_tracks(&uncapped_mov).unwrap();
    assert_eq!(uncapped_tracks[0].timescale, 240);
    assert_eq!(uncapped_tracks[1].channels, 10);
    assert_eq!(uncapped_tracks[1].sample_rate, 96_000);

    // 3. Stream FFV1 MKV archive back into MP4 without whole-file footage loading.
    let archive = d.0.join("archive.mkv");
    d.action(json!({
        "action": "apply",
        "source": src,
        "output": archive,
        "profile": "archive"
    }));
    let from_mkv = d.0.join("from_mkv.mp4");
    let r4 = d.action(json!({
        "action": "apply",
        "profile": "share",
        "source": archive,
        "output": from_mkv,
        "overrides": {"rate_control": "crf", "quantizer": 20, "cfr": [25000, 1001]}
    }));
    assert!(r4["frames"].as_u64().unwrap() >= 1, "{r4}");
    let mkv_rt_tracks = mp4::read_tracks(&from_mkv).unwrap();
    assert_eq!((mkv_rt_tracks[0].timescale, mkv_rt_tracks[0].sample_delta), (25000, 1001));
}

fn write_test_wav(path: &Path, sample_rate: u32, channels: u16, freq_l: f64, freq_r: f64, frames: usize) {
    let mut pcm = Vec::with_capacity(frames * usize::from(channels));
    for i in 0..frames {
        let t = i as f64 / f64::from(sample_rate);
        let l = (0.35 * (2.0 * std::f64::consts::PI * freq_l * t).sin() * 32767.0).round() as i16;
        pcm.push(l);
        if channels > 1 {
            let r = (0.35 * (2.0 * std::f64::consts::PI * freq_r * t).sin() * 32767.0).round() as i16;
            pcm.push(r);
        }
    }
    let data_bytes = (pcm.len() * 2) as u32;
    let byte_rate = sample_rate * u32::from(channels) * 2;
    let block_align = channels * 2;
    let mut buf = Vec::with_capacity(44 + data_bytes as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    buf.extend_from_slice(b"WAVEfmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&channels.to_le_bytes());
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&byte_rate.to_le_bytes());
    buf.extend_from_slice(&block_align.to_le_bytes());
    buf.extend_from_slice(&16u16.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());
    for s in pcm {
        buf.extend_from_slice(&s.to_le_bytes());
    }
    fs::write(path, buf).unwrap();
}

fn write_test_flac(path: &Path, sample_rate: u32, frames: usize, freq_l: f64, freq_r: f64) {
    let mut samples = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        let t = i as f64 / f64::from(sample_rate);
        samples.push((0.3 * (2.0 * std::f64::consts::PI * freq_l * t).sin()) as f32);
        samples.push((0.3 * (2.0 * std::f64::consts::PI * freq_r * t).sin()) as f32);
    }
    let track = disc_library::audio_codecs::PcmTrack::new(sample_rate, 2, samples);
    let flac_bytes = disc_library::audio_codecs::flac::encode_flac(&track).unwrap();
    fs::write(path, flac_bytes).unwrap();
}

fn write_test_m4a(path: &Path, sample_rate: u32, frames: usize, freq: f64) {
    let mut pcm = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        let t = i as f64 / f64::from(sample_rate);
        let s = (0.3 * (2.0 * std::f64::consts::PI * freq * t).sin() * 32767.0).round() as i16;
        pcm.push(s);
        pcm.push(s);
    }
    let enc = disc_library::media_pipeline::aac::AacEncoder::new(sample_rate, 2, 192);
    let asc = enc.audio_specific_config();
    let encoded = enc.encode_pcm(&pcm, 0);
    let mut writer = Mp4Writer::create(path, 0, 0, 1, &MediaTags::default(), &[]).unwrap();
    writer.set_brand(mp4::Mp4Brand::M4a);
    let aidx = writer.add_audio(AudioTrackSpec::aac("Podcast", *b"eng", sample_rate, 2, asc));
    for pkt in &encoded {
        writer.set_audio_frame_samples(aidx, 1024);
        writer.write_audio_sample(aidx, &pkt.data).unwrap();
    }
    writer.finish().unwrap();
}

fn write_test_ac3(path: &Path, frames: usize, freq: f64) {
    let mut samples = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        let t = i as f64 / 48_000.0;
        let s = (0.35 * (2.0 * std::f64::consts::PI * freq * t).sin()) as f32;
        samples.push(s);
        samples.push(s * 0.8);
    }
    let bytes = ac3::encode_pcm(&samples, 2, 48_000, 192).unwrap();
    fs::write(path, bytes).unwrap();
}

#[test]
fn conversion_profiles_mixed_folder_converts_real_wav_flac_m4a_ac3_and_video() {
    let d = Scratch::new("mixed-audio-video");
    let incoming = d.0.join("incoming");
    fs::create_dir(&incoming).unwrap();

    movie(&incoming.join("video.mp4"));
    write_test_wav(&incoming.join("voice.wav"), 48_000, 2, 440.0, 660.0, 12_000);
    write_test_flac(&incoming.join("music.flac"), 48_000, 12_000, 520.0, 780.0);
    write_test_m4a(&incoming.join("podcast.m4a"), 48_000, 12_288, 330.0);
    write_test_ac3(&incoming.join("surround.ac3"), 12_288, 600.0);

    // 1. Edit profile (MOV + 24-bit PCM + sidecars) on mixed video + audio folder.
    let edit_out = d.0.join("out-edit");
    let r_edit = d.action(json!({
        "action": "apply",
        "profile": "edit",
        "source": incoming,
        "output": edit_out
    }));
    assert_eq!(
        (r_edit["converted"].as_u64(), r_edit["failed"].as_u64()),
        (Some(5), Some(0)),
        "edit mixed batch must convert all 5 files: {r_edit}"
    );
    // Video file preserves video + audio behavior.
    let v_tracks = mp4::read_tracks(&edit_out.join("video.mov")).unwrap();
    assert!(v_tracks.iter().any(|t| t.is_video() && t.codec == "apch"));
    assert!(v_tracks.iter().any(|t| t.is_audio()));

    // Every audio-only input produced a valid audio-only MOV with 24-bit PCM and clean audio-only XML.
    for stem in ["voice", "music", "podcast", "surround"] {
        let mov = edit_out.join(format!("{stem}.mov"));
        let tracks = mp4::read_tracks(&mov).unwrap_or_else(|e| panic!("{stem}.mov: {e}"));
        assert!(
            tracks.iter().all(|t| !t.is_video()),
            "{stem}.mov must not carry a bogus video track"
        );
        assert_eq!(tracks.len(), 1, "{stem}.mov");
        assert_eq!(tracks[0].codec, "in24", "{stem}.mov");
        assert_eq!(tracks[0].channels, 2, "{stem}.mov");
        let raw = mp4::read_sample_range(
            &mut fs::File::open(&mov).unwrap(),
            &tracks[0],
            0..tracks[0].sizes.len(),
        )
        .unwrap();
        assert!(raw.iter().any(|&b| b != 0), "{stem}.mov PCM must contain real audio");

        let xml = fs::read_to_string(mov.with_extension("xml")).unwrap();
        assert!(xml.contains("<xmeml version=\"5\">") && xml.contains("<audio>"), "{stem} xml");
        assert!(!xml.contains("<video>"), "{stem} audio-only xml must not emit 0x0 video");
        let manifest: Value =
            serde_json::from_slice(&fs::read(mov.with_extension("ingest.json")).unwrap()).unwrap();
        assert_eq!(manifest["media_kind"], "audio", "{stem} manifest");
        assert!(manifest["size"].is_null(), "{stem} manifest size");
    }

    // 2. Share profile (MP4 + AAC) on mixed video + audio folder.
    let share_out = d.0.join("out-share");
    let r_share = d.action(json!({
        "action": "apply",
        "profile": "share",
        "source": incoming,
        "output": share_out
    }));
    assert_eq!(
        (r_share["converted"].as_u64(), r_share["failed"].as_u64()),
        (Some(5), Some(0)),
        "share mixed batch must convert all 5 files: {r_share}"
    );
    for stem in ["voice", "music", "podcast", "surround"] {
        let mp4_path = share_out.join(format!("{stem}.mp4"));
        let tracks = mp4::read_tracks(&mp4_path).unwrap();
        assert!(tracks.iter().all(|t| !t.is_video()), "{stem}.mp4");
        assert_eq!(tracks.len(), 1, "{stem}.mp4");
        assert_eq!(tracks[0].codec, "mp4a", "{stem}.mp4");
        assert!(!tracks[0].sizes.is_empty(), "{stem}.mp4");
    }

    // 3. Archive profile (MKV + PCM) on mixed video + audio folder.
    let archive_out = d.0.join("out-archive");
    let r_archive = d.action(json!({
        "action": "apply",
        "profile": "archive",
        "source": incoming,
        "output": archive_out
    }));
    assert_eq!(
        (r_archive["converted"].as_u64(), r_archive["failed"].as_u64()),
        (Some(5), Some(0)),
        "archive mixed batch must convert all 5 files: {r_archive}"
    );
    for stem in ["voice", "music", "podcast", "surround"] {
        let mkv_path = archive_out.join(format!("{stem}.mkv"));
        let mkv = disc_library::media_pipeline::mkv::read_mkv_media(&mkv_path).unwrap();
        assert!(mkv.tracks.iter().all(|t| t.track_type != 1), "{stem}.mkv");
        assert_eq!(mkv.tracks.len(), 1, "{stem}.mkv");
        assert_eq!(mkv.tracks[0].codec_id, "A_PCM/INT/LIT", "{stem}.mkv");
        assert!(!mkv.blocks.is_empty(), "{stem}.mkv");
    }

    // 4. Readback of audio-only MOV with multi-stem routing, offset, AC-3 codec override, and audio-only export.
    let stemmed = d.0.join("stemmed.mov");
    let r_stem = d.action(json!({
        "action": "apply",
        "source": edit_out.join("voice.mov"),
        "output": stemmed,
        "overrides": {
            "sidecars": false,
            "stems": [
                {"name": "Left", "track": 1, "channels": [1]},
                {"name": "RightDelayed", "track": 1, "channels": [2], "offset_ms": 25}
            ]
        }
    }));
    assert_eq!(r_stem["media_kind"], "audio", "{r_stem}");
    let stem_tracks = mp4::read_tracks(&stemmed).unwrap();
    assert_eq!(stem_tracks.len(), 2);
    assert_eq!((stem_tracks[0].channels, stem_tracks[1].channels), (1, 1));

    let ac3_mp4 = d.0.join("music_ac3.mp4");
    let r_ac3 = d.action(json!({
        "action": "apply",
        "profile": "share",
        "source": incoming.join("music.flac"),
        "output": ac3_mp4,
        "overrides": {"audio_codec": "ac3", "audio_bitrate_kbps": 192}
    }));
    assert_eq!(r_ac3["media_kind"], "audio", "{r_ac3}");
    let ac3_tracks = mp4::read_tracks(&ac3_mp4).unwrap();
    assert_eq!(ac3_tracks.len(), 1);
    assert!(ac3_tracks[0].is_ac3);

    let wav_export_out = d.0.join("voice_sidecar.xml");
    let r_exp = d.action(json!({
        "action": "export",
        "source": incoming.join("voice.wav"),
        "output": wav_export_out,
        "markers": [{"kind": "chapter", "frame": 1, "label": "Verse"}]
    }));
    assert_eq!(r_exp["media_kind"], "audio", "{r_exp}");
    let exp_xml = fs::read_to_string(&wav_export_out).unwrap();
    assert!(exp_xml.contains("<name>Verse</name>") && !exp_xml.contains("<video>"));
}

#[test]
fn conversion_profiles_batch_collision_safe_naming_distinguishes_inputs_and_never_overwrites() {
    let d = Scratch::new("batch-collisions");
    let incoming = d.0.join("incoming");
    fs::create_dir(&incoming).unwrap();

    // Two videos with the same stem (`clip.mp4` and `clip.mkv`), plus an audio file
    // sharing the same stem (`clip.wav`), plus a secondary-collision file (`clip-mp4.ac3`),
    // plus a unique file (`solo.mp4`).
    movie(&incoming.join("clip.mp4"));
    d.action(json!({
        "action": "apply",
        "profile": "archive",
        "source": incoming.join("clip.mp4"),
        "output": incoming.join("clip.mkv")
    }));
    write_test_wav(&incoming.join("clip.wav"), 48_000, 2, 440.0, 440.0, 9_600);
    write_test_ac3(&incoming.join("clip-mp4.ac3"), 9_216, 880.0);
    fs::copy(incoming.join("clip.mp4"), incoming.join("solo.mp4")).unwrap();

    let dst = d.0.join("edits");
    let r = d.action(json!({
        "action": "apply",
        "profile": "edit",
        "source": incoming,
        "output": dst
    }));
    assert_eq!(
        (r["converted"].as_u64(), r["failed"].as_u64()),
        (Some(5), Some(0)),
        "all colliding and non-colliding inputs must convert: {r}"
    );

    let out_mp4 = dst.join("clip-mp4.mov");
    let out_mkv = dst.join("clip-mkv.mov");
    let out_wav = dst.join("clip-wav.mov");
    let out_ac3 = dst.join("clip-mp4-ac3.mov");
    let out_solo = dst.join("solo.mov");
    for path in [&out_mp4, &out_mkv, &out_wav, &out_ac3, &out_solo] {
        assert!(path.is_file(), "missing {}", path.display());
        assert!(path.with_extension("xml").is_file(), "missing xml for {}", path.display());
        assert!(
            path.with_extension("ingest.json").is_file(),
            "missing manifest for {}",
            path.display()
        );
    }
    assert!(!dst.join("clip.mov").exists(), "ambiguous clip.mov must not be written");
    assert!(mp4::read_tracks(&out_mp4).unwrap().iter().any(|t| t.is_video()));
    assert!(mp4::read_tracks(&out_mkv).unwrap().iter().any(|t| t.is_video()));
    assert!(mp4::read_tracks(&out_wav).unwrap().iter().all(|t| !t.is_video()));
    assert!(mp4::read_tracks(&out_ac3).unwrap().iter().all(|t| !t.is_video()));

    // Non-overwrite check: preserve existing disambiguated outputs on re-run,
    // while allowing a missing sibling (`clip-mkv.mov`) to be created cleanly.
    let mp4_before = fs::read(&out_mp4).unwrap();
    let wav_before = fs::read(&out_wav).unwrap();
    let ac3_before = fs::read(&out_ac3).unwrap();
    let solo_before = fs::read(&out_solo).unwrap();
    fs::remove_file(&out_mkv).unwrap();
    fs::remove_file(out_mkv.with_extension("xml")).unwrap();
    fs::remove_file(out_mkv.with_extension("ingest.json")).unwrap();

    let rerun = d.action(json!({
        "action": "apply",
        "profile": "edit",
        "source": incoming,
        "output": dst
    }));
    assert_eq!(
        (rerun["converted"].as_u64(), rerun["failed"].as_u64()),
        (Some(1), Some(4)),
        "rerun must only create missing clip-mkv.mov and refuse overwriting the other 4: {rerun}"
    );
    assert!(out_mkv.is_file());
    assert_eq!(fs::read(&out_mp4).unwrap(), mp4_before);
    assert_eq!(fs::read(&out_wav).unwrap(), wav_before);
    assert_eq!(fs::read(&out_ac3).unwrap(), ac3_before);
    assert_eq!(fs::read(&out_solo).unwrap(), solo_before);
}

#[test]
fn conversion_profiles_streams_flac_with_bounded_memory_accounting() {
    let d = Scratch::new("flac-streaming-budget");
    let src = d.0.join("long_master.flac");
    // 220_000 stereo frames -> ~1.76 MB decoded f32 PCM + >550 KB compressed FLAC.
    write_test_flac(&src, 48_000, 220_000, 440.0, 660.0);
    let flac_size = fs::metadata(&src).unwrap().len();
    let full_decoded_bytes = 220_000u64 * 2 * 4;
    assert!(flac_size > 400_000, "expected substantial FLAC file, got {flac_size}");

    // 1. Set a tight memory ceiling strictly below (file_size + full_decoded_pcm_bytes).
    //    Whole-file loading + full decode (~2.3 MB) would exceed 1 MiB, whereas
    //    frame-by-frame streaming uses ~288 KiB working memory and succeeds cleanly.
    let tight_ceiling = 1_048_576u64;
    assert!(tight_ceiling < flac_size + full_decoded_bytes);
    d.cli(&["--settings-set", "memory_budget.mode=standard"]);
    d.cli(&[
        "--settings-set",
        &format!("memory_budget.ceiling_bytes={tight_ceiling}"),
    ]);
    let out = d.0.join("streamed.mov");
    let r = d.action(json!({
        "action": "apply",
        "profile": "edit",
        "source": src,
        "output": out,
        "overrides": {"sidecars": false}
    }));
    assert_eq!(r["media_kind"], "audio", "{r}");
    assert_eq!(r["audio_sample_rate"], 48_000, "{r}");
    assert_eq!(r["audio_channels"], 2, "{r}");
    let tracks = mp4::read_tracks(&out).unwrap();
    assert_eq!(tracks.len(), 1);
    assert_eq!(tracks[0].codec, "in24");
    assert_eq!(tracks[0].duration_ticks, 220_000);

    // 2. An impossibly tiny ceiling (64 KiB, below even one bounded streaming frame
    //    window) must be truthfully refused by memory-budget accounting.
    d.cli(&["--settings-set", "memory_budget.ceiling_bytes=65536"]);
    let refused_out = d.0.join("refused.mov");
    let out_cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", &d.0)
        .args([
            "--conversion-profiles",
            &json!({
                "action": "apply",
                "profile": "edit",
                "source": src,
                "output": refused_out,
                "overrides": {"sidecars": false}
            })
            .to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        !out_cmd.status.success(),
        "64 KiB budget ceiling must reject FLAC working set"
    );
    let stderr = String::from_utf8_lossy(&out_cmd.stderr).to_ascii_lowercase();
    assert!(
        stderr.contains("memory") || stderr.contains("ceiling"),
        "expected memory ceiling error, got: {stderr}"
    );
    assert!(!refused_out.exists());
}

#[test]
fn conversion_profiles_exposes_all_operational_parameters_in_cli_and_dzv3() {
    use sha2::{Digest, Sha256};

    // 1. Verify operations.dzv3 exposes every operational profile parameter and
    //    carries a valid canonical content_digest.
    let raw = fs::read_to_string("design/widgets/widget.disc-library.operations.dzv3").unwrap();
    let mut doc: Value = serde_json::from_str(&raw).unwrap();
    let fields: Vec<String> = doc["controls"]["conversion_profiles"]["fields"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|v| v.as_str().map(str::to_owned))
        .collect();
    for expected in [
        "profile:",
        "name:",
        "source:",
        "output:",
        "reference:",
        "start_frame:",
        "workers:",
        "codec:",
        "container:",
        "rate_control:",
        "target_kbps:",
        "max_kbps:",
        "buffer_size_kbps:",
        "multipass:",
        "quantizer:",
        "keyframe_interval:",
        "cfr:",
        "drop_frame:",
        "sidecars:",
        "detect_scenes:",
        "scene_threshold:",
        "audio_codec:",
        "audio_bit_depth:",
        "audio_bitrate_kbps:",
        "audio_sample_rate:",
        "audio_offset_ms:",
        "drift_ppm:",
        "stems:",
        "markers:",
        "export_format:",
        "csv_delimiter:",
        "export_frame_rate:",
    ] {
        assert!(
            fields.iter().any(|f| f.starts_with(expected)),
            "operations.dzv3 missing conversion_profiles field {expected}"
        );
    }
    let declared = doc["content_digest"].as_str().unwrap().to_owned();
    doc.as_object_mut().unwrap().remove("content_digest");
    let canonical = serde_json::to_string(&doc).unwrap();
    let computed = format!(
        "sha256:{}",
        Sha256::digest(canonical.as_bytes())
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    );
    assert_eq!(declared, computed, "operations.dzv3 content_digest mismatch");

    // 2. Exercise direct CLI flags on `--convert` covering every operational parameter.
    let d = Scratch::new("cli-all-params");
    let src = d.0.join("src.mp4");
    let out = d.0.join("cli_out.mp4");
    movie(&src);
    let r = d.cli(&[
        "--convert",
        src.to_str().unwrap(),
        out.to_str().unwrap(),
        "--profile",
        "share",
        "--codec",
        "h264",
        "--container",
        "mp4",
        "--rate-control",
        "vbr_2pass",
        "--target-kbps",
        "1500",
        "--max-kbps",
        "2500",
        "--buffer-size-kbps",
        "3000",
        "--multipass",
        "quarter_res",
        "--keyframe-interval",
        "30",
        "--cfr",
        "30000/1001",
        "--drop-frame",
        "true",
        "--sidecars",
        "true",
        "--detect-scenes",
        "true",
        "--scene-threshold",
        "35",
        "--audio-codec",
        "aac",
        "--audio-bit-depth",
        "16",
        "--audio-bitrate-kbps",
        "192",
        "--audio-sample-rate",
        "48000",
        "--audio-offset-ms",
        "20",
        "--drift-ppm",
        "50",
        "--start-frame",
        "10",
        "--workers",
        "2",
    ]);
    assert_eq!(r["passes_executed"], 2, "{r}");
    assert_eq!(r["scene_detection_applied"], true, "{r}");
    let tracks = mp4::read_tracks(&out).unwrap();
    assert_eq!((tracks[0].timescale, tracks[0].sample_delta), (30000, 1001));
    assert_eq!(tracks[1].codec, "mp4a");
    let xml = fs::read_to_string(out.with_extension("xml")).unwrap();
    assert!(xml.contains("<displayformat>DF</displayformat>"));
    assert!(xml.contains("<frame>10</frame>"));

    // 3. The marker export controls travel the same `--convert` CLI surface:
    //    an EDL re-laid out on a nominal 25 fps clock, and a CSV streamed
    //    with a semicolon delimiter.
    let edl_out = d.0.join("cli_edl.mp4");
    let r_edl = d.cli(&[
        "--convert",
        src.to_str().unwrap(),
        edl_out.to_str().unwrap(),
        "--profile",
        "share",
        "--sidecars",
        "true",
        "--export-format",
        "edl",
        "--export-frame-rate",
        "25",
    ]);
    assert_eq!(r_edl["marker_export"]["format"], "edl", "{r_edl}");
    assert_eq!(r_edl["marker_export"]["frame_rate"], json!([25, 1]), "{r_edl}");
    assert_eq!(r_edl["marker_export"]["drop_frame"], false, "{r_edl}");
    let edl = fs::read_to_string(edl_out.with_extension("edl")).unwrap();
    // The sidecar names the media it travels with, which for a conversion is
    // the converted movie.
    assert!(
        edl.starts_with("TITLE: cli_edl\nFCM: NON-DROP FRAME\n\n"),
        "{edl}"
    );
    assert!(edl.contains("* FROM CLIP NAME: Opening\n"), "{edl}");
    assert!(edl.contains("* MARKER: Opening @ 00:00:00:00 yellow\n"), "{edl}");
    // The embedded chapter tiles to the end of the 9-frame media, which
    // measures 7.5 frames on the 25 fps grid and rounds to 8.
    assert!(
        edl.contains("01:00:00:00 01:00:00:08 00:00:00:00 00:00:00:08"),
        "{edl}"
    );

    let csv_out = d.0.join("cli_csv.mp4");
    let r_csv = d.cli(&[
        "--convert",
        src.to_str().unwrap(),
        csv_out.to_str().unwrap(),
        "--profile",
        "share",
        "--sidecars",
        "true",
        "--export-format",
        "csv",
        "--csv-delimiter",
        "semicolon",
    ]);
    assert_eq!(r_csv["marker_export"]["format"], "csv", "{r_csv}");
    assert_eq!(r_csv["marker_export"]["frame_rate"], json!([30000, 1001]), "{r_csv}");
    assert_eq!(r_csv["marker_export"]["drop_frame"], true, "{r_csv}");
    let csv = fs::read_to_string(csv_out.with_extension("csv")).unwrap();
    assert!(
        csv.starts_with("kind;label;start_frame;end_frame;start_timecode;end_timecode;start_ms;end_ms\n"),
        "{csv}"
    );
    assert!(csv.contains("chapter;Opening;0;;\"00:00:00;00\";;0;\n"), "{csv}");
}

#[test]
fn conversion_profiles_batch_parallelizes_with_runtime_settings_and_yolo() {
    let d = Scratch::new("batch-parallel");
    let incoming = d.0.join("incoming");
    fs::create_dir(&incoming).unwrap();
    for i in 0..6 {
        write_test_wav(
            &incoming.join(format!("clip_{i:02}.wav")),
            48_000,
            2,
            300.0 + i as f64 * 40.0,
            450.0 + i as f64 * 30.0,
            9_600,
        );
    }

    // 1. Standard mode default scales proportionally with usable CPU cores.
    d.cli(&["--settings-set", "memory_budget.mode=standard"]);
    d.cli(&["--settings-set", "compute.parallel_encodes=0"]);
    let expected_std = disc_library::memory_budget::auto_parallel_encodes(
        disc_library::memory_budget::ResourceMode::Standard,
        disc_library::memory_budget::host_cpu_cores(),
    )
    .min(6) as u64;
    let out_std = d.0.join("out-std");
    let r_std = d.action(json!({
        "action": "apply",
        "profile": "edit",
        "source": incoming,
        "output": out_std,
        "overrides": {"sidecars": false}
    }));
    assert_eq!(
        (
            r_std["converted"].as_u64(),
            r_std["failed"].as_u64(),
            r_std["workers"].as_u64()
        ),
        (Some(6), Some(0), Some(expected_std)),
        "{r_std}"
    );
    // Deterministic output order matches sorted inputs.
    let names: Vec<String> = r_std["outputs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|o| {
            Path::new(o["media"].as_str().unwrap())
                .file_name()
                .unwrap()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    assert_eq!(
        names,
        vec![
            "clip_00.mov",
            "clip_01.mov",
            "clip_02.mov",
            "clip_03.mov",
            "clip_04.mov",
            "clip_05.mov"
        ]
    );

    // 2. Runtime setting compute.parallel_encodes=4 scales batch workers to 4.
    d.cli(&["--settings-set", "compute.parallel_encodes=4"]);
    let out_rt = d.0.join("out-rt");
    let r_rt = d.action(json!({
        "action": "apply",
        "profile": "edit",
        "source": incoming,
        "output": out_rt,
        "overrides": {"sidecars": false}
    }));
    assert_eq!(
        (
            r_rt["converted"].as_u64(),
            r_rt["failed"].as_u64(),
            r_rt["workers"].as_u64()
        ),
        (Some(6), Some(0), Some(4)),
        "{r_rt}"
    );

    // 3. YOLO mode lifts default batch concurrency to available CPU cores (up to item count).
    d.cli(&["--settings-set", "compute.parallel_encodes=0"]);
    d.cli(&["--settings-set", "memory_budget.mode=yolo"]);
    let expected_yolo = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(6) as u64;
    let out_yolo = d.0.join("out-yolo");
    let r_yolo = d.action(json!({
        "action": "apply",
        "profile": "edit",
        "source": incoming,
        "output": out_yolo,
        "overrides": {"sidecars": false}
    }));
    assert_eq!(
        (
            r_yolo["converted"].as_u64(),
            r_yolo["failed"].as_u64(),
            r_yolo["workers"].as_u64()
        ),
        (Some(6), Some(0), Some(expected_yolo)),
        "{r_yolo}"
    );

    // 4. Explicit per-request `workers` override is honored directly.
    let out_explicit = d.0.join("out-explicit");
    let r_exp = d.action(json!({
        "action": "apply",
        "profile": "edit",
        "source": incoming,
        "output": out_explicit,
        "workers": 3,
        "overrides": {"sidecars": false}
    }));
    assert_eq!(
        (
            r_exp["converted"].as_u64(),
            r_exp["failed"].as_u64(),
            r_exp["workers"].as_u64()
        ),
        (Some(6), Some(0), Some(3)),
        "{r_exp}"
    );
}

#[test]
fn conversion_profiles_matroska_preserves_more_than_255_chapters() {
    let d = Scratch::new("mkv-chapters-uncapped");
    let src = d.0.join("long.wav");
    // 12 seconds of real stereo PCM -> 300 distinct chapter timestamps at 10 Hz / 30 fps.
    write_test_wav(&src, 48_000, 2, 440.0, 550.0, 48_000 * 12);

    let markers: Vec<Value> = (0..300u64)
        .map(|i| {
            json!({
                "kind": "chapter",
                "frame": i,
                "label": format!("Chapter {}", i + 1)
            })
        })
        .collect();

    let mkv_out = d.0.join("chapters_300.mkv");
    let r = d.action(json!({
        "action": "apply",
        "profile": "archive",
        "source": src,
        "output": mkv_out,
        "markers": markers,
        "overrides": {"sidecars": false}
    }));
    assert_eq!(r["media_kind"], "audio", "{r}");

    let mkv = disc_library::media_pipeline::mkv::read_mkv_media(&mkv_out).unwrap();
    assert_eq!(
        mkv.chapters.len(),
        300,
        "Matroska must preserve all 300 chapters without truncating at 255"
    );
    assert_eq!(mkv.chapters[0].label, "Chapter 1");
    assert_eq!(mkv.chapters[254].label, "Chapter 255");
    assert_eq!(mkv.chapters[255].label, "Chapter 256");
    assert_eq!(mkv.chapters[299].label, "Chapter 300");
}

#[test]
fn conversion_profiles_handles_case_insensitive_and_unicode_batch_collisions() {
    let d = Scratch::new("case-collisions");
    let incoming = d.0.join("incoming");
    fs::create_dir(&incoming).unwrap();

    // Mixed ASCII and Unicode case collisions across distinct source extensions:
    // `Clip.mp4`, `CLIP.mkv`, `clip.wav`, `Éclair.wav`, `éclair.flac`
    movie(&incoming.join("Clip.mp4"));
    d.action(json!({
        "action": "apply",
        "profile": "archive",
        "source": incoming.join("Clip.mp4"),
        "output": incoming.join("CLIP.mkv")
    }));
    write_test_wav(&incoming.join("clip.wav"), 48_000, 2, 440.0, 660.0, 9_600);
    write_test_wav(&incoming.join("Éclair.wav"), 48_000, 2, 330.0, 550.0, 9_600);
    write_test_flac(&incoming.join("éclair.flac"), 48_000, 9_600, 520.0, 780.0);

    let dst = d.0.join("edits");
    let r = d.action(json!({
        "action": "apply",
        "profile": "edit",
        "source": incoming,
        "output": dst,
        "overrides": {"sidecars": false}
    }));
    assert_eq!(
        (r["converted"].as_u64(), r["failed"].as_u64()),
        (Some(5), Some(0)),
        "all case-colliding ASCII and Unicode inputs must convert without overwriting: {r}"
    );
    let outs: Vec<String> = r["outputs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|o| {
            Path::new(o["media"].as_str().unwrap())
                .file_name()
                .unwrap()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    let unique_folded: std::collections::HashSet<String> =
        outs.iter().map(|s| s.to_lowercase()).collect();
    assert_eq!(
        unique_folded.len(),
        5,
        "every batch output must have a unique case-folded filename: {outs:?}"
    );
    for o in r["outputs"].as_array().unwrap() {
        let p = Path::new(o["media"].as_str().unwrap());
        assert!(p.is_file(), "missing output {}", p.display());
        assert!(!mp4::read_tracks(p).unwrap().is_empty());
    }

    // Existing file with different casing in output directory must not be overwritten.
    let single_src = d.0.join("solo.wav");
    write_test_wav(&single_src, 48_000, 2, 440.0, 440.0, 4_800);
    let existing_upper = dst.join("SOLO.mov");
    let sentinel = b"existing-precious-file";
    fs::write(&existing_upper, sentinel).unwrap();
    let collide_cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", &d.0)
        .args([
            "--conversion-profiles",
            &json!({
                "action": "apply",
                "profile": "edit",
                "source": single_src,
                "output": dst.join("solo.mov"),
                "overrides": {"sidecars": false}
            })
            .to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        !collide_cmd.status.success(),
        "case-insensitive collision with existing output must be refused"
    );
    assert_eq!(fs::read(&existing_upper).unwrap(), sentinel);
}

#[test]
fn conversion_profiles_xml_timebase_preserves_exact_rational_rates_on_real_material() {
    let d = Scratch::new("rational-xml-timebase");
    let src = d.0.join("source.mp4");
    movie(&src);

    // 1. Convert real video at rational cfr [25, 2] (12.5 fps) with start_frame and range marker.
    let half_rate_mov = d.0.join("half_rate.mov");
    let r = d.action(json!({
        "action": "apply",
        "profile": "edit",
        "source": src,
        "output": half_rate_mov,
        "start_frame": 5,
        "markers": [
            {"kind": "cut", "frame": 1, "end_frame": 3, "label": "Exact Half-Rate"}
        ],
        "overrides": {
            "cfr": [25, 2],
            "sidecars": true,
            "detect_scenes": false
        }
    }));
    assert_eq!(r["rate"], json!([25, 2]), "{r}");
    assert_eq!(r["frames"], 4, "{r}");

    // Verify the actual encoded MOV track carries exact 25/2 cadence (timescale 25, delta 2).
    let tracks = mp4::read_tracks(&half_rate_mov).unwrap();
    assert_eq!(
        (tracks[0].timescale, tracks[0].sample_delta, tracks[0].sizes.len()),
        (25, 2, 4)
    );

    // Verify standard XML interchange preserves exact 12.5 fps timing via timebase=25, ntsc=FALSE, 2 edit units/frame
    // instead of silently rounding to 13 fps.
    let xml = fs::read_to_string(half_rate_mov.with_extension("xml")).unwrap();
    assert!(
        xml.contains("<rate><timebase>25</timebase><ntsc>FALSE</ntsc></rate>"),
        "expected exact timebase 25 for 25/2 fps, got: {xml}"
    );
    assert!(
        !xml.contains("<timebase>13</timebase>"),
        "must not silently round 25/2 fps to 13 fps: {xml}"
    );
    assert!(xml.contains("<duration>8</duration>"), "{xml}");
    assert!(xml.contains("<start>0</start><end>8</end><in>0</in><out>8</out>"), "{xml}");
    assert!(xml.contains("<frame>10</frame>"), "{xml}");
    assert!(xml.contains("<string>00:00:00:10</string>"), "{xml}");
    assert!(
        xml.contains("<marker><name>Exact Half-Rate</name><comment>Cut</comment><in>2</in><out>6</out></marker>"),
        "{xml}"
    );

    let manifest: Value =
        serde_json::from_slice(&fs::read(half_rate_mov.with_extension("ingest.json")).unwrap())
            .unwrap();
    assert_eq!(manifest["rate"], json!([25, 2]));
    assert_eq!(manifest["timebase"], 25);
    assert_eq!(manifest["ntsc"], false);
    assert_eq!(manifest["edit_units_per_frame"], 2);
    assert_eq!(manifest["duration_frames"], 4);
    assert_eq!(manifest["duration_edit_units"], 8);
    assert_eq!(manifest["start_frame"], 5);
    assert_eq!(manifest["start_edit_unit"], 10);
    assert_eq!(manifest["start_timecode"], "00:00:00:10");
    let cut_marker = manifest["markers"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["label"] == "Exact Half-Rate")
        .expect("cut marker present");
    assert_eq!(cut_marker["frame"], 1);
    assert_eq!(cut_marker["end_frame"], 3);
    assert_eq!(cut_marker["edit_unit_in"], 2);
    assert_eq!(cut_marker["edit_unit_out"], 6);
    assert_eq!(cut_marker["timecode"], "00:00:00:12");

    // 2. Sidecar-only export reading back the real 25/2 MOV infers (25, 2) and preserves exact XML timing.
    let reexport_xml = d.0.join("half_rate_reexport.xml");
    let r_exp = d.action(json!({
        "action": "export",
        "source": half_rate_mov,
        "output": reexport_xml,
        "markers": [{"kind": "chapter", "frame": 2, "label": "Midpoint"}]
    }));
    assert_eq!(r_exp["rate"], json!([25, 2]), "{r_exp}");
    let exp_xml = fs::read_to_string(&reexport_xml).unwrap();
    assert!(exp_xml.contains("<rate><timebase>25</timebase><ntsc>FALSE</ntsc></rate>"), "{exp_xml}");
    assert!(exp_xml.contains("<duration>8</duration>"), "{exp_xml}");
    assert!(exp_xml.contains("<name>Midpoint</name><comment>&lt;CHAPTER&gt;</comment><in>4</in>"), "{exp_xml}");

    // 3. Exact NTSC pull-down cadences preserve 1 edit unit/frame, including 59.94/119.88 DF
    //    and reduced NTSC fractions such as 7000/1001 (= 1000/143).
    for (tag, rate, expected_tb, expected_df) in [
        ("ntsc_5994", [60000u32, 1001u32], 60u32, "DF"),
        ("ntsc_11988", [120000, 1001], 120, "DF"),
        ("ntsc_7000", [7000, 1001], 7, "NDF"),
    ] {
        let out_mov = d.0.join(format!("{tag}.mov"));
        d.action(json!({
            "action": "apply",
            "profile": "edit",
            "source": src,
            "output": out_mov,
            "overrides": {"cfr": rate, "sidecars": true, "detect_scenes": false}
        }));
        let x = fs::read_to_string(out_mov.with_extension("xml")).unwrap();
        assert!(
            x.contains(&format!("<rate><timebase>{expected_tb}</timebase><ntsc>TRUE</ntsc></rate>")),
            "{tag}: {x}"
        );
        assert!(
            x.contains(&format!("<displayformat>{expected_df}</displayformat>")),
            "{tag}: {x}"
        );
        let m: Value = serde_json::from_slice(&fs::read(out_mov.with_extension("ingest.json")).unwrap()).unwrap();
        assert_eq!(m["edit_units_per_frame"], 1, "{tag}: {m}");
        assert_eq!(m["ntsc"], true, "{tag}: {m}");
    }

    // 4. Overflowing the 32-bit XML edit-unit range under a scaled rational rate is refused cleanly.
    let overflow_mov = d.0.join("overflow.mov");
    let overflow_cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", &d.0)
        .args([
            "--conversion-profiles",
            &json!({
                "action": "apply",
                "profile": "edit",
                "source": src,
                "output": overflow_mov,
                "start_frame": 2_500_000_000u64,
                "overrides": {"cfr": [25, 2], "sidecars": true, "detect_scenes": false}
            })
            .to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        !overflow_cmd.status.success(),
        "scaled start_frame exceeding u32::MAX XML edit units must be rejected"
    );
    assert!(!overflow_mov.exists());
    assert!(!overflow_mov.with_extension("xml").exists());
}

/// The markers a CSV, EDL and JSON export share: the movie's embedded
/// "Opening" chapter plus one explicit marker of every kind, carrying a
/// comma, a quote, Unicode text and a range.
fn export_markers() -> Value {
    json!([
        {"kind": "chapter", "frame": 1, "label": "Act, \"One\""},
        {"kind": "scene", "frame": 4, "end_frame": 6, "label": "héllo"},
        {"kind": "cut", "frame": 7, "label": "ad"}
    ])
}

#[test]
fn conversion_profiles_csv_export_streams_every_marker_verbatim() {
    let d = Scratch::new("csv-export");
    let src = d.0.join("movie.mp4");
    movie(&src);
    let out = d.0.join("export.csv");
    let r = d.action(json!({
        "action": "export",
        "source": src,
        "output": out,
        "export_format": "csv",
        "csv_delimiter": "semicolon",
        "overrides": {"detect_scenes": false},
        "markers": export_markers()
    }));
    assert_eq!(r["media"], json!(src), "{r}");
    assert_eq!(r["frames"], 9, "{r}");
    assert_eq!(r["marker_count"], 4, "{r}");
    assert_eq!(r["marker_export"]["format"], "csv", "{r}");
    assert_eq!(r["marker_export"]["file"], json!(out), "{r}");
    assert_eq!(r["marker_export"]["markers"], 4, "{r}");
    assert_eq!(r["marker_export"]["frame_rate"], json!([30000, 1001]), "{r}");
    assert_eq!(r["marker_export"]["drop_frame"], true, "{r}");
    // The export publishes the sidecar alone: no converted movie beside it.
    assert!(out.exists());
    assert!(!out.with_extension("mp4").exists());
    let csv = fs::read_to_string(&out).unwrap();
    assert!(csv.ends_with('\n'));
    let lines: Vec<&str> = csv.lines().collect();
    assert_eq!(lines.len(), 5, "{csv}");
    assert_eq!(
        lines[0],
        "kind;label;start_frame;end_frame;start_timecode;end_timecode;start_ms;end_ms"
    );
    // Absolute frames on the 30000/1001 drop-frame clock. The semicolon
    // delimiter quotes every timecode, and the label's own quotes are doubled.
    assert_eq!(lines[1], "chapter;Opening;0;;\"00:00:00;00\";;0;");
    assert_eq!(lines[2], "chapter;\"Act, \"\"One\"\"\";1;;\"00:00:00;01\";;33;");
    assert_eq!(lines[3], "scene;héllo;4;6;\"00:00:00;04\";\"00:00:00;06\";133;200");
    assert_eq!(lines[4], "cut;ad;7;;\"00:00:00;07\";;234;");
}

#[test]
fn conversion_profiles_edl_export_writes_chapter_events_and_marker_lines() {
    let d = Scratch::new("edl-export");
    let src = d.0.join("movie.mp4");
    movie(&src);
    let out = d.0.join("export.edl");
    let r = d.action(json!({
        "action": "export",
        "source": src,
        "output": out,
        "export_format": "edl",
        "overrides": {"detect_scenes": false},
        "markers": export_markers()
    }));
    assert_eq!(r["media"], json!(src), "{r}");
    assert_eq!(r["marker_count"], 4, "{r}");
    assert_eq!(r["marker_export"]["format"], "edl", "{r}");
    assert_eq!(r["marker_export"]["file"], json!(out), "{r}");
    assert_eq!(r["marker_export"]["markers"], 4, "{r}");
    // The conversion clock is 29.97, which defaults to drop-frame EDL timecode.
    assert_eq!(r["marker_export"]["frame_rate"], json!([30000, 1001]), "{r}");
    assert_eq!(r["marker_export"]["drop_frame"], true, "{r}");
    let edl = fs::read_to_string(&out).unwrap();
    assert!(edl.starts_with("TITLE: movie\nFCM: DROP FRAME\n\n"), "{edl}");
    // The bare chapters tile: Opening covers frame 0, the next chapter cuts
    // from frame 1 to the end of the 9-frame media. The source reads from
    // the hour; the record runs on from zero.
    assert!(edl.contains("01:00:00;00 01:00:00;01 00:00:00;00 00:00:00;01"), "{edl}");
    assert!(edl.contains("01:00:00;01 01:00:00;09 00:00:00;01 00:00:00;09"), "{edl}");
    assert!(edl.contains("* FROM CLIP NAME: Opening\n"), "{edl}");
    assert!(edl.contains("* FROM CLIP NAME: Act, \"One\"\n"), "{edl}");
    assert_eq!(edl.matches("V     C").count(), 2, "{edl}");
    // Every marker travels as a marker line: raw label, kind colour, exact
    // seconds span for the range.
    assert!(edl.contains("* MARKER: Opening @ 00:00:00;00 yellow\n"), "{edl}");
    assert!(edl.contains("* MARKER: Act, \"One\" @ 00:00:00;01 yellow\n"), "{edl}");
    assert!(
        edl.contains("* MARKER: héllo @ 00:00:00;04 blue 1001/7500..1001/5000\n"),
        "{edl}"
    );
    assert!(edl.contains("* MARKER: ad @ 00:00:00;07 red\n"), "{edl}");
}

#[test]
fn conversion_profiles_edl_export_frame_rate_relays_on_its_own_clock() {
    let d = Scratch::new("edl-rate");
    let src = d.0.join("movie.mp4");
    movie(&src);
    let out = d.0.join("export.edl");
    let r = d.action(json!({
        "action": "export",
        "source": src,
        "output": out,
        "export_format": "edl",
        "export_frame_rate": [25, 1],
        "overrides": {"detect_scenes": false},
        "markers": [
            {"kind": "chapter", "frame": 1, "label": "Act"},
            {"kind": "scene", "frame": 4, "end_frame": 6, "label": "héllo"}
        ]
    }));
    assert_eq!(r["marker_export"]["format"], "edl", "{r}");
    assert_eq!(r["marker_export"]["frame_rate"], json!([25, 1]), "{r}");
    assert_eq!(r["marker_export"]["drop_frame"], false, "{r}");
    let edl = fs::read_to_string(&out).unwrap();
    assert!(edl.starts_with("TITLE: movie\nFCM: NON-DROP FRAME\n\n"), "{edl}");
    // Opening (frame 0) tiles to Act (frame 1), which is 1001/30000 s of
    // 25 fps material: one frame. Act tiles to the media end: 9009/30000 s
    // measures 7.5 frames on the 25 fps grid and rounds to 8.
    assert!(edl.contains("01:00:00:00 01:00:00:01 00:00:00:00 00:00:00:01"), "{edl}");
    assert!(edl.contains("01:00:00:01 01:00:00:08 00:00:00:01 00:00:00:08"), "{edl}");
    // Marker positions are exact seconds re-laid out on the 25 fps grid.
    assert!(edl.contains("* MARKER: Opening @ 00:00:00:00 yellow\n"), "{edl}");
    assert!(edl.contains("* MARKER: Act @ 00:00:00:01 yellow\n"), "{edl}");
    assert!(
        edl.contains("* MARKER: héllo @ 00:00:00:03 blue 1001/7500..1001/5000\n"),
        "{edl}"
    );
}

#[test]
fn conversion_profiles_json_export_publishes_the_manifest_alone() {
    let d = Scratch::new("json-export");
    let src = d.0.join("movie.mp4");
    movie(&src);
    let out = d.0.join("export");
    let r = d.action(json!({
        "action": "export",
        "source": src,
        "output": out,
        "export_format": "json",
        "overrides": {"detect_scenes": false},
        "markers": export_markers()
    }));
    let manifest_path = d.0.join("export.ingest.json");
    assert_eq!(r["manifest"], json!(manifest_path), "{r}");
    assert!(r["xml"].is_null(), "{r}");
    assert!(!d.0.join("export.xml").exists());
    let manifest: Value =
        serde_json::from_slice(&fs::read(&manifest_path).unwrap()).unwrap();
    assert_eq!(manifest["rate"], json!([30000, 1001]), "{manifest}");
    assert_eq!(manifest["ntsc"], true, "{manifest}");
    assert_eq!(manifest["display_format"], "DF", "{manifest}");
    assert_eq!(manifest["duration_frames"], 9, "{manifest}");
    let markers = manifest["markers"].as_array().unwrap();
    assert_eq!(markers.len(), 4, "{manifest}");
    let opening = markers
        .iter()
        .find(|m| m["label"] == "Opening")
        .expect("embedded chapter");
    assert_eq!(opening["kind"], "chapter");
    assert_eq!(opening["frame"], 0);
    assert_eq!(opening["timecode"], "00:00:00;00");
    let hello = markers
        .iter()
        .find(|m| m["label"] == "héllo")
        .expect("scene marker");
    assert_eq!(hello["kind"], "scene");
    assert_eq!(hello["frame"], 4);
    assert_eq!(hello["end_frame"], 6);
    assert_eq!(hello["timecode"], "00:00:00;04");
}

#[test]
fn conversion_profiles_folder_export_publishes_one_sidecar_per_movie() {
    let d = Scratch::new("folder-export");
    let incoming = d.0.join("incoming");
    fs::create_dir(&incoming).unwrap();
    movie(&incoming.join("alpha.mp4"));
    movie(&incoming.join("beta.mp4"));
    let sidecars = d.0.join("sidecars");
    let r = d.action(json!({
        "action": "export",
        "source": incoming,
        "output": sidecars,
        "export_format": "edl",
        "workers": 2,
        "overrides": {"detect_scenes": false}
    }));
    assert_eq!(r["exported"], 2, "{r}");
    assert_eq!(r["failed"], 0, "{r}");
    // The explicit worker count is honored for the export batch.
    assert_eq!(r["workers"], 2, "{r}");
    let outputs = r["outputs"].as_array().unwrap();
    assert_eq!(outputs.len(), 2, "{r}");
    for output in outputs {
        assert_eq!(output["marker_export"]["format"], "edl", "{output}");
        assert_eq!(output["marker_export"]["markers"], 1, "{output}");
    }
    for (name, title) in [("alpha", "alpha"), ("beta", "beta")] {
        let edl = fs::read_to_string(sidecars.join(format!("{name}.edl"))).unwrap();
        assert!(
            edl.starts_with(&format!("TITLE: {title}\nFCM: DROP FRAME\n\n")),
            "{edl}"
        );
        assert!(edl.contains("* MARKER: Opening @ 00:00:00;00 yellow\n"), "{edl}");
        // The embedded chapter tiles across the 9-frame media.
        assert!(
            edl.contains("01:00:00;00 01:00:00;09 00:00:00;00 00:00:00;09"),
            "{edl}"
        );
    }
}

#[test]
fn conversion_profiles_folder_json_export_publishes_one_manifest_per_movie() {
    let d = Scratch::new("folder-json-export");
    let incoming = d.0.join("incoming");
    fs::create_dir(&incoming).unwrap();
    movie(&incoming.join("alpha.mp4"));
    movie(&incoming.join("beta.mp4"));
    let sidecars = d.0.join("sidecars");
    let r = d.action(json!({
        "action": "export",
        "source": incoming,
        "output": sidecars,
        "export_format": "json",
        "overrides": {"detect_scenes": false}
    }));
    assert_eq!(r["exported"], 2, "{r}");
    assert_eq!(r["failed"], 0, "{r}");
    // The manifest keeps the long-standing `.ingest.json` name, once.
    for name in ["alpha", "beta"] {
        let manifest_path = sidecars.join(format!("{name}.ingest.json"));
        let manifest: Value =
            serde_json::from_slice(&fs::read(&manifest_path).unwrap()).unwrap();
        assert_eq!(manifest["duration_frames"], 9, "{manifest}");
        assert_eq!(manifest["markers"].as_array().unwrap().len(), 1, "{manifest}");
        assert!(
            !sidecars.join(format!("{name}.ingest.ingest.json")).exists(),
            "the manifest name is doubled"
        );
        assert!(!sidecars.join(format!("{name}.xml")).exists());
    }
}

#[test]
fn conversion_profiles_export_controls_validate_before_any_media_work() {
    let d = Scratch::new("export-validation");
    let run = |req: Value| {
        let out = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", &d.0)
            .args(["--conversion-profiles", &req.to_string()])
            .output()
            .unwrap();
        assert!(!out.status.success(), "{req}");
        String::from_utf8_lossy(&out.stderr).to_ascii_lowercase()
    };
    assert!(run(json!({"action": "export", "export_format": "yaml"}))
        .contains("use xml, json, csv or edl"));
    assert!(run(json!({"action": "export", "csv_delimiter": "||"}))
        .contains("comma, semicolon, tab or pipe"));
    assert!(run(json!({"action": "list", "export_format": "csv"}))
        .contains("unexpected conversion fields"));
    // A rate without a nominal clock is refused by the name of its control.
    let src = d.0.join("movie.mp4");
    movie(&src);
    let error = run(json!({
        "action": "export",
        "source": src,
        "output": d.0.join("export.edl"),
        "export_format": "edl",
        "export_frame_rate": [25, 2],
        "overrides": {"detect_scenes": false}
    }));
    assert!(error.contains("carries no clock"), "{error}");
    assert!(error.contains("export_frame_rate"), "{error}");
}

/// A served bridge that keeps a child process from outliving the test.
struct Serve(Child);
impl Drop for Serve {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// Post one JSON-RPC call to the served MCP endpoint and read the reply.
fn served_rpc(port: u16, key: &str, method: &str, params: Value) -> Value {
    let body = json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).to_string();
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("the served bridge accepts");
    stream
        .set_read_timeout(Some(Duration::from_secs(60)))
        .expect("the read timeout sets");
    write!(
        stream,
        "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .expect("the request writes");
    let mut response = String::new();
    stream.read_to_string(&mut response).expect("the reply reads");
    let (_, payload) = response
        .split_once("\r\n\r\n")
        .unwrap_or_else(|| panic!("bad served reply: {response}"));
    serde_json::from_str(payload)
        .unwrap_or_else(|e| panic!("bad served JSON: {e} (raw={payload:?})"))
}

/// The served bridge carries the marker export controls in its tool schema,
/// and a served export publishes the sidecar the request asked for.
#[test]
fn conversion_profiles_served_bridge_publishes_the_marker_export_controls() {
    let scratch = Scratch::new("served-export");
    let data = scratch.0.join("data");
    fs::create_dir_all(&data).unwrap();
    // The tenth settings row switches the MCP endpoint on.
    let mut rows = [""; 16];
    rows[9] = "true";
    fs::write(data.join("settings"), rows.join("\n")).unwrap();

    let port = TcpListener::bind("127.0.0.1:0")
        .expect("a free port is found")
        .local_addr()
        .expect("the port reads")
        .port();
    let mut child = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .args(["--serve", &port.to_string()])
        .env("DISC_LIBRARY_DATA", &data)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("the bridge starts");
    let stdout = child.stdout.take().expect("stdout");
    // The guard keeps the bridge alive until the test ends.
    let _serve = Serve(child);
    // The banner line means the listener is up.
    {
        let mut reader = BufReader::new(stdout);
        let mut line = String::new();
        reader.read_line(&mut line).expect("the banner reads");
        assert!(
            line.trim().starts_with("http://127.0.0.1:"),
            "unexpected serve banner: {line:?}"
        );
    }
    let key = fs::read_to_string(data.join("server.key")).expect("server.key writes");
    let key = key.trim().to_owned();

    // The served tool schema names every marker export control.
    let listed = served_rpc(port, &key, "tools/list", json!({}));
    let tools = listed["result"]["tools"]
        .as_array()
        .expect("tools/list returns tools");
    let tool = tools
        .iter()
        .find(|tool| tool["name"] == "conversion_profiles")
        .expect("the bridge advertises conversion_profiles");
    let properties = &tool["inputSchema"]["properties"];
    for control in ["export_format", "csv_delimiter", "export_frame_rate"] {
        assert!(
            properties.get(control).is_some(),
            "the served schema is missing {control}: {tool}"
        );
    }

    // A served export publishes the sidecar the request asked for.
    let movie_path = scratch.0.join("movie.mp4");
    movie(&movie_path);
    let sidecar = scratch.0.join("sidecars.csv");
    let called = served_rpc(
        port,
        &key,
        "tools/call",
        json!({
            "name": "conversion_profiles",
            "arguments": {
                "action": "export",
                "source": movie_path,
                "output": sidecar,
                "export_format": "csv",
                "csv_delimiter": "comma",
                "overrides": {"detect_scenes": false}
            }
        }),
    );
    assert_eq!(called["result"]["isError"], false, "{called}");
    let text = fs::read_to_string(&sidecar).expect("the served export writes the sidecar");
    assert!(text.starts_with("kind,label,start_frame,end_frame,"), "{text}");
    assert!(text.contains("chapter,Opening,"), "{text}");
    // Verify the served tool description uses neutral standard terminology.
    let desc = tool["description"].as_str().unwrap_or("");
    assert!(desc.contains("standard XML"), "{desc}");
    let format_desc = properties["export_format"]["description"].as_str().unwrap_or("");
    assert!(format_desc.contains("standard XML"), "{format_desc}");
}

#[test]
fn conversion_profiles_edl_honors_drop_frame_false_and_non_xml_allows_64bit_start_frame() {
    let d = Scratch::new("audit-regressions-clock-range");
    let src = d.0.join("movie.mp4");
    movie(&src);

    // 1. EDL export honors overrides.drop_frame = false on a 30000/1001 source.
    let ndf_edl = d.0.join("ndf.edl");
    let r_ndf = d.action(json!({
        "action": "export",
        "source": src,
        "output": ndf_edl,
        "export_format": "edl",
        "overrides": {"drop_frame": false, "detect_scenes": false},
        "markers": export_markers()
    }));
    assert_eq!(r_ndf["marker_export"]["format"], "edl", "{r_ndf}");
    assert_eq!(r_ndf["marker_export"]["frame_rate"], json!([30000, 1001]), "{r_ndf}");
    assert_eq!(r_ndf["marker_export"]["drop_frame"], false, "{r_ndf}");
    let edl_text = fs::read_to_string(&ndf_edl).unwrap();
    assert!(edl_text.starts_with("TITLE: movie\nFCM: NON-DROP FRAME\n\n"), "{edl_text}");
    assert!(
        edl_text.contains("01:00:00:00 01:00:00:01 00:00:00:00 00:00:00:01"),
        "{edl_text}"
    );
    assert!(edl_text.contains("* MARKER: Opening @ 00:00:00:00 yellow\n"), "{edl_text}");
    assert!(!edl_text.contains(';'), "non-drop EDL must not use drop-frame semicolons: {edl_text}");

    // 2. Non-XML formats (CSV, EDL, JSON) accept start_frame above u32::MAX (4_294_967_296).
    let high_start = u64::from(u32::MAX) + 1;
    let high_csv = d.0.join("high_start.csv");
    let r_csv = d.action(json!({
        "action": "export",
        "source": src,
        "output": high_csv,
        "start_frame": high_start,
        "export_format": "csv",
        "overrides": {"detect_scenes": false},
        "markers": [{"kind": "scene", "frame": 2, "end_frame": 5, "label": "HighStart"}]
    }));
    assert_eq!(r_csv["marker_export"]["format"], "csv", "{r_csv}");
    let csv_text = fs::read_to_string(&high_csv).unwrap();
    assert!(csv_text.contains("chapter,Opening,4294967296,,"), "{csv_text}");
    assert!(csv_text.contains("scene,HighStart,4294967298,4294967301,"), "{csv_text}");

    let high_edl = d.0.join("high_start.edl");
    let r_edl = d.action(json!({
        "action": "export",
        "source": src,
        "output": high_edl,
        "start_frame": high_start,
        "export_format": "edl",
        "overrides": {"drop_frame": false, "detect_scenes": false}
    }));
    assert_eq!(r_edl["marker_export"]["format"], "edl", "{r_edl}");
    assert_eq!(r_edl["marker_export"]["drop_frame"], false, "{r_edl}");
    let high_edl_text = fs::read_to_string(&high_edl).unwrap();
    assert!(high_edl_text.starts_with("TITLE: movie\nFCM: NON-DROP FRAME\n\n"), "{high_edl_text}");
    assert!(high_edl_text.contains("00:00:00:00 00:00:00:09"), "{high_edl_text}");

    let high_json_out = d.0.join("high_start");
    let r_json = d.action(json!({
        "action": "export",
        "source": src,
        "output": high_json_out,
        "start_frame": high_start,
        "export_format": "json",
        "overrides": {"detect_scenes": false}
    }));
    let high_manifest_path = d.0.join("high_start.ingest.json");
    assert_eq!(r_json["manifest"], json!(high_manifest_path), "{r_json}");
    let manifest: Value = serde_json::from_slice(&fs::read(&high_manifest_path).unwrap()).unwrap();
    assert_eq!(manifest["start_frame"], json!(high_start), "{manifest}");

    // Audio-only CSV export also accepts start_frame above u32::MAX.
    let wav = d.0.join("voice.wav");
    write_test_wav(&wav, 48_000, 2, 440.0, 440.0, 48_000);
    let wav_csv = d.0.join("voice_high.csv");
    let r_wav = d.action(json!({
        "action": "export",
        "source": wav,
        "output": wav_csv,
        "start_frame": high_start,
        "export_format": "csv",
        "markers": [{"kind": "chapter", "frame": 1, "label": "Verse"}]
    }));
    assert_eq!(r_wav["media_kind"], "audio", "{r_wav}");
    let wav_csv_text = fs::read_to_string(&wav_csv).unwrap();
    assert!(wav_csv_text.contains("chapter,Verse,4294967297,,"), "{wav_csv_text}");

    // XML export still refuses start_frame exceeding the xmeml v5 32-bit range.
    let high_xml = d.0.join("high_start_xml.xml");
    let xml_fail = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", &d.0)
        .args([
            "--conversion-profiles",
            &json!({
                "action": "export",
                "source": src,
                "output": high_xml,
                "start_frame": high_start,
                "export_format": "xml",
                "overrides": {"detect_scenes": false}
            })
            .to_string(),
        ])
        .output()
        .unwrap();
    assert!(!xml_fail.status.success());
    let xml_stderr = String::from_utf8_lossy(&xml_fail.stderr);
    assert!(
        xml_stderr.contains("Timeline exceeds XML frame range"),
        "{xml_stderr}"
    );
    assert!(!high_xml.exists());
}

#[test]
fn conversion_profiles_export_rejects_quote_delimiter_and_sidecars_false_with_scoped_isolation() {
    let d = Scratch::new("audit-regressions-delim-sidecars");
    let src = d.0.join("movie.mp4");
    movie(&src);

    // 1. Quote-character CSV delimiter is rejected before creating any file.
    let quote_csv = d.0.join("quote_delim.csv");
    let quote_out = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", &d.0)
        .args([
            "--conversion-profiles",
            &json!({
                "action": "export",
                "source": src,
                "output": quote_csv,
                "export_format": "csv",
                "csv_delimiter": "\"",
                "overrides": {"detect_scenes": false},
                "markers": [{"kind": "scene", "frame": 1, "label": "a\"b"}]
            })
            .to_string(),
        ])
        .output()
        .unwrap();
    assert!(!quote_out.status.success());
    assert!(
        String::from_utf8_lossy(&quote_out.stderr).contains("double quote"),
        "{}",
        String::from_utf8_lossy(&quote_out.stderr)
    );
    assert!(!quote_csv.exists());

    // 2. Explicit overrides.sidecars=false on export is rejected before creating any file.
    let no_sidecar_csv = d.0.join("no_sidecars.csv");
    let sidecar_out = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", &d.0)
        .args([
            "--conversion-profiles",
            &json!({
                "action": "export",
                "source": src,
                "output": no_sidecar_csv,
                "export_format": "csv",
                "overrides": {"sidecars": false, "detect_scenes": false}
            })
            .to_string(),
        ])
        .output()
        .unwrap();
    assert!(!sidecar_out.status.success());
    assert!(
        String::from_utf8_lossy(&sidecar_out.stderr).contains("sidecars=false"),
        "{}",
        String::from_utf8_lossy(&sidecar_out.stderr)
    );
    assert!(!no_sidecar_csv.exists());

    // 3. Scoped-failure isolation: subsequent list and valid CSV export succeed cleanly.
    let listed = d.action(json!({"action": "list"}));
    assert!(listed["goals"].is_array(), "{listed}");
    let ok_csv = d.0.join("valid.csv");
    let ok = d.action(json!({
        "action": "export",
        "source": src,
        "output": ok_csv,
        "export_format": "csv",
        "overrides": {"detect_scenes": false}
    }));
    assert_eq!(ok["marker_export"]["format"], "csv", "{ok}");
    assert!(ok_csv.exists());
}
