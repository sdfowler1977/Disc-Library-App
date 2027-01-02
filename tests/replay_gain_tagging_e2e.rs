//! Exercise only the shipped binary and in-process audio codecs.
#[path = "support/movie_rpc.rs"]
mod rpc;

use disc_library::{
    audio_codecs::{aiff, alac, flac, mpeg_audio, ogg, opus, PcmTrack},
    media_pipeline::{aac, mp4, types::MediaTags},
};
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const OP: &str = "replay_gain_tagging";
struct Work(PathBuf);
impl Work {
    fn new(label: &str) -> Self {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat/tmp")
            .join(format!("gain-{label}-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
    fn cli(&self, command: &str, request: &str) -> Output {
        Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .args([command, request])
            .env("DISC_LIBRARY_DATA", &self.0)
            .env_remove("DISC_LIBRARY_REPLAY_GAIN_TAGGING")
            .output()
            .unwrap()
    }
    fn run(&self, request: Value) -> Value {
        let out = self.cli("--replay-gain-tagging", &request.to_string());
        assert!(out.status.success(), "{request} {out:?}");
        serde_json::from_slice(&out.stdout).unwrap()
    }
    fn fails(&self, request: Value) {
        let out = self.cli("--replay-gain-tagging", &request.to_string());
        assert!(!out.status.success(), "{request} {out:?}");
        assert!(!out.stderr.is_empty() || !out.stdout.is_empty());
    }
}
impl Drop for Work {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn tone(level: f32, frames: usize) -> PcmTrack {
    let samples = (0..frames)
        .map(|n| ((std::f64::consts::TAU * n as f64 / 48.0).sin() * level as f64) as f32)
        .collect();
    let mut track = PcmTrack::new(48000, 1, samples);
    track.name = "Evening rehearsal".into();
    track
}

fn wave(level: f32) -> Vec<u8> {
    let mut bytes = b"RIFF\0\0\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0".to_vec();
    bytes.extend(48000u32.to_le_bytes());
    bytes.extend(144000u32.to_le_bytes());
    bytes.extend(b"\x03\0\x18\0JUNK\x03\0\0\0abc\0data");
    bytes.extend(144000u32.to_le_bytes());
    for s in tone(level, 48000).samples {
        bytes.extend_from_slice(&((s * 8388608.0) as i32).to_le_bytes()[..3]);
    }
    bytes.extend(b"LIST\x12\0\0\0INFOINAM\x06\0\0\0Title\0");
    let n = (bytes.len() - 8) as u32;
    bytes[4..8].copy_from_slice(&n.to_le_bytes());
    bytes
}

fn contains(bytes: &[u8], sequence: &[u8]) -> bool {
    bytes.windows(sequence.len()).any(|w| w == sequence)
}

fn near(value: &Value, expected: f64, error: f64) {
    assert!(
        (value.as_f64().unwrap() - expected).abs() <= error,
        "{value} vs {expected}"
    );
}

#[test]
fn album_across_wave_and_flac_preserves_samples_metadata_and_relative_levels() {
    let w = Work::new("album");
    let (a, b) = (w.path("quiet.wav"), w.path("loud.flac"));
    let (wave, flac) = (wave(0.125), flac::encode_flac(&tone(0.5, 96000)).unwrap());
    fs::write(&a, &wave).unwrap();
    fs::write(&b, &flac).unwrap();
    let out = w.path("album");
    let measurement = w.run(json!({"sources":[a,b],"workers":1}));
    assert_eq!(measurement["action"], "analyze");
    let result = w.run(json!({"action":"write","sources":[a,b],"output_directory":out,"workers":3,"resource_mode":"yolo"}));
    assert_eq!(result["album"], measurement["album"]);
    assert_eq!(result["workers"], 3);
    assert_eq!(result["analysis_threads"], 3);
    let rows = &result["tracks"];
    let quiet = &rows[0]["tags"];
    let loud = &rows[1]["tags"];
    near(&quiet["track_peak"], 0.125, 0.000001);
    near(&loud["track_peak"], 0.5, 0.000001);
    near(&quiet["album_peak"], 0.5, 0.000001);
    near(&quiet["track_gain_db"], 3.05, 0.08);
    near(&loud["track_gain_db"], -8.97, 0.08);
    assert_eq!(quiet["album_gain_db"], loud["album_gain_db"]);
    // The quiet section is below the album relative gate. Averaging
    // per-track dB readings or even all ungated energies would disagree.
    near(&quiet["album_gain_db"], -8.65, 0.18);
    assert_eq!(fs::read(&a).unwrap(), wave);
    assert_eq!(fs::read(&b).unwrap(), flac);
    let tagged = out.join("quiet.wav");
    let tagged_flac = out.join("loud.flac");
    let bytes = fs::read(&tagged).unwrap();
    assert_eq!(&bytes[8..wave.len()], &wave[8..]);
    assert!(contains(&bytes, b"id3 "));
    assert!(contains(&bytes, b"TXXX"));
    assert!(contains(&bytes, b"REPLAYGAIN_TRACK_GAIN\0+"));
    let compressed = fs::read(&tagged_flac).unwrap();
    assert!(contains(&compressed, b"REPLAYGAIN_ALBUM_PEAK=0.500000"));
    assert!(contains(&compressed, b"Evening rehearsal"));
    assert_eq!(
        flac::decode_flac(&compressed).unwrap(),
        flac::decode_flac(&flac).unwrap()
    );
    let read = w.run(json!({"action":"read","sources":[tagged,tagged_flac]}));
    assert_eq!(read["tracks"][0]["tags"], *quiet);
    assert_eq!(read["tracks"][1]["tags"], *loud);
    for (mode, expected) in [
        ("track", quiet["track_gain_db"].as_f64().unwrap()),
        ("album", quiet["album_gain_db"].as_f64().unwrap()),
        ("off", 0.0),
    ] {
        let play = w.run(
            json!({"action":"playback","playback_mode":mode,"hardware":false,"source":tagged}),
        );
        let p = &play["tracks"][0]["playback"];
        assert_eq!(p["used"], mode);
        assert_eq!(p["frames_written"], 48000);
        near(&p["applied_gain_db"], expected, 1e-10);
        near(
            &p["output_peak"],
            0.125 * 10f64.powf(expected / 20.0),
            1.0 / 32768.0,
        );
    }
    assert_eq!(fs::read(&tagged).unwrap(), bytes);
    let limited =
        w.run(json!({"action":"playback","source":tagged,"hardware":false,"preamp_db":30}));
    assert_eq!(limited["tracks"][0]["playback"]["clip_prevented"], true);
    near(&limited["tracks"][0]["playback"]["multiplier"], 8.0, 1e-9);
    w.run(json!({"action":"remove","sources":[tagged,tagged_flac],"in_place":true}));
    assert_eq!(fs::read(&tagged).unwrap(), wave);
    assert_eq!(fs::read(&tagged_flac).unwrap(), flac);
}

#[test]
fn mixed_rate_album_preserves_float_precision_and_reports_inter_sample_peaks() {
    let w = Work::new("precision");
    let source = w.path("wide.wav");
    let second = w.path("quiet.wav");
    let frames = 24_127u32;
    // Stereo, 96 kHz, 64-bit IEEE float. A quarter-rate tone halfway
    // between sample instants has a true peak above full scale.
    let mut bytes = b"RIFF\0\0\0\0WAVEfmt \x12\0\0\0\x03\0\x02\0".to_vec();
    bytes.extend(96_000u32.to_le_bytes());
    bytes.extend((96_000u32 * 16).to_le_bytes());
    bytes.extend(b"\x10\0\x40\0\0\0fact\x04\0\0\0");
    bytes.extend(frames.to_le_bytes());
    bytes.extend(b"data");
    bytes.extend((frames * 16).to_le_bytes());
    let peak = 0.750000003_f64;
    for i in 0..frames {
        let sample = if i % 4 < 2 { peak } else { -peak };
        bytes.extend(sample.to_le_bytes());
        bytes.extend((-sample).to_le_bytes());
    }
    let size = (bytes.len() - 8) as u32;
    bytes[4..8].copy_from_slice(&size.to_le_bytes());
    fs::write(&source, &bytes).unwrap();
    let quiet = wave(0.125);
    fs::write(&second, &quiet).unwrap();
    let simple = w.run(json!({"action":"write","source":source,"in_place":true,"workers":2}));
    near(&simple["tracks"][0]["tags"]["track_peak"], peak, 1e-12);
    let result = w.run(json!({"action":"write","sources":[source,second],
        "peak_mode":"true_peak","in_place":true,"workers":3}));
    let tracks = &result["tracks"];
    assert_eq!(tracks[0]["frames"], frames);
    assert_eq!(tracks[0]["channels"], 2);
    assert_eq!(tracks[0]["sample_rate"], 96000);
    assert_eq!(tracks[1]["sample_rate"], 48000);
    assert!(tracks[0]["tags"]["track_peak"].as_f64().unwrap() > 1.0);
    assert_eq!(
        tracks[0]["tags"]["track_peak"],
        tracks[1]["tags"]["album_peak"]
    );
    assert_eq!(
        tracks[0]["tags"]["album_gain_db"],
        tracks[1]["tags"]["album_gain_db"]
    );
    for (path, before) in [(&source, &bytes), (&second, &quiet)] {
        let tagged = fs::read(path).unwrap();
        assert_eq!(&tagged[8..before.len()], &before[8..]);
    }
    w.run(json!({"action":"remove","sources":[source,second],"in_place":true}));
    assert_eq!(fs::read(source).unwrap(), bytes);
    assert_eq!(fs::read(second).unwrap(), quiet);
}

#[test]
fn mpeg_aiff_and_vorbis_keep_their_encoded_audio_and_other_tags() {
    let w = Work::new("codecs");
    let t = tone(0.32, 24000);
    let mut mp3 = mpeg_audio::encode_mp3(&t, 128).unwrap();
    let mut v1 = [0u8; 128];
    v1[..8].copy_from_slice(b"TAGTitle");
    mp3.extend(v1);
    let cases = [
        ("start.mp3", mp3),
        ("song.mp2", mpeg_audio::encode_mp2(&t, 128).unwrap()),
        (
            "audio.aac",
            aac::encode_adts_aac(&t.samples, t.channels, t.sample_rate, 128).unwrap(),
        ),
        ("theme.aiff", aiff::encode_aiff(&t, false).unwrap()),
        ("float.aifc", aiff::encode_aiff(&t, true).unwrap()),
        (
            "show.ogg",
            ogg::encode_ogg_vorbis(&[t.clone()], 96).unwrap(),
        ),
        (
            "show.opus",
            opus::encode_ogg_opus(&[t.clone()], 96).unwrap(),
        ),
        ("show.oga", ogg::encode_ogg_flac(&[t]).unwrap()),
    ];
    for (name, bytes) in &cases {
        fs::write(w.path(name), bytes).unwrap();
    }
    let paths: Vec<_> = cases.iter().map(|(name, _)| w.path(name)).collect();
    let receipt = w.run(json!({"action":"write","sources":paths,"in_place":true,"workers":2}));
    let reread = w.run(json!({"action":"read","sources":paths}));
    for (i, (name, before)) in cases.iter().enumerate() {
        let after = fs::read(w.path(name)).unwrap();
        assert!(contains(&after, b"REPLAYGAIN_ALBUM_GAIN"), "{name}");
        let row = &reread["tracks"][i];
        assert_eq!(row["frames"], receipt["tracks"][i]["frames"]);
        assert_eq!(row["tags"], receipt["tracks"][i]["tags"]);
        if name.ends_with(".ogg") || name.ends_with(".opus") || name.ends_with(".oga") {
            assert_eq!(
                ogg::decode_ogg(&after).unwrap(),
                ogg::decode_ogg(before).unwrap()
            );
        } else if name.contains(".aif") {
            assert_eq!(
                aiff::decode_aiff(&after).unwrap(),
                aiff::decode_aiff(before).unwrap()
            );
        } else {
            assert!(
                after.starts_with(b"ID3") && after.ends_with(before),
                "{name}"
            );
        }
    }
    w.run(json!({"action":"remove","sources":paths,"in_place":true}));
    for (name, before) in cases {
        assert_eq!(fs::read(w.path(name)).unwrap(), before, "{name}");
    }
}

#[test]
fn mp4_freeform_items_keep_lossless_packets_offsets_and_title() {
    let w = Work::new("mp4");
    let source = w.path("session.m4a");
    let (cookie, packets) = alac::encode_alac_packets(&tone(0.4, 48000)).unwrap();
    let tags = MediaTags {
        title: "Preserved title".into(),
        ..Default::default()
    };
    let mut writer = mp4::Mp4Writer::create(&source, 0, 0, 1, &tags, &[]).unwrap();
    let track = writer.add_audio(mp4::AudioTrackSpec::alac(
        "Sound", *b"und", 48000, 1, cookie,
    ));
    for (packet, duration) in &packets {
        writer
            .write_audio_sample_with_duration(track, packet, *duration)
            .unwrap();
    }
    writer.finish().unwrap();
    let original = fs::read(&source).unwrap();
    let result = w.run(json!({"action":"write","source":source,"in_place":true,"workers":2}));
    let tagged = fs::read(&source).unwrap();
    assert!(contains(&tagged, b"REPLAYGAIN_ALBUM_GAIN"));
    assert!(contains(&tagged, b"Preserved title"));
    assert_eq!(
        mp4::find_box(&tagged, b"mdat").unwrap(),
        mp4::find_box(&original, b"mdat").unwrap()
    );
    let read = w.run(json!({"action":"read","source":source}));
    assert_eq!(result["tracks"][0]["tags"], read["tracks"][0]["tags"]);
    assert_eq!(read["tracks"][0]["frames"], 48000);
    w.run(json!({"action":"remove","source":source,"in_place":true}));
    assert_eq!(fs::read(&source).unwrap(), original);
}

#[test]
fn saved_defaults_override_and_failures_are_local_and_transactional() {
    let w = Work::new("settings");
    let source = w.path("input.wav");
    let bytes = wave(0.25);
    fs::write(&source, &bytes).unwrap();
    let dest = w.path("dest");
    fs::create_dir_all(&dest).unwrap();
    let file = dest.join("input.wav");
    fs::write(&file, b"existing").unwrap();
    let config = r#"replay_gain_tagging={"target_lufs":-16.5,"workers":2,"resource_mode":"performance","hardware":false}"#;
    let set = w.cli("--settings-set", config);
    assert!(set.status.success(), "{set:?}");
    for bad in [
        r#"{"in_place":true}"#,
        r#"{"output_directory":"stale"}"#,
        r#"{"action":"write"}"#,
        r#"{"peak_mode":"invalid"}"#,
        r#"{"workers":-2}"#,
    ] {
        assert!(!w
            .cli("--settings-set", &format!("{OP}={bad}"))
            .status
            .success());
    }
    let analysis = w.run(json!({"source":source}));
    assert_eq!(analysis["workers"], 2);
    assert_eq!(analysis["resource_mode"], "performance");
    assert_eq!(analysis["album"]["target_lufs"], -16.5);
    let changed =
        w.run(json!({"source":source,"target_lufs":-18.0,"workers":5,"resource_mode":"yolo"}));
    assert_eq!(changed["workers"], 5);
    assert_eq!(changed["analysis_threads"], 5);
    assert_eq!(changed["album"]["target_lufs"], -18.0);
    let bad = w.path("bad.flac");
    fs::write(&bad, b"fLaCbad").unwrap();
    for invalid in [&bad, &w.path("missing.wav")] {
        w.fails(json!({"action":"write","sources":[source,invalid],"output_directory":dest,"overwrite":true}));
    }
    w.fails(json!({"action":"remove","source":source,"output":file}));
    w.fails(json!({"action":"write","source":source,"output":source,"overwrite":true}));
    w.fails(json!({"action":"write","sources":[source,source],"in_place":true}));
    w.fails(json!({"action":"read","source":source,"output":file}));
    w.fails(json!({"action":"write","source":source,"output":file,"overwrite":true,"worker":3}));
    assert_eq!(fs::read(&source).unwrap(), bytes);
    assert_eq!(fs::read(&file).unwrap(), b"existing");
    let other = w.path("other.wav");
    fs::write(&other, &bytes).unwrap();
    fs::create_dir(dest.join("other.wav")).unwrap();
    w.fails(
        json!({"action":"write","sources":[source,other],"output_directory":dest,"overwrite":true}),
    );
    assert_eq!(fs::read(&file).unwrap(), b"existing");
    assert_eq!(fs::read_dir(&dest).unwrap().count(), 2);
    w.run(json!({"action":"write","source":source,"output":file,"overwrite":true}));
    assert_eq!(
        w.run(json!({"action":"read","source":file}))["tracks"][0]["tags"]["track_peak"],
        0.25
    );
}

#[test]
fn served_rpc_reads_writes_and_survives_a_missing_source() {
    let w = Work::new("rpc");
    let source = w.path("air.wav");
    let dest = w.path("copy.wav");
    let bytes = wave(0.5);
    fs::write(&source, &bytes).unwrap();
    rpc::enable_mcp_settings(&w.0);
    let (_child, port, key) = rpc::start_serve(&w.0);
    let list = rpc::rpc_call(port, &key, "tools/list", json!({}));
    let tool = list["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == OP)
        .unwrap();
    let schema = &tool["inputSchema"];
    assert_eq!(schema["additionalProperties"], false);
    assert_eq!(schema["properties"]["sources"]["items"]["type"], "string");
    assert_eq!(schema["properties"]["workers"]["minimum"], 0);
    assert!(schema["properties"]["workers"].get("maximum").is_none());
    let call = |v| rpc::tool_call(port, &key, OP, v);
    let result = call(json!({"action":"write","source":source,"output":dest,"workers":3}));
    let saved = fs::read(&dest).unwrap();
    let err = rpc::rpc_reply(
        port,
        &key,
        "tools/call",
        json!({"name":OP,
        "arguments":{"action":"write","source":w.path("missing.flac"),"output":dest,"overwrite":true}}),
    );
    assert!(
        err["result"]["isError"] == true || err.get("error").is_some(),
        "{err}"
    );
    assert!(err.to_string().contains("missing.flac"), "{err}");
    assert_eq!(fs::read(&dest).unwrap(), saved);
    let read = call(json!({"input":{"action":"read","source":dest}}));
    assert_eq!(read["tracks"][0]["tags"], result["tracks"][0]["tags"]);
    let played =
        call(json!({"action":"playback","source":dest,"hardware":false,"playback_mode":"album"}));
    assert_eq!(played["tracks"][0]["playback"]["frames_written"], 48000);
    call(json!({"action":"remove","source":dest,"in_place":true}));
    assert_eq!(fs::read(&dest).unwrap(), bytes);
    assert!(
        rpc::rpc_call(port, &key, "tools/list", json!({}))["tools"]
            .as_array()
            .unwrap()
            .len()
            > 1
    );
}

#[test]
fn served_cancellation_keeps_the_old_album_and_allows_the_next_request() {
    use std::{
        io::{Read, Write},
        net::TcpStream,
        thread,
        time::{Duration, Instant},
    };

    let w = Work::new("rpc-stop");
    let src = w.path("long.wav");
    let dst = w.path("existing.wav");
    let original = wave(0.125);
    fs::write(&dst, &original).unwrap();
    // Long enough for an in-flight notification even in optimized builds.
    let mut bytes = wave(0.5);
    let pos = bytes.windows(4).position(|b| b == b"data").unwrap() + 4;
    bytes.truncate(pos + 4 + 144000);
    for _ in 1..30 {
        bytes.extend_from_within(pos + 4..pos + 4 + 144000);
    }
    bytes[pos..pos + 4].copy_from_slice(&(30u32 * 144000).to_le_bytes());
    let n = (bytes.len() - 8) as u32;
    bytes[4..8].copy_from_slice(&n.to_le_bytes());
    fs::write(&src, bytes).unwrap();
    rpc::enable_mcp_settings(&w.0);
    let (_child, port, key) = rpc::start_serve(&w.0);
    let reply = thread::scope(|scope| {
        let call = scope.spawn(|| rpc::rpc_reply(port, &key, "tools/call", json!({"name":OP, "arguments":{
            "action":"write","source":src,"output":dst,"overwrite":true,"peak_mode":"true_peak","workers":1
        }})));
        let deadline = Instant::now() + Duration::from_secs(15);
        while !call.is_finished() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(25));
            let mut socket = TcpStream::connect(("127.0.0.1", port)).unwrap();
            socket
                .set_read_timeout(Some(Duration::from_secs(10)))
                .unwrap();
            let message = json!({"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":1}}).to_string();
            write!(socket,"POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{message}",message.len()).unwrap();
            let mut response = String::new();
            socket.read_to_string(&mut response).unwrap();
            assert!(response.starts_with("HTTP/1.1 202"), "{response}");
        }
        call.join().unwrap()
    });
    assert_eq!(reply["result"]["isError"], true, "{reply}");
    assert!(
        reply.to_string().to_lowercase().contains("cancel"),
        "{reply}"
    );
    assert_eq!(fs::read(&dst).unwrap(), original);
    let answer = rpc::tool_call(
        port,
        &key,
        OP,
        json!({"action":"analyze","source":dst,"resource_mode":"yolo"}),
    );
    assert_eq!(
        answer["workers"],
        std::thread::available_parallelism().unwrap().get()
    );
    assert_eq!(answer["analysis_threads"], answer["workers"]);
    near(&answer["album"]["peak"], 0.125, 1e-8);
}

/// A 16-byte non-extensible PCM fmt chunk carries no channel mask, so the
/// speaker layout of the file is genuinely undeclared rather than unknown.
fn undocumented_wav(channels: u16, sample_rate: u32, frames: usize, amp: f64) -> Vec<u8> {
    let block_align = channels * 2;
    let byte_rate = sample_rate * u32::from(block_align);
    let data_bytes = (frames * usize::from(block_align)) as u32;
    let mut bytes = Vec::with_capacity(44 + data_bytes as usize);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    bytes.extend_from_slice(b"WAVE");
    bytes.extend_from_slice(b"fmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&channels.to_le_bytes());
    bytes.extend_from_slice(&sample_rate.to_le_bytes());
    bytes.extend_from_slice(&byte_rate.to_le_bytes());
    bytes.extend_from_slice(&block_align.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_bytes.to_le_bytes());
    for frame in 0..frames {
        let s = ((std::f64::consts::TAU * frame as f64 * 1000.0 / f64::from(sample_rate)).sin()
            * amp
            * 32767.0)
            .round() as i16;
        for _ in 0..channels {
            bytes.extend_from_slice(&s.to_le_bytes());
        }
    }
    bytes
}

/// A nine channel file with no declared layout is measured once per channel
/// and reports what was measured, over both the CLI and the served RPC.
#[test]
fn nine_channel_undocumented_layout_is_measured_over_cli_and_rpc() {
    let w = Work::new("nine-channel");
    let source = w.path("nine_ch.wav");
    let mono = w.path("mono.wav");
    let out = w.path("nine_ch_out.wav");
    let bytes = undocumented_wav(9, 48_000, 24_000, 0.25);
    fs::write(&source, &bytes).unwrap();
    fs::write(&mono, undocumented_wav(1, 48_000, 24_000, 0.25)).unwrap();

    let measured = w.run(json!({"action": "analyze", "source": source, "workers": 4}));
    let row = &measured["tracks"][0];
    assert_eq!(row["channels"], 9);
    let nine = row["integrated_lufs"]
        .as_f64()
        .expect("nine channels must report a measured integrated loudness");
    let one = w.run(json!({"action": "analyze", "source": mono, "workers": 1}));
    let plain = one["tracks"][0]["integrated_lufs"].as_f64().unwrap();
    // Every channel of an undocumented layout counts once, so nine identical
    // channels sum to nine times one channel's power.
    near(&row["integrated_lufs"], plain + 10.0 * 9f64.log10(), 0.02);
    let weighting = &row["channel_weighting"];
    assert_eq!(weighting["declared_layout"], false);
    assert_eq!(weighting["mode"], "equal");
    assert_eq!(weighting["channels"], 9);
    assert_eq!(weighting["weight"], 1.0);
    assert_eq!(weighting["dropped_channels"], 0);
    assert!(
        weighting["reference"]
            .as_str()
            .is_some_and(|r| r.contains("BS.1770")),
        "the measurement must say where its weighting came from: {weighting}"
    );

    let written = w.run(json!({
        "action": "write", "source": source, "output": out, "workers": 3
    }));
    let gain = written["tracks"][0]["tags"]["track_gain_db"]
        .as_f64()
        .expect("a measured gain tag");
    near(&json!(gain), -18.0 - nine, 0.02);
    assert!(gain.abs() > 0.5, "a fabricated 0.00 dB is no measurement: {written}");
    assert_eq!(
        w.run(json!({"action": "read", "source": out}))["tracks"][0]["tags"]["track_gain_db"],
        gain
    );
    assert_eq!(fs::read(&source).unwrap(), bytes);

    // `require_layout` is the one setting that keeps the older refusal.
    for req in [
        json!({"action": "analyze", "source": source, "workers": 2,
            "undocumented_channels": "require_layout"}),
        json!({"action": "write", "source": source, "output": out, "workers": 2,
            "undocumented_channels": "require_layout"}),
    ] {
        let reply = w.cli("--replay-gain-tagging", &req.to_string());
        assert!(!reply.status.success(), "require_layout must refuse: {req}");
        let msg = format!(
            "{}{}",
            String::from_utf8_lossy(&reply.stdout),
            String::from_utf8_lossy(&reply.stderr)
        );
        assert!(
            msg.contains("BS.1770-6") && msg.contains("9 channels"),
            "error must report the BS.1770 layout requirement for 9 channels: {msg}"
        );
    }

    // Scoped failure isolation: a regular 1-channel WAV still tags cleanly.
    let ok = w.run(json!({"action": "analyze", "source": mono, "workers": 2}));
    assert!(
        ok["tracks"][0]["integrated_lufs"].as_f64().is_some(),
        "{ok}"
    );
    assert!(
        ok["tracks"][0].get("channel_weighting").is_none(),
        "a published mono order is not an undocumented layout: {ok}"
    );

    rpc::enable_mcp_settings(&w.0);
    let (_child, port, key) = rpc::start_serve(&w.0);
    let listed = rpc::rpc_call(port, &key, "tools/list", json!({}))["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|tool| tool["name"] == OP)
        .cloned()
        .expect("the operation is advertised");
    let setting = &listed["inputSchema"]["properties"]["undocumented_channels"];
    assert_eq!(setting["type"], "string", "{setting}");
    assert_eq!(
        setting["enum"],
        json!(["equal", "require_layout"]),
        "the served schema must expose the setting: {listed}"
    );
    let served = rpc::tool_call(
        port,
        &key,
        OP,
        json!({"action": "analyze", "source": source, "workers": 2}),
    );
    assert_eq!(served["tracks"][0]["channel_weighting"], weighting.clone());
    near(&served["tracks"][0]["integrated_lufs"], nine, 1e-9);
    let refused = rpc::rpc_reply(
        port,
        &key,
        "tools/call",
        json!({"name": OP, "arguments": {"action": "analyze", "source": source,
            "workers": 2, "undocumented_channels": "require_layout"}}),
    );
    assert_eq!(refused["result"]["isError"], true, "{refused}");
    assert!(
        refused.to_string().contains("9 channels"),
        "{refused}"
    );
}
