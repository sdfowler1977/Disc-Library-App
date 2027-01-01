//! End-to-end coverage for the separate audio/video save locations: the
//! settings registry entries, the save_locations operation (status,
//! configure, preview), the conversion routing of batch and single-file
//! outputs, and the provided RPC surface.

#[path = "support/movie_rpc.rs"]
mod movie_rpc;

use disc_library::audio_codecs::{flac, PcmTrack};
use disc_library::media_pipeline::{
    ac3,
    compute::ComputeTopology,
    h264::{H264EncoderConfig, RealH264Encoder},
    metadata::playback_tags,
    mkv,
    mp4::{self, AudioTrackSpec},
    types::{MediaTags, MemoryPolicy},
};
use movie_rpc::{enable_mcp_settings, rpc_call, rpc_reply, start_serve, tool_call};
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const BIN: &str = env!("CARGO_BIN_EXE_disc-library");
const FLAG: &str = "--save-locations";

/// Writes a small real FLAC file so the batch converter has real audio input.
fn write_flac(dir: &Path, filename: &str) -> PathBuf {
    let path = dir.join(filename);
    let track = PcmTrack {
        sample_rate: 48_000,
        channels: 1,
        samples: (0..7_200).map(|i| 0.2 * (i as f32 * 1.25).sin()).collect(),
        language: *b"eng",
        name: "Speech".into(),
    };
    fs::write(&path, flac::encode_flac(&track).unwrap()).unwrap();
    path
}

/// Writes a small real MP4 (H.264 video + AC-3 audio) so the batch
/// converter has real video input; the same recipe the file_convert tests use.
fn write_mp4(dir: &Path, filename: &str) -> PathBuf {
    let path = dir.join(filename);
    let mut enc = RealH264Encoder::with_config(H264EncoderConfig::new(64, 48, 24, 500));
    let mut writer = mp4::Mp4Writer::create(
        &path,
        64,
        48,
        24,
        &playback_tags(&MediaTags::default()),
        &[],
    )
    .unwrap();
    writer.set_video_config(enc.avcc_record());
    let aidx0 = writer.add_audio(AudioTrackSpec::ac3("Main", *b"spa", 48_000, 2));
    let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let ac3_main = ac3::split_syncframes(&ac3::generate_ac3_stream(4, ac3::Ac3Role::Main)).frames;
    for i in 0..4u64 {
        let y = vec![(64 + i * 20) as u8; 64 * 48];
        let c = vec![128u8; 64 * 48 / 4];
        let (s, _) = enc.encode_yuv420p(&topo, &y, &c, &c, i * 41_667, i == 0);
        writer
            .write_video_sample(&s.avcc_sample, s.keyframe)
            .unwrap();
        if let Some(af) = ac3_main.get(i as usize) {
            writer.set_audio_frame_samples(aidx0, 1536);
            writer.write_audio_sample(aidx0, af).unwrap();
        }
    }
    writer.finish().unwrap();
    path
}

struct Library(PathBuf);

impl Library {
    fn new(name: &str) -> Self {
        let root = std::env::temp_dir().join(format!(
            "save-locations-{}-{}-{}",
            name,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&root).unwrap();
        Self(root)
    }

    fn dir(&self, part: &str) -> PathBuf {
        let path = self.0.join(part);
        fs::create_dir_all(&path).unwrap();
        path
    }

    fn cli_parts(&self, args: &[&str], expect_ok: bool) -> (String, String) {
        let output = Command::new(BIN)
            .args(args)
            .env("DISC_LIBRARY_DATA", &self.0)
            .env(
                "DBUS_SESSION_BUS_ADDRESS",
                "unix:path=/nonexistent/disc-test-bus",
            )
            .current_dir(&self.0)
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout).to_string();
        let stderr = String::from_utf8_lossy(&output.stderr).to_string();
        if expect_ok {
            assert!(
                output.status.success(),
                "command {args:?} failed: {stdout}{stderr}"
            );
        } else {
            assert!(
                !output.status.success(),
                "command {args:?} unexpectedly succeeded"
            );
        }
        (stdout, stderr)
    }

    fn cli(&self, args: &[&str], expect_ok: bool) -> String {
        let (stdout, stderr) = self.cli_parts(args, expect_ok);
        format!("{stdout}{stderr}")
    }

    fn json(&self, args: &[&str]) -> Value {
        // The report is the only thing on stdout; progress and resource
        // notices go to stderr and must not break the JSON parse.
        let (stdout, _) = self.cli_parts(args, true);
        serde_json::from_str(stdout.trim())
            .unwrap_or_else(|e| panic!("bad JSON from {args:?}: {e}: {stdout}"))
    }

    fn op(&self, request: Value) -> Value {
        self.json(&[FLAG, &request.to_string()])
    }

    fn refuse(&self, request: Value, reason: &str) {
        let failure = self.cli(&[FLAG, &request.to_string()], false);
        assert!(
            failure.to_lowercase().contains(&reason.to_lowercase()),
            "refusal {request} did not mention {reason:?}: {failure}"
        );
    }
}

/// A refusal over the provided RPC: either a JSON-RPC error member or a
/// tool result flagged isError.
fn rpc_refused(reply: &Value) -> bool {
    reply.get("error").is_some() || reply["result"]["isError"] == json!(true)
}

fn path(value: impl AsRef<Path>) -> String {
    value.as_ref().display().to_string()
}

#[test]
fn save_locations_status_reports_defaults_and_configure_round_trip() {
    let lib = Library::new("status");
    let audio = lib.dir("audio");
    let video = lib.dir("video");

    // With nothing configured the existing output location stays the default.
    let fresh = lib.json(&[FLAG]);
    assert_eq!(fresh["action"], "status");
    assert!(fresh["audio_directory"].is_null());
    assert!(fresh["video_directory"].is_null());
    assert_eq!(fresh["audio_configured"], false);
    assert_eq!(fresh["video_configured"], false);
    assert_eq!(fresh["actions"], json!(["status", "configure", "preview"]));
    assert_eq!(
        fresh["default_output_location"],
        "the existing output location is the default for every conversion output"
    );

    lib.cli(
        &[
            "--settings-set",
            &format!("save_locations.audio_dir={}", path(&audio)),
        ],
        true,
    );
    let status = lib.op(json!({"action": "status"}));
    assert_eq!(status["action"], "status");
    assert_eq!(status["audio_directory"], json!(path(&audio)));
    assert!(status["video_directory"].is_null());
    assert_eq!(status["audio_configured"], true);
    assert_eq!(status["video_configured"], false);
    assert_eq!(
        status["default_output_location"],
        "the existing output location remains the default for unconfigured kinds"
    );

    lib.cli(
        &[
            "--settings-set",
            &format!("save_locations.video_dir={}", path(&video)),
        ],
        true,
    );
    let status = lib.op(json!({"action": "status"}));
    assert_eq!(status["video_directory"], json!(path(&video)));
    assert_eq!(
        status["default_output_location"],
        "the existing output location remains the default for unconfigured kinds"
    );

    // --settings-get reads the same store the operation reports.
    let get = lib.json(&["--settings-get", "save_locations.audio_dir"]);
    assert_eq!(get["value"], json!(path(&audio)));

    // A configure request patches only the locations it names: the audio
    // location keeps its folder while the emptied video field clears the
    // video location back to the default.
    let configured =
        lib.op(json!({"action": "configure", "audio_dir": path(&audio), "video_dir": ""}));
    assert_eq!(configured["action"], "configure");
    assert_eq!(configured["audio_directory"], json!(path(&audio)));
    assert!(configured["video_directory"].is_null());
    assert_eq!(configured["audio_configured"], true);
    assert_eq!(configured["video_configured"], false);
    assert_eq!(
        configured["default_output_location"],
        "the existing output location remains the default for unconfigured kinds"
    );
    let status = lib.op(json!({"action": "status"}));
    assert_eq!(status["audio_directory"], json!(path(&audio)));
    assert!(status["video_directory"].is_null());

    // Clearing both locations falls back to the default for every output.
    let cleared = lib.op(json!({"action": "configure", "audio_dir": "", "video_dir": ""}));
    assert_eq!(cleared["action"], "configure");
    assert!(cleared["audio_directory"].is_null());
    assert!(cleared["video_directory"].is_null());
    assert_eq!(cleared["audio_configured"], false);
    assert_eq!(cleared["video_configured"], false);
    assert_eq!(
        cleared["default_output_location"],
        "the existing output location is the default for every conversion output"
    );
    let status = lib.op(json!({"action": "status"}));
    assert!(status["audio_directory"].is_null());
    assert!(status["video_directory"].is_null());

    fs::remove_dir_all(&lib.0).unwrap();
}

#[test]
fn save_locations_configure_patches_one_location_and_refuses_scoped_fields() {
    let lib = Library::new("configure");
    let audio = lib.dir("audio");
    let video = lib.dir("video");
    let other = lib.dir("other");

    lib.cli(
        &[
            "--settings-set",
            &format!("save_locations.audio_dir={}", path(&audio)),
        ],
        true,
    );
    lib.cli(
        &[
            "--settings-set",
            &format!("save_locations.video_dir={}", path(&video)),
        ],
        true,
    );

    // A configure request patches only the named location.
    let patched = lib.op(json!({"action": "configure", "video_dir": path(&other)}));
    assert_eq!(patched["action"], "configure");
    assert_eq!(patched["audio_directory"], json!(path(&audio)));
    assert_eq!(patched["video_directory"], json!(path(&other)));
    assert_eq!(patched["audio_configured"], true);
    assert_eq!(patched["video_configured"], true);

    // Scoped refusals never change the stored state.
    lib.refuse(
        json!({"action": "configure", "audio_dir": format!("{}/../b", path(&audio))}),
        "The audio_dir save location may not contain a parent-directory walk",
    );
    lib.refuse(
        json!({"action": "configure", "audio_dir": r"a\..\b"}),
        "The audio_dir save location may not contain a parent-directory walk",
    );
    lib.refuse(
        json!({"action": "configure", "audio_dir": 5}),
        "invalid audio_dir",
    );
    lib.refuse(
        json!({"action": "configure", "audio_dir": path(&audio), "extra": true}),
        "extra",
    );
    lib.refuse(json!({"action": "bogus"}), "action");
    let status = lib.op(json!({"action": "status"}));
    assert_eq!(status["audio_directory"], json!(path(&audio)));
    assert_eq!(status["video_directory"], json!(path(&other)));

    fs::remove_dir_all(&lib.0).unwrap();
}

#[test]
fn save_locations_preview_routes_outputs_and_refuses_inconsistent_requests() {
    let lib = Library::new("preview");
    let audio = lib.dir("audio");
    let video = lib.dir("video");

    lib.cli(
        &[
            "--settings-set",
            &format!("save_locations.audio_dir={}", path(&audio)),
        ],
        true,
    );
    lib.cli(
        &[
            "--settings-set",
            &format!("save_locations.video_dir={}", path(&video)),
        ],
        true,
    );

    // An audio output previews into the audio save location.
    let plan = lib.op(json!({
        "action": "preview",
        "name": "song.wav",
        "format": "wav",
        "kind": "audio",
    }));
    assert_eq!(plan["action"], "preview");
    assert_eq!(plan["kind"], "audio");
    assert_eq!(plan["rule"], "audio_save_location");
    assert_eq!(plan["renamed"], false);
    assert_eq!(plan["destination"], json!(path(&audio.join("song.wav"))));

    // A video output previews into the video save location.
    let plan = lib.op(json!({
        "action": "preview",
        "name": "movie.mkv",
        "format": "mkv",
    }));
    assert_eq!(plan["kind"], "video");
    assert_eq!(plan["rule"], "video_save_location");
    assert_eq!(plan["destination"], json!(path(&video.join("movie.mkv"))));

    // An explicit output_dir only stages the output for the flows that have
    // no configured location: the configured audio save location still wins.
    let staged = lib.dir("staged");
    let plan = lib.op(json!({
        "action": "preview",
        "name": "album.flac",
        "format": "flac",
        "output_dir": path(&staged),
    }));
    assert_eq!(plan["rule"], "audio_save_location");
    assert_eq!(plan["destination"], json!(path(&audio.join("album.flac"))));
    assert_eq!(plan["default_output_location"], json!(path(&staged)));

    // An explicit per-job output is preserved as the destination.
    let named = lib.dir("named");
    let explicit = lib.op(json!({
        "action": "preview",
        "name": "track.wav",
        "format": "wav",
        "output": path(&named.join("track.wav")),
    }));
    assert_eq!(explicit["rule"], "explicit_output");
    assert_eq!(
        explicit["destination"],
        json!(named.join("track.wav").display().to_string())
    );

    // Scoped preview failures.
    lib.refuse(
        json!({"action": "preview", "name": "x.mp4", "format": "mp4", "kind": "audio"}),
        "The preview names an audio output, but \"x.mp4\" is a video output",
    );
    lib.refuse(
        json!({"action": "preview", "name": "Track 01.flac", "format": "flac", "kind": "video"}),
        "The preview names a video output, but \"Track 01.flac\" is an audio output",
    );
    lib.refuse(
        json!({"action": "preview", "name": "x.xyz", "format": "mp4"}),
        "does not match",
    );
    lib.refuse(
        json!({"action": "preview", "name": "x", "format": "xyz"}),
        "unsupported output format",
    );
    lib.refuse(json!({"action": "preview"}), "name");

    // With no location configured the preview keeps the existing destination.
    lib.cli(&["--settings-set", "save_locations.audio_dir="], true);
    lib.cli(&["--settings-set", "save_locations.video_dir="], true);
    let plan = lib.op(json!({
        "action": "preview",
        "name": "song.mp4",
        "format": "mp4",
    }));
    assert_eq!(plan["rule"], "default_output_location");
    assert_eq!(
        plan["destination"],
        json!(path(Path::new(".").join("song.mp4")))
    );

    fs::remove_dir_all(&lib.0).unwrap();
}

#[test]
fn save_locations_preview_names_free_alternatives_for_collisions() {
    let lib = Library::new("collision");
    let audio = lib.dir("audio");
    fs::write(audio.join("song.wav"), b"original").unwrap();
    fs::write(audio.join("song (2).wav"), b"second").unwrap();

    lib.cli(
        &[
            "--settings-set",
            &format!("save_locations.audio_dir={}", path(&audio)),
        ],
        true,
    );

    let plan = lib.op(json!({
        "action": "preview",
        "name": "song.wav",
        "format": "wav",
        "kind": "audio",
    }));
    assert_eq!(plan["rule"], "audio_save_location");
    assert_eq!(plan["renamed"], true);
    assert_eq!(
        plan["destination"],
        json!(path(&audio.join("song (3).wav")))
    );
    assert_eq!(fs::read(audio.join("song.wav")).unwrap(), b"original");

    fs::remove_dir_all(&lib.0).unwrap();
}

#[test]
fn convert_batch_routes_audio_outputs_to_the_audio_save_location() {
    let lib = Library::new("batch-audio");
    let src = lib.dir("src");
    let dst = lib.dir("dst");
    let audio = lib.dir("audio");
    write_flac(&src, "Music.flac");
    write_flac(&src, "Song.flac");

    lib.cli(
        &[
            "--settings-set",
            &format!("save_locations.audio_dir={}", path(&audio)),
        ],
        true,
    );

    let report = lib.json(&["--convert", &path(&src), &path(&dst), "--format", "wav"]);
    assert_eq!(report["converted"], json!(2));
    assert_eq!(
        report["save_locations"]["audio_directory"],
        json!(path(&audio))
    );
    assert!(report["save_locations"]["video_directory"].is_null());
    let routes = report["save_locations"]["routes"].as_array().unwrap();
    assert_eq!(routes.len(), 2);
    assert_eq!(
        routes[0]["destination"],
        json!(path(&audio.join("Music.wav")))
    );
    assert_eq!(routes[0]["kind"], "audio");
    assert_eq!(routes[0]["rule"], "audio_save_location");
    assert_eq!(routes[0]["renamed"], false);
    assert_eq!(
        routes[1]["destination"],
        json!(path(&audio.join("Song.wav")))
    );
    assert_eq!(routes[1]["kind"], "audio");
    let outputs = report["outputs"].as_array().unwrap();
    assert!(outputs
        .iter()
        .any(|o| o.as_str() == Some(&path(&audio.join("Music.wav")))));
    assert!(outputs
        .iter()
        .any(|o| o.as_str() == Some(&path(&audio.join("Song.wav")))));

    // The routed files exist as real audio; the default folder stays empty.
    let saved = fs::read(audio.join("Music.wav")).unwrap();
    assert_eq!(&saved[..4], b"RIFF");
    assert!(fs::read_dir(&dst).unwrap().next().is_none());

    // A second run never overwrites: both outputs take free names.
    let second = lib.json(&["--convert", &path(&src), &path(&dst), "--format", "wav"]);
    let routes = second["save_locations"]["routes"].as_array().unwrap();
    assert_eq!(routes[0]["kind"], "audio");
    assert_eq!(routes[0]["renamed"], true);
    assert_eq!(
        routes[0]["destination"],
        json!(path(&audio.join("Music (2).wav")))
    );
    assert_eq!(routes[1]["kind"], "audio");
    assert_eq!(
        routes[1]["destination"],
        json!(path(&audio.join("Song (2).wav")))
    );
    assert!(audio.join("Music.wav").exists());
    assert!(audio.join("Music (2).wav").exists());

    fs::remove_dir_all(&lib.0).unwrap();
}

#[test]
fn convert_batch_routes_video_outputs_to_the_video_save_location() {
    let lib = Library::new("batch-video");
    let src = lib.dir("src");
    let dst = lib.dir("dst");
    let video = lib.dir("video");
    write_mp4(&src, "Movie.mp4");

    lib.cli(
        &[
            "--settings-set",
            &format!("save_locations.video_dir={}", path(&video)),
        ],
        true,
    );

    let report = lib.json(&["--convert", &path(&src), &path(&dst), "--format", "mkv"]);
    assert_eq!(report["converted"], json!(1));
    assert!(report["save_locations"]["audio_directory"].is_null());
    assert_eq!(
        report["save_locations"]["video_directory"],
        json!(path(&video))
    );
    let routes = report["save_locations"]["routes"].as_array().unwrap();
    assert_eq!(routes.len(), 1);
    assert_eq!(
        routes[0]["destination"],
        json!(path(&video.join("Movie.mkv")))
    );
    assert_eq!(routes[0]["kind"], "video");
    assert_eq!(routes[0]["rule"], "video_save_location");

    let saved = video.join("Movie.mkv");
    assert!(saved.exists());
    let media = mkv::read_mkv_media(&saved).unwrap();
    assert!(!media.tracks.is_empty(), "the routed MKV keeps its tracks");
    assert!(fs::read_dir(&dst).unwrap().next().is_none());

    // Without a configured video location the batch keeps the default folder.
    lib.cli(&["--settings-set", "save_locations.video_dir="], true);
    let plain = lib.json(&["--convert", &path(&src), &path(&dst), "--format", "mkv"]);
    let routes = plain["save_locations"]["routes"].as_array().unwrap();
    assert_eq!(routes[0]["kind"], "video");
    assert_eq!(routes[0]["rule"], "default_output_location");
    assert!(dst.join("Movie.mkv").exists());

    fs::remove_dir_all(&lib.0).unwrap();
}

#[test]
fn convert_batch_routes_record_only_completed_outputs_on_partial_failure() {
    let lib = Library::new("batch-partial-failure");
    let src = lib.dir("src");
    let dst = lib.dir("dst");
    let video = lib.dir("video");
    write_mp4(&src, "Movie.mp4");
    write_flac(&src, "Song.flac");
    write_flac(&src, "Track.flac");

    lib.cli(
        &[
            "--settings-set",
            &format!("save_locations.video_dir={}", path(&video)),
        ],
        true,
    );

    // Audio-only FLAC inputs cannot be converted to video MKV, so only
    // Movie.mp4 completes; routes must match completed outputs 1-to-1.
    let report = lib.json(&["--convert", &path(&src), &path(&dst), "--format", "mkv"]);
    assert_eq!(report["converted"], json!(1));
    assert_eq!(report["failed"], json!(2));
    let outputs = report["outputs"].as_array().unwrap();
    let routes = report["save_locations"]["routes"].as_array().unwrap();
    assert_eq!(outputs.len(), 1);
    assert_eq!(routes.len(), 1);
    assert_eq!(outputs[0], json!(path(&video.join("Movie.mkv"))));
    assert_eq!(
        routes[0]["destination"],
        json!(path(&video.join("Movie.mkv")))
    );
    assert_eq!(routes[0]["kind"], "video");
    assert_eq!(routes[0]["rule"], "video_save_location");
    assert!(video.join("Movie.mkv").exists());
    assert!(!video.join("Song.mkv").exists());
    assert!(!video.join("Track.mkv").exists());

    fs::remove_dir_all(&lib.0).unwrap();
}

#[test]
fn single_file_conversion_reports_its_explicit_output_override() {
    let lib = Library::new("single-file");
    let named = lib.dir("named");
    let source = write_flac(&lib.0, "Music.flac");
    let audio = lib.dir("audio");

    lib.cli(
        &[
            "--settings-set",
            &format!("save_locations.audio_dir={}", path(&audio)),
        ],
        true,
    );

    // The single-file form names its output, so the explicit override wins.
    let out = lib.cli(
        &["--convert", &path(&source), &path(&named.join("track.wav"))],
        true,
    );
    assert!(
        out.contains(&format!(
            "Saved to {} (explicit_output)",
            named.join("track.wav").display()
        )),
        "missing the explicit output report: {out}"
    );
    assert!(named.join("track.wav").exists());
    assert!(fs::read_dir(&audio).unwrap().next().is_none());

    // Without a configured location the summary stays untouched.
    lib.cli(&["--settings-set", "save_locations.audio_dir="], true);
    let plain = lib.cli(
        &["--convert", &path(&source), &path(&named.join("plain.wav"))],
        true,
    );
    assert!(
        !plain.contains("Saved to"),
        "unexpected routing report: {plain}"
    );
    assert!(named.join("plain.wav").exists());

    fs::remove_dir_all(&lib.0).unwrap();
}

#[test]
fn provided_rpc_exposes_and_executes_save_locations() {
    let lib = Library::new("rpc");
    let audio = lib.dir("audio");
    enable_mcp_settings(&lib.0);
    let (mut server, port, key) = start_serve(&lib.0);

    // The published tool schema describes the closed save_locations surface.
    let tools = rpc_call(port, &key, "tools/list", json!({}));
    let tool = tools["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "save_locations")
        .expect("the save_locations tool is published");
    let schema = &tool["inputSchema"];
    let properties = &schema["properties"];
    assert_eq!(
        properties["action"]["enum"],
        json!(["status", "configure", "preview"])
    );
    assert_eq!(properties["audio_dir"]["type"], "string");
    assert_eq!(properties["video_dir"]["type"], "string");
    assert_eq!(properties["kind"]["enum"], json!(["audio", "video"]));
    assert_eq!(properties["output"]["minLength"], 1);
    assert_eq!(schema["additionalProperties"], false);
    assert!(schema["oneOf"].is_array());

    // Status through the RPC matches the CLI report.
    let status = tool_call(port, &key, "save_locations", json!({"action": "status"}));
    assert_eq!(status["action"], "status");
    assert!(status["audio_directory"].is_null());
    assert!(status["video_directory"].is_null());

    // Configure through the RPC persists a location.
    let configured = tool_call(
        port,
        &key,
        "save_locations",
        json!({"action": "configure", "audio_dir": path(&audio)}),
    );
    assert_eq!(configured["audio_directory"], json!(path(&audio)));
    let status = tool_call(port, &key, "save_locations", json!({"action": "status"}));
    assert_eq!(status["audio_directory"], json!(path(&audio)));

    // Preview through the RPC routes an audio output.
    let plan = tool_call(
        port,
        &key,
        "save_locations",
        json!({"action": "preview", "name": "song.wav", "format": "wav", "kind": "audio"}),
    );
    assert_eq!(plan["rule"], "audio_save_location");
    assert_eq!(plan["destination"], json!(path(&audio.join("song.wav"))));

    // The wrapped input form is accepted and equals the plain form.
    let wrapped = tool_call(
        port,
        &key,
        "save_locations",
        json!({"input": {"action": "preview", "name": "song.wav", "format": "wav", "kind": "audio"}}),
    );
    assert_eq!(wrapped, plan);

    // Scoped refusals over the RPC surface.
    let nul = rpc_reply(
        port,
        &key,
        "tools/call",
        json!({"name": "save_locations", "arguments": {"action": "configure", "audio_dir": "a\u{0}b"}}),
    );
    assert!(rpc_refused(&nul), "NUL byte refusal expected: {nul}");
    let unknown = rpc_reply(
        port,
        &key,
        "tools/call",
        json!({"name": "save_locations", "arguments": {"action": "status", "extra": true}}),
    );
    assert!(
        rpc_refused(&unknown),
        "unknown field refusal expected: {unknown}"
    );
    let mismatch = rpc_reply(
        port,
        &key,
        "tools/call",
        json!({"name": "save_locations", "arguments": {"action": "preview", "name": "x.mp4", "format": "mp4", "kind": "audio"}}),
    );
    assert!(
        rpc_refused(&mismatch),
        "kind mismatch refusal expected: {mismatch}"
    );

    // The refusals never changed the stored state.
    let status = tool_call(port, &key, "save_locations", json!({"action": "status"}));
    assert_eq!(status["audio_directory"], json!(path(&audio)));

    let _ = server.0.kill();
    let _ = server.0.wait();
    fs::remove_dir_all(&lib.0).unwrap();
}
