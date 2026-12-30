//! The only executables exercised are the shipped command and its server.
#[path = "support/camcorder.rs"]
mod camcorder;
#[path = "support/movie_rpc.rs"]
mod movie_rpc;

use disc_library::media_pipeline::{aac_lc, h264::BaselineH264Decoder, mp4};
use movie_rpc::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

const OP: &str = "camcorder_timestamp_recognition";
const FLAG: &str = "--camcorder-timestamp-recognition";
static NEXT: AtomicUsize = AtomicUsize::new(0);
struct Tape(PathBuf);
impl Tape {
    fn new() -> Self {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("bloat/tmp");
        fs::create_dir_all(&root).unwrap();
        let path = root.join(format!(
            "camcorder-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        let tape = Self(path);
        camcorder::movie(&tape.source());
        tape
    }
    fn source(&self) -> PathBuf {
        self.0.join("video.mp4")
    }
    fn run(&self, args: &[&str], success: bool) -> String {
        let result = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", &self.0)
            .args(args)
            .output()
            .unwrap();
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr)
        );
        assert_eq!(result.status.success(), success, "{args:?}: {text}");
        text
    }
    fn ok(&self, args: &[&str]) -> Value {
        let text = self.run(args, true);
        text.trim()
            .parse()
            .unwrap_or_else(|e| panic!("Invalid command reply {e}: {text}"))
    }
    fn scan(&self, args: Value) -> Value {
        self.ok(&[FLAG, &args.to_string()])
    }
}
impl Drop for Tape {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn readings(v: &Value) {
    assert_eq!(v["operation"], OP, "{v}");
    assert_eq!(v["frames"], 12, "{v}");
    assert_eq!(v["duration_ms"], 480, "{v}");
    assert_eq!(
        v["metadata"]["recording_dates"],
        json!(["1998-03-14", "1998-03-15"]),
        "{v}"
    );
    assert_eq!(v["metadata"]["recording_time"], "12:30:00", "{v}");
    assert_eq!(v["times"][3]["value"], "12:30:03", "{v}");
    assert_eq!(v["dates"][0]["hits"], 5, "{v}");
    assert_eq!(v["dates"][1]["start_ticks"], 6500);
    assert_eq!(v["titles"][0]["value"], "LAKE TRIP", "{v}");
    assert_eq!(v["titles"][1]["value"], "SUNSET", "{v}");
    let at = v["chapters"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["start_ms"].as_u64().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(at, [0, 100, 260, 340], "{v}");
}

fn check_movie(source: &Path, path: &Path) {
    let before = mp4::read_tracks(source).unwrap();
    let after = mp4::read_tracks(path).unwrap();
    assert_eq!(after.len(), 2);
    assert_eq!(before.len(), after.len());
    let mut input = fs::File::open(source).unwrap();
    let mut output = fs::File::open(path).unwrap();
    for (a, b) in before.iter().zip(&after) {
        assert_eq!(
            (a.width, a.height, a.timescale),
            (b.width, b.height, b.timescale)
        );
        assert_eq!(a.codec, b.codec);
        assert_eq!(a.sample_durations, b.sample_durations);
        assert_eq!(a.composition_offsets, b.composition_offsets);
        assert_eq!(a.offsets, b.offsets);
        assert_eq!(a.sizes, b.sizes);
        assert_eq!(a.avcc_record, b.avcc_record);
        assert_eq!(a.audio_specific_config_raw, b.audio_specific_config_raw);
        let mut samples = Vec::new();
        for n in 0..a.sizes.len() {
            let sample = mp4::read_sample(&mut output, b, n).unwrap();
            assert_eq!(mp4::read_sample(&mut input, a, n).unwrap(), sample);
            samples.push(sample);
        }
        if b.is_video() {
            assert_eq!(samples.len(), 12);
            let mut decoder = BaselineH264Decoder::from_avcc(&b.avcc_record).unwrap();
            for sample in samples {
                let (_, w, h) = decoder.decode_avcc_sample_luma(&sample).unwrap();
                assert_eq!((w, h), (camcorder::WIDTH, camcorder::HEIGHT));
            }
        } else {
            let sound = aac_lc::decode_audio(&samples, 2).unwrap();
            assert!(sound.iter().any(|v| v.abs() > 0.001));
        }
    }
    let tags = mp4::read_mp4_metadata(path).unwrap();
    assert_eq!(tags.year, Some(1998), "{tags:?}");
    assert_eq!(tags.title.as_deref(), Some("Family album"));
    let bytes = mp4::top_level_box(path, b"moov").unwrap();
    let header = String::from_utf8_lossy(&bytes);
    assert!(header.contains("1998-03-14T12:30:00") && header.contains("1998-03-14, 1998-03-15"));
    let chapters = mp4::read_chapters(path).unwrap();
    assert_eq!(chapters.len(), 5);
    assert_eq!(chapters[1].label, "Original");
    assert_eq!(chapters[2].label, "LAKE TRIP");
    assert_eq!(chapters[3].start_ms, 260);
}

#[test]
fn camcorder_cli_recognizes_picture_text_and_retains_playable_media() {
    let tape = Tape::new();
    let source = tape.source();
    let untouched = fs::read(&source).unwrap();
    let scan = tape.scan(json!({"source":source}));
    readings(&scan);
    assert_eq!(
        scan["workers"],
        disc_library::memory_budget::host_cpu_cores()
    );
    let output = tape.0.join("indexed.mp4");
    let result = tape.ok(&[
        FLAG,
        "movie",
        &json!({"source":source,"output":output,"workers":3}).to_string(),
    ]);
    readings(&result);
    assert_eq!(result["workers_used"], 3);
    assert_eq!(result["chapters"], scan["chapters"]);
    assert_eq!(result["dates"], scan["dates"]);
    check_movie(&source, &output);
    assert_eq!(fs::read(&source).unwrap(), untouched);
    let serial = tape.scan(json!({"source":output,"workers":1}));
    assert_eq!(serial["titles"], result["titles"]);
    assert_eq!(serial["times"], result["times"]);
}

#[test]
fn camcorder_sidecars_saved_defaults_and_explicit_overrides() {
    let tape = Tape::new();
    let source = tape.source();
    tape.ok(&[
        "--settings-set",
        &format!(r#"{OP}={{"workers":1,"timestamp_regions":"top","chapter_source":"titles"}}"#),
    ]);
    tape.ok(&["--settings-set", &format!("{OP}.workers=450")]);
    let text = tape.0.join("chapters.txt");
    let v = tape.scan(json!({"source":source,"action":"chapters","output":text}));
    assert_eq!(v["workers"], 450);
    assert_eq!(v["workers_used"], 12);
    assert_eq!(v["dates"], json!([]));
    assert_eq!(v["chapters"].as_array().unwrap().len(), 2);
    assert_eq!(fs::read_to_string(&text).unwrap(),"CHAPTER01=00:00:00.100\nCHAPTER01NAME=LAKE TRIP\nCHAPTER02=00:00:00.340\nCHAPTER02NAME=SUNSET\n");
    let output = tape.0.join("metadata.json");
    let v=tape.scan(json!({"source":source,"action":"metadata","output":output,"timestamp_regions":"0,75,100,25;bottom",
        "chapter_source":"both","workers":2,"date_order":"mdy","min_hits":2}));
    readings(&v);
    assert_eq!(v["workers"], 2);
    readings(&fs::read_to_string(output).unwrap().parse().unwrap());
    let subs = tape.0.join("times.srt");
    let response = tape.scan(
        json!({"action":"subtitles","output":subs,"source":source,"timestamp_regions":"bottom",
        "title_regions":"off","write_dates":false,"sample_step":2,"min_hits":1}),
    );
    assert_eq!(response["metadata"], json!({}));
    assert_eq!(response["sampled_frames"], 6);
    let cues = fs::read_to_string(subs).unwrap();
    assert!(
        cues.contains("1998-03-14 12:30:00")
            && cues.contains("1998-03-15")
            && cues.contains("00:00:00,480"),
        "{cues}"
    );
    assert!(!cues.contains("SUNSET"));
}

#[test]
fn camcorder_scoped_input_validation_and_atomic_failures() {
    let tape = Tape::new();
    let source = tape.source();
    let output = tape.0.join("previous.mp4");
    fs::write(&output, b"existing destination").unwrap();
    let original = fs::read(&source).unwrap();
    for patch in [
        json!({"source":tape.0.join("missing.mp4")}),
        json!({"overwrite":false}),
        json!({"source":output}),
        json!({"output":source}),
        json!({"unknown":1}),
        json!({"min_hits":0}),
        json!({"sample_step":0}),
        json!({"date_order":"guess"}),
        json!({"min_confidence":101}),
        json!({"timestamp_regions":"10,99,40,25"}),
        json!({"title_regions":"off","timestamp_regions":"off"}),
        json!({"action":"analyze"}),
        json!({"min_hits":13}),
        json!({"workers":-2}),
    ] {
        let mut request =
            json!({"action":"movie","source":source,"output":output,"overwrite":true});
        request
            .as_object_mut()
            .unwrap()
            .extend(patch.as_object().unwrap().clone());
        tape.run(&[FLAG, &request.to_string()], false);
        assert_eq!(fs::read(&output).unwrap(), b"existing destination");
        assert_eq!(fs::read(&source).unwrap(), original);
    }
    for arg in [
        r#"={"overwrite":true}"#,
        r#"={"min_hits":0}"#,
        ".min_height=0",
        ".title_regions=middle_left",
    ] {
        tape.run(&["--settings-set", &format!("{OP}{arg}")], false);
    }
    assert!(!fs::read_dir(&tape.0).unwrap().any(|f| f
        .unwrap()
        .path()
        .extension()
        .is_some_and(|s| s == "part")));
    readings(&tape.scan(json!({"source":source})));
}

#[test]
fn camcorder_served_rpc_success_failure_and_unrelated_operation() {
    use movie_rpc::*;
    let tape = Tape::new();
    enable_mcp_settings(&tape.0);
    let (_server, port, key) = start_serve(&tape.0);
    let tools = rpc_call(port, &key, "tools/list", json!({}));
    let entry = tools["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == OP)
        .unwrap();
    assert_eq!(
        entry["inputSchema"]["properties"]["date_order"]["enum"],
        json!(["auto", "mdy", "dmy", "ymd"])
    );
    assert_eq!(entry["inputSchema"]["properties"]["min_hits"]["minimum"], 1);
    let output = tape.0.join("served.mp4");
    let result = tool_call(
        port,
        &key,
        OP,
        json!({"input":{"source":tape.source(),"action":"movie","output":output,"workers":2}}),
    );
    readings(&result);
    check_movie(&tape.source(), &output);
    let prior = fs::read(&output).unwrap();
    let refusal = rpc_reply(
        port,
        &key,
        "tools/call",
        json!({"name":OP,"arguments":{"source":tape.0.join("missing.mov"),"action":"movie","output":output,"overwrite":true}}),
    );
    assert!(refusal.to_string().contains("missing.mov"), "{refusal}");
    assert_eq!(fs::read(&output).unwrap(), prior);
    let other = tool_call(
        port,
        &key,
        "scene_cut",
        json!({"action":"analyze","source":tape.source()}),
    );
    assert_eq!(other["frames"], 12);
    let recovered = tool_call(
        port,
        &key,
        OP,
        json!({"source":tape.source(),"action":"analyze","workers":1}),
    );
    readings(&recovered);
    assert_eq!(recovered["chapters"], result["chapters"]);
}
