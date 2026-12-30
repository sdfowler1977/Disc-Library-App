//! The only executables exercised are the shipped command and its server.
#[path = "support/camcorder.rs"]
mod camcorder;
#[path = "support/camcorder_stress.rs"]
mod camcorder_stress;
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
        let tape = Self::directory();
        camcorder::movie(&tape.source());
        tape
    }
    fn directory() -> Self {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("bloat/tmp");
        fs::create_dir_all(&root).unwrap();
        let path = root.join(format!(
            "camcorder-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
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
fn camcorder_movie_choices_repeat_safely_and_respect_worker_policy() {
    let tape = Tape::new();
    tape.ok(&["--settings-set", "memory_budget.mode=yolo"]);
    let source = tape.source();
    let dated = tape.0.join("dates.mp4");
    let report = tape.scan(json!({
        "source":source, "action":"movie", "output":dated, "chapter_source":"none"
    }));
    assert_eq!(
        report["workers"],
        disc_library::memory_budget::host_cpu_cores()
    );
    assert_eq!(report["chapters"], json!([]));
    assert_eq!(mp4::read_mp4_metadata(&dated).unwrap().year, Some(1998));
    assert_eq!(mp4::read_chapters(&dated).unwrap().len(), 1);
    let indexed = tape.0.join("index.mp4");
    fs::write(&indexed, b"earlier file").unwrap();
    let report = tape.scan(json!({
        "source": dated, "action":"movie", "output":indexed, "overwrite":true,
        "write_dates":false, "workers":2
    }));
    assert_eq!(report["metadata"], json!({}));
    assert_eq!(report["workers_used"], 2);
    check_movie(&source, &indexed);

    // The source now has a trailing movie header, an existing date list
    // and chapters at each detection. Repeated export must not grow them.
    let repeated = tape.0.join("repeat.mp4");
    readings(&tape.scan(json!({
        "source":indexed, "action":"movie", "output":repeated, "workers":1
    })));
    check_movie(&source, &repeated);
    assert_eq!(fs::read(&repeated).unwrap(), fs::read(&indexed).unwrap());

    let titles = tape.0.join("titles.mp4");
    tape.scan(json!({
        "source":source, "action":"movie", "output":titles,
        "chapter_source":"titles", "write_dates":false
    }));
    assert_eq!(
        mp4::read_mp4_metadata(&titles).unwrap().year,
        mp4::read_mp4_metadata(&source).unwrap().year
    );
    let chapters = mp4::read_chapters(&titles).unwrap();
    assert_eq!(
        chapters
            .iter()
            .map(|v| v.label.as_str())
            .collect::<Vec<_>>(),
        ["Original", "LAKE TRIP", "SUNSET"]
    );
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

// Uncompressed, bottom-up 24-bit AVI. A colour-only stamp remains legible
// even when the moving picture and lettering have similar brightness.
fn colour_tape(path: &Path) {
    const W: usize = 320;
    const H: usize = 240;
    const FRAME: usize = W * H * 3;
    const COUNT: usize = 12;
    fn chunk(kind: &[u8; 4], bytes: &[u8]) -> Vec<u8> {
        assert_eq!(bytes.len() % 2, 0);
        [kind.as_slice(), &(bytes.len() as u32).to_le_bytes(), bytes].concat()
    }
    fn fields<const N: usize>(entries: &[(usize, usize)]) -> [u8; N] {
        let mut bytes = [0; N];
        for &(i, value) in entries {
            bytes[i..i + 4].copy_from_slice(&(value as u32).to_le_bytes());
        }
        bytes
    }
    let main = fields::<56>(&[
        (0, 40_000),
        (4, FRAME * 25),
        (16, COUNT),
        (24, 1),
        (28, FRAME),
        (32, W),
        (36, H),
    ]);
    let mut stream = fields::<56>(&[
        (20, 1),
        (24, 25),
        (32, COUNT),
        (36, FRAME),
        (40, u32::MAX as usize),
    ]);
    stream[..8].copy_from_slice(b"vidsDIB ");
    stream[52..54].copy_from_slice(&(W as u16).to_le_bytes());
    stream[54..].copy_from_slice(&(H as u16).to_le_bytes());
    let bitmap = fields::<40>(&[(0, 40), (4, W), (8, H), (12, (24 << 16) + 1), (20, FRAME)]);
    let stream_list = [
        b"strl".to_vec(),
        chunk(b"strh", &stream),
        chunk(b"strf", &bitmap),
    ]
    .concat();
    let header = [
        b"hdrl".to_vec(),
        chunk(b"avih", &main),
        chunk(b"LIST", &stream_list),
    ]
    .concat();
    let mut movie = b"movi".to_vec();
    for frame in 0..COUNT {
        let mut pixels = (0..W * H)
            .flat_map(|i| {
                let level = 40 + ((i % W + (i / W) * 2 + frame * 4) % 180) as u8;
                [level; 3]
            })
            .collect::<Vec<_>>();
        let mut stamp = |label: &str, x: usize, y: usize, bgr: [u8; 3]| {
            let mut pen = x;
            for ch in label.chars() {
                let (rows, advance) = disc_library::ui_font::glyph_6x9(ch);
                for dy in 0..27 {
                    for dx in 0..15 {
                        if rows[dy / 3] & (32 >> (dx / 3)) != 0 {
                            let p = 3 * ((H - 1 - y - dy) * W + pen + dx);
                            pixels[p..p + 3].copy_from_slice(&bgr);
                        }
                    }
                }
                pen += 3 * advance as usize;
            }
        };
        if frame < 2 {
            stamp("JAN. 18 '92", 24, 176, [13, 165, 248]);
            stamp("3:25:17 PM", 24, 207, [12, 225, 34]);
        } else if (4..=6).contains(&frame) {
            stamp("REUNION", 90, 102, [15, 235, 242]);
        } else if frame >= 9 {
            stamp("04/05/93", 64, 182, [13, 165, 248]);
        }
        movie.extend(chunk(b"00db", &pixels));
    }
    let body = [
        b"AVI ".to_vec(),
        chunk(b"LIST", &header),
        chunk(b"LIST", &movie),
    ]
    .concat();
    fs::write(path, chunk(b"RIFF", &body)).unwrap();
}

#[test]
fn camcorder_colour_flash_avi_and_ambiguous_tape_order() {
    let tape = Tape::directory();
    let source = tape.0.join("flash.avi");
    colour_tape(&source);
    let mut request = json!({
        "source":source,"timestamp_regions":"0,65,100,35", "title_regions":"0,25,100,40",
        "polarity":"light","min_height":14,"threshold":190,"min_confidence":92,
        "contrast":55,"min_letters":5,"year_start":1970,"gap_samples":0,"workers":3
    });
    let report = tape.scan(request.clone());
    assert_eq!(report["frames"], 12, "{report}");
    assert_eq!(
        report["metadata"]["recording_date"], "1992-01-18",
        "{report}"
    );
    assert_eq!(report["metadata"]["recording_time"], "15:25:17", "{report}");
    assert_eq!(report["dates"][0]["end_ms"], 80);
    assert_eq!(report["titles"][0]["value"], "REUNION", "{report}");
    assert_eq!(report["chapters"][1]["start_ms"], 160);
    assert_eq!(report["chapters"][2]["start_ms"], 360);
    assert_eq!(report["dates"][1]["value"], "1993-05-04");
    assert_eq!(report["estimated_date_order"], true);
    request["date_order"] = json!("mdy");
    request["min_hits"] = json!(3);
    let explicit = tape.scan(request);
    assert_eq!(
        explicit["metadata"]["recording_dates"],
        json!(["1993-04-05"])
    );
    assert_eq!(explicit["estimated_date_order"], false);
}

#[test]
fn camcorder_e2e_varied_fonts_interlacing_blur_scaling_and_lossy_h264() {
    let tape = Tape::directory();
    let source = tape.0.join("archival_varied.mp4");
    camcorder_stress::varied_degraded_movie(&source);
    let output = tape.0.join("archival_indexed.mp4");
    let untouched = fs::read(&source).unwrap();

    let report = tape.scan(json!({
        "source": source,
        "action": "movie",
        "output": output,
        "title_regions": "off",
        "deinterlace": "auto",
        "sharpen": "auto",
        "binarization": "auto",
        "min_hits": 2,
        "workers": 2
    }));
    assert_eq!(report["frames"], 12, "{report}");
    assert_eq!(
        report["metadata"]["recording_dates"],
        json!(["1992-01-18", "1997-06-15", "2001-04-23", "1998-03-14"]),
        "{report}"
    );
    assert_eq!(report["metadata"]["recording_date"], "1992-01-18", "{report}");
    assert_eq!(report["metadata"]["recording_time"], "14:25:08", "{report}");
    let clocks: Vec<&str> = report["times"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v["value"].as_str().unwrap())
        .collect();
    assert_eq!(clocks, ["14:25:08", "11:20:43", "18:42:09"], "{report}");
    assert_eq!(fs::read(&source).unwrap(), untouched);

    let chapters = mp4::read_chapters(&output).unwrap();
    let labels: Vec<&str> = chapters.iter().map(|c| c.label.as_str()).collect();
    assert!(
        labels.contains(&"1997-06-15")
            && labels.contains(&"2001-04-23")
            && labels.contains(&"1998-03-14"),
        "{labels:?}"
    );
    let tags = mp4::read_mp4_metadata(&output).unwrap();
    assert_eq!(tags.year, Some(1992), "{tags:?}");
    let tracks = mp4::read_tracks(&output).unwrap();
    assert_eq!(tracks.len(), 2);
}

#[test]
fn camcorder_e2e_unstamped_noise_zero_false_positives_and_runtime_controls() {
    use movie_rpc::*;
    let tape = Tape::directory();
    let source = tape.0.join("unstamped_noise.mp4");
    camcorder_stress::unstamped_noise_movie(&source);

    let report = tape.scan(json!({
        "source": source,
        "action": "analyze",
        "title_regions": "off",
        "deinterlace": "bob",
        "sharpen": "strong",
        "binarization": "adaptive",
        "min_hits": 2
    }));
    assert_eq!(report["frames"], 8, "{report}");
    assert_eq!(report["dates"], json!([]), "{report}");
    assert_eq!(report["times"], json!([]), "{report}");
    assert_eq!(report["chapters"], json!([]), "{report}");

    // Validate new runtime controls across CLI, settings, and served RPC schema.
    for bad in [
        json!({"source": source, "deinterlace": "invalid_mode"}),
        json!({"source": source, "sharpen": "extreme"}),
        json!({"source": source, "binarization": "magic"}),
    ] {
        tape.run(&[FLAG, &bad.to_string()], false);
    }
    tape.ok(&["--settings-set", &format!("{OP}.deinterlace=bob")]);
    tape.ok(&["--settings-set", &format!("{OP}.sharpen=light")]);
    tape.ok(&["--settings-set", &format!("{OP}.binarization=adaptive")]);
    tape.run(&["--settings-set", &format!("{OP}.deinterlace=bad")], false);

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
        entry["inputSchema"]["properties"]["deinterlace"]["enum"],
        json!(["auto", "off", "top_field", "bottom_field", "bob"])
    );
    assert_eq!(
        entry["inputSchema"]["properties"]["sharpen"]["enum"],
        json!(["auto", "off", "light", "strong"])
    );
    assert_eq!(
        entry["inputSchema"]["properties"]["binarization"]["enum"],
        json!(["auto", "global", "adaptive"])
    );
}
