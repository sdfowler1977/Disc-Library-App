//! Exercise only the shipped program, its local RPC endpoint and owned codecs.
use disc_library::media_pipeline::{
    ac3,
    compute::ComputeTopology,
    h264::{H264EncoderConfig, RealH264Encoder},
    mp4::{self, AudioTrackSpec, Mp4Writer},
    types::{MarkerKind, MarkerSpan, MediaTags, MemoryPolicy},
};
use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const OP: &str = "scheduled_completion_actions";
const FLAG: &str = "--scheduled-completion-actions";

struct Scratch(PathBuf);
impl Scratch {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("completion-{tag}-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }

    fn command(&self) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        command
            .env("DISC_LIBRARY_DATA", &self.0)
            .current_dir(&self.0);
        command
    }

    fn cli(&self, args: &[&str]) -> Value {
        let output = self.command().args(args).output().unwrap();
        assert!(
            output.status.success(),
            "{args:?}: {} {}",
            String::from_utf8_lossy(&output.stderr),
            String::from_utf8_lossy(&output.stdout)
        );
        serde_json::from_slice(&output.stdout).unwrap()
    }

    fn fail(&self, args: &[&str]) -> String {
        let output = self.command().args(args).output().unwrap();
        assert!(
            !output.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&output.stdout)
        );
        String::from_utf8_lossy(&output.stderr).into_owned()
    }

    fn request(&self, value: Value) -> Value {
        self.cli(&[FLAG, &value.to_string()])
    }

    fn save_profile(&self) {
        self.cli(&["--conversion-profiles","save",r#"{"name":"review","profile":"edit","overrides":{"codec":"prores_422","detect_scenes":false,"sidecars":false}}"#]);
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn movie(path: &Path) {
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut cfg = H264EncoderConfig::new(64, 48, 25, 1200);
    cfg.use_cabac = false;
    let mut encoder = RealH264Encoder::with_config(cfg);
    let mut writer = Mp4Writer::create(
        path,
        64,
        48,
        25,
        &MediaTags::default(),
        &[MarkerSpan {
            start_ms: 0,
            end_ms: 120,
            kind: MarkerKind::Chapter,
            label: "Overture".into(),
        }],
    )
    .unwrap();
    writer.set_picture_rate(25, 1).unwrap();
    writer.set_video_config(encoder.avcc_record());
    let uv = [128; 32 * 24];
    for index in 0..4 {
        let y = [40 + index * 32; 64 * 48];
        let (frame, _) =
            encoder.encode_yuv420p(&topology, &y, &uv, &uv, u64::from(index) * 40000, true);
        writer
            .write_video_sample(&frame.avcc_sample, frame.keyframe)
            .unwrap();
    }
    let track = writer.add_audio(AudioTrackSpec::ac3("Mix", *b"eng", 48000, 2));
    let audio = ac3::generate_ac3_stream(5, ac3::Ac3Role::Main);
    for packet in ac3::split_syncframes(&audio).frames {
        writer.set_audio_frame_samples(track, 1536);
        writer.write_audio_sample(track, &packet).unwrap();
    }
    writer.finish().unwrap();
}

fn check_movie(path: &Path) -> Vec<u8> {
    let tracks = mp4::read_tracks(path).unwrap();
    let video = tracks.iter().find(|t| &t.handler == b"vide").unwrap();
    assert_eq!((video.width, video.height, video.sizes.len()), (64, 48, 4));
    assert_eq!(video.duration_ticks * 25, 4 * u64::from(video.timescale));
    let audio = tracks.iter().find(|t| &t.handler == b"soun").unwrap();
    assert_eq!((audio.channels, audio.sample_rate), (2, 48000));
    assert_eq!(audio.duration_ticks * 25, 4 * u64::from(audio.timescale));
    assert!(mp4::read_chapters(path)
        .unwrap()
        .iter()
        .any(|m| m.label == "Overture"));
    let samples = mp4::read_sample_range(
        &mut fs::File::open(path).unwrap(),
        audio,
        0..audio.sizes.len(),
    )
    .unwrap();
    assert!(samples.iter().any(|&s| s != 0));
    samples
}

#[test]
fn queue_converts_only_published_media_preserving_timing_audio_and_chapters() {
    let d = Scratch::new("batch");
    d.save_profile();
    let settings = d.cli(&["--settings-describe"]);
    assert!(settings
        .as_array()
        .unwrap()
        .iter()
        .any(|row| row["key"] == OP));
    d.cli(&[
        "--settings-set",
        r#"scheduled_completion_actions={"workers":1,"profile":"edit","confirmation_seconds":90}"#,
    ]);
    let source = d.0.join("input");
    let output = d.0.join("edits");
    let folder = d.0.join("copies");
    fs::create_dir(&source).unwrap();
    fs::create_dir(&output).unwrap();
    movie(&source.join("show.mp4"));
    fs::copy(source.join("show.mp4"), source.join("news.mp4")).unwrap();
    fs::write(output.join("unrelated.mov"), b"do not convert").unwrap();
    let result = d.cli(&[
        FLAG,
        "convert",
        &json!({"source":source,"output":output,
        "next_profile":"review","next_folder":folder,"workers":273})
        .to_string(),
    ]);
    assert_eq!(result["converted"], 2, "{result}");
    assert_eq!(result["workers"], 273);
    let after = &result["completion_result"];
    assert_eq!(after["state"], "completed");
    assert_eq!(after["power"], "none");
    assert_eq!(after["conversion"]["workers"], 273);
    assert_eq!(after["conversion"]["converted"], 2);
    assert_eq!(fs::read_dir(&folder).unwrap().count(), 2);
    for file in ["news.mov", "show.mov"] {
        assert!(check_movie(&output.join(file)) == check_movie(&folder.join(file)));
    }
    assert_eq!(
        fs::read(output.join("unrelated.mov")).unwrap(),
        b"do not convert"
    );
    assert!(d.cli(&[FLAG, "status"])["pending"].is_null());
}

#[test]
fn partial_queue_invalid_input_and_preferences_never_start_actions_or_replace_outputs() {
    let d = Scratch::new("failure");
    let source = d.0.join("input");
    fs::create_dir(&source).unwrap();
    movie(&source.join("good.mp4"));
    fs::write(source.join("invalid.mp4"), b"invalid media").unwrap();
    let output = d.0.join("edits");
    let folder = d.0.join("copies");
    let allocation = d.fail(&[
        FLAG,
        "convert",
        &json!({"source":source,"output":output,"workers":usize::MAX,
            "next_profile":"edit","next_folder":folder})
        .to_string(),
    ]);
    assert!(
        allocation.contains("allocate conversion workers"),
        "{allocation}"
    );
    assert!(!output.exists() && !folder.exists());
    let r = d.request(json!({"action":"convert","source":source,"output":output,
        "next_profile":"edit","next_folder":folder,"stop_outputs":true}));
    assert_eq!(
        (r["converted"].as_u64(), r["failed"].as_u64()),
        (Some(1), Some(1)),
        "{r}"
    );
    assert_eq!(r["completion_result"]["state"], "skipped");
    assert!(!folder.exists());
    let protected = output.join("good.mov");
    let bytes = fs::read(&protected).unwrap();
    for input in [
        source.join("missing.mp4"),
        source.join("invalid.mp4"),
        source.join("good.mp4"),
    ] {
        d.fail(&[
            FLAG,
            "convert",
            &json!({"source":input,"output":protected,"next_profile":"edit","next_folder":folder})
                .to_string(),
        ]);
        assert_eq!(fs::read(&protected).unwrap(), bytes);
        assert!(!folder.exists());
    }
    for plan in [
        json!({"power":"shutdown"}),
        json!({"power":"sleep","confirm_power":true,"confirmation_seconds":0}),
        json!({"confirm_power":true}),
        json!({"next_profile":"missing","next_folder":folder}),
        json!({"eject_drive":d.0.join("missing-drive")}),
        json!({"unknown_option":true}),
    ] {
        d.fail(&[
            "--convert",
            source.join("good.mp4").to_str().unwrap(),
            "new.mov",
            "--profile",
            "edit",
            "--completion",
            &plan.to_string(),
        ]);
        assert!(!d.0.join("new.mov").exists());
    }
    d.fail(&[
        "--settings-set",
        r#"scheduled_completion_actions={"power":"shutdown","confirm_power":true}"#,
    ]);
    assert!(d.cli(&[FLAG, "status"])["pending"].is_null());
    fs::create_dir(&folder).unwrap();
    fs::write(folder.join("new.mov"), b"protected").unwrap();
    let err = d.fail(&[
        "--convert",
        source.join("good.mp4").to_str().unwrap(),
        "new.mov",
        "--profile",
        "edit",
        "--completion",
        &json!({"next_profile":"edit","next_folder":folder}).to_string(),
    ]);
    assert!(err.contains("Follow-up"), "{err}");
    assert_eq!(fs::read(folder.join("new.mov")).unwrap(), b"protected");
    check_movie(&d.0.join("new.mov"));
}

#[test]
fn durable_schedules_handle_recurrence_cancellation_failure_and_exact_recording_bytes() {
    let d = Scratch::new("schedule");
    d.save_profile();
    let source = d.0.join("station.mp4");
    movie(&source);
    let folder = d.0.join("copies");
    let request = json!({"action":"schedule","source":source,"duration":120,"repeat_seconds":604800,
        "title":"Daily program","next_profile":"review","next_folder":folder,"workers":4});
    let scheduled = d.request(request);
    let id = scheduled["job"]["id"].clone();
    let missing = d.request(
        json!({"action":"schedule","source":d.0.join("missing.mp4"),"duration":120,
        "next_profile":"review","next_folder":d.0.join("failed")}),
    );
    let result = d.request(json!({"action":"run_due","workers":291}));
    assert_eq!(result["failed"], 1, "{result}");
    assert_eq!(result["completion_failures"], 0, "{result}");
    assert_eq!(result["workers"], 291);
    let jobs = result["jobs"].as_array().unwrap();
    let job = jobs.iter().find(|j| j["id"] == id).unwrap();
    assert_eq!(job["state"], "completed", "{job}");
    let path = Path::new(job["output"]["path"].as_str().unwrap());
    assert_eq!(fs::read(path).unwrap(), fs::read(source).unwrap());
    let next = &job["completion_result"]["conversion"];
    assert_eq!(next["converted"], 1, "{job}");
    check_movie(Path::new(next["outputs"][0]["media"].as_str().unwrap()));
    let failed = jobs
        .iter()
        .find(|j| j["id"] == missing["job"]["id"])
        .unwrap();
    assert_eq!(failed["state"], "failed");
    assert!(failed.get("completion_result").is_none() && !d.0.join("failed").exists());
    let all = d.cli(&[FLAG, "jobs"]);
    let recurring = all["jobs"]
        .as_array()
        .unwrap()
        .iter()
        .find(|j| j["state"] == "scheduled")
        .unwrap();
    assert_eq!(recurring["completion"], scheduled["job"]["completion"]);
    assert!(recurring.get("completion_result").is_none());
    let cancelled = d.request(json!({"action":"cancel_recording","id":recurring["id"]}));
    assert_eq!(cancelled["job"]["state"], "cancelled");
    assert_eq!(d.cli(&[FLAG, "run_due"])["jobs"], json!([]));
    assert_eq!(
        d.request(json!({"action":"jobs","id":id}))["jobs"][0]["completion_result"],
        job["completion_result"]
    );
}

#[cfg(target_os = "linux")]
#[test]
fn changed_disc_refuses_eject_and_preserves_the_finished_recording() {
    let d = Scratch::new("disc-change");
    let source = d.0.join("program.mp4");
    movie(&source);
    let mount = d.0.join("disc");
    let index = mount.join("VIDEO_TS/VIDEO_TS.IFO");
    fs::create_dir_all(index.parent().unwrap()).unwrap();
    fs::write(&index, b"initial disc").unwrap();
    let run = |request: Value| {
        let output = d
            .command()
            .env("DISC_MOUNTS", &mount)
            .args([FLAG, &request.to_string()])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice::<Value>(&output.stdout).unwrap()
    };
    let status = run(json!({"action":"status"}));
    assert!(status["drives"].as_array().unwrap().contains(&json!(mount)));
    run(json!({"action":"schedule","source":source,"duration":120,"eject_drive":mount}));
    fs::write(&index, b"replacement disc").unwrap();
    let result = run(json!({"action":"run_due"}));
    assert_eq!(result["failed"], 0, "{result}");
    assert_eq!(result["completion_failures"], 1);
    let job = &result["jobs"][0];
    assert_eq!(job["state"], "completed");
    assert_eq!(
        job["completion_result"]["error"],
        "Disc changed before eject"
    );
    assert_eq!(
        fs::read(job["output"]["path"].as_str().unwrap()).unwrap(),
        fs::read(source).unwrap()
    );
    assert_eq!(run(json!({"action":"run_due"}))["jobs"], json!([]));
}

struct OwnedChild(Child);
impl Drop for OwnedChild {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

struct Rpc {
    _server: OwnedChild,
    addr: String,
    key: String,
}

impl Rpc {
    fn start(d: &Scratch) -> Self {
        let mut settings = [""; 16];
        settings[9] = "true";
        fs::write(d.0.join("settings"), settings.join("\n")).unwrap();
        fs::write(
            d.0.join("capture-scenes"),
            json!({"version":1,"active":0,"scenes":[{
                "name":"Main","width":128,"height":96,"layers":[
                    {"name":"Background","source":{"kind":"color","id":"204080"}}
                ]
            }]})
            .to_string(),
        )
        .unwrap();
        fs::write(
            d.0.join("studio.json"),
            json!({"overrides":{
                "output.replay_buffer_enabled":false,"video.fps_num":15,"video.fps_den":1,
                "audio.desktop_device_1":"Disabled","audio.mic_device_1":"Disabled",
                "stream.scheduler_poll_secs":1
            }})
            .to_string(),
        )
        .unwrap();
        let addr = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap();
        let mut child = OwnedChild(
            d.command()
                .args(["--serve", &addr.port().to_string()])
                .stdout(Stdio::piped())
                .spawn()
                .unwrap(),
        );
        let mut banner = String::new();
        BufReader::new(child.0.stdout.take().unwrap())
            .read_line(&mut banner)
            .unwrap();
        assert_eq!(banner.trim(), format!("http://{addr}/mcp"));
        let key = fs::read_to_string(d.0.join("server.key"))
            .unwrap()
            .trim()
            .to_owned();
        Self {
            _server: child,
            addr: addr.to_string(),
            key,
        }
    }

    fn raw(&self, method: &str, params: Value) -> Value {
        let body = json!({"jsonrpc":"2.0","id":1,"method":method,"params":params}).to_string();
        let mut socket = TcpStream::connect(&self.addr).unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(90)))
            .unwrap();
        write!(socket,"POST /mcp HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            self.addr,self.key,body.len()).unwrap();
        let mut reply = String::new();
        socket.read_to_string(&mut reply).unwrap();
        serde_json::from_str(reply.split_once("\r\n\r\n").unwrap().1).unwrap()
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        let response = self.raw("tools/call", json!({"name":name,"arguments":arguments}));
        assert_eq!(response["result"]["isError"], false, "{response}");
        response["result"]["structuredContent"].clone()
    }

    fn wait(&self, mut poll: impl FnMut() -> Option<Value>) -> Value {
        let start = Instant::now();
        loop {
            if let Some(value) = poll() {
                return value;
            }
            assert!(
                start.elapsed() < Duration::from_secs(60),
                "operation did not complete"
            );
            thread::sleep(Duration::from_millis(100));
        }
    }
}

#[test]
fn served_rpc_stops_live_capture_only_after_success_and_keeps_unrelated_operations_available() {
    let d = Scratch::new("served");
    let source = d.0.join("show.mp4");
    movie(&source);
    d.save_profile();
    let server = Rpc::start(&d);
    let catalog = server.raw("tools/list", json!({}));
    let tool = catalog["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == OP)
        .unwrap();
    assert_eq!(
        tool["inputSchema"]["properties"]["power"]["enum"],
        json!(["none", "sleep", "shutdown"])
    );
    server.call("source_switch", json!({"kind":"media","id":source}));
    server.call("capture_start", json!({"name":"session"}));
    thread::sleep(Duration::from_millis(450));
    let output = d.0.join("edit.mov");
    let bad = server.raw(
        "tools/call",
        json!({"name":OP,"arguments":{
            "action":"convert","source":d.0.join("missing.mp4"),"output":output,"stop_outputs":true
        }}),
    );
    assert!(bad.to_string().contains("Source does not exist"), "{bad}");
    assert!(!output.exists());
    assert_eq!(
        server.call("studio_status", json!({}))["capture"]["running"],
        true
    );
    let converted = server.call(
        OP,
        json!({"input":{"action":"convert","source":source,
        "output":output,"profile":"review","stop_outputs":true}}),
    );
    let stopped = &converted["completion_result"]["outputs"];
    assert_eq!(stopped["stopped"], 1, "{converted}");
    assert_eq!(
        server.call("studio_status", json!({}))["capture"]["running"],
        false
    );
    assert!(
        fs::metadata(stopped["receipts"][0]["output"].as_str().unwrap())
            .unwrap()
            .len()
            > 0
    );
    check_movie(&output);
    assert_eq!(
        server.call(
            "conversion_profiles",
            json!({"action":"load","profile":"review"})
        )["profile"]["codec"],
        "prores_422"
    );
    let connection = d.0.join("runtime_server.connection");
    assert!(d.cli(&[
        "--studio",
        connection.to_str().unwrap(),
        OP,
        r#"{"action":"status"}"#
    ])["pending"]
        .is_null());
    // A separate CLI process should find the existing local studio too.
    server.call("capture_start", json!({"name":"second-session"}));
    thread::sleep(Duration::from_millis(450));
    let second = d.cli(&[
        "--convert",
        source.to_str().unwrap(),
        "another.mov",
        "--profile",
        "review",
        "--completion",
        r#"{"stop_outputs":true}"#,
    ]);
    assert_eq!(
        second["completion_result"]["outputs"]["stopped"], 1,
        "{second}"
    );
    assert_eq!(
        server.call("studio_status", json!({}))["capture"]["running"],
        false
    );
    check_movie(&d.0.join("another.mov"));

    let nested = server.call(
        "conversion_profiles",
        json!({
            "action":"apply", "profile":"review", "source":source, "output":d.0.join("nested.mov"),
            "completion":{"next_profile":"review", "next_folder":d.0.join("nested")}
        }),
    );
    assert_eq!(
        nested["completion_result"]["conversion"]["converted"], 1,
        "{nested}"
    );
    check_movie(&d.0.join("nested/nested.mov"));
}

#[test]
fn served_scheduler_completes_without_manual_run_and_power_cancels_across_processes() {
    let d = Scratch::new("timer");
    d.save_profile();
    let source = d.0.join("program.mp4");
    movie(&source);
    let server = Rpc::start(&d);
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let created = server.call(
        OP,
        json!({"action":"schedule","source":source,"duration":120,
        "start":now+1,"next_profile":"review","next_folder":d.0.join("recorded")}),
    );
    let id = &created["job"]["id"];
    let completed = server.wait(|| {
        let rows = server.call(OP, json!({"action":"jobs","id":id}));
        let job = &rows["jobs"][0];
        assert_ne!(job["state"], "failed", "{job}");
        job.get("completion_result").map(|_| job.clone())
    });
    assert_eq!(
        completed["completion_result"]["state"], "completed",
        "{completed}"
    );
    let named = &completed["completion_result"]["conversion"]["outputs"][0]["media"];
    check_movie(Path::new(named.as_str().unwrap()));
    let timed = server.call(
        "radio_catalog",
        json!({
            "action":"schedule","source":source,"duration":120,
            "completion":{"power":"sleep","confirm_power":true,"confirmation_seconds":86400}
        }),
    );
    let pending = server.wait(|| {
        let status = server.call(OP, json!({"action":"status"}));
        status["pending"]
            .is_object()
            .then(|| status["pending"].clone())
    });
    let cancelled = d.request(json!({"action":"cancel_power","request_id":pending["id"]}));
    assert_eq!(cancelled["state"], "cancelled");
    let job = server.wait(|| {
        let rows = server.call(OP, json!({"action":"jobs","id":timed["job"]["id"]}));
        let job = &rows["jobs"][0];
        job.get("completion_result").map(|_| job.clone())
    });
    assert_eq!(job["completion_result"]["state"], "cancelled");
    assert_eq!(
        fs::read(job["output"]["path"].as_str().unwrap()).unwrap(),
        fs::read(&source).unwrap()
    );
    for power in ["sleep", "shutdown"] {
        let output = d.0.join(format!("{power}.mov"));
        let args = json!({"action":"convert","source":source,"output":output,"profile":"review",
            "power":power,"confirm_power":true,"confirmation_seconds":86400});
        let mut command = OwnedChild(
            d.command()
                .args([FLAG, &args.to_string()])
                .stdout(Stdio::piped())
                .spawn()
                .unwrap(),
        );
        let pending = server.wait(|| {
            assert!(command.0.try_wait().unwrap().is_none());
            let status = server.call(OP, json!({"action":"status"}));
            status["pending"]
                .is_object()
                .then(|| status["pending"].clone())
        });
        assert_eq!(pending["power"], power);
        assert!(pending["remaining_seconds"].as_u64().unwrap() > 0);
        assert_eq!(d.cli(&[FLAG, "status"])["pending"]["id"], pending["id"]);
        let before = fs::read(&output).unwrap();
        let cancelled = server.call(
            OP,
            json!({"action":"cancel_power","request_id":pending["id"]}),
        );
        assert_eq!(cancelled["state"], "cancelled");
        let mut report = String::new();
        command
            .0
            .stdout
            .take()
            .unwrap()
            .read_to_string(&mut report)
            .unwrap();
        assert!(command.0.wait().unwrap().success());
        let report: Value = serde_json::from_str(&report).unwrap();
        assert_eq!(report["completion_result"]["state"], "cancelled");
        assert_eq!(fs::read(&output).unwrap(), before);
        check_movie(&output);
        assert!(server.call(OP, json!({"action":"status"}))["pending"].is_null());
    }
}

#[test]
fn interrupted_post_publication_completion_resumes_without_rerecording_or_replaying_power() {
    let d = Scratch::new("resume-after-publish");
    d.save_profile();
    let source = d.0.join("broadcast.mp4");
    movie(&source);

    // 1. Simulate a process crash immediately after publication ("completing" state)
    //    and a legacy pre-fix crash ("completed" state with completion_result = None),
    //    both with elapsed recording windows (start = 1) and an unreachable source URL
    //    so any attempt to re-record would fail or mark the job missed.
    let folder_a = d.0.join("resumed-a");
    let folder_b = d.0.join("resumed-b");
    let folder_c = d.0.join("resumed-c");
    let base_start = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs()
        + 10;
    let sched_a = d.request(json!({
        "action": "schedule",
        "source": source,
        "start": base_start,
        "duration": 120,
        "repeat_seconds": 604800,
        "title": "Interrupted completing job",
        "next_profile": "review",
        "next_folder": folder_a,
        "power": "sleep",
        "confirm_power": true,
        "confirmation_seconds": 86400
    }));
    let sched_b = d.request(json!({
        "action": "schedule",
        "source": source,
        "start": base_start + 10,
        "duration": 120,
        "title": "Legacy completed without result",
        "next_profile": "review",
        "next_folder": folder_b
    }));
    let sched_c = d.request(json!({
        "action": "schedule",
        "source": source,
        "start": base_start + 20,
        "duration": 120,
        "title": "Checkpointed partial completion",
        "next_profile": "review",
        "next_folder": folder_c,
        "power": "shutdown",
        "confirm_power": true,
        "confirmation_seconds": 86400
    }));

    // Run once to produce real published recordings, then rewind the catalog to
    // simulate crashes between publication and final completion_result persistence.
    let jobs_before = d.cli(&[FLAG, "jobs"]);
    let catalog = PathBuf::from(jobs_before["catalog_path"].as_str().unwrap());
    let recordings_dir = d.0.join("radio").join("Recordings");
    fs::create_dir_all(&recordings_dir).unwrap();
    let media_a = recordings_dir.join("published-a.mp4");
    let media_b = recordings_dir.join("published-b.mp4");
    let media_c = recordings_dir.join("published-c.mp4");
    fs::copy(&source, &media_a).unwrap();
    fs::copy(&source, &media_b).unwrap();
    fs::copy(&source, &media_c).unwrap();
    let size = fs::metadata(&source).unwrap().len();

    // Pre-populate folder_c with the already-converted file to verify that a
    // checkpointed conversion step is reused rather than failing on collision.
    fs::create_dir_all(&folder_c).unwrap();
    let pre_converted = d.cli(&[
        "--convert",
        media_c.to_str().unwrap(),
        folder_c.join("published-c.mov").to_str().unwrap(),
        "--profile",
        "review",
    ]);
    assert!(folder_c.join("published-c.mov").is_file());

    let id_a = sched_a["job"]["id"].as_u64().unwrap();
    let id_b = sched_b["job"]["id"].as_u64().unwrap();
    let id_c = sched_c["job"]["id"].as_u64().unwrap();
    let mut data: Value = serde_json::from_slice(&fs::read(&catalog).unwrap()).unwrap();
    for job in data["jobs"].as_array_mut().unwrap() {
        let id = job["id"].as_u64().unwrap();
        job["start"] = json!(1);
        job["entry"]["url"] = json!("file:///missing-after-publish");
        job["attempt"] = json!("resumetoken");
        if id == id_a {
            job["state"] = json!("completing");
            job["output"] = json!({"path": media_a, "bytes": size, "segments": 1, "station": "Broadcast", "titles": []});
            job.as_object_mut().unwrap().remove("completion_result");
        } else if id == id_b {
            job["state"] = json!("completed");
            job["output"] = json!({"path": media_b, "bytes": size, "segments": 1, "station": "Broadcast", "titles": []});
            job.as_object_mut().unwrap().remove("completion_result");
        } else if id == id_c {
            job["state"] = json!("completing");
            job["output"] = json!({"path": media_c, "bytes": size, "segments": 1, "station": "Broadcast", "titles": []});
            job["completion_progress"] = json!({
                "next_profile": "review",
                "conversion": {
                    "converted": 1,
                    "failed": 0,
                    "workers": 1,
                    "outputs": [pre_converted],
                    "errors": []
                }
            });
            job.as_object_mut().unwrap().remove("completion_result");
        }
    }
    let job_count_before = data["jobs"].as_array().unwrap().len();
    fs::write(&catalog, data.to_string()).unwrap();

    // Resume via run_due: all three jobs must complete without re-recording,
    // without marking missed, without duplicating successors, and without replaying power.
    let resumed = d.request(json!({"action": "run_due"}));
    assert_eq!(resumed["failed"], 0, "{resumed}");
    assert_eq!(resumed["completion_failures"], 0, "{resumed}");
    let jobs = resumed["jobs"].as_array().unwrap();
    assert_eq!(jobs.len(), 3, "{resumed}");

    let res_a = jobs.iter().find(|j| j["id"] == id_a).unwrap();
    assert_eq!(res_a["state"], "completed", "{res_a}");
    assert_eq!(res_a["completion_result"]["state"], "cancelled", "{res_a}");
    assert!(res_a["completion_result"]["reason"]
        .as_str()
        .unwrap_or_default()
        .contains("not replayed"));
    assert_eq!(res_a["completion_result"]["conversion"]["converted"], 1);
    check_movie(Path::new(
        res_a["completion_result"]["conversion"]["outputs"][0]["media"]
            .as_str()
            .unwrap(),
    ));

    let res_b = jobs.iter().find(|j| j["id"] == id_b).unwrap();
    assert_eq!(res_b["state"], "completed", "{res_b}");
    assert_eq!(res_b["completion_result"]["state"], "completed", "{res_b}");
    assert_eq!(res_b["completion_result"]["conversion"]["converted"], 1);
    check_movie(Path::new(
        res_b["completion_result"]["conversion"]["outputs"][0]["media"]
            .as_str()
            .unwrap(),
    ));

    let res_c = jobs.iter().find(|j| j["id"] == id_c).unwrap();
    assert_eq!(res_c["state"], "completed", "{res_c}");
    assert_eq!(res_c["completion_result"]["state"], "cancelled", "{res_c}");
    assert_eq!(res_c["completion_result"]["conversion"]["converted"], 1);
    check_movie(&folder_c.join("published-c.mov"));

    // No power countdown may be armed on recovery, no duplicate successor created,
    // and another run_due is a clean no-op.
    assert!(d.cli(&[FLAG, "status"])["pending"].is_null());
    assert_eq!(d.cli(&[FLAG, "jobs"])["total"], job_count_before);
    assert_eq!(d.cli(&[FLAG, "run_due"])["jobs"], json!([]));

    // 2. Verify the background scheduler in --serve also automatically resumes a
    //    durable "completing" job on startup without manual run_due.
    let folder_bg = d.0.join("resumed-bg");
    let sched_bg = d.request(json!({
        "action": "schedule",
        "source": source,
        "duration": 120,
        "title": "Background resumed completing job",
        "next_profile": "review",
        "next_folder": folder_bg
    }));
    let id_bg = sched_bg["job"]["id"].as_u64().unwrap();
    let media_bg = recordings_dir.join("published-bg.mp4");
    fs::copy(&source, &media_bg).unwrap();
    let mut data: Value = serde_json::from_slice(&fs::read(&catalog).unwrap()).unwrap();
    for job in data["jobs"].as_array_mut().unwrap() {
        if job["id"] == id_bg {
            job["state"] = json!("completing");
            job["start"] = json!(1);
            job["entry"]["url"] = json!("file:///missing-bg-source");
            job["attempt"] = json!("bgresumetoken");
            job["output"] = json!({"path": media_bg, "bytes": size, "segments": 1, "station": "Broadcast", "titles": []});
            job.as_object_mut().unwrap().remove("completion_result");
        }
    }
    fs::write(&catalog, data.to_string()).unwrap();

    let server = Rpc::start(&d);
    let bg_done = server.wait(|| {
        let rows = server.call(OP, json!({"action": "jobs", "id": id_bg}));
        let job = &rows["jobs"][0];
        assert_ne!(job["state"], "failed", "{job}");
        assert_ne!(job["state"], "missed", "{job}");
        (job["state"] == "completed" && job.get("completion_result").is_some())
            .then(|| job.clone())
    });
    assert_eq!(bg_done["completion_result"]["state"], "completed", "{bg_done}");
    check_movie(Path::new(
        bg_done["completion_result"]["conversion"]["outputs"][0]["media"]
            .as_str()
            .unwrap(),
    ));
}
