//! The Stream Deck RPC harness.
//!
//! Drives the Studio RPC surface of the `--serve` mode against a spawned
//! server, exactly as the external Stream Deck plugin spec under
//! integrations/stream-deck-plugin describes: the handshake, the tool and
//! resource catalogs, the capture start and stop paths, scene and source
//! switching, the audio mixer, the encode profile, replay saves from 30
//! seconds up past an hour with canvas resize, the export digest, a playbook
//! run, the structured event stream and the auth rejection.
//!
//! Capture uses a generated MPEG-2 file and the software recording path.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use serde_json::{json, Value as V};
use sha2::{Digest, Sha256};

#[path = "support/transition_frames.rs"]
mod transition_frames;

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

/// A fresh data folder inside the target directory, named by a counter so
/// two runs never collide.
fn scratch(label: &str) -> PathBuf {
    let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("bloat/tmp")
        .join("stream-deck-harness-scratch")
        .join(format!("{label}-{}-{seq}", std::process::id()));
    fs::create_dir_all(&path).expect("the scratch folder is created");
    path
}

/// The settings file the server reads at start: line-based, and the tenth
/// line is the MCP switch this harness turns on.
fn seed_settings(data: &Path) {
    let settings =
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n";
    fs::write(data.join("settings"), settings).expect("the settings file is written");
    // Exercise a user-selected track count, gain range and replay window.
    let settings = json!({"overrides": {
        "studio.audio_tracks": 8,
        "studio.replay_min_seconds": 30,
        "studio.replay_max_seconds": 86400,
        "studio_audio_mixer": r#"{"minimum_gain_db":-60,"maximum_gain_db":24}"#
    }});
    fs::write(data.join("studio.json"), settings.to_string()).unwrap();
    let mut wave = b"RIFF".to_vec();
    wave.extend_from_slice(&1636u32.to_le_bytes());
    wave.extend_from_slice(b"WAVEfmt ");
    wave.extend_from_slice(&16u32.to_le_bytes());
    wave.extend_from_slice(&[1, 0, 1, 0]);
    wave.extend_from_slice(&8000u32.to_le_bytes());
    wave.extend_from_slice(&16000u32.to_le_bytes());
    wave.extend_from_slice(&[2, 0, 16, 0]);
    wave.extend_from_slice(b"data");
    wave.extend_from_slice(&1600u32.to_le_bytes());
    for i in 0..800i16 {
        wave.extend_from_slice(&((i % 40 - 20) * 500).to_le_bytes());
    }
    fs::write(data.join("audio.wav"), wave).unwrap();
}

/// One free loopback port, taken and released for the server to bind.
fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a free port is found");
    listener.local_addr().expect("the port is reported").port()
}

/// The spawned server, its address, its bearer key and its data folder.
struct Harness {
    port: u16,
    key: String,
    data: PathBuf,
    child: Child,
    stderr_drain: Option<std::thread::JoinHandle<Vec<u8>>>,
}

impl Harness {
    fn start(label: &str) -> Harness {
        let data = scratch(label);
        seed_settings(&data);
        let port = free_port();
        let mut child = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .arg("--serve")
            .arg(port.to_string())
            .env("DISC_LIBRARY_DATA", &data)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("the server starts");
        let stderr_drain = child.stderr.take().map(|mut pipe| {
            std::thread::spawn(move || {
                let mut drained = Vec::new();
                let _ = pipe.read_to_end(&mut drained);
                drained
            })
        });
        let mut stdout =
            BufReader::new(child.stdout.take().expect("the server prints its address"));
        let mut line = String::new();
        stdout
            .read_line(&mut line)
            .expect("the address line arrives");
        let address = line.trim().to_string();
        if !address.starts_with("http://127.0.0.1:") {
            let _ = child.kill();
            let _ = child.wait();
            let err = stderr_drain
                .and_then(|handle| handle.join().ok())
                .map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
                .unwrap_or_default();
            panic!("the server did not serve on loopback: {address:?} {err}");
        }
        let key = fs::read_to_string(data.join("server.key"))
            .expect("the bearer key exists once the server starts");
        let key = key.trim().to_string();
        assert_eq!(key.len(), 64, "the bearer key is 64 hex characters");
        assert!(key.bytes().all(|b| b.is_ascii_hexdigit()));
        Harness {
            port,
            key,
            data,
            child,
            stderr_drain,
        }
    }

    fn post(&self, auth: bool, body: &V) -> (u16, V) {
        self.raw(auth, "POST", "/mcp", "", body.to_string().as_bytes())
    }

    /// One request to the server, answered with a complete response body.
    /// A reply without a body, such as the 202 to a notification, parses to
    /// Null.
    fn raw(&self, auth: bool, verb: &str, path: &str, headers: &str, body: &[u8]) -> (u16, V) {
        let (status, _heads, raw) = self.round_trip(
            auth,
            verb,
            path,
            headers,
            body,
            Some(Duration::from_secs(120)),
        );
        if raw.is_empty() {
            return (status, V::Null);
        }
        let value: V = serde_json::from_slice(&raw).unwrap_or_else(|e| {
            panic!(
                "the response parses: {e}: {}",
                String::from_utf8_lossy(&raw)
            )
        });
        (status, value)
    }

    fn round_trip(
        &self,
        auth: bool,
        verb: &str,
        path: &str,
        headers: &str,
        body: &[u8],
        timeout: Option<Duration>,
    ) -> (u16, Vec<String>, Vec<u8>) {
        let mut stream =
            TcpStream::connect(("127.0.0.1", self.port)).expect("the server is reachable");
        if let Some(t) = timeout {
            stream
                .set_read_timeout(Some(t))
                .expect("the read timeout is set");
        }
        let auth_header = if auth {
            format!("Authorization: Bearer {}\r\n", self.key)
        } else {
            String::new()
        };
        let head = format!(
            "{verb} {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n{auth_header}{headers}Content-Length: {}\r\nConnection: close\r\n\r\n",
            self.port,
            body.len()
        );
        stream
            .write_all(head.as_bytes())
            .expect("the request is sent");
        stream.write_all(body).expect("the request body is sent");
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).expect("the response arrives");
        let split = raw
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("the response is a complete HTTP message");
        let head_text = String::from_utf8_lossy(&raw[..split]).to_string();
        let body = raw[split + 4..].to_vec();
        let status = head_text
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let heads = head_text.lines().skip(1).map(str::to_string).collect();
        (status, heads, body)
    }

    /// One tools/call, answered with its MCP result object.
    fn call(&self, name: &str, args: V) -> V {
        let body = json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":name,"arguments":args}});
        let (status, value) = self.post(true, &body);
        assert_eq!(status, 200, "the {name} call is answered with 200");
        assert_eq!(value["jsonrpc"], "2.0");
        let result = value
            .get("result")
            .unwrap_or_else(|| panic!("the {name} call returns a result: {value}"));
        result.clone()
    }

    /// One tools/call that must succeed, answered with its structured content.
    fn ok(&self, name: &str, args: V) -> V {
        let result = self.call(name, args);
        assert_ne!(
            result["isError"],
            json!(true),
            "the {name} call succeeds: {}",
            result["content"][0]["text"]
        );
        result["structuredContent"].clone()
    }

    /// One tools/call that must fail, answered with its error text.
    fn fails(&self, name: &str, args: V) -> String {
        let result = self.call(name, args);
        assert_eq!(result["isError"], json!(true), "the {name} call fails");
        result["content"][0]["text"]
            .as_str()
            .unwrap_or("")
            .to_string()
    }

    /// The structured event stream: subscribe, open the stream, read one
    /// notification.
    fn sse(&self, subscribe: bool) -> TcpStream {
        if subscribe {
            let body = json!({"jsonrpc":"2.0","id":1,"method":"resources/subscribe","params":{"uri":"studio://events"}});
            let (status, _) = self.post(true, &body);
            assert_eq!(status, 200, "the subscription is accepted");
        }
        let mut stream =
            TcpStream::connect(("127.0.0.1", self.port)).expect("the server is reachable");
        stream
            .set_read_timeout(Some(Duration::from_secs(15)))
            .expect("the timeout is set");
        let head = format!(
            "GET /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nAccept: text/event-stream\r\nConnection: close\r\n\r\n",
            self.port, self.key
        );
        stream.write_all(head.as_bytes()).expect("the stream opens");
        stream
    }

    /// Read one event-stream frame that carries data, skipping the connect
    /// preamble and the heartbeats.
    fn read_sse_data(stream: &mut TcpStream) -> V {
        let mut buf: Vec<u8> = Vec::new();
        let mut byte = [0u8; 1];
        loop {
            let n = stream.read(&mut byte).expect("the event stream stays open");
            if n == 0 {
                panic!("the event stream closed before a notification arrived");
            }
            buf.push(byte[0]);
            if buf.ends_with(b"\n\n") {
                let frame = String::from_utf8_lossy(&buf).to_string();
                buf.clear();
                if let Some(line) = frame.lines().find(|l| l.starts_with("data: ")) {
                    let text = line.strip_prefix("data: ").expect("the prefix is known");
                    return serde_json::from_str(text).expect("the frame carries JSON");
                }
            }
        }
    }
}

impl Drop for Harness {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(drain) = self.stderr_drain.take() {
            let _ = drain.join();
        }
        let _ = fs::remove_dir_all(&self.data);
    }
}

/// The receipt header of a saved clip file, and the packet walk that proves
/// the file matches its receipt.
fn verify_clip_file(path: &Path, receipt: &V) {
    let bytes = fs::read(path).expect("the clip file exists");
    assert_eq!(path.extension().and_then(|s| s.to_str()), Some("mp4"));
    assert_eq!(receipt["format"], "mp4");
    fn boxes<'a>(data: &'a [u8]) -> Vec<(&'a [u8; 4], &'a [u8])> {
        let mut out = Vec::new();
        let mut offset = 0usize;
        while offset < data.len() {
            assert!(data.len() - offset >= 8, "box header fits");
            let size = u32::from_be_bytes(data[offset..offset + 4].try_into().unwrap()) as usize;
            assert!(size >= 8 && size <= data.len() - offset, "box fits file");
            let kind: &[u8; 4] = data[offset + 4..offset + 8].try_into().unwrap();
            out.push((kind, &data[offset + 8..offset + size]));
            offset += size;
        }
        assert_eq!(offset, data.len(), "all boxes end at file boundary");
        out
    }
    fn one<'a>(data: &'a [u8], kind: &[u8; 4]) -> &'a [u8] {
        boxes(data)
            .into_iter()
            .find(|(tag, _)| *tag == kind)
            .expect("required box exists")
            .1
    }
    fn sample_sizes(track: &[u8]) -> (usize, usize) {
        let mdia = one(track, b"mdia");
        let minf = one(mdia, b"minf");
        let stbl = one(minf, b"stbl");
        let stsz = one(stbl, b"stsz");
        assert!(stsz.len() >= 12, "sample size header fits");
        let count = u32::from_be_bytes(stsz[8..12].try_into().unwrap()) as usize;
        assert_eq!(stsz.len(), 12 + count * 4, "all sample sizes fit");
        let sum = stsz[12..]
            .chunks_exact(4)
            .map(|item| u32::from_be_bytes(item.try_into().unwrap()) as usize)
            .sum();
        (count, sum)
    }
    let top = boxes(&bytes);
    assert_eq!(*top[0].0, *b"ftyp");
    let mdat = top.iter().find(|(tag, _)| *tag == b"mdat").unwrap().1;
    let moov = one(&bytes, b"moov");
    let tracks = boxes(moov)
        .into_iter()
        .filter(|(tag, _)| *tag == b"trak")
        .map(|(_, body)| body)
        .collect::<Vec<_>>();
    assert_eq!(tracks.len(), 2, "video and audio tracks exist");
    let (video_count, video_bytes) = sample_sizes(tracks[0]);
    let (audio_count, audio_bytes) = sample_sizes(tracks[1]);
    assert_eq!(
        video_count as u64,
        receipt["video_packet_count"].as_u64().unwrap()
    );
    assert_eq!(
        audio_count as u64,
        receipt["audio_packet_count"].as_u64().unwrap()
    );
    assert_eq!(
        video_bytes + audio_bytes,
        mdat.len(),
        "sample sizes account for media payload"
    );
    let tkhd = one(tracks[0], b"tkhd");
    let width = u32::from_be_bytes(tkhd[tkhd.len() - 8..tkhd.len() - 4].try_into().unwrap()) >> 16;
    let height = u32::from_be_bytes(tkhd[tkhd.len() - 4..].try_into().unwrap()) >> 16;
    assert_eq!(width as u64, receipt["canvas_width"].as_u64().unwrap_or(64));
    assert_eq!(
        height as u64,
        receipt["canvas_height"].as_u64().unwrap_or(64)
    );
}

#[test]
fn stream_deck_rpc_harness() {
    let server = Harness::start("stream-deck");

    // -- The handshake and the catalogs -----------------------------------
    let init = json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","clientInfo":{"name":"stream-deck-harness","version":"1.0"},"capabilities":{}}});
    let (status, value) = server.post(true, &init);
    assert_eq!(status, 200, "the handshake is answered");
    let result = value["result"].clone();
    assert_eq!(result["protocolVersion"], "2025-11-25");
    assert!(result["capabilities"]["resources"]["subscribe"] == json!(true));

    let (status, _value) = server.post(
        true,
        &json!({"jsonrpc":"2.0","method":"notifications/initialized"}),
    );
    assert_eq!(status, 202, "the notification is accepted without a reply");

    let (status, value) = server.post(true, &json!({"jsonrpc":"2.0","id":2,"method":"tools/list"}));
    assert_eq!(status, 200);
    let tools = value["result"]["tools"]
        .as_array()
        .expect("the tool list")
        .clone();
    // Check actual capabilities: a duplicated entry must not conceal an
    // omitted operation, and every shared, desktop, and registered operation
    // tool must be uniquely present.
    let operations = disc_library::settings_registry::OPERATIONS;
    let names: Vec<&str> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
    let mut unique = std::collections::BTreeSet::new();
    for name in &names {
        assert!(unique.insert(*name), "duplicate tool {name}");
    }
    for (name, _, _) in operations {
        assert!(names.contains(name), "missing {name}");
    }
    for expected in [
        "accelerator.probe",
        "accelerator.select",
        "accelerator.bench",
        "denoise_grain.process",
        "get_capabilities",
        "begin_upload",
        "upload_video",
        "finish_upload",
        "download_video",
        "validate_output",
        "list_jobs",
        "get_job_status",
        "pause_job",
        "resume_job",
        "cancel_job",
        "list_upscalers",
        "get_movie_info",
        "movie_queue",
        "list_drives",
        "scan_disc",
        "start_conversion",
        "request_upscale",
        "disc_programs",
        "review_job",
        "dvd_recovery_info",
        "disc_reliability",
        "get_configuration",
        "set_configuration",
        "discover_services",
        "plan_dvd_restoration",
        "probe_worker",
        "studio_status",
        "guided_start",
        "studio_hotkey",
        "studio_camera",
        "stream_start",
        "stream_stop",
        "radio_capture",
        "radio_catalog",
        "radio_wishlist",
        "podcast_subscriptions",
        "studio_set_mode",
        "settings_get",
        "settings_set",
        "settings_describe",
        "capture_start",
        "capture_stop",
        "capture_pause",
        "capture_resume",
        "scene_switch",
        "studio_transition",
        "studio_transition_override",
        "studio_transition_frame",
        "scene_new",
        "source_switch",
        "layer_transform",
        "audio_mute",
        "audio_solo",
        "audio_gain",
        "recover_recording",
        "encode_profile",
        "replay_save",
        "tray_replay",
        "studio_export",
        "playbook_run",
        "playbook_list",
        "hotkey_profile_load",
        "macro_run",
        "scene_observe",
        "organizer_scan",
        "organizer_organize",
        "organizer_undo",
        "organizer_ingest",
        "studio_events",
        "dvd_nav",
        "display_list",
        "window_list",
        "capture_select_source",
        "capture_region_detect",
        "capture_region_set",
        "capture_settings",
        "capture_display",
        "disc_mastering",
    ] {
        assert!(names.contains(&expected), "the {expected} tool is served");
    }

    let (status, value) = server.post(
        true,
        &json!({"jsonrpc":"2.0","id":3,"method":"resources/list"}),
    );
    assert_eq!(status, 200);
    let resources = value["result"]["resources"]
        .as_array()
        .expect("the resource list")
        .clone();
    let uris: Vec<&str> = resources
        .iter()
        .map(|r| r["uri"].as_str().unwrap())
        .collect();
    assert!(uris.contains(&"movie://queue"));
    assert!(uris.contains(&"studio://events"));

    // -- The auth boundary --------------------------------------------------
    let body = json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"studio_status","arguments":{}}});
    let payload = body.to_string();
    let (status, _heads, raw) =
        server.round_trip(false, "POST", "/mcp", "", payload.as_bytes(), None);
    assert_eq!(
        status, 403,
        "a request without the bearer secret is refused"
    );
    assert_eq!(raw, b"Access denied".to_vec());
    let (status, _value) = server.post(true, &json!({"jsonrpc":"2.0","id":5,"method":"ping"}));
    assert_eq!(status, 200, "the ping is answered");

    // -- The studio status ---------------------------------------------------
    let status = server.ok("studio_status", json!({}));
    assert_eq!(status["capture"]["running"], json!(false));
    assert_eq!(status["scene"]["count"], json!(1));
    assert_eq!(status["scene"]["name"], "Untitled");
    assert_eq!(status["scene"]["scenes"][0]["width"], json!(1920));
    assert_eq!(status["scene"]["scenes"][0]["height"], json!(1080));
    assert_eq!(
        status["audio_tracks"].as_array().expect("the mixer").len(),
        8
    );
    assert_eq!(
        status["audio_tracks"][0],
        json!({"track":1,"label":"Program Mix","muted":false,"solo":false,"gain_db":0.0,"level":0.0,"peak":0.0})
    );
    assert_eq!(
        status["encoder"],
        json!({"codec":"h264","preference":"auto"})
    );
    assert_eq!(status["replay"]["retention_ms"], json!(30000));
    assert_eq!(status["replay"]["packet_count"], json!(0));
    assert_eq!(status["events"]["count"], json!(0));

    // The product tools still answer beside the studio tools.
    let caps = server.ok("get_capabilities", json!({}));
    assert_eq!(
        caps["resources"],
        json!(["movie://queue", "studio://events"])
    );
    assert_eq!(
        caps["tools"],
        json!(names),
        "capabilities must match the served catalog"
    );
    let queue = server.ok("movie_queue", json!({}));
    let _ = queue;
    let jobs = server.ok("list_jobs", json!({"limit":5}));
    assert_eq!(jobs["total"], json!(0));

    // -- The encode profile --------------------------------------------------
    let profile = server.ok(
        "encode_profile",
        json!({"codec":"hevc","preference":"software"}),
    );
    assert_eq!(profile, json!({"codec":"hevc","preference":"software"}));
    let stored =
        fs::read_to_string(server.data.join("capture-profile")).expect("the profile is stored");
    assert_eq!(stored.trim(), "hevc software");
    let status = server.ok("studio_status", json!({}));
    assert_eq!(
        status["encoder"],
        json!({"codec":"hevc","preference":"software"})
    );
    // The preference survives a codec-only selection.
    let profile = server.ok("encode_profile", json!({"codec":"av1"}));
    assert_eq!(profile, json!({"codec":"av1","preference":"software"}));
    assert!(server
        .fails("encode_profile", json!({"codec":"x265"}))
        .contains("codec"));
    assert!(server
        .fails(
            "encode_profile",
            json!({"codec":"av1","preference":"quantum"})
        )
        .contains("preference"));
    server.ok(
        "encode_profile",
        json!({"codec":"hevc","preference":"software"}),
    );

    // -- The audio mixer ------------------------------------------------------
    let muted = server.ok("audio_mute", json!({"track":1}));
    assert_eq!(
        muted,
        json!({"track":1,"muted":true,"solo":false,"gain_db":0.0})
    );
    let gain = server.ok("audio_gain", json!({"track":1,"gain_db":"-3"}));
    assert_eq!(gain["gain_db"].as_f64(), Some(-3.0));
    assert_eq!(gain["muted"], json!(true));
    let unmuted = server.ok("audio_mute", json!({"track":1,"mute":false}));
    assert_eq!(unmuted["muted"], json!(false));
    assert!(server
        .fails("audio_gain", json!({"track":1,"gain_db":"30"}))
        .contains("decibels"));
    assert!(server
        .fails("audio_gain", json!({"track":1,"gain_db":"-61"}))
        .contains("decibels"));
    assert!(server.fails("audio_mute", json!({"track":9})).contains("8"));
    assert!(server
        .fails("audio_mute", json!({"track":0}))
        .contains("numbered from 1"));
    let status = server.ok("studio_status", json!({}));
    assert_eq!(status["audio_tracks"][0]["muted"], json!(false));
    assert_eq!(status["audio_tracks"][0]["gain_db"].as_f64(), Some(-3.0));

    // -- Scenes and sources ----------------------------------------------------
    let scene = server.ok(
        "scene_new",
        json!({"name":"harness","width":1280,"height":720}),
    );
    assert_eq!(
        scene,
        json!({"active":1,"name":"harness","width":1280,"height":720})
    );
    let switched = server.ok("scene_switch", json!({"scene":"Untitled"}));
    assert_eq!(switched["active"], json!(0));
    assert_eq!(switched["name"], json!("Untitled"));
    assert_eq!(switched["count"], json!(2));
    let by_index = server.ok("scene_switch", json!({"scene":"1"}));
    assert_eq!(by_index["name"], "harness");
    assert!(server
        .fails("scene_switch", json!({"scene":"9"}))
        .contains("2 scenes"));
    assert!(server
        .fails("scene_switch", json!({"scene":"nope"}))
        .contains("does not exist"));
    assert!(server
        .fails("scene_new", json!({"name":"odd","width":1281,"height":720}))
        .contains("even"));
    assert!(server
        .fails("scene_new", json!({"name":"half","width":1280}))
        .contains("both"));
    assert!(server
        .fails("scene_new", json!({"name":"bad name"}))
        .contains("letters"));
    assert!(server
        .fails("scene_new", json!({"name":"harness"}))
        .contains("already exists"));
    let reused = server.ok("scene_new", json!({"name":"canvas-reuse"}));
    assert_eq!(
        reused["width"],
        json!(1280),
        "a new scene reuses the live canvas"
    );
    server.ok("scene_switch", json!({"scene":"Untitled"}));
    let macro_result = server.ok("hotkey_macros", json!({
        "stroke":"control+m",
        "bindings":{"control+m":{"kind":"run_macro","name":"outer"}},
        "macros":[
            {"name":"outer","steps":[{"delay_ms":0,"operation":{"kind":"run_macro","name":"inner"}}]},
            {"name":"inner","steps":[{"delay_ms":0,"operation":{"kind":"switch_scene","scene":"harness"}}]}
        ]
    }));
    assert_eq!(macro_result["actions_run"], json!(1));
    assert_eq!(
        server.ok("studio_status", json!({}))["scene"]["name"],
        "harness"
    );
    server.ok("scene_switch", json!({"scene":"Untitled"}));

    let before = server.ok("studio_status", json!({}));
    let layers_before = before["scene"]["scenes"][0]["layers"]
        .as_array()
        .expect("the layers")
        .len();
    use disc_library::media_pipeline::mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};
    let path = server.data.join("studio.m2v");
    let video = generate_mpeg2_clip(&Mpeg2ClipSpec {
        width: 128,
        height: 96,
        aspect: VideoAspect::Ratio4x3,
        frame_count: 8,
        telecined: false,
        letterboxed: false,
        luma_level: 110,
    });
    fs::write(&path, video).unwrap();
    assert!(server
        .fails("source_switch", json!({"kind":"media"}))
        .contains("file path"));
    let source = server.ok("source_switch", json!({"kind":"media","id":path}));
    assert_eq!(source["scene"], "Untitled");
    let layers_after = source["layers"].as_array().expect("the layers");
    assert_eq!(layers_after.len(), layers_before + 1);
    assert_eq!(
        layers_after[layers_after.len() - 1],
        json!({"name":"media","source":path,"kind":"media"})
    );
    let named = server.ok(
        "source_switch",
        json!({"kind":"color","id":"c1","layer":"backdrop"}),
    );
    assert_eq!(
        named["layers"]
            .as_array()
            .expect("the layers")
            .last()
            .unwrap(),
        &json!({"name":"backdrop","source":"c1","kind":"color"})
    );
    assert!(server
        .fails("source_switch", json!({"kind":"hologram"}))
        .contains("kind"));
    assert!(server
        .fails("source_switch", json!({"kind":"media","scene":"nope"}))
        .contains("does not exist"));

    // -- The capture paths ------------------------------------------------------
    server.ok(
        "scene_new",
        json!({"name":"living-room","width":128,"height":96}),
    );
    server.ok("source_switch", json!({"kind":"media","id":path}));
    server.ok(
        "encode_profile",
        json!({"codec":"h264","preference":"software"}),
    );
    let started = server.ok("capture_start", json!({"name":"harness-cap"}));
    assert_eq!(started["running"], json!(true));
    assert_eq!(started["name"], "harness-cap");
    assert_eq!(started["mode"], "Studio");
    assert!(server.fails("capture_start", json!({})).contains("already"));
    let status = server.ok("studio_status", json!({}));
    assert_eq!(status["capture"]["name"], "harness-cap");
    assert_eq!(status["capture"]["running"], true, "{status}");
    let stopped = server.ok("capture_stop", json!({}));
    assert_eq!(stopped["stopped"], true);
    assert_eq!(stopped["name"], "harness-cap");
    assert!(stopped["frames"].as_u64().unwrap() > 0);
    assert!(
        fs::metadata(stopped["output"].as_str().unwrap())
            .unwrap()
            .len()
            > 0
    );
    server.ok(
        "encode_profile",
        json!({"codec":"hevc","preference":"software"}),
    );
    let status = server.ok("studio_status", json!({}));
    assert_eq!(status["capture"]["running"], json!(false));
    assert!(server
        .fails("capture_stop", json!({}))
        .contains("No capture"));

    // -- The playbook -----------------------------------------------------------
    let playbook = "\
# Harness playbook

A playbook the Stream Deck harness runs against the studio.

| Variable | Value |
| --- | --- |
| scene | living-room |

```trigger
name: harness-trigger
when: true
```

```action
scene_switch scene=\"{scene}\"
audio_gain track=2 gain_db=\"-6\"
```
";
    fs::create_dir_all(server.data.join("capture-playbooks")).expect("the playbooks folder");
    fs::write(
        server.data.join("capture-playbooks").join("harness.md"),
        playbook,
    )
    .expect("the playbook is written");
    let status = server.ok("studio_status", json!({}));
    let playbooks: Vec<&str> = status["playbooks"]
        .as_array()
        .expect("the playbook list")
        .iter()
        .map(|p| p["name"].as_str().unwrap())
        .collect();
    assert!(playbooks.contains(&"harness.md"), "the playbook is listed");
    let report = server.ok("playbook_run", json!({"name":"harness"}));
    assert_eq!(report["playbook"], "Harness playbook");
    assert_eq!(report["triggers_fired"], json!(["harness-trigger"]));
    assert_eq!(report["actions_run"], json!(2));
    assert_eq!(report["failures"], json!([]));
    let status = server.ok("studio_status", json!({}));
    assert_eq!(status["audio_tracks"][1]["gain_db"].as_f64(), Some(-6.0));
    assert!(server
        .fails("playbook_run", json!({"name":"missing"}))
        .contains("not found"));

    // -- The replay saves ---------------------------------------------------------
    assert!(server
        .fails("replay_save", json!({"duration_seconds":29}))
        .contains("at least 30"));
    assert!(server
        .fails("replay_save", json!({"duration_seconds":86401}))
        .contains("at most"));
    assert!(server
        .fails(
            "replay_save",
            json!({"duration_seconds":60,"width":1921,"height":1080})
        )
        .contains("even"));
    assert!(server
        .fails("replay_save", json!({"duration_seconds":60,"width":1920}))
        .contains("both"));
    assert!(server
        .fails(
            "replay_save",
            json!({"duration_seconds":60,"name":"../escape"})
        )
        .contains("letters"));

    // The first long press grows the ring window from 30 seconds to an hour.
    let clip = server.ok("replay_save", json!({"duration_seconds":3600,"width":1920,"height":1080,"name":"harness-clip","source_wav":server.data.join("audio.wav")}));
    assert_eq!(clip["format"], "mp4");
    assert_eq!(clip["requested_duration_seconds"], json!(3600));
    assert_eq!(clip["canvas_width"], json!(1920));
    assert_eq!(clip["canvas_height"], json!(1080));
    assert_eq!(clip["retention_grown"], json!(true));
    assert_eq!(clip["video_packet_count"], json!(1));
    assert_eq!(
        clip["audio_packet_count"],
        json!(5),
        "the 8 kHz wave yields five AAC frames at 48 kHz"
    );
    let path = Path::new(clip["saved"].as_str().expect("the clip path"));
    assert_eq!(
        path.file_name().unwrap().to_str().unwrap(),
        "harness-clip.mp4"
    );
    verify_clip_file(path, &clip);
    let status = server.ok("studio_status", json!({}));
    assert_eq!(status["replay"]["retention_ms"], json!(3600000));

    // An hour and a half grows the window further; a short clip does not.
    let long = server.ok(
        "replay_save",
        json!({"duration_seconds":5400,"source_wav":server.data.join("audio.wav")}),
    );
    assert_eq!(long["requested_duration_seconds"], json!(5400));
    assert_eq!(long["retention_grown"], json!(true));
    assert_eq!(
        long["canvas_width"],
        json!(64),
        "the default waveform canvas is reported"
    );
    assert_eq!(long["canvas_height"], json!(64));
    verify_clip_file(
        Path::new(long["saved"].as_str().expect("the clip path")),
        &long,
    );
    let short = server.ok(
        "replay_save",
        json!({"duration_seconds":60,"source_wav":server.data.join("audio.wav")}),
    );
    assert_eq!(short["requested_duration_seconds"], json!(60));
    assert_eq!(short["retention_grown"], json!(false));
    verify_clip_file(
        Path::new(short["saved"].as_str().expect("the clip path")),
        &short,
    );
    let status = server.ok("studio_status", json!({}));
    assert_eq!(status["replay"]["retention_ms"], json!(5400000));

    // -- Optical disc mastering & burn RPC --------------------------------------
    let burners = server.ok("disc_mastering", json!({"action":"list_burners"}));
    assert!(
        burners["burners"].is_array(),
        "list_burners returns burners array"
    );
    let rpc_iso = server.data.join("rpc-archive.iso");
    let iso_res = server.ok(
        "disc_mastering",
        json!({
            "action": "master_iso",
            "sources": [{"source": server.data.join("audio.wav"), "disc_path": "Audio/track.wav"}],
            "output": rpc_iso,
            "volume_label": "RPC_ARCHIVE",
            "filesystem": "iso9660_udf250",
            "finalize_disc": true
        }),
    );
    assert_eq!(iso_res["verified"], json!(true));
    assert_eq!(iso_res["file_count"], json!(1));
    let iso_bytes = fs::read(&rpc_iso).expect("RPC ISO written");
    assert_eq!(&iso_bytes[16 * 2048 + 1..16 * 2048 + 6], b"CD001");
    assert_eq!(&iso_bytes[18 * 2048 + 1..18 * 2048 + 6], b"BEA01");
    assert_eq!(&iso_bytes[19 * 2048 + 1..19 * 2048 + 6], b"NSR03");
    assert_eq!(&iso_bytes[20 * 2048 + 1..20 * 2048 + 6], b"TEA01");
    let verify_res = server.ok("disc_mastering", json!({"action":"verify","path":rpc_iso}));
    assert_eq!(verify_res["verified"], json!(true));
    assert_eq!(verify_res["udf_nsr"], json!("NSR03"));
    let rpc_joliet_iso = server.data.join("rpc-joliet.iso");
    let j_res = server.ok(
        "disc_mastering",
        json!({
            "action": "master_iso",
            "sources": [{"source": server.data.join("audio.wav"), "disc_path": "My Long Folder/My Long File Name With Spaces.wav"}],
            "output": rpc_joliet_iso,
            "volume_label": "RPC_JOLIET",
            "filesystem": "iso9660",
            "finalize_disc": true
        }),
    );
    assert_eq!(j_res["verified"], json!(true));
    let j_verify = server.ok(
        "disc_mastering",
        json!({"action":"verify","path":rpc_joliet_iso}),
    );
    assert_eq!(j_verify["verified"], json!(true));
    assert_eq!(j_verify["has_joliet_svd"], json!(true));
    assert_eq!(j_verify["joliet_file_count"], json!(1));
    let rpc_cue = server.data.join("rpc-album.cue");
    let cdda_res = server.ok(
        "disc_mastering",
        json!({
            "action": "author_cdda",
            "album_title": "RPC Session",
            "album_performer": "Studio Ensemble",
            "output": rpc_cue,
            "tracks": [{"source": server.data.join("audio.wav"), "title": "Opening", "performer": "Ensemble"}]
        }),
    );
    assert_eq!(cdda_res["verified"], json!(true));
    assert!(Path::new(cdda_res["bin_path"].as_str().unwrap()).is_file());
    let rpc_mp3_iso = server.data.join("rpc-mp3-cd.iso");
    let mp3_res = server.ok(
        "disc_mastering",
        json!({
            "action": "author_mp3_cd",
            "album_title": "RPC MP3 Disc",
            "album_performer": "Studio Ensemble",
            "volume_label": "RPC_MP3_CD",
            "mp3_bitrate_kbps": 192,
            "output": rpc_mp3_iso,
            "tracks": [{"source": server.data.join("audio.wav"), "title": "Track One", "performer": "Ensemble"}]
        }),
    );
    assert_eq!(mp3_res["verified"], json!(true));
    assert_eq!(mp3_res["track_count"], json!(1));
    assert_eq!(mp3_res["bitrate_kbps"], json!(192));
    assert_eq!(mp3_res["playlist_written"], json!(true));
    assert_eq!(
        server.ok(
            "disc_mastering",
            json!({"action":"verify","path":rpc_mp3_iso})
        )["verified"],
        json!(true)
    );
    assert!(server
        .fails(
            "disc_mastering",
            json!({"action":"burn_audio_cd","image":rpc_cue,"device":"/dev/nonexistent-optical-unit"})
        )
        .contains("does not exist"));
    assert!(server
        .fails(
            "disc_mastering",
            json!({"action":"burn_disc","image":rpc_iso,"device":"/dev/nonexistent-optical-unit"})
        )
        .contains("does not exist"));
    assert!(server
        .fails(
            "disc_mastering",
            json!({"action":"verify","path":server.data.join("audio.wav")})
        )
        .contains("Unsupported"));

    // -- The export ---------------------------------------------------------------
    let export = server.ok("studio_export", json!({}));
    let export_path = Path::new(export["exported"].as_str().expect("the export path"));
    let bytes = fs::read(export_path).expect("the export file exists");
    assert_eq!(
        bytes.len(),
        export["bytes"].as_u64().expect("the byte count") as usize
    );
    let digest = format!("{:x}", Sha256::digest(&bytes));
    assert_eq!(digest, export["sha256"].as_str().expect("the digest"));
    let bundle: V = serde_json::from_slice(&bytes).expect("the export parses");
    assert_eq!(bundle["format"], "studio-export 1");
    assert!(
        bundle.get("exported_at_ms").is_none(),
        "studio export must carry no exported_at_ms timestamp trail"
    );
    assert_eq!(
        bundle["encoder"],
        json!({"codec":"hevc","preference":"software"})
    );
    assert_eq!(bundle["replay"]["retention_ms"], json!(5400000));
    let exported_playbooks: Vec<&str> = bundle["playbooks"]
        .as_array()
        .expect("the playbook list")
        .iter()
        .map(|p| p["name"].as_str().unwrap())
        .collect();
    assert!(exported_playbooks.contains(&"harness.md"));

    // -- The event log ---------------------------------------------------------------
    let events = server.ok("studio_events", json!({}));
    let list = events["events"].as_array().expect("the events").clone();
    assert!(list.len() >= 10, "every command is logged: {}", list.len());
    let kinds: Vec<&str> = list.iter().map(|e| e["kind"].as_str().unwrap()).collect();
    for expected in [
        "capture_started",
        "capture_stopped",
        "scene_created",
        "scene_switched",
        "source_switched",
        "audio_track_changed",
        "encode_profile_selected",
        "replay_saved",
        "studio_exported",
        "playbook_ran",
    ] {
        assert!(kinds.contains(&expected), "the {expected} event is logged");
    }
    let mut last = 0;
    for event in &list {
        let seq = event["seq"].as_u64().expect("the sequence number");
        assert!(seq > last, "the sequence numbers never repeat or go back");
        last = seq;
    }
    let after = server.ok("studio_events", json!({"after":last}));
    assert_eq!(after["events"].as_array().expect("the events").len(), 0);
    let limited = server.ok("studio_events", json!({"limit":3}));
    assert!(limited["events"].as_array().expect("the events").len() <= 3);

    // The resource read carries the same log.
    let (status, value) = server.post(true, &json!({"jsonrpc":"2.0","id":6,"method":"resources/read","params":{"uri":"studio://events"}}));
    assert_eq!(status, 200);
    let text = value["result"]["contents"][0]["text"]
        .as_str()
        .expect("the resource text");
    let resource: V = serde_json::from_str(text).expect("the resource parses");
    assert_eq!(resource["count"], events["count"]);

    // -- The event stream --------------------------------------------------------------
    let mut stream = server.sse(true);
    let first = Harness::read_sse_data(&mut stream);
    assert_eq!(first["method"], "notifications/resources/updated");
    assert_eq!(first["params"]["uri"], "studio://events");
    // A new command changes the log, and the stream reports the change.
    server.ok("audio_mute", json!({"track":4,"mute":true}));
    let second = Harness::read_sse_data(&mut stream);
    assert_eq!(second["method"], "notifications/resources/updated");
    assert_eq!(second["params"]["uri"], "studio://events");
    let body = json!({"jsonrpc":"2.0","id":7,"method":"resources/unsubscribe","params":{"uri":"studio://events"}});
    let (status, _) = server.post(true, &body);
    assert_eq!(status, 200, "the unsubscription is accepted");
    drop(stream);
}

#[test]
fn capture_start_and_studio_status_stay_consistent_on_real_and_failed_starts() {
    let server = Harness::start("capture-start-status-consistency");

    // Match the harness encode profile with a real media clip + live color backdrop.
    use disc_library::media_pipeline::mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};
    let clip_path = server.data.join("consistent-source.m2v");
    let clip = generate_mpeg2_clip(&Mpeg2ClipSpec {
        width: 128,
        height: 96,
        aspect: VideoAspect::Ratio4x3,
        frame_count: 8,
        telecined: false,
        letterboxed: false,
        luma_level: 110,
    });
    fs::write(&clip_path, clip).expect("write real media clip");
    server.ok(
        "encode_profile",
        json!({"codec":"hevc","preference":"software"}),
    );
    server.ok(
        "scene_new",
        json!({"name":"Consistent","width":128,"height":96}),
    );
    server.ok(
        "source_switch",
        json!({"kind":"media","id":clip_path,"scene":"Consistent"}),
    );
    server.ok(
        "source_switch",
        json!({"kind":"color","id":"c1","layer":"backdrop","scene":"Consistent"}),
    );

    // 1. Successful start must immediately be visible as running=true on studio_status
    // and produce a real MP4 recording on capture_stop.
    let started = server.ok("capture_start", json!({"name":"consistent-cap"}));
    assert_eq!(started["running"], json!(true));
    assert_eq!(started["name"], "consistent-cap");
    assert!(server.fails("capture_start", json!({})).contains("already"));
    let status = server.ok("studio_status", json!({}));
    assert_eq!(status["capture"]["running"], json!(true));
    assert_eq!(status["capture"]["name"], "consistent-cap");
    let stopped = server.ok("capture_stop", json!({}));
    assert_eq!(stopped["stopped"], json!(true));
    assert_eq!(stopped["name"], "consistent-cap");
    let recorded_path = PathBuf::from(
        stopped["output"]
            .as_str()
            .expect("stopped capture reports output path"),
    );
    let recorded_bytes = fs::read(&recorded_path).expect("recorded MP4 exists on disk");
    assert!(recorded_bytes.windows(4).any(|w| w == b"ftyp"));
    assert!(recorded_bytes.windows(4).any(|w| w == b"moov"));
    assert!(recorded_bytes.windows(4).any(|w| w == b"mdat"));
    assert_eq!(
        server.ok("studio_status", json!({}))["capture"]["running"],
        json!(false)
    );
    assert!(server
        .fails("capture_stop", json!({}))
        .contains("No capture"));

    // 2. Corrupted explicit bound media file on the active scene must refuse
    // capture_start honestly rather than returning running=true with a dead
    // worker, keep studio_status.capture.running == false, and leave no bogus
    // capture_started event.
    let corrupt_path = server.data.join("corrupt-source.mp4");
    fs::write(&corrupt_path, b"corrupted non-mp4 bytes").expect("write corrupt fixture");
    server.ok(
        "scene_new",
        json!({"name":"Broken","width":320,"height":180}),
    );
    server.ok(
        "source_switch",
        json!({"kind":"media","id":corrupt_path,"layer":"bad-clip","scene":"Broken"}),
    );
    let last_seq = server.ok("studio_events", json!({}))["events"]
        .as_array()
        .and_then(|events| events.last())
        .and_then(|event| event["seq"].as_u64())
        .unwrap_or(0);
    let err = server.fails(
        "capture_start",
        json!({"name":"should-not-start","scene":"Broken"}),
    );
    assert!(!err.is_empty(), "failed capture_start must carry a reason");
    let status = server.ok("studio_status", json!({}));
    assert_eq!(
        status["capture"]["running"],
        json!(false),
        "studio_status must agree with failed capture_start: {status}"
    );
    assert!(server
        .fails("capture_stop", json!({}))
        .contains("No capture"));
    let new_events = server.ok("studio_events", json!({"after": last_seq}))["events"]
        .as_array()
        .expect("events array")
        .clone();
    assert!(
        !new_events
            .iter()
            .any(|e| e["kind"] == json!("capture_started")),
        "failed capture_start must not emit capture_started: {new_events:?}"
    );

    // 3. Scoped-failure & inactive-scene isolation: with `Broken` still present
    // as an inactive scene, starting capture on a valid scene backed by real
    // recorded media succeeds immediately and reports running=true.
    let real_clip = server.ok(
        "replay_save",
        json!({
            "duration_seconds": 60,
            "width": 160,
            "height": 90,
            "name": "real-source-fixture",
            "source_wav": server.data.join("audio.wav"),
        }),
    );
    let real_mp4 = real_clip["saved"]
        .as_str()
        .expect("saved fixture path")
        .to_owned();
    server.ok(
        "scene_new",
        json!({"name":"LiveReal","width":160,"height":90}),
    );
    server.ok(
        "source_switch",
        json!({"kind":"media","id":real_mp4,"layer":"clip","scene":"LiveReal"}),
    );
    let live = server.ok(
        "capture_start",
        json!({"name":"real-media-cap","scene":"LiveReal"}),
    );
    assert_eq!(live["running"], json!(true));
    let live_status = server.ok("studio_status", json!({}));
    assert_eq!(live_status["capture"]["running"], json!(true));
    assert_eq!(live_status["capture"]["name"], "real-media-cap");
    let live_stop = server.ok("capture_stop", json!({}));
    assert_eq!(live_stop["stopped"], json!(true));
    assert_eq!(
        server.ok("studio_status", json!({}))["capture"]["running"],
        json!(false)
    );
}
