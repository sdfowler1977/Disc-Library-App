//! Watch-folder auto-convert end to end: real files through the real
//! engines, the invalid input the operation must name, and the command line
//! and the served MCP surface answering alike from one durable queue.
//!
//! Every fixture is generated in-process — an MPEG-2 clip, a WAV tone, a
//! VIDEO_TS folder, and an ISO image authored from the same files — so the
//! suite needs nothing but the binary under test.

#[path = "../src/disc_optical/ifo.rs"]
mod ifo;
#[path = "../src/media_pipeline/mpeg2.rs"]
mod mpeg2;

use disc_library::disc_mastering::iso_udf::{
    write_iso_image, DiscFilesystem, ImageInputEntry, ImagePayload, IsoImageSpec,
};
use ifo::{AspectRatio, CellSpec, PgcSpec, VtsSpec};
use mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

fn binary() -> &'static str {
    env!("CARGO_BIN_EXE_disc-library")
}

/// A fresh isolated data home and fixture folders for one test. The queue,
/// the settings store, the watch folder and the delivered output all live
/// under it, so no run ever shares state with another.
struct Scratch {
    data: PathBuf,
    inbox: PathBuf,
    out: PathBuf,
}

impl Scratch {
    fn new(tag: &str) -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let seq = {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            NEXT.fetch_add(1, Ordering::Relaxed)
        };
        let data = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat/tmp")
            .join(format!(
                "watch-folder-auto-convert-e2e-{tag}-{}-{seq}-{stamp}",
                std::process::id()
            ));
        let inbox = data.join("inbox");
        let out = data.join("out");
        fs::create_dir_all(&inbox).expect("create the watch folder");
        fs::create_dir_all(&out).expect("create the output folder");
        Self { data, inbox, out }
    }

    fn data_dir(&self) -> &Path {
        &self.data
    }

    fn inbox(&self) -> &Path {
        &self.inbox
    }

    fn out(&self) -> &Path {
        &self.out
    }

    /// A command for this scratch's data home. The CUDA mask keeps every
    /// conversion on the CPU path so runs are comparable across machines.
    fn command(&self) -> Command {
        let mut command = Command::new(binary());
        command.env("DISC_LIBRARY_DATA", &self.data);
        command.env("XDG_DATA_HOME", &self.data);
        command.env("CUDA_VISIBLE_DEVICES", "");
        command
    }

    /// The request body every action in these tests shares: one watch
    /// folder, one output folder, one delivery profile, no settle window,
    /// no sub-folders, and the originals left where they stand.
    fn body(&self) -> Value {
        json!({
            "folders": [self.inbox.display().to_string()],
            "output_dir": self.out.display().to_string(),
            "delivery_profile": "archival-master",
            "settle_ms": 0,
            "include_subfolders": false,
            "move_originals": false,
        })
    }

    /// One action through the command line, as a single JSON request.
    fn action(&self, action: &str, body: &Value) -> Value {
        let mut request = body.as_object().expect("the body is an object").clone();
        request.insert("action".into(), json!(action));
        let output = self
            .command()
            .arg("--watch-folder-auto-convert")
            .arg(Value::Object(request).to_string())
            .output()
            .unwrap_or_else(|err| panic!("run the binary: {err}"));
        assert!(
            output.status.success(),
            "watch-folder auto-convert {action}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice(&output.stdout)
            .unwrap_or_else(|err| panic!("read the {action} receipt: {err}"))
    }

    /// One action through the command line in the action-then-body spelling:
    /// the action as its own argument, then the request body without it.
    fn action_then_body(&self, action: &str, body: &Value) -> Value {
        let output = self
            .command()
            .args(["--watch-folder-auto-convert", action, &body.to_string()])
            .output()
            .unwrap_or_else(|err| panic!("run the binary: {err}"));
        assert!(
            output.status.success(),
            "watch-folder auto-convert {action}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice(&output.stdout)
            .unwrap_or_else(|err| panic!("read the {action} receipt: {err}"))
    }

    /// A command that must fail, and the refusal it must name.
    fn cli_refusal(&self, args: &[&str], expected: &str) {
        let output = self.command().args(args).output().unwrap();
        assert!(
            !output.status.success(),
            "the command line accepted what should have been refused: {}",
            String::from_utf8_lossy(&output.stdout)
        );
        let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
        assert!(
            stderr.contains(expected),
            "the refusal {stderr:?} does not name {expected:?}"
        );
    }

    /// The product's own MP4 reader accepts the delivered file.
    fn probe(&self, path: &Path) {
        let output = self.command().arg("--probe").arg(path).output().unwrap();
        assert!(
            output.status.success(),
            "probe {}: {}",
            path.display(),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            fs::metadata(path).unwrap().len() > 100,
            "the delivered {} is empty",
            path.display()
        );
    }

    /// Decode a delivered MP4 back through the product's filters and report
    /// the frames it carries.
    fn readback(&self, source: &Path, readback: &Path) -> (u64, u64, u64) {
        let output = self
            .command()
            .arg("--video-filters")
            .arg(json!({"source": source, "output": readback}).to_string())
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "decode {}: {}",
            source.display(),
            String::from_utf8_lossy(&output.stderr)
        );
        let receipt: Value = serde_json::from_slice(&output.stdout).unwrap();
        (
            receipt["frames"].as_u64().unwrap_or_default(),
            receipt["width"].as_u64().unwrap_or_default(),
            receipt["height"].as_u64().unwrap_or_default(),
        )
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.data);
    }
}

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

/// The fixture clip every video conversion starts from: four frames of
/// genuine MPEG-2 at 64x48.
fn video_clip_bytes() -> Vec<u8> {
    let bytes = generate_mpeg2_clip(&Mpeg2ClipSpec {
        width: 64,
        height: 48,
        aspect: VideoAspect::Ratio4x3,
        frame_count: 4,
        telecined: false,
        letterboxed: false,
        luma_level: 100,
    });
    assert!(bytes.len() > 100);
    bytes
}

fn write_video_clip(path: &Path) {
    fs::write(path, video_clip_bytes()).unwrap();
}

/// One second of 440 Hz stereo sine wave as a genuine WAV file.
fn write_tone_wav(path: &Path) {
    let rate = 44_100u32;
    let frames = rate as usize;
    let mut data = Vec::with_capacity(frames * 4);
    for i in 0..frames {
        let phase = 2.0 * std::f32::consts::PI * 440.0 * i as f32 / rate as f32;
        let value = (phase.sin() * i16::MAX as f32) as i16;
        data.extend_from_slice(&value.to_le_bytes());
        data.extend_from_slice(&value.to_le_bytes());
    }
    let mut wav = Vec::with_capacity(data.len() + 44);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&((36 + data.len()) as u32).to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&rate.to_le_bytes());
    wav.extend_from_slice(&(rate * 4).to_le_bytes());
    wav.extend_from_slice(&4u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&(data.len() as u32).to_le_bytes());
    wav.extend_from_slice(&data);
    fs::write(path, wav).unwrap();
}

fn write_surround_wav(path: &Path) {
    let rate = 44_100u32;
    let channels = 6u16;
    let mut samples = Vec::with_capacity(rate as usize * channels as usize * 2);
    for frame in 0..rate {
        for channel in 0..channels {
            let value = ((frame as i32 * (channel as i32 + 1) % 3000) - 1500) as i16;
            samples.extend_from_slice(&value.to_le_bytes());
        }
    }
    let mut wav = Vec::with_capacity(samples.len() + 44);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&((samples.len() + 36) as u32).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&channels.to_le_bytes());
    wav.extend_from_slice(&rate.to_le_bytes());
    wav.extend_from_slice(&(rate * u32::from(channels) * 2).to_le_bytes());
    wav.extend_from_slice(&(channels * 2).to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&(samples.len() as u32).to_le_bytes());
    wav.extend_from_slice(&samples);
    fs::write(path, wav).unwrap();
}

/// One packed sector of an ISO 9660 image, as the disc reader expects it.
fn sector(id: u8, payload: &[u8]) -> [u8; 2048] {
    let mut out = [0xff; 2048];
    out[..14].copy_from_slice(&[0, 0, 1, 0xba, 0x44, 0, 4, 0, 4, 1, 0x89, 0xc3, 0xf8, 0]);
    out[14..18].copy_from_slice(&[0, 0, 1, id]);
    let size = payload.len() + 8;
    out[18..20].copy_from_slice(&(size as u16).to_be_bytes());
    out[20..28].copy_from_slice(&[0x80, 0x80, 5, 0x21, 0, 1, 0, 1]);
    out[28..28 + payload.len()].copy_from_slice(payload);
    let at = 20 + size;
    out[at..at + 4].copy_from_slice(&[0, 0, 1, 0xbe]);
    out[at + 4..at + 6].copy_from_slice(&((2048 - at - 6) as u16).to_be_bytes());
    out
}

/// A playable VIDEO_TS folder: one title, one PGC, the fixture clip as its
/// video object, and the subpicture stream the reader expects alongside.
/// The folder carries a VIDEO_TS child, the shape the scanner recognises as
/// one disc image.
fn write_video_ts(folder: &Path) {
    let video_ts = folder.join("VIDEO_TS");
    fs::create_dir_all(&video_ts).unwrap();
    let mut sectors = Vec::new();
    for chunk in video_clip_bytes().chunks(1900) {
        sectors.extend_from_slice(&sector(0xe0, chunk));
    }
    let mut spu = vec![
        0, 0, 0, 4, 0, 0, 0, 0, 1, 3, 0xe1, 0x42, 4, 0xf0, 3, 5, 0, 0, 3, 0, 0, 1, 6, 0, 28, 0,
        31, 0xff, 0x90, 0, 0x30, 0x90, 0, 0x30,
    ];
    let size = spu.len() as u16;
    spu[..2].copy_from_slice(&size.to_be_bytes());
    let mut private = vec![0x20];
    private.extend(spu);
    sectors.extend_from_slice(&sector(0xbd, &private));
    let count = (sectors.len() / 2048) as u32;
    let spec = VtsSpec {
        vts_number: 1,
        aspect: AspectRatio::Ratio4x3,
        angles: 1,
        audio_tracks: vec![],
        pgcs: vec![PgcSpec {
            chapters: 1,
            cells: vec![CellSpec {
                vob_id: 1,
                cell_id: 1,
                first_sector: 0,
                last_sector: count - 1,
                duration_secs: 1,
            }],
            vm_commands: vec![],
        }],
    };
    fs::write(
        video_ts.join("VIDEO_TS.IFO"),
        ifo::build_vmg_ifo(std::slice::from_ref(&spec), &[]),
    )
    .unwrap();
    fs::write(video_ts.join("VTS_01_0.IFO"), ifo::build_vts_ifo(&spec)).unwrap();
    fs::write(video_ts.join("VTS_01_1.VOB"), sectors).unwrap();
}

/// An ISO image carrying the same VIDEO_TS tree as the folder fixture, so
/// the two disc-image paths deliver the same programme.
fn write_iso_with_video_ts(iso: &Path, video_ts: &Path) {
    let entries = ["VIDEO_TS.IFO", "VTS_01_0.IFO", "VTS_01_1.VOB"]
        .into_iter()
        .map(|name| ImageInputEntry {
            disc_path: format!("VIDEO_TS/{name}"),
            payload: ImagePayload::Bytes(fs::read(video_ts.join(name)).unwrap()),
        })
        .collect();
    let spec = IsoImageSpec {
        volume_label: "WATCH_E2E".to_owned(),
        filesystem: DiscFilesystem::Iso9660Udf102,
        entries,
        finalize: true,
    };
    write_iso_image(&spec, iso, &mut |_, _, _| {}).expect("author the ISO fixture");
}

/// The delivered MP4 is a real, decodable movie carrying the fixture's
/// four frames at the fixture's size.
fn assert_mp4_delivers(scratch: &Scratch, path: &Path, label: &str) {
    scratch.probe(path);
    let readback = scratch.out().join(format!("{label}-readback.mp4"));
    let (frames, width, height) = scratch.readback(path, &readback);
    assert_eq!(frames, 4, "the {label} delivery lost frames: {path:?}");
    assert_eq!(width, 64, "the {label} delivery changed the picture: {path:?}");
    assert_eq!(height, 48, "the {label} delivery changed the picture: {path:?}");
}

/// The delivered audio file is a real ISO base media container.
fn assert_audio_delivers(path: &Path) {
    let bytes = fs::read(path).unwrap_or_else(|err| panic!("read {}: {err}", path.display()));
    assert!(
        bytes.len() > 1_000,
        "the audio delivery is empty: {}",
        path.display()
    );
    assert_eq!(
        &bytes[4..8],
        b"ftyp",
        "the audio delivery is not an ISO base media container: {}",
        path.display()
    );
}

// ---------------------------------------------------------------------------
// The served MCP surface
// ---------------------------------------------------------------------------

/// The served MCP surface the GUI and remote clients reach.
struct LiveServer {
    port: u16,
    data: PathBuf,
    child: Child,
    stderr_drain: Option<std::thread::JoinHandle<Vec<u8>>>,
}

impl LiveServer {
    /// Start the server on a free port with the MCP door open, and return
    /// once it has announced its address.
    fn start(data: PathBuf) -> Self {
        let mut rows = vec![""; 10];
        // mcp is line 9 of the saved settings file; the door stays closed
        // until the product's own settings say it is open.
        rows[9] = "true";
        fs::write(data.join("settings"), rows.join("\n")).unwrap();
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let mut child = Command::new(binary())
            .arg("--serve")
            .arg(port.to_string())
            .env("DISC_LIBRARY_DATA", &data)
            .env("XDG_DATA_HOME", &data)
            .env("CUDA_VISIBLE_DEVICES", "")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let stderr_drain = child.stderr.take().map(|mut pipe| {
            std::thread::spawn(move || {
                let mut drained = Vec::new();
                let _ = pipe.read_to_end(&mut drained);
                drained
            })
        });
        let mut server = Self {
            port,
            data,
            child,
            stderr_drain,
        };
        let mut address = String::new();
        BufReader::new(server.child.stdout.take().unwrap())
            .read_line(&mut address)
            .unwrap();
        assert!(
            address.starts_with("http://127.0.0.1:"),
            "the served bridge announced {address:?}"
        );
        server
    }

    fn rpc(&self, name: &str, arguments: Value) -> Value {
        let key = fs::read_to_string(self.data.join("server.key"))
            .unwrap()
            .trim()
            .to_owned();
        let request = json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":name,"arguments":arguments}});
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{request}",
            self.port,
            key,
            request.to_string().len()
        )
        .unwrap();
        let mut response = Vec::new();
        stream.read_to_end(&mut response).unwrap();
        let split = response
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("the bridge returned headers");
        let parsed: Value = serde_json::from_slice(&response[split + 4..]).unwrap();
        assert!(parsed.get("error").is_none(), "the bridge failed: {parsed}");
        parsed["result"].clone()
    }

    fn ok(&self, name: &str, arguments: Value) -> Value {
        let result = self.rpc(name, arguments);
        assert_ne!(
            result["isError"], json!(true),
            "{name} was refused: {result}"
        );
        result["structuredContent"].clone()
    }

    fn refused(&self, name: &str, arguments: Value) -> String {
        let result = self.rpc(name, arguments);
        assert_eq!(
            result["isError"], json!(true),
            "{name} was accepted: {result}"
        );
        result["content"][0]["text"]
            .as_str()
            .expect("the refusal names the reason")
            .to_owned()
    }

    fn tools_list(&self) -> Value {
        let request = json!({"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}});
        let key = fs::read_to_string(self.data.join("server.key"))
            .unwrap()
            .trim()
            .to_owned();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{request}",
            self.port,
            key,
            request.to_string().len()
        )
        .unwrap();
        let mut response = Vec::new();
        stream.read_to_end(&mut response).unwrap();
        let split = response
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("the bridge returned headers");
        let parsed: Value = serde_json::from_slice(&response[split + 4..]).unwrap();
        assert!(parsed.get("error").is_none(), "the bridge failed: {parsed}");
        parsed["result"].clone()
    }
}

impl Drop for LiveServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(drain) = self.stderr_drain.take() {
            let _ = drain.join();
        }
    }
}

// ---------------------------------------------------------------------------
// The tests
// ---------------------------------------------------------------------------

/// A watched folder holds a finished video and a finished sound file: one
/// scan queues both, one run delivers both, and the originals stay where
/// they stand while the delivery profile fixes the quality.
#[test]
fn video_and_audio_watch_folders_convert_end_to_end() {
    let scratch = Scratch::new("video-audio");
    write_video_clip(&scratch.inbox().join("clip.m2v"));
    write_tone_wav(&scratch.inbox().join("tone.wav"));
    let body = scratch.body();

    let scanned = scratch.action("scan", &body);
    assert_eq!(scanned["scan"]["seen"], json!(2), "the scan: {scanned}");
    assert_eq!(scanned["scan"]["finished"], json!(2), "the scan: {scanned}");
    let enqueued = scanned["scan"]["enqueued"].as_array().expect("enqueued");
    assert_eq!(enqueued.len(), 2, "the scan: {scanned}");
    assert_eq!(scanned["counts"]["queued"], json!(2), "the scan: {scanned}");

    let run = scratch.action("run", &body);
    let jobs = run["jobs"].as_array().expect("the run handled jobs");
    assert_eq!(jobs.len(), 2, "the run: {run}");
    for job in jobs {
        assert_eq!(job["state"], json!("completed"), "the run: {run}");
    }
    assert_eq!(run["counts"]["completed"], json!(2), "the run: {run}");

    let video = run["jobs"]
        .as_array()
        .unwrap()
        .iter()
        .find(|job| job["kind"] == json!("video"))
        .expect("the video job")
        .clone();
    let audio = run["jobs"]
        .as_array()
        .unwrap()
        .iter()
        .find(|job| job["kind"] == json!("audio"))
        .expect("the audio job")
        .clone();
    assert_eq!(
        video["output"],
        json!(scratch.out().join("clip.mp4").display().to_string()),
        "the video job: {video}"
    );
    assert!(
        video["pictures"].as_u64().unwrap_or_default() >= 1,
        "the video job carries no pictures: {video}"
    );
    assert_eq!(
        audio["output"],
        json!(scratch.out().join("tone.m4a").display().to_string()),
        "the audio job: {audio}"
    );
    assert!(
        audio["delivery"]
            .as_str()
            .unwrap_or_default()
            .starts_with("M4A"),
        "the audio job carries no delivery receipt: {audio}"
    );
    assert_mp4_delivers(&scratch, &scratch.out().join("clip.mp4"), "video");
    assert_audio_delivers(&scratch.out().join("tone.m4a"));

    // The originals stand where they were while move_originals is off.
    assert!(scratch.inbox().join("clip.m2v").is_file());
    assert!(scratch.inbox().join("tone.wav").is_file());

    let status = scratch.action("status", &body);
    assert_eq!(status["counts"]["completed"], json!(2), "the status: {status}");
    assert_eq!(status["counts"]["queued"], json!(0), "the status: {status}");
    assert_eq!(status["delivery_profile"], json!("archival-master"));
    assert_eq!(
        status["folders"],
        json!([scratch.inbox().display().to_string()])
    );
    // The durable checkpoint stands under the data home.
    assert!(scratch
        .data_dir()
        .join("watch-folder-convert-queue.json")
        .is_file());
}

#[test]
fn surround_and_aac_inputs_follow_the_selected_audio_profile() {
    use disc_library::media_pipeline::mp4;
    let scratch = Scratch::new("surround-profile");
    write_surround_wav(&scratch.inbox().join("surround.wav"));
    let mut theater = scratch.body();
    theater["delivery_profile"] = json!("home-theater-4k-hdr");
    let first = scratch.action("run", &theater);
    assert_eq!(first["counts"]["completed"], json!(1), "{first}");
    assert!(first["jobs"][0]["delivery"].as_str().unwrap().contains("target 512 kbps"), "{first}");
    let surround = scratch.out().join("surround.m4a");
    let tracks = mp4::read_tracks(&surround).unwrap();
    let audio = tracks.iter().find(|track| track.is_audio()).unwrap();
    assert_eq!((audio.channels, audio.sample_rate), (6, 48_000));

    let aac_inbox = scratch.data_dir().join("aac-inbox");
    fs::create_dir(&aac_inbox).unwrap();
    fs::copy(&surround, aac_inbox.join("surround.m4a")).unwrap();
    let mut portable = scratch.body();
    portable["folders"] = json!([aac_inbox]);
    portable["delivery_profile"] = json!("portable");
    let second = scratch.action("run", &portable);
    assert_eq!(second["counts"]["completed"], json!(2), "{second}");
    assert!(second["jobs"].as_array().unwrap().iter().any(|job|
        job["delivery"].as_str().unwrap_or("").contains("target 128 kbps")), "{second}");
    let portable_file = scratch.out().join("surround_1.m4a");
    let tracks = mp4::read_tracks(&portable_file).unwrap();
    let audio = tracks.iter().find(|track| track.is_audio()).unwrap();
    assert_eq!((audio.channels, audio.sample_rate), (2, 48_000));
    assert_ne!(fs::read(surround).unwrap(), fs::read(portable_file).unwrap());
}

/// The watch action scans and converts in a loop, and stops once its
/// duration has passed.
#[test]
fn watch_action_scans_and_converts_until_its_duration_passes() {
    let scratch = Scratch::new("watch-loop");
    write_video_clip(&scratch.inbox().join("clip.m2v"));
    let mut body = scratch.body();
    body["duration_ms"] = json!(600);

    let watched = scratch.action("watch", &body);
    let scans = watched["scans"].as_array().expect("the watch scanned");
    assert!(!scans.is_empty(), "the watch: {watched}");
    assert_eq!(scans[0]["enqueued"], json!(1), "the watch: {watched}");
    let jobs = watched["jobs"].as_array().expect("the watch handled jobs");
    assert_eq!(jobs.len(), 1, "the watch: {watched}");
    assert_eq!(jobs[0]["state"], json!("completed"), "the watch: {watched}");
    assert_eq!(watched["counts"]["completed"], json!(1));
    assert_mp4_delivers(&scratch, &scratch.out().join("clip.mp4"), "watch");
}

/// Two files carrying the same content convert once: the second is reported
/// as a duplicate while the first carries the work.
#[test]
fn duplicate_content_converts_once() {
    let scratch = Scratch::new("duplicate");
    let bytes = video_clip_bytes();
    fs::write(scratch.inbox().join("first.m2v"), &bytes).unwrap();
    fs::write(scratch.inbox().join("second.m2v"), &bytes).unwrap();
    let body = scratch.body();

    let scanned = scratch.action("scan", &body);
    assert_eq!(scanned["scan"]["seen"], json!(2), "the scan: {scanned}");
    let enqueued = scanned["scan"]["enqueued"].as_array().expect("enqueued");
    assert_eq!(enqueued.len(), 1, "the scan: {scanned}");
    let duplicates = scanned["scan"]["duplicates"].as_array().expect("duplicates");
    assert_eq!(duplicates.len(), 1, "the scan: {scanned}");
    assert_eq!(scanned["counts"]["queued"], json!(1));

    let run = scratch.action("run", &body);
    assert_eq!(run["counts"]["completed"], json!(1), "the run: {run}");
    let delivered: Vec<PathBuf> = fs::read_dir(scratch.out())
        .unwrap()
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "mp4"))
        .collect();
    assert_eq!(delivered.len(), 1, "the duplicate converted twice: {delivered:?}");
    assert_mp4_delivers(&scratch, &delivered[0], "duplicate");
}

/// The middle of a large file participates in the fingerprint, even when
/// its size and the first and last mebibytes match another file.
#[test]
fn large_files_with_different_middles_are_distinct() {
    let scratch = Scratch::new("whole-file-fingerprint");
    let mut first = vec![0x31; 3 * 1024 * 1024];
    let mut second = first.clone();
    first[1024 * 1024 + 17] = 0x42;
    second[1024 * 1024 + 17] = 0x43;
    fs::write(scratch.inbox().join("first.m2v"), first).unwrap();
    fs::write(scratch.inbox().join("second.m2v"), second).unwrap();
    let scan = scratch.action("scan", &scratch.body());
    assert_eq!(scan["scan"]["enqueued"].as_array().unwrap().len(), 2, "{scan}");
    assert_eq!(scan["scan"]["duplicates"].as_array().unwrap().len(), 0, "{scan}");
}

#[test]
fn output_inside_watch_root_is_not_reingested() {
    let scratch = Scratch::new("nested-output");
    let output = scratch.inbox().join("deliveries");
    fs::create_dir_all(&output).unwrap();
    write_video_clip(&scratch.inbox().join("clip.m2v"));
    let mut body = scratch.body();
    body["output_dir"] = json!(output);
    body["include_subfolders"] = json!(true);
    let run = scratch.action("run", &body);
    assert_eq!(run["counts"]["completed"], json!(1), "{run}");
    assert!(output.join("clip.mp4").is_file());
    let next = scratch.action("scan", &body);
    assert_eq!(next["scan"]["enqueued"].as_array().unwrap().len(), 0, "{next}");
    assert_eq!(next["counts"]["completed"], json!(1), "{next}");
    assert!(!output.join("clip_1.mp4").exists());
}

#[test]
fn existing_scratch_directory_survives_disc_conversion() {
    let scratch = Scratch::new("scratch-preservation");
    let dvd = scratch.inbox().join("dvd");
    write_video_ts(&dvd);
    let marker = scratch.out().join(".watch-scratch-1").join("user-data");
    fs::create_dir_all(marker.parent().unwrap()).unwrap();
    fs::write(&marker, b"do not remove").unwrap();
    let run = scratch.action("run", &scratch.body());
    assert_eq!(run["counts"]["completed"], json!(1), "{run}");
    assert_eq!(fs::read(&marker).unwrap(), b"do not remove");
    assert!(scratch.out().join("dvd.mp4").is_file());
}

#[test]
fn zero_depth_is_unlimited_and_explicit_depth_is_honored() {
    let scratch = Scratch::new("scan-depth");
    let mut deep = scratch.inbox().to_path_buf();
    for _ in 0..70 {
        deep.push("d");
        fs::create_dir(&deep).unwrap();
    }
    write_video_clip(&deep.join("deep.m2v"));
    let mut body = scratch.body();
    body["include_subfolders"] = json!(true);
    body["max_depth"] = json!(1);
    let bounded = scratch.action("scan", &body);
    assert_eq!(bounded["scan"]["enqueued"].as_array().unwrap().len(), 0, "{bounded}");
    body["max_depth"] = json!(0);
    let unlimited = scratch.action("scan", &body);
    assert_eq!(unlimited["scan"]["enqueued"].as_array().unwrap().len(), 1, "{unlimited}");
}

/// A file under a partial suffix waits for its writer; once released it is
/// queued, and a later rename re-points the queued job instead of queueing
/// the same bytes a second time.
#[test]
fn partial_files_wait_and_renames_repoint_queued_jobs() {
    let scratch = Scratch::new("partial-rename");
    let bytes = video_clip_bytes();
    fs::write(scratch.inbox().join("clip.m2v.part"), &bytes).unwrap();
    let body = scratch.body();

    let partial_scan = scratch.action("scan", &body);
    let partial = partial_scan["scan"]["partial"].as_array().expect("partial");
    assert_eq!(partial.len(), 1, "the scan: {partial_scan}");
    assert_eq!(
        partial_scan["scan"]["enqueued"]
            .as_array()
            .expect("enqueued")
            .len(),
        0,
        "the scan: {partial_scan}"
    );
    assert_eq!(partial_scan["scan"]["finished"], json!(0));

    fs::rename(
        scratch.inbox().join("clip.m2v.part"),
        scratch.inbox().join("clip.m2v"),
    )
    .unwrap();
    let released = scratch.action("scan", &body);
    let enqueued = released["scan"]["enqueued"].as_array().expect("enqueued");
    assert_eq!(enqueued.len(), 1, "the scan: {released}");
    let job_id = enqueued[0].as_u64().unwrap();

    fs::rename(
        scratch.inbox().join("clip.m2v"),
        scratch.inbox().join("renamed.m2v"),
    )
    .unwrap();
    let moved = scratch.action("scan", &body);
    let renamed = moved["scan"]["renamed"].as_array().expect("renamed");
    assert_eq!(renamed.len(), 1, "the scan: {moved}");
    assert_eq!(renamed[0]["id"], json!(job_id));
    assert!(renamed[0]["path"]
        .as_str()
        .expect("the renamed path")
        .ends_with("renamed.m2v"));
    assert_eq!(moved["counts"]["queued"], json!(1));

    let listed = scratch.action("list", &body);
    let jobs = listed["jobs"].as_array().expect("the jobs");
    assert_eq!(jobs.len(), 1, "the list: {listed}");
    assert!(jobs[0]["source"]
        .as_str()
        .expect("the job source")
        .ends_with("renamed.m2v"));
    assert_eq!(jobs[0]["summary"].as_str().expect("the summary").contains("#1"), true);

    let run = scratch.action("run", &body);
    assert_eq!(run["counts"]["completed"], json!(1), "the run: {run}");
    // The output path was claimed from the file's name when the job was
    // queued; the rename re-points the source and leaves the delivery name
    // standing.
    assert_mp4_delivers(&scratch, &scratch.out().join("clip.mp4"), "renamed");
}

/// A file counts as finished only once its modification time has stood
/// still for the whole settle window.
#[test]
fn settle_window_holds_fresh_files_until_they_stand_still() {
    let scratch = Scratch::new("settle");
    write_video_clip(&scratch.inbox().join("clip.m2v"));
    let mut body = scratch.body();
    body["settle_ms"] = json!(2_000);

    let held = scratch.action("scan", &body);
    let settling = held["scan"]["settling"].as_array().expect("settling");
    assert_eq!(settling.len(), 1, "the scan: {held}");
    assert_eq!(held["scan"]["finished"], json!(0));
    assert_eq!(
        held["scan"]["enqueued"]
            .as_array()
            .expect("enqueued")
            .len(),
        0,
        "the scan: {held}"
    );

    std::thread::sleep(Duration::from_millis(2_200));
    let released = scratch.action("scan", &body);
    assert_eq!(released["scan"]["finished"], json!(1), "the scan: {released}");
    assert_eq!(
        released["scan"]["enqueued"]
            .as_array()
            .expect("enqueued")
            .len(),
        1,
        "the scan: {released}"
    );
}

/// With move_originals on, a finished original is moved aside once its
/// conversion succeeds, and the job carries where it now stands.
#[test]
fn move_originals_relocates_files_after_conversion() {
    let scratch = Scratch::new("move-originals");
    write_video_clip(&scratch.inbox().join("clip.m2v"));
    let mut body = scratch.body();
    body["move_originals"] = json!(true);

    let run = scratch.action("run", &body);
    let jobs = run["jobs"].as_array().expect("the jobs");
    assert_eq!(jobs.len(), 1, "the run: {run}");
    assert_eq!(jobs[0]["state"], json!("completed"), "the run: {run}");
    let moved = jobs[0]["moved_original"]
        .as_str()
        .expect("the moved original")
        .to_owned();
    assert_eq!(
        moved,
        scratch
            .out()
            .join("_originals")
            .join("clip.m2v")
            .display()
            .to_string()
    );
    assert!(!scratch.inbox().join("clip.m2v").exists());
    assert!(scratch.out().join("_originals").join("clip.m2v").is_file());
    assert_mp4_delivers(&scratch, &scratch.out().join("clip.mp4"), "moved");
}

/// The resource mode sets how many jobs run at once; the delivery profile
/// fixes the quality, so the delivered movie is the same movie whichever
/// mode carries it.
#[test]
fn resource_mode_changes_workers_but_not_output_quality() {
    let parallelism = std::thread::available_parallelism().unwrap().get();
    let mut statuses = Vec::new();
    for (mode, label, workers) in [
        ("standard", "Standard", parallelism),
        ("performance", "Performance", parallelism),
        ("yolo", "YOLO", 0),
    ] {
        let scratch = Scratch::new(&format!("resource-{mode}"));
        write_video_clip(&scratch.inbox().join("clip.m2v"));
        let output = scratch
            .command()
            .args(["--memory-budget-mode", mode])
            .arg("--watch-folder-auto-convert")
            .arg(scratch.body().to_string())
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "the {mode} status: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let status: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(status["resource_mode"], json!(label), "the {mode} status");
        assert_eq!(status["workers"], json!(workers), "the {mode} status");
        assert_eq!(
            status["delivery_profile"], json!("archival-master"),
            "the mode must not touch the delivery profile: {status}"
        );
        statuses.push((scratch, output));
    }

    // The same clip delivered under the slowest and the fastest mode is
    // the same movie.
    let mut delivered = Vec::new();
    for (index, (scratch, _)) in statuses.into_iter().enumerate() {
        let run = scratch.action("run", &scratch.body());
        assert_eq!(run["counts"]["completed"], json!(1), "run {index}: {run}");
        let output = scratch.out().join("clip.mp4");
        assert_mp4_delivers(&scratch, &output, &format!("resource-{index}"));
        delivered.push(fs::read(&output).unwrap());
        drop(scratch);
    }
    assert_eq!(
        delivered[0],
        delivered[1],
        "the standard and yolo deliveries differ"
    );
    assert_eq!(
        delivered[1],
        delivered[2],
        "the performance and yolo deliveries differ"
    );
}

/// A VIDEO_TS folder and an ISO image carrying the same tree are each one
/// disc-image job, and each plays out through the navigation and extraction
/// chain to the same delivered movie.
#[test]
fn disc_image_folder_and_iso_converge_through_the_playback_chain() {
    let scratch = Scratch::new("disc-image");
    let dvd = scratch.inbox().join("dvd");
    write_video_ts(&dvd);
    write_iso_with_video_ts(&scratch.inbox().join("movie.iso"), &dvd.join("VIDEO_TS"));
    let body = scratch.body();

    let scanned = scratch.action("scan", &body);
    assert_eq!(scanned["scan"]["seen"], json!(2), "the scan: {scanned}");
    let enqueued = scanned["scan"]["enqueued"].as_array().expect("enqueued");
    assert_eq!(enqueued.len(), 2, "the scan: {scanned}");

    let run = scratch.action("run", &body);
    let jobs = run["jobs"].as_array().expect("the jobs");
    assert_eq!(jobs.len(), 2, "the run: {run}");
    for job in jobs {
        assert_eq!(job["state"], json!("completed"), "the run: {run}");
        // The run row carries the human kind label, not the wire enum.
        assert_eq!(job["kind"], json!("disc image"), "the run: {run}");
        assert!(
            job["title_cells"].as_u64().unwrap_or_default() >= 1,
            "the disc image carried no cells: {job}"
        );
        assert!(
            job["title_bytes"].as_u64().unwrap_or_default() > 0,
            "the disc image extracted no bytes: {job}"
        );
    }
    assert_eq!(run["counts"]["completed"], json!(2));

    let folder = scratch.out().join("dvd.mp4");
    let image = scratch.out().join("movie.mp4");
    assert_mp4_delivers(&scratch, &folder, "video-ts");
    assert_mp4_delivers(&scratch, &image, "iso");
    assert_eq!(
        fs::read(&folder).unwrap(),
        fs::read(&image).unwrap(),
        "the folder and the image delivered different movies"
    );
}

/// A queued job can be cancelled and a cancelled job returned to the queue;
/// the retried job then converts.
#[test]
fn cancel_and_retry_return_jobs_to_the_queue() {
    let scratch = Scratch::new("cancel-retry");
    write_video_clip(&scratch.inbox().join("clip.m2v"));
    let body = scratch.body();

    let scanned = scratch.action("scan", &body);
    let job_id = scanned["scan"]["enqueued"][0].as_u64().unwrap();

    // Every action resolves the settings, so the request carries them.
    let mut target = body.as_object().expect("the body").clone();
    target.insert("id".into(), json!(job_id));
    let target = Value::Object(target);

    let cancelled = scratch.action("cancel", &target);
    assert_eq!(cancelled["cancelled"], json!([job_id]));
    assert_eq!(cancelled["counts"]["cancelled"], json!(1));

    let retried = scratch.action("retry", &target);
    assert_eq!(retried["retried"], json!([job_id]));
    assert_eq!(retried["counts"]["queued"], json!(1));

    let run = scratch.action("run", &body);
    assert_eq!(run["counts"]["completed"], json!(1), "the run: {run}");
    assert_mp4_delivers(&scratch, &scratch.out().join("clip.mp4"), "retried");
}

/// Settings persisted under the operation's own keys seed a request that
/// carries none of them — the path the GUI panel takes.
#[test]
fn persisted_settings_seed_a_minimal_request() {
    let scratch = Scratch::new("persisted-settings");
    write_video_clip(&scratch.inbox().join("clip.m2v"));
    let set = |key: &str, value: &str| {
        let output = scratch
            .command()
            .args(["--settings-set", &format!("{key}={value}")])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "persist {key}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    };
    set(
        "watch_folder_auto_convert.folders",
        &scratch.inbox().display().to_string(),
    );
    set(
        "watch_folder_auto_convert.output_dir",
        &scratch.out().display().to_string(),
    );
    set(
        "watch_folder_auto_convert.delivery_profile",
        "archival-master",
    );
    // The registry's default settle window is two seconds; the test wants
    // the fixture released at once.
    set("watch_folder_auto_convert.settle_ms", "0");

    // A bare status carries no folders of its own and still resolves.
    let status = scratch.action_then_body("status", &json!({}));
    assert_eq!(
        status["folders"],
        json!([scratch.inbox().display().to_string()])
    );
    assert_eq!(status["output_dir"], scratch.out().display().to_string());
    assert_eq!(status["delivery_profile"], json!("archival-master"));

    // So does a scan and a run: the saved settings carry the work.
    let run = scratch.action_then_body("run", &json!({}));
    assert_eq!(run["counts"]["completed"], json!(1), "the run: {run}");
    assert_mp4_delivers(&scratch, &scratch.out().join("clip.mp4"), "persisted");
}

#[test]
fn queue_limits_follow_settings_and_request_overrides() {
    let scratch = Scratch::new("queue-controls");
    for (key, value) in [
        ("workers", "7"),
        ("max_depth", "3"),
        ("max_attempts", "9"),
    ] {
        let output = scratch
            .command()
            .args(["--settings-set", &format!("watch_folder_auto_convert.{key}={value}")])
            .output()
            .unwrap();
        assert!(output.status.success(), "setting {key}: {}", String::from_utf8_lossy(&output.stderr));
    }
    let from_settings = scratch.action("status", &scratch.body());
    assert_eq!(from_settings["workers"], json!(7), "{from_settings}");
    assert_eq!(from_settings["max_depth"], json!(3), "{from_settings}");
    assert_eq!(from_settings["max_attempts"], json!(9), "{from_settings}");

    let mut override_body = scratch.body();
    override_body["workers"] = json!(2);
    override_body["max_depth"] = json!(0);
    override_body["max_attempts"] = json!(0);
    let overridden = scratch.action("status", &override_body);
    assert_eq!(overridden["workers"], json!(2), "{overridden}");
    assert_eq!(overridden["max_depth"], json!(0), "{overridden}");
    assert_eq!(overridden["max_attempts"], json!(0), "{overridden}");
}

/// The operation names every refusal: an unknown action, a request without
/// a watch folder, a folder that is not there, and a profile that does not
/// exist.
#[test]
fn invalid_input_is_rejected_by_name() {
    let scratch = Scratch::new("invalid-input");
    write_video_clip(&scratch.inbox().join("clip.m2v"));

    let full = scratch.body();
    let mut frobnicate = full.as_object().expect("the body").clone();
    frobnicate.insert("action".into(), json!("frobnicate"));
    scratch.cli_refusal(
        &[
            "--watch-folder-auto-convert",
            &Value::Object(frobnicate).to_string(),
        ],
        "Unknown watch-folder auto-convert action \"frobnicate\"",
    );

    scratch.cli_refusal(
        &["--watch-folder-auto-convert", &json!({"action": "status"}).to_string()],
        "needs \"folders\" or a saved disc.watch_folder",
    );

    scratch.cli_refusal(
        &[
            "--watch-folder-auto-convert",
            &json!({"action": "status", "folders": []}).to_string(),
        ],
        "needs \"folders\" or a saved disc.watch_folder",
    );

    scratch.cli_refusal(
        &[
            "--watch-folder-auto-convert",
            &json!({
                "action": "status",
                "folders": [scratch.inbox().join("no-such-folder").display().to_string()],
                "output_dir": scratch.out().display().to_string(),
                "delivery_profile": "archival-master",
            })
            .to_string(),
        ],
        "watch folder",
    );

    scratch.cli_refusal(
        &[
            "--watch-folder-auto-convert",
            &json!({
                "action": "status",
                "folders": [scratch.inbox().display().to_string()],
                "output_dir": scratch.out().display().to_string(),
                "delivery_profile": "no-such-profile",
            })
            .to_string(),
        ],
        "Unknown delivery profile \"no-such-profile\"",
    );

    // The action-then-body spelling refuses a body whose action disagrees.
    scratch.cli_refusal(
        &[
            "--watch-folder-auto-convert",
            "run",
            &json!({"action": "scan"}).to_string(),
        ],
        "supplied twice and the two disagree",
    );

    // Nothing was queued by any of the refusals.
    let status = scratch.action("status", &scratch.body());
    assert_eq!(status["counts"]["queued"], json!(0));
    assert_eq!(status["counts"]["completed"], json!(0));
}

/// The command line and the served MCP surface answer alike from one
/// durable queue: the same receipts, the same refusals, and the operation
/// present in the served tool list.
#[test]
fn cli_and_served_mcp_return_matching_results() {
    let scratch = Scratch::new("parity");
    write_video_clip(&scratch.inbox().join("clip.m2v"));
    let body = scratch.body();

    // The command line enqueues and converts; the queue carries the work.
    let scanned = scratch.action_then_body("scan", &body);
    assert_eq!(
        scanned["scan"]["enqueued"]
            .as_array()
            .expect("enqueued")
            .len(),
        1
    );
    let run = scratch.action("run", &body);
    assert_eq!(run["counts"]["completed"], json!(1), "the run: {run}");

    let server = LiveServer::start(scratch.data_dir().to_path_buf());

    // The served surface carries the operation in its tool list.
    let tools = server.tools_list();
    let names: Vec<&str> = tools["tools"]
        .as_array()
        .expect("the tools")
        .iter()
        .filter_map(|tool| tool["name"].as_str())
        .collect();
    assert!(
        names.contains(&"watch_folder_auto_convert"),
        "the served tool list lacks the operation: {names:?}"
    );

    // The served schema comes from the shipped widget, where the watch
    // folder is one path field: the CLI's array spelling normalises to the
    // same list on the wire.
    let mut mcp_body = body.as_object().expect("the body").clone();
    mcp_body["folders"] = json!(scratch.inbox().display().to_string());

    let mut request = mcp_body.clone();
    request.insert("action".into(), json!("status"));
    let mcp_status = server.ok("watch_folder_auto_convert", Value::Object(request.clone()));
    let cli_status = scratch.action("status", &body);
    assert_eq!(cli_status, mcp_status, "the status receipts differ");

    request.insert("action".into(), json!("list"));
    let mcp_list = server.ok("watch_folder_auto_convert", Value::Object(request.clone()));
    let cli_list = scratch.action("list", &body);
    assert_eq!(cli_list, mcp_list, "the list receipts differ");

    // The GUI's envelope spelling carries the same result as the direct one.
    let mut envelope_request = mcp_body.clone();
    envelope_request.insert("action".into(), json!("status"));
    let envelope = server.ok(
        "watch_folder_auto_convert",
        json!({"input": Value::Object(envelope_request).to_string()}),
    );
    assert_eq!(envelope, mcp_status, "the envelope differs");

    // Both entrypoints report the same duplicate scan of the settled folder.
    request.insert("action".into(), json!("scan"));
    let mcp_scan = server.ok("watch_folder_auto_convert", Value::Object(request));
    let cli_scan = scratch.action("scan", &body);
    assert_eq!(cli_scan, mcp_scan, "the scan receipts differ");
    assert_eq!(cli_scan["scan"]["enqueued"].as_array().unwrap().len(), 0);
    assert_eq!(cli_scan["scan"]["duplicates"].as_array().unwrap().len(), 1);

    // Both entrypoints refuse an unknown action by the same name.
    let mut refused_request = mcp_body.clone();
    refused_request.insert("action".into(), json!("frobnicate"));
    let mcp_refusal =
        server.refused("watch_folder_auto_convert", Value::Object(refused_request.clone()));
    assert!(
        mcp_refusal.contains("frobnicate"),
        "the refusal does not name the action: {mcp_refusal}"
    );
    scratch.cli_refusal(
        &[
            "--watch-folder-auto-convert",
            &Value::Object(refused_request).to_string(),
        ],
        "frobnicate",
    );

    // An `input` envelope and direct arguments never mix.
    let mixed = server.refused(
        "watch_folder_auto_convert",
        json!({"input": {"action": "status"}, "action": "status"}),
    );
    assert!(
        mixed.contains("input"),
        "the mixed refusal does not name the envelope: {mixed}"
    );
}

/// Each RPC opens a separate TCP connection. Scans racing through the served
/// surface must still observe one durable queue and claim each input once.
#[test]
fn concurrent_mcp_scans_and_runs_claim_each_job_once() {
    let scratch = Scratch::new("concurrent-mcp");
    write_video_clip(&scratch.inbox().join("clip.m2v"));
    let server = LiveServer::start(scratch.data_dir().to_path_buf());
    let mut scan = scratch.body();
    scan["action"] = json!("scan");
    let start = std::sync::Barrier::new(6);
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..5)
            .map(|_| {
                let request = scan.clone();
                let start = &start;
                let server = &server;
                scope.spawn(move || {
                    start.wait();
                    server.ok("watch_folder_auto_convert", request)
                })
            })
            .collect();
        start.wait();
        for handle in handles {
            let receipt = handle.join().unwrap();
            assert!(receipt["scan"]["seen"].as_u64().unwrap_or_default() <= 1);
        }
    });
    let listed = scratch.action("list", &scratch.body());
    let jobs = listed["jobs"].as_array().unwrap();
    assert_eq!(jobs.len(), 1, "concurrent scans duplicated a job: {listed}");
    assert_eq!(jobs[0]["id"], json!(1));

    let mut run = scratch.body();
    run["action"] = json!("run");
    let start = std::sync::Barrier::new(3);
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..2)
            .map(|_| {
                let request = run.clone();
                let start = &start;
                let server = &server;
                scope.spawn(move || {
                    start.wait();
                    server.ok("watch_folder_auto_convert", request)
                })
            })
            .collect();
        start.wait();
        for handle in handles {
            handle.join().unwrap();
        }
    });
    let status = scratch.action("list", &scratch.body());
    assert_eq!(status["counts"]["completed"], json!(1), "{status}");
    assert_eq!(status["jobs"].as_array().unwrap().len(), 1, "{status}");
    assert!(scratch.out().join("clip.mp4").is_file());
}

/// The shipped operations widget carries the watch-folder control and its
/// recomputed content digest.
#[test]
fn operations_widget_carries_the_watch_folder_control_digest() {
    let text = fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("design/widgets/widget.disc-library.operations.dzv3"),
    )
    .expect("read the operations widget");
    let mut document: Value = serde_json::from_str(&text).expect("parse the operations widget");
    let digest = document["content_digest"]
        .as_str()
        .expect("the content digest")
        .to_owned();

    let control = document["controls"]["watch_folder_auto_convert"]
        .as_object()
        .expect("the watch folder convert control");
    assert_eq!(control["label"], json!("Watch folder convert"));
    let actions: Vec<&str> = control["actions"]
        .as_array()
        .expect("the actions")
        .iter()
        .map(|action| action.as_str().expect("the action name"))
        .collect();
    assert_eq!(
        actions,
        ["status", "list", "scan", "run", "watch", "cancel", "retry"]
    );
    let fields: Vec<&str> = control["fields"]
        .as_array()
        .expect("the fields")
        .iter()
        .map(|field| field.as_str().expect("the field"))
        .collect();
    assert!(fields.contains(&"folders:path"));
    assert!(fields.contains(&"output_dir:path"));
    assert!(fields.contains(&"move_originals:bool"));
    assert!(fields.contains(&"include_subfolders:bool"));
    assert!(fields.contains(&"settle_ms:uint"));
    assert!(fields.contains(&"duration_ms:uint"));
    assert!(fields.contains(&"id:uint"));
    for field in ["workers:uint", "max_depth:uint", "max_attempts:uint"] {
        assert!(fields.contains(&field), "missing {field} in watch control");
    }
    let scopes = document["controls"]["color_scopes"]["fields"]
        .as_array()
        .expect("the merged color scopes fields");
    assert!(scopes.iter().any(|field| field == "workers:uint"));
    let profile = fields
        .iter()
        .find(|field| field.starts_with("delivery_profile:choice:"))
        .expect("the delivery profile field");
    let choices: Vec<&str> = profile
        .splitn(3, ':')
        .nth(2)
        .expect("the choices")
        .split('|')
        .collect();
    assert_eq!(
        choices,
        [
            "archival-master",
            "home-theater-4k-hdr",
            "living-room-1080p",
            "portable",
            "8k-ready"
        ]
    );

    document
        .as_object_mut()
        .expect("the document")
        .remove("content_digest");
    let mut hasher = Sha256::new();
    hasher.update(serde_json::to_string(&document).expect("re-serialize").as_bytes());
    let recomputed = format!(
        "sha256:{}",
        hasher
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    );
    assert_eq!(recomputed, digest, "the operations widget digest drifted");
}
