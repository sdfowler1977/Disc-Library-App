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
        0, 0, 0, 4, 0, 0, 0, 0, 1, 3, 0xe1, 0x42, 4, 0xf0, 3, 5, 0, 0, 3, 0, 0, 1, 6, 0, 28, 0, 31,
        0xff, 0x90, 0, 0x30, 0x90, 0, 0x30,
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
    assert_eq!(
        width, 64,
        "the {label} delivery changed the picture: {path:?}"
    );
    assert_eq!(
        height, 48,
        "the {label} delivery changed the picture: {path:?}"
    );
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
        self.rpc_with_id(json!(1), name, arguments)
    }

    fn rpc_with_id(&self, id: Value, name: &str, arguments: Value) -> Value {
        let key = fs::read_to_string(self.data.join("server.key"))
            .unwrap()
            .trim()
            .to_owned();
        let request = json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":name,"arguments":arguments}});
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

    fn notify(&self, method: &str, params: Value) -> u16 {
        let key = fs::read_to_string(self.data.join("server.key"))
            .unwrap()
            .trim()
            .to_owned();
        let request = json!({"jsonrpc":"2.0","method":method,"params":params});
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(30)))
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
        let first_line = String::from_utf8_lossy(&response)
            .lines()
            .next()
            .unwrap_or("")
            .to_owned();
        first_line
            .split_whitespace()
            .nth(1)
            .and_then(|code| code.parse::<u16>().ok())
            .unwrap_or(0)
    }

    fn ok(&self, name: &str, arguments: Value) -> Value {
        let result = self.rpc(name, arguments);
        assert_ne!(
            result["isError"],
            json!(true),
            "{name} was refused: {result}"
        );
        result["structuredContent"].clone()
    }

    fn refused(&self, name: &str, arguments: Value) -> String {
        let result = self.rpc(name, arguments);
        assert_eq!(
            result["isError"],
            json!(true),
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

fn write_surround_wav(path: &Path) {
    let frames = 4096u32;
    let channels = 6u16;
    let data_bytes = frames * u32::from(channels) * 2;
    let mut file = fs::File::create(path).unwrap();
    file.write_all(b"RIFF").unwrap();
    file.write_all(&(36 + data_bytes).to_le_bytes()).unwrap();
    file.write_all(b"WAVEfmt ").unwrap();
    file.write_all(&16u32.to_le_bytes()).unwrap();
    file.write_all(&1u16.to_le_bytes()).unwrap();
    file.write_all(&channels.to_le_bytes()).unwrap();
    file.write_all(&44_100u32.to_le_bytes()).unwrap();
    file.write_all(&(44_100 * u32::from(channels) * 2).to_le_bytes())
        .unwrap();
    file.write_all(&(channels * 2).to_le_bytes()).unwrap();
    file.write_all(&16u16.to_le_bytes()).unwrap();
    file.write_all(b"data").unwrap();
    file.write_all(&data_bytes.to_le_bytes()).unwrap();
    for frame in 0..frames {
        for channel in 0..channels {
            let sample =
                (((frame as usize * (usize::from(channel) + 1) * 37) % 1024) as i32 - 512) * 32;
            file.write_all(&(sample as i16).to_le_bytes()).unwrap();
        }
    }
}

fn delivered_aac_layout(path: &Path) -> (u16, u32) {
    let bytes = fs::read(path).unwrap();
    let entry = bytes
        .windows(4)
        .position(|w| w == b"mp4a")
        .expect("AAC sample entry");
    (
        u16::from_be_bytes([bytes[entry + 20], bytes[entry + 21]]),
        u32::from_be_bytes([
            bytes[entry + 28],
            bytes[entry + 29],
            bytes[entry + 30],
            bytes[entry + 31],
        ]) >> 16,
    )
}

#[test]
fn audio_profiles_deliver_source_surround_and_portable_stereo() {
    for (profile, channels) in [("archival-master", 6), ("portable", 2)] {
        let scratch = Scratch::new(profile);
        write_surround_wav(&scratch.inbox().join("surround.wav"));
        let mut body = scratch.body();
        body["delivery_profile"] = json!(profile);
        assert_eq!(scratch.action("scan", &body)["counts"]["queued"], json!(1));
        let result = scratch.action("run", &body);
        assert_eq!(result["counts"]["completed"], json!(1), "{result}");
        let output = scratch.out().join("surround.m4a");
        assert!(output.is_file());
        assert_eq!(delivered_aac_layout(&output), (channels, 48_000));
    }
}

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
    assert_eq!(
        status["counts"]["completed"],
        json!(2),
        "the status: {status}"
    );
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
    let duplicates = scanned["scan"]["duplicates"]
        .as_array()
        .expect("duplicates");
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
    assert_eq!(
        delivered.len(),
        1,
        "the duplicate converted twice: {delivered:?}"
    );
    assert_mp4_delivers(&scratch, &delivered[0], "duplicate");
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
    assert_eq!(
        jobs[0]["summary"]
            .as_str()
            .expect("the summary")
            .contains("#1"),
        true
    );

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
        held["scan"]["enqueued"].as_array().expect("enqueued").len(),
        0,
        "the scan: {held}"
    );

    std::thread::sleep(Duration::from_millis(2_200));
    let released = scratch.action("scan", &body);
    assert_eq!(
        released["scan"]["finished"],
        json!(1),
        "the scan: {released}"
    );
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
    let cores = std::thread::available_parallelism().unwrap().get();
    let mut statuses = Vec::new();
    for (mode, label, workers) in [
        ("standard", "Standard", cores.min(2)),
        ("performance", "Performance", cores.min(2)),
        ("yolo", "YOLO", cores),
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
            status["delivery_profile"],
            json!("archival-master"),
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
        delivered[0], delivered[1],
        "the standard and yolo deliveries differ"
    );
    assert_eq!(
        delivered[1], delivered[2],
        "the performance and yolo deliveries differ"
    );
}

/// A VIDEO_TS folder and an ISO image carrying the same tree are each one
/// disc-image job, and each plays out through the navigation and extraction
/// chain to the same delivered movie.
#[test]
fn disc_image_folder_and_iso_converge_through_the_playback_chain() {
    let scratch = Scratch::new("disc-image");
    let keep = scratch.out().join(".watch-scratch-1");
    fs::create_dir(&keep).unwrap();
    fs::write(keep.join("keep"), b"user data").unwrap();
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

    assert_eq!(fs::read(keep.join("keep")).unwrap(), b"user data");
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
        &[
            "--watch-folder-auto-convert",
            &json!({"action": "status"}).to_string(),
        ],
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
    let mcp_refusal = server.refused(
        "watch_folder_auto_convert",
        Value::Object(refused_request.clone()),
    );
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
        ["status", "list", "scan", "run", "watch", "stop", "cancel", "retry"]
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
    for key in [
        "workers:uint",
        "max_attempts:uint",
        "scan_depth:uint",
        "poll_ms:uint",
        "reconcile_interval_ms:uint",
        "backoff_floor_ms:uint",
        "backoff_ceiling_ms:uint",
        "backoff_growth:float",
    ] {
        assert!(fields.contains(&key), "missing field {key}");
    }
    assert!(fields.contains(&"duration_ms:uint"));
    assert!(fields.contains(&"id:uint"));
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
    hasher.update(
        serde_json::to_string(&document)
            .expect("re-serialize")
            .as_bytes(),
    );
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

#[test]
fn nested_delivery_and_parallel_requests_have_one_owner() {
    let s = Scratch::new("parallel");
    write_tone_wav(&s.inbox.join("music.wav"));
    let mut body = s.body();
    body["folders"] = json!(s.inbox);
    body["output_dir"] = json!(s.inbox.join("converted"));
    body["include_subfolders"] = json!(true);
    body["action"] = json!("run");
    let server = LiveServer::start(s.data.clone());
    std::thread::scope(|scope| {
        let other = scope.spawn(|| server.ok("watch_folder_auto_convert", body.clone()));
        let first = server.ok("watch_folder_auto_convert", body.clone());
        let second = other.join().unwrap();
        assert_eq!(
            first["jobs"].as_array().unwrap().len() + second["jobs"].as_array().unwrap().len(),
            1
        );
    });
    assert_audio_delivers(&s.inbox.join("converted/music.m4a"));
    assert_eq!(s.action("run", &body)["jobs"], json!([]));
    assert_eq!(s.action("list", &body)["counts"]["completed"], 1);
}

#[test]
fn full_identity_and_configurable_traversal() {
    let s = Scratch::new("identity");
    let deep = (0..68).fold(s.inbox.clone(), |p, _| p.join("d"));
    fs::create_dir_all(&deep).unwrap();
    write_tone_wav(&deep.join("first.wav"));
    let mut bytes = fs::read(deep.join("first.wav")).unwrap();
    let pcm = bytes[44..].to_vec();
    for _ in 0..15 {
        bytes.extend_from_slice(&pcm);
    }
    let len = bytes.len() as u32;
    bytes[4..8].copy_from_slice(&(len - 8).to_le_bytes());
    bytes[40..44].copy_from_slice(&(len - 44).to_le_bytes());
    fs::write(deep.join("first.wav"), &bytes).unwrap();
    bytes[len as usize / 2] ^= 1;
    fs::write(deep.join("second.wav"), bytes).unwrap();
    let mut request = s.body();
    request["include_subfolders"] = json!(true);
    request["scan_depth"] = json!(2);
    request["workers"] = json!(1);
    request["max_attempts"] = json!(1);
    assert_eq!(s.action("status", &request)["workers"], 1);
    assert_eq!(
        s.action("scan", &request)["scan"]["unreadable"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    request["scan_depth"] = json!(0);
    assert_eq!(s.action("scan", &request)["counts"]["queued"], 2);
    assert_eq!(s.action("status", &request)["max_attempts"], 1);
}

#[cfg(unix)]
#[test]
fn linked_disc_entries_are_refused() {
    let s = Scratch::new("links");
    let dvd = s.inbox.join("disc");
    write_video_ts(&dvd);
    std::os::unix::fs::symlink(&s.out, dvd.join("VIDEO_TS/link")).unwrap();
    let scan = s.action("scan", &s.body());
    assert_eq!(scan["counts"]["queued"], 0);
    assert!(scan["scan"]["unreadable"][0]["error"]
        .as_str()
        .unwrap()
        .contains("symbolic link"));
}

#[test]
fn running_cancel_prevents_publication_and_move() {
    let s = Scratch::new("running-cancel");
    let input = s.inbox.join("music.wav");
    write_tone_wav(&input);
    let server = LiveServer::start(s.data.clone());
    let mut request = s.body();
    request["folders"] = json!(s.inbox);
    request["move_originals"] = json!(true);
    let checkpoint = s.data.join("watch-folder-convert-queue.json");
    std::thread::scope(|scope| {
        let running = scope.spawn(|| s.action("run", &request));
        loop {
            if let Ok(bytes) = fs::read(&checkpoint) {
                let queue: Value = serde_json::from_slice(&bytes).unwrap();
                if queue["jobs"][0]["state"] == "running" {
                    break;
                }
            }
            assert!(!running.is_finished(), "worker never observed running");
            std::thread::sleep(Duration::from_millis(1));
        }
        let mut cancel = request.clone();
        cancel["action"] = json!("cancel");
        assert_eq!(
            server.ok("watch_folder_auto_convert", cancel)["cancelled"],
            json!([1])
        );
        assert_eq!(running.join().unwrap()["jobs"][0]["state"], "cancelled");
    });
    assert!(input.exists());
    assert!(!s.out.join("music.m4a").exists());
    assert_eq!(s.action("scan", &request)["counts"]["queued"], 0);
}

/// A DVD folder whose outer directory is already older than the settle window
/// must still wait while a nested VIDEO_TS file is being written, and convert
/// cleanly once the nested writes finish and settle.
#[test]
fn nested_dvd_folder_waits_for_active_vob_writes_before_converting() {
    let scratch = Scratch::new("nested-dvd-settle");
    let dvd = scratch.inbox().join("MOVIE");
    write_video_ts(&dvd);
    let vob_path = dvd.join("VIDEO_TS/VTS_01_1.VOB");
    let full_vob = fs::read(&vob_path).unwrap();
    let half_len = (full_vob.len() / 2).max(2048);

    // Let the outer MOVIE directory age past the settle window before writing
    // chunks into the nested VOB file.
    let settle_ms = 1_200u64;
    std::thread::sleep(Duration::from_millis(settle_ms + 150));

    // Write only the first chunk of the VOB while MOVIE's own mtime stays old.
    fs::write(&vob_path, &full_vob[..half_len]).unwrap();
    let mut body = scratch.body();
    body["settle_ms"] = json!(settle_ms);

    let first_scan = scratch.action("scan", &body);
    let settling = first_scan["scan"]["settling"]
        .as_array()
        .expect("settling list");
    assert_eq!(
        settling.len(),
        1,
        "partial nested VOB write must hold DVD folder in settling: {first_scan}"
    );
    assert_eq!(first_scan["scan"]["finished"], json!(0), "{first_scan}");
    assert_eq!(first_scan["counts"]["queued"], json!(0), "{first_scan}");

    // Finish writing the complete VOB payload; it is still fresh and must stay
    // held until the settle window elapses after the final write.
    fs::write(&vob_path, &full_vob).unwrap();
    let second_scan = scratch.action("scan", &body);
    assert_eq!(
        second_scan["scan"]["settling"].as_array().unwrap().len(),
        1,
        "just-finished nested VOB must wait out settle window: {second_scan}"
    );
    assert_eq!(second_scan["counts"]["queued"], json!(0), "{second_scan}");

    // Once the settle window passes after the final nested write, the DVD
    // folder enqueues and converts cleanly end-to-end.
    std::thread::sleep(Duration::from_millis(settle_ms + 150));
    let ready_scan = scratch.action("scan", &body);
    assert!(
        ready_scan["scan"]["settling"]
            .as_array()
            .unwrap()
            .is_empty(),
        "settled DVD folder should release: {ready_scan}"
    );
    assert_eq!(ready_scan["counts"]["queued"], json!(1), "{ready_scan}");

    let run = scratch.action("run", &body);
    assert_eq!(run["counts"]["completed"], json!(1), "{run}");
    assert_eq!(run["jobs"][0]["kind"], json!("disc image"), "{run}");
    assert_mp4_delivers(&scratch, &scratch.out().join("MOVIE.mp4"), "nested-dvd");
}

/// An indefinite watch (no `duration_ms`) streams events to stdout and to its
/// durable JSONL event log, updates live status for CLI and MCP while running,
/// and avoids duplicating idle polling scans.
#[test]
fn indefinite_watch_streams_events_and_persists_live_status_across_cli_and_mcp() {
    let scratch = Scratch::new("indefinite-stream");
    let server = LiveServer::start(scratch.data_dir().to_path_buf());
    let mut watch_body = scratch.body();
    watch_body["poll_ms"] = json!(20);

    struct ChildGuard(Child);
    impl Drop for ChildGuard {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    let mut child = ChildGuard(
        scratch
            .command()
            .args([
                "--watch-folder-auto-convert",
                "watch",
                &watch_body.to_string(),
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn indefinite watch"),
    );
    let mut reader = BufReader::new(child.0.stdout.take().expect("watch stdout"));

    let mut next_event = || -> Value {
        let mut line = String::new();
        let n = reader
            .read_line(&mut line)
            .expect("read streamed watch line");
        assert!(n > 0, "indefinite watch closed stdout unexpectedly");
        serde_json::from_str(line.trim())
            .unwrap_or_else(|err| panic!("invalid JSONL event {line:?}: {err}"))
    };

    // Round 1 scan streams immediately on startup.
    let first = next_event();
    assert_eq!(first["event"], json!("scan"), "{first}");
    assert_eq!(first["round"], json!(1), "{first}");

    // Drop a real video file and wait for the streamed job completion event.
    write_video_clip(&scratch.inbox().join("clip.m2v"));
    let video_event = loop {
        let ev = next_event();
        if ev["event"] == json!("job") {
            break ev;
        }
    };
    assert_eq!(
        video_event["job"]["state"],
        json!("completed"),
        "{video_event}"
    );
    assert_mp4_delivers(&scratch, &scratch.out().join("clip.mp4"), "indef-video");

    // While the indefinite watch is still running, both CLI and MCP status
    // report live watch progress and the durable watch log path.
    let cli_status = scratch.action("status", &scratch.body());
    let mut mcp_req = scratch.body().as_object().unwrap().clone();
    mcp_req["folders"] = json!(scratch.inbox().display().to_string());
    mcp_req.insert("action".into(), json!("status"));
    let mcp_status = server.ok("watch_folder_auto_convert", Value::Object(mcp_req));
    for (label, status) in [("cli", &cli_status), ("mcp", &mcp_status)] {
        assert_eq!(status["counts"]["completed"], json!(1), "{label}: {status}");
        assert_eq!(status["watch"]["active"], json!(true), "{label}: {status}");
        assert_eq!(
            status["watch"]["totals"]["completed"],
            json!(1),
            "{label}: {status}"
        );
        assert!(
            Path::new(status["watch_log"].as_str().expect("watch_log")).is_file(),
            "{label}: watch_log missing: {status}"
        );
    }

    // Let many idle polling rounds pass, then drop a second real audio file.
    std::thread::sleep(Duration::from_millis(350));
    write_tone_wav(&scratch.inbox().join("tone.wav"));
    let audio_event = loop {
        let ev = next_event();
        if ev["event"] == json!("job") {
            break ev;
        }
    };
    assert_eq!(
        audio_event["job"]["state"],
        json!("completed"),
        "{audio_event}"
    );
    assert_audio_delivers(&scratch.out().join("tone.m4a"));

    // Interrupt the indefinite watch process and verify clean lock release and
    // durable persisted event history without idle-scan spam.
    drop(child);

    let after = scratch.action("status", &scratch.body());
    assert_eq!(after["watch"]["active"], json!(false), "{after}");
    assert_eq!(after["counts"]["completed"], json!(2), "{after}");

    let log_path = PathBuf::from(after["watch_log"].as_str().unwrap());
    let log_lines: Vec<Value> = fs::read_to_string(&log_path)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let job_events: Vec<&Value> = log_lines
        .iter()
        .filter(|ev| ev["event"] == json!("job"))
        .collect();
    assert_eq!(
        job_events.len(),
        2,
        "both jobs must be persisted: {log_lines:?}"
    );
    let scan_events: Vec<&Value> = log_lines
        .iter()
        .filter(|ev| ev["event"] == json!("scan"))
        .collect();
    // 350ms at 20ms poll is ~17+ idle rounds; only state transitions should be logged.
    assert!(
        scan_events.len() <= 8,
        "idle polling rounds bloated the persisted watch log ({} scans): {scan_events:?}",
        scan_events.len()
    );
}

/// Indefinite watches can be stopped cleanly via:
/// 1. the public CLI `stop` action across processes (even during a long poll sleep),
/// 2. the public MCP `stop` action while converting real media, and
/// 3. standard MCP `notifications/cancelled` targeting the in-flight `requestId`.
#[test]
fn indefinite_watch_stops_cleanly_via_cli_and_mcp_stop_action_and_mcp_cancellation() {
    let scratch = Scratch::new("stop-and-mcp-cancel");
    let server = LiveServer::start(scratch.data_dir().to_path_buf());

    // 1. CLI indefinite watch with a 30s poll interval stopped from a second CLI process.
    let mut cli_watch_body = scratch.body();
    cli_watch_body["poll_ms"] = json!(30_000);
    let mut child = scratch
        .command()
        .args([
            "--watch-folder-auto-convert",
            "watch",
            &cli_watch_body.to_string(),
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn CLI indefinite watch");
    let mut reader = BufReader::new(child.stdout.take().expect("watch stdout"));
    let mut first_line = String::new();
    assert!(reader.read_line(&mut first_line).unwrap() > 0);
    let first_event: Value = serde_json::from_str(first_line.trim()).unwrap();
    assert_eq!(first_event["event"], json!("scan"), "{first_event}");

    let stop_started = std::time::Instant::now();
    let cli_stop_out = scratch
        .command()
        .args(["--watch-folder-auto-convert", "stop"])
        .output()
        .expect("run CLI stop");
    assert!(
        cli_stop_out.status.success(),
        "CLI stop failed: {}",
        String::from_utf8_lossy(&cli_stop_out.stderr)
    );
    assert!(
        stop_started.elapsed() < Duration::from_secs(5),
        "CLI stop must interrupt 30s poll promptly"
    );
    let cli_stop: Value = serde_json::from_slice(&cli_stop_out.stdout).unwrap();
    assert_eq!(cli_stop["action"], json!("stop"), "{cli_stop}");
    assert_eq!(cli_stop["was_active"], json!(true), "{cli_stop}");
    assert_eq!(cli_stop["stopped"], json!(true), "{cli_stop}");
    assert_eq!(cli_stop["active"], json!(false), "{cli_stop}");

    let status = child.wait().expect("wait for stopped CLI watch");
    assert!(
        status.success(),
        "stopped CLI watch should exit cleanly: {status}"
    );
    let mut tail = String::new();
    reader.read_to_string(&mut tail).unwrap();
    let stopped_summary: Value = serde_json::from_str(tail.trim()).unwrap();
    assert_eq!(
        stopped_summary["event"],
        json!("watch_stopped"),
        "{stopped_summary}"
    );
    assert_eq!(stopped_summary["stopped"], json!(true), "{stopped_summary}");

    // 2. MCP indefinite watch converts a real audio file and stops cleanly via MCP `stop` action.
    let mut mcp_watch_req = scratch.body().as_object().unwrap().clone();
    mcp_watch_req.insert(
        "folders".into(),
        json!(scratch.inbox().display().to_string()),
    );
    mcp_watch_req.insert("poll_ms".into(), json!(20));
    mcp_watch_req.insert("action".into(), json!("watch"));
    let mcp_status_req = {
        let mut req = mcp_watch_req.clone();
        req.insert("action".into(), json!("status"));
        Value::Object(req)
    };

    let (watch_res, stop_res) = std::thread::scope(|scope| {
        let watch_handle = scope.spawn(|| {
            server.ok(
                "watch_folder_auto_convert",
                Value::Object(mcp_watch_req.clone()),
            )
        });
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        loop {
            let st = server.ok("watch_folder_auto_convert", mcp_status_req.clone());
            if st["watch"]["active"] == json!(true) {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "MCP watch did not become active: {st}"
            );
            std::thread::sleep(Duration::from_millis(20));
        }
        write_tone_wav(&scratch.inbox().join("mcp-live.wav"));
        let job_deadline = std::time::Instant::now() + Duration::from_secs(20);
        loop {
            let st = server.ok("watch_folder_auto_convert", mcp_status_req.clone());
            if st["counts"]["completed"].as_u64().unwrap_or(0) >= 1 {
                break;
            }
            assert!(
                std::time::Instant::now() < job_deadline,
                "MCP watch did not convert dropped WAV: {st}"
            );
            std::thread::sleep(Duration::from_millis(25));
        }
        let stop_res = server.ok("watch_folder_auto_convert", json!({"action": "stop"}));
        let watch_res = watch_handle.join().unwrap();
        (watch_res, stop_res)
    });
    assert_eq!(stop_res["was_active"], json!(true), "{stop_res}");
    assert_eq!(stop_res["stopped"], json!(true), "{stop_res}");
    assert_eq!(stop_res["active"], json!(false), "{stop_res}");
    assert_eq!(watch_res["event"], json!("watch_stopped"), "{watch_res}");
    assert_eq!(watch_res["stopped"], json!(true), "{watch_res}");
    assert_eq!(watch_res["totals"]["completed"], json!(1), "{watch_res}");
    assert_audio_delivers(&scratch.out().join("mcp-live.m4a"));

    // 3. MCP indefinite watch with 30s poll interval stopped via MCP `notifications/cancelled`.
    let mut mcp_cancel_req = mcp_watch_req.clone();
    mcp_cancel_req.insert("poll_ms".into(), json!(30_000));
    let cancel_result = std::thread::scope(|scope| {
        let watch_handle = scope.spawn(|| {
            server.rpc_with_id(
                json!(9001),
                "watch_folder_auto_convert",
                Value::Object(mcp_cancel_req),
            )
        });
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        loop {
            let st = server.ok("watch_folder_auto_convert", mcp_status_req.clone());
            if st["watch"]["active"] == json!(true) {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "MCP cancellable watch did not become active: {st}"
            );
            std::thread::sleep(Duration::from_millis(20));
        }
        let cancel_started = std::time::Instant::now();
        let code = server.notify(
            "notifications/cancelled",
            json!({"requestId": 9001, "reason": "stop indefinite watch"}),
        );
        assert_eq!(
            code, 202,
            "notifications/cancelled must return 202 Accepted"
        );
        let res = watch_handle.join().unwrap();
        assert!(
            cancel_started.elapsed() < Duration::from_secs(5),
            "MCP cancellation must interrupt 30s poll promptly"
        );
        res
    });
    assert_ne!(cancel_result["isError"], json!(true), "{cancel_result}");
    let structured = &cancel_result["structuredContent"];
    assert_eq!(structured["event"], json!("watch_stopped"), "{structured}");
    assert_eq!(structured["stopped"], json!(true), "{structured}");
    assert_eq!(structured["cancelled"], json!(true), "{structured}");

    let final_status = server.ok("watch_folder_auto_convert", mcp_status_req);
    assert_eq!(
        final_status["watch"]["active"],
        json!(false),
        "{final_status}"
    );
}

/// Retry backoff floor, ceiling, and growth preserve defaults (250 ms, 30,000 ms,
/// x2.0) and are runtime-configurable through settings, CLI, and MCP.
#[test]
fn retry_backoff_is_runtime_configurable_via_settings_cli_and_mcp_preserving_defaults() {
    let scratch = Scratch::new("retry-backoff");
    let server = LiveServer::start(scratch.data_dir().to_path_buf());

    // 1. Untouched defaults match 250 ms floor, 30,000 ms ceiling, 2.0 growth.
    let defaults = scratch.action("status", &scratch.body());
    assert_eq!(defaults["backoff_floor_ms"], json!(250), "{defaults}");
    assert_eq!(defaults["backoff_ceiling_ms"], json!(30_000), "{defaults}");
    assert_eq!(defaults["backoff_growth"], json!(2.0), "{defaults}");

    // 2. Settings registry persists custom backoff floor, ceiling, and growth for CLI & MCP.
    for pair in [
        "watch_folder_auto_convert.backoff_floor_ms=80",
        "watch_folder_auto_convert.backoff_ceiling_ms=120",
        "watch_folder_auto_convert.backoff_growth=1.5",
    ] {
        let out = scratch
            .command()
            .args(["--settings-set", pair])
            .output()
            .expect("settings-set");
        assert!(
            out.status.success(),
            "settings-set {pair} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    scratch.cli_refusal(
        &[
            "--settings-set",
            "watch_folder_auto_convert.backoff_growth=0.5",
        ],
        "at least 1.0",
    );

    let from_settings = scratch.action("status", &scratch.body());
    assert_eq!(
        from_settings["backoff_floor_ms"],
        json!(80),
        "{from_settings}"
    );
    assert_eq!(
        from_settings["backoff_ceiling_ms"],
        json!(120),
        "{from_settings}"
    );
    assert_eq!(
        from_settings["backoff_growth"],
        json!(1.5),
        "{from_settings}"
    );

    let mut mcp_req = scratch.body().as_object().unwrap().clone();
    mcp_req["folders"] = json!(scratch.inbox().display().to_string());
    mcp_req.insert("action".into(), json!("status"));
    let mcp_status = server.ok("watch_folder_auto_convert", Value::Object(mcp_req.clone()));
    assert_eq!(mcp_status["backoff_floor_ms"], json!(80), "{mcp_status}");
    assert_eq!(mcp_status["backoff_ceiling_ms"], json!(120), "{mcp_status}");
    assert_eq!(mcp_status["backoff_growth"], json!(1.5), "{mcp_status}");

    // 3. Invalid runtime overrides are refused on CLI and MCP.
    let mut bad_ceiling = scratch.body();
    bad_ceiling["backoff_floor_ms"] = json!(500);
    bad_ceiling["backoff_ceiling_ms"] = json!(100);
    scratch.cli_refusal(
        &[
            "--watch-folder-auto-convert",
            "status",
            &bad_ceiling.to_string(),
        ],
        "backoff_ceiling_ms",
    );
    let mut bad_mcp = mcp_req.clone();
    bad_mcp.insert("backoff_growth".into(), json!(0.5));
    let refused = server.refused("watch_folder_auto_convert", Value::Object(bad_mcp));
    assert!(refused.contains("backoff_growth"), "{refused}");

    // 4a. Real failed conversion honors configured short backoff (80ms floor, 120ms ceiling, x1.5)
    // instead of the old hardcoded 250ms->500ms floor. Collect attempts cleanly while waiting on
    // each job's persisted retry_after_ms so host scheduling jitter never causes flaky count splits.
    let now_epoch_ms = || -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0)
    };
    let wait_until_ms = |target_ms: u64| {
        let now = now_epoch_ms();
        if target_ms > now {
            std::thread::sleep(Duration::from_millis(target_ms - now + 15));
        } else {
            std::thread::sleep(Duration::from_millis(15));
        }
    };

    fs::write(
        scratch.inbox().join("corrupt.wav"),
        b"not a valid wav payload",
    )
    .unwrap();
    let mut run_body = scratch.body();
    run_body["max_attempts"] = json!(3);

    let mut attempts: Vec<Value> = Vec::new();
    let mut last_counts = json!({});
    for _ in 0..8 {
        let step = scratch.action("run", &run_body);
        last_counts = step["counts"].clone();
        if let Some(jobs) = step["jobs"].as_array() {
            attempts.extend(jobs.iter().cloned());
        }
        if last_counts["failed"] == json!(1) {
            break;
        }
        if let Some(retry_after) = attempts
            .last()
            .and_then(|row| row.get("retry_after_ms"))
            .and_then(Value::as_u64)
        {
            wait_until_ms(retry_after);
        } else {
            std::thread::sleep(Duration::from_millis(30));
        }
    }
    assert_eq!(attempts.len(), 3, "expected 3 total attempts: {attempts:?}");
    assert_eq!(attempts[0]["state"], json!("queued"), "{attempts:?}");
    assert_eq!(attempts[0]["retry_delay_ms"], json!(120), "{attempts:?}");
    assert_eq!(attempts[1]["state"], json!("queued"), "{attempts:?}");
    assert_eq!(attempts[1]["retry_delay_ms"], json!(120), "{attempts:?}");
    assert_eq!(attempts[2]["state"], json!("failed"), "{attempts:?}");
    assert_eq!(last_counts["failed"], json!(1), "{last_counts}");

    // 4b. Verify strict backoff gating deterministically using a runtime override
    // (5000ms floor, 10000ms ceiling, x1.5 -> 7500ms first retry delay) so an
    // immediate follow-up `run` never dispatches before retry_after_ms even under heavy load.
    fs::write(
        scratch.inbox().join("corrupt-gated.wav"),
        b"second invalid wav payload for backoff gating",
    )
    .unwrap();
    let mut gated_body = scratch.body();
    gated_body["max_attempts"] = json!(3);
    gated_body["backoff_floor_ms"] = json!(5_000);
    gated_body["backoff_ceiling_ms"] = json!(10_000);
    gated_body["backoff_growth"] = json!(1.5);

    let gated_first = scratch.action("run", &gated_body);
    assert_eq!(
        gated_first["jobs"].as_array().unwrap().len(),
        1,
        "{gated_first}"
    );
    assert_eq!(
        gated_first["jobs"][0]["state"],
        json!("queued"),
        "{gated_first}"
    );
    assert_eq!(
        gated_first["jobs"][0]["retry_delay_ms"],
        json!(7_500),
        "{gated_first}"
    );
    let gated_immediate = scratch.action("run", &gated_body);
    assert!(
        gated_immediate["jobs"].as_array().unwrap().is_empty(),
        "job inside 7500ms backoff window must not dispatch early: {gated_immediate}"
    );
}

/// Exclusive per-queue watch ownership across separate OS processes and MCP:
/// a second watcher on the same queue is refused while the first owns it,
/// `stop` cleanly stops the sole owner and reports `stopped:true`/`active:false`,
/// and a new watcher can acquire the queue afterward.
#[test]
fn exclusive_watch_ownership_enforced_across_processes_and_mcp() {
    struct ChildGuard(Option<Child>);
    impl Drop for ChildGuard {
        fn drop(&mut self) {
            if let Some(mut child) = self.0.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }

    let scratch = Scratch::new("exclusive-owner-multiproc");
    let server = LiveServer::start(scratch.data_dir().to_path_buf());

    let mut watch_body = scratch.body();
    watch_body["poll_ms"] = json!(25);

    // 1. Spawn Process 1 running indefinite watch and wait for its round 1 scan.
    let mut child1 = ChildGuard(Some(
        scratch
            .command()
            .args([
                "--watch-folder-auto-convert",
                "watch",
                &watch_body.to_string(),
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn first CLI watcher"),
    ));
    let mut reader1 = BufReader::new(
        child1
            .0
            .as_mut()
            .unwrap()
            .stdout
            .take()
            .expect("first watcher stdout"),
    );
    let mut line = String::new();
    assert!(reader1.read_line(&mut line).unwrap() > 0);
    let first_scan: Value = serde_json::from_str(line.trim()).unwrap();
    assert_eq!(first_scan["event"], json!("scan"), "{first_scan}");

    // 2. Spawn Process 2 trying to watch the same queue -> MUST be refused.
    let second_out = scratch
        .command()
        .args([
            "--watch-folder-auto-convert",
            "watch",
            &watch_body.to_string(),
        ])
        .output()
        .expect("spawn conflicting second CLI watcher");
    assert!(
        !second_out.status.success(),
        "second watcher on the same queue must fail instead of running untracked: {}",
        String::from_utf8_lossy(&second_out.stdout)
    );
    let second_err = String::from_utf8_lossy(&second_out.stderr);
    assert!(
        second_err.contains("already active"),
        "second watcher refusal must name active ownership: {second_err}"
    );

    // 3. Attempting an MCP watch on the same queue while Process 1 owns it -> MUST be refused.
    let mut mcp_watch = watch_body.as_object().unwrap().clone();
    mcp_watch.insert(
        "folders".into(),
        json!(scratch.inbox().display().to_string()),
    );
    mcp_watch.insert("action".into(), json!("watch"));
    let mcp_refusal = server.refused("watch_folder_auto_convert", Value::Object(mcp_watch));
    assert!(
        mcp_refusal.contains("already active"),
        "MCP duplicate watcher must be refused: {mcp_refusal}"
    );

    // 4. Process 1 is still healthy and converts a real WAV dropped into inbox.
    write_tone_wav(&scratch.inbox().join("owner-proof.wav"));
    let job_event = loop {
        line.clear();
        let n = reader1.read_line(&mut line).expect("read from watcher 1");
        assert!(n > 0, "watcher 1 exited prematurely");
        let ev: Value = serde_json::from_str(line.trim()).unwrap();
        if ev["event"] == json!("job") {
            break ev;
        }
    };
    assert_eq!(job_event["job"]["state"], json!("completed"), "{job_event}");
    assert_audio_delivers(&scratch.out().join("owner-proof.m4a"));

    // 5. Public CLI `stop` stops Process 1 and reports stopped:true, active:false.
    let stop_out = scratch
        .command()
        .args(["--watch-folder-auto-convert", "stop"])
        .output()
        .expect("run CLI stop");
    assert!(
        stop_out.status.success(),
        "CLI stop failed: {}",
        String::from_utf8_lossy(&stop_out.stderr)
    );
    let stop_receipt: Value = serde_json::from_slice(&stop_out.stdout).unwrap();
    assert_eq!(stop_receipt["was_active"], json!(true), "{stop_receipt}");
    assert_eq!(stop_receipt["stopped"], json!(true), "{stop_receipt}");
    assert_eq!(stop_receipt["active"], json!(false), "{stop_receipt}");

    let mut proc1 = child1.0.take().unwrap();
    let exit1 = proc1.wait().expect("wait for watcher 1");
    assert!(
        exit1.success(),
        "watcher 1 must exit cleanly on stop: {exit1}"
    );
    let mut tail = String::new();
    reader1.read_to_string(&mut tail).unwrap();
    let final_event: Value = serde_json::from_str(tail.trim()).unwrap();
    assert_eq!(
        final_event["event"],
        json!("watch_stopped"),
        "{final_event}"
    );
    assert_eq!(final_event["stopped"], json!(true), "{final_event}");
    assert_eq!(
        final_event["totals"]["completed"],
        json!(1),
        "{final_event}"
    );

    let after_status = scratch.action("status", &scratch.body());
    assert_eq!(
        after_status["watch"]["active"],
        json!(false),
        "{after_status}"
    );

    // 6. After Process 1 stops, a fresh Process 3 can acquire watch ownership and stop cleanly.
    let mut child3 = ChildGuard(Some(
        scratch
            .command()
            .args([
                "--watch-folder-auto-convert",
                "watch",
                &watch_body.to_string(),
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn replacement CLI watcher"),
    ));
    let mut reader3 = BufReader::new(
        child3
            .0
            .as_mut()
            .unwrap()
            .stdout
            .take()
            .expect("replacement watcher stdout"),
    );
    line.clear();
    assert!(reader3.read_line(&mut line).unwrap() > 0);
    let third_scan: Value = serde_json::from_str(line.trim()).unwrap();
    assert_eq!(third_scan["event"], json!("scan"), "{third_scan}");

    let stop3_out = scratch
        .command()
        .args(["--watch-folder-auto-convert", "stop"])
        .output()
        .expect("stop replacement watcher");
    assert!(stop3_out.status.success());
    let stop3: Value = serde_json::from_slice(&stop3_out.stdout).unwrap();
    assert_eq!(stop3["stopped"], json!(true), "{stop3}");
    assert_eq!(stop3["active"], json!(false), "{stop3}");
    let mut proc3 = child3.0.take().unwrap();
    assert!(proc3.wait().unwrap().success());
}

/// Settled media fingerprints are cached across scans using filesystem change
/// metadata, periodic reconciliation is runtime-configurable across settings,
/// CLI, and MCP, real file/disc changes invalidate the cache immediately, and
/// scanning/hashing is promptly cancellable.
#[test]
fn watch_scan_caches_stable_fingerprints_supports_reconciliation_and_cancels_during_hashing() {
    let scratch = Scratch::new("fingerprint-cache-reconcile");
    let server = LiveServer::start(scratch.data_dir().to_path_buf());

    // 1. Default reconcile_interval_ms is 300,000 ms on CLI and MCP.
    let default_status = scratch.action("status", &scratch.body());
    assert_eq!(
        default_status["reconcile_interval_ms"],
        json!(300_000),
        "{default_status}"
    );

    // 2. Drop real media: an MPEG-2 video clip and a real VIDEO_TS disc folder.
    let clip_path = scratch.inbox().join("clip.m2v");
    let dvd_dir = scratch.inbox().join("MOVIE");
    write_video_clip(&clip_path);
    write_video_ts(&dvd_dir);

    // Scan 1: cold cache hashes both real media inputs.
    let scan1 = scratch.action("scan", &scratch.body());
    assert_eq!(scan1["scan"]["hashed"], json!(2), "{scan1}");
    assert_eq!(scan1["scan"]["cached"], json!(0), "{scan1}");
    assert_eq!(scan1["scan"]["reconciled"], json!(0), "{scan1}");
    assert_eq!(
        scan1["scan"]["enqueued"].as_array().unwrap().len(),
        2,
        "{scan1}"
    );

    // Scan 2 (separate CLI process) and Scan 3 (MCP): both reuse cached fingerprints without rehashing.
    let scan2 = scratch.action("scan", &scratch.body());
    assert_eq!(scan2["scan"]["hashed"], json!(0), "{scan2}");
    assert_eq!(scan2["scan"]["cached"], json!(2), "{scan2}");
    assert_eq!(scan2["scan"]["reconciled"], json!(0), "{scan2}");
    assert_eq!(
        scan2["scan"]["duplicates"].as_array().unwrap().len(),
        2,
        "{scan2}"
    );

    let mut mcp_scan_req = scratch.body().as_object().unwrap().clone();
    mcp_scan_req.insert(
        "folders".into(),
        json!(scratch.inbox().display().to_string()),
    );
    mcp_scan_req.insert("action".into(), json!("scan"));
    let mcp_scan = server.ok(
        "watch_folder_auto_convert",
        Value::Object(mcp_scan_req.clone()),
    );
    assert_eq!(mcp_scan["scan"]["hashed"], json!(0), "{mcp_scan}");
    assert_eq!(mcp_scan["scan"]["cached"], json!(2), "{mcp_scan}");
    assert_eq!(mcp_scan["scan"]["reconciled"], json!(0), "{mcp_scan}");

    // 3. Modifying the real video file invalidates its cache entry immediately while leaving
    // the unchanged VIDEO_TS tree cached.
    let mut updated_video = video_clip_bytes();
    updated_video.extend_from_slice(&[0u8; 64]);
    fs::write(&clip_path, &updated_video).unwrap();
    let scan_after_edit = scratch.action("scan", &scratch.body());
    assert_eq!(
        scan_after_edit["scan"]["hashed"],
        json!(1),
        "{scan_after_edit}"
    );
    assert_eq!(
        scan_after_edit["scan"]["cached"],
        json!(1),
        "{scan_after_edit}"
    );
    assert_eq!(
        scan_after_edit["scan"]["enqueued"]
            .as_array()
            .unwrap()
            .len(),
        1,
        "modified file must enqueue a new job: {scan_after_edit}"
    );

    // 4. Runtime-configurable reconciliation via settings registry across CLI & MCP.
    let set_out = scratch
        .command()
        .args([
            "--settings-set",
            "watch_folder_auto_convert.reconcile_interval_ms=60",
        ])
        .output()
        .expect("settings-set reconcile_interval_ms");
    assert!(
        set_out.status.success(),
        "settings-set failed: {}",
        String::from_utf8_lossy(&set_out.stderr)
    );
    let cli_status = scratch.action("status", &scratch.body());
    assert_eq!(
        cli_status["reconcile_interval_ms"],
        json!(60),
        "{cli_status}"
    );
    let mut mcp_status_req = mcp_scan_req.clone();
    mcp_status_req.insert("action".into(), json!("status"));
    let mcp_status = server.ok("watch_folder_auto_convert", Value::Object(mcp_status_req));
    assert_eq!(
        mcp_status["reconcile_interval_ms"],
        json!(60),
        "{mcp_status}"
    );

    // Wait past the 60ms reconciliation interval -> both settled entries reconcile.
    std::thread::sleep(Duration::from_millis(85));
    let reconciled_scan = scratch.action("scan", &scratch.body());
    assert_eq!(
        reconciled_scan["scan"]["hashed"],
        json!(2),
        "{reconciled_scan}"
    );
    assert_eq!(
        reconciled_scan["scan"]["reconciled"],
        json!(2),
        "{reconciled_scan}"
    );
    assert_eq!(
        reconciled_scan["scan"]["cached"],
        json!(0),
        "{reconciled_scan}"
    );

    // Setting reconcile_interval_ms=0 disables periodic time-based reconciliation.
    let mut meta_only = scratch.body();
    meta_only["reconcile_interval_ms"] = json!(0);
    std::thread::sleep(Duration::from_millis(85));
    let cached_only = scratch.action("scan", &meta_only);
    assert_eq!(cached_only["scan"]["hashed"], json!(0), "{cached_only}");
    assert_eq!(cached_only["scan"]["reconciled"], json!(0), "{cached_only}");
    assert_eq!(cached_only["scan"]["cached"], json!(2), "{cached_only}");

    // 5. Cancelling an MCP watch via `notifications/cancelled` interrupts promptly even
    // when large media files are present in the watched folder.
    let cancel_scratch = Scratch::new("cancel-during-hash");
    let cancel_server = LiveServer::start(cancel_scratch.data_dir().to_path_buf());
    let chunk = vec![0x42u8; 8 * 1024 * 1024];
    for idx in 0..6 {
        fs::write(
            cancel_scratch.inbox().join(format!("bulk-{idx}.mp4")),
            &chunk,
        )
        .unwrap();
    }
    let mut mcp_watch = cancel_scratch.body().as_object().unwrap().clone();
    mcp_watch.insert(
        "folders".into(),
        json!(cancel_scratch.inbox().display().to_string()),
    );
    mcp_watch.insert("poll_ms".into(), json!(30_000));
    mcp_watch.insert("action".into(), json!("watch"));
    let mut mcp_cancel_status = mcp_watch.clone();
    mcp_cancel_status.insert("action".into(), json!("status"));

    let cancel_result = std::thread::scope(|scope| {
        let handle = scope.spawn(|| {
            cancel_server.rpc_with_id(
                json!(9123),
                "watch_folder_auto_convert",
                Value::Object(mcp_watch),
            )
        });
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        loop {
            let st = cancel_server.ok(
                "watch_folder_auto_convert",
                Value::Object(mcp_cancel_status.clone()),
            );
            if st["watch"]["active"] == json!(true) {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "watch did not become active: {st}"
            );
            std::thread::sleep(Duration::from_millis(10));
        }
        let started = std::time::Instant::now();
        let code = cancel_server.notify(
            "notifications/cancelled",
            json!({"requestId": 9123, "reason": "cancel during scan/hash"}),
        );
        assert_eq!(code, 202);
        let res = handle.join().unwrap();
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "cancellation during scan/hash must return promptly"
        );
        res
    });
    assert_ne!(cancel_result["isError"], json!(true), "{cancel_result}");
    let structured = &cancel_result["structuredContent"];
    assert_eq!(structured["event"], json!("watch_stopped"), "{structured}");
    assert_eq!(structured["stopped"], json!(true), "{structured}");
    assert_eq!(structured["cancelled"], json!(true), "{structured}");
}

/// Hidden files and folders (leading `.` on all platforms, plus the Windows
/// `FILE_ATTRIBUTE_HIDDEN` attribute on Windows) are excluded from scanning,
/// conversion, and moving originals until unhidden, consistently across CLI
/// and MCP/RPC on real media material.
#[test]
fn hidden_files_and_folders_are_excluded_until_unhidden() {
    let scratch = Scratch::new("hidden-exclusion");
    let server = LiveServer::start(scratch.data_dir().to_path_buf());

    // Real visible media file alongside hidden media files and folders.
    let visible_wav = scratch.inbox().join("visible.wav");
    write_tone_wav(&visible_wav);

    let dot_clip = scratch.inbox().join(".dot_clip.m2v");
    write_video_clip(&dot_clip);
    let dot_dir = scratch.inbox().join(".dot_staging");
    fs::create_dir_all(&dot_dir).unwrap();
    write_tone_wav(&dot_dir.join("inside_dot.wav"));

    #[cfg(windows)]
    let (win_hidden_clip, win_hidden_dir, win_hidden_dvd) = {
        let hidden_clip = scratch.inbox().join("hidden_clip.m2v");
        write_video_clip(&hidden_clip);
        let hidden_dir = scratch.inbox().join("hidden_staging");
        fs::create_dir_all(&hidden_dir).unwrap();
        write_surround_wav(&hidden_dir.join("inside_hidden_dir.wav"));
        let hidden_dvd = scratch.inbox().join("HIDDEN_DVD");
        write_video_ts(&hidden_dvd);

        disc_os_ffi::fs::set_hidden_attribute(&hidden_clip, true).unwrap();
        disc_os_ffi::fs::set_hidden_attribute(&hidden_dir, true).unwrap();
        disc_os_ffi::fs::set_hidden_attribute(&hidden_dvd, true).unwrap();
        (hidden_clip, hidden_dir, hidden_dvd)
    };

    #[cfg(windows)]
    let expected_hidden_count = 5;
    #[cfg(not(windows))]
    let expected_hidden_count = 2;

    let mut body = scratch.body();
    body["include_subfolders"] = json!(true);
    body["move_originals"] = json!(true);

    // 1. CLI scan excludes every hidden file/folder and enqueues only visible.wav.
    let scan_cli = scratch.action("scan", &body);
    let partial_cli = scan_cli["scan"]["partial"].as_array().expect("partial");
    assert_eq!(
        partial_cli.len(),
        expected_hidden_count,
        "CLI scan must skip all hidden entries: {scan_cli}"
    );
    assert_eq!(
        scan_cli["scan"]["enqueued"]
            .as_array()
            .expect("enqueued")
            .len(),
        1,
        "only visible.wav should enqueue: {scan_cli}"
    );
    assert_eq!(scan_cli["scan"]["finished"], json!(1), "{scan_cli}");

    // 2. MCP/RPC scan agrees with CLI scan and skips the exact same hidden entries.
    let mut mcp_req = body.as_object().unwrap().clone();
    mcp_req.insert(
        "folders".into(),
        json!(scratch.inbox().display().to_string()),
    );
    mcp_req.insert("action".into(), json!("scan"));
    let scan_mcp = server.ok("watch_folder_auto_convert", Value::Object(mcp_req));
    assert_eq!(
        scan_mcp["scan"]["partial"]
            .as_array()
            .expect("partial")
            .len(),
        expected_hidden_count,
        "MCP scan must skip all hidden entries: {scan_mcp}"
    );
    assert_eq!(
        scan_mcp["scan"]["enqueued"]
            .as_array()
            .expect("enqueued")
            .len(),
        0,
        "visible.wav is already queued and hidden entries stay excluded: {scan_mcp}"
    );

    // 3. Running conversion converts and moves ONLY visible.wav; hidden files stay untouched.
    let run_first = scratch.action("run", &body);
    assert_eq!(run_first["counts"]["completed"], json!(1), "{run_first}");
    assert_audio_delivers(&scratch.out().join("visible.m4a"));
    assert!(!visible_wav.exists(), "visible original should move aside");
    assert!(dot_clip.exists(), "dot-hidden clip must remain untouched");
    assert!(
        dot_dir.join("inside_dot.wav").exists(),
        "file inside dot-hidden dir must remain untouched"
    );
    #[cfg(windows)]
    {
        assert!(
            win_hidden_clip.exists(),
            "Windows-hidden clip must remain untouched"
        );
        assert!(
            win_hidden_dir.join("inside_hidden_dir.wav").exists(),
            "file inside Windows-hidden dir must remain untouched"
        );
        assert!(
            win_hidden_dvd.exists(),
            "Windows-hidden DVD folder must remain untouched"
        );
        assert!(
            !scratch.out().join("hidden_clip.mp4").exists(),
            "Windows-hidden clip must not be converted"
        );
        assert!(
            !scratch.out().join("inside_hidden_dir.m4a").exists(),
            "file inside Windows-hidden dir must not be converted"
        );
        assert!(
            !scratch.out().join("HIDDEN_DVD.mp4").exists(),
            "Windows-hidden DVD folder must not be converted"
        );

        // 4. Clearing the Windows hidden attribute releases the real media for conversion.
        disc_os_ffi::fs::set_hidden_attribute(&win_hidden_clip, false).unwrap();
        disc_os_ffi::fs::set_hidden_attribute(&win_hidden_dir, false).unwrap();
        disc_os_ffi::fs::set_hidden_attribute(&win_hidden_dvd, false).unwrap();

        let run_second = scratch.action("run", &body);
        assert_eq!(run_second["counts"]["completed"], json!(4), "{run_second}");
        assert_eq!(
            run_second["scan"]["partial"]
                .as_array()
                .expect("partial")
                .len(),
            2,
            "only the two dot-hidden entries should remain skipped: {run_second}"
        );
        assert_mp4_delivers(
            &scratch,
            &scratch.out().join("hidden_clip.mp4"),
            "unhidden clip",
        );
        assert_audio_delivers(&scratch.out().join("inside_hidden_dir.m4a"));
        assert_mp4_delivers(
            &scratch,
            &scratch.out().join("HIDDEN_DVD.mp4"),
            "unhidden dvd",
        );
    }
}

fn write_multichannel_tone_wav(
    path: &Path,
    sample_rate: u32,
    frames: usize,
    channel_tones_hz: &[Option<f32>],
) {
    let channels = channel_tones_hz.len() as u16;
    assert!(channels >= 1);
    let data_bytes = (frames * usize::from(channels) * 2) as u32;
    let mut file = fs::File::create(path).unwrap();
    file.write_all(b"RIFF").unwrap();
    file.write_all(&(36 + data_bytes).to_le_bytes()).unwrap();
    file.write_all(b"WAVEfmt ").unwrap();
    file.write_all(&16u32.to_le_bytes()).unwrap();
    file.write_all(&1u16.to_le_bytes()).unwrap();
    file.write_all(&channels.to_le_bytes()).unwrap();
    file.write_all(&sample_rate.to_le_bytes()).unwrap();
    file.write_all(&(sample_rate * u32::from(channels) * 2).to_le_bytes())
        .unwrap();
    file.write_all(&(channels * 2).to_le_bytes()).unwrap();
    file.write_all(&16u16.to_le_bytes()).unwrap();
    file.write_all(b"data").unwrap();
    file.write_all(&data_bytes.to_le_bytes()).unwrap();
    for frame in 0..frames {
        let t = frame as f32 / sample_rate as f32;
        for tone in channel_tones_hz {
            let sample = match tone {
                Some(freq_hz) => {
                    ((2.0 * std::f32::consts::PI * freq_hz * t).sin() * 0.8 * i16::MAX as f32)
                        .round() as i16
                }
                None => 0i16,
            };
            file.write_all(&sample.to_le_bytes()).unwrap();
        }
    }
}

fn decode_delivered_m4a(path: &Path) -> (u16, u32, Vec<f32>) {
    let tracks = disc_library::media_pipeline::mp4::read_tracks(path).expect("read M4A tracks");
    let audio = tracks
        .iter()
        .find(|t| t.is_audio())
        .expect("M4A carries an audio track");
    let mut file = fs::File::open(path).expect("open M4A");
    let mut packets = Vec::with_capacity(audio.sizes.len());
    for i in 0..audio.sizes.len() {
        packets.push(
            disc_library::media_pipeline::mp4::read_sample(&mut file, audio, i)
                .expect("read AAC sample"),
        );
    }
    let samples = disc_library::media_pipeline::aac_lc::decode_audio_with_rate(
        &packets,
        usize::from(audio.channels),
        audio.sample_rate,
    )
    .expect("decode AAC-LC audio");
    (audio.channels, audio.sample_rate, samples)
}

fn channel_rms(interleaved: &[f32], channels: usize, ch: usize) -> f64 {
    let total_frames = interleaved.len() / channels;
    assert!(
        total_frames > 2048,
        "decoded audio too short: {total_frames}"
    );
    // Skip encoder/decoder priming at the edges and measure the steady interior.
    let start = total_frames / 4;
    let end = (total_frames * 3) / 4;
    let mut sum_sq = 0.0f64;
    let count = (end - start) as f64;
    for frame in start..end {
        let s = f64::from(interleaved[frame * channels + ch]);
        sum_sq += s * s;
    }
    (sum_sq / count).sqrt()
}

/// Multichannel WAV sources with 3, 4, or 5 channels (and 7.1 in portable
/// stereo) must fold every active channel into the delivered stereo M4A rather
/// than copying only FL/FR and silently dropping center or surround channels.
#[test]
fn multichannel_audio_downmixes_every_channel_into_stereo_delivery() {
    let sample_rate = 48_000u32;
    let frames = 24_000usize; // 0.5 s of real PCM audio

    struct Case {
        tag: &'static str,
        profile: &'static str,
        tones: Vec<Option<f32>>,
        expect_left_loud: bool,
        expect_right_loud: bool,
        expect_balanced: bool,
    }

    let cases = [
        // 3.0 (FL, FR, C): silent fronts, active center -> equal energy in L and R.
        Case {
            tag: "ch3-center-only",
            profile: "archival-master",
            tones: vec![None, None, Some(440.0)],
            expect_left_loud: true,
            expect_right_loud: true,
            expect_balanced: true,
        },
        // 4.0 (FL, FR, SL, SR): silent fronts, tones on channels 3 & 4 -> both L & R active.
        Case {
            tag: "ch4-surrounds-both",
            profile: "archival-master",
            tones: vec![None, None, Some(440.0), Some(660.0)],
            expect_left_loud: true,
            expect_right_loud: true,
            expect_balanced: false,
        },
        // 4.0 (FL, FR, SL, SR): tone only on channel 3 (SL) -> routes to Left.
        Case {
            tag: "ch4-sl-only",
            profile: "portable",
            tones: vec![None, None, Some(440.0), None],
            expect_left_loud: true,
            expect_right_loud: false,
            expect_balanced: false,
        },
        // 4.0 (FL, FR, SL, SR): tone only on channel 4 (SR) -> routes to Right.
        Case {
            tag: "ch4-sr-only",
            profile: "portable",
            tones: vec![None, None, None, Some(660.0)],
            expect_left_loud: false,
            expect_right_loud: true,
            expect_balanced: false,
        },
        // 5.0 (FL, FR, C, SL, SR): silent fronts, center only -> equal energy in L and R.
        Case {
            tag: "ch5-center-only",
            profile: "archival-master",
            tones: vec![None, None, Some(523.25), None, None],
            expect_left_loud: true,
            expect_right_loud: true,
            expect_balanced: true,
        },
        // 5.0 (FL, FR, C, SL, SR): silent fronts & center, SL only -> routes to Left.
        Case {
            tag: "ch5-sl-only",
            profile: "portable",
            tones: vec![None, None, None, Some(440.0), None],
            expect_left_loud: true,
            expect_right_loud: false,
            expect_balanced: false,
        },
        // 5.0 (FL, FR, C, SL, SR): silent fronts & center, SR only -> routes to Right.
        Case {
            tag: "ch5-sr-only",
            profile: "portable",
            tones: vec![None, None, None, None, Some(660.0)],
            expect_left_loud: false,
            expect_right_loud: true,
            expect_balanced: false,
        },
        // 7.1 (FL, FR, C, LFE, SL, SR, SBL, SBR) in portable stereo: back surrounds must fold in.
        Case {
            tag: "ch8-back-surrounds",
            profile: "portable",
            tones: vec![None, None, None, None, None, None, Some(440.0), Some(660.0)],
            expect_left_loud: true,
            expect_right_loud: true,
            expect_balanced: false,
        },
    ];

    for case in &cases {
        let scratch = Scratch::new(case.tag);
        let src = scratch.inbox().join(format!("{}.wav", case.tag));
        write_multichannel_tone_wav(&src, sample_rate, frames, &case.tones);

        let mut body = scratch.body();
        body["delivery_profile"] = json!(case.profile);
        assert_eq!(scratch.action("scan", &body)["counts"]["queued"], json!(1));
        let result = scratch.action("run", &body);
        assert_eq!(
            result["counts"]["completed"],
            json!(1),
            "{}: {result}",
            case.tag
        );

        let out = scratch.out().join(format!("{}.m4a", case.tag));
        assert!(out.is_file(), "{}: missing {}", case.tag, out.display());
        assert_eq!(delivered_aac_layout(&out), (2, 48_000), "{}", case.tag);

        let (ch, sr, pcm) = decode_delivered_m4a(&out);
        assert_eq!((ch, sr), (2, 48_000), "{}", case.tag);
        let rms_l = channel_rms(&pcm, 2, 0);
        let rms_r = channel_rms(&pcm, 2, 1);

        if case.expect_left_loud {
            assert!(
                rms_l > 0.08,
                "{}: expected non-silent Left channel after stereo downmix, got rms_l={rms_l:.5} rms_r={rms_r:.5}",
                case.tag
            );
        } else {
            assert!(
                rms_l < 0.02,
                "{}: expected quiet Left channel, got rms_l={rms_l:.5} rms_r={rms_r:.5}",
                case.tag
            );
        }
        if case.expect_right_loud {
            assert!(
                rms_r > 0.08,
                "{}: expected non-silent Right channel after stereo downmix, got rms_l={rms_l:.5} rms_r={rms_r:.5}",
                case.tag
            );
        } else {
            assert!(
                rms_r < 0.02,
                "{}: expected quiet Right channel, got rms_l={rms_l:.5} rms_r={rms_r:.5}",
                case.tag
            );
        }
        if case.expect_balanced {
            let diff = (rms_l - rms_r).abs();
            assert!(
                diff < 0.05 * rms_l.max(rms_r),
                "{}: expected balanced center downmix, got rms_l={rms_l:.5} rms_r={rms_r:.5}",
                case.tag
            );
        }
    }
}
