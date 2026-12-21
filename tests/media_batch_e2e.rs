//! End-to-end checks for the media batch conversion queue and the A/B compare
//! engine.
//!
//! Every check here drives the product through a surface a user or a peer
//! really reaches — the command line verbs, the served JSON-RPC tools, and the
//! saved settings and environment both of those read — and every check reads
//! the media back off the disk the product wrote. The fixtures state no
//! numbers of their own: the pictures are encoded by the product's own H.264
//! encoder, the sound by the product's own Dolby Digital encoder, and the
//! conversions run through the product's own media pipeline.

use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

// The product's own settings resolver and media pipeline, included by path
// exactly as the product lays them out, so a fixture is written by the same
// encoders the converter writes with and read back by the same reader the
// converter reads with.
#[path = "../src/overrides.rs"]
pub mod overrides;
#[path = "../src/media_pipeline/types.rs"]
mod types;
#[path = "../src/media_pipeline/compute.rs"]
mod compute;
#[path = "../src/media_pipeline/metadata.rs"]
mod metadata;
#[path = "../src/media_pipeline/h264_cabac.rs"]
mod h264_cabac;
#[path = "../src/media_pipeline/h264_deblock.rs"]
mod h264_deblock;
#[path = "../src/media_pipeline/h264.rs"]
mod h264;
#[path = "../src/media_pipeline/mp4.rs"]
mod mp4;
#[path = "../src/media_pipeline/mpeg2.rs"]
mod mpeg2;
#[path = "../src/media_pipeline/ac3.rs"]
mod ac3;

/// The shipped code reaches its sibling modules through `super::`, and its own
/// unit tests reach them through `crate::media_pipeline::`; this module
/// satisfies the second path with the modules included above.
mod media_pipeline {
    pub(crate) use crate::compute;
    pub(crate) use crate::h264;
    pub(crate) use crate::types;
}

use compute::ComputeTopology;
use h264::{H264EncoderConfig, RealH264Encoder};
use mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};
use mp4::{AudioTrackSpec, Mp4Writer};
use types::{MediaTags, MemoryPolicy};

// ---------------------------------------------------------------------------
// A private product home for one check
// ---------------------------------------------------------------------------

static HOMES: AtomicUsize = AtomicUsize::new(0);

/// A private product state directory: its own settings, its own checkpoint and
/// its own media, removed when the check ends.
struct Home(PathBuf);

impl Home {
    fn new() -> Self {
        let count = HOMES.fetch_add(1, Ordering::SeqCst);
        let path = std::env::temp_dir().join(format!(
            "disc-media-batch-e2e-{}-{count}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&path).unwrap();
        // The product's own settings rows. The ninth row is the served surface
        // switch, without which `--serve` refuses to start.
        let mut rows = vec![""; 11];
        rows[9] = "true";
        fs::write(path.join("settings"), rows.join("\n")).unwrap();
        Self(path)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Home {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn process(home: &Home) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.env("DISC_LIBRARY_DATA", &home.0);
    command
}

/// Run one command line verb and read the JSON it wrote.
fn verb(home: &Home, flag: &str, request: Value) -> Value {
    let output = process(home)
        .arg(flag)
        .arg(request.to_string())
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{flag} {request}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

/// Run one command line verb with one environment variable set for it.
fn verb_with(home: &Home, name: &str, value: &str, flag: &str, request: Value) -> Value {
    let output = process(home)
        .env(name, value)
        .arg(flag)
        .arg(request.to_string())
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{name} {flag} {request}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

/// Run one command line verb and read the refusal it wrote.
fn refusal(home: &Home, flag: &str, request: Value) -> String {
    let output = process(home)
        .arg(flag)
        .arg(request.to_string())
        .output()
        .unwrap();
    assert!(
        !output.status.success(),
        "{flag} {request} was accepted: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    String::from_utf8_lossy(&output.stderr).to_string()
}

/// Save one setting into the product's own preferences.
fn settings_set(home: &Home, assignment: &str) {
    let output = process(home)
        .args(["--settings-set", assignment])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "--settings-set {assignment}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

// ---------------------------------------------------------------------------
// A served peer
// ---------------------------------------------------------------------------

struct Server(Child);

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

struct Peer {
    _server: Server,
    addr: String,
    key: String,
}

impl Peer {
    fn start(home: &Home) -> Self {
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let mut server = Server(
            process(home)
                .args(["--serve", &port.to_string()])
                .stdout(Stdio::piped())
                .spawn()
                .unwrap(),
        );
        let mut endpoint = String::new();
        BufReader::new(server.0.stdout.take().unwrap())
            .read_line(&mut endpoint)
            .unwrap();
        let addr = format!("127.0.0.1:{port}");
        assert_eq!(endpoint.trim(), format!("http://{addr}/mcp"));
        let key = fs::read_to_string(home.path("harness-v2.key")).unwrap();
        Self {
            _server: server,
            addr,
            key,
        }
    }

    /// Send one envelope and read the whole answer.
    fn envelope(&self, method: &str, params: Value) -> Value {
        let body = json!({"jsonrpc":"2.0","id":1,"method":method,"params":params}).to_string();
        let mut stream = TcpStream::connect(&self.addr).unwrap();
        stream.set_read_timeout(Some(Duration::from_secs(120))).unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\n\r\n{body}",
            self.addr,
            self.key.trim(),
            body.len()
        )
        .unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap()
    }

    /// Call one served method and read the answer it returned.
    fn call(&self, method: &str, params: Value) -> Value {
        let envelope = self.envelope(method, params);
        assert!(envelope.get("error").is_none(), "{envelope}");
        envelope["result"].clone()
    }

    /// Call one served method and read the refusal it returned.
    fn refused(&self, method: &str, params: Value) -> Value {
        let envelope = self.envelope(method, params);
        assert!(envelope.get("error").is_some(), "{envelope}");
        envelope["error"].clone()
    }

    /// Call one advertised tool and read the answer it returned.
    fn tool(&self, name: &str, input: Value) -> Value {
        let result = self.call(
            "tools/call",
            json!({"name":name,"arguments":{"input":input.to_string()}}),
        );
        assert_eq!(result["isError"], false, "{result}");
        result["structuredContent"].clone()
    }

    /// Assert one tool is advertised to a peer.
    fn listed(&self, name: &str) {
        let result = self.call("tools/list", json!({}));
        assert!(
            result["tools"]
                .as_array()
                .unwrap()
                .iter()
                .any(|tool| tool["name"] == name),
            "{name} is not advertised"
        );
    }
}

// ---------------------------------------------------------------------------
// Real media, written by the product's own encoders
// ---------------------------------------------------------------------------

/// The picture size, the frame rate and the picture count of the reference
/// movie fixture, so a comparison states its own difference and nothing else.
const PICTURE_WIDTH: u32 = 64;
const PICTURE_HEIGHT: u32 = 32;
const FRAME_RATE: u32 = 25;
const PICTURES: usize = 8;
/// The picture count of the candidate movie fixture. It runs longer than the
/// reference and holds the same sound, so the two differ in length and in
/// picture and nothing else a comparison has to agree on.
const CANDIDATE_PICTURES: usize = 12;
/// The number of Dolby Digital frames a movie fixture carries. One frame
/// carries 1536 samples per channel.
const SOUND_FRAMES: usize = 3;
const SAMPLES_PER_FRAME: u32 = 1536;

/// Write a real film: an MPEG-2 video elementary stream the product's own
/// demuxer reads.
fn write_film(path: &Path) {
    let bytes = generate_mpeg2_clip(&Mpeg2ClipSpec {
        width: PICTURE_WIDTH as u16,
        height: PICTURE_HEIGHT as u16,
        aspect: VideoAspect::Ratio4x3,
        frame_count: 3,
        telecined: false,
        letterboxed: false,
        luma_level: 100,
    });
    assert!(bytes.len() > 100);
    fs::write(path, bytes).unwrap();
}

/// Write a real movie: pictures encoded by the product's own H.264 encoder and
/// a sound track encoded by the product's own Dolby Digital encoder.
///
/// The luma level, the sound role and the picture count are the things the two
/// fixtures of a comparison differ in, so a measured delta is a real difference
/// between two pieces of media rather than a rounding of one.
fn write_movie(path: &Path, luma: u8, role: ac3::Ac3Role, pictures: usize) {
    let mut encoder = RealH264Encoder::with_config(H264EncoderConfig::new(
        PICTURE_WIDTH as usize,
        PICTURE_HEIGHT as usize,
        FRAME_RATE,
        400,
    ));
    let mut writer = Mp4Writer::create(
        path,
        PICTURE_WIDTH,
        PICTURE_HEIGHT,
        FRAME_RATE,
        &MediaTags {
            title: "Reference".into(),
            ..MediaTags::default()
        },
        &[],
    )
    .expect("the movie writer opens");
    writer.set_video_config(encoder.avcc_record());
    let sound = writer.add_audio(AudioTrackSpec::ac3("Sound", *b"eng", 48_000, 2));
    writer.set_audio_frame_samples(sound, SAMPLES_PER_FRAME);
    let frames = ac3::split_syncframes(&ac3::generate_ac3_stream(SOUND_FRAMES, role));
    assert_eq!(frames.frames.len(), SOUND_FRAMES);
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    for index in 0..pictures {
        let luma_plane = vec![luma; (PICTURE_WIDTH * PICTURE_HEIGHT) as usize];
        let chroma_plane = vec![128u8; (PICTURE_WIDTH * PICTURE_HEIGHT / 4) as usize];
        let (sample, _) = encoder.encode_yuv420p(
            &topology,
            &luma_plane,
            &chroma_plane,
            &chroma_plane,
            (index as u64) * 40_000,
            index == 0,
        );
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .expect("a picture");
    }
    for index in 0..SOUND_FRAMES {
        writer
            .write_audio_sample(sound, &frames.frames[index])
            .expect("a sound sample");
    }
    writer.finish().expect("the movie is finished");
}

/// Write a real wave file: pulse code modulation sound at the stated rate and
/// channel count, every sample distinct so a resample has something to move.
fn write_wave(path: &Path, sample_rate: u32, channels: u16, frames: usize) {
    let stride = 2u32;
    let body = frames * channels as usize * stride as usize;
    let format_length = 18u32;
    let mut out = Vec::with_capacity(12 + 8 + format_length as usize + 8 + body);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(4 + 8 + format_length + 8 + body as u32).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&format_length.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * channels as u32 * stride).to_le_bytes());
    out.extend_from_slice(&((channels as u32 * stride) as u16).to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(body as u32).to_le_bytes());
    for frame in 0..frames {
        for channel in 0..channels {
            let value = (((frame as i32 * 37 + channel as i32 * 91) % 512) - 256) * 64;
            out.extend_from_slice(&(value as i16).to_le_bytes());
        }
    }
    fs::write(path, out).unwrap();
}

/// The digest of the bytes a file holds, measured here rather than taken from
/// the report the product wrote.
fn digest_of(path: &Path) -> String {
    let mut hasher = Sha256::new();
    hasher.update(&fs::read(path).unwrap());
    hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// Assert a written movie really holds the pictures and the sound the product
/// reported, read back out of the file.
///
/// `sound` states how many Dolby Digital samples the file holds, or nothing
/// when the file is expected to carry no sound at all.
fn assert_movie(path: &Path, pictures: usize, sound: Option<usize>) {
    let bytes = fs::read(path).unwrap();
    assert!(bytes.len() > 100, "{} is empty", path.display());
    assert!(
        bytes.windows(4).any(|window| window == b"ftyp"),
        "{} is not a movie",
        path.display()
    );
    assert!(
        bytes.windows(4).any(|window| window == b"mdat"),
        "{} holds no media samples",
        path.display()
    );
    let tracks = mp4::read_tracks(path).unwrap();
    let video = tracks
        .iter()
        .find(|track| track.is_video())
        .expect("a picture track");
    assert_eq!(
        (video.width, video.height),
        (PICTURE_WIDTH, PICTURE_HEIGHT)
    );
    assert_eq!(video.sizes.len(), pictures, "{}", path.display());
    let audio = tracks.iter().find(|track| !track.is_video());
    match sound {
        Some(samples) => {
            let sound = audio.expect("a sound track");
            assert!(sound.is_ac3, "{} holds no Dolby Digital sound", path.display());
            assert_eq!(sound.sizes.len(), samples, "{}", path.display());
        }
        None => assert!(audio.is_none(), "{} carries an unexpected sound", path.display()),
    }
}

/// The rate, the channel count and the whole frames a wave file holds, measured
/// from its own chunks.
fn wave_of(path: &Path) -> (u32, u16, usize) {
    let bytes = fs::read(path).unwrap();
    assert_eq!(&bytes[0..4], b"RIFF");
    assert_eq!(&bytes[8..12], b"WAVE");
    let mut offset = 12;
    let mut rate = 0;
    let mut channels = 0;
    let mut body = 0;
    while offset + 8 <= bytes.len() {
        let kind = &bytes[offset..offset + 4];
        let size = u32::from_le_bytes(bytes[offset + 4..offset + 8].try_into().unwrap()) as usize;
        if kind == b"fmt " {
            channels = u16::from_le_bytes(bytes[offset + 10..offset + 12].try_into().unwrap());
            rate = u32::from_le_bytes(bytes[offset + 12..offset + 16].try_into().unwrap());
        }
        if kind == b"data" {
            body = size;
        }
        offset += 8 + size + (size % 2);
    }
    (rate, channels, body / (2 * channels as usize))
}

// ---------------------------------------------------------------------------
// The queue, driven from the command line
// ---------------------------------------------------------------------------

/// The target a film is converted into: the product's own picture codec and a
/// Dolby Digital sound track, so the plan really re-encodes the pictures.
fn film_target() -> Value {
    json!({
        "format": "mp4",
        "video": {"codec": "h264"},
        "audio_codec": "ac3",
        "audio_tracks": {"all": true},
    })
}

#[test]
fn a_film_is_converted_for_real_and_the_checkpoint_measures_the_file() {
    let home = Home::new();
    let source = home.path("film.m2v");
    write_film(&source);

    let probed = verb(&home, "--batch-convert", json!({"action":"probe","source":source}));
    let facts = &probed["facts"];
    assert_eq!(facts["format"], "m2v", "{probed}");
    assert_eq!(facts["video"]["codec"], "mpeg2", "{probed}");
    assert_eq!(facts["video"]["width"], PICTURE_WIDTH, "{probed}");
    assert_eq!(facts["video"]["height"], PICTURE_HEIGHT, "{probed}");
    assert!(
        facts["video"]["bitrate_kbps"].as_u64().unwrap_or(0) > 0,
        "the probe measured no bitrate: {probed}"
    );
    assert_eq!(facts["audio"], json!([]), "{probed}");

    let added = verb(
        &home,
        "--batch-convert",
        json!({"action":"add","source":source,"target":film_target(),"title":"a film"}),
    );
    let job = &added["job"];
    let id = job["id"].as_str().expect("a job identifier").to_owned();
    assert_eq!(job["phase"], "queued", "{added}");
    assert_eq!(job["facts"]["format"], "m2v", "{added}");
    assert_eq!(job["target"]["format"], "mp4", "{added}");

    let run = verb(&home, "--batch-convert", json!({"action":"run"}));
    let converted = run["converted"].as_array().expect("the run reports every job");
    assert_eq!(converted.len(), 1, "{run}");
    assert_eq!(converted[0]["state"], "done", "{run}");
    let written = PathBuf::from(converted[0]["output"].as_str().expect("an output path"));
    assert_movie(&written, 3, None);

    let size = fs::metadata(&written).unwrap().len();
    assert_eq!(converted[0]["size_bytes"].as_u64(), Some(size), "{run}");
    assert_eq!(
        converted[0]["sha256"].as_str(),
        Some(digest_of(&written).as_str()),
        "{run}"
    );

    let status = verb(&home, "--batch-convert", json!({"action":"status"}));
    assert_eq!(status["jobs"][0]["id"], id, "{status}");
    assert_eq!(status["jobs"][0]["phase"], "done", "{status}");
    assert_eq!(status["jobs"][0]["attempts"], 1, "{status}");
    assert_eq!(
        status["jobs"][0]["output"]["sha256"].as_str(),
        Some(digest_of(&written).as_str()),
        "{status}"
    );
    assert_eq!(
        status["telemetry"]["done"], 1,
        "the queue counted no finished job: {status}"
    );

    let checkpoint = home.path("media-batch-checkpoint.json");
    let document: Value = serde_json::from_str(&fs::read_to_string(&checkpoint).unwrap()).unwrap();
    assert_eq!(document["format"], "media-batch-checkpoint", "{document}");
    assert_eq!(document["jobs"][0]["id"], id, "{document}");
    assert_eq!(document["jobs"][0]["phase"], "done", "{document}");
    assert_eq!(
        document["jobs"][0]["output"]["sha256"].as_str(),
        Some(digest_of(&written).as_str()),
        "{document}"
    );
}

#[test]
fn a_movie_is_carried_across_and_its_sound_is_extracted() {
    let home = Home::new();
    let source = home.path("reference.mp4");
    write_movie(&source, 64, ac3::Ac3Role::Main, PICTURES);
    let delivery = home.path("delivery");
    fs::create_dir_all(&delivery).unwrap();
    settings_set(&home, &format!("convert.output_dir={}", delivery.display()));

    let added = verb(
        &home,
        "--batch-convert",
        json!({"action":"add","source":source,"target":film_target(),"title":"a carried movie"}),
    );
    assert_eq!(added["job"]["target"]["format"], "mp4", "{added}");
    let run = verb(&home, "--batch-convert", json!({"action":"run"}));
    let converted = run["converted"].as_array().expect("the run reports every job");
    assert_eq!(converted[0]["state"], "done", "{run}");
    let carried = PathBuf::from(converted[0]["output"].as_str().expect("an output path"));
    assert_eq!(carried.parent(), Some(delivery.as_path()), "{run}");
    assert_movie(&carried, PICTURES, Some(SOUND_FRAMES));
    assert_eq!(
        converted[0]["size_bytes"].as_u64(),
        Some(fs::metadata(&carried).unwrap().len()),
        "{run}"
    );

    let extracted = verb(
        &home,
        "--batch-convert",
        json!({
            "action":"add","source":source,"target":{
                "format":"wav",
                "audio_codec":"pcm",
                "audio_tracks":{"all":true},
            },
            "title":"the sound of a movie",
        }),
    );
    assert_eq!(extracted["job"]["target"]["format"], "wav", "{extracted}");
    let run = verb(&home, "--batch-convert", json!({"action":"run"}));
    let converted = run["converted"].as_array().expect("the run reports every job");
    assert_eq!(converted[0]["state"], "done", "{run}");
    let wave = PathBuf::from(converted[0]["output"].as_str().expect("an output path"));
    let (rate, channels, frames) = wave_of(&wave);
    assert_eq!(rate, 48_000, "{wave:?}");
    assert_eq!(channels, 2, "{wave:?}");
    assert_eq!(
        frames,
        SOUND_FRAMES * SAMPLES_PER_FRAME as usize,
        "{wave:?}"
    );
    assert_eq!(
        converted[0]["sha256"].as_str(),
        Some(digest_of(&wave).as_str()),
        "{run}"
    );
}

#[test]
fn a_wave_is_resampled_and_remapped_for_real() {
    let home = Home::new();
    let source = home.path("sound.wav");
    write_wave(&source, 48_000, 2, 1_000);
    let delivery = home.path("delivery");
    fs::create_dir_all(&delivery).unwrap();
    settings_set(&home, &format!("convert.output_dir={}", delivery.display()));
    let added = verb(
        &home,
        "--batch-convert",
        json!({
            "action":"add","source":source,"target":{
                "format":"wav",
                "audio_codec":"pcm",
                "audio_tracks":{"all":true},
                "sample_rate":24000,
                "channels":1,
            },
            "title":"a resampled sound",
        }),
    );
    assert_eq!(added["job"]["facts"]["format"], "wav", "{added}");
    let run = verb(&home, "--batch-convert", json!({"action":"run"}));
    let converted = run["converted"].as_array().expect("the run reports every job");
    assert_eq!(converted[0]["state"], "done", "{run}");
    let written = PathBuf::from(converted[0]["output"].as_str().expect("an output path"));
    let (rate, channels, frames) = wave_of(&written);
    assert_eq!(rate, 24_000, "{written:?}");
    assert_eq!(channels, 1, "{written:?}");
    assert_eq!(frames, 500, "the resample moved {frames} frames");
    assert_eq!(
        converted[0]["sha256"].as_str(),
        Some(digest_of(&written).as_str()),
        "{run}"
    );

    let probed = verb(&home, "--batch-convert", json!({"action":"probe","source":written}));
    let facts = &probed["facts"];
    assert_eq!(facts["format"], "wav", "{probed}");
    assert_eq!(facts["audio"][0]["codec"], "pcm", "{probed}");
    assert_eq!(facts["audio"][0]["sample_rate"], 24_000, "{probed}");
    assert_eq!(facts["audio"][0]["channels"], 1, "{probed}");
    assert!(
        facts["audio"][0]["bitrate_kbps"].as_u64().unwrap_or(0) > 0,
        "the probe measured no bitrate: {probed}"
    );
}

// ---------------------------------------------------------------------------
// The comparison, driven from the command line
// ---------------------------------------------------------------------------

#[test]
fn the_comparison_measures_two_real_files() {
    let home = Home::new();
    let reference = home.path("reference.mp4");
    write_movie(&reference, 64, ac3::Ac3Role::Main, PICTURES);
    let candidate = home.path("candidate.mp4");
    write_movie(&candidate, 176, ac3::Ac3Role::Commentary, CANDIDATE_PICTURES);

    let probed = verb(&home, "--ab-compare", json!({"action":"probe","source":reference}));
    let facts = &probed["facts"];
    assert_eq!(facts["format"], "mp4", "{probed}");
    assert_eq!(facts["video"]["codec"], "h264", "{probed}");
    assert_eq!(facts["audio"][0]["codec"], "ac3", "{probed}");
    assert_eq!(facts["audio"][0]["sample_rate"], 48_000, "{probed}");
    assert_eq!(facts["audio"][0]["channels"], 2, "{probed}");

    let measured = verb(
        &home,
        "--ab-compare",
        json!({"reference":reference,"candidate":candidate,"window_ms":100,"stride_ms":100}),
    );
    let metrics = &measured["metrics"];
    let ratio = metrics["psnr_db"].as_f64().expect("a measured ratio");
    assert!(ratio.is_finite() && ratio > 0.0 && ratio < 60.0, "{metrics}");
    let structure = metrics["ssim"].as_f64().expect("a measured structure");
    assert!(structure > 0.0 && structure < 1.0, "{metrics}");
    assert_ne!(
        metrics["bitrate_delta_bps"].as_f64(),
        Some(0.0),
        "the two files measure the same bitrate: {metrics}"
    );
    assert!(
        metrics["loudness_delta_lu"].as_f64().is_some(),
        "the loudness was not measured: {metrics}"
    );
    assert_eq!(measured["windows"], 4, "{measured}");
    assert_eq!(measured["source_ms"], 320, "{measured}");
    assert_eq!(measured["target_ms"], 480, "{measured}");
    assert_eq!(measured["covered_ms"], 300, "{measured}");
}

#[test]
fn a_comparison_of_identical_media_reports_no_difference() {
    let home = Home::new();
    let reference = home.path("reference.mp4");
    write_movie(&reference, 64, ac3::Ac3Role::Main, PICTURES);
    let measured = verb(
        &home,
        "--ab-compare",
        json!({"reference":reference,"candidate":reference}),
    );
    let metrics = &measured["metrics"];
    assert_eq!(metrics["bitrate_delta_bps"], 0.0, "{metrics}");
    assert_eq!(metrics["loudness_delta_lu"], 0.0, "{metrics}");
    assert_eq!(metrics["ssim"], 1.0, "{metrics}");
    // The two files hold the same pictures, so the ratio between them is
    // infinite. JSON carries no infinity, so the report states no number.
    assert!(metrics["psnr_db"].is_null(), "{metrics}");
}

// ---------------------------------------------------------------------------
// The settings, the environment and a request
// ---------------------------------------------------------------------------

#[test]
fn settings_environment_and_a_request_reach_the_queue() {
    let home = Home::new();

    let shipped = verb(&home, "--batch-convert", json!({"action":"status"}));
    assert!(
        shipped["concurrency"].as_u64().unwrap_or(0) > 1,
        "the queue ships a concurrency of one: {shipped}"
    );
    assert_eq!(shipped["retry"]["max_attempts"], 5, "{shipped}");
    assert_eq!(
        shipped["checkpoint"].as_str(),
        Some(home.path("media-batch-checkpoint.json").to_str().unwrap()),
        "{shipped}"
    );

    settings_set(&home, "convert.concurrency=2");
    settings_set(&home, "convert.attempts=9");
    let saved = verb(&home, "--batch-convert", json!({"action":"status"}));
    assert_eq!(saved["concurrency"], 2, "{saved}");
    assert_eq!(saved["retry"]["max_attempts"], 9, "{saved}");

    let environment = verb_with(
        &home,
        "DISC_LIBRARY_CONVERT_CONCURRENCY",
        "4",
        "--batch-convert",
        json!({"action":"status"}),
    );
    assert_eq!(environment["concurrency"], 4, "{environment}");
    assert_eq!(environment["retry"]["max_attempts"], 9, "{environment}");

    let requested = verb(
        &home,
        "--batch-convert",
        json!({"action":"status","concurrency":3,"attempts":2}),
    );
    assert_eq!(requested["concurrency"], 3, "{requested}");
    assert_eq!(requested["retry"]["max_attempts"], 2, "{requested}");

    let refused = refusal(&home, "--batch-convert", json!({"action":"status","attempts":0}));
    assert!(refused.contains("zero attempts"), "{refused}");

    settings_set(&home, "convert.checkpoint=state/queue.json");
    let moved = verb(&home, "--batch-convert", json!({"action":"status"}));
    assert_eq!(
        moved["checkpoint"].as_str(),
        Some(home.path("state/queue.json").to_str().unwrap()),
        "{moved}"
    );
    assert_eq!(moved["jobs"], json!([]), "{moved}");
}

#[test]
fn the_saved_comparison_window_reaches_the_measurement() {
    let home = Home::new();
    let reference = home.path("reference.mp4");
    write_movie(&reference, 64, ac3::Ac3Role::Main, PICTURES);
    let candidate = home.path("candidate.mp4");
    write_movie(&candidate, 176, ac3::Ac3Role::Commentary, CANDIDATE_PICTURES);
    let compare = |request: Value| verb(&home, "--ab-compare", request);
    let narrow = compare(json!({
        "reference":reference,"candidate":candidate,"window_ms":100,"stride_ms":100,
    }));
    let source_ms = narrow["source_ms"].as_u64().expect("a measured length");
    assert_eq!(source_ms, 320, "{narrow}");
    assert_eq!(narrow["windows"], 4, "{narrow}");
    assert_eq!(narrow["covered_ms"], 300, "{narrow}");

    settings_set(&home, "compare.window_ms=100");
    settings_set(&home, "compare.stride_ms=100");
    let saved = compare(json!({"reference":reference,"candidate":candidate}));
    assert_eq!(saved["windows"], narrow["windows"], "{saved}");
    assert_eq!(saved["covered_ms"], narrow["covered_ms"], "{saved}");

    let overridden = compare(json!({
        "reference":reference,"candidate":candidate,"window_ms":1000,
    }));
    assert_eq!(overridden["windows"], narrow["windows"], "{overridden}");
    assert_eq!(overridden["covered_ms"], 0, "{overridden}");

    let shifted = compare(json!({
        "reference":reference,"candidate":candidate,"offset_ms":300,
    }));
    assert_eq!(shifted["windows"], narrow["windows"], "{shifted}");
    assert_eq!(shifted["covered_ms"], 100, "{shifted}");

    let strided = compare(json!({"reference":reference,"candidate":candidate,"stride_ms":50}));
    assert_eq!(strided["windows"], 7, "{strided}");
    assert_eq!(strided["covered_ms"], 500, "{strided}");

    settings_set(&home, "compare.offset_ms=300");
    let moved = compare(json!({"reference":reference,"candidate":candidate}));
    assert_eq!(moved["covered_ms"], 100, "{moved}");
    let unmoved = compare(json!({
        "reference":reference,"candidate":candidate,"offset_ms":0,
    }));
    assert_eq!(unmoved["covered_ms"], 300, "{unmoved}");
}

// ---------------------------------------------------------------------------
// The checkpoint the queue recovers from
// ---------------------------------------------------------------------------

#[test]
fn the_checkpoint_recovers_an_older_marker_and_resaves_clean() {
    let home = Home::new();
    let source = home.path("film.m2v");
    write_film(&source);
    verb(
        &home,
        "--batch-convert",
        json!({"action":"add","source":source,"target":film_target(),"title":"a film"}),
    );
    let run = verb(&home, "--batch-convert", json!({"action":"run"}));
    assert_eq!(run["converted"][0]["state"], "done", "{run}");
    let written = PathBuf::from(run["converted"][0]["output"].as_str().unwrap());
    let checkpoint = home.path("media-batch-checkpoint.json");
    let saved = fs::read_to_string(&checkpoint).unwrap();
    assert!(saved.contains("\"media-batch-checkpoint\""));

    // The marker an earlier copy of the product wrote. Reading it is accepted,
    // so a checkpoint that already exists still loads.
    fs::write(
        &checkpoint,
        saved.replacen("\"media-batch-checkpoint\"", "\"disc-media-batch-checkpoint\"", 1),
    )
    .unwrap();
    let recovered = verb(&home, "--batch-convert", json!({"action":"status"}));
    assert_eq!(recovered["jobs"].as_array().unwrap().len(), 1, "{recovered}");
    assert_eq!(recovered["jobs"][0]["phase"], "done", "{recovered}");
    assert_eq!(
        recovered["jobs"][0]["output"]["sha256"].as_str(),
        Some(digest_of(&written).as_str()),
        "{recovered}"
    );

    // Saving again writes the marker this product uses.
    let resaved = verb(&home, "--batch-convert", json!({"action":"checkpoint"}));
    assert_eq!(resaved["format"], "media-batch-checkpoint", "{resaved}");
    let document: Value = serde_json::from_str(&fs::read_to_string(&checkpoint).unwrap()).unwrap();
    assert_eq!(document["format"], "media-batch-checkpoint", "{document}");
    assert!(
        !fs::read_to_string(&checkpoint).unwrap().contains("disc-media-batch-checkpoint"),
        "the resaved checkpoint still carries the older marker"
    );

    fs::write(
        &checkpoint,
        fs::read_to_string(&checkpoint)
            .unwrap()
            .replacen("\"media-batch-checkpoint\"", "\"unrecognized\"", 1),
    )
    .unwrap();
    let refused = refusal(&home, "--batch-convert", json!({"action":"status"}));
    assert!(refused.contains("unrecognized"), "{refused}");
}

// ---------------------------------------------------------------------------
// The served surface
// ---------------------------------------------------------------------------

#[test]
fn the_served_tools_run_the_queue_and_the_comparison() {
    let home = Home::new();
    let source = home.path("film.m2v");
    write_film(&source);
    let reference = home.path("reference.mp4");
    write_movie(&reference, 64, ac3::Ac3Role::Main, PICTURES);
    let candidate = home.path("candidate.mp4");
    write_movie(&candidate, 176, ac3::Ac3Role::Commentary, CANDIDATE_PICTURES);

    let peer = Peer::start(&home);
    for name in [
        "batch_convert",
        "ab_compare",
        "batch_convert.status",
        "batch_convert.add",
        "batch_convert.run",
        "batch_convert.actions",
        "batch_convert.hold",
        "batch_convert.release",
        "batch_convert.priority",
        "batch_convert.pause",
        "batch_convert.resume",
        "batch_convert.remove",
        "batch_convert.clear_finished",
        "batch_convert.checkpoint",
        "batch_convert.probe",
        "ab_compare.compare",
        "ab_compare.probe",
    ] {
        peer.listed(name);
    }

    let added = peer.tool(
        "batch_convert",
        json!({"action":"add","source":source,"target":film_target(),"title":"a film"}),
    );
    let id = added["job"]["id"].as_str().expect("a job identifier").to_owned();

    let held = peer.tool("batch_convert", json!({"action":"hold","id":id}));
    assert_eq!(held["queue"]["telemetry"]["held"], 1, "{held}");
    assert_eq!(held["queue"]["jobs"][0]["phase"], "held", "{held}");
    let released = peer.tool("batch_convert", json!({"action":"release","id":id}));
    assert_eq!(released["queue"]["telemetry"]["held"], 0, "{released}");
    assert_eq!(released["queue"]["jobs"][0]["phase"], "queued", "{released}");
    let prioritised = peer.tool(
        "batch_convert",
        json!({"action":"priority","id":id,"priority":5}),
    );
    assert_eq!(prioritised["priority"], 5, "{prioritised}");
    let paused = peer.tool("batch_convert", json!({"action":"pause"}));
    assert_eq!(paused["queue"]["paused"], true, "{paused}");
    let resumed = peer.tool("batch_convert", json!({"action":"resume"}));
    assert_eq!(resumed["queue"]["paused"], false, "{resumed}");

    let run = peer.tool("batch_convert", json!({"action":"run","concurrency":2}));
    assert_eq!(run["converted"][0]["state"], "done", "{run}");
    let written = PathBuf::from(run["converted"][0]["output"].as_str().expect("an output"));
    assert_movie(&written, 3, None);
    assert_eq!(
        run["converted"][0]["sha256"].as_str(),
        Some(digest_of(&written).as_str()),
        "{run}"
    );

    let status = peer.call("batch_convert.status", json!({"id":id}));
    assert_eq!(status["jobs"][0]["id"], id, "{status}");
    assert_eq!(status["jobs"][0]["phase"], "done", "{status}");
    let probed = peer.call("batch_convert.probe", json!({"source":reference}));
    assert_eq!(probed["facts"]["video"]["codec"], "h264", "{probed}");

    let second = peer.tool(
        "batch_convert",
        json!({"action":"add","source":source,"target":film_target(),"title":"another film"}),
    );
    let second_id = second["job"]["id"].as_str().expect("a job identifier");
    let actions = peer.tool("batch_convert", json!({"action":"actions"}));
    assert!(actions["actions"].is_array(), "{actions}");
    let checkpointed = peer.tool("batch_convert", json!({"action":"checkpoint"}));
    assert_eq!(checkpointed["format"], "media-batch-checkpoint", "{checkpointed}");
    let drained = peer.tool("batch_convert", json!({"action":"clear-finished"}));
    assert_eq!(drained["removed"], 1, "{drained}");
    let removed = peer.tool("batch_convert", json!({"action":"remove","id":second_id}));
    assert_eq!(removed["queue"]["jobs"], json!([]), "{removed}");

    let measured = peer.call(
        "ab_compare.compare",
        json!({"reference":reference,"candidate":candidate}),
    );
    assert!(
        measured["metrics"]["psnr_db"].as_f64().is_some(),
        "{measured}"
    );
    let probed = peer.tool("ab_compare", json!({"action":"probe","source":candidate}));
    assert_eq!(probed["facts"]["video"]["width"], PICTURE_WIDTH, "{probed}");
    let refused = peer.refused("ab_compare.probe", json!({"source":home.path("nothing.mp4")}));
    assert!(
        refused["message"]
            .as_str()
            .unwrap_or_default()
            .contains("does not exist"),
        "{refused}"
    );
}

// ---------------------------------------------------------------------------
// Every container the converter states is written with its own bytes
// ---------------------------------------------------------------------------

fn container_target(format: &str, audio_codec: &str) -> Value {
    json!({
        "format": format,
        "video": {"codec": "h264"},
        "audio_codec": audio_codec,
        "audio_tracks": {"all": true},
    })
}

fn first_bytes(path: &Path, count: usize) -> Vec<u8> {
    let bytes = fs::read(path).unwrap();
    bytes[..count.min(bytes.len())].to_vec()
}

fn assert_container_magic(path: &Path, format: &str) {
    let head = first_bytes(path, 16);
    let ok = match format {
        "mov" | "mp4" => head.len() >= 12 && &head[4..8] == b"ftyp",
        "mkv" | "webm" => head.starts_with(&[0x1A, 0x45, 0xDF, 0xA3]),
        "avi" => head.len() >= 12 && &head[..4] == b"RIFF" && &head[8..12] == b"AVI ",
        "wmv" => head
            == [
                0x30, 0x26, 0xB2, 0x75, 0x8E, 0x66, 0xCF, 0x11, 0xA6, 0xD9, 0x00, 0xAA, 0x00,
                0x62, 0xCE, 0x6C,
            ],
        "flv" => head.starts_with(b"FLV"),
        "ts" => head.first() == Some(&0x47),
        other => panic!("no magic is named for {other}"),
    };
    assert!(ok, "{format} output starts with the wrong bytes: {head:02x?}");
}

#[test]
fn every_container_is_written_with_its_own_real_bytes() {
    let home = Home::new();
    let source = home.path("reference.mp4");
    write_movie(&source, 64, ac3::Ac3Role::Main, PICTURES);
    let delivery = home.path("delivery");
    fs::create_dir_all(&delivery).unwrap();
    settings_set(&home, &format!("convert.output_dir={}", delivery.display()));

    let targets = [
        ("mp4", "ac3"),
        ("mov", "ac3"),
        ("mkv", "ac3"),
        ("ts", "ac3"),
        ("avi", "ac3"),
        ("wmv", "ac3"),
        ("flv", "aac"),
    ];
    for (format, audio_codec) in targets {
        let added = verb(
            &home,
            "--batch-convert",
            json!({
                "action":"add","source":source,
                "target":container_target(format, audio_codec),
                "title":format!("to {format}"),
            }),
        );
        assert!(
            added["job"]["target"]["format"] == format,
            "the {format} job was refused: {added}"
        );
        let run = verb(&home, "--batch-convert", json!({"action":"run"}));
        let converted = run["converted"].as_array().expect("the run reports every job");
        assert_eq!(
            converted[0]["state"], "done",
            "the {format} conversion failed: {run}"
        );
        let written = PathBuf::from(converted[0]["output"].as_str().expect("an output path"));
        assert_eq!(written.extension().and_then(|e| e.to_str()), Some(format));
        assert_container_magic(&written, format);
        assert!(fs::metadata(&written).unwrap().len() > 0);

        let probed = verb(
            &home,
            "--batch-convert",
            json!({"action":"probe","source":written}),
        );
        assert_eq!(probed["facts"]["format"], format, "{probed}");
        assert_eq!(probed["facts"]["video"]["codec"], "h264", "{probed}");
        assert_eq!(probed["facts"]["video"]["width"], 64, "{probed}");
        assert_eq!(probed["facts"]["video"]["height"], 32, "{probed}");
        assert_eq!(probed["facts"]["audio"][0]["codec"], audio_codec, "{probed}");
        assert_eq!(probed["facts"]["audio"][0]["channels"], 2, "{probed}");
        assert_eq!(
            probed["facts"]["audio"][0]["sample_rate"], 48_000,
            "{probed}"
        );

        let added = verb(
            &home,
            "--batch-convert",
            json!({
                "action":"add","source":written,
                "target":{
                    "format":"wav",
                    "audio_codec":"pcm",
                    "audio_tracks":{"all":true},
                },
                "title":format!("extract sound from {format}"),
            }),
        );
        assert!(added["job"]["id"].is_string(), "{added}");
        let run = verb(&home, "--batch-convert", json!({"action":"run"}));
        let converted = run["converted"].as_array().expect("the run reports every job");
        assert_eq!(
            converted.last().unwrap()["state"],
            "done",
            "extracting sound from {format} failed: {run}"
        );
        let extracted = PathBuf::from(
            converted.last().unwrap()["output"].as_str().expect("an output path"),
        );
        assert_eq!(extracted.extension().and_then(|e| e.to_str()), Some("wav"));
        let extracted_probe = verb(
            &home,
            "--batch-convert",
            json!({"action":"probe","source":extracted}),
        );
        assert_eq!(extracted_probe["facts"]["format"], "wav", "{extracted_probe}");
        assert_eq!(
            extracted_probe["facts"]["audio"][0]["channels"], 2,
            "{extracted_probe}"
        );
        assert_eq!(
            extracted_probe["facts"]["audio"][0]["sample_rate"], 48_000,
            "{extracted_probe}"
        );
        assert!(
            fs::metadata(&extracted).unwrap().len() > 44,
            "no sound was carried out of {format}"
        );
    }
}

#[test]
fn a_film_whose_height_is_not_a_multiple_of_sixteen_is_re_encoded() {
    let home = Home::new();
    let source = home.path("odd-height.m2v");
    let bytes = generate_mpeg2_clip(&Mpeg2ClipSpec {
        width: 160,
        height: 120,
        aspect: VideoAspect::Ratio4x3,
        frame_count: 3,
        telecined: false,
        letterboxed: false,
        luma_level: 100,
    });
    fs::write(&source, bytes).unwrap();
    let delivery = home.path("delivery");
    fs::create_dir_all(&delivery).unwrap();
    settings_set(&home, &format!("convert.output_dir={}", delivery.display()));

    let added = verb(
        &home,
        "--batch-convert",
        json!({"action":"add","source":source,"target":film_target(),"title":"odd height"}),
    );
    assert!(
        added["job"]["target"]["format"] == "mp4",
        "the odd-height job was refused: {added}"
    );
    let run = verb(&home, "--batch-convert", json!({"action":"run"}));
    let converted = run["converted"].as_array().expect("the run reports every job");
    assert_eq!(
        converted[0]["state"], "done",
        "the odd-height conversion failed: {run}"
    );
    let written = PathBuf::from(converted[0]["output"].as_str().expect("an output path"));
    assert_container_magic(&written, "mp4");
    let probed = verb(
        &home,
        "--batch-convert",
        json!({"action":"probe","source":written}),
    );
    assert_eq!(probed["facts"]["video"]["codec"], "h264", "{probed}");
    assert_eq!(probed["facts"]["video"]["width"], 160, "{probed}");
    assert_eq!(probed["facts"]["video"]["height"], 120, "{probed}");
}

fn aac_adts_frames(bytes: &[u8]) -> Vec<Vec<u8>> {
    let mut frames = Vec::new();
    let mut at = 0usize;
    while at < bytes.len() {
        assert!(at + 7 <= bytes.len(), "truncated ADTS header");
        assert_eq!(bytes[at], 0xff, "missing ADTS sync word");
        assert_eq!(bytes[at + 1] & 0xf6, 0xf0, "not an ADTS header");
        let header = if bytes[at + 1] & 1 == 1 { 7 } else { 9 };
        let length = (((bytes[at + 3] as usize) & 0x03) << 11)
            | ((bytes[at + 4] as usize) << 3)
            | ((bytes[at + 5] as usize) >> 5);
        assert!(
            length > header && at + length <= bytes.len(),
            "invalid ADTS frame length"
        );
        frames.push(bytes[at + header..at + length].to_vec());
        at += length;
    }
    frames
}

#[test]
fn an_mp4a_aac_movie_is_read_and_carried_into_real_containers() {
    let home = Home::new();
    let seed = home.path("seed.wav");
    write_wave(&seed, 48_000, 2, 8 * 1024);
    let delivery = home.path("delivery");
    fs::create_dir_all(&delivery).unwrap();
    settings_set(&home, &format!("convert.output_dir={}", delivery.display()));

    let added = verb(
        &home,
        "--batch-convert",
        json!({
            "action":"add","source":seed,
            "target":{"format":"aac","audio_codec":"aac","audio_tracks":{"all":true}},
            "title":"seed AAC",
        }),
    );
    assert!(added["job"]["id"].is_string(), "{added}");
    let run = verb(&home, "--batch-convert", json!({"action":"run"}));
    let converted = run["converted"].as_array().expect("the run reports every job");
    assert_eq!(converted[0]["state"], "done", "AAC seed failed: {run}");
    let aac_path = PathBuf::from(converted[0]["output"].as_str().expect("an output path"));
    let aac_frames = aac_adts_frames(&fs::read(&aac_path).unwrap());
    assert!(aac_frames.len() >= 2, "the AAC seed holds no frames");

    let source = home.path("aac-source.mp4");
    let mut encoder = RealH264Encoder::with_config(H264EncoderConfig::new(
        PICTURE_WIDTH as usize,
        PICTURE_HEIGHT as usize,
        FRAME_RATE,
        400,
    ));
    let mut writer = Mp4Writer::create(
        &source,
        PICTURE_WIDTH,
        PICTURE_HEIGHT,
        FRAME_RATE,
        &MediaTags {
            title: "AAC source".into(),
            ..MediaTags::default()
        },
        &[],
    )
    .expect("the source writer opens");
    writer.set_video_config(encoder.avcc_record());
    let sound = writer.add_audio(AudioTrackSpec::aac(
        "Sound",
        *b"eng",
        48_000,
        2,
        [0x11, 0x90],
    ));
    writer.set_audio_frame_samples(sound, 1024);
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    for index in 0..PICTURES {
        let luma_plane = vec![96u8; (PICTURE_WIDTH * PICTURE_HEIGHT) as usize];
        let chroma_plane = vec![128u8; (PICTURE_WIDTH * PICTURE_HEIGHT / 4) as usize];
        let (sample, _) = encoder.encode_yuv420p(
            &topology,
            &luma_plane,
            &chroma_plane,
            &chroma_plane,
            (index as u64) * 40_000,
            index == 0,
        );
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .expect("a picture");
    }
    for frame in &aac_frames {
        writer
            .write_audio_sample(sound, frame)
            .expect("an AAC frame");
    }
    writer.finish().expect("the AAC source is finished");
    let tracks = mp4::read_tracks(&source).unwrap();
    assert_eq!(
        tracks.iter().find(|track| !track.is_video()).unwrap().codec,
        "mp4a",
        "the source track is not an mp4a AAC track"
    );
    let probed = verb(
        &home,
        "--batch-convert",
        json!({"action":"probe","source":source}),
    );
    assert_eq!(probed["facts"]["format"], "mp4", "{probed}");
    assert_eq!(probed["facts"]["video"]["codec"], "h264", "{probed}");
    assert_eq!(probed["facts"]["audio"][0]["codec"], "aac", "{probed}");
    assert_eq!(probed["facts"]["audio"][0]["sample_rate"], 48_000, "{probed}");
    assert_eq!(probed["facts"]["audio"][0]["channels"], 2, "{probed}");

    for format in ["mp4", "mkv", "mov", "ts", "avi", "wmv", "flv"] {
        let added = verb(
            &home,
            "--batch-convert",
            json!({
                "action":"add","source":source,
                "target":container_target(format, "aac"),
                "title":format!("AAC source to {format}"),
            }),
        );
        assert!(
            added["job"]["target"]["format"] == format,
            "the {format} job was refused: {added}"
        );
        let run = verb(&home, "--batch-convert", json!({"action":"run"}));
        let converted = run["converted"].as_array().expect("the run reports every job");
        let record = converted
            .iter()
            .find(|job| job["id"] == added["job"]["id"])
            .unwrap_or_else(|| panic!("the {format} job did not run: {run}"));
        assert_eq!(
            record["state"], "done",
            "the AAC source to {format} conversion failed: {run}"
        );
        let written = PathBuf::from(record["output"].as_str().expect("an output path"));
        assert_container_magic(&written, format);
        let probed = verb(
            &home,
            "--batch-convert",
            json!({"action":"probe","source":written}),
        );
        assert_eq!(probed["facts"]["format"], format, "{probed}");
        assert_eq!(probed["facts"]["video"]["codec"], "h264", "{probed}");
        assert_eq!(probed["facts"]["audio"][0]["codec"], "aac", "{probed}");
        assert_eq!(probed["facts"]["audio"][0]["sample_rate"], 48_000, "{probed}");
        assert_eq!(probed["facts"]["audio"][0]["channels"], 2, "{probed}");
    }
}

#[test]
fn a_wave_is_written_into_every_audio_document_for_real() {
    let home = Home::new();
    let source = home.path("sound.wav");
    write_wave(&source, 48_000, 2, 1_000);
    let delivery = home.path("delivery");
    fs::create_dir_all(&delivery).unwrap();
    settings_set(&home, &format!("convert.output_dir={}", delivery.display()));

    let targets = [
        ("flac", "flac", "flac"),
        ("alac", "alac", "m4a"),
        ("mp3", "mp3", "mp3"),
        ("aac", "aac", "aac"),
        ("wav", "pcm", "wav"),
    ];
    for (format, audio_codec, extension) in targets {
        let added = verb(
            &home,
            "--batch-convert",
            json!({
                "action":"add","source":source,
                "target":{
                    "format":format,
                    "audio_codec":audio_codec,
                    "audio_tracks":{"all":true},
                },
                "title":format!("to {format}"),
            }),
        );
        assert!(
            added["job"]["target"]["format"] == format,
            "the {format} job was refused: {added}"
        );
        let run = verb(&home, "--batch-convert", json!({"action":"run"}));
        let converted = run["converted"].as_array().expect("the run reports every job");
        assert_eq!(
            converted[0]["state"], "done",
            "the {format} conversion failed: {run}"
        );
        let written = PathBuf::from(converted[0]["output"].as_str().expect("an output path"));
        assert_eq!(written.extension().and_then(|e| e.to_str()), Some(extension));
        let probed = verb(
            &home,
            "--batch-convert",
            json!({"action":"probe","source":written}),
        );
        assert_eq!(probed["facts"]["format"], format, "{probed}");
        assert_eq!(
            probed["facts"]["audio"][0]["codec"],
            if format == "wav" { "pcm" } else { format },
            "{probed}"
        );
        assert_eq!(probed["facts"]["audio"][0]["channels"], 2, "{probed}");
        assert_eq!(probed["facts"]["audio"][0]["sample_rate"], 48_000, "{probed}");
    }
}

// ---------------------------------------------------------------------------
// The product's own writers, read back through the product's own reader
// ---------------------------------------------------------------------------

/// A FLAC STREAMINFO payload the product's reader reads back: the sample
/// rate, the channel count and the depth packed the way the format packs them.
fn flac_streaminfo(rate: u32, channels: u16) -> Vec<u8> {
    let mut info = vec![0u8; 34];
    info[0..2].copy_from_slice(&4096u16.to_be_bytes());
    info[2..4].copy_from_slice(&4096u16.to_be_bytes());
    let mut packed = 0u64;
    packed |= u64::from(rate) << 44;
    packed |= u64::from(channels - 1) << 41;
    packed |= 15u64 << 36;
    info[10..18].copy_from_slice(&packed.to_be_bytes());
    info
}

/// The 36-byte ALAC configuration cookie the product's encoder writes: the
/// size, the name, the frame length, the depth, the channel count and the
/// rate.
fn alac_cookie(rate: u32, channels: u16) -> Vec<u8> {
    let mut cookie = Vec::with_capacity(36);
    cookie.extend_from_slice(&36u32.to_be_bytes());
    cookie.extend_from_slice(b"alac");
    cookie.extend_from_slice(&0u32.to_be_bytes());
    cookie.extend_from_slice(&4096u32.to_be_bytes());
    cookie.push(0);
    cookie.push(16);
    cookie.push(40);
    cookie.push(10);
    cookie.push(14);
    cookie.push(channels as u8);
    cookie.extend_from_slice(&255u16.to_be_bytes());
    cookie.extend_from_slice(&4096u32.to_be_bytes());
    cookie.extend_from_slice(&(rate * u32::from(channels) * 16).to_be_bytes());
    cookie.extend_from_slice(&rate.to_be_bytes());
    cookie
}

/// Write a movie whose sound track carries the given audio codec, with the
/// pictures the product's own H.264 encoder writes.
fn write_movie_with_audio_codec(path: &Path, codec: &str, sound: &[Vec<u8>]) {
    let mut encoder = RealH264Encoder::with_config(H264EncoderConfig::new(
        PICTURE_WIDTH as usize,
        PICTURE_HEIGHT as usize,
        FRAME_RATE,
        400,
    ));
    let mut writer = Mp4Writer::create(
        path,
        PICTURE_WIDTH,
        PICTURE_HEIGHT,
        FRAME_RATE,
        &MediaTags {
            title: "Sound source".into(),
            ..MediaTags::default()
        },
        &[],
    )
    .expect("the movie writer opens");
    writer.set_video_config(encoder.avcc_record());
    let spec = match codec {
        "fLaC" => AudioTrackSpec::flac("Sound", *b"eng", 48_000, 2, flac_streaminfo(48_000, 2)),
        "alac" => AudioTrackSpec::alac("Sound", *b"eng", 48_000, 2, alac_cookie(48_000, 2)),
        ".mp3" => AudioTrackSpec::mp3("Sound", *b"eng", 48_000, 2),
        other => panic!("no audio codec is named {other}"),
    };
    let track = writer.add_audio(spec);
    writer.set_audio_frame_samples(track, 1024);
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    for index in 0..PICTURES {
        let luma_plane = vec![96u8; (PICTURE_WIDTH * PICTURE_HEIGHT) as usize];
        let chroma_plane = vec![128u8; (PICTURE_WIDTH * PICTURE_HEIGHT / 4) as usize];
        let (sample, _) = encoder.encode_yuv420p(
            &topology,
            &luma_plane,
            &chroma_plane,
            &chroma_plane,
            (index as u64) * 40_000,
            index == 0,
        );
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .expect("a picture");
    }
    for frame in sound {
        writer
            .write_audio_sample_with_duration(track, frame, 1024)
            .expect("a sound sample");
    }
    writer.finish().expect("the movie is finished");
}

#[test]
fn an_mp4_sound_track_of_every_codec_is_read_back_with_its_own_shape() {
    let home = Home::new();
    // The configuration each codec carries in its own shape.
    for (codec, configuration) in [("fLaC", 34usize), ("alac", 36), (".mp3", 0)] {
        let path = home.path(&format!("sound-{codec}.mov"));
        let frames: Vec<Vec<u8>> = (0..SOUND_FRAMES)
            .map(|index| vec![index as u8 + 1; 64])
            .collect();
        write_movie_with_audio_codec(&path, codec, &frames);
        let tracks = mp4::read_tracks(&path).unwrap();
        let audio = tracks.iter().find(|track| !track.is_video()).expect("a sound track");
        assert_eq!(audio.codec, codec, "the {codec} track states its codec");
        assert_eq!(&audio.language, b"eng", "the {codec} track states its language");
        assert_eq!(audio.name, "Sound", "the {codec} track states its name");
        assert_eq!(audio.sample_rate, 48_000, "the {codec} track states its rate");
        assert_eq!(audio.channels, 2, "the {codec} track states its channels");
        assert!(
            audio.avcc_record.is_empty(),
            "a {codec} sound track carries no video configuration"
        );
        assert_eq!(
            audio.audio_specific_config, [0, 0],
            "a {codec} sound track carries no AAC configuration"
        );
        assert_eq!(
            audio.audio_config.len(),
            configuration,
            "the {codec} track carries its own configuration"
        );
        assert_eq!(
            audio.sample_durations,
            vec![1024; SOUND_FRAMES],
            "the {codec} track states every sample's length"
        );
        assert_eq!(audio.offsets.len(), SOUND_FRAMES);
        assert!(audio.duration_ticks > 0, "the {codec} track states its length");
        assert!(
            audio.sync_samples.is_empty(),
            "a {codec} sound track carries no sync sample table"
        );
        // The samples the file holds are the samples that were written.
        let mut file = fs::File::open(&path).unwrap();
        let sample = mp4::read_sample(&mut file, audio, 1).unwrap();
        assert_eq!(sample, frames[1], "the {codec} track holds its own samples");
    }
}

#[test]
fn the_mp4_writer_keeps_the_picture_rate_the_durations_and_the_audio_lead() {
    let home = Home::new();
    let path = home.path("timed.mov");
    let mut encoder = RealH264Encoder::with_config(H264EncoderConfig::new(
        PICTURE_WIDTH as usize,
        PICTURE_HEIGHT as usize,
        FRAME_RATE,
        400,
    ));
    let mut writer = Mp4Writer::create(
        &path,
        PICTURE_WIDTH,
        PICTURE_HEIGHT,
        FRAME_RATE,
        &MediaTags {
            title: "Timed".into(),
            ..MediaTags::default()
        },
        &[],
    )
    .expect("the movie writer opens");
    writer.set_video_config(encoder.avcc_record());
    writer.set_picture_rate(25, 1).expect("the picture rate is kept");
    let track = writer.add_audio(AudioTrackSpec::aac("Sound", *b"eng", 48_000, 2, [0x11, 0x90]));
    writer.set_audio_frame_samples(track, 1024);
    // The sound starts a hundred milliseconds after the picture.
    writer.set_audio_lead_ms(track, 100);
    writer.set_audio_media_start(track, 0).expect("the sound start is kept");
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    for index in 0..PICTURES {
        let luma_plane = vec![96u8; (PICTURE_WIDTH * PICTURE_HEIGHT) as usize];
        let chroma_plane = vec![128u8; (PICTURE_WIDTH * PICTURE_HEIGHT / 4) as usize];
        let (sample, _) = encoder.encode_yuv420p(
            &topology,
            &luma_plane,
            &chroma_plane,
            &chroma_plane,
            (index as u64) * 40_000,
            index == 0,
        );
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .expect("a picture");
    }
    // Every picture lasts a tenth of a second, which is the rate the file
    // states.
    writer
        .set_video_durations(&vec![1000; PICTURES])
        .expect("the picture times are kept");
    writer.set_video_delay_ms(0).expect("the picture offset is kept");
    for index in 0..SOUND_FRAMES {
        writer
            .write_audio_sample(track, &[index as u8 + 1; 32])
            .expect("a sound sample");
    }
    writer.finish().expect("the movie is finished");

    let tracks = mp4::read_tracks(&path).unwrap();
    let video = tracks.iter().find(|track| track.is_video()).expect("a picture track");
    assert_eq!(video.timescale, 25, "the file keeps the picture rate it states");
    assert_eq!(
        video.sample_durations,
        vec![1000; PICTURES],
        "the file keeps every picture's own length"
    );
    let audio = tracks.iter().find(|track| !track.is_video()).expect("a sound track");
    // The sound is held back by a hundred milliseconds of its own clock.
    assert_eq!(
        audio.sample_durations[0], 4800,
        "the sound is held back by the lead the file states"
    );
    assert_eq!(
        audio.sample_durations.len(),
        SOUND_FRAMES,
        "the file states every sound sample's length"
    );
    assert_eq!(audio.media_start, 0, "the sound starts where the file states");
}

#[test]
fn an_audio_only_movie_carries_its_sound_and_no_picture() {
    let home = Home::new();
    let path = home.path("sound-only.m4a");
    let mut writer = Mp4Writer::create_audio_only(
        &path,
        &MediaTags {
            title: "Sound only".into(),
            ..MediaTags::default()
        },
        *b"M4A ",
    )
    .expect("the sound writer opens");
    let track = writer.add_audio(AudioTrackSpec::aac("Sound", *b"eng", 48_000, 2, [0x11, 0x90]));
    writer.set_audio_frame_samples(track, 1024);
    for index in 0..SOUND_FRAMES {
        writer
            .write_audio_sample_with_duration(track, &[index as u8 + 1; 32], 1024)
            .expect("a sound sample");
    }
    writer.finish().expect("the sound is finished");
    let tracks = mp4::read_tracks(&path).unwrap();
    assert!(
        tracks.iter().all(|track| !track.is_video()),
        "a sound-only file carries no picture"
    );
    let audio = tracks.iter().find(|track| !track.is_video()).expect("a sound track");
    assert_eq!(audio.codec, "mp4a");
    assert_eq!(audio.sample_rate, 48_000);
    assert_eq!(audio.channels, 2);
}

#[test]
fn an_mpeg2_clip_states_its_rate_and_its_pictures() {
    let home = Home::new();
    let path = home.path("film.m2v");
    write_film(&path);
    let bytes = fs::read(&path).unwrap();
    let rate = mpeg2::frame_rate(&bytes).expect("the clip states its frame rate");
    let header = mpeg2::find_sequence_header(&bytes).expect("the clip has a sequence header");
    assert_eq!(rate, (header.frame_rate_num, header.frame_rate_den));
    assert!(
        matches!(rate, (25, 1) | (30_000, 1_001)),
        "the clip states a frame rate a player knows: {rate:?}"
    );
    let pictures = mpeg2::picture_starts(&bytes);
    assert_eq!(pictures.len(), 3, "the clip holds three pictures");
    let frames = mpeg2::decode_mpeg2(&bytes).expect("the clip decodes");
    assert_eq!(frames.len(), 3, "the clip decodes into three pictures");
    assert!(
        frames.iter().all(|frame| !frame.repeat_first_field),
        "a progressive clip repeats no field"
    );
}

#[test]
fn the_cabac_writer_codes_the_intra_macroblock_types() {
    use h264_cabac::{init_cabac_contexts, CabacEncoder, CabacSliceType};

    let mut contexts = init_cabac_contexts(CabacSliceType::I, 30);
    let fresh = init_cabac_contexts(CabacSliceType::I, 30);
    let mut encoder = CabacEncoder::new();
    assert_eq!(encoder.bit_count(), 0, "a fresh encoder holds no bit");
    encoder.encode_mb_type_i_4x4(&mut contexts, false, false);
    assert_ne!(
        contexts[3], fresh[3],
        "the coded type updates the context it was coded against"
    );
    assert_eq!(
        contexts[4], fresh[4],
        "the type touched no other context"
    );

    // The neighbourhood of the macroblock states which context the type is
    // coded against.
    let mut contexts = init_cabac_contexts(CabacSliceType::I, 30);
    let mut encoder = CabacEncoder::new();
    encoder.encode_mb_type_i_4x4(&mut contexts, true, false);
    assert_ne!(
        contexts[4], fresh[4],
        "the neighbouring macroblock states the context the type is coded against"
    );
    assert_eq!(
        contexts[3], fresh[3],
        "the type touched no other context"
    );

    // The predicted intra macroblock type codes against its own pair.
    let mut contexts = init_cabac_contexts(CabacSliceType::P, 30);
    let fresh = init_cabac_contexts(CabacSliceType::P, 30);
    let mut encoder = CabacEncoder::new();
    encoder.encode_mb_type_p_intra_4x4(&mut contexts);
    assert_ne!(
        contexts[14], fresh[14],
        "the coded type updates the context it was coded against"
    );
    assert_ne!(
        contexts[17], fresh[17],
        "the coded type updates the context it was coded against"
    );

    // A stream of coded macroblock types reaches the bit stream.
    let mut contexts = init_cabac_contexts(CabacSliceType::I, 30);
    let mut encoder = CabacEncoder::new();
    for _ in 0..256 {
        encoder.encode_mb_type_i_4x4(&mut contexts, false, false);
    }
    assert!(
        encoder.bit_count() > 0,
        "coding the macroblock types wrote bits"
    );
}

// ---------------------------------------------------------------------------
// The delivered files, read back by a tool that did not write them
// ---------------------------------------------------------------------------

/// An independent tool that reads a finished file, when this machine has it.
///
/// The product writes these files itself, so only a tool that did not write
/// them can say whether they are the files they claim to be.
fn media_tool(name: &str) -> PathBuf {
    match Command::new(name).arg("-version").output() {
        Ok(result) if result.status.success() => PathBuf::from(name),
        _ => panic!("{name} is not on this machine, so a delivered file cannot be read back independently"),
    }
}

/// The streams an independent probe found in a finished file.
fn probe_with(tool: &Path, file: &Path) -> Vec<Value> {
    let output = Command::new(tool)
        .args(["-v", "error", "-show_streams", "-of", "json"])
        .arg(file)
        .output()
        .expect("the probe runs");
    assert!(
        output.status.success(),
        "{} failed on {}: {}",
        tool.display(),
        file.display(),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        output.stderr.is_empty(),
        "{} reported on {}: {}",
        tool.display(),
        file.display(),
        String::from_utf8_lossy(&output.stderr)
    );
    let report: Value = serde_json::from_slice(&output.stdout).expect("the probe reports json");
    report["streams"]
        .as_array()
        .expect("the probe reports its streams")
        .clone()
}

/// Decode a whole finished file with an independent decoder, which reports
/// every error it meets.
fn decode_with(tool: &Path, file: &Path) {
    let output = Command::new(tool)
        .args(["-v", "error", "-i"])
        .arg(file)
        .args(["-f", "null", "-"])
        .output()
        .expect("the decoder runs");
    assert!(
        output.status.success(),
        "{} failed on {}: {}",
        tool.display(),
        file.display(),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        output.stderr.is_empty(),
        "{} reported on {}: {}",
        tool.display(),
        file.display(),
        String::from_utf8_lossy(&output.stderr)
    );
}

/// The codec names an independent probe found in a file.
fn probed_codecs(tool: &Path, file: &Path) -> Vec<String> {
    probe_with(tool, file)
        .iter()
        .filter_map(|stream| stream["codec_name"].as_str().map(str::to_owned))
        .collect()
}

/// The title an independent probe found in a file.
fn probed_title(tool: &Path, file: &Path) -> String {
    let output = Command::new(tool)
        .args(["-v", "error", "-show_format", "-of", "json"])
        .arg(file)
        .output()
        .expect("the probe runs");
    assert!(
        output.status.success(),
        "{} failed on {}: {}",
        tool.display(),
        file.display(),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        output.stderr.is_empty(),
        "{} reported on {}: {}",
        tool.display(),
        file.display(),
        String::from_utf8_lossy(&output.stderr)
    );
    let report: Value = serde_json::from_slice(&output.stdout).expect("the probe reports json");
    let tags = report["format"]["tags"].as_object().cloned().unwrap_or_default();
    for (key, value) in &tags {
        if key.eq_ignore_ascii_case("title") {
            return value.as_str().unwrap_or_default().to_owned();
        }
    }
    String::new()
}

/// The bytes of sound an independent decoder reads out of a file.
fn decoded_sound_bytes(tool: &Path, file: &Path) -> usize {
    let output = Command::new(tool)
        .args(["-v", "error", "-i"])
        .arg(file)
        .args(["-map", "0:a", "-f", "s16le", "-"])
        .output()
        .expect("the decoder runs");
    assert!(
        output.status.success(),
        "{} failed on {}: {}",
        tool.display(),
        file.display(),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        output.stderr.is_empty(),
        "{} reported on {}: {}",
        tool.display(),
        file.display(),
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout.len()
}

#[test]
fn every_delivered_container_decodes_with_an_independent_tool() {
    let probe_tool = media_tool("ffprobe");
    let decode_tool = media_tool("ffmpeg");
    let home = Home::new();
    let source = home.path("reference.mp4");
    write_movie(&source, 64, ac3::Ac3Role::Main, PICTURES);
    let delivery = home.path("delivery");
    fs::create_dir_all(&delivery).unwrap();
    settings_set(&home, &format!("convert.output_dir={}", delivery.display()));

    for (format, audio_codec, sound_codec) in [
        ("mp4", "aac", "aac"),
        ("mov", "aac", "aac"),
        ("mkv", "aac", "aac"),
        ("ts", "aac", "aac"),
        ("avi", "aac", "aac"),
        ("wmv", "aac", "aac"),
        ("flv", "aac", "aac"),
    ] {
        let added = verb(
            &home,
            "--batch-convert",
            json!({
                "action":"add","source":source,
                "target":container_target(format, audio_codec),
                "title":format!("to {format}"),
            }),
        );
        assert!(
            added["job"]["target"]["format"] == format,
            "the {format} job was refused: {added}"
        );
        let run = verb(&home, "--batch-convert", json!({"action":"run"}));
        let converted = run["converted"].as_array().expect("the run reports every job");
        let record = converted
            .iter()
            .find(|job| job["id"] == added["job"]["id"])
            .unwrap_or_else(|| panic!("the {format} job did not run: {run}"));
        assert_eq!(record["state"], "done", "the {format} conversion failed: {run}");
        let written = PathBuf::from(record["output"].as_str().expect("an output path"));
        let codecs = probed_codecs(&probe_tool, &written);
        assert!(
            codecs.contains(&"h264".to_string()),
            "the {format} file carries no H.264 picture: {codecs:?}"
        );
        assert!(
            codecs.contains(&sound_codec.to_string()),
            "the {format} file carries no {sound_codec} sound: {codecs:?}"
        );
        decode_with(&decode_tool, &written);
    }
}

#[test]
fn every_delivered_audio_codec_decodes_with_an_independent_tool() {
    let probe_tool = media_tool("ffprobe");
    let decode_tool = media_tool("ffmpeg");
    let home = Home::new();
    let source = home.path("sound.wav");
    write_wave(&source, 48_000, 2, 8 * 1024);
    let delivery = home.path("delivery");
    fs::create_dir_all(&delivery).unwrap();
    settings_set(&home, &format!("convert.output_dir={}", delivery.display()));

    for (format, audio_codec, sound_codec) in [
        ("flac", "flac", "flac"),
        ("alac", "alac", "alac"),
        ("mp3", "mp3", "mp3"),
        ("aac", "aac", "aac"),
        ("wav", "pcm", "pcm_s16le"),
    ] {
        let added = verb(
            &home,
            "--batch-convert",
            json!({
                "action":"add","source":source,
                "target":{
                    "format":format,
                    "audio_codec":audio_codec,
                    "audio_tracks":{"all":true},
                },
                "title":format!("to {format}"),
            }),
        );
        assert!(
            added["job"]["target"]["format"] == format,
            "the {format} job was refused: {added}"
        );
        let run = verb(&home, "--batch-convert", json!({"action":"run"}));
        let converted = run["converted"].as_array().expect("the run reports every job");
        let record = converted
            .iter()
            .find(|job| job["id"] == added["job"]["id"])
            .unwrap_or_else(|| panic!("the {format} job did not run: {run}"));
        assert_eq!(record["state"], "done", "the {format} conversion failed: {run}");
        let written = PathBuf::from(record["output"].as_str().expect("an output path"));
        let codecs = probed_codecs(&probe_tool, &written);
        assert!(
            codecs.contains(&sound_codec.to_string()),
            "the {format} file carries no {sound_codec} sound: {codecs:?}"
        );
        decode_with(&decode_tool, &written);
    }
}

#[test]
fn a_real_flac_source_carries_its_title_and_its_cover_into_the_conversion() {
    let probe_tool = media_tool("ffprobe");
    let decode_tool = media_tool("ffmpeg");
    let home = Home::new();

    // A real FLAC file, written by an independent encoder. It carries a title
    // and a cover, and it is not a file the product wrote.
    let source = home.path("titled.flac");
    let written = Command::new(&decode_tool)
        .args(["-v", "error", "-y"])
        .args([
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1:sample_rate=48000",
        ])
        .args(["-f", "lavfi", "-i", "color=c=red:s=16x16:d=1"])
        .args(["-map", "0:a", "-map", "1:v"])
        .args(["-c:v", "png", "-disposition:v", "attached_pic"])
        .args(["-metadata", "title=A titled sound"])
        .arg(&source)
        .output()
        .expect("the encoder runs");
    assert!(
        written.status.success(),
        "the real flac source was not written: {}",
        String::from_utf8_lossy(&written.stderr)
    );
    assert!(
        written.stderr.is_empty(),
        "the encoder reported: {}",
        String::from_utf8_lossy(&written.stderr)
    );

    let delivery = home.path("delivery");
    fs::create_dir_all(&delivery).unwrap();
    settings_set(&home, &format!("convert.output_dir={}", delivery.display()));

    let added = verb(
        &home,
        "--batch-convert",
        json!({
            "action":"add","source":source,
            "target":{"format":"flac","audio_codec":"flac","audio_tracks":{"all":true}},
        }),
    );
    assert!(
        added["job"]["target"]["format"] == "flac",
        "the flac job was refused: {added}"
    );
    let run = verb(&home, "--batch-convert", json!({"action":"run"}));
    let record = run["converted"]
        .as_array()
        .expect("the run reports every job")
        .iter()
        .find(|job| job["id"] == added["job"]["id"])
        .unwrap_or_else(|| panic!("the flac job did not run: {run}"));
    assert_eq!(record["state"], "done", "the flac conversion failed: {run}");
    let output = PathBuf::from(record["output"].as_str().expect("an output path"));

    // The title the source carried is in the converted file.
    assert_eq!(
        probed_title(&probe_tool, &output),
        "A titled sound",
        "the converted file carries no title"
    );
    // The cover the source carried is in the converted file.
    let codecs = probed_codecs(&probe_tool, &output);
    assert!(
        codecs.contains(&"png".to_string()),
        "the converted file carries no cover: {codecs:?}"
    );
    // Every sample of the sound is there, and no silence is added.
    assert_eq!(
        decoded_sound_bytes(&decode_tool, &output),
        decoded_sound_bytes(&decode_tool, &source),
        "the conversion changed the length of the sound"
    );
    decode_with(&decode_tool, &output);
}