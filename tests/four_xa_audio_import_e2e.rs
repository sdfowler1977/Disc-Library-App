//! Real files and loopback requests through the shipped product. Fixture
//! containers are built in process from an encoder written against the shared
//! step and index tables, never from a captured blob.
#[path = "support/movie_rpc.rs"]
mod movie_rpc;

use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

/// Step sizes indexed by the adaptive step index of one channel.
const STEP: [i32; 89] = [
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60, 66,
    73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408,
    449, 494, 544, 598, 658, 724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066,
    2272, 2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630,
    9493, 10442, 11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794,
    32767,
];

/// Step index movement carried by each nibble value.
const INDEX: [i32; 16] = [-1, -1, -1, -1, 2, 4, 6, 8, -1, -1, -1, -1, 2, 4, 6, 8];

/// The sample and step index one nibble produces from a channel state.
fn advance(predictor: i32, step_index: usize, nibble: u8) -> (i32, usize) {
    let step = STEP[step_index];
    let index = (step_index as i32 + INDEX[nibble as usize]).clamp(0, 88) as usize;
    let delta = ((2 * i32::from(nibble & 7) + 1) * step) >> 4;
    let sample = if nibble & 8 != 0 {
        predictor - delta
    } else {
        predictor + delta
    };
    (sample.clamp(-32768, 32767), index)
}

/// One encoded segment and the samples its bytes decode to.
///
/// The codec is lossy: the encoder tracks its own reconstruction, so a nibble
/// that lands closest to a target still misses it. Tests therefore compare
/// against `planes`, never against the request that produced them.
struct Encoded {
    bytes: Vec<u8>,
    planes: Vec<Vec<i16>>,
}

/// Encode one channel of a segment, choosing the closest nibble per sample,
/// and return both the nibble bytes and the samples they carry.
fn encode_channel(samples: &[i16], predictor: i16, step: u16) -> (Vec<u8>, Vec<i16>) {
    let mut predictor = i32::from(predictor);
    let mut step = usize::from(step);
    let mut out = Vec::with_capacity(samples.len() / 2);
    let mut plane = Vec::with_capacity(samples.len());
    for pair in samples.chunks(2) {
        let mut byte = 0u8;
        for (slot, &target) in pair.iter().enumerate() {
            let mut best = 0u8;
            let mut best_error = i64::MAX;
            for nibble in 0u8..16 {
                let (value, _) = advance(predictor, step, nibble);
                let error = i64::from(value) - i64::from(target);
                if error.abs() < best_error {
                    best_error = error.abs();
                    best = nibble;
                }
            }
            let (value, index) = advance(predictor, step, best);
            predictor = value;
            step = index;
            plane.push(value as i16);
            byte |= best << (4 * usize::from(slot == 1) as u32);
        }
        out.push(byte);
    }
    (out, plane)
}

/// Build one encoded segment: per-channel predictors, then step indices, then
/// the per-channel nibble streams, exactly as the container records them.
fn segment(channels: &[Vec<i16>], predictor: i16, step: u16) -> Encoded {
    let count = channels.len();
    let mut out = Vec::new();
    for _ in 0..count {
        out.extend_from_slice(&predictor.to_le_bytes());
    }
    for _ in 0..count {
        out.extend_from_slice(&step.to_le_bytes());
    }
    let mut planes = Vec::with_capacity(count);
    for plane in channels {
        let (bytes, decoded) = encode_channel(plane, predictor, step);
        out.extend(bytes);
        planes.push(decoded);
    }
    Encoded {
        bytes: out,
        planes,
    }
}

/// The segment carrying `per` frames of every plane starting at `offset`.
fn slice_segment(
    planes: &[Vec<i16>],
    offset: usize,
    per: usize,
    predictor: i16,
    step: u16,
) -> Encoded {
    let chosen: Vec<Vec<i16>> = planes
        .iter()
        .map(|plane| plane[offset..offset + per].to_vec())
        .collect();
    segment(&chosen, predictor, step)
}

fn chunk(id: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = id.to_vec();
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(body);
    if body.len() % 2 == 1 {
        out.push(0);
    }
    out
}

fn list(id: &[u8; 4], kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut payload = kind.to_vec();
    payload.extend_from_slice(body);
    chunk(id, &payload)
}

/// A sound stream header: track, handler, frames, then channels, rate, depth.
fn stream_header(channels: usize, rate: u32, frames: u32) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&65536u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&frames.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&frames.to_le_bytes());
    out.extend_from_slice(&(channels as u32).to_le_bytes());
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&16u32.to_le_bytes());
    out
}

/// The container bytes: a `strk` under `HEAD` and every segment as a `snd_`
/// under `MOVI`, nested the way a packed movie nests its frame lists.
fn container_bytes(rate: u32, channels: usize, segments: &[Encoded]) -> Vec<u8> {
    // The header declares the frames the segments really carry, so a report of
    // what the container claims can be told apart from what it holds.
    let declared: u32 = segments
        .iter()
        .map(|entry| entry.planes.first().map_or(0, |plane| plane.len() as u32))
        .sum();
    let mut sound = Vec::new();
    for (index, entry) in segments.iter().enumerate() {
        let mut header = Vec::new();
        header.extend_from_slice(&(index as u32).to_le_bytes());
        header.extend_from_slice(&(entry.bytes.len() as u32).to_le_bytes());
        let mut payload = header;
        payload.extend_from_slice(&entry.bytes);
        sound.push(chunk(b"snd_", &payload));
    }
    let mut frames = Vec::new();
    for entry in sound.chunks(4) {
        frames.push(list(b"LIST", b"FRAM", &entry.concat()));
    }
    let mut payload = list(
        b"LIST",
        b"HEAD",
        &chunk(b"strk", &stream_header(channels, rate, declared)),
    );
    payload.extend(list(b"LIST", b"MOVI", &frames.concat()));
    let mut out = b"RIFF".to_vec();
    out.extend_from_slice(&(payload.len() as u32 + 4).to_le_bytes());
    out.extend_from_slice(b"4XMV");
    out.extend_from_slice(&payload);
    out
}

fn container(path: &Path, rate: u32, channels: usize, segments: &[Encoded]) {
    fs::write(path, container_bytes(rate, channels, segments)).unwrap();
}

fn ramp(channels: usize, frames: usize, seed: i16) -> Vec<Vec<i16>> {
    (0..channels)
        .map(|channel| {
            (0..frames)
                .map(|frame| {
                    let wave = ((frame as i32 * 37 + channel as i32 * 91 + seed as i32) % 400)
                        .checked_sub(200)
                        .unwrap_or(0);
                    (i32::from(seed) + wave * 40).clamp(-32768, 32767) as i16
                })
                .collect()
        })
        .collect()
}

struct Work(PathBuf);

impl Work {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("bloat/tmp");
        fs::create_dir_all(&base).unwrap();
        let work = base.join(format!(
            "four-xa-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&work).unwrap();
        fs::create_dir(work.join("data")).unwrap();
        Self(work)
    }
    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
    fn cli(&self, args: &[&str]) -> Result<Value, String> {
        let run = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", self.path("data"))
            .args(args)
            .output()
            .unwrap();
        if run.status.success() {
            Ok(serde_json::from_slice(&run.stdout)
                .unwrap_or_else(|_| panic!("{}", String::from_utf8_lossy(&run.stdout))))
        } else {
            Err(format!(
                "{}{}",
                String::from_utf8_lossy(&run.stdout),
                String::from_utf8_lossy(&run.stderr)
            ))
        }
    }
    fn run(&self, input: Value) -> Result<Value, String> {
        self.cli(&["--four-xa-audio-import", &input.to_string()])
    }
    /// Stray deliveries left beside the outputs by an interrupted import.
    fn staged(&self) -> Vec<String> {
        fs::read_dir(&self.0)
            .unwrap()
            .flatten()
            .map(|p| p.file_name().to_string_lossy().into_owned())
            .filter(|name| name.ends_with("-4xa.wav") || name.ends_with("-4xa.tmp"))
            .collect()
    }
}

impl Drop for Work {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Read the samples a written wave file carries, whatever depth it names.
fn wave_samples(path: &Path) -> (u32, u16, Vec<f32>) {
    let bytes = fs::read(path).unwrap();
    assert_eq!(&bytes[..4], b"RIFF");
    assert_eq!(&bytes[8..12], b"WAVE");
    let mut at = 12;
    while at + 8 <= bytes.len() {
        let id = &bytes[at..at + 4];
        let size = u32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap()) as usize;
        let body = &bytes[at + 8..at + 8 + size];
        if id == b"fmt " {
            let code = u16::from_le_bytes([body[0], body[1]]);
            let channels = u16::from_le_bytes([body[2], body[3]]);
            let rate = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
            let bits = u16::from_le_bytes([body[14], body[15]]);
            let mut cursor = at + 8 + size;
            while cursor + 8 <= bytes.len() {
                let next = &bytes[cursor..cursor + 4];
                let len =
                    u32::from_le_bytes(bytes[cursor + 4..cursor + 8].try_into().unwrap()) as usize;
                if next == b"data" {
                    let data = &bytes[cursor + 8..cursor + 8 + len];
                    let samples = match (code, bits) {
                        (3, 32) => data
                            .chunks_exact(4)
                            .map(|four| {
                                f32::from_le_bytes([four[0], four[1], four[2], four[3]])
                            })
                            .collect(),
                        (1, 16) => data
                            .chunks_exact(2)
                            .map(|pair| {
                                f32::from(i16::from_le_bytes([pair[0], pair[1]])) / 32768.0
                            })
                            .collect(),
                        _ => panic!("Unsupported wave encoding {code}/{bits}"),
                    };
                    return (rate, channels, samples);
                }
                cursor += 8 + len + (len & 1);
            }
            panic!("No data chunk");
        }
        at += 8 + size + (size & 1);
    }
    panic!("No format chunk")
}

/// Every sample the encoder produced, taken back through the importer.
fn recovered(samples: &[f32]) -> Vec<i16> {
    samples
        .iter()
        .map(|value| (value * 32768.0).round() as i16)
        .collect()
}

#[test]
fn cli_import_decodes_every_segment_and_matches_the_encoder() {
    let work = Work::new();
    let source = work.path("movie.4xa");
    let planes = ramp(1, 1024, 4000);
    let segments: Vec<Encoded> = (0..4)
        .map(|index| slice_segment(&planes, index * 256, 256, 1000, 20))
        .collect();
    container(&source, 22050, 1, &segments);
    let output = work.path("imported.wav");
    let reply = work
        .run(json!({"source":source,"output":output,"workers":4}))
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(reply["action"], "render");
    assert_eq!(reply["audio_tracks"], 1);
    let track = &reply["tracks"][0];
    assert_eq!(track["sample_rate"], 22050);
    assert_eq!(track["channels"], 1);
    assert_eq!(track["bit_depth"], 16);
    assert_eq!(track["segments"], 4);
    assert_eq!(track["frames"], 1024);
    assert!(track["participants"].as_u64().unwrap() >= 1);
    assert_eq!(reply["output_format"], "wav");
    assert_eq!(reply["written_audio_tracks"], 1);
    let (rate, channels, samples) = wave_samples(&output);
    assert_eq!((rate, channels), (22050, 1));
    let expected: Vec<i16> = segments
        .iter()
        .flat_map(|entry| entry.planes[0].iter().copied())
        .collect();
    assert_eq!(recovered(&samples), expected);
    assert!(work.staged().is_empty(), "the delivery must be published");

    let analysis = work
        .run(json!({"source":source,"action":"analyze"}))
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(analysis["action"], "analyze");
    assert!(analysis["output"].is_null());
    assert_eq!(analysis["tracks"][0]["frames"], 1024);
    assert_eq!(analysis["tracks"][0]["declared_frames"], 1024);
}

#[test]
fn cli_worker_counts_do_not_change_the_decoded_audio() {
    let work = Work::new();
    let source = work.path("stereo.4xm");
    let planes = ramp(2, 2048, 900);
    let segments: Vec<Encoded> = (0..8)
        .map(|index| slice_segment(&planes, index * 256, 256, 512, 40))
        .collect();
    container(&source, 44100, 2, &segments);
    let mut reference: Vec<i16> = Vec::with_capacity(planes[0].len() * 2);
    for frame in 0..planes[0].len() {
        let entry = &segments[frame / 256];
        reference.push(entry.planes[0][frame % 256]);
        reference.push(entry.planes[1][frame % 256]);
    }
    // The last pass repeats the first worker count: an import must be
    // reproducible, and each pass keeps its own output to publish into.
    for (pass, workers) in [1usize, 3, 1].into_iter().enumerate() {
        let output = work.path(&format!("stereo-{pass}-{workers}.wav"));
        let reply = work
            .run(json!({
                "source":source,"output":output,"workers":workers,
                "resource_mode":"yolo"
            }))
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(reply["workers"], workers);
        assert_eq!(reply["requested_workers"], workers);
        assert_eq!(reply["resource_mode"], "yolo");
        assert_eq!(reply["tracks"][0]["channels"], 2);
        assert_eq!(reply["tracks"][0]["frames"], 2048);
        let (_, channels, samples) = wave_samples(&output);
        assert_eq!(channels, 2);
        assert_eq!(recovered(&samples), reference, "workers {workers}");
    }
}

#[test]
fn cli_settings_registry_precedence_and_scoped_failures_protect_output() {
    let work = Work::new();
    let source = work.path("movie.4xa");
    let planes = ramp(1, 512, 100);
    container(
        &source,
        22050,
        1,
        &[slice_segment(&planes, 0, 512, 1000, 20)],
    );
    let output = work.path("kept.wav");
    let first = work
        .run(json!({"source":source,"output":output,"workers":2}))
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(first["workers"], 2);
    let prior = fs::read(&output).unwrap();

    work.cli(&[
        "--settings-set",
        r#"four_xa_audio_import={"workers":7,"resource_mode":"performance"}"#,
    ])
    .unwrap();
    let saved = work
        .run(json!({"source":source,"action":"analyze"}))
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(saved["workers"], 7);
    assert_eq!(saved["resource_mode"], "performance");

    for value in [
        json!({"workers":-1}),
        json!({"track":"zero"}),
        json!({"resource_mode":"outside"}),
        json!({"typo":3}),
    ] {
        assert!(
            work.cli(&["--settings-set", &format!("four_xa_audio_import={value}")])
                .is_err(),
            "{value}"
        );
    }

    let absent = work.path("absent.4xa");
    let foreign = work.path("foreign.wav");
    fs::write(
        &foreign,
        [b'R', b'I', b'F', b'F', 0, 0, 0, 0, b'W', b'A', b'V', b'E'],
    )
    .unwrap();
    let empty = work.path("empty.4xm");
    fs::write(&empty, container_bytes(22050, 1, &[])).unwrap();
    let broken = work.path("broken.4xa");
    let mut bytes = container_bytes(22050, 1, &[slice_segment(&planes, 0, 64, 0, 8)]);
    bytes.truncate(bytes.len() - 9);
    fs::write(&broken, &bytes).unwrap();

    for bad in [
        json!({"source":absent,"output":output,"overwrite":true}),
        json!({"source":foreign,"output":output,"overwrite":true}),
        json!({"source":empty,"output":output,"overwrite":true}),
        json!({"source":broken,"output":output,"overwrite":true}),
        json!({"source":source,"output":output,"track":3,"overwrite":true}),
        json!({"source":source,"output":output,"workers":1.5,"overwrite":true}),
        json!({"source":source,"output":output,"typo":3,"overwrite":true}),
        json!({"source":source,"output":source,"overwrite":true}),
        json!({"source":source,"action":"analyze","output":output}),
        json!({"source":source,"action":"rebuild"}),
        json!({"source":source,"output":work.path("nonsense.bin"),"overwrite":true}),
    ] {
        let error = work.run(bad.clone()).unwrap_err();
        assert!(!error.trim().is_empty(), "{bad}");
        assert_eq!(fs::read(&output).unwrap(), prior, "{bad}");
    }
    assert!(work.staged().is_empty(), "a refusal leaves nothing behind");

    // A destination that already holds audio is refused without the flag and
    // replaced in place with it.
    assert!(work
        .run(json!({"source":source,"output":output,"workers":2}))
        .is_err());
    let again = work
        .run(json!({"source":source,"output":output,"workers":2,"overwrite":true}))
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(again["tracks"][0]["frames"], 512);
    assert_eq!(fs::read(&output).unwrap(), prior);
}

#[test]
fn served_rpc_publishes_the_schema_and_imports_a_real_container() {
    let work = Work::new();
    let source = work.path("rpc.4xa");
    let planes = ramp(1, 512, 700);
    let segment = slice_segment(&planes, 0, 512, 1000, 20);
    let expected = segment.planes[0].clone();
    container(&source, 22050, 1, &[segment]);
    let output = work.path("rpc.wav");
    movie_rpc::enable_mcp_settings(&work.path("data"));
    let (_child, port, key) = movie_rpc::start_serve(&work.path("data"));
    let tools = movie_rpc::rpc_call(port, &key, "tools/list", json!({}));
    let schema = &tools["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|tool| tool["name"] == "four_xa_audio_import")
        .expect("the importer must be published")["inputSchema"];
    assert_eq!(schema["additionalProperties"], false);
    let widget: Value =
        serde_json::from_str(include_str!("../design/widgets/widget.disc-library.operations.dzv3"))
            .unwrap();
    let controls = &widget["controls"]["four_xa_audio_import"];
    assert_eq!(controls["label"], "4X movie audio");
    for field in controls["fields"].as_array().unwrap() {
        let name = field.as_str().unwrap().split(':').next().unwrap();
        assert!(schema["properties"][name].is_object(), "{name}");
    }
    assert_eq!(controls["actions"], schema["properties"]["action"]["enum"]);

    let reply = movie_rpc::tool_call(
        port,
        &key,
        "four_xa_audio_import",
        json!({"input":{"source":source,"output":output,"workers":3}}),
    );
    assert_eq!(reply["audio_tracks"], 1, "{reply}");
    assert_eq!(reply["tracks"][0]["frames"], 512);
    let (_, _, samples) = wave_samples(&output);
    assert_eq!(recovered(&samples), expected);

    let bad = movie_rpc::rpc_reply(
        port,
        &key,
        "tools/call",
        json!({"name":"four_xa_audio_import",
            "arguments":{"source":work.path("missing.4xa"),"output":output,"overwrite":true}}),
    );
    assert_eq!(bad["result"]["isError"], true, "{bad}");
    assert!(bad.to_string().contains("missing.4xa"));

    let again = movie_rpc::rpc_call(
        port,
        &key,
        "four_xa_audio_import",
        json!({"input":{"source":source,"action":"analyze"}}),
    );
    assert_eq!(again["tracks"][0]["frames"], 512, "{again}");
    assert!(movie_rpc::rpc_call(port, &key, "resources/list", json!({}))["resources"]
        .is_array());
}

/// The reference material kept beside this lane: a packed movie and the
/// sixteen-bit decode an independent decoder produced from it. `bloat/` is
/// ignored by git, so the test steps aside when the material is not present.
#[test]
fn cli_import_reproduces_the_reference_decode_of_a_packed_movie() {
    let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("bloat/tmp/4xa");
    let source = base.join("toy-story2.4xa");
    let reference = base.join("toy-ref.raw");
    if !source.exists() || !reference.exists() {
        eprintln!(
            "skipped: neither {} nor {} is checked out",
            source.display(),
            reference.display()
        );
        return;
    }
    let work = Work::new();
    let output = work.path("toy-story2.wav");
    let reply = work
        .run(json!({"source":source,"output":output,"workers":4}))
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(reply["audio_tracks"], 1, "{reply}");
    let track = &reply["tracks"][0];
    // The stream header of this movie declares one channel at 7884 Hz.
    assert_eq!(track["channels"], 1, "{reply}");
    assert_eq!(track["sample_rate"], 7884, "{reply}");
    assert_eq!(track["bit_depth"], 16, "{reply}");
    assert_eq!(track["frames"], 1110072, "{reply}");

    let bytes = fs::read(&reference).unwrap();
    let expected: Vec<i16> = bytes
        .chunks_exact(2)
        .map(|pair| i16::from_le_bytes([pair[0], pair[1]]))
        .collect();
    assert_eq!(expected.len(), 1110072);

    let (rate, channels, samples) = wave_samples(&output);
    assert_eq!((rate, channels), (7884, 1));
    let got = recovered(&samples);
    assert_eq!(got.len(), expected.len());
    let mut differing = Vec::new();
    for (index, (got, want)) in got.iter().zip(expected.iter()).enumerate() {
        if got != want && differing.len() < 8 {
            differing.push(format!("frame {index}: got {got}, reference {want}"));
        }
    }
    assert!(
        differing.is_empty(),
        "the decode differs from the reference: {}",
        differing.join("; ")
    );
}