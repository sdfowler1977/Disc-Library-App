//! End-to-end coverage of the crash recovery prompt and the unfinished-recording list.
//!
//! The product journals every recording the moment its container opens, and a
//! run killed mid-delivery leaves that journal naming the unfinished file.
//! The shipped binary records a live Studio scene or a real MPEG-2 source built by
//! the product's own generator. The prompt lists the interrupted recording
//! over the command line and the served MCP surface alike, the decision the
//! user takes is carried out on the bytes, and the settings and declaration
//! that drive the prompt hold their shape. The product decodes the result.

use disc_library::capture_studio_widgets::canonical_digest;
use disc_library::media_pipeline::{
    aac::AacEncoder,
    aac_lc,
    compute::ComputeTopology,
    h264::RealH264Encoder,
    mp4::{self, AudioTrackSpec, Mp4Writer},
    types::{MediaTags, MemoryPolicy},
};
use serde_json::{json, Value};

#[path = "../src/media_pipeline/mpeg2.rs"]
pub mod mpeg2;

use std::{
    collections::BTreeMap,
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::{Duration, SystemTime},
};

/// The pictures a killed run must have delivered before the process dies. The
/// portable profile flushes a durable fragment at every group of pictures, so
/// the first fragments are durable well before this count is reached.
const KILL_AFTER_DELIVERIES: u64 = 60;

fn scratch(name: &str) -> PathBuf {
    let root = std::env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
        .join("recovery-fixtures")
        .join(format!(
            "{name}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
    fs::create_dir_all(&root).unwrap();
    root
}

fn process(dir: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.current_dir(dir).env("DISC_LIBRARY_DATA", dir);
    command
}

fn cli(dir: &Path, args: &[&str]) -> Value {
    let output = process(dir).args(args).output().unwrap();
    assert!(
        output.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout)
        .unwrap_or_else(|error| panic!("{args:?} gave no JSON receipt: {error}"))
}

/// Run one command that must refuse, and return its stderr. The receipt goes
/// to stdout only when a command succeeds; a refusal names the reason on
/// stderr and leaves stdout empty.
fn cli_fail(dir: &Path, args: &[&str]) -> String {
    let output = process(dir).args(args).output().unwrap();
    assert!(
        !output.status.success(),
        "{args:?} was expected to refuse: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    assert!(
        output.stdout.is_empty(),
        "{args:?} gave a receipt on refusal: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn read_json(path: &Path) -> Value {
    let text =
        fs::read_to_string(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

/// The prompt's list answer over the command line.
fn prompt_list(dir: &Path) -> Value {
    cli(
        dir,
        &[
            "--recording-recovery-prompt",
            &json!({"action": "list"}).to_string(),
        ],
    )
}

fn assert_audio_track_count(recording: &Value, expected: u64) {
    assert_eq!(
        recording["audio_tracks"].as_u64(),
        Some(expected),
        "{recording}"
    );
    let tracks = recording["tracks"]
        .as_array()
        .expect("recording listing includes its tracks");
    let audio_tracks: Vec<_> = tracks
        .iter()
        .filter(|track| track["kind"].as_str() == Some("audio"))
        .collect();
    assert_eq!(audio_tracks.len() as u64, expected, "{recording}");
    assert!(
        audio_tracks
            .iter()
            .all(|track| track["samples"].as_u64().is_some_and(|samples| samples > 0)),
        "every reported audio track carries samples: {recording}"
    );
}

fn generate_source(dir: &Path, name: &str, frames: u32) -> PathBuf {
    let source = dir.join(name);
    fs::write(
        &source,
        mpeg2::generate_mpeg2_clip(&mpeg2::Mpeg2ClipSpec {
            width: 320,
            height: 240,
            aspect: mpeg2::VideoAspect::Ratio4x3,
            frame_count: frames,
            telecined: false,
            letterboxed: false,
            luma_level: 100,
        }),
    )
    .unwrap();
    source
}

fn write_test_wav(path: &Path, seconds: u32) {
    let sample_rate = 8_000u32;
    let total_samples = sample_rate * seconds;
    let data_bytes = total_samples * 2;
    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for i in 0..total_samples {
        let s =
            ((i as f32 * 440.0 * std::f32::consts::TAU / sample_rate as f32).sin() * 8000.0) as i16;
        wav.extend_from_slice(&s.to_le_bytes());
    }
    fs::write(path, wav).unwrap();
}

/// The boxes of one container level, in file order: kind, body offset, body
/// length. A file that does not end on a box boundary is refused when
/// `strict`; otherwise the bytes a crash left of the final box are reported
/// as that box's surviving body.
fn box_walk(data: &[u8], strict: bool) -> Vec<([u8; 4], usize, usize)> {
    let mut result = Vec::new();
    let mut at = 0;
    while at < data.len() {
        if data.len() - at < 8 {
            assert!(
                strict,
                "the file ends with {} unnamed bytes",
                data.len() - at
            );
            break;
        }
        let size = u32::from_be_bytes(data[at..at + 4].try_into().unwrap()) as usize;
        if size >= 8 && size <= data.len() - at {
            result.push((data[at + 4..at + 8].try_into().unwrap(), at + 8, size - 8));
            at += size;
        } else if strict {
            panic!(
                "a box of {size} bytes overruns the {} bytes that remain",
                data.len() - at
            );
        } else {
            result.push((
                data[at + 4..at + 8].try_into().unwrap(),
                at + 8,
                data.len() - at - 8,
            ));
            break;
        }
    }
    result
}

fn top_kinds(data: &[u8], strict: bool) -> Vec<[u8; 4]> {
    box_walk(data, strict)
        .into_iter()
        .map(|(kind, _, _)| kind)
        .collect()
}

fn find<'a>(data: &'a [u8], kind: &[u8; 4]) -> Option<&'a [u8]> {
    box_walk(data, false)
        .into_iter()
        .find(|(box_kind, _, _)| *box_kind == *kind)
        .map(|(_, offset, len)| &data[offset..offset + len])
}

/// The handler fourcc and the sample count of every track in the movie header.
fn trak_handlers(data: &[u8]) -> Vec<([u8; 4], u64)> {
    let moov = find(data, b"moov").expect("the file carries a movie header");
    box_walk(moov, false)
        .into_iter()
        .filter(|(kind, _, _)| *kind == *b"trak")
        .map(|(_, offset, len)| {
            let trak = &moov[offset..offset + len];
            let mdia = find(trak, b"mdia").expect("the track carries its media header");
            let hdlr = find(mdia, b"hdlr").expect("the track carries its handler box");
            let handler: [u8; 4] = hdlr[8..12].try_into().unwrap();
            let mut current = mdia;
            for kind in [b"minf", b"stbl"] {
                current = find(current, kind).expect("the track carries its sample boxes");
            }
            let stsz = find(current, b"stsz").expect("the track carries a sample size table");
            let samples = u64::from(u32::from_be_bytes(stsz[8..12].try_into().unwrap()));
            (handler, samples)
        })
        .collect()
}

/// The sample count of the video track, read from its sample size table.
fn video_track_samples(data: &[u8]) -> u64 {
    let moov = find(data, b"moov").expect("the file carries a movie header");
    box_walk(moov, false)
        .into_iter()
        .filter(|(kind, _, _)| *kind == *b"trak")
        .filter_map(|(_, offset, len)| {
            let trak = &moov[offset..offset + len];
            let mdia = find(trak, b"mdia")?;
            let hdlr = find(mdia, b"hdlr")?;
            if hdlr[8..12] != *b"vide" {
                return None;
            }
            let mut current = mdia;
            for kind in [b"minf", b"stbl"] {
                current = find(current, kind)?;
            }
            let stsz = find(current, b"stsz")?;
            Some(u64::from(u32::from_be_bytes(
                stsz[8..12].try_into().unwrap(),
            )))
        })
        .next()
        .expect("the file carries a video track")
}

/// Extract every intact `(duration, sample_bytes)` carried by the fragments
/// of an interrupted hybrid MP4, keyed by 1-based `track_id`.
fn extract_fragment_samples(data: &[u8]) -> BTreeMap<u32, Vec<(u32, Vec<u8>)>> {
    let mut by_track: BTreeMap<u32, Vec<(u32, Vec<u8>)>> = BTreeMap::new();
    let boxes = box_walk(data, false);
    for (idx, (kind, body_off, body_len)) in boxes.iter().enumerate() {
        if *kind != *b"moof" {
            continue;
        }
        let moof_start = body_off - 8;
        let moof_end = *body_off + *body_len;
        if moof_end > data.len() {
            break;
        }
        // Only fragments whose paired mdat begins right after moof carry media.
        let mdat_end = match boxes.get(idx + 1) {
            Some((next_kind, next_off, next_len)) if *next_kind == *b"mdat" => {
                (*next_off + *next_len).min(data.len())
            }
            _ => continue,
        };
        let moof = &data[*body_off..moof_end];
        for (child_kind, traf_off, traf_len) in box_walk(moof, false) {
            if child_kind != *b"traf" {
                continue;
            }
            let traf = &moof[traf_off..traf_off + traf_len];
            let mut track_id = 0u32;
            let mut default_dur = 0u32;
            let mut default_size = 0u32;
            let mut truns: Vec<&[u8]> = Vec::new();
            for (inner_kind, inner_off, inner_len) in box_walk(traf, false) {
                let body = &traf[inner_off..inner_off + inner_len];
                match &inner_kind {
                    b"tfhd" if body.len() >= 8 => {
                        let flags = u32::from_be_bytes([0, body[1], body[2], body[3]]);
                        track_id = u32::from_be_bytes(body[4..8].try_into().unwrap());
                        let mut p = 8usize;
                        if flags & 0x0001 != 0 {
                            p += 8;
                        }
                        if flags & 0x0002 != 0 {
                            p += 4;
                        }
                        if flags & 0x0008 != 0 && p + 4 <= body.len() {
                            default_dur = u32::from_be_bytes(body[p..p + 4].try_into().unwrap());
                            p += 4;
                        }
                        if flags & 0x0010 != 0 && p + 4 <= body.len() {
                            default_size = u32::from_be_bytes(body[p..p + 4].try_into().unwrap());
                        }
                    }
                    b"trun" if body.len() >= 8 => truns.push(body),
                    _ => {}
                }
            }
            if track_id == 0 {
                continue;
            }
            let entry = by_track.entry(track_id).or_default();
            for body in truns {
                let flags = u32::from_be_bytes([0, body[1], body[2], body[3]]);
                let count = u32::from_be_bytes(body[4..8].try_into().unwrap()) as usize;
                let mut p = 8usize;
                let data_offset = if flags & 0x0001 != 0 {
                    if p + 4 > body.len() {
                        break;
                    }
                    let off = i32::from_be_bytes(body[p..p + 4].try_into().unwrap()) as isize;
                    p += 4;
                    off
                } else {
                    0
                };
                if flags & 0x0004 != 0 {
                    p += 4;
                }
                let mut cursor = match moof_start.checked_add_signed(data_offset) {
                    Some(pos) => pos,
                    None => break,
                };
                for _ in 0..count {
                    let dur = if flags & 0x0100 != 0 {
                        if p + 4 > body.len() {
                            break;
                        }
                        let v = u32::from_be_bytes(body[p..p + 4].try_into().unwrap());
                        p += 4;
                        v
                    } else {
                        default_dur
                    };
                    let size = if flags & 0x0200 != 0 {
                        if p + 4 > body.len() {
                            break;
                        }
                        let v = u32::from_be_bytes(body[p..p + 4].try_into().unwrap()) as usize;
                        p += 4;
                        v
                    } else {
                        default_size as usize
                    };
                    if flags & 0x0400 != 0 {
                        p += 4;
                    }
                    if flags & 0x0800 != 0 {
                        p += 4;
                    }
                    if cursor + size > mdat_end {
                        break;
                    }
                    entry.push((dur, data[cursor..cursor + size].to_vec()));
                    cursor += size;
                }
            }
        }
    }
    by_track
}

/// Generate a stereo 48 kHz sine tone as interleaved `i16` PCM.
fn stereo_tone_pcm(freq_hz: f32, sample_rate: u32, seconds: u32) -> Vec<i16> {
    let frames = (sample_rate * seconds) as usize;
    let mut pcm = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        let s = ((i as f32 * freq_hz * std::f32::consts::TAU / sample_rate as f32).sin() * 12000.0)
            as i16;
        pcm.push(s);
        pcm.push(s);
    }
    pcm
}

/// Estimate the dominant frequency of an interleaved stereo `f32` PCM buffer
/// via positive-going zero crossings on channel 0 (skipping leading encoder priming).
fn estimate_tone_hz(pcm: &[f32], channels: usize, sample_rate: u32) -> f64 {
    let ch = channels.max(1);
    let total_frames = pcm.len() / ch;
    let start = (total_frames / 4).min(total_frames);
    let end = ((total_frames * 3) / 4).min(total_frames);
    if end <= start + 16 {
        return 0.0;
    }
    let mut crossings = 0usize;
    let mut prev = pcm[start * ch];
    for frame in (start + 1)..end {
        let cur = pcm[frame * ch];
        if prev <= 0.0 && cur > 0.0 {
            crossings += 1;
        }
        prev = cur;
    }
    let elapsed_secs = (end - start) as f64 / f64::from(sample_rate);
    crossings as f64 / elapsed_secs
}

/// Build a real multi-audio-track MP4 source: 300 H.264 frames at 25 fps with
/// two distinct populated AAC-LC soundtracks (English 440 Hz and French 880 Hz).
fn generate_multi_audio_source(dir: &Path, name: &str, frames: u32) -> PathBuf {
    let source = dir.join(name);
    let width = 160u32;
    let height = 120u32;
    let fps = 25u32;
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut encoder = RealH264Encoder::new(width as usize, height as usize, fps, 600);
    let mut writer =
        Mp4Writer::create(&source, width, height, fps, &MediaTags::default(), &[]).unwrap();
    writer.set_video_config(encoder.avcc_record());

    let aac_eng = AacEncoder::new(48_000, 2, 128);
    let aac_fra = AacEncoder::new(48_000, 2, 128);
    let eng_track = writer.add_audio(AudioTrackSpec::aac(
        "English",
        *b"eng",
        48_000,
        2,
        aac_eng.audio_specific_config(),
    ));
    let fra_track = writer.add_audio(AudioTrackSpec::aac(
        "French",
        *b"fra",
        48_000,
        2,
        aac_fra.audio_specific_config(),
    ));

    let y_len = (width * height) as usize;
    let uv_len = y_len / 4;
    let u = vec![128u8; uv_len];
    let v = vec![128u8; uv_len];
    for idx in 0..frames {
        let luma = (48u8).wrapping_add(((idx * 3) % 160) as u8);
        let y = vec![luma; y_len];
        let pts_us = u64::from(idx) * 1_000_000 / u64::from(fps);
        let (sample, _) = encoder.encode_yuv420p(&topology, &y, &u, &v, pts_us, idx % 25 == 0);
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .unwrap();
    }

    let seconds = (frames / fps).max(4);
    for frame in aac_eng.encode_pcm(&stereo_tone_pcm(440.0, 48_000, seconds), 0) {
        writer.write_audio_sample(eng_track, &frame.data).unwrap();
    }
    for frame in aac_fra.encode_pcm(&stereo_tone_pcm(880.0, 48_000, seconds), 0) {
        writer.write_audio_sample(fra_track, &frame.data).unwrap();
    }
    writer.finish().unwrap();
    source
}

/// Record a real delivery and kill the process mid-run while it is still
/// delivering pictures. Optional external soundtrack is passed when `wav` is `Some`.
fn record_interrupted_pipeline(dir: &Path, source: &Path, wav: Option<&Path>, output: &Path) {
    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    let mut args = vec![
        "--pipeline".to_string(),
        source.to_str().unwrap().to_string(),
        output.to_str().unwrap().to_string(),
        "portable".to_string(),
    ];
    if let Some(wav_path) = wav {
        args.push("--soundtrack".to_string());
        args.push(wav_path.to_str().unwrap().to_string());
    }
    let mut child = process(dir)
        .args(&args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut reader = BufReader::new(child.stderr.take().unwrap());
    let mut line = String::new();
    let mut deliveries = 0u64;
    let mut killed = false;
    while {
        line.clear();
        reader.read_line(&mut line).unwrap() > 0
    } {
        if line.contains("Delivering the pictures") {
            deliveries += 1;
            if deliveries >= KILL_AFTER_DELIVERIES {
                killed = true;
                break;
            }
        }
    }
    assert!(
        killed,
        "the run ended after {deliveries} pictures without reaching the kill point"
    );
    child.kill().unwrap();
    let status = child.wait().unwrap();
    assert!(
        !status.success(),
        "the process was expected to die mid-run, not finish on its own"
    );
    assert!(output.is_file(), "the interrupted recording left no file");
}

/// Record a real delivery with a soundtrack and kill the process mid-run,
/// while it is still delivering pictures. The recording is interrupted with a
/// durable fragment or more already on disk and the journal naming it.
fn record_interrupted(dir: &Path, source: &Path, wav: &Path, output: &Path) {
    record_interrupted_pipeline(dir, source, Some(wav), output);
}

struct Serve {
    child: Child,
    port: u16,
    key: String,
}

impl Serve {
    fn start(data: &Path) -> Self {
        fs::create_dir_all(data).unwrap();
        fs::write(
            data.join("settings"),
            "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
        )
        .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let mut child = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .current_dir(data)
            .arg("--serve")
            .arg(port.to_string())
            .env("DISC_LIBRARY_DATA", data)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut address = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut address)
            .unwrap();
        assert!(
            address.starts_with("http://127.0.0.1:"),
            "unexpected serve output: {address:?}"
        );
        let key = fs::read_to_string(data.join("server.key")).unwrap();
        Self { child, port, key }
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        self.rpc("tools/call", json!({"name": name, "arguments": arguments}))
    }

    fn rpc(&self, method: &str, params: Value) -> Value {
        let request = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": params,
        })
        .to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.port,
            self.key.trim(),
            request.len(),
            request
        )
        .unwrap();
        let mut response = Vec::new();
        stream.read_to_end(&mut response).unwrap();
        let split = response
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("HTTP response header separator");
        let reply: Value = serde_json::from_slice(&response[split + 4..]).unwrap();
        assert!(reply.get("error").is_none(), "RPC protocol error: {reply}");
        reply["result"].clone()
    }

    fn structured(&self, name: &str, arguments: Value) -> Value {
        let res = self.call(name, arguments);
        assert_eq!(res["isError"], false, "RPC {name} failed: {res}");
        res["structuredContent"].clone()
    }
}

impl Drop for Serve {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn basic_preset_default_mp4_recording_survives_interruption_with_video_audio_and_journal() {
    let dir = scratch("basic-default-mp4-interruption");

    // Verify fresh Basic preset defaults without overriding capture.mode or output.container.
    let mode_setting = cli(&dir, &["--settings-get", "capture.mode"]);
    assert_eq!(
        mode_setting["value"].as_str(),
        Some("standard"),
        "{mode_setting}"
    );
    let container_setting = cli(&dir, &["--settings-get", "output.container"]);
    assert_eq!(
        container_setting["value"].as_str(),
        Some("mp4"),
        "{container_setting}"
    );

    // Build a real H.264 + AAC-LC tone media fixture so live capture carries real video and audio.
    let source = generate_multi_audio_source(&dir, "basic_media_source.mp4", 250);

    let server = Serve::start(&dir);
    assert_eq!(
        server.structured("settings_get", json!({"key": "capture.mode"}))["value"],
        "standard"
    );
    assert_eq!(
        server.structured("settings_get", json!({"key": "output.container"}))["value"],
        "mp4"
    );

    server.structured(
        "scene_new",
        json!({"name": "BasicStage", "width": 64, "height": 64}),
    );
    server.structured(
        "source_switch",
        json!({"kind": "media", "id": source, "scene": "BasicStage"}),
    );
    let start = server.structured(
        "capture_start",
        json!({"name": "basic_default_interrupted", "scene": "BasicStage"}),
    );
    let folder = Path::new(start["output_directory"].as_str().unwrap());

    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    let movie = loop {
        let status = server.structured("studio_status", json!({}));
        if status["capture"]["frames"].as_u64().unwrap_or(0) >= 8 {
            let markers = server.structured("live_chapter_markers", json!({"action": "status"}));
            let path = PathBuf::from(markers["output"].as_str().unwrap());
            assert_eq!(path.parent(), Some(folder));
            if let Ok(bytes) = fs::read(&path) {
                let frags = extract_fragment_samples(&bytes);
                let has_video = frags.get(&1).is_some_and(|v| v.len() >= 6);
                let has_audio = frags.get(&2).is_some_and(|a| !a.is_empty());
                if has_video && has_audio {
                    break path;
                }
            }
        }
        assert!(
            std::time::Instant::now() < deadline,
            "Basic preset default mp4 did not flush live video and audio fragments: {status}"
        );
        std::thread::sleep(Duration::from_millis(50));
    };

    // Abruptly kill the server without capture_stop or writer finalization.
    drop(server);

    // 1. Journal still records the interrupted default MP4 recording.
    let journal = read_json(&dir.join("recording-recovery").join("journal.json"));
    let entries = journal["entries"]
        .as_array()
        .expect("journal entries array");
    assert_eq!(entries.len(), 1, "{journal}");
    assert_eq!(entries[0]["path"].as_str(), Some(movie.to_str().unwrap()));
    assert_eq!(entries[0]["container"].as_str(), Some("mp4"));
    assert!(entries[0]["session"]
        .as_str()
        .is_some_and(|s| !s.is_empty()));

    // 2. The interrupted file holds durable fragments carrying both video and audio samples.
    let interrupted_bytes = fs::read(&movie).unwrap();
    let interrupted_kinds = top_kinds(&interrupted_bytes, false);
    assert_eq!(interrupted_kinds[0], *b"ftyp");
    assert!(
        interrupted_kinds.contains(&*b"moof"),
        "{interrupted_kinds:?}"
    );
    let frag_samples = extract_fragment_samples(&interrupted_bytes);
    let frag_video_count = frag_samples.get(&1).map_or(0, Vec::len) as u64;
    let frag_audio_count = frag_samples.get(&2).map_or(0, Vec::len) as u64;
    assert!(
        frag_video_count >= 6,
        "expected retained video samples, got {frag_video_count}"
    );
    assert!(
        frag_audio_count > 0,
        "expected retained audio samples, got {frag_audio_count}"
    );

    // 3. CLI and MCP list both report primary and derived speech audio tracks.
    let listed = prompt_list(&dir);
    assert_eq!(listed["count"].as_u64(), Some(1), "{listed}");
    let rec_entry = &listed["recordings"][0];
    assert_eq!(
        rec_entry["path"].as_str(),
        Some(movie.to_str().unwrap()),
        "{listed}"
    );
    assert_eq!(rec_entry["container"].as_str(), Some("mp4"), "{listed}");
    assert_eq!(rec_entry["state"].as_str(), Some("partial"), "{listed}");
    assert_eq!(rec_entry["orphan"].as_bool(), Some(false), "{listed}");
    assert_eq!(rec_entry["video_track"].as_bool(), Some(true), "{listed}");
    assert_audio_track_count(rec_entry, 2);
    let tracks_listed = rec_entry["tracks"].as_array().unwrap();
    let listed_video = tracks_listed.iter().find(|t| t["kind"] == "video").unwrap();
    let listed_audio = tracks_listed.iter().find(|t| t["kind"] == "audio").unwrap();
    assert_eq!(
        listed_video["samples"].as_u64(),
        Some(frag_video_count),
        "{listed}"
    );
    assert_eq!(
        listed_audio["samples"].as_u64(),
        Some(frag_audio_count),
        "{listed}"
    );

    let server = Serve::start(&dir);
    let rpc_listed = server.structured("recording_recovery_prompt", json!({"action": "list"}));
    assert_eq!(rpc_listed, listed);

    // 4. Verified recovery finalizes to standard faststart MP4 and clears the journal.
    let recovered = server.structured(
        "recording_recovery_prompt",
        json!({"action": "recover", "path": movie}),
    );
    assert_eq!(recovered["recovered"].as_bool(), Some(true), "{recovered}");
    assert_eq!(recovered["verified"].as_bool(), Some(true), "{recovered}");
    assert_eq!(
        recovered["journal_cleared"].as_bool(),
        Some(true),
        "{recovered}"
    );
    assert_eq!(
        recovered["state"].as_str(),
        Some("finalized"),
        "{recovered}"
    );
    assert_eq!(recovered["container"].as_str(), Some("mp4"), "{recovered}");
    assert_audio_track_count(&recovered, 2);

    let final_bytes = fs::read(&movie).unwrap();
    let final_kinds = top_kinds(&final_bytes, true);
    assert_eq!(final_kinds[0], *b"ftyp");
    assert!(
        !final_kinds.contains(&*b"moof"),
        "recovered MP4 must be standard non-fragmented MP4: {final_kinds:?}"
    );
    let moov_pos = final_kinds.iter().position(|k| k == b"moov").unwrap();
    let mdat_pos = final_kinds.iter().position(|k| k == b"mdat").unwrap();
    assert!(moov_pos < mdat_pos, "recovered MP4 must remain faststart");

    let parsed = mp4::read_tracks(&movie).expect("recovered Basic MP4 parses cleanly");
    let v_track = parsed
        .iter()
        .find(|t| t.is_video())
        .expect("recovered video track");
    let a_track = parsed
        .iter()
        .find(|t| t.is_audio())
        .expect("recovered audio track");
    assert_eq!(v_track.sizes.len() as u64, frag_video_count);
    assert_eq!(a_track.sizes.len() as u64, frag_audio_count);

    // Decode both recovered video and audio through public CLI commands.
    let decoded_video = dir.join("basic_recovered_decoded.mp4");
    let vf = cli(
        &dir,
        &[
            "--video-filters",
            &json!({"source": &movie, "output": &decoded_video}).to_string(),
        ],
    );
    assert_eq!(vf["frames"].as_u64(), Some(frag_video_count), "{vf}");
    let master = cli(&dir, &["--audio-master-check", movie.to_str().unwrap()]);
    assert!(master["frames"].as_u64().unwrap_or(0) > 0, "{master}");
    assert!(
        master["loudness"]["sample_peak"].as_f64().unwrap_or(-120.0) > -40.0,
        "recovered Basic MP4 audio must carry audible tone energy: {master}"
    );

    // Journal is now empty and list reports zero unfinished recordings.
    let journal_after = read_json(&dir.join("recording-recovery").join("journal.json"));
    assert_eq!(
        journal_after["entries"].as_array().unwrap().len(),
        0,
        "{journal_after}"
    );
    assert_eq!(prompt_list(&dir)["count"].as_u64(), Some(0));

    // 5. Clean stop under the same Basic preset default mp4 produces standard faststart MP4 with no moof.
    server.structured(
        "capture_start",
        json!({"name": "basic_default_clean", "scene": "BasicStage"}),
    );
    let clean_deadline = std::time::Instant::now() + Duration::from_secs(20);
    loop {
        let status = server.structured("studio_status", json!({}));
        if status["capture"]["frames"].as_u64().unwrap_or(0) >= 8 {
            break;
        }
        assert!(
            std::time::Instant::now() < clean_deadline,
            "clean Basic capture stalled: {status}"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
    let stopped = server.structured("capture_stop", json!({}));
    drop(server);
    let clean_path = PathBuf::from(stopped["output"].as_str().unwrap());
    let clean_bytes = fs::read(&clean_path).unwrap();
    let clean_kinds = top_kinds(&clean_bytes, true);
    assert_eq!(clean_kinds[0], *b"ftyp");
    assert!(
        !clean_kinds.contains(&*b"moof"),
        "clean Basic MP4 must finalize without moof: {clean_kinds:?}"
    );
    assert_eq!(prompt_list(&dir)["count"].as_u64(), Some(0));
}

#[test]
fn basic_mode_restores_non_default_encoder_preference_across_recovery_and_scoped_failure() {
    let dir = scratch("basic-non-default-encoder-pref-e2e");

    // Start in default Basic mode with default mp4 container.
    assert_eq!(
        cli(&dir, &["--settings-get", "capture.mode"])["value"].as_str(),
        Some("standard")
    );
    assert_eq!(
        cli(&dir, &["--settings-get", "output.container"])["value"].as_str(),
        Some("mp4")
    );

    // Persist a non-default Basic encoder preference (`enc.force_software=true`, available
    // directly in Basic mode) while keeping default capture.mode=basic and output.container=mp4.
    cli(&dir, &["--settings-set", "enc.force_software=true"]);

    // Verify a fresh CLI invocation restores the non-default Basic encoder preference.
    let restored_cli = cli(&dir, &["--settings-get", "enc.force_software"]);
    assert_eq!(
        restored_cli["value"].as_bool(),
        Some(true),
        "non-default Basic encoder preference must persist: {restored_cli}"
    );
    assert_eq!(
        cli(&dir, &["--settings-get", "capture.mode"])["value"].as_str(),
        Some("standard")
    );

    // Generate real H.264 + AAC-LC media material and record under the restored preference.
    let source = generate_multi_audio_source(&dir, "basic_sw_source.mp4", 250);
    let server = Serve::start(&dir);
    assert_eq!(
        server.structured("settings_get", json!({"key": "capture.mode"}))["value"],
        "standard"
    );
    assert_eq!(
        server.structured("settings_get", json!({"key": "enc.force_software"}))["value"],
        true
    );
    server.structured(
        "scene_new",
        json!({"name": "BasicPrefStage", "width": 64, "height": 64}),
    );
    server.structured(
        "source_switch",
        json!({"kind": "media", "id": source, "scene": "BasicPrefStage"}),
    );
    let start = server.structured(
        "capture_start",
        json!({"name": "basic_sw_interrupted", "scene": "BasicPrefStage"}),
    );
    let folder = Path::new(start["output_directory"].as_str().unwrap());

    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    let movie = loop {
        let status = server.structured("studio_status", json!({}));
        let frames = status["capture"]["frames"].as_u64().unwrap_or(0);
        if frames >= 8 {
            let markers = server.structured("live_chapter_markers", json!({"action": "status"}));
            if let Some(p) = markers["output"].as_str() {
                let candidate = PathBuf::from(p);
                if let Ok(bytes) = fs::read(&candidate) {
                    let frags = extract_fragment_samples(&bytes);
                    let v_count = frags.get(&1).map_or(0, Vec::len);
                    let a_count = frags.get(&2).map_or(0, Vec::len);
                    if v_count >= 6 && a_count > 0 {
                        break candidate;
                    }
                }
            }
        }
        assert!(
            std::time::Instant::now() < deadline,
            "Basic recording with restored software preference did not flush fragments: {status}"
        );
        std::thread::sleep(Duration::from_millis(50));
    };

    // Abruptly kill the server mid-capture.
    drop(server);
    assert_eq!(movie.parent(), Some(folder));

    // Scoped failure: recovering an invalid/missing path fails locally without disabling
    // recovery of the valid interrupted recording or altering persisted Basic settings.
    let missing_refusal = cli_fail(
        &dir,
        &[
            "--recording-recovery-prompt",
            &json!({"action": "recover", "path": dir.join("missing_scoped.mp4")}).to_string(),
        ],
    );
    assert!(
        missing_refusal.contains("no recording at"),
        "{missing_refusal}"
    );

    let server = Serve::start(&dir);
    let scoped_mcp_err = server.call(
        "recording_recovery_prompt",
        json!({"action": "recover", "path": dir.join("missing_scoped.mp4")}),
    );
    assert_eq!(scoped_mcp_err["isError"], true, "{scoped_mcp_err}");

    // Backend remains live: list + recover the real interrupted Basic recording.
    let listed = server.structured("recording_recovery_prompt", json!({"action": "list"}));
    assert_eq!(listed["count"].as_u64(), Some(1), "{listed}");
    assert_eq!(listed["recordings"][0]["state"].as_str(), Some("partial"));
    assert_eq!(listed["recordings"][0]["video_track"].as_bool(), Some(true));
    assert_audio_track_count(&listed["recordings"][0], 2);

    let recovered = server.structured(
        "recording_recovery_prompt",
        json!({"action": "recover", "path": movie}),
    );
    assert_eq!(recovered["recovered"].as_bool(), Some(true), "{recovered}");
    assert_eq!(recovered["verified"].as_bool(), Some(true), "{recovered}");
    assert_eq!(
        recovered["journal_cleared"].as_bool(),
        Some(true),
        "{recovered}"
    );
    assert_audio_track_count(&recovered, 2);

    // Recovered MP4 is finalized, faststart, and decodable on both video and audio.
    let final_bytes = fs::read(&movie).unwrap();
    let final_kinds = top_kinds(&final_bytes, true);
    assert_eq!(final_kinds[0], *b"ftyp");
    assert!(!final_kinds.contains(&*b"moof"), "{final_kinds:?}");
    let moov_pos = final_kinds.iter().position(|k| k == b"moov").unwrap();
    let mdat_pos = final_kinds.iter().position(|k| k == b"mdat").unwrap();
    assert!(moov_pos < mdat_pos, "recovered MP4 must be faststart");

    let tracks = mp4::read_tracks(&movie).expect("recovered MP4 parses cleanly");
    assert!(tracks.iter().any(|t| t.is_video() && !t.sizes.is_empty()));
    assert!(tracks.iter().any(|t| t.is_audio() && !t.sizes.is_empty()));

    let decoded_video = dir.join("basic_sw_recovered_decoded.mp4");
    cli(
        &dir,
        &[
            "--video-filters",
            &json!({"source": &movie, "output": &decoded_video}).to_string(),
        ],
    );
    assert!(decoded_video.is_file());
    let decoded_audio = dir.join("basic_sw_recovered_audio.wav");
    // WAV has one audio stream, so select the recovered primary track explicitly.
    cli(
        &dir,
        &[
            "--audio-loudness",
            &json!({"source": &movie, "output": &decoded_audio, "track": 1}).to_string(),
        ],
    );
    assert!(decoded_audio.is_file());

    // Non-default Basic encoder preference remains restored after recovery.
    assert_eq!(
        server.structured("settings_get", json!({"key": "enc.force_software"}))["value"],
        true
    );
    assert_eq!(
        server.structured("settings_get", json!({"key": "capture.mode"}))["value"],
        "standard"
    );
    assert_eq!(
        server.structured("recording_recovery_prompt", json!({"action": "list"}))["count"],
        0
    );
}

#[test]
fn legacy_crash_safe_recover_and_mcp_recover_recording_reconcile_journal_and_retain_unverified() {
    let dir = scratch("legacy-and-mcp-journal-reconcile");
    let source = generate_multi_audio_source(&dir, "reconcile_source.mp4", 250);

    // Helper: produce one real journaled interrupted MP4 recording via abrupt server kill.
    let make_interrupted = |name: &str| -> PathBuf {
        let server = Serve::start(&dir);
        let scene_name = format!("Stage_{name}");
        server.structured(
            "scene_new",
            json!({"name": scene_name, "width": 64, "height": 64}),
        );
        server.structured(
            "source_switch",
            json!({"kind": "media", "id": source, "scene": scene_name}),
        );
        server.structured("capture_start", json!({"name": name, "scene": scene_name}));
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        let movie = loop {
            let status = server.structured("studio_status", json!({}));
            if status["capture"]["frames"].as_u64().unwrap_or(0) >= 8 {
                let markers =
                    server.structured("live_chapter_markers", json!({"action": "status"}));
                let path = PathBuf::from(markers["output"].as_str().unwrap());
                if let Ok(bytes) = fs::read(&path) {
                    let frags = extract_fragment_samples(&bytes);
                    if frags.get(&1).is_some_and(|v| v.len() >= 6)
                        && frags.get(&2).is_some_and(|a| !a.is_empty())
                    {
                        break path;
                    }
                }
            }
            assert!(
                std::time::Instant::now() < deadline,
                "interrupted recording {name} did not flush fragments: {status}"
            );
            std::thread::sleep(Duration::from_millis(50));
        };
        drop(server);
        movie
    };

    // 1. Legacy CLI `crash_safe_recover` reconciles the journal so the recovered file
    //    is NOT re-prompted as `uncertain_completion`.
    let movie_cli = make_interrupted("legacy_cli_recover");
    assert_eq!(prompt_list(&dir)["count"].as_u64(), Some(1));
    let cli_rec = cli(
        &dir,
        &[
            "--crash-safe-recover",
            &json!({"path": movie_cli}).to_string(),
        ],
    );
    assert_eq!(cli_rec["recovered"].as_u64(), Some(1), "{cli_rec}");
    let cli_file = &cli_rec["files"][0];
    assert_eq!(cli_file["recovered"].as_bool(), Some(true), "{cli_rec}");
    assert_eq!(cli_file["verified"].as_bool(), Some(true), "{cli_rec}");
    assert_eq!(
        cli_file["journal_cleared"].as_bool(),
        Some(true),
        "{cli_rec}"
    );
    let after_cli_list = prompt_list(&dir);
    assert_eq!(
        after_cli_list["count"].as_u64(),
        Some(0),
        "legacy crash_safe_recover must not leave a stale journal / uncertain_completion: {after_cli_list}"
    );
    let journal_cli = read_json(&dir.join("recording-recovery").join("journal.json"));
    assert_eq!(
        journal_cli["entries"].as_array().unwrap().len(),
        0,
        "{journal_cli}"
    );
    assert!(!top_kinds(&fs::read(&movie_cli).unwrap(), true).contains(&*b"moof"));

    // 2. MCP `recover_recording` retains the journal when `recover=false` (inspect only),
    //    and reconciles the journal on verified `recover=true`.
    let movie_mcp = make_interrupted("mcp_recover_recording");
    assert_eq!(prompt_list(&dir)["count"].as_u64(), Some(1));
    let server = Serve::start(&dir);
    let inspected = server.structured(
        "recover_recording",
        json!({"path": movie_mcp, "recover": false}),
    );
    assert_eq!(inspected["recovered"].as_bool(), Some(false), "{inspected}");
    assert_eq!(inspected["verified"].as_bool(), Some(false), "{inspected}");
    assert_eq!(
        inspected["journal_cleared"].as_bool(),
        Some(false),
        "{inspected}"
    );
    assert!(
        inspected["fragments"].as_u64().unwrap_or(0) >= 1,
        "{inspected}"
    );
    assert_eq!(
        server.structured("recording_recovery_prompt", json!({"action": "list"}))["count"].as_u64(),
        Some(1),
        "inspect-only recover_recording must retain the journal"
    );

    let mcp_rec = server.structured(
        "recover_recording",
        json!({"path": movie_mcp, "recover": true}),
    );
    assert_eq!(mcp_rec["recovered"].as_bool(), Some(true), "{mcp_rec}");
    assert_eq!(mcp_rec["verified"].as_bool(), Some(true), "{mcp_rec}");
    assert_eq!(
        mcp_rec["journal_cleared"].as_bool(),
        Some(true),
        "{mcp_rec}"
    );
    let after_mcp_list = server.structured("recording_recovery_prompt", json!({"action": "list"}));
    assert_eq!(
        after_mcp_list["count"].as_u64(),
        Some(0),
        "MCP recover_recording must reconcile journal so file is not shown as uncertain_completion: {after_mcp_list}"
    );
    let journal_mcp = read_json(&dir.join("recording-recovery").join("journal.json"));
    assert_eq!(
        journal_mcp["entries"].as_array().unwrap().len(),
        0,
        "{journal_mcp}"
    );
    assert!(!top_kinds(&fs::read(&movie_mcp).unwrap(), true).contains(&*b"moof"));

    // 3. Unverified / unrecoverable MP4 (ftyp + empty moov with zero fragments) must RETAIN
    //    its journal entry across both legacy `crash_safe_recover` and MCP `recover_recording`.
    let unrec = dir.join("captures").join("empty_moov_unverified.mp4");
    fs::create_dir_all(unrec.parent().unwrap()).unwrap();
    // Copy only the leading ftyp + empty moov from an interrupted file by creating a valid
    // zero-fragment ftyp+moov MP4 via an interrupted header-only recording: reuse movie_mcp's ftyp
    // plus a minimal empty moov? Better: write ftyp-only and also a 0-fragment valid header.
    let mut ftyp_only = Vec::new();
    ftyp_only.extend_from_slice(&24u32.to_be_bytes());
    ftyp_only.extend_from_slice(b"ftyp");
    ftyp_only.extend_from_slice(b"isom");
    ftyp_only.extend_from_slice(&0x200u32.to_be_bytes());
    ftyp_only.extend_from_slice(b"isommp41");
    fs::write(&unrec, &ftyp_only).unwrap();
    let journal_path = dir.join("recording-recovery").join("journal.json");
    fs::write(
        &journal_path,
        serde_json::to_string(&json!({
            "entries": [{
                "session": "deadbeef0000000000000001",
                "path": std::path::absolute(&unrec).unwrap().to_string_lossy(),
                "container": "mp4",
                "started_unix_ms": 1_700_000_000_000u64,
            }]
        }))
        .unwrap(),
    )
    .unwrap();

    // Legacy CLI crash_safe_recover refuses the headerless file and retains the journal.
    let _ = cli_fail(
        &dir,
        &["--crash-safe-recover", &json!({"path": unrec}).to_string()],
    );
    assert_eq!(
        read_json(&journal_path)["entries"]
            .as_array()
            .unwrap()
            .len(),
        1,
        "failed legacy crash_safe_recover must retain journal"
    );

    // MCP recover_recording reports unrecovered/unverified and retains the journal.
    let mcp_unrec = server.structured("recover_recording", json!({"path": unrec, "recover": true}));
    assert_eq!(mcp_unrec["recovered"].as_bool(), Some(false), "{mcp_unrec}");
    assert_eq!(mcp_unrec["verified"].as_bool(), Some(false), "{mcp_unrec}");
    assert_eq!(
        mcp_unrec["journal_cleared"].as_bool(),
        Some(false),
        "{mcp_unrec}"
    );
    assert_eq!(
        read_json(&journal_path)["entries"]
            .as_array()
            .unwrap()
            .len(),
        1,
        "unverified MCP recover_recording must retain journal"
    );
    let unrec_list = server.structured("recording_recovery_prompt", json!({"action": "list"}));
    assert_eq!(unrec_list["count"].as_u64(), Some(1), "{unrec_list}");
    drop(server);
}

#[test]
fn basic_engine_recording_killed_mid_capture_retains_video_audio_and_journal() {
    let dir = scratch("basic-engine-kill-e2e");
    let out_dir = dir.join("basic_captures");
    fs::create_dir_all(&out_dir).unwrap();

    // Verify fresh Basic preset defaults without overriding capture.mode or output.container.
    assert_eq!(
        cli(&dir, &["--settings-get", "capture.mode"])["value"].as_str(),
        Some("standard")
    );
    assert_eq!(
        cli(&dir, &["--settings-get", "output.container"])["value"].as_str(),
        Some("mp4")
    );

    // Configure Basic engine for deterministic manual start on a small desktop region and
    // frequent crash-safe fragment flushes while preserving default capture.mode=basic & mp4.
    cli(&dir, &["--settings-set", "cap.basic.auto_start=false"]);
    cli(&dir, &["--settings-set", "cap.basic.auto_stop=false"]);
    cli(&dir, &["--settings-set", "capture.region=0,0,160,120"]);
    cli(&dir, &["--settings-set", "output.fragment_frames=3"]);

    // Spawn the real product binary directly into EngineMode::Basic (`--capture-basic`).
    let mut child = process(&dir)
        .args([
            "--capture-basic",
            out_dir.to_str().unwrap(),
            "60",
            "--capture-fps",
            "15",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn --capture-basic");

    let journal_path = dir.join("recording-recovery").join("journal.json");
    let deadline = std::time::Instant::now() + Duration::from_secs(30);

    let movie = loop {
        if let Some(status) = child.try_wait().unwrap() {
            let output = child.wait_with_output().unwrap();
            let stderr = String::from_utf8_lossy(&output.stderr);
            let stdout = String::from_utf8_lossy(&output.stdout);
            if stderr.contains("display")
                || stderr.contains("monitor")
                || stderr.contains("desktop")
                || stderr.contains("locked")
                || stderr.contains("framebuffer")
            {
                // Locked/headless host without a live desktop surface.
                eprintln!("Skipping live Basic desktop kill check on headless host: {stderr}");
                return;
            }
            panic!(
                "--capture-basic exited early ({status}) before flushing fragments.\nstdout:\n{stdout}\nstderr:\n{stderr}"
            );
        }

        if let Ok(text) = fs::read_to_string(&journal_path) {
            if let Ok(doc) = serde_json::from_str::<Value>(&text) {
                if let Some(path_str) = doc["entries"]
                    .as_array()
                    .and_then(|arr| arr.first())
                    .and_then(|e| e["path"].as_str())
                {
                    let candidate = PathBuf::from(path_str);
                    if let Ok(bytes) = fs::read(&candidate) {
                        let frags = extract_fragment_samples(&bytes);
                        let v_count = frags.get(&1).map_or(0, Vec::len);
                        let a_count = frags.get(&2).map_or(0, Vec::len);
                        if v_count >= 3 && a_count > 0 {
                            break candidate;
                        }
                    }
                }
            }
        }

        if std::time::Instant::now() >= deadline {
            let _ = child.kill();
            let output = child.wait_with_output().unwrap();
            panic!(
                "Basic engine recording did not flush video + audio fragments before deadline.\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }
        std::thread::sleep(Duration::from_millis(50));
    };

    // Abruptly terminate the Basic engine process (no graceful stop, no writer finalization).
    child.kill().expect("kill Basic capture process");
    let status = child.wait().expect("wait killed Basic capture process");
    assert!(!status.success(), "Basic process must exit due to kill");

    assert_eq!(movie.parent(), Some(out_dir.as_path()));

    // 1. Journal retains the interrupted Basic engine MP4 recording.
    let journal = read_json(&journal_path);
    let entries = journal["entries"].as_array().expect("journal entries");
    assert_eq!(entries.len(), 1, "{journal}");
    assert_eq!(
        PathBuf::from(entries[0]["path"].as_str().unwrap()),
        movie,
        "{journal}"
    );
    assert_eq!(entries[0]["container"].as_str(), Some("mp4"), "{journal}");
    assert!(entries[0]["session"]
        .as_str()
        .is_some_and(|s| !s.is_empty()));

    // 2. The killed file on disk contains durable fragments with BOTH video and audio samples.
    let interrupted_bytes = fs::read(&movie).unwrap();
    let interrupted_kinds = top_kinds(&interrupted_bytes, false);
    assert_eq!(interrupted_kinds[0], *b"ftyp");
    assert!(
        interrupted_kinds.contains(&*b"moof"),
        "{interrupted_kinds:?}"
    );
    let frag_samples = extract_fragment_samples(&interrupted_bytes);
    let frag_video = frag_samples.get(&1).map_or(0, Vec::len) as u64;
    let frag_audio = frag_samples.get(&2).map_or(0, Vec::len) as u64;
    assert!(
        frag_video >= 3,
        "expected retained video samples, got {frag_video}"
    );
    assert!(
        frag_audio > 0,
        "expected retained audio samples, got {frag_audio}"
    );

    // 3. Recovery prompt lists the killed Basic engine recording as partial with video + audio.
    let listed = prompt_list(&dir);
    assert_eq!(listed["count"].as_u64(), Some(1), "{listed}");
    let rec = &listed["recordings"][0];
    assert_eq!(rec["container"].as_str(), Some("mp4"), "{listed}");
    assert_eq!(rec["state"].as_str(), Some("partial"), "{listed}");
    assert_eq!(rec["orphan"].as_bool(), Some(false), "{listed}");
    assert_eq!(rec["video_track"].as_bool(), Some(true), "{listed}");
    assert_audio_track_count(rec, 2);

    // 4. Recovery finalizes into a standard faststart MP4 and reconciles the journal.
    let recovered = cli(
        &dir,
        &[
            "--recording-recovery-prompt",
            &json!({"action": "recover", "path": movie}).to_string(),
        ],
    );
    assert_eq!(recovered["recovered"].as_bool(), Some(true), "{recovered}");
    assert_eq!(recovered["verified"].as_bool(), Some(true), "{recovered}");
    assert_eq!(
        recovered["journal_cleared"].as_bool(),
        Some(true),
        "{recovered}"
    );
    assert_eq!(
        recovered["state"].as_str(),
        Some("finalized"),
        "{recovered}"
    );
    assert_audio_track_count(&recovered, 2);

    let final_bytes = fs::read(&movie).unwrap();
    let final_kinds = top_kinds(&final_bytes, true);
    assert_eq!(final_kinds[0], *b"ftyp");
    assert!(!final_kinds.contains(&*b"moof"), "{final_kinds:?}");
    let moov_pos = final_kinds.iter().position(|k| k == b"moov").unwrap();
    let mdat_pos = final_kinds.iter().position(|k| k == b"mdat").unwrap();
    assert!(moov_pos < mdat_pos, "recovered Basic MP4 must be faststart");

    let parsed = mp4::read_tracks(&movie).expect("recovered Basic engine MP4 parses cleanly");
    let v_track = parsed
        .iter()
        .find(|t| t.is_video())
        .expect("recovered video track");
    let a_track = parsed
        .iter()
        .find(|t| t.is_audio())
        .expect("recovered audio track");
    assert_eq!(v_track.sizes.len() as u64, frag_video);
    assert_eq!(a_track.sizes.len() as u64, frag_audio);

    assert_eq!(
        read_json(&journal_path)["entries"]
            .as_array()
            .unwrap()
            .len(),
        0
    );
    assert_eq!(prompt_list(&dir)["count"].as_u64(), Some(0));
}

#[test]
fn unsuccessful_or_unverified_recovery_does_not_clear_journal() {
    let dir = scratch("unverified-recovery-keeps-journal");
    let state_dir = dir.join("recording-recovery");
    fs::create_dir_all(&state_dir).unwrap();

    // Write an ftyp-only MP4 (no moov, no fragments, zero recoverable media) and journal it.
    let broken_mp4 = dir.join("broken_no_samples.mp4");
    let mut ftyp = Vec::new();
    ftyp.extend_from_slice(&24u32.to_be_bytes());
    ftyp.extend_from_slice(b"ftyp");
    ftyp.extend_from_slice(b"isom");
    ftyp.extend_from_slice(&0x200u32.to_be_bytes());
    ftyp.extend_from_slice(b"isommp41");
    fs::write(&broken_mp4, &ftyp).unwrap();
    fs::write(
        state_dir.join("journal.json"),
        json!({
            "entries": [{
                "session": "deadbeef0000000000000001",
                "path": broken_mp4.to_str().unwrap(),
                "container": "mp4",
                "started_unix_ms": 1_700_000_000_000u64,
            }]
        })
        .to_string(),
    )
    .unwrap();

    // CLI recover reports recovered=false, verified=false, journal_cleared=false and keeps the journal entry.
    let cli_resp = cli(
        &dir,
        &[
            "--recording-recovery-prompt",
            "recover",
            &json!({"path": broken_mp4}).to_string(),
        ],
    );
    assert_eq!(cli_resp["recovered"].as_bool(), Some(false), "{cli_resp}");
    assert_eq!(cli_resp["verified"].as_bool(), Some(false), "{cli_resp}");
    assert_eq!(
        cli_resp["journal_cleared"].as_bool(),
        Some(false),
        "{cli_resp}"
    );
    let journal = read_json(&state_dir.join("journal.json"));
    assert_eq!(
        journal["entries"].as_array().unwrap().len(),
        1,
        "unverified CLI recovery must not clear the journal: {journal}"
    );
    assert_eq!(prompt_list(&dir)["count"].as_u64(), Some(1));

    // Served MCP recover also refuses to clear the journal when nothing was verified.
    let server = Serve::start(&dir);
    let rpc_resp = server.structured(
        "recording_recovery_prompt",
        json!({"action": "recover", "path": broken_mp4}),
    );
    assert_eq!(rpc_resp["recovered"].as_bool(), Some(false), "{rpc_resp}");
    assert_eq!(rpc_resp["verified"].as_bool(), Some(false), "{rpc_resp}");
    assert_eq!(
        rpc_resp["journal_cleared"].as_bool(),
        Some(false),
        "{rpc_resp}"
    );
    let journal_after_rpc = read_json(&state_dir.join("journal.json"));
    assert_eq!(
        journal_after_rpc["entries"].as_array().unwrap().len(),
        1,
        "unverified MCP recovery must not clear the journal: {journal_after_rpc}"
    );

    // Explicit keep_partial disposition clears the journal cleanly.
    let kept = server.structured(
        "recording_recovery_prompt",
        json!({"action": "keep_partial", "path": broken_mp4}),
    );
    assert_eq!(kept["kept"].as_bool(), Some(true), "{kept}");
    drop(server);
    let journal_final = read_json(&state_dir.join("journal.json"));
    assert_eq!(
        journal_final["entries"].as_array().unwrap().len(),
        0,
        "{journal_final}"
    );
    assert_eq!(prompt_list(&dir)["count"].as_u64(), Some(0));
}

#[test]
fn non_vbr_studio_recordings_survive_interruption_with_multipass_selected() {
    for mode in ["crf", "cqp", "cbr"] {
        let dir = scratch(mode);
        for setting in [
            "output.container=hybrid_mp4",
            "output.video_encoder=h264",
            "output.multipass=two_pass",
            "output.fragment_frames=3",
            &format!("output.rate_control={mode}"),
        ] {
            cli(&dir, &["--settings-set", setting]);
        }
        let server = Serve::start(&dir);
        server.structured(
            "scene_new",
            json!({"name": "Stage", "width": 64, "height": 64}),
        );
        server.structured(
            "source_switch",
            json!({"kind": "color", "id": "color", "layer": "Fill"}),
        );
        let start = server.structured("capture_start", json!({"name": mode}));
        let folder = Path::new(start["output_directory"].as_str().unwrap());
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        let movie = loop {
            let status = server.structured("studio_status", json!({}));
            if status["capture"]["frames"].as_u64().unwrap_or(0) >= 3 {
                let markers =
                    server.structured("live_chapter_markers", json!({"action": "status"}));
                let path = PathBuf::from(markers["output"].as_str().unwrap());
                assert_eq!(path.parent(), Some(folder));
                if disc_library::live_chapter_markers::media_duration_ms(&path)
                    .is_ok_and(|ms| ms > 0)
                {
                    break path;
                }
            }
            assert!(
                std::time::Instant::now() < deadline,
                "{mode} did not flush live media: {status}"
            );
            std::thread::sleep(Duration::from_millis(50));
        };
        // Kill only this test's server, without capture_stop or writer finalization.
        drop(server);
        let interrupted = fs::read(&movie).unwrap();
        assert!(top_kinds(&interrupted, false).contains(b"moof"), "{mode}");
        let listed = prompt_list(&dir);
        assert_eq!(
            listed["recordings"][0]["path"],
            movie.to_str().unwrap(),
            "{listed}"
        );
        let result = cli(
            &dir,
            &[
                "--recording-recovery-prompt",
                "recover",
                &json!({"path": movie}).to_string(),
            ],
        );
        assert_eq!(result["verified"], true, "{mode}: {result}");
        assert_eq!(result["journal_cleared"], true, "{mode}: {result}");
        let tracks = mp4::read_tracks(&movie).unwrap();
        let video = tracks.iter().find(|t| t.is_video()).unwrap();
        assert!(video.sizes.len() >= 3, "{mode}: {result}");
        assert_eq!(prompt_list(&dir)["count"], 0);
    }
}

/// A recording interrupted mid-delivery is named by the journal, listed with
/// its video and its declared audio track over the command line and the
/// served MCP surface alike, and recovery finishes it into a standard file
/// that keeps every audio track and decodes cleanly.
#[test]
fn an_interrupted_recording_is_listed_and_recovered() {
    let dir = scratch("recording-recovery-interrupted");
    let source = generate_source(&dir, "long.m2v", 600);
    let wav = dir.join("tone.wav");
    write_test_wav(&wav, 10);
    let rec = dir.join("rec").join("rec.mp4");

    record_interrupted(&dir, &source, &wav, &rec);

    // The journal named the recording the moment its container opened.
    let journal = read_json(&dir.join("recording-recovery").join("journal.json"));
    let entries = journal["entries"]
        .as_array()
        .expect("the journal holds entries");
    assert_eq!(entries.len(), 1, "{journal}");
    assert_eq!(entries[0]["path"].as_str(), Some(rec.to_str().unwrap()));
    assert_eq!(entries[0]["container"].as_str(), Some("mp4"));
    assert!(
        entries[0]["session"]
            .as_str()
            .is_some_and(|s| !s.is_empty()),
        "{journal}"
    );
    assert!(
        entries[0]["started_unix_ms"].as_u64().unwrap_or(0) > 0,
        "{journal}"
    );

    // The command line lists the unfinished recording with its tracks.
    let listed = prompt_list(&dir);
    assert_eq!(listed["action"].as_str(), Some("list"), "{listed}");
    assert_eq!(listed["count"].as_u64(), Some(1), "{listed}");
    assert_eq!(listed["prompt_enabled"].as_bool(), Some(true), "{listed}");
    assert_eq!(
        listed["scan_dirs"],
        json!([dir.to_string_lossy()]),
        "{listed}"
    );
    assert_eq!(
        listed["review_dir"].as_str(),
        Some(
            dir.join("recording-recovery")
                .join("review")
                .to_str()
                .unwrap()
        ),
        "{listed}"
    );
    let recording = &listed["recordings"][0];
    assert_eq!(
        recording["path"].as_str(),
        Some(rec.to_str().unwrap()),
        "{listed}"
    );
    assert_eq!(recording["container"].as_str(), Some("mp4"), "{listed}");
    assert_eq!(recording["state"].as_str(), Some("partial"), "{listed}");
    assert_eq!(recording["video_track"].as_bool(), Some(true), "{listed}");
    assert_eq!(recording["audio_tracks"].as_u64(), Some(1), "{listed}");
    assert_eq!(recording["orphan"].as_bool(), Some(false), "{listed}");
    assert!(
        recording["session"].as_str().is_some_and(|s| !s.is_empty()),
        "{listed}"
    );
    assert!(
        recording["size_bytes"].as_u64().unwrap_or(0) > 0,
        "{listed}"
    );
    assert!(
        recording["duration_ms"].as_u64().unwrap_or(0) > 0,
        "{listed}"
    );
    let tracks = recording["tracks"]
        .as_array()
        .expect("the listing carries tracks");
    assert_eq!(tracks.len(), 2, "{listed}");
    let video = tracks
        .iter()
        .find(|track| track["kind"].as_str() == Some("video"))
        .expect("the listing carries the video track");
    let audio = tracks
        .iter()
        .find(|track| track["kind"].as_str() == Some("audio"))
        .expect("the listing carries the declared audio track");
    assert_eq!(video["codec"].as_str(), Some("avc1"), "{listed}");
    assert!(video["samples"].as_u64().unwrap_or(0) > 0, "{listed}");
    assert_eq!(audio["codec"].as_str(), Some("mp4a"), "{listed}");
    let held_video_samples = video["samples"].as_u64().unwrap();
    let held_audio_samples = audio["samples"].as_u64().unwrap_or(0);
    assert!(
        held_audio_samples > 0,
        "the interrupted run must flush nonempty audio samples alongside video: {listed}"
    );
    assert!(
        audio["duration_ms"].as_u64().unwrap_or(0) > 0,
        "the interrupted run must report positive audio duration: {listed}"
    );

    // The interrupted file is a hybrid file: its type box leads, its movie
    // header is at the front, and the flushed groups sit behind it as fragments.
    let interrupted = fs::read(&rec).unwrap();
    let fragment_samples = extract_fragment_samples(&interrupted);
    let fragment_audio = fragment_samples
        .get(&2)
        .expect("the interrupted fragments carry populated audio samples on track 2");
    assert_eq!(
        fragment_audio.len() as u64,
        held_audio_samples,
        "fragment parser and recovery inspector must agree on surviving audio sample count"
    );
    let kinds = top_kinds(&interrupted, false);
    assert_eq!(
        kinds[0], *b"ftyp",
        "the interrupted file keeps its type box"
    );
    assert!(
        kinds.iter().filter(|kind| **kind == *b"moof").count() >= 1,
        "the interrupted run left no fragments among {} boxes: {kinds:?}",
        kinds.len()
    );

    // The served MCP surface answers the same list through the same engine.
    let server = Serve::start(&dir);
    let rpc = server.structured(
        "recording_recovery_prompt",
        json!({"input": {"action": "list"}}),
    );
    assert_eq!(rpc, listed, "the served list differs from the command line");
    let direct = server.structured("recording_recovery_prompt", json!({"action": "list"}));
    assert_eq!(direct["count"].as_u64(), Some(1), "{direct}");
    assert_eq!(
        direct["recordings"][0]["state"].as_str(),
        Some("partial"),
        "{direct}"
    );
    drop(server);

    // Recovery finishes the recording into a standard file of its own container.
    let recovered = cli(
        &dir,
        &[
            "--recording-recovery-prompt",
            &json!({"action": "recover", "path": rec.to_str().unwrap()}).to_string(),
        ],
    );
    assert_eq!(recovered["action"].as_str(), Some("recover"), "{recovered}");
    assert_eq!(recovered["recovered"].as_bool(), Some(true), "{recovered}");
    assert_eq!(recovered["verified"].as_bool(), Some(true), "{recovered}");
    assert_eq!(
        recovered["state"].as_str(),
        Some("finalized"),
        "{recovered}"
    );
    assert_eq!(recovered["container"].as_str(), Some("mp4"), "{recovered}");
    assert_eq!(
        recovered["video_track"].as_bool(),
        Some(true),
        "{recovered}"
    );
    assert_eq!(recovered["audio_tracks"].as_u64(), Some(1), "{recovered}");
    assert_eq!(
        recovered["journal_cleared"].as_bool(),
        Some(true),
        "{recovered}"
    );
    assert!(
        recovered["size_bytes"].as_u64().unwrap_or(0) > 0,
        "{recovered}"
    );
    let recovered_tracks = recovered["tracks"]
        .as_array()
        .expect("the receipt carries tracks");
    let recovered_audio = recovered_tracks
        .iter()
        .find(|track| track["kind"].as_str() == Some("audio"))
        .expect("recovery preserves the populated audio track");
    assert_eq!(
        recovered_audio["codec"].as_str(),
        Some("mp4a"),
        "{recovered}"
    );
    assert_eq!(
        recovered_audio["samples"].as_u64(),
        Some(held_audio_samples),
        "recovery lost audio samples: {recovered}"
    );
    assert!(
        recovered_audio["duration_ms"].as_u64().unwrap_or(0) > 0,
        "recovery must report positive audio duration: {recovered}"
    );

    // The recovered file is a standard faststart file holding every video and
    // audio sample the surviving fragments carried, with exact bytes and timing.
    let bytes = fs::read(&rec).unwrap();
    let kinds = top_kinds(&bytes, true);
    assert_eq!(
        kinds[0], *b"ftyp",
        "the recovered file leads with its type box"
    );
    assert!(
        !kinds.contains(&*b"moof"),
        "the recovered file holds no fragments: {kinds:?}"
    );
    let moov_at = kinds
        .iter()
        .position(|kind| *kind == *b"moov")
        .expect("the recovered file carries a movie header");
    let mdat_at = kinds
        .iter()
        .position(|kind| *kind == *b"mdat")
        .expect("the recovered file carries media data");
    assert!(moov_at < mdat_at, "the movie header precedes the media");
    let handlers = trak_handlers(&bytes);
    assert_eq!(
        handlers.len(),
        2,
        "the recovered file carries both tracks: {handlers:?}"
    );
    let video_samples = handlers
        .iter()
        .find(|(handler, _)| *handler == *b"vide")
        .map(|(_, samples)| *samples)
        .expect("the recovered file carries the video track");
    let audio_samples = handlers
        .iter()
        .find(|(handler, _)| *handler == *b"soun")
        .map(|(_, samples)| *samples)
        .expect("the recovered file carries the audio track");
    assert_eq!(video_samples, held_video_samples, "recovery lost pictures");
    assert_eq!(
        audio_samples, held_audio_samples,
        "the recovered audio track must hold every surviving audio packet"
    );
    assert_eq!(video_track_samples(&bytes), held_video_samples);

    // Verify sample-by-sample audio packet bytes and durations match the fragments.
    let parsed_tracks = mp4::read_tracks(&rec).expect("recovered MP4 parses cleanly");
    let parsed_audio = parsed_tracks
        .iter()
        .find(|t| t.handler == *b"soun")
        .expect("recovered MP4 carries sound track");
    assert_eq!(parsed_audio.sizes.len(), fragment_audio.len());
    assert_eq!(parsed_audio.sample_durations.len(), fragment_audio.len());
    let mut rec_file = fs::File::open(&rec).unwrap();
    for (idx, (expected_dur, expected_bytes)) in fragment_audio.iter().enumerate() {
        assert_eq!(
            parsed_audio.sample_durations[idx], *expected_dur,
            "recovered audio timestamp duration diverged at sample {idx}"
        );
        let actual = mp4::read_sample(&mut rec_file, parsed_audio, idx).unwrap();
        assert_eq!(
            actual, *expected_bytes,
            "recovered audio payload bytes diverged at sample {idx}"
        );
    }

    // Measure the decoded recovered audio track through the public CLI: it must
    // decode real non-silent audio rather than empty samples.
    let master_check = cli(&dir, &["--audio-master-check", rec.to_str().unwrap()]);
    assert!(
        master_check["frames"].as_u64().unwrap_or(0) >= 24_000,
        "recovered audio must decode nonempty PCM frames: {master_check}"
    );
    assert!(
        master_check["seconds"].as_f64().unwrap_or(0.0) > 0.5,
        "recovered audio must span real playback time: {master_check}"
    );
    assert!(
        master_check["loudness"]["sample_peak"]
            .as_f64()
            .unwrap_or(-120.0)
            > -40.0,
        "recovered audio must carry audible tone energy: {master_check}"
    );

    // Decode every recovered picture with the same reader used for editing.
    let decoded = dir.join("decoded.mp4");
    let result = cli(
        &dir,
        &[
            "--video-filters",
            &json!({"source": &rec, "output": &decoded}).to_string(),
        ],
    );
    assert_eq!(
        result["frames"].as_u64(),
        Some(held_video_samples),
        "{result}"
    );
    let filtered = fs::read(&decoded).unwrap();
    assert_eq!(video_track_samples(&filtered), held_video_samples);
    assert!(
        trak_handlers(&filtered)
            .iter()
            .any(|(kind, count)| kind == b"soun" && *count > 0),
        "editing the recovered file must preserve its populated soundtrack"
    );
    assert_eq!(
        fs::read(&rec).unwrap(),
        bytes,
        "editing changed the recovered tracks"
    );
    assert!(recovered_tracks
        .iter()
        .any(|t| t["kind"] == "video" && t["codec"] == "avc1"));

    // The decision cleared the journal; the prompt offers nothing further.
    let after = prompt_list(&dir);
    assert_eq!(after["count"].as_u64(), Some(0), "{after}");
    let journal = read_json(&dir.join("recording-recovery").join("journal.json"));
    assert_eq!(journal["entries"].as_array().unwrap().len(), 0, "{journal}");
}

/// A killed multi-audio-track recording preserves every populated audio track,
/// exact packet bytes, per-sample durations/timestamps, track order, and clean
/// decodable waveforms across both the CLI and served MCP recovery paths.
#[test]
fn multi_track_interrupted_recording_preserves_audio_packets_timestamps_and_order() {
    let dir = scratch("recording-recovery-multitrack");
    let source = generate_multi_audio_source(&dir, "multi_source.mp4", 300);
    let rec = dir.join("rec").join("multi.mp4");

    record_interrupted_pipeline(&dir, &source, None, &rec);

    // Both CLI and served MCP list must report video + both populated audio tracks.
    let listed = prompt_list(&dir);
    assert_eq!(listed["count"].as_u64(), Some(1), "{listed}");
    let recording = &listed["recordings"][0];
    assert_eq!(recording["video_track"].as_bool(), Some(true), "{listed}");
    assert_eq!(recording["audio_tracks"].as_u64(), Some(2), "{listed}");
    let listed_tracks = recording["tracks"].as_array().unwrap();
    assert_eq!(listed_tracks.len(), 3, "{listed}");
    let audio_tracks_listed: Vec<&Value> = listed_tracks
        .iter()
        .filter(|t| t["kind"].as_str() == Some("audio"))
        .collect();
    assert_eq!(audio_tracks_listed.len(), 2, "{listed}");
    assert_eq!(
        audio_tracks_listed[0]["language"].as_str(),
        Some("eng"),
        "{listed}"
    );
    assert_eq!(
        audio_tracks_listed[1]["language"].as_str(),
        Some("fra"),
        "{listed}"
    );
    let held_a1 = audio_tracks_listed[0]["samples"].as_u64().unwrap_or(0);
    let held_a2 = audio_tracks_listed[1]["samples"].as_u64().unwrap_or(0);
    assert!(
        held_a1 > 20,
        "track 1 must hold real audio packets: {listed}"
    );
    assert!(
        held_a2 > 20,
        "track 2 must hold real audio packets: {listed}"
    );
    assert!(
        audio_tracks_listed[0]["duration_ms"].as_u64().unwrap_or(0) >= 1_000,
        "{listed}"
    );
    assert!(
        audio_tracks_listed[1]["duration_ms"].as_u64().unwrap_or(0) >= 1_000,
        "{listed}"
    );

    let server = Serve::start(&dir);
    let rpc_listed = server.structured("recording_recovery_prompt", json!({"action": "list"}));
    assert_eq!(rpc_listed, listed, "served MCP list must match CLI list");

    // Snapshot surviving per-track sample bytes & durations from the fragments before recovery.
    let interrupted = fs::read(&rec).unwrap();
    let fragments = extract_fragment_samples(&interrupted);
    let frag_video = fragments.get(&1).expect("video fragments");
    let frag_a1 = fragments.get(&2).expect("audio track 1 fragments");
    let frag_a2 = fragments.get(&3).expect("audio track 2 fragments");
    assert_eq!(frag_a1.len() as u64, held_a1);
    assert_eq!(frag_a2.len() as u64, held_a2);

    // Recover through the served MCP operation.
    let recovered = server.structured(
        "recording_recovery_prompt",
        json!({"action": "recover", "path": rec.to_str().unwrap()}),
    );
    drop(server);
    assert_eq!(recovered["recovered"].as_bool(), Some(true), "{recovered}");
    assert_eq!(recovered["verified"].as_bool(), Some(true), "{recovered}");
    assert_eq!(
        recovered["state"].as_str(),
        Some("finalized"),
        "{recovered}"
    );
    assert_eq!(recovered["audio_tracks"].as_u64(), Some(2), "{recovered}");

    // Verify faststart layout, exact track order, exact per-sample durations,
    // and exact packet bytes on BOTH recovered audio tracks.
    let bytes = fs::read(&rec).unwrap();
    let kinds = top_kinds(&bytes, true);
    assert_eq!(kinds[0], *b"ftyp");
    assert!(!kinds.contains(&*b"moof"));
    let parsed = mp4::read_tracks(&rec).expect("recovered multi-track MP4 parses");
    assert_eq!(parsed.len(), 3);
    assert_eq!(parsed[0].handler, *b"vide");
    assert_eq!(parsed[0].sizes.len(), frag_video.len());
    assert_eq!(parsed[1].handler, *b"soun");
    assert_eq!(parsed[1].language, *b"eng");
    assert_eq!(parsed[2].handler, *b"soun");
    assert_eq!(parsed[2].language, *b"fra");

    let mut file = fs::File::open(&rec).unwrap();
    let mut decoded_packets: [Vec<Vec<u8>>; 2] = [Vec::new(), Vec::new()];
    for (slot, (track, expected)) in [(&parsed[1], frag_a1), (&parsed[2], frag_a2)]
        .into_iter()
        .enumerate()
    {
        assert_eq!(track.sizes.len(), expected.len());
        assert_eq!(track.sample_durations.len(), expected.len());
        for (idx, (exp_dur, exp_bytes)) in expected.iter().enumerate() {
            assert_eq!(
                track.sample_durations[idx],
                *exp_dur,
                "audio track {} duration mismatch at sample {idx}",
                slot + 1
            );
            let actual = mp4::read_sample(&mut file, track, idx).unwrap();
            assert_eq!(
                actual,
                *exp_bytes,
                "audio track {} packet mismatch at sample {idx}",
                slot + 1
            );
            decoded_packets[slot].push(actual);
        }
    }

    // Decode both tracks back to PCM and verify each kept its distinct tone
    // (English = 440 Hz, French = 880 Hz), proving zero track swap or corruption.
    let pcm_eng = aac_lc::decode_audio_with_rate(&decoded_packets[0], 2, parsed[1].sample_rate)
        .expect("English AAC track decodes cleanly");
    let pcm_fra = aac_lc::decode_audio_with_rate(&decoded_packets[1], 2, parsed[2].sample_rate)
        .expect("French AAC track decodes cleanly");
    let hz_eng = estimate_tone_hz(&pcm_eng, 2, parsed[1].sample_rate);
    let hz_fra = estimate_tone_hz(&pcm_fra, 2, parsed[2].sample_rate);
    assert!(
        (hz_eng - 440.0).abs() < 35.0,
        "recovered English track lost 440 Hz tone (measured {hz_eng:.1} Hz)"
    );
    assert!(
        (hz_fra - 880.0).abs() < 55.0,
        "recovered French track lost 880 Hz tone (measured {hz_fra:.1} Hz)"
    );

    // Public CLI audio check must also report and measure BOTH recovered tracks.
    let audio_check = cli(&dir, &["--audio-master-check", rec.to_str().unwrap()]);
    let checked_tracks = audio_check["audio_tracks"]
        .as_array()
        .expect("audio_tracks array");
    assert_eq!(checked_tracks.len(), 2, "{audio_check}");
    assert_eq!(
        checked_tracks[0]["language"].as_str(),
        Some("eng"),
        "{audio_check}"
    );
    assert_eq!(
        checked_tracks[1]["language"].as_str(),
        Some("fra"),
        "{audio_check}"
    );
    assert!(
        checked_tracks[0]["frames"].as_u64().unwrap_or(0) > 40_000,
        "{audio_check}"
    );
    assert!(
        checked_tracks[1]["frames"].as_u64().unwrap_or(0) > 40_000,
        "{audio_check}"
    );

    // Public video decode also succeeds across every recovered video frame.
    let decoded = dir.join("decoded_multi.mp4");
    let filtered = cli(
        &dir,
        &[
            "--video-filters",
            &json!({"source": &rec, "output": &decoded}).to_string(),
        ],
    );
    assert_eq!(
        filtered["frames"].as_u64(),
        Some(frag_video.len() as u64),
        "{filtered}"
    );
}

/// An interrupted recording whose declared audio track received zero packets
/// before the crash still recovers its video cleanly without manufacturing
/// silence during follow-up decoding.
#[test]
fn interrupted_recording_with_empty_declared_audio_track_decodes_cleanly() {
    let dir = scratch("recording-recovery-empty-audio");
    let source = generate_source(&dir, "long.m2v", 600);
    let rec = dir.join("rec").join("video_only_declared_audio.mp4");
    fs::create_dir_all(rec.parent().unwrap()).unwrap();

    // Record a silent video-only elementary stream and kill mid-run so recovery
    // finishes the pictures cleanly without manufacturing any audio track.
    record_interrupted_pipeline(&dir, &source, None, &rec);

    let listed = prompt_list(&dir);
    assert_eq!(listed["count"].as_u64(), Some(1), "{listed}");
    let recovered = cli(
        &dir,
        &[
            "--recording-recovery-prompt",
            &json!({"action": "recover", "path": rec.to_str().unwrap()}).to_string(),
        ],
    );
    assert_eq!(recovered["recovered"].as_bool(), Some(true), "{recovered}");
    let video_samples = video_track_samples(&fs::read(&rec).unwrap());
    assert!(video_samples > 0);
    let decoded = dir.join("decoded_video_only.mp4");
    let result = cli(
        &dir,
        &[
            "--video-filters",
            &json!({"source": &rec, "output": &decoded}).to_string(),
        ],
    );
    assert_eq!(result["frames"].as_u64(), Some(video_samples), "{result}");
    assert!(
        trak_handlers(&fs::read(&decoded).unwrap())
            .iter()
            .all(|(kind, count)| kind != b"soun" || *count == 0),
        "decoding a silent recovered recording must not manufacture audio samples"
    );
}

/// Keeping a partial file leaves its bytes exactly as they were and the prompt
/// does not ask about it again; discarding moves it into the configured review
/// area without deleting it, and restoring returns it to where it came from.
#[test]
fn keep_partial_freezes_and_discard_moves_for_restore() {
    let dir = scratch("recording-recovery-decisions");
    let source = generate_source(&dir, "long.m2v", 600);
    let wav = dir.join("tone.wav");
    write_test_wav(&wav, 2);

    // A kept partial file stays byte for byte as it was.
    let kept_file = dir.join("rec").join("kept.mp4");
    record_interrupted(&dir, &source, &wav, &kept_file);
    let before = fs::read(&kept_file).unwrap();
    let kept = cli(
        &dir,
        &[
            "--recording-recovery-prompt",
            &json!({"action": "keep_partial", "path": kept_file.to_str().unwrap()}).to_string(),
        ],
    );
    assert_eq!(kept["action"].as_str(), Some("keep_partial"), "{kept}");
    assert_eq!(kept["kept"].as_bool(), Some(true), "{kept}");
    assert_eq!(kept["state"].as_str(), Some("partial"), "{kept}");
    assert_eq!(
        kept["size_bytes"].as_u64(),
        Some(before.len() as u64),
        "{kept}"
    );
    assert_eq!(
        fs::read(&kept_file).unwrap(),
        before,
        "keeping a partial file changed its bytes"
    );
    let reviewed = read_json(&dir.join("recording-recovery").join("reviewed.json"));
    assert!(
        reviewed["entries"]
            .as_array()
            .unwrap()
            .iter()
            .any(|mark| mark["path"].as_str() == Some(kept_file.to_str().unwrap())),
        "the reviewed marker names the kept file: {reviewed}"
    );
    let listed = prompt_list(&dir);
    assert_eq!(listed["count"].as_u64(), Some(0), "{listed}");

    // A discarded recording moves into the configured review area, and the
    // move is recorded so it can be undone.
    let discarded_file = dir.join("discarded.mp4");
    record_interrupted(&dir, &source, &wav, &discarded_file);
    let before_discard = fs::read(&discarded_file).unwrap();
    let custom_review = dir.join("custom-review");
    cli(
        &dir,
        &[
            "--settings-set",
            &format!(
                "recording.recovery_review_dir={}",
                custom_review.to_str().unwrap()
            ),
        ],
    );
    let listed = prompt_list(&dir);
    assert_eq!(
        listed["review_dir"].as_str(),
        Some(custom_review.to_str().unwrap()),
        "the review directory setting is read live: {listed}"
    );
    let discarded = cli(
        &dir,
        &[
            "--recording-recovery-prompt",
            &json!({"action": "discard", "path": discarded_file.to_str().unwrap()}).to_string(),
        ],
    );
    assert_eq!(discarded["action"].as_str(), Some("discard"), "{discarded}");
    assert_eq!(discarded["moved"].as_bool(), Some(true), "{discarded}");
    let review_path = custom_review.join("discarded.mp4");
    assert_eq!(
        discarded["review_path"].as_str(),
        Some(review_path.to_str().unwrap()),
        "{discarded}"
    );
    assert!(
        review_path.is_file(),
        "the discarded recording was not moved"
    );
    assert!(
        !discarded_file.exists(),
        "the discarded recording stayed where it was"
    );
    assert_eq!(
        fs::read(&review_path).unwrap(),
        before_discard,
        "the move changed the recording's bytes"
    );
    let moves = read_json(&dir.join("recording-recovery").join("moves.json"));
    assert!(
        moves["entries"]
            .as_array()
            .unwrap()
            .iter()
            .any(|move_entry| move_entry["path"].as_str()
                == Some(discarded_file.to_str().unwrap())
                && move_entry["review_path"].as_str() == Some(review_path.to_str().unwrap())),
        "the move is recorded: {moves}"
    );
    let listed = prompt_list(&dir);
    assert_eq!(listed["count"].as_u64(), Some(0), "{listed}");

    // Restoring returns the recording to where it came from, and the scan of
    // the recording directories names it again as an unfinished recording.
    let restored = cli(
        &dir,
        &[
            "--recording-recovery-prompt",
            &json!({"action": "restore", "path": review_path.to_str().unwrap()}).to_string(),
        ],
    );
    assert_eq!(restored["action"].as_str(), Some("restore"), "{restored}");
    assert_eq!(restored["restored"].as_bool(), Some(true), "{restored}");
    assert_eq!(
        restored["restored_to"].as_str(),
        Some(discarded_file.to_str().unwrap()),
        "{restored}"
    );
    assert!(discarded_file.is_file(), "the restore left no file");
    assert!(
        !review_path.exists(),
        "the review area kept a copy of the restored recording"
    );
    assert_eq!(
        fs::read(&discarded_file).unwrap(),
        before_discard,
        "the restore changed the recording's bytes"
    );
    let listed = prompt_list(&dir);
    assert_eq!(listed["count"].as_u64(), Some(1), "{listed}");
    let recording = &listed["recordings"][0];
    assert_eq!(
        recording["path"].as_str(),
        Some(discarded_file.to_str().unwrap()),
        "{listed}"
    );
    assert_eq!(recording["orphan"].as_bool(), Some(true), "{listed}");
    assert!(recording["session"].is_null(), "{listed}");
    assert_eq!(recording["state"].as_str(), Some("partial"), "{listed}");
}

/// The settings gate the prompt and are read live; the operation refuses
/// unknown fields, unknown actions and missing paths; and the operations
/// declaration carries the control with its canonical digest.
#[test]
fn overlap_malformed_state_and_restore_collisions_are_local() {
    let dir = scratch("recovery-scan");
    let path = dir.join("recording.ts");
    let state = dir.join("recording-recovery");
    fs::create_dir_all(&state).unwrap();
    let mut packets = vec![0u8; 376];
    packets[0] = 0x47;
    packets[188] = 0x47;
    fs::write(&path, &packets).unwrap();
    fs::write(dir.join("broken.flv"), b"FLV\x01").unwrap();
    fs::write(state.join("journal.json"), b"{").unwrap();
    cli(
        &dir,
        &[
            "--settings-set",
            &format!("recording.recovery_scan_dirs={0};{0}", dir.display()),
        ],
    );
    let list = prompt_list(&dir);
    assert_eq!(list["count"], 1, "{list}");
    assert_eq!(list["recordings"][0]["path"], path.to_str().unwrap());
    assert!(list["warnings"].as_array().unwrap().len() >= 2);
    fs::write(state.join("moves.json"), b"{").unwrap();
    let body = json!({"path":path}).to_string();
    cli_fail(&dir, &["--recording-recovery-prompt", "discard", &body]);
    assert_eq!(fs::read(&path).unwrap(), packets);
    fs::write(state.join("moves.json"), br#"{"entries":[]}"#).unwrap();
    let server = Serve::start(&dir);
    let moved = server.structured(
        "recording_recovery_prompt",
        json!({"action":"discard","path":path}),
    );
    let review = PathBuf::from(moved["review_path"].as_str().unwrap());
    assert_eq!(fs::read(&review).unwrap(), packets);
    fs::write(&path, b"new bytes").unwrap();
    let collision = server.call(
        "recording_recovery_prompt",
        json!({"action":"restore","path":review}),
    );
    assert_eq!(collision["isError"], true);
    assert_eq!(fs::read(&path).unwrap(), b"new bytes");
    assert_eq!(fs::read(&review).unwrap(), packets);
    fs::rename(&path, dir.join("new.ts")).unwrap();
    let restored = server.structured(
        "recording_recovery_prompt",
        json!({"input":{"action":"restore","path":review}}),
    );
    assert_eq!(restored["restored"], true);
    assert_eq!(fs::read(&path).unwrap(), packets);
    assert_eq!(
        server.structured("recording_recovery_prompt", json!({}))["count"],
        1
    );
}

#[test]
fn settings_rejections_and_the_declaration_hold() {
    let dir = scratch("recording-recovery-settings");
    // A stale optional widget must not disable CLI, MCP or settings.
    let widgets = dir.join("design/widgets");
    fs::create_dir_all(&widgets).unwrap();
    fs::write(
        widgets.join("widget.disc-library.capture-monitor-picker.dzv3"),
        b"{}",
    )
    .unwrap();

    // The three settings carry their built-in defaults.
    let enabled = cli(
        &dir,
        &["--settings-get", "recording.recovery_prompt_enabled"],
    );
    assert_eq!(
        enabled["key"].as_str(),
        Some("recording.recovery_prompt_enabled"),
        "{enabled}"
    );
    assert_eq!(enabled["default"].as_bool(), Some(true), "{enabled}");
    assert_eq!(enabled["value"].as_bool(), Some(true), "{enabled}");
    let scan_dirs = cli(&dir, &["--settings-get", "recording.recovery_scan_dirs"]);
    assert_eq!(scan_dirs["default"].as_str(), Some(""), "{scan_dirs}");
    let review_dir = cli(&dir, &["--settings-get", "recording.recovery_review_dir"]);
    assert_eq!(review_dir["default"].as_str(), Some(""), "{review_dir}");
    let listed = prompt_list(&dir);
    assert_eq!(listed["prompt_enabled"].as_bool(), Some(true), "{listed}");
    assert_eq!(listed["count"].as_u64(), Some(0), "{listed}");

    // Persisting the setting changes the prompt's behavior.
    cli(
        &dir,
        &["--settings-set", "recording.recovery_prompt_enabled=false"],
    );
    let enabled = cli(
        &dir,
        &["--settings-get", "recording.recovery_prompt_enabled"],
    );
    assert_eq!(enabled["value"].as_bool(), Some(false), "{enabled}");
    let listed = prompt_list(&dir);
    assert_eq!(
        listed["prompt_enabled"].as_bool(),
        Some(false),
        "the disabled prompt still answers as enabled: {listed}"
    );
    assert_eq!(listed["count"].as_u64(), Some(0), "{listed}");

    // The operation refuses what it does not know.
    let refusal = cli_fail(
        &dir,
        &["--recording-recovery-prompt", r#"{"action":"bogus"}"#],
    );
    assert!(refusal.contains(r#"unknown action "bogus""#), "{refusal}");
    let refusal = cli_fail(
        &dir,
        &[
            "--recording-recovery-prompt",
            r#"{"action":"list","bogus":1}"#,
        ],
    );
    assert!(refusal.contains(r#"unknown field "bogus""#), "{refusal}");
    let refusal = cli_fail(
        &dir,
        &["--recording-recovery-prompt", r#"{"action":"recover"}"#],
    );
    assert!(refusal.contains("recover requires a path"), "{refusal}");
    let refusal = cli_fail(
        &dir,
        &[
            "--recording-recovery-prompt",
            r#"{"action":"recover","path":"/no/such/recording.mp4"}"#,
        ],
    );
    assert!(
        refusal.contains("no recording at") && refusal.contains("recording.mp4"),
        "{refusal}"
    );
    // A path that holds something other than a recording is refused by name.
    let junk = dir.join("junk");
    fs::create_dir_all(&junk).unwrap();
    let refusal = cli_fail(
        &dir,
        &[
            "--recording-recovery-prompt",
            &json!({"action": "recover", "path": junk.to_str().unwrap()}).to_string(),
        ],
    );
    assert!(refusal.contains("no recording at"), "{refusal}");
    let refusal = cli_fail(
        &dir,
        &[
            "--recording-recovery-prompt",
            r#"{"action":"restore","path":"/no/such/recording.mp4"}"#,
        ],
    );
    assert!(refusal.contains("no recorded move"), "{refusal}");

    // An absent action is the list.
    let listed = cli(&dir, &["--recording-recovery-prompt", "{}"]);
    assert_eq!(listed["action"].as_str(), Some("list"), "{listed}");
    assert_eq!(listed["count"].as_u64(), Some(0), "{listed}");

    // The served surface refuses the same things.
    let server = Serve::start(&dir);
    let catalog = server.rpc("tools/list", json!({}));
    let schema = &catalog["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|tool| tool["name"] == "recording_recovery_prompt")
        .unwrap()["inputSchema"];
    assert_eq!(
        schema["properties"]["action"]["enum"],
        json!(["list", "recover", "keep_partial", "discard", "restore"])
    );
    assert_eq!(schema["additionalProperties"], false);
    let invalid = server.call("recording_recovery_prompt", json!({"bogus":1}));
    assert_eq!(invalid["isError"], true);
    assert!(invalid["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("unknown field \"bogus\""));
    let bad_action = server.call(
        "recording_recovery_prompt",
        json!({"input": {"action": "bogus"}}),
    );
    assert_eq!(bad_action["isError"].as_bool(), Some(true), "{bad_action}");
    assert!(
        bad_action["content"][0]["text"]
            .as_str()
            .is_some_and(|text| text.contains("action")),
        "{bad_action}"
    );
    let bad_field = server.call(
        "recording_recovery_prompt",
        json!({"input": {"action": "list", "bogus": 1}}),
    );
    assert_eq!(bad_field["isError"].as_bool(), Some(true), "{bad_field}");
    assert!(
        bad_field["content"][0]["text"]
            .as_str()
            .is_some_and(|text| text.contains("unknown field")),
        "{bad_field}"
    );
    let still_live = server.structured("recording_recovery_prompt", json!({"action":"list"}));
    assert_eq!(still_live, listed);
    let setting = server.structured(
        "settings_get",
        json!({"key":"recording.recovery_prompt_enabled"}),
    );
    assert_eq!(setting["value"], false);
    drop(server);
    assert_eq!(cli(&dir, &["--recording-recovery-prompt", "list"]), listed);
    let duplicate = cli_fail(
        &dir,
        &[
            "--recording-recovery-prompt",
            "list",
            r#"{"action":"discard"}"#,
        ],
    );
    assert!(duplicate.contains("disagree"), "{duplicate}");
    cli_fail(
        &dir,
        &["--settings-set", r#"recording_recovery_prompt={"path":5}"#],
    );

    // The operations declaration carries the control, and the canonical digest
    // covers it.
    let ops_source = include_str!("../design/widgets/widget.disc-library.operations.dzv3");
    let document: Value =
        serde_json::from_str(ops_source).expect("the operations declaration parses");
    let control = &document["controls"]["recording_recovery_prompt"];
    assert_eq!(
        control["label"].as_str(),
        Some("Crash recovery prompt"),
        "{control}"
    );
    assert_eq!(
        control["actions"],
        json!(["list", "recover", "keep_partial", "discard", "restore"]),
        "{control}"
    );
    assert_eq!(control["fields"], json!(["path:path"]), "{control}");
    let stored = document["content_digest"]
        .as_str()
        .expect("the declaration carries its digest");
    assert_eq!(
        canonical_digest(ops_source),
        stored,
        "the canonical digest does not cover the declaration"
    );
}

#[test]
fn mkv_recovery_rejects_unplayable_media_and_recovers_real_interrupted_mkv_via_cli_and_mcp() {
    use disc_library::media_pipeline::compute::ComputeTopology;
    use disc_library::media_pipeline::h264::RealH264Encoder;
    use disc_library::media_pipeline::mkv::{MkvTrackKind, MkvTrackSpec, MkvWriter};
    use disc_library::media_pipeline::profile::Colour;
    use disc_library::media_pipeline::types::MemoryPolicy;
    use disc_library::preview_media_io::{read_source_frame, FrameSelector};

    let dir = scratch("mkv-recovery-playability-e2e");
    let state_dir = dir.join("recording-recovery");
    fs::create_dir_all(&state_dir).unwrap();

    // 1. Unplayable MKV #1: valid EBML + unknown-size Segment + declared video track, zero clusters.
    let no_clusters = dir.join("empty_tracks.mkv");
    let mut empty_bytes = vec![0x1a, 0x45, 0xdf, 0xa3, 0x80, 0x18, 0x53, 0x80, 0x67, 0xff];
    empty_bytes.extend_from_slice(&[
        0x16, 0x54, 0xae, 0x6b, 0x8c, 0xae, 0x8a, 0x83, 0x81, 1, 0x86, 0x85, b'V', b'_', b'V',
        b'P', b'8',
    ]);
    fs::write(&no_clusters, &empty_bytes).unwrap();

    // 2. Unplayable MKV #2: valid EBML + unknown-size Segment + Tracks + Cluster with corrupt H.264 bytes.
    let corrupt_video = dir.join("corrupt_video.mkv");
    let mut corrupt_bytes = vec![0x1a, 0x45, 0xdf, 0xa3, 0x80, 0x18, 0x53, 0x80, 0x67, 0xff];
    // Tracks: TrackEntry (TrackNumber=1, TrackType=1 video, CodecID="V_MPEG4/ISO/AVC")
    corrupt_bytes.extend_from_slice(&[
        0x16, 0x54, 0xae, 0x6b, 0x99, 0xae, 0x97, 0xd7, 0x81, 0x01, 0x83, 0x81, 0x01, 0x86, 0x8f,
        b'V', b'_', b'M', b'P', b'E', b'G', b'4', b'/', b'I', b'S', b'O', b'/', b'A', b'V', b'C',
    ]);
    // Cluster with a SimpleBlock containing invalid/unplayable payload bytes.
    corrupt_bytes.extend_from_slice(&[
        0x1f, 0x43, 0xb6, 0x75, 0x8c, 0xe7, 0x81, 0x00, 0xa3, 0x87, 0x81, 0x00, 0x00, 0x80, 0xde,
        0xad, 0xbe,
    ]);
    fs::write(&corrupt_video, &corrupt_bytes).unwrap();

    // 3. Real playable interrupted MKV: real encoded H.264 frames written by MkvWriter and left
    //    unfinalized (unknown-size Segment, simulating abrupt process termination mid-recording).
    let real_mkv = dir.join("real_playable.mkv");
    {
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let (w, h, fps) = (64usize, 48usize, 30u32);
        let mut encoder = RealH264Encoder::new(w, h, fps, 600);
        let avcc = encoder.avcc_record().to_vec();
        let track = MkvTrackSpec {
            track_number: 1,
            codec_id: "V_MPEG4/ISO/AVC".to_owned(),
            codec_private: avcc,
            language: *b"eng",
            name: "Video".to_owned(),
            default_track: true,
            kind: MkvTrackKind::Video {
                width: w as u32,
                height: h as u32,
                default_duration_ns: 1_000_000_000 / u64::from(fps),
                colour: Colour::default(),
                bits_per_channel: 8,
            },
        };
        let mut writer = MkvWriter::create(&real_mkv, "", &[track]).unwrap();
        let y = vec![110u8; w * h];
        let u = vec![128u8; (w / 2) * (h / 2)];
        let v = vec![128u8; (w / 2) * (h / 2)];
        // Span > 2 s so the first cluster flushes to disk before abrupt drop without finish().
        for idx in 0..8u64 {
            let pts_ms = idx * 400;
            let (sample, _) =
                encoder.encode_yuv420p(&topology, &y, &u, &v, pts_ms * 1_000, idx == 0);
            writer
                .write_block(1, pts_ms, sample.keyframe, &sample.avcc_sample)
                .unwrap();
        }
        // Drop without finish() so the Segment size remains unknown on disk.
    }

    let journal_path = state_dir.join("journal.json");
    fs::write(
        &journal_path,
        json!({
            "entries": [
                {
                    "session": "cafe00000000000000000001",
                    "path": no_clusters.to_str().unwrap(),
                    "container": "mkv",
                    "started_unix_ms": 1_700_000_000_001u64
                },
                {
                    "session": "cafe00000000000000000002",
                    "path": corrupt_video.to_str().unwrap(),
                    "container": "mkv",
                    "started_unix_ms": 1_700_000_000_002u64
                },
                {
                    "session": "cafe00000000000000000003",
                    "path": real_mkv.to_str().unwrap(),
                    "container": "mkv",
                    "started_unix_ms": 1_700_000_000_003u64
                }
            ]
        })
        .to_string(),
    )
    .unwrap();

    // CLI recover on header-only MKV must NOT verify and must NOT clear the journal or mutate file.
    let cli_empty = cli(
        &dir,
        &[
            "--recording-recovery-prompt",
            "recover",
            &json!({"path": no_clusters}).to_string(),
        ],
    );
    assert_eq!(cli_empty["recovered"], false, "{cli_empty}");
    assert_eq!(cli_empty["verified"], false, "{cli_empty}");
    assert_eq!(cli_empty["journal_cleared"], false, "{cli_empty}");
    assert_eq!(cli_empty["state"], "partial", "{cli_empty}");
    assert_eq!(fs::read(&no_clusters).unwrap(), empty_bytes);
    assert_eq!(
        read_json(&journal_path)["entries"]
            .as_array()
            .unwrap()
            .len(),
        3
    );

    // MCP recover on corrupt-payload MKV must NOT verify and must NOT clear the journal or mutate file.
    let server = Serve::start(&dir);
    let mcp_corrupt = server.structured(
        "recording_recovery_prompt",
        json!({"action": "recover", "path": corrupt_video}),
    );
    assert_eq!(mcp_corrupt["recovered"], false, "{mcp_corrupt}");
    assert_eq!(mcp_corrupt["verified"], false, "{mcp_corrupt}");
    assert_eq!(mcp_corrupt["journal_cleared"], false, "{mcp_corrupt}");
    assert_eq!(mcp_corrupt["state"], "partial", "{mcp_corrupt}");
    assert_eq!(fs::read(&corrupt_video).unwrap(), corrupt_bytes);
    assert_eq!(
        read_json(&journal_path)["entries"]
            .as_array()
            .unwrap()
            .len(),
        3
    );

    // MCP recover on the real playable interrupted MKV succeeds, verifies real decode, and clears ONLY its journal entry.
    let mcp_real = server.structured(
        "recording_recovery_prompt",
        json!({"action": "recover", "path": real_mkv}),
    );
    assert_eq!(mcp_real["recovered"], true, "{mcp_real}");
    assert_eq!(mcp_real["verified"], true, "{mcp_real}");
    assert_eq!(mcp_real["journal_cleared"], true, "{mcp_real}");
    assert_eq!(mcp_real["state"], "finalized", "{mcp_real}");
    let remaining_entries = read_json(&journal_path)["entries"]
        .as_array()
        .unwrap()
        .clone();
    assert_eq!(
        remaining_entries.len(),
        2,
        "only the verified playable MKV entry may be cleared: {remaining_entries:?}"
    );
    assert!(
        remaining_entries
            .iter()
            .all(|e| e["path"].as_str() != real_mkv.to_str()),
        "verified playable MKV entry must be removed from journal"
    );
    drop(server);

    // Verify the recovered MKV actually decodes a real frame.
    let frame = read_source_frame(
        &real_mkv,
        &FrameSelector {
            frame: Some(0),
            ..Default::default()
        },
        0,
    )
    .expect("recovered MKV must decode frame 0");
    assert_eq!(frame.width, 64);
    assert_eq!(frame.height, 48);
    assert!(frame.media.frame_count >= 5);
}

#[test]
fn invalid_journal_shape_is_preserved_across_cli_mcp_and_new_recordings() {
    let dir = scratch("invalid-journal-shape-e2e");
    let state_dir = dir.join("recording-recovery");
    fs::create_dir_all(&state_dir).unwrap();
    let journal_path = state_dir.join("journal.json");

    let clip = dir.join("orphan.ts");
    let mut packets = vec![0u8; 376];
    packets[0] = 0x47;
    packets[188] = 0x47;
    fs::write(&clip, &packets).unwrap();

    // Test multiple valid-JSON but invalid-shape journal documents.
    for raw in [
        "{}",
        "[]",
        r#"{"entries":"corrupt"}"#,
        r#"{"entries":null}"#,
        r#"{"entries":[],"extra":1}"#,
    ] {
        fs::write(&journal_path, raw).unwrap();

        // CLI list reports a warning and preserves the invalid journal byte-for-byte.
        let cli_list = prompt_list(&dir);
        assert_eq!(cli_list["count"], 1, "{cli_list}");
        assert!(
            !cli_list["warnings"].as_array().unwrap().is_empty(),
            "CLI list must warn on invalid journal shape {raw}: {cli_list}"
        );
        assert_eq!(
            fs::read_to_string(&journal_path).unwrap(),
            raw,
            "CLI list must preserve invalid journal shape {raw}"
        );

        // MCP list also reports a warning and preserves the invalid journal byte-for-byte.
        let server = Serve::start(&dir);
        let mcp_list = server.structured("recording_recovery_prompt", json!({"action": "list"}));
        assert_eq!(mcp_list["count"], 1, "{mcp_list}");
        assert!(
            !mcp_list["warnings"].as_array().unwrap().is_empty(),
            "MCP list must warn on invalid journal shape {raw}: {mcp_list}"
        );
        drop(server);
        assert_eq!(
            fs::read_to_string(&journal_path).unwrap(),
            raw,
            "MCP list must preserve invalid journal shape {raw}"
        );
    }

    // Starting and completing a real recording must NOT silently overwrite an invalid-shape journal.
    let preserved_shape = r#"{"entries":"must-not-be-overwritten"}"#;
    fs::write(&journal_path, preserved_shape).unwrap();
    let source = generate_source(&dir, "source.mp4", 6);
    let output = dir.join("completed_with_invalid_journal.mp4");
    let run = process(&dir)
        .args([
            "--pipeline",
            source.to_str().unwrap(),
            output.to_str().unwrap(),
            "portable",
        ])
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "real recording must not be blocked by an invalid-shape journal: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert!(output.is_file(), "recording output must be created");
    assert_eq!(
        fs::read_to_string(&journal_path).unwrap(),
        preserved_shape,
        "starting and finishing a real recording must NOT silently overwrite an invalid-shape journal"
    );
    // Also exercise direct CLI keep_partial / discard rejection against invalid reviewed/moves shapes.
    let reviewed_path = state_dir.join("reviewed.json");
    fs::write(&reviewed_path, "{}").unwrap();
    let keep_err = cli_fail(
        &dir,
        &[
            "--recording-recovery-prompt",
            "keep_partial",
            &json!({"path": clip}).to_string(),
        ],
    );
    assert!(
        keep_err.contains("invalid state document shape"),
        "{keep_err}"
    );
    assert_eq!(fs::read_to_string(&reviewed_path).unwrap(), "{}");
    assert_eq!(fs::read_to_string(&journal_path).unwrap(), preserved_shape);

    let moves_path = state_dir.join("moves.json");
    fs::write(&moves_path, "[]").unwrap();
    let discard_err = cli_fail(
        &dir,
        &[
            "--recording-recovery-prompt",
            "discard",
            &json!({"path": clip}).to_string(),
        ],
    );
    assert!(
        discard_err.contains("invalid state document shape"),
        "{discard_err}"
    );
    assert_eq!(fs::read_to_string(&moves_path).unwrap(), "[]");
    assert_eq!(fs::read_to_string(&journal_path).unwrap(), preserved_shape);
    assert_eq!(fs::read(&clip).unwrap(), packets);
}

#[test]
fn audio_only_mkv_recovery_streams_real_multi_mb_pcm_and_aac_under_tight_budget_via_cli_and_mcp() {
    use disc_library::audio_track_splitter::mkv_audio;
    use disc_library::media_pipeline::aac_lc;
    use disc_library::media_pipeline::mkv::{MkvTrackKind, MkvTrackSpec, MkvWriter};

    let dir = scratch("audio-only-mkv-streaming-e2e");
    let state_dir = dir.join("recording-recovery");
    fs::create_dir_all(&state_dir).unwrap();

    // 1. Real multi-megabyte (> 2.5 MiB) unfinalized audio-only PCM MKV across multiple clusters.
    let pcm_mkv = dir.join("interrupted_pcm_audio.mkv");
    let sample_rate = 48_000u32;
    let channels = 2usize;
    let block_frames = 4_800usize;
    let block_count = 135usize; // 13.5 s => ~2.6 MiB
    let expected_pcm_frames = (block_frames * block_count) as u64;
    {
        let spec = MkvTrackSpec {
            track_number: 1,
            codec_id: "A_PCM/INT/LIT".to_owned(),
            codec_private: Vec::new(),
            language: *b"eng",
            name: "PCM Audio".to_owned(),
            default_track: true,
            kind: MkvTrackKind::Audio {
                sample_rate,
                channels: channels as u16,
            },
        };
        let mut writer = MkvWriter::create(&pcm_mkv, "", &[spec]).unwrap();
        let mut raw = vec![0u8; block_frames * channels * 2];
        for b in 0..block_count {
            for f in 0..block_frames {
                let t = (b * block_frames + f) as f64 / f64::from(sample_rate);
                let l = (15_000.0 * (2.0 * std::f64::consts::PI * 330.0 * t).sin()) as i16;
                let r = (11_000.0 * (2.0 * std::f64::consts::PI * 495.0 * t).sin()) as i16;
                let off = f * 4;
                raw[off..off + 2].copy_from_slice(&l.to_le_bytes());
                raw[off + 2..off + 4].copy_from_slice(&r.to_le_bytes());
            }
            writer.write_block(1, (b as u64) * 100, true, &raw).unwrap();
        }
    }
    assert!(fs::metadata(&pcm_mkv).unwrap().len() > 2 * 1024 * 1024);

    // 2. Real unfinalized audio-only AAC-LC MKV across multiple clusters.
    let aac_mkv = dir.join("interrupted_aac_audio.mkv");
    let aac_packets = 140usize;
    {
        let spec = MkvTrackSpec {
            track_number: 1,
            codec_id: "A_AAC".to_owned(),
            codec_private: vec![0x11, 0x90],
            language: *b"eng",
            name: "AAC Audio".to_owned(),
            default_track: true,
            kind: MkvTrackKind::Audio {
                sample_rate: 48_000,
                channels: 2,
            },
        };
        let mut writer = MkvWriter::create(&aac_mkv, "", &[spec]).unwrap();
        let mut history = vec![[0.0f64; 1024]; 2];
        let mut pcm_frame = vec![0i16; 1024 * 2];
        for p in 0..aac_packets {
            for n in 0..1024 {
                let t = (p * 1024 + n) as f64 / 48_000.0;
                let s = (9_000.0 * (2.0 * std::f64::consts::PI * 440.0 * t).sin()) as i16;
                pcm_frame[n * 2] = s;
                pcm_frame[n * 2 + 1] = s;
            }
            let pkt = aac_lc::encode_aac_lc_frame(&pcm_frame, &mut history, 2, 48_000, 128);
            let pts_ms = ((p as u64) * 1024 * 1_000) / 48_000;
            writer.write_block(1, pts_ms, true, &pkt).unwrap();
        }
    }

    // 3. Corrupt audio-only MKV: valid EBML + unknown-size Segment + A_AAC track + invalid payload.
    let corrupt_audio = dir.join("corrupt_audio_only.mkv");
    {
        let spec = MkvTrackSpec {
            track_number: 1,
            codec_id: "A_AAC".to_owned(),
            codec_private: vec![0x11, 0x90],
            language: *b"eng",
            name: "Corrupt Audio".to_owned(),
            default_track: true,
            kind: MkvTrackKind::Audio {
                sample_rate: 48_000,
                channels: 2,
            },
        };
        let mut writer = MkvWriter::create(&corrupt_audio, "", &[spec]).unwrap();
        writer
            .write_block(1, 0, true, &[0xde, 0xad, 0xbe, 0xef])
            .unwrap();
        writer
            .write_block(1, 3_000, true, &[0xca, 0xfe, 0xba, 0xbe])
            .unwrap();
    }
    let corrupt_before = fs::read(&corrupt_audio).unwrap();

    let journal_path = state_dir.join("journal.json");
    fs::write(
        &journal_path,
        json!({
            "entries": [
                {
                    "session": "a0d100000000000000000001",
                    "path": pcm_mkv.to_str().unwrap(),
                    "container": "mkv",
                    "started_unix_ms": 1_700_000_001_001u64
                },
                {
                    "session": "a0d100000000000000000002",
                    "path": aac_mkv.to_str().unwrap(),
                    "container": "mkv",
                    "started_unix_ms": 1_700_000_001_002u64
                },
                {
                    "session": "a0d100000000000000000003",
                    "path": corrupt_audio.to_str().unwrap(),
                    "container": "mkv",
                    "started_unix_ms": 1_700_000_001_003u64
                }
            ]
        })
        .to_string(),
    )
    .unwrap();

    // Configure a persisted 512 KiB R16 Standard memory ceiling (smaller than the > 2.5 MiB PCM MKV)
    // through the served MCP memory_budget operation, then exercise both MCP and CLI recovery.
    let server = Serve::start(&dir);
    let configured = server.structured(
        "memory_budget",
        json!({"action": "configure", "mode": "standard", "ceiling_bytes": 524_288u64}),
    );
    assert_eq!(configured["mode"], "Standard", "{configured}");
    assert_eq!(configured["ceiling_system"], 524_288u64, "{configured}");

    // Corrupt audio-only MKV must be refused without mutating the file or clearing its journal entry.
    let cli_corrupt = cli(
        &dir,
        &[
            "--recording-recovery-prompt",
            "recover",
            &json!({"path": corrupt_audio}).to_string(),
        ],
    );
    assert_eq!(cli_corrupt["recovered"], false, "{cli_corrupt}");
    assert_eq!(cli_corrupt["verified"], false, "{cli_corrupt}");
    assert_eq!(cli_corrupt["journal_cleared"], false, "{cli_corrupt}");
    assert_eq!(fs::read(&corrupt_audio).unwrap(), corrupt_before);

    // > 2.5 MiB real audio-only PCM MKV must stream and recover via CLI under the 512 KiB budget.
    let cli_pcm = cli(
        &dir,
        &[
            "--recording-recovery-prompt",
            "recover",
            &json!({"path": pcm_mkv}).to_string(),
        ],
    );
    assert_eq!(cli_pcm["recovered"], true, "{cli_pcm}");
    assert_eq!(cli_pcm["verified"], true, "{cli_pcm}");
    assert_eq!(cli_pcm["journal_cleared"], true, "{cli_pcm}");
    assert_eq!(cli_pcm["state"], "finalized", "{cli_pcm}");
    assert_eq!(cli_pcm["video_track"], false, "{cli_pcm}");
    assert_eq!(cli_pcm["audio_tracks"], 1, "{cli_pcm}");
    let cli_pcm_samples = cli_pcm["tracks"][0]["samples"].as_u64().unwrap_or(0);
    assert!(
        cli_pcm_samples >= 100 * (block_frames as u64) && cli_pcm_samples <= expected_pcm_frames,
        "{cli_pcm}"
    );

    // Real audio-only AAC-LC MKV must stream and recover via MCP under the same 512 KiB budget.
    let mcp_aac = server.structured(
        "recording_recovery_prompt",
        json!({"action": "recover", "path": aac_mkv}),
    );
    assert_eq!(mcp_aac["recovered"], true, "{mcp_aac}");
    assert_eq!(mcp_aac["verified"], true, "{mcp_aac}");
    assert_eq!(mcp_aac["journal_cleared"], true, "{mcp_aac}");
    assert_eq!(mcp_aac["state"], "finalized", "{mcp_aac}");
    assert_eq!(mcp_aac["audio_tracks"], 1, "{mcp_aac}");
    let mcp_aac_samples = mcp_aac["tracks"][0]["samples"].as_u64().unwrap_or(0);
    assert!(
        mcp_aac_samples >= 80 * 1024 && mcp_aac_samples <= (aac_packets as u64) * 1024,
        "{mcp_aac}"
    );
    drop(server);

    // Only the unplayable corrupt entry remains in the journal.
    let remaining = read_json(&journal_path)["entries"]
        .as_array()
        .unwrap()
        .clone();
    assert_eq!(remaining.len(), 1, "{remaining:?}");
    assert_eq!(remaining[0]["path"].as_str(), corrupt_audio.to_str());

    // Independently decode both recovered audio-only MKV files to confirm real playable media.
    let pcm_decoded = mkv_audio::read_mkv_audio(&fs::read(&pcm_mkv).unwrap())
        .expect("recovered PCM MKV must decode cleanly");
    assert_eq!(pcm_decoded.track.sample_rate, sample_rate);
    assert_eq!(pcm_decoded.track.channels, channels);
    assert_eq!(pcm_decoded.track.frames() as u64, cli_pcm_samples);

    let aac_decoded = mkv_audio::read_mkv_audio(&fs::read(&aac_mkv).unwrap())
        .expect("recovered AAC MKV must decode cleanly");
    assert_eq!(aac_decoded.track.sample_rate, 48_000);
    assert_eq!(aac_decoded.track.channels, 2);
    assert_eq!(aac_decoded.track.frames() as u64, mcp_aac_samples);
}

#[test]
fn flv_recovery_rejects_undecodable_media_and_recovers_real_interrupted_flv_via_cli_and_mcp() {
    use disc_library::media_pipeline::aac_lc;
    use disc_library::media_pipeline::compute::ComputeTopology;
    use disc_library::media_pipeline::h264::RealH264Encoder;
    use disc_library::media_pipeline::types::MemoryPolicy;
    use disc_library::preview_media_io::{read_source_frame, FrameSelector};

    let dir = scratch("flv-recovery-playability-e2e");
    let state_dir = dir.join("recording-recovery");
    fs::create_dir_all(&state_dir).unwrap();

    let push_tag = |buf: &mut Vec<u8>, kind: u8, timestamp: u32, payload: &[u8]| {
        let [ext, high, mid, low] = timestamp.to_be_bytes();
        let size = payload.len() as u32;
        buf.extend_from_slice(&[
            kind,
            ((size >> 16) & 0xff) as u8,
            ((size >> 8) & 0xff) as u8,
            (size & 0xff) as u8,
            high,
            mid,
            low,
            ext,
            0,
            0,
            0,
        ]);
        buf.extend_from_slice(payload);
        buf.extend_from_slice(&(11 + size).to_be_bytes());
    };
    let metadata_zero = b"\x02\0\nonMetaData\x08\0\0\0\x01\0\x08duration\0\0\0\0\0\0\0\0\0";

    // 1. Undecodable FLV #1 (exact 86-byte audit repro): onMetaData duration=0 + timestamped AVC
    //    sample with no decoder configuration (avcC).
    let missing_cfg = dir.join("missing_avcc.flv");
    let mut missing_cfg_bytes = b"FLV\x01\x01\0\0\0\x09\0\0\0\0".to_vec();
    push_tag(&mut missing_cfg_bytes, 18, 0, metadata_zero);
    push_tag(
        &mut missing_cfg_bytes,
        9,
        0x01020304,
        &[0x17, 1, 0, 0, 0, 1],
    );
    fs::write(&missing_cfg, &missing_cfg_bytes).unwrap();

    // Build a real H.264 encoder for fixtures #2 and #3.
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let (w, h, fps) = (64usize, 48usize, 30u32);
    let mut encoder = RealH264Encoder::new(w, h, fps, 600);
    let avcc = encoder.avcc_record().to_vec();
    let mut seq_tag = vec![0x17, 0x00, 0x00, 0x00, 0x00];
    seq_tag.extend_from_slice(&avcc);

    // 2. Undecodable FLV #2: valid avcC sequence header + corrupt AVC slice payload.
    let corrupt_avc = dir.join("corrupt_avc.flv");
    let mut corrupt_avc_bytes = b"FLV\x01\x01\0\0\0\x09\0\0\0\0".to_vec();
    push_tag(&mut corrupt_avc_bytes, 18, 0, metadata_zero);
    push_tag(&mut corrupt_avc_bytes, 9, 0, &seq_tag);
    push_tag(
        &mut corrupt_avc_bytes,
        9,
        120,
        &[
            0x17, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x65, 0xde, 0xad, 0xbe,
        ],
    );
    fs::write(&corrupt_avc, &corrupt_avc_bytes).unwrap();

    // 3. Real playable interrupted FLV: real encoded H.264 video + real encoded AAC-LC audio with
    //    onMetaData duration=0.0 (simulating an abrupt stop before finish()).
    let real_flv = dir.join("real_playable.flv");
    let mut real_flv_bytes = b"FLV\x01\x05\0\0\0\x09\0\0\0\0".to_vec();
    push_tag(&mut real_flv_bytes, 18, 0, metadata_zero);
    push_tag(&mut real_flv_bytes, 9, 0, &seq_tag);
    // AAC-LC 48 kHz stereo sequence header
    push_tag(&mut real_flv_bytes, 8, 0, &[0xAF, 0x00, 0x11, 0x90]);
    let y = vec![110u8; w * h];
    let u = vec![128u8; (w / 2) * (h / 2)];
    let v = vec![128u8; (w / 2) * (h / 2)];
    for idx in 0..6u64 {
        let pts_ms = idx * 40;
        let (sample, _) = encoder.encode_yuv420p(&topology, &y, &u, &v, pts_ms * 1_000, idx == 0);
        let mut video_tag = Vec::with_capacity(5 + sample.avcc_sample.len());
        video_tag.push(if sample.keyframe { 0x17 } else { 0x27 });
        video_tag.extend_from_slice(&[0x01, 0x00, 0x00, 0x00]);
        video_tag.extend_from_slice(&sample.avcc_sample);
        push_tag(&mut real_flv_bytes, 9, pts_ms as u32, &video_tag);
    }
    let mut history = vec![[0.0f64; 1024]; 2];
    let mut pcm_frame = vec![0i16; 1024 * 2];
    for p in 0..8usize {
        for n in 0..1024 {
            let t = (p * 1024 + n) as f64 / 48_000.0;
            let s = (10_000.0 * (2.0 * std::f64::consts::PI * 440.0 * t).sin()) as i16;
            pcm_frame[n * 2] = s;
            pcm_frame[n * 2 + 1] = s;
        }
        let pkt = aac_lc::encode_aac_lc_frame(&pcm_frame, &mut history, 2, 48_000, 128);
        let pts_ms = ((p as u64) * 1024 * 1_000) / 48_000;
        let mut audio_tag = Vec::with_capacity(2 + pkt.len());
        audio_tag.extend_from_slice(&[0xAF, 0x01]);
        audio_tag.extend_from_slice(&pkt);
        push_tag(&mut real_flv_bytes, 8, pts_ms as u32, &audio_tag);
    }
    fs::write(&real_flv, &real_flv_bytes).unwrap();

    let journal_path = state_dir.join("journal.json");
    fs::write(
        &journal_path,
        json!({
            "entries": [
                {
                    "session": "f10000000000000000000001",
                    "path": missing_cfg.to_str().unwrap(),
                    "container": "flv",
                    "started_unix_ms": 1_700_000_002_001u64
                },
                {
                    "session": "f10000000000000000000002",
                    "path": corrupt_avc.to_str().unwrap(),
                    "container": "flv",
                    "started_unix_ms": 1_700_000_002_002u64
                },
                {
                    "session": "f10000000000000000000003",
                    "path": real_flv.to_str().unwrap(),
                    "container": "flv",
                    "started_unix_ms": 1_700_000_002_003u64
                }
            ]
        })
        .to_string(),
    )
    .unwrap();

    // CLI recover on the 86-byte missing-avcC FLV must NOT certify verified:true, must NOT mutate
    // the file, and must NOT clear its journal entry.
    let cli_missing = cli(
        &dir,
        &[
            "--recording-recovery-prompt",
            "recover",
            &json!({"path": missing_cfg}).to_string(),
        ],
    );
    assert_eq!(cli_missing["recovered"], false, "{cli_missing}");
    assert_eq!(cli_missing["verified"], false, "{cli_missing}");
    assert_eq!(cli_missing["journal_cleared"], false, "{cli_missing}");
    assert_eq!(cli_missing["state"], "partial", "{cli_missing}");
    assert_eq!(fs::read(&missing_cfg).unwrap(), missing_cfg_bytes);
    assert_eq!(
        read_json(&journal_path)["entries"]
            .as_array()
            .unwrap()
            .len(),
        3
    );

    // MCP recover on corrupt-payload FLV must NOT certify verified:true, must keep the file
    // unchanged, and must keep the MCP server healthy for subsequent calls.
    let server = Serve::start(&dir);
    let mcp_corrupt = server.structured(
        "recording_recovery_prompt",
        json!({"action": "recover", "path": corrupt_avc}),
    );
    assert_eq!(mcp_corrupt["recovered"], false, "{mcp_corrupt}");
    assert_eq!(mcp_corrupt["verified"], false, "{mcp_corrupt}");
    assert_eq!(mcp_corrupt["journal_cleared"], false, "{mcp_corrupt}");
    assert_eq!(mcp_corrupt["state"], "partial", "{mcp_corrupt}");
    assert_eq!(fs::read(&corrupt_avc).unwrap(), corrupt_avc_bytes);
    assert_eq!(
        read_json(&journal_path)["entries"]
            .as_array()
            .unwrap()
            .len(),
        3
    );

    // MCP recover on the real playable interrupted FLV succeeds, verifies real decode, and clears
    // ONLY its own journal entry.
    let mcp_real = server.structured(
        "recording_recovery_prompt",
        json!({"action": "recover", "path": real_flv}),
    );
    assert_eq!(mcp_real["recovered"], true, "{mcp_real}");
    assert_eq!(mcp_real["verified"], true, "{mcp_real}");
    assert_eq!(mcp_real["journal_cleared"], true, "{mcp_real}");
    assert_eq!(mcp_real["state"], "finalized", "{mcp_real}");
    assert!(
        mcp_real["duration_ms"].as_u64().unwrap_or(0) >= 200,
        "{mcp_real}"
    );
    assert_eq!(mcp_real["video_track"], true, "{mcp_real}");
    assert_eq!(mcp_real["audio_tracks"], 1, "{mcp_real}");
    let remaining_entries = read_json(&journal_path)["entries"]
        .as_array()
        .unwrap()
        .clone();
    assert_eq!(
        remaining_entries.len(),
        2,
        "only the verified playable FLV entry may be cleared: {remaining_entries:?}"
    );
    assert!(
        remaining_entries
            .iter()
            .all(|e| e["path"].as_str() != real_flv.to_str()),
        "verified playable FLV entry must be removed from journal"
    );
    drop(server);

    // Independently decode the recovered FLV through both preview_media_io and the product CPU
    // pipeline to prove genuine playability.
    let frame = read_source_frame(
        &real_flv,
        &FrameSelector {
            frame: Some(0),
            ..Default::default()
        },
        0,
    )
    .expect("recovered FLV must decode frame 0");
    assert_eq!(frame.width, 64);
    assert_eq!(frame.height, 48);
    assert_eq!(frame.media.frame_count, 6);

    let pipeline_out = dir.join("recovered_flv_transcode.mp4");
    let pipeline_run = process(&dir)
        .args([
            "--pipeline",
            real_flv.to_str().unwrap(),
            pipeline_out.to_str().unwrap(),
            "portable",
            "--cpu",
        ])
        .output()
        .unwrap();
    assert!(
        pipeline_run.status.success(),
        "recovered FLV must decode through product CPU pipeline: {}",
        String::from_utf8_lossy(&pipeline_run.stderr)
    );
    assert!(
        pipeline_out.is_file(),
        "CPU pipeline must emit output from recovered FLV"
    );

    // Artifact-free clean-state CLI recovery (no journal or closure artifacts in DISC_LIBRARY_DATA):
    // corrupt FLV must report verified:false, valid FLV must recover and report verified:true.
    let clean_dir = scratch("flv-recovery-strict-clean");
    let clean_corrupt = clean_dir.join("clean_missing_avcc.flv");
    fs::write(&clean_corrupt, &missing_cfg_bytes).unwrap();
    let clean_corrupt_resp = cli(
        &clean_dir,
        &[
            "--recording-recovery-prompt",
            "recover",
            &json!({"path": clean_corrupt}).to_string(),
        ],
    );
    assert_eq!(
        clean_corrupt_resp["recovered"], false,
        "{clean_corrupt_resp}"
    );
    assert_eq!(
        clean_corrupt_resp["verified"], false,
        "{clean_corrupt_resp}"
    );
    assert_eq!(
        clean_corrupt_resp["journal_cleared"], false,
        "{clean_corrupt_resp}"
    );
    assert_eq!(fs::read(&clean_corrupt).unwrap(), missing_cfg_bytes);

    let clean_valid = clean_dir.join("clean_real_playable.flv");
    fs::write(&clean_valid, &real_flv_bytes).unwrap();
    let clean_valid_resp = cli(
        &clean_dir,
        &[
            "--recording-recovery-prompt",
            "recover",
            &json!({"path": clean_valid}).to_string(),
        ],
    );
    assert_eq!(clean_valid_resp["recovered"], true, "{clean_valid_resp}");
    assert_eq!(clean_valid_resp["verified"], true, "{clean_valid_resp}");
    assert_eq!(
        clean_valid_resp["journal_cleared"], false,
        "{clean_valid_resp}"
    );
    assert_eq!(clean_valid_resp["state"], "finalized", "{clean_valid_resp}");
}
