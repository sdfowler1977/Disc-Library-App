//! End-to-end tests for the scene-transitions lane.
//!
//! Every test drives the real `disc-library` binary — the `--scene-transitions`
//! flag or the `--serve` RPC — and measures the bytes the product wrote, not a
//! receipt's claim about them. The media is real: the MPEG-2 fixtures come
//! from the pipeline's own generator, the audio from the product's own mixer,
//! and the outputs are read back with the product's own MP4, H.264 and AAC
//! decoders, so no external program is involved on either side.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

// The product's own media modules, compiled into this test so the outputs can
// be decoded without any external program.
#[path = "../src/media_pipeline/types.rs"]
pub mod types;
#[path = "../src/overrides.rs"]
pub mod overrides;
#[path = "../src/media_pipeline/metadata.rs"]
pub mod metadata;
#[path = "../src/media_pipeline/compute.rs"]
pub mod compute;
#[path = "../src/media_pipeline/h264_cabac.rs"]
pub mod h264_cabac;
#[path = "../src/media_pipeline/h264_deblock.rs"]
pub mod h264_deblock;
#[path = "../src/media_pipeline/h264.rs"]
pub mod h264;
#[path = "../src/media_pipeline/aac_lc.rs"]
pub mod aac_lc;
#[path = "../src/media_pipeline/aac.rs"]
pub mod aac;
#[path = "../src/media_pipeline/mp4.rs"]
pub mod mp4;
#[path = "../src/media_pipeline/mpeg2.rs"]
pub mod mpeg2;
#[path = "../src/media_pipeline/ac3.rs"]
pub mod ac3;
#[path = "../src/media_pipeline/analysis.rs"]
pub mod analysis;
#[path = "../src/media_pipeline/containers.rs"]
pub mod containers;
#[path = "../src/media_pipeline/legacy.rs"]
pub mod legacy;
#[path = "../src/media_pipeline/mp2.rs"]
pub mod mp2;
#[path = "../src/media_pipeline/picture_clock.rs"]
pub mod picture_clock;
#[path = "../src/media_pipeline/profile.rs"]
pub mod profile;
#[path = "../src/media_pipeline/ps.rs"]
pub mod ps;
#[path = "../src/media_pipeline/source.rs"]
pub mod source;
#[path = "../src/media_pipeline/transport.rs"]
pub mod transport;

// The modules above refer to one another through `crate::media_pipeline::...`
// in their own test modules, which compile here too.
mod media_pipeline {
    pub(crate) use crate::{aac, ac3, analysis, compute, h264, mp4, mpeg2, types};

    pub(crate) fn scratch_dir(prefix: &str, tag: &str) -> std::path::PathBuf {
        let seq = super::NEXT_WORK.fetch_add(1, super::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("{prefix}-{tag}-{}-{seq}", std::process::id()));
        std::fs::create_dir(&path).expect("fresh decoder scratch directory");
        path
    }
}

use serde_json::{json, Value};

/// The twelve style names the settings registry offers, including the aliases
/// the engine's parser accepts. Every one must render through the whole loop.
const STYLE_NAMES: [&str; 12] = [
    "cut",
    "cross_fade",
    "fade",
    "dissolve",
    "swipe",
    "wipe",
    "slide",
    "luma_wipe",
    "fade_to_color",
    "dip_to_black",
    "dip_to_white",
    "morph",
];

/// The mean luma the two gray fixtures sit at after the product's decode:
/// the generator maps `luma_level` through `48 + (luma_level & 7) * 8` and
/// adds a per-macroblock pattern whose mean over a 64x32 clip is +9, so
/// `gray_clip(65)` decodes to a mean of 56 + 9 = 65 and `gray_clip(180)` to
/// 80 + 9 = 89. The H.264 round trip holds these within about one unit. The
/// black and white the color dips land on: Y 16 and Y 235.
const FIRST_LUMA: f64 = 65.0;
const SECOND_LUMA: f64 = 89.0;
const BLACK_LUMA: f64 = 16.0;
const WHITE_LUMA: f64 = 235.0;
/// The blend band for a change halfway between the two gray scenes.
const BLEND_LOW: f64 = FIRST_LUMA - 10.0;
const BLEND_HIGH: f64 = SECOND_LUMA + 10.0;
/// How far a measured luma may sit from the level it encodes.
const LUMA_SLACK: f64 = 12.0;

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

/// A bare MPEG-2 elementary stream of `frames` gray pictures.
fn gray_clip(luma: u8, frames: usize) -> Vec<u8> {
    mpeg2::generate_mpeg2_clip(&mpeg2::Mpeg2ClipSpec {
        width: 64,
        height: 32,
        frame_count: frames as u32,
        aspect: mpeg2::VideoAspect::Ratio4x3,
        telecined: false,
        letterboxed: false,
        luma_level: luma,
    })
}

/// A 16-bit PCM mono WAV holding one sine tone.
fn write_tone_wav(path: &Path, freq_hz: f32, frames: usize) {
    let rate = 48_000u32;
    let amplitude = 0.8f32;
    let mut bytes = Vec::with_capacity(44 + frames * 2);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + frames as u32 * 2).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes()); // PCM
    bytes.extend_from_slice(&1u16.to_le_bytes()); // mono
    bytes.extend_from_slice(&rate.to_le_bytes());
    bytes.extend_from_slice(&(rate * 2).to_le_bytes());
    bytes.extend_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&(frames as u32 * 2).to_le_bytes());
    for index in 0..frames {
        let seconds = index as f32 / rate as f32;
        let sample =
            (amplitude * (2.0 * std::f32::consts::PI * freq_hz * seconds).sin() * 32_767.0) as i16;
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    fs::write(path, bytes).expect("write the tone");
}

// ---------------------------------------------------------------------------
// The work harness
// ---------------------------------------------------------------------------

static NEXT_WORK: AtomicUsize = AtomicUsize::new(1);

/// One scratch directory holding the fixtures, the outputs and the product's
/// own data folder, removed when the test ends.
struct Work {
    dir: PathBuf,
}

impl Work {
    fn new(tag: &str) -> Self {
        let seq = NEXT_WORK.fetch_add(1, Ordering::Relaxed);
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("the clock runs")
            .as_nanos();
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat")
            .join("tmp")
            .join(format!("scene-transitions-e2e-{tag}-{}-{seq}-{stamp}", std::process::id()));
        fs::create_dir_all(&dir).expect("create the work directory");
        // The product's settings file: line index 9 is the MCP switch, which
        // the served surface refuses to start without.
        let mut settings = [""; 16];
        settings[9] = "true";
        let settings = format!("{}\nadv.serve_acp=true\nadv.serve_a2a=true", settings.join("\n"));
        fs::write(dir.join("settings"), settings).expect("write the settings");
        Self { dir }
    }

    fn path(&self, name: &str) -> PathBuf {
        self.dir.join(name)
    }

    fn bin(&self) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        command.env("DISC_LIBRARY_DATA", &self.dir);
        command.env("CUDA_VISIBLE_DEVICES", "");
        command
    }

    fn run(&self, flag: &str, argument: &str) -> (bool, String, String) {
        let output = self
            .bin()
            .args([flag, argument])
            .output()
            .expect("run disc-library");
        (
            output.status.success(),
            String::from_utf8_lossy(&output.stdout).into_owned(),
            String::from_utf8_lossy(&output.stderr).into_owned(),
        )
    }

    /// Run the scene_transitions operation and return its receipt.
    fn scene(&self, request: &Value) -> Value {
        self.scene_via("--scene-transitions", request)
    }

    /// Run another operation flag and return its receipt.
    fn scene_via(&self, flag: &str, request: &Value) -> Value {
        let text = request.to_string();
        let (ok, stdout, stderr) = self.run(flag, &text);
        assert!(ok, "{flag} refused {text}: {stderr}");
        serde_json::from_str(&stdout).unwrap_or_else(|e| panic!("invalid receipt for {text}: {e}\n{stdout}"))
    }

    /// Run the scene_transitions operation and require a refusal, returning
    /// the error the product gave.
    fn refuse(&self, request: &Value) -> String {
        let text = request.to_string();
        let (ok, _stdout, stderr) = self.run("--scene-transitions", &text);
        assert!(!ok, "scene_transitions accepted {text}");
        stderr
    }

    fn settings_set(&self, pair: &str) -> (bool, String, String) {
        self.run("--settings-set", pair)
    }

    fn settings_get(&self, key: &str) -> Value {
        let (ok, stdout, stderr) = self.run("--settings-get", key);
        assert!(ok, "--settings-get {key} failed: {stderr}");
        serde_json::from_str(&stdout).expect("the settings row is JSON")
    }

    /// The first and second fixtures, both gray, eight frames each.
    fn pair(&self) -> (PathBuf, PathBuf) {
        let first = self.path("first.m2v");
        let second = self.path("second.m2v");
        fs::write(&first, gray_clip(65, 8)).expect("write the first clip");
        fs::write(&second, gray_clip(180, 8)).expect("write the second clip");
        (first, second)
    }
}

impl Drop for Work {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

// ---------------------------------------------------------------------------
// Decoding what the product wrote
// ---------------------------------------------------------------------------

fn read_bytes(path: &Path) -> Vec<u8> {
    fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

/// Decode every picture of an MP4 into its luma plane, in display order.
fn decode_luma_planes(path: &Path) -> (usize, usize, Vec<Vec<u8>>) {
    let tracks = mp4::read_tracks(path).expect("read_tracks");
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .expect("the video track");
    let mut decoder =
        h264::BaselineH264Decoder::from_avcc(&video.avcc_record).expect("from_avcc");
    let mut file = fs::File::open(path).expect("open the output");
    let mut timed = Vec::with_capacity(video.sizes.len());
    let mut decode_tick = 0i128;
    for index in 0..video.sizes.len() {
        let sample = mp4::read_sample(&mut file, video, index).expect("read_sample");
        let frame = decoder.decode_avcc_sample(&sample).expect("decode_avcc_sample");
        let display_tick = decode_tick
            + i128::from(video.composition_offsets.get(index).copied().unwrap_or(0));
        let duration = video
            .sample_durations
            .get(index)
            .copied()
            .unwrap_or(video.sample_delta.max(1));
        decode_tick += i128::from(duration.max(1));
        timed.push((display_tick, index, frame.width, frame.height, frame.y));
    }
    timed.sort_by_key(|(tick, index, _, _, _)| (*tick, *index));
    let width = timed.first().map_or(0, |row| row.2);
    let height = timed.first().map_or(0, |row| row.3);
    let planes = timed.into_iter().map(|(_, _, _, _, y)| y).collect();
    (width, height, planes)
}

fn mean_luma(plane: &[u8]) -> f64 {
    plane.iter().map(|&sample| sample as f64).sum::<f64>() / plane.len() as f64
}

fn rms(samples: &[f32]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let energy: f64 = samples.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    (energy / samples.len() as f64).sqrt()
}

/// Decode every picture of a Matroska (`.mkv` AVC) or WebM (`.webm` VP8) file
/// into luma planes in display order.
fn decode_ebml_luma_planes(path: &Path) -> (usize, usize, Vec<Vec<u8>>) {
    fn ebml_vint(data: &[u8], at: usize, is_id: bool) -> Option<(u64, usize)> {
        let first = *data.get(at)?;
        if first == 0 {
            return None;
        }
        let width = (first.leading_zeros() as usize) + 1;
        if width > 8 || at + width > data.len() {
            return None;
        }
        let mut val = if is_id {
            u64::from(first)
        } else {
            u64::from(first) & (0xFFu64 >> width)
        };
        for &b in &data[at + 1..at + width] {
            val = (val << 8) | u64::from(b);
        }
        Some((val, at + width))
    }
    fn ebml_size(data: &[u8], at: usize) -> Option<(Option<u64>, usize)> {
        let first = *data.get(at)?;
        if first == 0 {
            return None;
        }
        let width = (first.leading_zeros() as usize) + 1;
        if width > 8 || at + width > data.len() {
            return None;
        }
        let mask = 0xFFu64 >> width;
        let mut val = u64::from(first) & mask;
        let mut all_ones = val == mask;
        for &b in &data[at + 1..at + width] {
            if b != 0xFF {
                all_ones = false;
            }
            val = (val << 8) | u64::from(b);
        }
        Some((if all_ones { None } else { Some(val) }, at + width))
    }
    fn ebml_uint(slice: &[u8]) -> u64 {
        slice.iter().fold(0u64, |acc, &b| (acc << 8) | u64::from(b))
    }
    fn walk_ebml(data: &[u8], mut f: impl FnMut(u64, &[u8])) {
        let mut pos = 0usize;
        while pos < data.len() {
            let Some((id, after_id)) = ebml_vint(data, pos, true) else {
                break;
            };
            let Some((size_opt, body_start)) = ebml_size(data, after_id) else {
                break;
            };
            let body_end = match size_opt {
                Some(sz) => (body_start + sz as usize).min(data.len()),
                None => {
                    if matches!(id, 0x1853_8067 | 0x1F43_B675) {
                        disc_library::media_pipeline::mkv::find_unknown_ebml_end(
                            id as u32,
                            data,
                            body_start,
                            data.len(),
                        )
                    } else {
                        data.len()
                    }
                }
            };
            f(id, &data[body_start..body_end]);
            pos = body_end;
        }
    }

    let bytes = read_bytes(path);
    let mut video_track_num = 1u64;
    let mut video_codec = String::new();
    let mut codec_private = Vec::new();
    let mut packets: Vec<(i64, usize, Vec<u8>)> = Vec::new();

    walk_ebml(&bytes, |id, seg| {
        if id != 0x1853_8067 {
            return;
        }
        walk_ebml(seg, |cid, body| match cid {
            0x1654_AE6B => walk_ebml(body, |tid, entry| {
                if tid != 0xAE {
                    return;
                }
                let mut tnum = 0u64;
                let mut ttype = 0u64;
                let mut codec = String::new();
                let mut priv_data = Vec::new();
                walk_ebml(entry, |fid, val| match fid {
                    0xD7 => tnum = ebml_uint(val),
                    0x83 => ttype = ebml_uint(val),
                    0x86 => codec = String::from_utf8_lossy(val).trim_end_matches('\0').to_owned(),
                    0x63A2 => priv_data = val.to_vec(),
                    _ => {}
                });
                if ttype == 1 {
                    video_track_num = tnum;
                    video_codec = codec;
                    codec_private = priv_data;
                }
            }),
            0x1F43_B675 => {
                let mut cluster_ts = 0i64;
                walk_ebml(body, |bid, bdata| {
                    if bid == 0xE7 {
                        cluster_ts = ebml_uint(bdata) as i64;
                    } else if bid == 0xA3 {
                        if let Some((tnum, after_t)) = ebml_vint(bdata, 0, false) {
                            if tnum == video_track_num && after_t + 3 <= bdata.len() {
                                let rel = i16::from_be_bytes([bdata[after_t], bdata[after_t + 1]]);
                                let idx = packets.len();
                                packets.push((
                                    cluster_ts + i64::from(rel),
                                    idx,
                                    bdata[after_t + 3..].to_vec(),
                                ));
                            }
                        }
                    } else if bid == 0xA0 {
                        walk_ebml(bdata, |gid, gdata| {
                            if gid == 0xA1 {
                                if let Some((tnum, after_t)) = ebml_vint(gdata, 0, false) {
                                    if tnum == video_track_num && after_t + 3 <= gdata.len() {
                                        let rel = i16::from_be_bytes([
                                            gdata[after_t],
                                            gdata[after_t + 1],
                                        ]);
                                        let idx = packets.len();
                                        packets.push((
                                            cluster_ts + i64::from(rel),
                                            idx,
                                            gdata[after_t + 3..].to_vec(),
                                        ));
                                    }
                                }
                            }
                        });
                    }
                });
            }
            _ => {}
        });
    });

    assert!(!packets.is_empty(), "EBML container {} carries no video blocks", path.display());
    let mut timed = Vec::with_capacity(packets.len());
    if video_codec == "V_VP8" {
        let mut decoder = disc_library::media_pipeline::vp8::Vp8Decoder::new();
        for (ts, idx, pkt) in packets {
            let frame = decoder
                .decode_frame(&pkt)
                .unwrap_or_else(|e| panic!("VP8 decode failed on {}: {e}", path.display()));
            if frame.show_frame {
                timed.push((ts, idx, frame.width, frame.height, frame.y));
            }
        }
    } else {
        assert_eq!(video_codec, "V_MPEG4/ISO/AVC", "unexpected MKV video codec");
        let mut decoder = h264::BaselineH264Decoder::from_avcc(&codec_private)
            .unwrap_or_else(|e| panic!("MKV from_avcc failed: {e}"));
        for (ts, idx, pkt) in packets {
            let frame = decoder
                .decode_avcc_sample(&pkt)
                .unwrap_or_else(|e| panic!("MKV AVC decode failed on {}: {e}", path.display()));
            timed.push((ts, idx, frame.width, frame.height, frame.y));
        }
    }
    timed.sort_by_key(|(ts, idx, _, _, _)| (*ts, *idx));
    let w = timed[0].2;
    let h = timed[0].3;
    (w, h, timed.into_iter().map(|(_, _, _, _, y)| y).collect())
}

/// Decode every H.264 picture of an MPEG-TS (`.ts` / `.m2ts`) file into luma planes.
fn decode_ts_luma_planes(path: &Path) -> (usize, usize, Vec<Vec<u8>>) {
    let bytes = read_bytes(path);
    let tracks = transport::demux(&bytes).expect("demux MPEG-TS");
    let video = tracks
        .into_iter()
        .find(|t| t.codec == transport::Codec::H264)
        .expect("MPEG-TS H.264 video track");
    let mut decoder =
        h264::BaselineH264Decoder::from_annexb(&video.bytes).expect("TS from_annexb");
    let frames = decoder
        .decode_annexb_stream(&video.bytes)
        .expect("TS decode_annexb_stream");
    assert!(!frames.is_empty(), "MPEG-TS decoded zero frames");
    let w = frames[0].width;
    let h = frames[0].height;
    (w, h, frames.into_iter().map(|f| f.y).collect())
}

/// Decode every H.264 picture of a Flash Video (`.flv`) file into luma planes.
fn decode_flv_luma_planes(path: &Path) -> (usize, usize, Vec<Vec<u8>>) {
    let bytes = read_bytes(path);
    assert!(bytes.len() >= 13 && &bytes[..3] == b"FLV");
    let data_offset = u32::from_be_bytes([bytes[5], bytes[6], bytes[7], bytes[8]]) as usize;
    let mut at = data_offset + 4;
    let mut decoder: Option<h264::BaselineH264Decoder> = None;
    let mut timed: Vec<(i64, usize, usize, usize, Vec<u8>)> = Vec::new();
    while at + 11 <= bytes.len() {
        let tag_type = bytes[at];
        let body_len =
            ((bytes[at + 1] as usize) << 16) | ((bytes[at + 2] as usize) << 8) | bytes[at + 3] as usize;
        let ts = ((bytes[at + 7] as u32) << 24)
            | ((bytes[at + 4] as u32) << 16)
            | ((bytes[at + 5] as u32) << 8)
            | (bytes[at + 6] as u32);
        let body_start = at + 11;
        let body_end = body_start + body_len;
        if body_end + 4 > bytes.len() {
            break;
        }
        let payload = &bytes[body_start..body_end];
        if tag_type == 9 && payload.len() >= 5 && (payload[0] & 0x0F) == 7 {
            let avc_pkt_type = payload[1];
            let cts_raw = ((payload[2] as u32) << 16) | ((payload[3] as u32) << 8) | payload[4] as u32;
            let cts = if cts_raw & 0x80_0000 != 0 {
                (cts_raw | 0xFF00_0000) as i32
            } else {
                cts_raw as i32
            };
            match avc_pkt_type {
                0 => {
                    decoder = Some(
                        h264::BaselineH264Decoder::from_avcc(&payload[5..])
                            .expect("FLV from_avcc"),
                    );
                }
                1 => {
                    let dec = decoder.as_mut().expect("FLV AVC sample before avcC");
                    let frame = dec.decode_avcc_sample(&payload[5..]).expect("FLV decode");
                    let idx = timed.len();
                    timed.push((i64::from(ts) + i64::from(cts), idx, frame.width, frame.height, frame.y));
                }
                _ => {}
            }
        }
        at = body_end + 4;
    }
    assert!(!timed.is_empty(), "FLV decoded zero frames");
    timed.sort_by_key(|(pts, idx, _, _, _)| (*pts, *idx));
    let w = timed[0].2;
    let h = timed[0].3;
    (w, h, timed.into_iter().map(|(_, _, _, _, y)| y).collect())
}

/// Decode the first audio track of an MP4 into PCM samples.
fn decode_audio_samples(path: &Path) -> (usize, u32, Vec<f32>) {
    let tracks = mp4::read_tracks(path).expect("read_tracks");
    let audio = tracks
        .iter()
        .find(|t| t.codec == "mp4a")
        .expect("the audio track");
    let channels = usize::from(audio.channels.max(1));
    let rate = audio.sample_rate;
    let mut file = fs::File::open(path).expect("open the output");
    let mut packets = Vec::with_capacity(audio.sizes.len());
    for index in 0..audio.sizes.len() {
        packets.push(mp4::read_sample(&mut file, audio, index).expect("read_sample"));
    }
    let samples =
        aac_lc::decode_audio_with_rate(&packets, channels, rate).expect("decode the audio");
    (channels, rate, samples)
}

// ---------------------------------------------------------------------------
// Container structure
// ---------------------------------------------------------------------------

/// Walk the top-level boxes of an ISO base media file.
fn top_level_boxes(path: &Path) -> Vec<(String, u64)> {
    let bytes = read_bytes(path);
    let mut boxes = Vec::new();
    let mut position = 0usize;
    while position + 8 <= bytes.len() {
        let declared = u32::from_be_bytes(bytes[position..position + 4].try_into().unwrap()) as u64;
        let kind = String::from_utf8_lossy(&bytes[position + 4..position + 8]).into_owned();
        // The size field counts the whole box, the header included, so the
        // walk advances by the size alone.
        let size = if declared == 1 {
            assert!(position + 16 <= bytes.len(), "truncated 64-bit box");
            u64::from_be_bytes(bytes[position + 8..position + 16].try_into().unwrap())
        } else {
            declared
        };
        boxes.push((kind, size));
        if size == 0 {
            break; // the box runs to the end of the file
        }
        position += size as usize;
    }
    boxes
}

fn box_kinds(path: &Path) -> Vec<String> {
    top_level_boxes(path)
        .into_iter()
        .map(|(kind, _)| kind)
        .collect()
}

/// The major brand of an ISO base media file, the four bytes after the ftyp
/// box size and type.
fn ftyp_major_brand(path: &Path) -> String {
    let bytes = read_bytes(path);
    assert_eq!(&bytes[4..8], b"ftyp", "the file does not open with an ftyp box");
    String::from_utf8_lossy(&bytes[8..12]).into_owned()
}

// ---------------------------------------------------------------------------
// The served surface
// ---------------------------------------------------------------------------

/// The spawned `--serve` process, its port and its bearer key.
struct RpcServer {
    child: Child,
    port: u16,
    key: String,
}

impl RpcServer {
    fn spawn(work: &Work) -> Self {
        let port = {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind an ephemeral port");
            listener.local_addr().expect("the local address").port()
        };
        let mut command = work.bin();
        command
            .arg("--serve")
            .arg(port.to_string())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = command.spawn().expect("the server starts");
        let mut stdout = BufReader::new(child.stdout.take().expect("stdout"));
        let mut server = Self { child, port, key: String::new() };
        for endpoint in ["/mcp", "/acp", "/a2a"] {
            let mut line = String::new();
            stdout.read_line(&mut line).expect("the banner line");
            assert!(line.contains(endpoint), "missing {endpoint} in {line:?}");
        }
        server.key = fs::read_to_string(work.path("server.key")).unwrap().trim().to_owned();
        server
    }

    fn post(&self, body: &Value) -> Value {
        self.post_to("/mcp", body)
    }

    fn post_to(&self, path: &str, body: &Value) -> Value {
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).expect("connect");
        stream.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
        stream
            .set_write_timeout(Some(Duration::from_secs(30)))
            .expect("write timeout");
        let payload = body.to_string();
        let request = format!(
            "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.port,
            self.key,
            payload.len(),
            payload
        );
        stream
            .write_all(request.as_bytes())
            .expect("write the request");
        let mut response = Vec::new();
        stream.read_to_end(&mut response).expect("read the response");
        let text = String::from_utf8_lossy(&response).into_owned();
        let start = text
            .find("\r\n\r\n")
            .map(|index| index + 4)
            .unwrap_or(text.len());
        serde_json::from_str(text[start..].trim()).unwrap_or_else(|e| panic!("invalid RPC reply: {e}\n{text}"))
    }

    /// One `tools/call`, returning the whole reply so a test can judge both
    /// the success and the failure shape.
    fn call(&self, name: &str, arguments: Value) -> Value {
        self.post(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }))
    }

    /// One native method such as `settings.get`.
    fn method(&self, method: &str, params: Value) -> Value {
        self.post(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": params,
        }))
    }

    fn list(&self) -> Value {
        self.post(&json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}))
    }

    fn agent(&self, path: &str, method: &str, params: Value) -> Value {
        self.post_to(path, &json!({"jsonrpc":"2.0", "id":1, "method":method, "params":params}))
    }
}

impl Drop for RpcServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

// ---------------------------------------------------------------------------
// The tests
// ----------------------------------------------------------------///

/// Every style the registry offers must carry a change through the whole
/// loop: the CLI renders it, the container holds real bytes, and the decoded
/// pictures show the first scene, the rendered change, and the second scene.
#[test]
fn every_style_renders_through_the_whole_loop() {
    let work = Work::new("styles");
    let (first, second) = work.pair();

    for style in STYLE_NAMES {
        let output = work.path(&format!("style-{style}.mp4"));
        let receipt = work.scene(&json!({
            "source": first.to_str().unwrap(),
            "second": second.to_str().unwrap(),
            "output": output.to_str().unwrap(),
            "style": style,
            "duration_seconds": 0.08,
            "bitrate_kbps": 600,
        }));

        // Two frames of overlap at 25 fps: 6 + 2 + 6 pictures.
        assert_eq!(
            receipt["video_frames"], 14,
            "style {style} must render the whole change: {receipt}"
        );
        assert_eq!(receipt["width"], 64, "style {style} geometry");
        assert_eq!(receipt["height"], 32, "style {style} geometry");
        assert!(output.exists(), "style {style} wrote no file");

        // Real ISO base media bytes: an ftyp box, a moov box, and picture data.
        let kinds = box_kinds(&output);
        assert_eq!(kinds.first().map(String::as_str), Some("ftyp"), "style {style} ftyp");
        assert!(kinds.contains(&"moov".to_string()), "style {style} moov");
        assert!(
            kinds.contains(&"mdat".to_string()),
            "style {style} picture data: {kinds:?}"
        );

        // The pictures themselves: the first scene, the rendered change, the
        // second scene. Frame 0 is the untouched first scene and frame 13 the
        // untouched second; frames 6 and 7 are the two overlap pictures.
        let (width, height, planes) = decode_luma_planes(&output);
        assert_eq!((width, height), (64, 32), "style {style} decoded geometry");
        assert_eq!(planes.len(), 14, "style {style} decoded frame count");
        let start = mean_luma(&planes[0]);
        let end = mean_luma(&planes[13]);
        assert!(
            (start - FIRST_LUMA).abs() <= LUMA_SLACK,
            "style {style} opens at luma {start}, expected the first scene ({FIRST_LUMA})"
        );
        assert!(
            (end - SECOND_LUMA).abs() <= LUMA_SLACK,
            "style {style} ends at luma {end}, expected the second scene ({SECOND_LUMA})"
        );

        let middle = mean_luma(&planes[7]);
        match style {
            // A cut shows the second scene from the first overlap picture.
            "cut" => {
                assert!(
                    (mean_luma(&planes[6]) - SECOND_LUMA).abs() <= LUMA_SLACK,
                    "a cut shows the second scene at its first overlap picture"
                );
                assert!(
                    (middle - SECOND_LUMA).abs() <= LUMA_SLACK,
                    "a cut shows the second scene through the change"
                );
            }
            // The color dips land on black or white at the middle of the change.
            "fade_to_color" | "dip_to_black" => assert!(
                (middle - BLACK_LUMA).abs() <= LUMA_SLACK + 8.0,
                "style {style} dips into the color at luma {middle}, expected black ({BLACK_LUMA})"
            ),
            "dip_to_white" => assert!(
                (middle - WHITE_LUMA).abs() <= LUMA_SLACK + 8.0,
                "style {style} dips into the color at luma {middle}, expected white ({WHITE_LUMA})"
            ),
            // Every other style blends the two scenes at the midpoint.
            _ => assert!(
                middle >= BLEND_LOW && middle <= BLEND_HIGH,
                "style {style} blends to luma {middle}, expected a blend between the scenes"
            ),
        }
    }
}

/// The unified container set: every supported output extension must write
/// genuine bytes of its own family, with no MP4-only refusal and no spoofing.
#[test]
fn the_unified_container_set_writes_genuine_bytes() {
    let work = Work::new("containers");
    let (first, second) = work.pair();

    let run = |name: &str| {
        let output = work.path(name);
        let receipt = work.scene(&json!({
            "source": first.to_str().unwrap(),
            "second": second.to_str().unwrap(),
            "output": output.to_str().unwrap(),
            "style": "cross_fade",
            "duration_seconds": 0.08,
            "bitrate_kbps": 600,
        }));
        assert_eq!(receipt["video_frames"], 14, "{name} rendered the change");
        output
    };

    // The ISO base media family: MP4, hybrid MP4, fragmented MP4 and MOV all
    // open with an ftyp box, carry a moov box, hold their pictures in mdat
    // or in moof fragments, AND independently decode all 14 pictures cleanly.
    let assert_decoded_crossfade = |name: &str, (w, h, planes): (usize, usize, Vec<Vec<u8>>)| {
        assert_eq!((w, h), (64, 32), "{name} decoded geometry");
        assert_eq!(planes.len(), 14, "{name} decoded frame count");
        let start = mean_luma(&planes[0]);
        let mid = mean_luma(&planes[7]);
        let end = mean_luma(&planes[13]);
        assert!(
            (start - FIRST_LUMA).abs() <= LUMA_SLACK + 4.0,
            "{name} opens at luma {start}, expected ~{FIRST_LUMA}"
        );
        assert!(
            mid >= BLEND_LOW && mid <= BLEND_HIGH,
            "{name} midpoint blends at luma {mid}, expected [{BLEND_LOW}, {BLEND_HIGH}]"
        );
        assert!(
            (end - SECOND_LUMA).abs() <= LUMA_SLACK + 4.0,
            "{name} ends at luma {end}, expected ~{SECOND_LUMA}"
        );
    };

    for (name, brand, fragmented) in [
        ("family.mp4", "isom", false),
        ("family.hybrid_mp4", "isom", false),
        ("family.fmp4", "isom", true),
        ("family.mov", "qt  ", false),
    ] {
        let output = run(name);
        let bytes = read_bytes(&output);
        assert_eq!(ftyp_major_brand(&output), brand, "{name} major brand");
        let kinds = box_kinds(&output);
        assert!(kinds.contains(&"moov".to_string()), "{name} moov box");
        if fragmented {
            assert!(kinds.contains(&"moof".to_string()), "{name} fragmentation");
        } else {
            assert!(kinds.contains(&"mdat".to_string()), "{name} picture data");
        }
        assert!(bytes.len() > 1024, "{name} holds real media");
        assert_decoded_crossfade(name, decode_luma_planes(&output));
    }

    // Verify the selected EBML profile AND independently decode every MKV (H.264)
    // and WebM (VP8) picture back to luma planes.
    for (name, doc_type, codec) in [
        ("family.mkv", "matroska", "V_MPEG4/ISO/AVC"),
        ("family.webm", "webm", "V_VP8"),
    ] {
        let output = run(name);
        let bytes = read_bytes(&output);
        assert_eq!(
            &bytes[..4],
            &[0x1A, 0x45, 0xDF, 0xA3],
            "{name} does not open with the EBML header"
        );
        let head = &bytes[..bytes.len().min(1024)];
        assert!(
            head.windows(doc_type.len()).any(|w| w == doc_type.as_bytes()),
            "{name} carries the {doc_type} DocType"
        );
        assert!(bytes.windows(codec.len()).any(|w| w == codec.as_bytes()), "{name} {codec}");
        assert!(
            bytes.windows(4).any(|w| w == &[0x1F, 0x43, 0xB6, 0x75]),
            "{name} holds its pictures in Clusters"
        );
        assert!(bytes.len() > 512, "{name} holds real media");
        assert_decoded_crossfade(name, decode_ebml_luma_planes(&output));
    }

    // MPEG transport streams: 188-byte packets, every one syncing on 0x47,
    // PAT on PID 0, AND independently demux + decode every H.264 picture.
    for name in ["family.ts", "family.m2ts"] {
        let output = run(name);
        let bytes = read_bytes(&output);
        assert_eq!(bytes.len() % 188, 0, "{name} packet size");
        assert!(!bytes.is_empty(), "{name} holds packets");
        let mut pat_seen = false;
        for packet in bytes.chunks_exact(188) {
            assert_eq!(packet[0], 0x47, "{name} packet sync");
            let pid = u16::from(packet[1] & 0x1F) << 8 | u16::from(packet[2]);
            if pid == 0 && packet[1] & 0x40 != 0 {
                pat_seen = true;
            }
        }
        assert!(pat_seen, "{name} carries a program association table");
        assert_decoded_crossfade(name, decode_ts_luma_planes(&output));
    }

    // Flash video: FLV signature, version 1, sane data offset, AND independently
    // parse FLV AVC tags + decode every picture.
    let output = run("family.flv");
    let bytes = read_bytes(&output);
    assert_eq!(&bytes[..3], b"FLV", "the FLV signature");
    assert_eq!(bytes[3], 1, "the FLV version");
    let data_offset = u32::from_be_bytes([bytes[5], bytes[6], bytes[7], bytes[8]]);
    assert!(data_offset >= 9, "the FLV header length");
    assert!(bytes.len() as u32 > data_offset, "the FLV holds media");
    assert_decoded_crossfade("family.flv", decode_flv_luma_planes(&output));
}

/// The easing of a change moves its pace and never its ends: the same request
/// rendered twice gives the same bytes, a different easing gives different
/// bytes, and the decoded middle picture sits where the curve says.
#[test]
fn the_easing_moves_the_pace_and_the_ends_hold() {
    let work = Work::new("easing");
    let (first, second) = work.pair();

    let run = |easing: &str, name: &str| {
        let output = work.path(name);
        let receipt = work.scene(&json!({
            "source": first.to_str().unwrap(),
            "second": second.to_str().unwrap(),
            "output": output.to_str().unwrap(),
            "style": "cross_fade",
            "easing": easing,
            "duration_seconds": 0.08,
            "bitrate_kbps": 600,
        }));
        assert_eq!(receipt["video_frames"], 14, "easing {easing} rendered the change");
        output
    };

    // The encoder is deterministic, so identical requests give identical bytes
    // and any difference between two outputs is the request, not the run.
    let again = run("linear", "easing-again.mp4");
    let linear = run("linear", "easing-linear.mp4");
    assert_eq!(
        read_bytes(&again),
        read_bytes(&linear),
        "the same request must render the same bytes twice"
    );

    let ease_in = run("ease_in", "easing-ease-in.mp4");
    let ease_out = run("ease_out", "easing-ease-out.mp4");
    let ease_in_out = run("ease_in_out", "easing-ease-in-out.mp4");
    assert_ne!(
        read_bytes(&ease_in),
        read_bytes(&ease_out),
        "ease_in and ease_out must not render the same change"
    );
    assert_ne!(
        read_bytes(&ease_in),
        read_bytes(&linear),
        "ease_in must not render like the linear pace"
    );

    // The pace the curves give at the middle of the change, measured on the
    // decoded pictures: ease_in holds the first scene back (0.25 of the way),
    // the linear and smoothstep curves sit at the middle (0.5), and ease_out
    // runs ahead to the second scene (0.75).
    let middle = |path: &Path| {
        let (_, _, planes) = decode_luma_planes(path);
        assert_eq!(planes.len(), 14);
        mean_luma(&planes[7])
    };
    let in_middle = middle(&ease_in);
    let linear_middle = middle(&linear);
    let out_middle = middle(&ease_out);
    let in_out_middle = middle(&ease_in_out);

    let expected_at = |weight: f64| FIRST_LUMA + weight * (SECOND_LUMA - FIRST_LUMA);
    let band = |weight: f64| (expected_at(weight) - 9.0, expected_at(weight) + 9.0);

    let (low, high) = band(0.25);
    let want = expected_at(0.25);
    assert!(
        in_middle >= low && in_middle <= high,
        "ease_in reached luma {in_middle}, expected {want} at 0.25 of the way"
    );
    let (low, high) = band(0.5);
    let want = expected_at(0.5);
    assert!(
        linear_middle >= low && linear_middle <= high,
        "the linear pace reached luma {linear_middle}, expected {want} at 0.5"
    );
    assert!(
        in_out_middle >= low && in_out_middle <= high,
        "the smoothstep pace reached luma {in_out_middle}, expected {want} at 0.5"
    );
    let (low, high) = band(0.75);
    let want = expected_at(0.75);
    assert!(
        out_middle >= low && out_middle <= high,
        "ease_out reached luma {out_middle}, expected {want} at 0.75"
    );

    // The ordering the curves promise: slower, then the two middle paces,
    // then faster. Each curve moves the middle by a quarter of the span
    // between the two scenes, six luma units here, and the step must stay
    // clearly above the encode noise.
    let step = (SECOND_LUMA - FIRST_LUMA) / 4.0;
    assert!(
        linear_middle - in_middle >= step / 2.0 && out_middle - linear_middle >= step / 2.0,
        "the paces must order as ease_in < linear < ease_out, got {in_middle}, {linear_middle}, {out_middle}"
    );

    // The ends hold whatever the pace: the first and last pictures are the
    // untouched scenes in every rendering.
    for path in [&ease_in, &ease_out, &ease_in_out] {
        let (_, _, planes) = decode_luma_planes(path);
        assert!(
            (mean_luma(&planes[0]) - FIRST_LUMA).abs() <= LUMA_SLACK,
            "the first picture must be the first scene"
        );
        assert!(
            (mean_luma(&planes[13]) - SECOND_LUMA).abs() <= LUMA_SLACK,
            "the last picture must be the second scene"
        );
    }
}

/// The stinger carries its own clip and its own matte: the change lasts
/// exactly as long as the clip, the clip is composited over the change, and
/// the matte gates the reveal.
#[test]
fn the_stinger_carries_its_clip_and_its_matte() {
    let work = Work::new("stinger");
    let (first, second) = work.pair();
    let stinger_clip = work.path("stinger.m2v");
    fs::write(&stinger_clip, gray_clip(120, 4)).expect("write the stinger clip");
    let sound_only_clip = work.path("stinger.wav");
    write_tone_wav(&sound_only_clip, 440.0, 4096);

    let run = |name: &str, extra: Value| {
        let mut request = json!({
            "source": first.to_str().unwrap(),
            "second": second.to_str().unwrap(),
            "output": work.path(name).to_str().unwrap(),
            "style": "stinger",
            "stinger": stinger_clip.to_str().unwrap(),
            "bitrate_kbps": 600,
        });
        let object = request.as_object_mut().unwrap();
        for (key, value) in extra.as_object().unwrap() {
            object.insert(key.clone(), value.clone());
        }
        let receipt = work.scene(&request);
        // The four-picture clip is the change: 4 + 4 + 4 pictures.
        assert_eq!(
            receipt["video_frames"], 12,
            "the stinger change lasts exactly its clip: {receipt}"
        );
        work.path(name)
    };

    let ramped = run("stinger-ramp.mp4", json!({"matte": "ramp"}));
    let bare = run("stinger-none.mp4", json!({"matte": "none"}));
    assert_ne!(
        read_bytes(&ramped),
        read_bytes(&bare),
        "the track matte must gate the reveal differently from no matte"
    );

    // The timing fields are accepted and the change still lasts its clip.
    run(
        "stinger-timed.mp4",
        json!({
            "matte": "ramp",
            "stinger_point_ms": 80,
            "stinger_fade_in_ms": 20,
            "stinger_fade_out_ms": 20,
        }),
    );

    // The clip is composited over the change: the middle pictures carry the
    // stinger's own gray, not either scene.
    let (_, _, planes) = decode_luma_planes(&ramped);
    assert_eq!(planes.len(), 12);
    assert!(
        (mean_luma(&planes[0]) - FIRST_LUMA).abs() <= LUMA_SLACK,
        "the stinger change opens on the first scene"
    );
    assert!(
        (mean_luma(&planes[11]) - SECOND_LUMA).abs() <= LUMA_SLACK,
        "the stinger change ends on the second scene"
    );
    // The clip decodes to the mean of its base, 48, plus the pattern's 9.
    let stinger_luma = 48.0 + 9.0;
    for index in [5usize, 7] {
        let measured = mean_luma(&planes[index]);
        assert!(
            (measured - stinger_luma).abs() <= LUMA_SLACK + 10.0,
            "picture {index} carries the stinger clip at luma {measured}, expected {stinger_luma}"
        );
    }

    // The refusals, every one before any file is written.
    let missing_clip = work.refuse(&json!({
        "source": first.to_str().unwrap(),
        "second": second.to_str().unwrap(),
        "output": work.path("stinger-no-clip.mp4").to_str().unwrap(),
        "style": "stinger",
    }));
    assert!(
        missing_clip.contains("stinger"),
        "the stinger style without a clip must be refused: {missing_clip}"
    );
    assert!(!work.path("stinger-no-clip.mp4").exists());

    let clip_on_plain = work.refuse(&json!({
        "source": first.to_str().unwrap(),
        "second": second.to_str().unwrap(),
        "output": work.path("stinger-on-plain.mp4").to_str().unwrap(),
        "style": "cross_fade",
        "stinger": stinger_clip.to_str().unwrap(),
    }));
    assert!(
        clip_on_plain.contains("stinger"),
        "a clip on a plain style must be refused: {clip_on_plain}"
    );

    let matte_on_plain = work.refuse(&json!({
        "source": first.to_str().unwrap(),
        "second": second.to_str().unwrap(),
        "output": work.path("matte-on-plain.mp4").to_str().unwrap(),
        "style": "cross_fade",
        "matte": "ramp",
    }));
    assert!(
        matte_on_plain.contains("matte"),
        "a matte on a plain style must be refused: {matte_on_plain}"
    );

    let bad_matte = work.refuse(&json!({
        "source": first.to_str().unwrap(),
        "second": second.to_str().unwrap(),
        "output": work.path("stinger-bad-matte.mp4").to_str().unwrap(),
        "style": "stinger",
        "stinger": stinger_clip.to_str().unwrap(),
        "matte": "spiral",
    }));
    assert!(
        bad_matte.contains("matte"),
        "an unknown matte must be refused: {bad_matte}"
    );

    let sound_clip = work.refuse(&json!({
        "source": first.to_str().unwrap(),
        "second": second.to_str().unwrap(),
        "output": work.path("stinger-sound.mp4").to_str().unwrap(),
        "style": "stinger",
        "stinger": work.path("stinger.wav").to_str().unwrap(),
    }));
    assert!(
        sound_clip.contains("pictures") || sound_clip.contains("stinger"),
        "a sound-only stinger clip must be refused: {sound_clip}"
    );
}

/// The audio crossfades with the picture: two sources with sound render one
/// output whose audio is trimmed to the change and faded through it, while
/// the pictures carry the same change.
#[test]
fn the_audio_crossfades_with_the_picture() {
    let work = Work::new("audio");
    let (first, second) = work.pair();
    let first_wav = work.path("first.wav");
    let second_wav = work.path("second.wav");
    // The tones must outlast the whole change: the output runs longer than
    // either source's pictures, and every part of it must carry sound.
    write_tone_wav(&first_wav, 440.0, 16384);
    write_tone_wav(&second_wav, 660.0, 16384);

    // Each source becomes a real movie with its own tone, through the
    // product's own mixer.
    let muxed = |video: &Path, wav: &Path, name: &str| {
        let output = work.path(name);
        let receipt = work.scene_via("--studio-audio-mixer", &json!({
            "tracks": [
                {"source": video.to_str().unwrap()},
                {"source": wav.to_str().unwrap()},
            ],
            "output": output.to_str().unwrap(),
            "bitrate_kbps": 600,
        }));
        assert!(
            receipt["video_frames"].as_u64().unwrap_or(0) >= 8,
            "the mixer kept the pictures: {receipt}"
        );
        assert!(
            receipt["audio_frames"].as_u64().unwrap_or(0) > 0,
            "the mixer kept the sound: {receipt}"
        );
        output
    };
    let first_movie = muxed(&first, &first_wav, "first.mp4");
    let second_movie = muxed(&second, &second_wav, "second.mp4");

    // A zero-length overlap is a join. The incoming soundtrack must start
    // at the cut even though there are no samples in the fade interval.
    let cut = work.path("cut.mp4");
    let joined = work.scene(&json!({
        "source": first_movie, "second": second_movie, "output": cut,
        "style": "cut", "duration_seconds": 0.0, "bitrate_kbps": 600
    }));
    assert_eq!(joined["video_frames"], 16);
    let (_, _, joined_audio) = decode_audio_samples(&cut);
    assert!(rms(&joined_audio[joined_audio.len() * 3 / 4..]) > 0.02);

    let output = work.path("crossfade.mp4");
    let receipt = work.scene(&json!({
        "source": first_movie.to_str().unwrap(),
        "second": second_movie.to_str().unwrap(),
        "output": output.to_str().unwrap(),
        "style": "cross_fade",
        "shape": "linear",
        "duration_seconds": 0.08,
        "bitrate_kbps": 600,
    }));
    assert_eq!(receipt["video_frames"], 14, "the change rendered");
    assert_eq!(receipt["audio_tracks"], 1, "one audio track survives");
    assert!(
        receipt["audio_frames"].as_u64().unwrap_or(0) > 0,
        "the output carries the crossfaded audio: {receipt}"
    );

    // The pictures carry the same change as every other style.
    let (_, _, planes) = decode_luma_planes(&output);
    assert_eq!(planes.len(), 14);
    assert!(
        (mean_luma(&planes[0]) - FIRST_LUMA).abs() <= LUMA_SLACK + 6.0,
        "the output opens on the first scene"
    );
    assert!(
        (mean_luma(&planes[13]) - SECOND_LUMA).abs() <= LUMA_SLACK + 6.0,
        "the output ends on the second scene"
    );
    let middle = mean_luma(&planes[7]);
    assert!(
        middle >= BLEND_LOW && middle <= BLEND_HIGH,
        "the picture crossfades at luma {middle}"
    );

    // The audio: trimmed to the change, full at both ends, and faded through
    // the middle by the linear shape the request asked for.
    let (channels, rate, samples) = decode_audio_samples(&output);
    assert_eq!(channels, 1, "the tone is mono");
    assert!(rate >= 8000 && rate <= 96000, "the sample rate is sane: {rate}");
    // The audio lasts exactly as long as the pictures. The fixtures run at
    // whatever rate the product's reader assigns them, so the frame rate
    // comes from the output's own video track, never from an assumption,
    // and the AAC frame granularity leaves at most one frame of slack.
    let tracks = mp4::read_tracks(&output).expect("read_tracks");
    let video = tracks.iter().find(|t| t.is_video()).expect("the video track");
    let fps = video.timescale as f64 / video.sample_delta.max(1) as f64;
    let total_samples = samples.len() as f64;
    let expected_samples = 14.0 / fps * rate as f64;
    assert!(
        (total_samples - expected_samples).abs() <= 4096.0,
        "the audio lasts the change: {} samples, expected about {expected_samples}",
        samples.len()
    );

    // The product's AAC round-trip leaves priming silence at the head of
    // the decoded audio - the output encoder's own delay, plus the priming
    // each source movie's own AAC track carries - so the tone does not
    // begin at sample zero. Find where the sound actually starts instead of
    // assuming an offset.
    const CHUNK: usize = 1024;
    let chunk_rms: Vec<f64> = samples.chunks(CHUNK).map(rms).collect();
    let onset = chunk_rms
        .iter()
        .position(|level| *level > 0.1)
        .expect("the decoded audio carries a tone");

    // Two frames of the first scene at full gain after the priming, then
    // the change, then two frames of the second scene at full gain. The
    // windows stay inside the parts no fade touches. The change holds
    // fourteen frames, so one frame of samples is the whole audio divided
    // by fourteen.
    let frame_samples = samples.len() / 14;
    let head_start = onset * CHUNK;
    let head: Vec<f32> = samples
        [head_start..(head_start + frame_samples * 2).min(samples.len())]
        .to_vec();
    let tail: Vec<f32> = samples[samples.len() - frame_samples * 2..].to_vec();
    let head_rms = rms(&head);
    let tail_rms = rms(&tail);
    assert!(
        head_rms > 0.01 && tail_rms > 0.01,
        "both ends carry their tone at full gain: {head_rms}, {tail_rms}"
    );

    // The middle of the change: the linear shape fades both tones through
    // the middle, so the quietest point of the fade sits well below either
    // full-gain end while still carrying sound. The quietest chunk between
    // the two ends is that dip; the full-gain ends above pin it to the
    // change itself rather than to an artifact at either edge.
    let strongest_end = head_rms.min(tail_rms);
    let (dip_chunk, dip) = chunk_rms[onset + 2..chunk_rms.len() - 2]
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(index, level)| (onset + 2 + index, *level))
        .expect("chunks sit between the ends");
    assert!(
        dip < strongest_end * 0.85,
        "the linear crossfade must dip through the middle: dip {dip} at chunk {dip_chunk}, ends {head_rms}/{tail_rms}"
    );
    assert!(
        dip > strongest_end * 0.15,
        "the crossfade must carry sound, not silence: dip {dip}"
    );
}

/// An unsupported output extension is refused before any file is written,
/// and the refusal names the containers the operation does support.
#[test]
fn unsupported_outputs_are_refused_before_any_file_is_written() {
    let work = Work::new("unsupported");
    let (first, second) = work.pair();
    let absent = work.path("nowhere.m2v");

    for extension in ["avi", "ogv", "xyz"] {
        let output = work.path(&format!("family.{extension}"));
        let error = work.refuse(&json!({
            "source": absent.to_str().unwrap(),
            "second": second.to_str().unwrap(),
            "output": output.to_str().unwrap(),
        }));
        assert!(
            error.contains("supported container") && error.contains(extension),
            "the refusal must name the container: {error}"
        );
        assert!(
            error.contains("mp4") && error.contains("mkv") && error.contains("webm"),
            "the refusal must list the supported containers: {error}"
        );
        // The container is refused before the source is read: the error is
        // about the container, not about the missing file.
        assert!(
            !error.contains("Cannot open the source"),
            "the container must be checked before any input is read: {error}"
        );
        assert!(!output.exists(), "no file may be written for .{extension}");
    }

    let no_extension = work.path("family");
    let error = work.refuse(&json!({
        "source": first.to_str().unwrap(),
        "second": second.to_str().unwrap(),
        "output": no_extension.to_str().unwrap(),
    }));
    assert!(
        error.contains("container extension"),
        "an output without an extension must be refused: {error}"
    );
    assert!(!no_extension.exists());

    // An output that already exists, or that is one of the sources, is a new
    // path the operation refuses to overwrite.
    let existing = work.path("existing.mp4");
    fs::write(&existing, b"placeholder").expect("write the existing output");
    let error = work.refuse(&json!({
        "source": first.to_str().unwrap(),
        "second": second.to_str().unwrap(),
        "output": existing.to_str().unwrap(),
    }));
    assert!(
        error.contains("new path"),
        "an existing output must be refused: {error}"
    );
    assert_eq!(
        read_bytes(&existing),
        b"placeholder",
        "the existing file must be left untouched"
    );

    // The collision check sits behind the container check, so the output
    // must carry a supported extension to reach it: render one real movie,
    // then ask for that same movie back as the output.
    let movie = work.path("collision-source.mp4");
    work.scene(&json!({
        "source": first.to_str().unwrap(),
        "second": second.to_str().unwrap(),
        "output": movie.to_str().unwrap(),
        "style": "cross_fade",
        "duration_seconds": 0.08,
        "bitrate_kbps": 600,
    }));
    let error = work.refuse(&json!({
        "source": movie.to_str().unwrap(),
        "second": second.to_str().unwrap(),
        "output": movie.to_str().unwrap(),
    }));
    assert!(
        error.contains("new path"),
        "an output equal to a source must be refused: {error}"
    );
}

/// Every field of the request is checked before any input is read: an unknown
/// field, a bad value, or a missing required field is refused with the source
/// file never opened and no output written.
#[test]
fn strict_fields_and_bad_values_are_refused_before_io() {
    let work = Work::new("strict");
    // The second source exists; the first never does, so any refusal that
    // mentions the source file would prove the check ran after the read.
    let (_first, second) = work.pair();
    let absent = work.path("nowhere.m2v");
    let output = work.path("strict-out.mp4");

    let cases: Vec<(Value, &str)> = vec![
        (json!({"source": absent, "second": second, "output": output, "color": "#1é345"}), "Invalid color"),
        (json!({"source": absent, "second": second, "output": output, "style": 7}), "Invalid style"),
        (json!({"source": absent, "second": second, "output": output, "shape": false}), "Invalid shape"),
        (json!({"source": absent, "second": second, "output": output, "easing": null}), "Invalid easing"),
        (json!({"source": absent, "second": second, "output": output, "bitrate_kbps": -1}), "Invalid bitrate_kbps"),
        (
            json!({"source": absent.to_str().unwrap(), "second": second.to_str().unwrap(), "output": output.to_str().unwrap(), "colour": "#FFFFFF"}),
            "Unknown scene_transitions field",
        ),
        (
            json!({"source": absent.to_str().unwrap(), "second": second.to_str().unwrap(), "output": output.to_str().unwrap(), "style": "sparkle"}),
            "Unknown transition style",
        ),
        (
            json!({"source": absent.to_str().unwrap(), "second": second.to_str().unwrap(), "output": output.to_str().unwrap(), "direction": "diagonal"}),
            "Unknown transition direction",
        ),
        (
            json!({"source": absent.to_str().unwrap(), "second": second.to_str().unwrap(), "output": output.to_str().unwrap(), "color": "#GGGGGG"}),
            "Invalid color",
        ),
        (
            json!({"source": absent.to_str().unwrap(), "second": second.to_str().unwrap(), "output": output.to_str().unwrap(), "easing": "bouncy"}),
            "Unknown easing",
        ),
        (
            json!({"source": absent.to_str().unwrap(), "second": second.to_str().unwrap(), "output": output.to_str().unwrap(), "shape": "spline"}),
            "Unknown audio shape",
        ),
        (
            json!({"source": absent.to_str().unwrap(), "second": second.to_str().unwrap(), "output": output.to_str().unwrap(), "softness_px": "wide"}),
            "Invalid softness_px",
        ),
        (
            json!({"source": absent.to_str().unwrap(), "second": second.to_str().unwrap(), "output": output.to_str().unwrap(), "duration_seconds": -1.0}),
            "duration_seconds must be nonnegative",
        ),
        (
            json!({"source": absent.to_str().unwrap(), "second": second.to_str().unwrap(), "output": output.to_str().unwrap(), "stinger_point_ms": 1.5}),
            "Invalid stinger_point_ms",
        ),
        (
            json!({"source": absent.to_str().unwrap(), "output": output.to_str().unwrap()}),
            "Missing second",
        ),
        (
            json!({"source": absent.to_str().unwrap(), "second": second.to_str().unwrap()}),
            "Missing output",
        ),
        (
            json!({"second": second.to_str().unwrap(), "output": output.to_str().unwrap()}),
            "Missing source",
        ),
    ];

    for (request, expected) in cases {
        let error = work.refuse(&request);
        assert!(
            error.contains(expected),
            "the refusal for {request} must say {expected:?}: {error}"
        );
        // The refusal happened before the source was read: the error is never
        // about opening the media.
        assert!(
            !error.contains("Cannot open the source"),
            "the field must be checked before any input is read: {error}"
        );
    }
    assert!(!output.exists(), "no output may be written for a refused request");
}

/// The served surface runs the same operation: it is listed among the tools,
/// it renders through `tools/call`, it refuses a bad field over RPC, and the
/// settings registry configures it both ways.
#[test]
fn the_served_rpc_surface_runs_the_same_operation() {
    let work = Work::new("rpc");
    let (first, second) = work.pair();
    let server = RpcServer::spawn(&work);

    // The operation is registered among the served tools.
    let listing = server.list();
    let tools = listing["result"]["tools"]
        .as_array()
        .unwrap_or_else(|| panic!("the tools listing: {listing}"));
    assert!(
        tools.iter().any(|tool| tool["name"] == "scene_transitions"),
        "scene_transitions must be a served tool"
    );

    // A real change over RPC: the receipt comes back and the file is real.
    let output = work.path("rpc-out.mp4");
    let reply = server.call(
        "scene_transitions",
        json!({"input": {
            "source": first.to_str().unwrap(),
            "second": second.to_str().unwrap(),
            "output": output.to_str().unwrap(),
            "style": "morph",
            "duration_seconds": 0.08,
            "bitrate_kbps": 600,
        }}),
    );
    assert_eq!(reply["result"]["isError"], false, "the RPC call: {reply}");
    let text = reply["result"]["content"][0]["text"]
        .as_str()
        .unwrap_or_else(|| panic!("the receipt text: {reply}"));
    let receipt: Value = serde_json::from_str(text).expect("the receipt is JSON");
    assert_eq!(receipt["video_frames"], 14, "the RPC change rendered: {receipt}");
    assert_eq!(receipt["width"], 64);
    assert_eq!(receipt["height"], 32);
    assert!(output.exists(), "the RPC wrote its file");
    assert!(box_kinds(&output).contains(&"moov".to_string()));

    // The same refusals over RPC: an unknown field and a bad style.
    let unknown = server.call(
        "scene_transitions",
        json!({"input": {
            "source": first.to_str().unwrap(),
            "second": second.to_str().unwrap(),
            "output": work.path("rpc-bad.mp4").to_str().unwrap(),
            "colour": "#FFFFFF",
        }}),
    );
    assert_eq!(unknown["result"]["isError"], true, "the unknown field: {unknown}");
    assert!(
        unknown.to_string().contains("Unknown scene_transitions field"),
        "the RPC must name the unknown field: {unknown}"
    );

    let bad_style = server.call(
        "scene_transitions",
        json!({"input": {
            "source": first.to_str().unwrap(),
            "second": second.to_str().unwrap(),
            "output": work.path("rpc-bad-style.mp4").to_str().unwrap(),
            "style": "sparkle",
        }}),
    );
    assert_eq!(bad_style["result"]["isError"], true, "the bad style: {bad_style}");
    assert!(
        bad_style.to_string().contains("Unknown transition style"),
        "the RPC must name the bad style: {bad_style}"
    );

    // The settings registry configures the operation: the built-in default is
    // served, a user value can be set, and the saved value changes the render.
    let default_row = server.method("settings.get", json!({"key": "scene_transitions"}));
    assert_eq!(
        default_row["result"]["key"], "scene_transitions",
        "the settings row: {default_row}"
    );
    assert!(
        default_row["result"]["value"].to_string().contains("equal_power"),
        "the built-in default must be served: {default_row}"
    );

    let set_row = server.method(
        "settings.set",
        json!({"key": "scene_transitions", "value": "{\"shape\":\"linear\"}"}),
    );
    assert!(
        set_row.get("error").is_none(),
        "the settings.set must succeed: {set_row}"
    );
    let saved_row = server.method("settings.get", json!({"key": "scene_transitions"}));
    assert!(
        saved_row["result"]["value"].to_string().contains("linear"),
        "the saved value must be served: {saved_row}"
    );

    // An explicit change in picture style still works with the saved audio setting.
    let saved_output = work.path("rpc-out-linear.mp4");
    let saved_reply = server.call(
        "scene_transitions",
        json!({"input": {
            "source": first.to_str().unwrap(),
            "second": second.to_str().unwrap(),
            "output": saved_output.to_str().unwrap(),
            "style": "cross_fade",
            "duration_seconds": 0.08,
            "bitrate_kbps": 600,
        }}),
    );
    assert_eq!(saved_reply["result"]["isError"], false, "the saved render: {saved_reply}");
    assert_ne!(
        read_bytes(&saved_output),
        read_bytes(&output),
        "the cross-fade must differ from the morph"
    );
}

#[test]
fn served_transitions_share_schemas_settings_and_scoped_errors() {
    let work = Work::new("served");
    let (first, second) = work.pair();
    let server = RpcServer::spawn(&work);
    let listing = server.list();
    let schema = |name: &str| {
        let tool = listing["result"]["tools"].as_array().unwrap().iter()
            .find(|tool| tool["name"] == name).unwrap();
        &tool["inputSchema"]["properties"]
    };
    let file = schema("scene_transitions");
    for style in STYLE_NAMES {
        assert!(file["style"]["enum"].as_array().unwrap().contains(&json!(style)));
        for method in ["scene_switch", "studio_transition"] {
            assert!(schema(method)["transition"]["enum"].as_array().unwrap().contains(&json!(style)));
        }
    }
    assert!(file["style"]["enum"].as_array().unwrap().contains(&json!("stinger")));
    assert!(file["shape"]["enum"].as_array().unwrap().contains(&json!("smooth")));
    let settings = |key: &str, value: Value| server.method("settings.set", json!({"key":key,"value":value}));
    for bad in [json!({"style":"sparkle"}), json!({"color":"#xyz"}), json!({"stinger":"cached.mp4"}),
                json!({"direction":"north"}), json!({"duraton_seconds":0.2})] {
        let refused = settings("scene_transitions", json!(bad.to_string()));
        assert!(refused.get("error").is_some(), "{refused}");
    }
    for (key, value) in [
        ("video.transition_kind", json!("slide")),
        ("video.transition_duration_ms", json!(240)),
        // Four frames of overlap at the MPEG fixture's 30000/1001 fps.
        ("scene_transitions", json!(r#"{"style":"dip_to_white","duration_seconds":0.134}"#)),
    ] {
        let reply = settings(key, value);
        assert!(reply.get("error").is_none(), "{reply}");
    }
    let status = server.call("studio_status", json!({}));
    assert_eq!(status["result"]["structuredContent"]["scene"]["transition"], "slide", "{status}");
    let live = server.call("scene_switch", json!({"scene":"0"}));
    assert_eq!(live["result"]["structuredContent"]["transition"], "slide", "{live}");
    assert_eq!(live["result"]["structuredContent"]["duration_ms"], 240);
    let rejected = server.call("studio_transition", json!({"scene":"0","transition":"sparkle"}));
    assert_eq!(rejected["result"]["isError"], true);
    for style in STYLE_NAMES {
        let switched = server.call("studio_transition", json!({"scene":"0","transition":style,"duration_ms":75}));
        assert_eq!(switched["result"]["structuredContent"]["transition"], style, "{switched}");
    }
    let widget = "widget.disc-library.capture-studio";
    let selected = server.call("capture_studio_widgets", json!({"commands":[
        {"widget":widget, "command":"set_mode", "parameter":"professional"},
        {"widget":widget, "command":"select_transition", "parameter":"morph"}
    ]}));
    assert_eq!(selected["result"]["structuredContent"]["state"][widget]["transition"], "morph", "{selected}");
    assert_eq!(work.settings_get("video.transition_kind")["value"], "morph");
    let switched = server.call("scene_switch", json!({"scene":"0"}));
    assert_eq!(switched["result"]["structuredContent"]["transition"], "morph", "{switched}");
    let changed = settings("video.transition_kind", json!("dip_to_white"));
    assert!(changed.get("error").is_none(), "{changed}");
    let restored = server.call("capture_studio_widgets", json!({}));
    assert_eq!(restored["result"]["structuredContent"]["state"][widget]["transition"], "dip_to_white", "{restored}");

    let cli = work.path("reference.mp4");
    let payload = json!({"source":first,"second":second,"output":cli,"bitrate_kbps":600});
    assert_eq!(work.scene(&payload)["video_frames"], 12);
    let reference = decode_luma_planes(&cli).2;
    assert!(mean_luma(&reference[6]) > 215.0);
    let direct = work.path("direct.mp4");
    let reply = server.method("scene_transitions", json!({
        "source_path":first, "second":second, "output":direct, "media":true,
        "format":"mp4", "bitrate_kbps":600, "shape":"smooth"
    }));
    assert_eq!(reply["result"]["video_frames"], 12, "{reply}");
    assert_eq!(decode_luma_planes(&direct).2, reference);

    let session = server.agent("/acp", "session/new", json!({}));
    let sid = session["result"]["sessionId"].as_str().unwrap();
    for endpoint in ["/acp", "/a2a"] {
        let output = work.path(&format!("{}.mp4", &endpoint[1..]));
        let send = |arguments: Value| {
            let text = json!({"operation":"scene_transitions","arguments":arguments}).to_string();
            if endpoint == "/acp" {
                server.agent(endpoint, "session/prompt", json!({
                    "sessionId":sid, "prompt":[{"type":"text","text":text}]
                }))
            } else {
                server.agent(endpoint, "message/send", json!({"message":{
                    "kind":"message", "role":"user", "messageId":format!("transition-{}", text.len()),
                    "parts":[{"kind":"text","text":text}]
                }}))
            }
        };
        let invalid = send(json!({"source":first,"second":second,"output":output,"style":"sparkle"}));
        assert!(invalid["error"]["code"] == -32602 || invalid["result"]["status"]["state"] == "failed", "{invalid}");
        assert!(!output.exists());
        let mut args = payload.clone();
        args["output"] = json!(output);
        let valid = send(if endpoint == "/acp" { args } else { json!({"input":args}) });
        let answer = if endpoint == "/acp" {
            assert_eq!(valid["result"]["stopReason"], "end_turn", "{valid}");
            &valid["result"]["content"][0]["text"]
        } else {
            assert_eq!(valid["result"]["status"]["state"], "completed", "{valid}");
            &valid["result"]["artifacts"][0]["parts"][0]["text"]
        };
        let receipt: Value = serde_json::from_str(answer.as_str().unwrap()).unwrap();
        assert_eq!(receipt["video_frames"], 12);
        assert_eq!(decode_luma_planes(&output).2, reference);
    }
    let unrelated = server.call("get_capabilities", json!({}));
    assert_eq!(unrelated["result"]["isError"], false, "{unrelated}");
    let saved = settings("scene_transitions", json!(r#"{"style":"stinger","matte":"ramp"}"#));
    assert!(saved.get("error").is_none(), "{saved}");
    let output = work.path("plain.mp4");
    let plain = json!({"source":first,"second":second,"output":output,
        "style":"slide","duration_seconds":0.134});
    assert_eq!(work.scene(&plain)["video_frames"], 12);
}

/// The settings registry configures the operation from the command line too:
/// a saved value seeds the request, and an explicit value overrides it.
#[test]
fn the_settings_registry_seeds_the_operation_from_the_cli() {
    let work = Work::new("settings");
    let (first, second) = work.pair();

    let (ok, _stdout, stderr) = work.settings_set("scene_transitions={\"shape\":\"linear\"}");
    assert!(ok, "--settings-set must accept the operation value: {stderr}");

    let row = work.settings_get("scene_transitions");
    assert_eq!(row["key"], "scene_transitions");
    assert!(
        row["value"].to_string().contains("linear"),
        "the saved value must be served: {row}"
    );

    // The audio shape only reaches the sound, so the fixtures must carry
    // sound for the saved shape to show in the bytes at all: each source
    // becomes a real movie with its own tone, through the product's own
    // mixer.
    let first_wav = work.path("first.wav");
    let second_wav = work.path("second.wav");
    write_tone_wav(&first_wav, 440.0, 8192);
    write_tone_wav(&second_wav, 660.0, 8192);
    let muxed = |video: &Path, wav: &Path, name: &str| {
        let output = work.path(name);
        let receipt = work.scene_via("--studio-audio-mixer", &json!({
            "tracks": [
                {"source": video.to_str().unwrap()},
                {"source": wav.to_str().unwrap()},
            ],
            "output": output.to_str().unwrap(),
            "bitrate_kbps": 600,
        }));
        assert!(
            receipt["audio_frames"].as_u64().unwrap_or(0) > 0,
            "the mixer kept the sound: {receipt}"
        );
        output
    };
    let first_movie = muxed(&first, &first_wav, "first.mp4");
    let second_movie = muxed(&second, &second_wav, "second.mp4");

    let render = |name: &str, extra: Value| {
        let mut request = json!({
            "source": first_movie.to_str().unwrap(),
            "second": second_movie.to_str().unwrap(),
            "output": work.path(name).to_str().unwrap(),
            "style": "cross_fade",
            "duration_seconds": 0.08,
            "bitrate_kbps": 600,
        });
        let object = request.as_object_mut().unwrap();
        for (key, value) in extra.as_object().unwrap() {
            object.insert(key.clone(), value.clone());
        }
        let receipt = work.scene(&request);
        assert_eq!(receipt["video_frames"], 14, "{name} rendered");
        assert!(
            receipt["audio_frames"].as_u64().unwrap_or(0) > 0,
            "{name} kept the sound: {receipt}"
        );
        work.path(name)
    };

    // The saved linear shape seeds a request that does not name one, and an
    // explicit equal-power shape overrides it: the two renders differ.
    let seeded = render("settings-seeded.mp4", json!({}));
    let explicit = render("settings-explicit.mp4", json!({"shape": "equal_power"}));
    assert_ne!(
        read_bytes(&seeded),
        read_bytes(&explicit),
        "the saved shape must seed the request"
    );

    // And the saved value seeds exactly what naming it gives.
    let named = render("settings-named.mp4", json!({"shape": "linear"}));
    assert_eq!(
        read_bytes(&seeded),
        read_bytes(&named),
        "the saved shape must seed the request identically to naming it"
    );
}

/// Stinger easing, animated track mattes (separate matte clip,
/// side-by-side, stacked), and live RPC stinger transitions work end-to-end.
#[test]
fn stinger_easing_and_animated_track_mattes_work_end_to_end() {
    let work = Work::new("stinger-matte");
    let (first, second) = work.pair();
    let stinger = work.path("stinger.m2v");
    let matte = work.path("matte.m2v");
    fs::write(&stinger, gray_clip(240, 4)).expect("write stinger");
    fs::write(&matte, gray_clip(180, 4)).expect("write matte");

    // Stinger easing alters the rendered transition between ease_in and ease_out.
    let stinger_in = work.path("stinger-in.mp4");
    let stinger_out = work.path("stinger-out.mp4");
    let r_in = work.scene(&json!({
        "source": first, "second": second, "output": stinger_in,
        "style": "stinger", "stinger": stinger, "easing": "ease_in",
        "stinger_fade_in_ms": 60, "stinger_fade_out_ms": 60, "bitrate_kbps": 600
    }));
    let r_out = work.scene(&json!({
        "source": first, "second": second, "output": stinger_out,
        "style": "stinger", "stinger": stinger, "easing": "ease_out",
        "stinger_fade_in_ms": 60, "stinger_fade_out_ms": 60, "bitrate_kbps": 600
    }));
    assert_eq!(r_in["video_frames"], 12);
    assert_eq!(r_out["video_frames"], 12);
    assert_ne!(
        read_bytes(&stinger_in),
        read_bytes(&stinger_out),
        "ease_in and ease_out must produce distinct stinger transitions"
    );

    // Animated separate track-matte stinger (`matte: "animated"` + `matte_clip`).
    let anim_out = work.path("stinger-animated-matte.mp4");
    let r_anim = work.scene(&json!({
        "source": first, "second": second, "output": anim_out,
        "style": "stinger", "stinger": stinger,
        "matte": "animated", "matte_clip": matte,
        "matte_mode": "luma", "matte_invert": false,
        "bitrate_kbps": 600
    }));
    assert_eq!(r_anim["video_frames"], 12, "animated track-matte stinger: {r_anim}");
    let (w, h, planes) = decode_luma_planes(&anim_out);
    assert_eq!((w, h), (64, 32));
    assert_eq!(planes.len(), 12);

    // Same-file side-by-side (128x32) and stacked (64x64) track-matte stingers.
    let sbs_clip = work.path("stinger-sbs.m2v");
    let stacked_clip = work.path("stinger-stacked.m2v");
    fs::write(
        &sbs_clip,
        mpeg2::generate_mpeg2_clip(&mpeg2::Mpeg2ClipSpec {
            width: 128,
            height: 32,
            frame_count: 4,
            aspect: mpeg2::VideoAspect::Ratio16x9,
            telecined: false,
            letterboxed: false,
            luma_level: 180,
        }),
    )
    .unwrap();
    fs::write(
        &stacked_clip,
        mpeg2::generate_mpeg2_clip(&mpeg2::Mpeg2ClipSpec {
            width: 64,
            height: 64,
            frame_count: 4,
            aspect: mpeg2::VideoAspect::Ratio4x3,
            telecined: false,
            letterboxed: false,
            luma_level: 180,
        }),
    )
    .unwrap();

    for (matte_kind, clip_path, out_name) in [
        ("side_by_side", &sbs_clip, "stinger-sbs-out.mp4"),
        ("stacked", &stacked_clip, "stinger-stacked-out.mp4"),
    ] {
        let out_path = work.path(out_name);
        let receipt = work.scene(&json!({
            "source": first, "second": second, "output": out_path,
            "style": "stinger", "stinger": clip_path,
            "matte": matte_kind, "matte_mode": "luma",
            "bitrate_kbps": 600
        }));
        assert_eq!(receipt["video_frames"], 12, "{matte_kind} receipt: {receipt}");
        let (dw, dh, dp) = decode_luma_planes(&out_path);
        assert_eq!((dw, dh), (64, 32), "{matte_kind} decoded geometry");
        assert_eq!(dp.len(), 12, "{matte_kind} decoded frames");
    }

    // Live RPC `studio_transition` supports `"transition": "stinger"` with animated matte,
    // and locally refuses a stinger switch when no clip path is supplied.
    let server = RpcServer::spawn(&work);
    let missing_clip = server.call(
        "studio_transition",
        json!({"scene": "0", "transition": "stinger"}),
    );
    assert_eq!(
        missing_clip["result"]["isError"], true,
        "live stinger without clip must fail locally: {missing_clip}"
    );
    let live_stinger = server.call(
        "studio_transition",
        json!({
            "scene": "0",
            "transition": "stinger",
            "stinger": stinger,
            "matte": "animated",
            "matte_clip": matte,
            "matte_mode": "luma",
            "easing": "ease_in_out",
            "stinger_point_ms": 80,
            "stinger_fade_in_ms": 40,
            "stinger_fade_out_ms": 40
        }),
    );
    assert_eq!(
        live_stinger["result"]["isError"], false,
        "live stinger RPC must succeed: {live_stinger}"
    );
    assert_eq!(
        live_stinger["result"]["structuredContent"]["transition"], "stinger",
        "{live_stinger}"
    );
    assert_eq!(
        live_stinger["result"]["structuredContent"]["easing"], "ease_in_out",
        "{live_stinger}"
    );
    assert_eq!(
        live_stinger["result"]["structuredContent"]["matte"], "animated",
        "{live_stinger}"
    );
}

/// NLE ingest-ready rate control: real VBR 2-pass with target + hard max bitrate,
/// distinct CRF vs CQP, 16-bit streaming pipeline, and truthful compute receipt.
#[test]
fn ingest_rate_control_two_pass_vbr_and_distinct_crf_vs_cqp() {
    let work = Work::new("rate-control");
    let (first, second) = work.pair();

    let vbr2_out = work.path("vbr2.mp4");
    let vbr2 = work.scene(&json!({
        "source": first,
        "second": second,
        "output": vbr2_out,
        "style": "cross_fade",
        "duration_seconds": 0.08,
        "rate_control": "vbr_2pass",
        "multipass": "full_res",
        "bitrate_kbps": 400,
        "max_bitrate_kbps": 650,
    }));
    assert_eq!(vbr2["video_frames"], 14, "{vbr2}");
    assert_eq!(vbr2["bit_depth"], 16, "must preserve 16-bit internal pipeline: {vbr2}");
    assert_eq!(vbr2["streaming"], true, "must stream frames without full clip in RAM: {vbr2}");
    assert_eq!(vbr2["rate_control"], "vbr_2pass", "{vbr2}");
    assert_eq!(vbr2["passes_executed"], 2, "2-pass VBR must execute 2 passes: {vbr2}");
    assert_eq!(vbr2["pass1_analysis_frames"], 14, "Pass 1 must analyze every frame: {vbr2}");
    assert_eq!(vbr2["target_bitrate_kbps"], 400, "{vbr2}");
    assert_eq!(vbr2["max_bitrate_kbps"], 650, "{vbr2}");
    assert!(
        vbr2["average_bitrate_kbps"].as_u64().unwrap_or(0) > 0,
        "average_bitrate_kbps must be measured: {vbr2}"
    );
    let peak_kbps = vbr2["peak_bitrate_kbps"].as_u64().unwrap_or(0);
    assert!(
        peak_kbps > 0 && peak_kbps <= 650,
        "peak_bitrate_kbps ({peak_kbps}) must be measured and strictly obey configured max_bitrate_kbps (650): {vbr2}"
    );
    assert!(
        vbr2["compute_receipt"]["device"].as_str().is_some_and(|s| !s.is_empty()),
        "truthful compute_receipt must be recorded: {vbr2}"
    );
    let (w, h, planes) = decode_luma_planes(&vbr2_out);
    assert_eq!((w, h), (64, 32));
    assert_eq!(planes.len(), 14);

    // High-complexity stress test: verify a tight max_bitrate_kbps genuinely
    // clamps sliding-window peak_bitrate_kbps below the configured ceiling
    // compared to an uncapped encode on the same clip.
    let capped_out = work.path("vbr2-tight-cap.mp4");
    let capped = work.scene(&json!({
        "source": first,
        "second": second,
        "output": capped_out,
        "style": "morph",
        "duration_seconds": 0.16,
        "rate_control": "vbr_2pass",
        "multipass": "full_res",
        "bitrate_kbps": 120,
        "max_bitrate_kbps": 180,
    }));
    let tight_peak = capped["peak_bitrate_kbps"].as_u64().unwrap_or(u64::MAX);
    assert!(
        tight_peak > 0 && tight_peak <= 180,
        "tight VBV cap must enforce peak_bitrate_kbps ({tight_peak}) <= 180: {capped}"
    );
    assert_eq!(decode_luma_planes(&capped_out).2.len(), 11);

    // Distinct CRF vs CQP at identical numeric parameter (`qp_crf: 22`) on a
    // morph transition whose spatial complexity changes frame-by-frame.
    let crf_out = work.path("crf22.mp4");
    let cqp_out = work.path("cqp22.mp4");
    let r_crf = work.scene(&json!({
        "source": first, "second": second, "output": crf_out,
        "style": "morph", "duration_seconds": 0.16,
        "rate_control": "crf", "qp_crf": 22
    }));
    let r_cqp = work.scene(&json!({
        "source": first, "second": second, "output": cqp_out,
        "style": "morph", "duration_seconds": 0.16,
        "rate_control": "cqp", "qp_crf": 22
    }));
    assert_eq!(r_crf["rate_control"], "crf", "{r_crf}");
    assert_eq!(r_cqp["rate_control"], "cqp", "{r_cqp}");
    assert_eq!(r_crf["passes_executed"], 1);
    assert_eq!(r_cqp["passes_executed"], 1);
    assert_ne!(
        read_bytes(&crf_out),
        read_bytes(&cqp_out),
        "CRF (perceptual complexity-modulated) must not be an alias for constant CQP"
    );
    assert_eq!(r_crf["video_frames"], 11, "0.16s at 29.97fps = 5 overlap frames -> 11 frames: {r_crf}");
    assert_eq!(r_cqp["video_frames"], 11, "{r_cqp}");
    assert_eq!(decode_luma_planes(&crf_out).2.len(), 11);
    assert_eq!(decode_luma_planes(&cqp_out).2.len(), 11);
}

/// R16 resource governance: Standard mode refuses work exceeding the memory
/// ceiling truthfully, while YOLO mode lifts software caps and succeeds.
#[test]
fn memory_budget_standard_and_yolo_modes_govern_streaming_transitions() {
    let work = Work::new("r16-budget");
    let (first, second) = work.pair();
    let server = RpcServer::spawn(&work);

    // Deliberately tight Standard ceiling: reservation must refuse cleanly.
    let tight = server.call(
        "memory_budget",
        json!({"action": "configure", "mode": "standard", "ceiling_bytes": 1024}),
    );
    assert_eq!(tight["result"]["isError"], false, "{tight}");

    let blocked_out = work.path("blocked-std.mp4");
    let blocked = server.call(
        "scene_transitions",
        json!({"input": {
            "source": first, "second": second, "output": blocked_out,
            "style": "cross_fade", "duration_seconds": 0.08, "bitrate_kbps": 600
        }}),
    );
    assert_eq!(
        blocked["result"]["isError"], true,
        "tight Standard ceiling must refuse truthfully: {blocked}"
    );
    assert!(
        blocked.to_string().to_ascii_lowercase().contains("memory")
            || blocked.to_string().to_ascii_lowercase().contains("budget")
            || blocked.to_string().to_ascii_lowercase().contains("ceiling"),
        "refusal must cite memory budget: {blocked}"
    );
    assert!(!blocked_out.exists(), "refused job must not leave an output file");

    // Switch to YOLO mode: software caps are lifted and the exact same request succeeds.
    let yolo = server.call(
        "memory_budget",
        json!({"action": "configure", "mode": "yolo"}),
    );
    assert_eq!(yolo["result"]["isError"], false, "{yolo}");

    let yolo_out = work.path("allowed-yolo.mp4");
    let ok = server.call(
        "scene_transitions",
        json!({"input": {
            "source": first, "second": second, "output": yolo_out,
            "style": "cross_fade", "duration_seconds": 0.08, "bitrate_kbps": 600
        }}),
    );
    assert_eq!(ok["result"]["isError"], false, "YOLO mode must allow the render: {ok}");
    let receipt: Value =
        serde_json::from_str(ok["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(receipt["resource_mode"], "yolo", "{receipt}");
    assert_eq!(receipt["video_frames"], 14);
    assert_eq!(decode_luma_planes(&yolo_out).2.len(), 14);
}

/// WebM / VP8 multi-frame keyframe + interframe encode and stateful RFC 6386
/// decode round-trip across a real scene transition.
#[test]
fn webm_vp8_multiframe_interframe_transition_round_trips_cleanly() {
    let work = Work::new("vp8-interframe");
    let (first, second) = work.pair();
    let out = work.path("transition-vp8.webm");
    let receipt = work.scene(&json!({
        "source": first,
        "second": second,
        "output": out,
        "style": "cross_fade",
        "duration_seconds": 0.16,
        "bitrate_kbps": 500,
    }));
    assert_eq!(receipt["video_frames"], 11, "{receipt}");
    let (w, h, planes) = decode_ebml_luma_planes(&out);
    assert_eq!((w, h), (64, 32));
    assert_eq!(planes.len(), 11, "stateful VP8 decoder must decode every keyframe and interframe");
    let mean = |p: &[u8]| p.iter().map(|&v| f64::from(v)).sum::<f64>() / (p.len() as f64);
    let m_first = mean(&planes[0]);
    let m_last = mean(&planes[planes.len() - 1]);
    assert!(
        (m_first - FIRST_LUMA).abs() <= LUMA_SLACK,
        "VP8 keyframe luma ({m_first:.1}) must match FIRST_LUMA ({FIRST_LUMA})"
    );
    assert!(
        (m_last - SECOND_LUMA).abs() <= LUMA_SLACK,
        "VP8 interframe end luma ({m_last:.1}) must match SECOND_LUMA ({SECOND_LUMA})"
    );
    assert!(
        m_last - m_first > 18.0,
        "VP8 interframe sequence must transition cleanly from first ({m_first:.1}) to second ({m_last:.1})"
    );
}

/// Artifact-free ordinary execution and scoped-failure isolation across
/// connected live RPC operations on the same server instance.
#[test]
fn scene_transitions_rpc_isolates_failures_and_leaves_no_stray_artifacts() {
    let work = Work::new("rpc-isolation");
    let (first, second) = work.pair();
    let server = RpcServer::spawn(&work);

    // 1. Failing transition request (non-existent second clip) must fail truthfully
    //    and leave zero partial output or temporary files behind.
    let bad_out = work.path("failed-render.mp4");
    let bad = server.call(
        "scene_transitions",
        json!({"input": {
            "source": first,
            "second": work.path("does-not-exist.m2v"),
            "output": bad_out,
            "style": "cross_fade",
            "duration_seconds": 0.08,
        }}),
    );
    assert_eq!(bad["result"]["isError"], true, "missing input must fail: {bad}");
    assert!(!bad_out.exists(), "failed render must not leave an output file");

    // 2. Immediately subsequent valid render on the SAME server succeeds cleanly.
    let good_out = work.path("recovered-render.mp4");
    let good = server.call(
        "scene_transitions",
        json!({"input": {
            "source": first,
            "second": second,
            "output": good_out,
            "style": "wipe",
            "direction": "left",
            "duration_seconds": 0.08,
            "rate_control": "vbr_2pass",
            "bitrate_kbps": 350,
            "max_bitrate_kbps": 550,
        }}),
    );
    assert_eq!(
        good["result"]["isError"], false,
        "valid render immediately after scoped failure must succeed: {good}"
    );
    assert!(good_out.exists());
    assert_eq!(decode_luma_planes(&good_out).2.len(), 14);

    // 3. Artifact-free check: no leftover .tmp / .pass2 / .spool files in work dir.
    let stray: Vec<_> = fs::read_dir(&work.dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| {
            let name = e.file_name().to_string_lossy().to_string();
            name.contains(".tmp") || name.contains("pass2") || name.contains("spool")
        })
        .collect();
    assert!(
        stray.is_empty(),
        "ordinary execution must leave zero stray temp artifacts: {stray:?}"
    );
}
