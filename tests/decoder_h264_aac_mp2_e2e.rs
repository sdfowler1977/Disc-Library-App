//! End-to-end verification of owned Rust H.264, AAC-LC, and MPEG Layer I/II
//! decoders against real streams encoded in memory during test setup.

#[path = "../src/media_pipeline/aac.rs"]
pub mod aac;
#[path = "../src/media_pipeline/aac_lc.rs"]
pub mod aac_lc;
#[path = "../src/media_pipeline/ac3.rs"]
pub mod ac3;
#[path = "../src/media_pipeline/analysis.rs"]
pub mod analysis;
#[allow(dead_code)]
#[path = "../src/media_pipeline/av1.rs"]
pub mod av1;
#[allow(dead_code)]
#[path = "../src/media_pipeline/av1_cdf.rs"]
pub mod av1_cdf;
#[allow(dead_code)]
#[path = "../src/media_pipeline/av1_dsp.rs"]
pub mod av1_dsp;
#[path = "../src/media_pipeline/compute.rs"]
pub mod compute;
#[path = "../src/media_pipeline/containers.rs"]
pub mod containers;
#[path = "../src/media_pipeline/h264.rs"]
pub mod h264;
#[path = "../src/media_pipeline/h264_cabac.rs"]
pub mod h264_cabac;
#[path = "../src/media_pipeline/h264_deblock.rs"]
pub mod h264_deblock;
#[path = "../src/media_pipeline/hardware_decode.rs"]
pub mod hardware_decode;
#[path = "../src/media_pipeline/legacy.rs"]
pub mod legacy;
#[path = "../src/media_pipeline/metadata.rs"]
pub mod metadata;
#[path = "../src/media_pipeline/mp2.rs"]
pub mod mp2;
#[path = "../src/media_pipeline/mp4.rs"]
pub mod mp4;
#[path = "../src/media_pipeline/ac3.rs"]
pub mod ac3;
#[path = "../src/media_pipeline/dts.rs"]
pub mod dts;
#[path = "../src/media_pipeline/dts_tables.rs"]
pub(crate) mod dts_tables;
#[path = "../src/media_pipeline/dts_adpcm_tables.rs"]
pub(crate) mod dts_adpcm_tables;
#[path = "../src/media_pipeline/mpeg2.rs"]
pub mod mpeg2;
#[path = "../src/overrides.rs"]
pub mod overrides;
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
#[path = "../src/media_pipeline/types.rs"]
pub mod types;

mod media_pipeline {
    pub(crate) use crate::{aac, ac3, analysis, compute, h264, mp4, mpeg2, types};

    /// A scratch directory for a test, emptied before the test uses it.
    #[cfg(test)]
    pub(crate) fn scratch_dir(prefix: &str, tag: &str) -> std::path::PathBuf {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::SystemTime::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("{prefix}-{stamp}-{tag}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch");
        dir
    }
}

use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::atomic::{AtomicUsize, Ordering},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

static NEXT_ID: AtomicUsize = AtomicUsize::new(1);

struct WorkDir(PathBuf);

impl WorkDir {
    fn new(tag: &str) -> Self {
        let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat/tmp")
            .join(format!("decoder-e2e-{tag}-{}-{seq}-{stamp}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        let mut settings = [""; 11];
        settings[9] = "true";
        fs::write(path.join("settings"), settings.join("\n")).unwrap();
        Self(path)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn bin(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        cmd.env("DISC_LIBRARY_DATA", &self.0);
        cmd.env("CUDA_VISIBLE_DEVICES", "");
        cmd
    }

    fn run_cli(&self, args: &[&str]) -> String {
        let out = self.bin().args(args).output().expect("run disc-library");
        assert!(
            out.status.success(),
            "CLI {:?} failed (code {:?}):\nstdout: {}\nstderr: {}",
            args,
            out.status.code(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).into_owned()
    }

    fn run_cli_json(&self, args: &[&str]) -> Value {
        let stdout = self.run_cli(args);
        serde_json::from_str(&stdout)
            .unwrap_or_else(|e| panic!("invalid JSON from {args:?}: {e}\nraw: {stdout}"))
    }
}

impl Drop for WorkDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct RpcServer {
    child: Child,
    port: u16,
    token: String,
}

impl RpcServer {
    fn start(work: &WorkDir) -> Self {
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let mut child = work
            .bin()
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn --serve");
        let mut ready = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut ready)
            .unwrap();
        assert!(ready.contains("/mcp"), "unexpected server banner: {ready}");
        let token = fs::read_to_string(work.path("server.key"))
            .unwrap()
            .trim()
            .to_owned();
        Self { child, port, token }
    }

    fn call_tool(&self, name: &str, input: Value) -> Value {
        let body = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": name,
                "arguments": { "input": input.to_string() }
            }
        })
        .to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.port,
            self.token,
            body.len(),
            body
        )
        .unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        let (_, payload) = response
            .split_once("\r\n\r\n")
            .expect("HTTP body separator");
        let rpc: Value = serde_json::from_str(payload).expect("valid RPC JSON");
        assert_eq!(rpc["result"]["isError"], false, "RPC error: {rpc}");
        let text = rpc["result"]["content"][0]["text"]
            .as_str()
            .expect("tool content text");
        serde_json::from_str(text).expect("tool JSON result")
    }
}

impl Drop for RpcServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[path = "support/media_oracle.rs"]
mod media_oracle;
use media_oracle::{fields, fixture as fx};
fn reference_pcm(path: &Path, channels: usize, rate: u32) -> Vec<f32> {
    media_oracle::samples(path, 0, channels, rate)
}

// Independent of the container sample tables. Reassemble Annex B before
// muxing and use picture order counts instead of composition timestamps.
fn elementary_yuv(video: &media_oracle::H264Encode) -> Vec<Vec<u8>> {
    let stream: Vec<_> = (0..video.samples.len())
        .flat_map(|i| fx::annex(video, i))
        .collect();
    let mut dec =
        disc_library::media_pipeline::h264::BaselineH264Decoder::from_annexb(&stream).unwrap();
    let pictures = dec.decode_annexb_stream(&stream).unwrap();
    assert_eq!(pictures.len(), video.samples.len());
    pictures
        .into_iter()
        .map(|p| {
            assert_eq!((p.width, p.height), (video.width, video.height));
            [p.y, p.u, p.v].concat()
        })
        .collect()
}
fn field_yuv() -> Vec<Vec<u8>> {
    (0..16)
        .map(|i| {
            let p = fields::comb(320, 240, i, false);
            [p.y, p.u, p.v].concat()
        })
        .collect()
}

fn audio(codec: &'static str, hz: f32, rate: u32, ch: usize, duration: f32) -> fx::Sound {
    fx::tone(codec, hz, rate, ch, duration, 0.125)
}

fn alac_fixture(wav: &Path, path: &Path, channels: usize, depth: u16, rate: u32) -> Vec<f32> {
    use disc_library::media_pipeline::mp4::{AudioTrackSpec, Mp4Writer};
    use media_oracle::fields::Bits;
    let data = fs::read(wav).unwrap();
    let samples: Vec<i32> = data[44..]
        .chunks_exact((depth / 8) as usize)
        .map(|s| {
            if depth == 16 {
                i16::from_le_bytes([s[0], s[1]]) as i32
            } else {
                i32::from_le_bytes([0, s[0], s[1], s[2]]) >> 8
            }
        })
        .collect();
    let elements: &[(u32, &[usize])] = match channels {
        1 => &[(0, &[0])],
        2 => &[(1, &[0, 1])],
        6 => &[(0, &[2]), (1, &[0, 1]), (1, &[4, 5]), (3, &[3])],
        8 => &[
            (0, &[2]),
            (1, &[6, 7]),
            (1, &[0, 1]),
            (1, &[4, 5]),
            (3, &[3]),
        ],
        _ => unreachable!(),
    };
    let mut cookie = 4096u32.to_be_bytes().to_vec();
    cookie.extend([0, depth as u8, 40, 10, 14, channels as u8, 0, 255]);
    cookie.extend([0; 8]);
    cookie.extend(rate.to_be_bytes());
    let mut writer = Mp4Writer::create(path, 0, 0, 25, &Default::default(), &[]).unwrap();
    let track = writer.add_audio(AudioTrackSpec::alac(
        "Audio",
        *b"und",
        rate,
        channels as u16,
        cookie,
    ));
    for block in samples.chunks(4096 * channels) {
        let n = block.len() / channels;
        let mut b = Bits::default();
        let mut instance = [0; 4];
        for &(tag, order) in elements {
            b.put(tag, 3);
            b.put(instance[tag as usize], 4);
            instance[tag as usize] += 1;
            b.put(0, 12);
            b.put((n != 4096) as u32, 1);
            b.put(1, 3);
            if n != 4096 {
                b.put(n as u32, 32);
            }
            for frame in block.chunks_exact(channels) {
                for &c in order {
                    b.put(frame[c] as u32, depth as usize);
                }
            }
        }
        b.put(7, 3);
        writer
            .write_audio_sample_with_duration(track, &b.bytes, n as u32)
            .unwrap();
    }
    writer.finish().unwrap();
    samples
        .iter()
        .map(|&x| x as f32 / (1u32 << (depth - 1)) as f32)
        .collect()
}

// The 22.05 kHz controls carry a backwards-compatible absent-SBR extension.
// Expand the nested descriptors and box sizes with mdat before moov.
fn extended_asc(path: &Path) {
    fx::trailing_index(path);
    let mut bytes = fs::read(path).unwrap();
    let mut start = 0;
    for kind in [
        b"moov", b"trak", b"mdia", b"minf", b"stbl", b"stsd", b"mp4a", b"esds",
    ] {
        let end = bytes.windows(4).rposition(|x| x == kind).unwrap();
        assert!(end >= start);
        let size = u32::from_be_bytes(bytes[end - 4..end].try_into().unwrap());
        bytes[end - 4..end].copy_from_slice(&(size + 3).to_be_bytes());
        start = end + 4;
    }
    let mut i = start + 4;
    for (tag, skip) in [(3, 3), (4, 13), (5, 2)] {
        assert_eq!(bytes[i], tag);
        i += 1;
        while bytes[i] & 128 != 0 {
            i += 1;
        }
        bytes[i] += 3;
        i += 1 + skip;
    }
    bytes.splice(i..i, [0x56, 0xe5, 0]);
    fs::write(path, bytes).unwrap();
}

fn decode_mp4_yuv_in_display_order(path: &Path) -> (usize, usize, Vec<Vec<u8>>) {
    let tracks = mp4::read_tracks(path).expect("read_tracks");
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .expect("MP4 video track");
    let mut dec = h264::BaselineH264Decoder::from_avcc(&video.avcc_record).expect("from_avcc");
    let mut file = fs::File::open(path).unwrap();
    let mut timed = Vec::with_capacity(video.sizes.len());
    let mut decode_tick = 0i128;
    for idx in 0..video.sizes.len() {
        let sample = mp4::read_sample(&mut file, video, idx).expect("read_sample");
        let f = dec
            .decode_avcc_sample(&sample)
            .unwrap_or_else(|e| panic!("{path:?}, sample {idx}: {e}"));
        let mut plane_bytes = Vec::with_capacity(f.y.len() + f.u.len() + f.v.len());
        plane_bytes.extend_from_slice(&f.y);
        plane_bytes.extend_from_slice(&f.u);
        plane_bytes.extend_from_slice(&f.v);
        let display_tick =
            decode_tick + i128::from(video.composition_offsets.get(idx).copied().unwrap_or(0));
        let dur = video
            .sample_durations
            .get(idx)
            .copied()
            .unwrap_or(video.sample_delta.max(1));
        decode_tick += i128::from(dur.max(1));
        timed.push((display_tick, idx, f.width, f.height, plane_bytes));
    }
    timed.sort_by_key(|(tick, idx, _, _, _)| (*tick, *idx));
    let w = timed[0].2;
    let h = timed[0].3;
    let frames = timed.into_iter().map(|(_, _, _, _, b)| b).collect();
    (w, h, frames)
}

#[track_caller]
fn mean_psnr_db(ours: &[Vec<u8>], reference: &[Vec<u8>]) -> f64 {
    assert_eq!(ours.len(), reference.len(), "frame count mismatch");
    assert!(!ours.is_empty(), "empty frame sequence");
    let mut sum_db = 0.0f64;
    for (i, (a, b)) in ours.iter().zip(reference.iter()).enumerate() {
        assert_eq!(a.len(), b.len(), "frame {i} byte length mismatch");
        let min_v = *a.iter().min().unwrap();
        let max_v = *a.iter().max().unwrap();
        assert!(max_v > min_v + 10, "frame {i} appears constant ({min_v}..={max_v})");
        let mse: f64 = a
            .iter()
            .zip(b.iter())
            .map(|(&x, &y)| {
                let d = f64::from(x) - f64::from(y);
                d * d
            })
            .sum::<f64>()
            / (a.len() as f64);
        let psnr = if mse <= 1e-9 {
            99.0
        } else {
            10.0 * (255.0f64 * 255.0 / mse).log10()
        };
        assert!(
            psnr >= 35.0,
            "frame {i} PSNR too low: {psnr:.2} dB (MSE={mse:.4})"
        );
        sum_db += psnr;
    }
    sum_db / (ours.len() as f64)
}

/// Best normalized cross-correlation across lags `[-max_lag..=max_lag]` to account
/// for codec priming / MDCT framing offset between decoders.
fn best_pcm_correlation(ours: &[f32], reference: &[f32], max_lag: isize) -> f64 {
    let mut best = -1.0f64;
    for lag in (-max_lag..=max_lag).step_by(1) {
        let (a_start, b_start) = if lag >= 0 {
            (lag as usize, 0usize)
        } else {
            (0usize, (-lag) as usize)
        };
        if a_start >= ours.len() || b_start >= reference.len() {
            continue;
        }
        let n = (ours.len() - a_start).min(reference.len() - b_start);
        if n < 1024 {
            continue;
        }
        let mut dot = 0.0f64;
        let mut ea = 0.0f64;
        let mut eb = 0.0f64;
        for i in 0..n {
            let x = f64::from(ours[a_start + i]);
            let y = f64::from(reference[b_start + i]);
            dot += x * y;
            ea += x * x;
            eb += y * y;
        }
        if ea > 1e-9 && eb > 1e-9 {
            let corr = dot / (ea.sqrt() * eb.sqrt());
            if corr > best {
                best = corr;
            }
        }
    }
    best
}

fn find_fourcc_offset(bytes: &[u8], tag: &[u8; 4]) -> Option<usize> {
    let mut pos = 0usize;
    while pos + 8 <= bytes.len() {
        let sz = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]);
        let kind = &bytes[pos + 4..pos + 8];
        if kind == tag {
            return Some(pos);
        }
        let step = if sz == 1 {
            if pos + 16 > bytes.len() {
                break;
            }
            u64::from_be_bytes(bytes[pos + 8..pos + 16].try_into().unwrap()) as usize
        } else if sz == 0 {
            bytes.len() - pos
        } else {
            sz as usize
        };
        if step < 8 {
            break;
        }
        pos = pos.saturating_add(step);
    }
    None
}

fn assert_rendered_mp4_has_video_and_audio(path: &Path, expected_frames: usize) {
    let tracks = mp4::read_tracks(path).expect("rendered MP4 tracks");
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .expect("rendered MP4 must have video track");
    assert_eq!(video.sizes.len(), expected_frames);
    let audio = tracks
        .iter()
        .find(|t| t.handler == *b"soun")
        .expect("rendered MP4 must have audio track");
    assert!(
        !audio.sizes.is_empty(),
        "rendered MP4 audio track must have samples"
    );
    let mut file = fs::File::open(path).unwrap();
    if audio.codec == "mp4a" {
        let packets: Vec<Vec<u8>> = (0..audio.sizes.len())
            .map(|i| mp4::read_sample(&mut file, audio, i).unwrap())
            .collect();
        let pcm = aac_lc::decode_audio_with_rate(
            &packets,
            usize::from(audio.channels.max(1)),
            audio.sample_rate.max(1),
        )
        .expect("decode rendered AAC track");
        let peak = pcm.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
        assert!(
            peak > 0.01,
            "rendered MP4 AAC track is silent (peak={peak})"
        );
    }
}

#[test]
fn high_cavlc_bidirectional_predictions_match_source_planes() {
    let work = WorkDir::new("cavlc-b");
    let path = work.path("bidirectional.mp4");
    let (video, reference) = fields::cavlc_b_pictures();
    assert_eq!(video.offsets.iter().filter(|&&o| o < 0).count(), 12);
    fx::movie(&path, Some(&video), 25, &[], None);
    let (w, h, decoded) = decode_mp4_yuv_in_display_order(&path);
    assert_eq!((w, h, decoded.len()), (320, 240, 20));
    for (i, (picture, expected)) in decoded.iter().zip(&reference).enumerate() {
        assert!(picture == expected, "incorrect prediction at picture {i}");
    }
}

#[test]
fn h264_profiles_entropy_bframes_1080p_and_trailing_moov_match_reference() {
    let work = WorkDir::new("h264-matrix");

    // 1. H.264 High profile CABAC + B-frames + multi-ref + 8x8dct + AAC-LC (Bar #31 D4 #1, Bar #28 #14)
    let high_cabac = work.path("high_cabac.mp4");
    let high = fx::avc(320, 240, 24, 25, 100, true, 3);
    let tone = audio("aac", 440., 48000, 1, 0.96);
    fx::movie(
        &high_cabac,
        Some(&high),
        25,
        std::slice::from_ref(&tone),
        None,
    );
    let (w, h, ours_high) = decode_mp4_yuv_in_display_order(&high_cabac);
    assert_eq!((w, h, ours_high.len()), (320, 240, 24));
    let ref_high = elementary_yuv(&high);
    let psnr_high = mean_psnr_db(&ours_high, &ref_high);
    assert!(psnr_high >= 45.0, "High CABAC PSNR={psnr_high:.2} dB");

    // 2. H.264 Main profile CABAC + B-frames (Bar #31 D4 #2)
    let main_cabac = work.path("main_cabac.mp4");
    let main_video = fx::avc(320, 240, 20, 25, 77, true, 2);
    fx::movie(
        &main_cabac,
        Some(&main_video),
        25,
        &[audio("aac", 523., 48000, 1, 0.8)],
        None,
    );
    let (_, _, ours_main) = decode_mp4_yuv_in_display_order(&main_cabac);
    let ref_main = elementary_yuv(&main_video);
    let psnr_main = mean_psnr_db(&ours_main, &ref_main);
    assert!(psnr_main >= 45.0, "Main CABAC PSNR={psnr_main:.2} dB");

    // 3. H.264 High profile CAVLC (additional B-slice coverage in the prediction test) (Bar #31 D4 #3)
    let high_cavlc = work.path("high_cavlc.mp4");
    let cavlc_video = fx::avc(320, 240, 20, 25, 100, false, 0);
    fx::movie(&high_cavlc, Some(&cavlc_video), 25, &[], None);
    let (_, _, ours_cavlc) = decode_mp4_yuv_in_display_order(&high_cavlc);
    let ref_cavlc = elementary_yuv(&cavlc_video);
    let psnr_cavlc = mean_psnr_db(&ours_cavlc, &ref_cavlc);
    assert!(psnr_cavlc >= 45.0, "High CAVLC PSNR={psnr_cavlc:.2} dB");

    // 4. 1080p Baseline (1920x1080 -> uncropped 1920x1088 frame_cropping_flag=1, h264.rs:7449 fix)
    let baseline_1080p = work.path("baseline_1080p.mp4");
    let hd_video = fx::avc(1920, 1080, 6, 24, 66, false, 0);
    fx::movie(&baseline_1080p, Some(&hd_video), 24, &[], None);
    let (w1080, h1080, ours_1080p) = decode_mp4_yuv_in_display_order(&baseline_1080p);
    assert_eq!((w1080, h1080, ours_1080p.len()), (1920, 1080, 6));
    let ref_1080p = elementary_yuv(&hd_video);
    let psnr_1080p = mean_psnr_db(&ours_1080p, &ref_1080p);
    assert!(psnr_1080p >= 45.0, "1080p Baseline PSNR={psnr_1080p:.2} dB");

    // 5. Trailing-moov MP4 & MOV (mdat precedes moov at end of file)
    let trailing_mp4 = work.path("trailing_moov.mp4");
    let tail_video = fx::avc(320, 240, 16, 25, 100, true, 3);
    fx::movie(
        &trailing_mp4,
        Some(&tail_video),
        25,
        &[audio("aac", 660., 44100, 1, 0.64)],
        None,
    );
    fx::trailing_index(&trailing_mp4);
    let raw_bytes = fs::read(&trailing_mp4).unwrap();
    let mdat_off = find_fourcc_offset(&raw_bytes, b"mdat").expect("mdat box");
    let moov_off = find_fourcc_offset(&raw_bytes, b"moov").expect("moov box");
    assert!(
        moov_off > mdat_off,
        "expected trailing moov after mdat (mdat={mdat_off}, moov={moov_off})"
    );
    let (_, _, ours_trailing) = decode_mp4_yuv_in_display_order(&trailing_mp4);
    let ref_trailing = elementary_yuv(&tail_video);
    let psnr_trailing = mean_psnr_db(&ours_trailing, &ref_trailing);
    assert!(psnr_trailing >= 45.0, "Trailing-moov PSNR={psnr_trailing:.2} dB");

    // 6. H.264 High + B-frames in MOV, MKV, and MPEG-TS via public CLI entry points
    let high_mov = work.path("high_bframes.mov");
    let high_mkv = work.path("high_bframes.mkv");
    let high_ts = work.path("high_bframes.ts");
    fx::movie(
        &high_mov,
        Some(&high),
        25,
        std::slice::from_ref(&tone),
        None,
    );
    fx::matroska(&high_mkv, Some(&high), std::slice::from_ref(&tone), false);
    fx::avc_ts(&high_ts, &high, &tone);
    // Direct TS Annex-B H.264 decode check
    let ts_tracks = transport::demux(&fs::read(&high_ts).unwrap()).expect("demux H.264 TS");
    let ts_v = ts_tracks
        .iter()
        .find(|t| t.codec == transport::Codec::H264)
        .expect("H.264 track in TS");
    let mut ts_dec = h264::BaselineH264Decoder::from_annexb(&ts_v.bytes).unwrap();
    let ts_frames = ts_dec.decode_annexb_stream(&ts_v.bytes).unwrap();
    assert_eq!(ts_frames.len(), 24);

    // Public CLI: Bar #28 item 14 A/B compare (--quality-guard) on High & Main H.264
    let qg_high = work.run_cli(&[
        "--quality-guard",
        high_cabac.to_str().unwrap(),
        high_cabac.to_str().unwrap(),
    ]);
    assert!(qg_high.contains("psnr"), "unexpected quality-guard output: {qg_high}");
    let qg_main = work.run_cli(&[
        "--quality-guard",
        main_cabac.to_str().unwrap(),
        main_cabac.to_str().unwrap(),
    ]);
    assert!(qg_main.contains("psnr"), "unexpected quality-guard output: {qg_main}");

    // Public CLI: Bar #31 D4 transcode (--render-queue render) across High CABAC, Main CABAC,
    // High CAVLC, trailing-moov MP4, MOV, MKV, and TS!
    for (label, src, expected_frames, has_audio) in [
        ("high_cabac", &high_cabac, 24usize, true),
        ("main_cabac", &main_cabac, 20, true),
        ("high_cavlc", &high_cavlc, 20, false),
        ("trailing_mp4", &trailing_mp4, 16, true),
        ("high_mov", &high_mov, 24, true),
        ("high_mkv", &high_mkv, 24, true),
        ("high_ts", &high_ts, 24, true),
    ] {
        let out_mp4 = work.path(&format!("rendered_{label}.mp4"));
        let res = work.run_cli_json(&[
            "--render-queue",
            "render",
            &json!({
                "source": src,
                "output": out_mp4,
                "bitrate_kbps": 2500
            })
            .to_string(),
        ]);
        assert_eq!(res["frames"], expected_frames, "{label}: {res}");
        if has_audio {
            assert_rendered_mp4_has_video_and_audio(&out_mp4, expected_frames);
        }
        let (_, _, rendered_yuv) = decode_mp4_yuv_in_display_order(&out_mp4);
        let src_ref = match label {
            "main_cabac" => &ref_main,
            "high_cavlc" => &ref_cavlc,
            "trailing_mp4" => &ref_trailing,
            _ => &ref_high,
        };
        let transcode_psnr = mean_psnr_db(&rendered_yuv, &src_ref);
        assert!(
            transcode_psnr >= 35.0,
            "{label} rendered PSNR={transcode_psnr:.2} dB"
        );
    }
}

#[test]
fn h264_interlaced_mbaff_mp4_and_mkv_decode_accurately() {
    let work = WorkDir::new("h264-mbaff");

    // Bar #29 P0 & P1: Interlaced H.264 MBAFF (High TFF MP4, Main TFF MP4, High CAVLC MBAFF, High MBAFF MKV)
    let interlaced_high = work.path("interlaced_high.mp4");
    let high = fields::mbaff(320, 240, 16, 100, true, false);
    fx::movie(&interlaced_high, Some(&high), 25, &[], None);

    let interlaced_main = work.path("interlaced_main.mp4");
    fx::movie(
        &interlaced_main,
        Some(&fields::mbaff(320, 240, 16, 77, true, false)),
        25,
        &[],
        None,
    );

    let interlaced_cavlc = work.path("interlaced_cavlc.mp4");
    fx::movie(
        &interlaced_cavlc,
        Some(&fields::mbaff(320, 240, 16, 100, false, false)),
        25,
        &[],
        None,
    );

    let interlaced_mkv = work.path("interlaced.mkv");
    fx::matroska(&interlaced_mkv, Some(&high), &[], false);

    for (label, path) in [
        ("interlaced_high", &interlaced_high),
        ("interlaced_main", &interlaced_main),
        ("interlaced_cavlc", &interlaced_cavlc),
    ] {
        let (w, h, ours) = decode_mp4_yuv_in_display_order(path);
        assert_eq!((w, h, ours.len()), (320, 240, 16));
        let reference = field_yuv();
        let psnr = mean_psnr_db(&ours, &reference);
        assert!(
            psnr >= 42.0,
            "{label} direct MBAFF decode PSNR={psnr:.2} dB (expected >= 42 dB)"
        );
    }

    // Verify end-to-end public render on interlaced_high.mp4, interlaced_main.mp4, and interlaced.mkv
    for (label, src) in [
        ("mbaff_high_mp4", &interlaced_high),
        ("mbaff_main_mp4", &interlaced_main),
        ("mbaff_high_mkv", &interlaced_mkv),
    ] {
        let out_mp4 = work.path(&format!("out_{label}.mp4"));
        let res = work.run_cli_json(&[
            "--render-queue",
            "render",
            &json!({
                "source": src,
                "output": out_mp4,
                "bitrate_kbps": 3000
            })
            .to_string(),
        ]);
        assert_eq!(res["frames"], 16, "{label}: {res}");
        let (_, _, rendered_yuv) = decode_mp4_yuv_in_display_order(&out_mp4);
        let reference = field_yuv();
        let psnr = mean_psnr_db(&rendered_yuv, &reference);
        assert!(
            psnr >= 35.0,
            "{label} rendered MBAFF PSNR={psnr:.2} dB (expected >= 35 dB)"
        );
    }

    // Unified pipeline delivery on MBAFF interlaced High H.264 (Bar #29 P0 deinterlace/pipeline path)
    let mbaff_pipe_out = work.path("pipeline_mbaff_high.mp4");
    work.run_cli(&[
        "--pipeline",
        interlaced_high.to_str().unwrap(),
        mbaff_pipe_out.to_str().unwrap(),
        "archival-master",
        "--cpu",
    ]);
    let (_, _, pipe_yuv) = decode_mp4_yuv_in_display_order(&mbaff_pipe_out);
    let pipe_ref = field_yuv();
    let pipe_psnr = mean_psnr_db(&pipe_yuv, &pipe_ref);
    assert!(
        pipe_psnr >= 35.0,
        "pipeline MBAFF PSNR={pipe_psnr:.2} dB (expected >= 35 dB)"
    );

    // PAFF (field_pic_flag=1, mb_adaptive_frame_field_flag=0) complementary field-pair H.264 stream
    // with opposite-parity field motion compensation, verified against generated reference!
    let paff_h264 = work.path("interlaced_paff.264");
    fs::write(&paff_h264, build_paff_field_coded_annexb_32x32()).unwrap();
    let mut paff_dec = h264::BaselineH264Decoder::from_annexb(&fs::read(&paff_h264).unwrap())
        .expect("PAFF from_annexb");
    let paff_frames = paff_dec
        .decode_annexb_stream(&fs::read(&paff_h264).unwrap())
        .expect("PAFF decode_annexb_stream");
    assert_eq!(paff_frames.len(), 2, "2 complementary field pairs -> 2 frames");
    let ours_paff: Vec<Vec<u8>> = paff_frames
        .into_iter()
        .map(|f| {
            assert_eq!((f.width, f.height), (32, 32));
            let mut b = Vec::with_capacity(f.y.len() + f.u.len() + f.v.len());
            b.extend_from_slice(&f.y);
            b.extend_from_slice(&f.u);
            b.extend_from_slice(&f.v);
            b
        })
        .collect();
    let ref_paff = paff_reference();
    let psnr_paff = mean_psnr_db(&ours_paff, &ref_paff);
    assert!(
        psnr_paff >= 45.0,
        "PAFF field-coded decode PSNR={psnr_paff:.2} dB (expected >= 45 dB)"
    );
}

// Reconstruct the specified I_PCM gradients and opposite-parity predictions
// independently of the bitstream reader. Luma uses the half-pel six-tap
// filter, chroma uses bilinear eighth-sample interpolation.
fn paff_reference() -> Vec<Vec<u8>> {
    let mut frames = vec![Vec::new(), Vec::new()];
    for (plane, w) in [(0, 32i32), (1, 16), (2, 16)] {
        let h = w / 2;
        let mb = w / 2;
        let base = (0..w * h)
            .map(|i| {
                let (x, y) = (i % w, i / w);
                if plane == 0 {
                    24 + x / mb * 64 + y * 6 + x % mb * 3
                } else {
                    80 + (plane - 1) * 30 + x / mb * 20 + y * 3 + x % mb * 2
                }
            })
            .collect::<Vec<_>>();
        let predict = |src: &[i32], dx: i32| {
            let get = |x: i32, y: i32| src[(y.clamp(0, h - 1) * w + x.clamp(0, w - 1)) as usize];
            (0..w * h)
                .map(|i| {
                    let (x, y) = (i % w, i / w);
                    if x >= mb {
                        return base[i as usize];
                    }
                    if plane == 0 {
                        let sum: i32 = [1, -5, 20, 20, -5, 1]
                            .iter()
                            .enumerate()
                            .map(|(j, c)| c * get(x + dx, y + j as i32 - 2))
                            .sum();
                        ((sum + 16) >> 5).clamp(0, 255)
                    } else {
                        let dy = 2 + 2 * dx;
                        ((8 - dy) * (get(x, y) + get(x + dx, y))
                            + dy * (get(x, y + 1) + get(x + dx, y + 1))
                            + 8)
                            >> 4
                    }
                })
                .collect::<Vec<_>>()
        };
        let bottom = predict(&base, 1);
        let top = predict(&bottom, -1);
        for (frame, fields) in frames.iter_mut().zip([[&base, &bottom], [&top, &bottom]]) {
            for y in 0..h as usize {
                for field in fields {
                    frame.extend(
                        field[y * w as usize..(y + 1) * w as usize]
                            .iter()
                            .map(|&p| p as u8),
                    );
                }
            }
        }
    }
    frames
}

fn build_paff_field_coded_annexb_32x32() -> Vec<u8> {
    struct Bw {
        bytes: Vec<u8>,
        cur: u8,
        used: u8,
    }
    impl Bw {
        fn new() -> Self {
            Self { bytes: Vec::new(), cur: 0, used: 0 }
        }
        fn bit(&mut self, b: bool) {
            self.cur = (self.cur << 1) | u8::from(b);
            self.used += 1;
            if self.used == 8 {
                self.bytes.push(self.cur);
                self.cur = 0;
                self.used = 0;
            }
        }
        fn bits(&mut self, val: u32, n: u8) {
            for i in (0..n).rev() {
                self.bit(((val >> i) & 1) != 0);
            }
        }
        fn ue(&mut self, v: u32) {
            let code = v + 1;
            let lz = 31 - code.leading_zeros();
            for _ in 0..lz {
                self.bit(false);
            }
            self.bits(code, (lz + 1) as u8);
        }
        fn se(&mut self, v: i32) {
            let mapped = if v <= 0 { (-2 * v) as u32 } else { (2 * v - 1) as u32 };
            self.ue(mapped);
        }
        fn align_zero(&mut self) {
            while self.used != 0 {
                self.bit(false);
            }
        }
        fn trailing(&mut self) {
            self.bit(true);
            self.align_zero();
        }
        fn to_annexb_nal(mut self, header: u8) -> Vec<u8> {
            self.trailing();
            let mut out = vec![0, 0, 0, 1, header];
            let mut zeros = 0usize;
            for b in self.bytes {
                if zeros == 2 && b <= 3 {
                    out.push(3);
                    zeros = 0;
                }
                out.push(b);
                if b == 0 {
                    zeros += 1;
                } else {
                    zeros = 0;
                }
            }
            out
        }
    }

    let mut stream = Vec::new();
    // SPS: Main profile (77), 32x32 PAFF (frame_mbs_only=0, mbaff=0)
    let mut sps = Bw::new();
    sps.bits(77, 8);
    sps.bits(0, 8);
    sps.bits(30, 8);
    sps.ue(0); // sps_id
    sps.ue(0); // log2_max_frame_num_minus4 -> 4 bits
    sps.ue(0); // poc_type 0
    sps.ue(0); // log2_max_poc_lsb_minus4 -> 4 bits
    sps.ue(2); // max_num_ref_frames
    sps.bit(false); // gaps_allowed
    sps.ue(1); // pic_width_in_mbs_minus1 = 1 (32 px)
    sps.ue(0); // pic_height_in_map_units_minus1 = 0 (16 lines/field -> 32 px frame)
    sps.bit(false); // frame_mbs_only_flag = 0
    sps.bit(false); // mb_adaptive_frame_field_flag = 0 (PAFF)
    sps.bit(true); // direct_8x8_inference_flag
    sps.bit(false); // frame_cropping_flag
    sps.bit(false); // vui_parameters_present_flag
    stream.extend_from_slice(&sps.to_annexb_nal(0x67));

    // PPS: CAVLC, deblocking control present
    let mut pps = Bw::new();
    pps.ue(0); // pps_id
    pps.ue(0); // sps_id
    pps.bit(false); // entropy_coding_mode_flag = 0
    pps.bit(false); // bottom_field_pic_order_in_frame_present_flag = 0
    pps.ue(0); // num_slice_groups_minus1
    pps.ue(0); // num_ref_idx_l0_default_active_minus1
    pps.ue(0); // num_ref_idx_l1_default_active_minus1
    pps.bit(false); // weighted_pred_flag
    pps.bits(0, 2); // weighted_bipred_idc
    pps.se(0); // pic_init_qp_minus26
    pps.se(0); // pic_init_qs_minus26
    pps.se(0); // chroma_qp_index_offset
    pps.bit(true); // deblocking_filter_control_present_flag
    pps.bit(false); // constrained_intra_pred_flag
    pps.bit(false); // redundant_pic_cnt_present_flag
    stream.extend_from_slice(&pps.to_annexb_nal(0x68));

    // Field 0: IDR top field (frame_num=0, poc_lsb=0), 2 I_PCM macroblocks with rich gradient
    let mut f0 = Bw::new();
    f0.ue(0); // first_mb
    f0.ue(2); // I slice
    f0.ue(0); // pps_id
    f0.bits(0, 4); // frame_num = 0
    f0.bit(true); // field_pic_flag = 1
    f0.bit(false); // bottom_field_flag = 0 (top)
    f0.ue(0); // idr_pic_id
    f0.bits(0, 4); // poc_lsb = 0
    f0.bit(false); // no_output_of_prior_pics
    f0.bit(false); // long_term_reference_flag
    f0.se(0); // slice_qp_delta
    f0.ue(0); // deblock_idc = 0
    f0.se(0);
    f0.se(0);
    for mbx in 0..2u8 {
        f0.ue(25); // I_PCM
        f0.align_zero();
        for y in 0..16u8 {
            for x in 0..16u8 {
                f0.bits(u32::from(24 + mbx * 64 + y * 6 + x * 3), 8);
            }
        }
        for c in 0..2u8 {
            for y in 0..8u8 {
                for x in 0..8u8 {
                    f0.bits(u32::from(80 + c * 30 + mbx * 20 + y * 3 + x * 2), 8);
                }
            }
        }
    }
    stream.extend_from_slice(&f0.to_annexb_nal(0x65));

    // Field 1: P bottom field of frame 0 (frame_num=0, poc_lsb=1), referencing Field 0 top field!
    let mut f1 = Bw::new();
    f1.ue(0); // first_mb
    f1.ue(0); // P slice
    f1.ue(0); // pps_id
    f1.bits(0, 4); // frame_num = 0
    f1.bit(true); // field_pic_flag = 1
    f1.bit(true); // bottom_field_flag = 1
    f1.bits(1, 4); // poc_lsb = 1
    f1.bit(false); // override = 0 (1 active ref -> Field 0 top)
    f1.bit(false); // rplm = 0
    f1.bit(false); // mmco = 0
    f1.se(0); // slice_qp_delta
    f1.ue(0);
    f1.se(0);
    f1.se(0);
    f1.ue(0); // skip_run = 0
    f1.ue(0); // P_L0_16x16
    f1.se(4); // mvd_x = +1 pel
    f1.se(2); // mvd_y = +0.5 pel
    f1.ue(0); // cbp = 0
    f1.ue(1); // skip_run = 1 (MB 1 skipped)
    stream.extend_from_slice(&f1.to_annexb_nal(0x41));

    // Field 2: P top field of frame 1 (frame_num=1, poc_lsb=2), 2 active refs -> ref_idx=1 (opposite parity!)
    let mut f2 = Bw::new();
    f2.ue(0);
    f2.ue(0);
    f2.ue(0);
    f2.bits(1, 4); // frame_num = 1
    f2.bit(true);
    f2.bit(false); // top field
    f2.bits(2, 4); // poc_lsb = 2
    f2.bit(true); // override = 1
    f2.ue(1); // num_ref_l0_active_minus1 = 1 (2 active field refs)
    f2.bit(false); // rplm = 0
    f2.bit(false); // mmco = 0
    f2.se(0);
    f2.ue(0);
    f2.se(0);
    f2.se(0);
    f2.ue(0); // skip_run = 0
    f2.ue(0); // P_L0_16x16
    f2.bit(false); // te(1): bit 0 -> ref_idx_l0 = 1 (Frame 0 bottom field!)
    f2.se(-4);
    f2.se(2);
    f2.ue(0); // cbp = 0
    f2.ue(1); // MB 1 skipped
    stream.extend_from_slice(&f2.to_annexb_nal(0x41));

    // Field 3: P bottom field of frame 1 (frame_num=1, poc_lsb=3), both MBs skipped
    let mut f3 = Bw::new();
    f3.ue(0);
    f3.ue(0);
    f3.ue(0);
    f3.bits(1, 4); // frame_num = 1
    f3.bit(true);
    f3.bit(true); // bottom field
    f3.bits(3, 4); // poc_lsb = 3
    f3.bit(false);
    f3.bit(false);
    f3.bit(false);
    f3.se(0);
    f3.ue(0);
    f3.se(0);
    f3.se(0);
    f3.ue(2); // skip_run = 2
    stream.extend_from_slice(&f3.to_annexb_nal(0x41));

    stream
}

#[test]
fn time_remap_on_h264_bframes_with_two_aac_tracks_succeeds() {
    // Bar #32 P2 exact scenario: 320x240, 25 fps, 100 frames, H.264 with B-frames + 2 AAC tracks in MP4 and MOV
    let work = WorkDir::new("time-remap-bframes");
    let src_mp4 = work.path("remap_src.mp4");
    let src_mov = work.path("remap_src.mov");
    let video = fx::avc(320, 240, 100, 25, 100, true, 3);
    let tracks = [
        audio("aac", 440., 48000, 1, 4.),
        audio("aac", 880., 48000, 1, 4.),
    ];
    for path in [&src_mp4, &src_mov] {
        fx::movie(path, Some(&video), 25, &tracks, None);
    }

    for (ext, src) in [("mp4", &src_mp4), ("mov", &src_mov)] {
        let out_file = work.path(&format!("remapped_{ext}.mp4"));
        let receipt = work.run_cli_json(&[
            "--time-remap",
            &json!({
                "source": src,
                "output": out_file,
                "speed": 2.0,
                "interpolation": "blend"
            })
            .to_string(),
        ]);
        let frames = receipt["video_frames"].as_u64().unwrap_or(0);
        assert!(
            frames >= 48,
            "expected remapped video_frames >= 48, got {frames}: {receipt}"
        );
        assert_eq!(receipt["audio_tracks"], 2, "{receipt}");
        let tracks = mp4::read_tracks(&out_file).unwrap();
        let video_track = tracks.iter().find(|t| t.is_video()).expect("remapped video");
        assert_eq!(video_track.sizes.len() as u64, frames);
        let audio_tracks: Vec<_> = tracks.iter().filter(|t| t.handler == *b"soun").collect();
        assert_eq!(
            audio_tracks.len(),
            2,
            "both AAC tracks must survive time_remap on {ext}"
        );
    }
}

/// Extract `window_sequence` (2 bits) from a raw AAC-LC SCE/CPE frame header to confirm
/// that the encoded bitstream actually carries `LONG_START_SEQUENCE` (1) and `EIGHT_SHORT_SEQUENCE` (2).
fn aac_frame_window_sequence(raw: &[u8]) -> Option<u8> {
    if raw.len() < 3 {
        return None;
    }
    let read_bits = |bit_off: usize, count: usize| -> u32 {
        let mut v = 0u32;
        for i in 0..count {
            let b = raw[(bit_off + i) >> 3];
            v = (v << 1) | u32::from((b >> (7 - ((bit_off + i) & 7))) & 1);
        }
        v
    };
    let id_syn_ele = read_bits(0, 3);
    match id_syn_ele {
        0 => {
            // SCE: id(3) + tag(4) + global_gain(8) + reserved(1) + window_sequence(2)
            Some(read_bits(16, 2) as u8)
        }
        1 => {
            // CPE: id(3) + tag(4) + common_window(1)
            let common = read_bits(7, 1);
            if common == 1 {
                // ics_info starts immediately: reserved(1) + window_sequence(2)
                Some(read_bits(9, 2) as u8)
            } else {
                // individual_channel_stream: global_gain(8) + reserved(1) + window_sequence(2)
                Some(read_bits(17, 2) as u8)
            }
        }
        _ => None,
    }
}

#[test]
fn aac_lc_all_window_sequences_mp4_trailing_moov_and_adts_decode() {
    let work = WorkDir::new("aac-windows");

    // Build a synthetic WAV with sharp Dirac-like transient bursts interleaved with tonal chords
    // and encode transitions covering ONLY_LONG (0), LONG_START (1),
    // EIGHT_SHORT (2), and LONG_STOP (3)!
    let src_wav = work.path("transient_source.wav");
    {
        let sr = 48_000u32;
        let ch = 2usize;
        let frames = sr as usize; // 1.0 s
        let mut pcm_bytes = Vec::with_capacity(frames * ch * 2);
        for i in 0..frames {
            let t = i as f64 / f64::from(sr);
            // Sharp high-amplitude transient burst every 6000 samples (8 times per second)
            let in_burst = (i % 6000) < 96;
            let base_l = 0.18 * (std::f64::consts::TAU * 440.0 * t).sin()
                + 0.10 * (std::f64::consts::TAU * 1320.0 * t).sin();
            let base_r = 0.18 * (std::f64::consts::TAU * 554.37 * t).sin()
                + 0.10 * (std::f64::consts::TAU * 1661.22 * t).sin();
            let (l, r) = if in_burst {
                let sign = if (i & 1) == 0 { 0.92 } else { -0.92 };
                (sign, -sign)
            } else {
                (base_l, base_r)
            };
            let sl = (l.clamp(-1.0, 1.0) * 32767.0) as i16;
            let sr_s = (r.clamp(-1.0, 1.0) * 32767.0) as i16;
            pcm_bytes.extend_from_slice(&sl.to_le_bytes());
            pcm_bytes.extend_from_slice(&sr_s.to_le_bytes());
        }
        let data_len = pcm_bytes.len() as u32;
        let mut wav = Vec::with_capacity(44 + pcm_bytes.len());
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_len).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&(ch as u16).to_le_bytes());
        wav.extend_from_slice(&sr.to_le_bytes());
        wav.extend_from_slice(&(sr * ch as u32 * 2).to_le_bytes());
        wav.extend_from_slice(&(ch as u16 * 2).to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_len.to_le_bytes());
        wav.extend_from_slice(&pcm_bytes);
        fs::write(&src_wav, wav).unwrap();
    }

    // Encode to trailing-moov M4A, Constrained Baseline + AAC MP4, and ADTS AAC (48 kHz & 44.1 kHz)
    let trailing_m4a = work.path("transient_trailing.m4a");
    fx::movie(
        &trailing_m4a,
        None,
        25,
        &[fx::from_wav(&src_wav, "transient", 48000, 160)],
        None,
    );
    fx::trailing_index(&trailing_m4a);
    let m4a_bytes = fs::read(&trailing_m4a).unwrap();
    assert!(
        find_fourcc_offset(&m4a_bytes, b"moov").unwrap()
            > find_fourcc_offset(&m4a_bytes, b"mdat").unwrap(),
        "M4A should have trailing moov"
    );

    // Inspect raw AAC packets in M4A to confirm window_sequence 1 (LONG_START) & 2 (EIGHT_SHORT) are exercised!
    let m4a_tracks = mp4::read_tracks(&trailing_m4a).unwrap();
    let aac_track = m4a_tracks
        .iter()
        .find(|t| t.handler == *b"soun")
        .expect("M4A audio track");
    let mut m4a_file = fs::File::open(&trailing_m4a).unwrap();
    let aac_packets: Vec<Vec<u8>> = (0..aac_track.sizes.len())
        .map(|i| mp4::read_sample(&mut m4a_file, aac_track, i).unwrap())
        .collect();
    let mut seen_seq = [false; 4];
    for pkt in &aac_packets {
        if let Some(seq) = aac_frame_window_sequence(pkt) {
            if (seq as usize) < 4 {
                seen_seq[seq as usize] = true;
            }
        }
    }
    assert!(
        seen_seq[1] && seen_seq[2] && seen_seq[3],
        "expected AAC stream to contain LONG_START(1), EIGHT_SHORT(2), and LONG_STOP(3), saw {seen_seq:?}"
    );

    let ours_aac_pcm = aac_lc::decode_audio_with_rate(&aac_packets, 2, 48_000)
        .expect("decode AAC stream containing all window sequences");
    let ref_aac_pcm = reference_pcm(&trailing_m4a, 2, 48_000);
    assert_eq!(ours_aac_pcm.len(), aac_packets.len() * 1024 * 2);
    let corr_m4a = best_pcm_correlation(&ours_aac_pcm, &ref_aac_pcm, 4096);
    assert!(
        corr_m4a >= 0.95,
        "AAC-LC all-window-sequences correlation too low: {corr_m4a:.4}"
    );

    // ADTS 44.1 kHz stereo & mono + CLI render to WAV
    let adts_44k = work.path("transient_44k.aac");
    fx::elementary(&adts_44k, &fx::from_wav(&src_wav, "aac", 44100, 128));
    let out_adts_wav = work.path("from_adts.wav");
    let res_adts = work.run_cli_json(&[
        "--render-queue",
        "render",
        &json!({ "source": adts_44k, "output": out_adts_wav }).to_string(),
    ]);
    assert!(res_adts["frames"].as_u64().unwrap() >= 40_000, "{res_adts}");
    let rendered_adts_pcm = reference_pcm(&out_adts_wav, 2, 44_100);
    let ref_adts_pcm = reference_pcm(&adts_44k, 2, 44_100);
    let corr_adts = best_pcm_correlation(&rendered_adts_pcm, &ref_adts_pcm, 4096);
    assert!(corr_adts >= 0.85, "rendered ADTS WAV correlation={corr_adts:.4}");

    // Constrained Baseline H.264 + transient AAC MP4 transcode (Bar #31 D4 & Bar #28)
    let cb_aac_mp4 = work.path("cb_transient_aac.mp4");
    fx::movie(
        &cb_aac_mp4,
        Some(&fx::avc(320, 240, 25, 25, 66, false, 0)),
        25,
        &[fx::from_wav(&src_wav, "aac", 48000, 160)],
        None,
    );
    let cb_out_mp4 = work.path("cb_rendered.mp4");
    let res_cb = work.run_cli_json(&[
        "--render-queue",
        "render",
        &json!({ "source": cb_aac_mp4, "output": cb_out_mp4, "bitrate_kbps": 2000 }).to_string(),
    ]);
    assert_eq!(res_cb["frames"], 25, "{res_cb}");
    assert_rendered_mp4_has_video_and_audio(&cb_out_mp4, 25);
}

#[test]
fn mp2_in_vob_mpg_ts_and_mkv_with_and_without_video_renders_and_extracts() {
    let work = WorkDir::new("mp2-containers");

    // 1. Direct MP2 elementary decode accuracy vs generated PCM oracle
    let raw_mp2 = work.path("tone.mp2");
    let layer_two = audio("mp2", 440., 48000, 2, 0.8);
    fx::elementary(&raw_mp2, &layer_two);
    let mp2_bytes = fs::read(&raw_mp2).unwrap();
    let ours_mp2 = mp2::decode_pcm(&mp2_bytes).expect("decode MP2 elementary");
    assert_eq!((ours_mp2.sample_rate, ours_mp2.channels), (48_000, 2));
    let ref_mp2 = reference_pcm(&raw_mp2, 2, 48_000);
    assert_eq!(ours_mp2.samples.len(), ref_mp2.len());
    let corr_mp2 = best_pcm_correlation(&ours_mp2.samples, &ref_mp2, 1024);
    assert!(
        corr_mp2 >= 0.99,
        "MP2 direct decode correlation too low: {corr_mp2:.4}"
    );

    // 2. Build VOB, MPG, TS, and MKV with video + MP2 audio (Bar #31 D5 & Bar #33 P1)
    let src_vob = work.path("src.vob");
    fx::mpeg(
        &src_vob,
        Some((320, 240, 20, 3)),
        &[audio("mp2", 523.25, 48000, 2, 0.8)],
    );

    let mp2_mpg = work.path("mp2.mpg");
    fx::mpeg(
        &mp2_mpg,
        Some((320, 240, 20, 3)),
        &[audio("mp2", 659.25, 44100, 2, 0.8)],
    );

    let mp2_ts = work.path("mp2.ts");
    fx::mpeg(
        &mp2_ts,
        Some((320, 240, 20, 3)),
        std::slice::from_ref(&layer_two),
    );

    let mp2_mkv = work.path("mp2.mkv");
    fx::matroska(
        &mp2_mkv,
        Some(&fx::avc(320, 240, 20, 25, 100, true, 2)),
        std::slice::from_ref(&layer_two),
        false,
    );

    for (label, src) in [
        ("vob", &src_vob),
        ("mpg", &mp2_mpg),
        ("ts", &mp2_ts),
        ("mkv", &mp2_mkv),
    ] {
        // Render to MP4: video AND re-encoded AAC audio must BOTH be present and non-silent!
        let out_mp4 = work.path(&format!("{label}_out.mp4"));
        let res_mp4 = work.run_cli_json(&[
            "--render-queue",
            "render",
            &json!({ "source": src, "output": out_mp4, "bitrate_kbps": 2500 }).to_string(),
        ]);
        assert_eq!(res_mp4["frames"], 20, "{label} -> mp4: {res_mp4}");
        assert_rendered_mp4_has_video_and_audio(&out_mp4, 20);

        // Extract/render to WAV: MP2 must decode cleanly to non-silent PCM WAV!
        let out_wav = work.path(&format!("{label}_out.wav"));
        let res_wav = work.run_cli_json(&[
            "--render-queue",
            "render",
            &json!({ "source": src, "output": out_wav }).to_string(),
        ]);
        let wav_frames = res_wav["frames"].as_u64().unwrap_or(0);
        assert!(
            wav_frames >= 30_000,
            "{label} -> wav expected >= 30k PCM frames, got {wav_frames}: {res_wav}"
        );
        let wav_pcm = reference_pcm(&out_wav, 2, 48_000);
        let peak = wav_pcm.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
        assert!(peak > 0.05, "{label} -> wav is silent (peak={peak})");
    }

    // 3. Audio-only MP2 in MPG, TS, MKV, and raw MP2 (without video) -> WAV
    let audio_mpg = work.path("audio_only.mpg");
    fx::mpeg(&audio_mpg, None, std::slice::from_ref(&layer_two));
    let audio_ts = work.path("audio_only.ts");
    fx::mpeg(&audio_ts, None, std::slice::from_ref(&layer_two));
    let audio_mkv = work.path("audio_only.mkv");
    fx::matroska(&audio_mkv, None, &[layer_two], false);

    for (label, src) in [
        ("raw_mp2", &raw_mp2),
        ("audio_mpg", &audio_mpg),
        ("audio_ts", &audio_ts),
        ("audio_mkv", &audio_mkv),
    ] {
        let out_wav = work.path(&format!("{label}_extracted.wav"));
        let res = work.run_cli_json(&[
            "--render-queue",
            "render",
            &json!({ "source": src, "output": out_wav }).to_string(),
        ]);
        assert!(
            res["frames"].as_u64().unwrap_or(0) >= 35_000,
            "{label} -> wav: {res}"
        );
    }

    // 4. Unified --pipeline delivery on VOB with MP2 audio preserves soundtrack in output MP4
    let pipeline_out = work.path("pipeline_from_vob.mp4");
    work.run_cli(&[
        "--pipeline",
        src_vob.to_str().unwrap(),
        pipeline_out.to_str().unwrap(),
        "archival-master",
        "--cpu",
    ]);
    assert_rendered_mp4_has_video_and_audio(&pipeline_out, 20);

    // 5. --serve RPC + Watch folder (Bar #31 watch folder source_errors + RPC verification):
    // Drop BOTH H.264 High + AAC MP4 AND MPEG-2 + MP2 VOB into watched directory!
    let watch_work = WorkDir::new("mp2-watch");
    let watch_dir = watch_work.path("incoming_watch");
    fs::create_dir_all(&watch_dir).unwrap();
    let watch_h264 = work.path("prep_watch_high.mp4");
    fx::movie(
        &watch_h264,
        Some(&fx::avc(320, 240, 16, 25, 100, true, 3)),
        25,
        &[audio("aac", 440., 48000, 1, 0.64)],
        None,
    );

    let server = RpcServer::start(&watch_work);
    let started = server.call_tool(
        "render_queue",
        json!({
            "action": "watch_start",
            "directory": watch_dir,
            "settle_ms": 20,
            "poll_ms": 20,
            "workers": 2,
            "max_attempts": 1,
            "presets": [{ "name": "video", "output_suffix": ".rendered.mp4" }]
        }),
    );
    assert_eq!(started["enabled"], true, "{started}");

    fs::copy(&watch_h264, watch_dir.join("dropped_high.mp4")).unwrap();
    fs::copy(&src_vob, watch_dir.join("dropped_mp2.vob")).unwrap();

    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    let mut completed = false;
    while std::time::Instant::now() < deadline {
        let status = server.call_tool("render_queue", json!({ "action": "watch_status" }));
        let errors = status["source_errors"]
            .as_array()
            .cloned()
            .unwrap_or_default();
        assert!(
            errors.is_empty(),
            "watch folder recorded source_errors: {status}"
        );
        if status["queue"]["completed"].as_u64().unwrap_or(0) == 2 {
            completed = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(80));
    }
    let _ = server.call_tool("render_queue", json!({ "action": "watch_stop" }));
    assert!(completed, "watch folder did not finish rendering both dropped files");
    assert_rendered_mp4_has_video_and_audio(&watch_dir.join("dropped_high.rendered.mp4"), 16);
    assert_rendered_mp4_has_video_and_audio(&watch_dir.join("dropped_mp2.rendered.mp4"), 20);
}

fn replace_bytes_exact(haystack: &[u8], needle: &[u8], replacement: &[u8]) -> Vec<u8> {
    assert_eq!(needle.len(), replacement.len());
    let pos = haystack
        .windows(needle.len())
        .position(|w| w == needle)
        .unwrap_or_else(|| panic!("pattern {:02x?} not found", needle));
    let mut out = haystack.to_vec();
    out[pos..pos + needle.len()].copy_from_slice(replacement);
    out
}

fn ebml_vint_size(len: usize) -> Vec<u8> {
    if len < 0x7F {
        vec![0x80 | (len as u8)]
    } else if len < 0x3FFF {
        vec![0x40 | ((len >> 8) as u8), (len & 0xFF) as u8]
    } else {
        vec![
            0x20 | ((len >> 16) as u8),
            ((len >> 8) & 0xFF) as u8,
            (len & 0xFF) as u8,
        ]
    }
}

fn ebml_elem(id: &[u8], body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(id.len() + 4 + body.len());
    out.extend_from_slice(id);
    out.extend_from_slice(&ebml_vint_size(body.len()));
    out.extend_from_slice(body);
    out
}

fn build_audio_mkv(
    codec_id: &str,
    sample_rate: f32,
    output_sample_rate: Option<f32>,
    channels: u8,
    codec_private: Option<&[u8]>,
    frames: &[Vec<u8>],
) -> Vec<u8> {
    // EBML header
    let mut ebml_body = Vec::new();
    ebml_body.extend_from_slice(&ebml_elem(&[0x42, 0x86], &[1]));
    ebml_body.extend_from_slice(&ebml_elem(&[0x42, 0xF7], &[1]));
    ebml_body.extend_from_slice(&ebml_elem(&[0x42, 0xF2], &[4]));
    ebml_body.extend_from_slice(&ebml_elem(&[0x42, 0xF3], &[8]));
    ebml_body.extend_from_slice(&ebml_elem(&[0x42, 0x82], b"matroska"));
    ebml_body.extend_from_slice(&ebml_elem(&[0x42, 0x87], &[4]));
    ebml_body.extend_from_slice(&ebml_elem(&[0x42, 0x85], &[2]));
    let header = ebml_elem(&[0x1A, 0x45, 0xDF, 0xA3], &ebml_body);

    // Info: TimestampScale = 1_000_000 ns
    let info = ebml_elem(
        &[0x15, 0x49, 0xA9, 0x66],
        &ebml_elem(&[0x2A, 0xD7, 0xB1], &1_000_000u32.to_be_bytes()),
    );

    // TrackEntry (Audio)
    let mut audio_el = Vec::new();
    audio_el.extend_from_slice(&ebml_elem(&[0xB5], &sample_rate.to_be_bytes()));
    if let Some(out_sr) = output_sample_rate {
        audio_el.extend_from_slice(&ebml_elem(&[0x78, 0xB5], &out_sr.to_be_bytes()));
    }
    audio_el.extend_from_slice(&ebml_elem(&[0x9F], &[channels]));

    let mut track_entry = Vec::new();
    track_entry.extend_from_slice(&ebml_elem(&[0xD7], &[1]));
    track_entry.extend_from_slice(&ebml_elem(&[0x83], &[2])); // TrackType = audio
    track_entry.extend_from_slice(&ebml_elem(&[0x86], codec_id.as_bytes()));
    if let Some(priv_bytes) = codec_private {
        track_entry.extend_from_slice(&ebml_elem(&[0x63, 0xA2], priv_bytes));
    }
    track_entry.extend_from_slice(&ebml_elem(&[0xE1], &audio_el));
    let tracks = ebml_elem(&[0x16, 0x54, 0xAE, 0x6B], &ebml_elem(&[0xAE], &track_entry));

    // Cluster with SimpleBlocks
    let mut cluster_body = Vec::new();
    cluster_body.extend_from_slice(&ebml_elem(&[0xE7], &[0]));
    for (idx, frame) in frames.iter().enumerate() {
        let pts_ms = ((idx as u64 * 1024 * 1000) / (sample_rate as u64).max(1)) as i16;
        let mut block = Vec::with_capacity(4 + frame.len());
        block.push(0x81); // track 1
        block.extend_from_slice(&pts_ms.to_be_bytes());
        block.push(0x80); // keyframe, no lacing
        block.extend_from_slice(frame);
        cluster_body.extend_from_slice(&ebml_elem(&[0xA3], &block));
    }
    let cluster = ebml_elem(&[0x1F, 0x43, 0xB6, 0x75], &cluster_body);

    let mut seg_body = Vec::new();
    seg_body.extend_from_slice(&info);
    seg_body.extend_from_slice(&tracks);
    seg_body.extend_from_slice(&cluster);
    let segment = ebml_elem(&[0x18, 0x53, 0x80, 0x67], &seg_body);

    let mut out = header;
    out.extend_from_slice(&segment);
    out
}

fn prepend_fill_element_to_aac_frame(frame: &[u8], fill_payload: &[u8]) -> Vec<u8> {
    assert!(!fill_payload.is_empty() && fill_payload.len() < 15);
    let mut bits = Vec::<bool>::with_capacity((frame.len() + fill_payload.len() + 2) * 8);
    let mut push_bits = |val: u32, count: usize| {
        for shift in (0..count).rev() {
            bits.push(((val >> shift) & 1) != 0);
        }
    };
    push_bits(6, 3); // ID_FIL
    push_bits(fill_payload.len() as u32, 4);
    for &b in fill_payload {
        push_bits(u32::from(b), 8);
    }
    for &b in frame {
        push_bits(u32::from(b), 8);
    }
    let mut out = vec![0u8; bits.len().div_ceil(8)];
    for (idx, bit) in bits.into_iter().enumerate() {
        if bit {
            out[idx >> 3] |= 1 << (7 - (idx & 7));
        }
    }
    out
}

fn wrap_adts(frames: &[Vec<u8>], freq_idx: u8, channels: u8) -> Vec<u8> {
    let mut out = Vec::new();
    for frame in frames {
        let len = frame.len() + 7;
        out.extend_from_slice(&[
            0xFF,
            0xF1, // MPEG-4, Layer 0, no CRC
            (1 << 6) | ((freq_idx & 0x0F) << 2) | ((channels >> 2) & 1),
            ((channels & 3) << 6) | (((len >> 11) as u8) & 3),
            ((len >> 3) & 0xFF) as u8,
            (((len & 7) as u8) << 5) | 0x1F,
            0xFC,
        ]);
        out.extend_from_slice(frame);
    }
    out
}

fn tone_db_at(pcm_interleaved: &[f32], channels: usize, sample_rate: f64, freq_hz: f64) -> f64 {
    let total_frames = pcm_interleaved.len() / channels;
    let skip = (total_frames / 5).min(2048);
    let n = total_frames.saturating_sub(skip * 2);
    assert!(n >= 1024, "too few PCM frames ({total_frames}) for DFT");
    let mut re = 0.0f64;
    let mut im = 0.0f64;
    for i in 0..n {
        let s = f64::from(pcm_interleaved[(skip + i) * channels]);
        let phase = std::f64::consts::TAU * freq_hz * (i as f64) / sample_rate;
        re += s * phase.cos();
        im -= s * phase.sin();
    }
    let mag = 2.0 * (re * re + im * im).sqrt() / (n as f64);
    20.0 * mag.max(1e-9).log10()
}

#[test]
fn he_aac_and_he_aac_ps_rejected_cleanly_while_aac_lc_controls_decode() {
    let work = WorkDir::new("he-aac-reject");

    // Generate AAC-LC base tracks (22.05 kHz stereo/mono, 44.1 kHz & 48 kHz controls,
    // plus AAC Main and H.264+AAC MP4).
    let base_22k_st = work.path("base_22k_st.m4a");
    let st = audio("aac", 440., 22050, 2, 0.6).bitrate(64);
    fx::movie(&base_22k_st, None, 25, std::slice::from_ref(&st), None);
    extended_asc(&base_22k_st);
    let base_22k_mono = work.path("base_22k_mono.m4a");
    fx::movie(
        &base_22k_mono,
        None,
        25,
        &[audio("aac", 440., 22050, 1, 0.6).bitrate(32)],
        None,
    );
    extended_asc(&base_22k_mono);
    let aac_main_m4a = work.path("aac_main_44k.m4a");
    fx::movie(
        &aac_main_m4a,
        None,
        25,
        &[audio("main", 440., 44100, 2, 0.6)],
        None,
    );
    let base_22k_mkv = work.path("base_22k_st.mkv");
    fx::matroska(&base_22k_mkv, None, &[st], false);
    let base_video_mp4 = work.path("base_video_22k.mp4");
    fx::movie(
        &base_video_mp4,
        Some(&fx::avc(160, 120, 13, 25, 66, false, 0)),
        25,
        &[audio("aac", 440., 22050, 2, 0.5).bitrate(64)],
        None,
    );
    extended_asc(&base_video_mp4);

    // Extract raw AAC-LC frames from the 22.05 kHz stereo M4A for Matroska and ADTS SBR fixtures.
    let tracks_22k = mp4::read_tracks(&base_22k_st).unwrap();
    let audio_22k = tracks_22k.iter().find(|t| t.handler == *b"soun").unwrap();
    let mut f22 = fs::File::open(&base_22k_st).unwrap();
    let raw_frames_22k: Vec<Vec<u8>> = (0..audio_22k.sizes.len())
        .map(|i| mp4::read_sample(&mut f22, audio_22k, i).unwrap())
        .collect();
    assert!(!raw_frames_22k.is_empty());

    // 1. Explicit hierarchical HE-AAC (ASC AOT 5: 22.05 kHz core -> 44.1 kHz stereo SBR)
    let he_aac_aot5_m4a = work.path("he_aac_aot5.m4a");
    fs::write(
        &he_aac_aot5_m4a,
        replace_bytes_exact(
            &fs::read(&base_22k_st).unwrap(),
            &[0x13, 0x90, 0x56, 0xe5, 0x00],
            &[0x2b, 0x92, 0x08, 0x00, 0x00],
        ),
    )
    .unwrap();

    // 2. Explicit hierarchical HE-AAC v2 (ASC AOT 29: 22.05 kHz mono core -> 44.1 kHz stereo PS)
    let he_aac_aot29_m4a = work.path("he_aac_aot29.m4a");
    fs::write(
        &he_aac_aot29_m4a,
        replace_bytes_exact(
            &fs::read(&base_22k_mono).unwrap(),
            &[0x13, 0x88, 0x56, 0xe5, 0x00],
            &[0xeb, 0x8a, 0x08, 0x00, 0x00],
        ),
    )
    .unwrap();

    // 3. Explicit backward-compatible HE-AAC (ASC AOT 2 + 0x2b7 + extAOT 5 + sbrPresentFlag=1),
    // including GASpecificConfig extensionFlag=1 (1-bit extensionFlag3 shift before 0x2b7)
    let he_aac_backcompat_m4a = work.path("he_aac_backcompat.m4a");
    fs::write(
        &he_aac_backcompat_m4a,
        replace_bytes_exact(
            &fs::read(&base_22k_st).unwrap(),
            &[0x13, 0x90, 0x56, 0xe5, 0x00],
            &[0x13, 0x90, 0x56, 0xe5, 0xa0],
        ),
    )
    .unwrap();
    let he_aac_backcompat_extflag_m4a = work.path("he_aac_backcompat_extflag.m4a");
    fs::write(
        &he_aac_backcompat_extflag_m4a,
        replace_bytes_exact(
            &fs::read(&base_22k_st).unwrap(),
            &[0x13, 0x90, 0x56, 0xe5, 0x00],
            &[0x13, 0x91, 0x2b, 0x72, 0xd0],
        ),
    )
    .unwrap();

    // 4. Matroska A_AAC with AOT 5 and AOT 29 CodecPrivate
    let he_aac_aot5_mkv = work.path("he_aac_aot5.mkv");
    fs::write(
        &he_aac_aot5_mkv,
        replace_bytes_exact(
            &fs::read(&base_22k_mkv).unwrap(),
            &[0x13, 0x90, 0x56, 0xe5, 0x00],
            &[0x2b, 0x92, 0x08, 0x00, 0x00],
        ),
    )
    .unwrap();
    let he_aac_aot29_mkv = work.path("he_aac_aot29.mkv");
    fs::write(
        &he_aac_aot29_mkv,
        build_audio_mkv(
            "A_AAC",
            22050.0,
            Some(44100.0),
            1,
            Some(&[0xeb, 0x8a, 0x08, 0x00, 0x00]),
            &raw_frames_22k,
        ),
    )
    .unwrap();

    // 5. Matroska A_AAC/MPEG4/LC/SBR, A_AAC/MPEG2/LC/SBR, A_AAC/MPEG4/MAIN, and OutputSamplingFrequency doubling
    let he_aac_mpeg4_sbr_mkv = work.path("he_aac_mpeg4_lc_sbr.mkv");
    fs::write(
        &he_aac_mpeg4_sbr_mkv,
        build_audio_mkv(
            "A_AAC/MPEG4/LC/SBR",
            22050.0,
            Some(44100.0),
            2,
            None,
            &raw_frames_22k,
        ),
    )
    .unwrap();
    let he_aac_mpeg2_sbr_mkv = work.path("he_aac_mpeg2_lc_sbr.mkv");
    fs::write(
        &he_aac_mpeg2_sbr_mkv,
        build_audio_mkv(
            "A_AAC/MPEG2/LC/SBR",
            22050.0,
            Some(44100.0),
            2,
            None,
            &raw_frames_22k,
        ),
    )
    .unwrap();
    let aac_main_mkv = work.path("aac_main.mkv");
    fs::write(
        &aac_main_mkv,
        build_audio_mkv("A_AAC/MPEG4/MAIN", 44100.0, None, 2, None, &raw_frames_22k),
    )
    .unwrap();
    let he_aac_doubled_sr_mkv = work.path("he_aac_doubled_sr.mkv");
    fs::write(
        &he_aac_doubled_sr_mkv,
        build_audio_mkv("A_AAC", 22050.0, Some(44100.0), 2, None, &raw_frames_22k),
    )
    .unwrap();
    let he_aac_ch_mismatch_mkv = work.path("he_aac_ch_mismatch.mkv");
    fs::write(
        &he_aac_ch_mismatch_mkv,
        build_audio_mkv(
            "A_AAC",
            22050.0,
            None,
            2,
            Some(&[0x13, 0x88]),
            &raw_frames_22k,
        ),
    )
    .unwrap();

    // 6. Implicit SBR in ADTS (EXT_SBR_DATA = 0xD and EXT_SBR_DATA_CRC = 0xE inside ID_FIL)
    let implicit_sbr_frames: Vec<Vec<u8>> = raw_frames_22k
        .iter()
        .map(|pkt| prepend_fill_element_to_aac_frame(pkt, &[0xD0, 0x00]))
        .collect();
    let implicit_sbr_adts = work.path("he_aac_implicit_sbr.aac");
    fs::write(&implicit_sbr_adts, wrap_adts(&implicit_sbr_frames, 7, 2)).unwrap();

    let implicit_sbr_crc_frames: Vec<Vec<u8>> = raw_frames_22k
        .iter()
        .map(|pkt| prepend_fill_element_to_aac_frame(pkt, &[0xE0, 0x00, 0x00]))
        .collect();
    let implicit_sbr_crc_adts = work.path("he_aac_implicit_sbr_crc.aac");
    fs::write(&implicit_sbr_crc_adts, wrap_adts(&implicit_sbr_crc_frames, 7, 2)).unwrap();

    // Verify all non-AAC-LC inputs fail cleanly through the compiled CLI with no output file created.
    for (label, src) in [
        ("he_aac_aot5_m4a", &he_aac_aot5_m4a),
        ("he_aac_aot29_m4a", &he_aac_aot29_m4a),
        ("he_aac_backcompat_m4a", &he_aac_backcompat_m4a),
        ("he_aac_backcompat_extflag_m4a", &he_aac_backcompat_extflag_m4a),
        ("he_aac_aot5_mkv", &he_aac_aot5_mkv),
        ("he_aac_aot29_mkv", &he_aac_aot29_mkv),
        ("he_aac_mpeg4_lc_sbr_mkv", &he_aac_mpeg4_sbr_mkv),
        ("he_aac_mpeg2_lc_sbr_mkv", &he_aac_mpeg2_sbr_mkv),
        ("aac_main_mkv", &aac_main_mkv),
        ("he_aac_doubled_sr_mkv", &he_aac_doubled_sr_mkv),
        ("he_aac_ch_mismatch_mkv", &he_aac_ch_mismatch_mkv),
        ("implicit_sbr_adts", &implicit_sbr_adts),
        ("implicit_sbr_crc_adts", &implicit_sbr_crc_adts),
        ("aac_main_m4a", &aac_main_m4a),
    ] {
        let out_wav = work.path(&format!("rejected_{label}.wav"));
        let output = work
            .bin()
            .args([
                "--render-queue",
                "render",
                &json!({ "source": src, "output": out_wav }).to_string(),
            ])
            .output()
            .expect("run disc-library");
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            !output.status.success(),
            "{label} must be rejected, but exited 0:\nstdout={stdout}\nstderr={stderr}"
        );
        assert!(
            stderr.contains("Only AAC-LC audio is decodable")
                || stdout.contains("Only AAC-LC audio is decodable"),
            "{label} error should state Only AAC-LC audio is decodable; stdout={stdout} stderr={stderr}"
        );
        assert!(
            !out_wav.exists(),
            "{label} must not write an output WAV file on rejection"
        );
    }

    // 7. H.264 + HE-AAC AOT 5 MP4 rendered to MP4 and delivered via --pipeline must also reject cleanly.
    let he_aac_video_mp4 = work.path("he_aac_video.mp4");
    fs::write(
        &he_aac_video_mp4,
        replace_bytes_exact(
            &fs::read(&base_video_mp4).unwrap(),
            &[0x13, 0x90, 0x56, 0xe5, 0x00],
            &[0x2b, 0x92, 0x08, 0x00, 0x00],
        ),
    )
    .unwrap();
    let rejected_mp4 = work.path("rejected_video.mp4");
    let out_render_mp4 = work
        .bin()
        .args([
            "--render-queue",
            "render",
            &json!({ "source": he_aac_video_mp4, "output": rejected_mp4 }).to_string(),
        ])
        .output()
        .expect("run render mp4");
    assert!(
        !out_render_mp4.status.success(),
        "H.264+HE-AAC MP4 render must fail cleanly"
    );
    assert!(
        !rejected_mp4.exists(),
        "H.264+HE-AAC MP4 render must not leave an output file"
    );
    let rejected_pipe = work.path("rejected_pipeline.mp4");
    let out_pipe = work
        .bin()
        .args([
            "--pipeline",
            he_aac_video_mp4.to_str().unwrap(),
            rejected_pipe.to_str().unwrap(),
            "archival-master",
            "--cpu",
        ])
        .output()
        .expect("run pipeline mp4");
    assert!(
        !out_pipe.status.success(),
        "H.264+HE-AAC --pipeline must fail cleanly"
    );
    assert!(
        !rejected_pipe.exists(),
        "H.264+HE-AAC --pipeline must not leave an output file"
    );

    // 8. Positive AAC-LC controls: M4A & ADTS (mono + stereo, 44.1 & 48 kHz),
    // benign EXT_FILL ADTS, Matroska A_AAC & A_AAC/MPEG4/LC, and multi-tone (440 Hz + 9 kHz) fidelity!
    for (rate, ch) in [(44_100u32, 1usize), (44_100, 2), (48_000, 1), (48_000, 2)] {
        let m4a = work.path(&format!("ctrl_{rate}_{ch}ch.m4a"));
        let control = audio("aac", 440., rate, ch, 0.6);
        fx::movie(&m4a, None, 25, std::slice::from_ref(&control), None);
        let out_m4a_wav = work.path(&format!("ctrl_{rate}_{ch}ch_m4a.wav"));
        let res_m4a = work.run_cli_json(&[
            "--render-queue",
            "render",
            &json!({ "source": m4a, "output": out_m4a_wav }).to_string(),
        ]);
        assert!(res_m4a["frames"].as_u64().unwrap() >= 20_000, "{res_m4a}");
        let got = reference_pcm(&out_m4a_wav, ch, rate);
        let expected = reference_pcm(&m4a, ch, rate);
        let corr = best_pcm_correlation(&got, &expected, 4096);
        assert!(corr >= 0.90, "M4A AAC-LC {rate}Hz {ch}ch corr={corr:.4}");

        let adts = work.path(&format!("ctrl_{rate}_{ch}ch.aac"));
        fx::elementary(&adts, &control);
        let out_adts_wav = work.path(&format!("ctrl_{rate}_{ch}ch_adts.wav"));
        let res_adts = work.run_cli_json(&[
            "--render-queue",
            "render",
            &json!({ "source": adts, "output": out_adts_wav }).to_string(),
        ]);
        assert!(res_adts["frames"].as_u64().unwrap() >= 20_000, "{res_adts}");
        let got_adts = reference_pcm(&out_adts_wav, ch, rate);
        let exp_adts = reference_pcm(&adts, ch, rate);
        let corr_adts = best_pcm_correlation(&got_adts, &exp_adts, 4096);
        assert!(
            corr_adts >= 0.90,
            "ADTS AAC-LC {rate}Hz {ch}ch corr={corr_adts:.4}"
        );
    }

    // Benign EXT_FILL (0x0) fill element in ADTS AAC-LC must still decode cleanly.
    let benign_fill_frames: Vec<Vec<u8>> = raw_frames_22k
        .iter()
        .map(|pkt| prepend_fill_element_to_aac_frame(pkt, &[0x00, 0x00]))
        .collect();
    let benign_fill_adts = work.path("aac_lc_benign_fill.aac");
    fs::write(&benign_fill_adts, wrap_adts(&benign_fill_frames, 7, 2)).unwrap();
    let out_benign = work.path("aac_lc_benign_fill.wav");
    let res_benign = work.run_cli_json(&[
        "--render-queue",
        "render",
        &json!({ "source": benign_fill_adts, "output": out_benign }).to_string(),
    ]);
    assert!(res_benign["frames"].as_u64().unwrap() >= 10_000, "{res_benign}");

    // Matroska A_AAC (with sbrPresentFlag=0 CodecPrivate) and legacy A_AAC/MPEG4/LC controls must succeed.
    let out_mkv_a_aac = work.path("ctrl_mkv_a_aac.wav");
    let res_mkv_a_aac = work.run_cli_json(&[
        "--render-queue",
        "render",
        &json!({ "source": base_22k_mkv, "output": out_mkv_a_aac }).to_string(),
    ]);
    assert!(res_mkv_a_aac["frames"].as_u64().unwrap() >= 10_000, "{res_mkv_a_aac}");

    let mkv_mpeg4_lc = work.path("ctrl_mkv_mpeg4_lc.mkv");
    fs::write(
        &mkv_mpeg4_lc,
        build_audio_mkv("A_AAC/MPEG4/LC", 22050.0, None, 2, None, &raw_frames_22k),
    )
    .unwrap();
    let out_mkv_lc = work.path("ctrl_mkv_mpeg4_lc.wav");
    let res_mkv_lc = work.run_cli_json(&[
        "--render-queue",
        "render",
        &json!({ "source": mkv_mpeg4_lc, "output": out_mkv_lc }).to_string(),
    ]);
    assert!(res_mkv_lc["frames"].as_u64().unwrap() >= 10_000, "{res_mkv_lc}");

    // Multi-tone 44.1 kHz stereo AAC-LC control (440 Hz + 9 kHz): both tones strongly retained.
    let multitone_m4a = work.path("multitone_aac_lc_44k.m4a");
    let mut multi = audio("aac", 440., 44100, 2, 0.8).bitrate(192);
    multi.pcm.samples = media_oracle::interleaved(
        &media_oracle::tone_samples(&[440., 9000.], 44100, 0.8, 0.5),
        2,
    );
    fx::movie(&multitone_m4a, None, 25, &[multi], None);
    let out_mt_wav = work.path("multitone_aac_lc_44k.wav");
    let res_mt = work.run_cli_json(&[
        "--render-queue",
        "render",
        &json!({ "source": multitone_m4a, "output": out_mt_wav }).to_string(),
    ]);
    assert!(res_mt["frames"].as_u64().unwrap() >= 30_000, "{res_mt}");
    let mt_pcm = reference_pcm(&out_mt_wav, 2, 44_100);
    let db_440 = tone_db_at(&mt_pcm, 2, 44_100.0, 440.0);
    let db_9k = tone_db_at(&mt_pcm, 2, 44_100.0, 9_000.0);
    let db_noise = tone_db_at(&mt_pcm, 2, 44_100.0, 3_500.0);
    assert!(
        db_440 > db_noise + 35.0 && db_9k > db_noise + 35.0,
        "AAC-LC multi-tone control must retain both 440 Hz ({db_440:.1} dB) and 9 kHz ({db_9k:.1} dB) well above floor ({db_noise:.1} dB)"
    );
}

/// Write a depth-aware PCM WAV whose channels each carry a distinct sine, so
/// a misrouted or swapped channel shows up as the wrong frequency content.
fn write_alac_tone_wav(path: &Path, rate: u32, channels: usize, frames: usize, depth: u16) {
    let full_scale = if depth == 16 { 32_767.0f64 } else { 8_388_607.0 };
    let samples: Vec<i32> = (0..frames)
        .flat_map(|i| {
            let t = i as f64 / f64::from(rate);
            (0..channels).map(move |c| {
                let freq = 331.0 + 211.0 * f64::from(c as u32);
                ((2.0 * std::f64::consts::PI * freq * t).sin() * 0.6 * full_scale).round() as i32
            })
        })
        .collect();
    let sample_bytes = usize::from(depth / 8);
    let block_align = (sample_bytes * channels) as u16;
    let data_bytes = (samples.len() * sample_bytes) as u32;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&(channels as u16).to_le_bytes());
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&(rate * u32::from(block_align)).to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&depth.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for s in &samples {
        let bytes = s.to_le_bytes();
        out.extend_from_slice(&bytes[..sample_bytes]);
    }
    fs::write(path, out).unwrap();
}

#[test]
fn alac_decode_matches_the_generated_oracle_across_layouts_and_depths() {
    let rate = 48_000u32;
    // Twelve thousand frames are two full 4096-sample ALAC frames plus a
    // short trailing frame, exercising both the cookie frame length and the
    // per-packet sample count paths.
    let frames = 12_000usize;
    for (channels, depth) in [
        (1, 16),
        (2, 16),
        (6, 16),
        (8, 16),
        (1, 24),
        (2, 24),
        (6, 24),
        (8, 24),
    ] {
        let tag = format!("alac-{channels}ch-{depth}bit");
        let work = WorkDir::new(&tag);
        let wav = work.path("tone.wav");
        write_alac_tone_wav(&wav, rate, channels, frames, depth);
        let m4a = work.path("tone.m4a");
        let oracle = alac_fixture(&wav, &m4a, channels, depth, rate);

        let tracks = mp4::read_tracks(&m4a).expect("read_tracks");
        let track = tracks.iter().find(|t| t.is_audio()).expect("audio track");
        assert_eq!(track.codec, "alac", "unexpected codec {}", track.codec);
        assert!(
            !track.alac_cookie.is_empty(),
            "ALAC track lost its magic cookie for {tag}"
        );
        let mut file = fs::File::open(&m4a).unwrap();
        let mut packets = Vec::with_capacity(track.sizes.len());
        for idx in 0..track.sizes.len() {
            packets.push(mp4::read_sample(&mut file, track, idx).expect("read_sample"));
        }
        let pcm =
            disc_library::audio_codecs::alac::decode_alac_packets(&track.alac_cookie, &packets)
                .unwrap_or_else(|e| panic!("ALAC decode failed for {tag}: {e}"));
        assert_eq!(pcm.sample_rate, rate, "sample rate mismatch for {tag}");
        assert_eq!(pcm.channels, channels, "channel count mismatch for {tag}");
        assert_eq!(
            pcm.samples.len(),
            oracle.len(),
            "decoder and source disagree on decoded length for {tag}"
        );
        let max_diff = pcm
            .samples
            .iter()
            .zip(oracle.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(
            max_diff, 0.0,
            "ALAC decode diverges from the generated oracle for {tag} (max |diff| = {max_diff:e})"
        );
    }
}
