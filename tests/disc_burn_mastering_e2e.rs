//! End-to-End Optical Disc Burn & Mastering tests covering all mastering paths,
//! codec fidelity, legal format compliance, CLI + `--serve` MCP RPC parity,
//! settings persistence, R5 anti-spoofing, and honest hardware-burn errors.

use disc_library::disc_mastering::cdda::{CDDA_FRAME_BYTES, CDDA_SAMPLE_RATE};
use disc_library::disc_mastering::dvd_author::{build_mpeg2_es, DvdAspect, DvdAudioCoding};
use disc_library::disc_mastering::iso_udf::{
    append_iso_session, sha256_file, verify_iso_image, write_iso_image, DiscFilesystem,
    ImageInputEntry, ImagePayload, IsoImageSpec, SECTOR_SIZE,
};
use disc_library::disc_mastering::mp3_cd::{encode_stereo_44k1_to_mp3, verify_mp3_bytes};
use disc_library::disc_mastering::mp3_dec::decode_mp3_bytes;
use disc_library::hevc_av1::{
    build_hvcc, insert_emulation_prevention, HevcConfiguration, NalArray, ProfileTierLevel,
    PICTURE_PARAMETER_SET, SEQUENCE_PARAMETER_SET, VIDEO_PARAMETER_SET,
};
use disc_library::media_pipeline::aac::AacEncoder;
use disc_library::media_pipeline::aac_lc;
use disc_library::media_pipeline::compute::ComputeTopology;
use disc_library::media_pipeline::h264::{
    compute_psnr_db, BaselineH264Decoder, H264EncoderConfig, RateControlMode, RealH264Encoder,
};
use disc_library::media_pipeline::mp4::{AudioTrackSpec, Mp4Writer};
use disc_library::media_pipeline::mpeg2;
use disc_library::media_pipeline::scale::{rescale_yuv420p, Resampler};
use disc_library::media_pipeline::types::MediaTags;
use disc_library::media_pipeline::types::MemoryPolicy;
use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

static SEQ: AtomicU64 = AtomicU64::new(0);

struct Scratch {
    dir: PathBuf,
}

impl Scratch {
    fn new(label: &str) -> Self {
        let id = SEQ.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir()
            .join("disc-mastering-e2e")
            .join(format!("{label}-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create scratch dir");
        Self { dir }
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn has_tool(name: &str, arg: &str) -> bool {
    Command::new(name)
        .arg(arg)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

fn has_ffmpeg_encoder(enc: &str) -> bool {
    Command::new("ffmpeg")
        .args(["-hide_banner", "-encoders"])
        .output()
        .is_ok_and(|o| o.status.success() && String::from_utf8_lossy(&o.stdout).contains(enc))
}

fn has_gst_element(elem: &str) -> bool {
    Command::new("gst-inspect-1.0")
        .arg(elem)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

fn bin_cmd(data: &Path) -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    c.env("DISC_LIBRARY_DATA", data);
    c.env("CUDA_VISIBLE_DEVICES", "");
    c
}

fn cli_json(data: &Path, args: &[&str]) -> Value {
    let out = bin_cmd(data).args(args).output().expect("run disc-library");
    assert!(
        out.status.success(),
        "CLI failed for {args:?}:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap_or_else(|e| {
        panic!(
            "CLI output not JSON ({e}): {}",
            String::from_utf8_lossy(&out.stdout)
        )
    })
}

struct RpcServer {
    child: Child,
    port: u16,
    token: String,
}

impl RpcServer {
    fn start(data: &Path) -> Self {
        fs::create_dir_all(data).unwrap();
        let mut settings = [""; 11];
        settings[9] = "true";
        fs::write(data.join("settings"), settings.join("\n")).unwrap();
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let mut child = bin_cmd(data)
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn --serve");
        let mut ready = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut ready)
            .unwrap();
        assert!(ready.contains("/mcp"), "unexpected --serve banner: {ready}");
        let token = fs::read_to_string(data.join("server.key"))
            .unwrap()
            .trim()
            .to_owned();
        Self { child, port, token }
    }

    fn request(&self, payload: Value) -> Value {
        let body = payload.to_string();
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
        let mut raw = String::new();
        stream.read_to_string(&mut raw).unwrap();
        let (_, json_body) = raw.split_once("\r\n\r\n").expect("HTTP response body");
        serde_json::from_str(json_body).expect("JSON-RPC response")
    }

    fn call_tool_raw(&self, name: &str, args: Value) -> Value {
        self.request(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": name,
                "arguments": args
            }
        }))
    }

    fn call_disc_mastering(&self, args: Value) -> Value {
        let env = self.call_tool_raw("disc_mastering", args);
        assert!(env.get("error").is_none(), "JSON-RPC error: {env}");
        let text = env["result"]["content"][0]["text"]
            .as_str()
            .unwrap_or_else(|| panic!("missing tool result text: {env}"));
        assert_ne!(
            env["result"]["isError"],
            json!(true),
            "disc_mastering RPC tool returned error: {text}"
        );
        serde_json::from_str(text).expect("parse disc_mastering RPC JSON")
    }

    fn call_disc_mastering_err(&self, args: Value) -> String {
        let env = self.call_tool_raw("disc_mastering", args);
        if let Some(err_obj) = env.get("error") {
            return err_obj.to_string();
        }
        assert_eq!(
            env["result"]["isError"],
            json!(true),
            "expected disc_mastering RPC error, got success: {env}"
        );
        env["result"]["content"][0]["text"]
            .as_str()
            .unwrap_or("")
            .to_owned()
    }
}

impl Drop for RpcServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

// ---------------------------------------------------------------------------
// Deterministic pure-Rust audio, video, FLAC, MP4, HEVC, and MPEG-2 PS builders
// ---------------------------------------------------------------------------

fn write_tone_wav(path: &Path, sample_rate: u32, channels: u16, freq_hz: f64, duration_ms: u64) {
    let frames = ((u64::from(sample_rate) * duration_ms) / 1000).max(16) as usize;
    let data_bytes = (frames * usize::from(channels) * 2) as u32;
    let mut buf = Vec::with_capacity(44 + data_bytes as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    buf.extend_from_slice(b"WAVEfmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&channels.to_le_bytes());
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&(sample_rate * u32::from(channels) * 2).to_le_bytes());
    buf.extend_from_slice(&(channels * 2).to_le_bytes());
    buf.extend_from_slice(&16u16.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());

    for i in 0..frames {
        let t = (i as f64) / f64::from(sample_rate);
        let sample_l = ((2.0 * std::f64::consts::PI * freq_hz * t).sin() * 20_000.0) as i16;
        let sample_r =
            ((2.0 * std::f64::consts::PI * (freq_hz * 1.25) * t).sin() * 18_000.0) as i16;
        if channels == 1 {
            buf.extend_from_slice(&sample_l.to_le_bytes());
        } else {
            buf.extend_from_slice(&sample_l.to_le_bytes());
            buf.extend_from_slice(&sample_r.to_le_bytes());
        }
    }
    fs::write(path, buf).expect("write wav");
}

fn write_mono_pure_sine_wav(
    path: &Path,
    sample_rate: u32,
    freq_hz: f64,
    amp: f64,
    duration_ms: u64,
) -> Vec<i16> {
    let frames = ((u64::from(sample_rate) * duration_ms) / 1000).max(16) as usize;
    let data_bytes = (frames * 2) as u32;
    let mut buf = Vec::with_capacity(44 + data_bytes as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    buf.extend_from_slice(b"WAVEfmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    buf.extend_from_slice(&2u16.to_le_bytes());
    buf.extend_from_slice(&16u16.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());
    let mut out = Vec::with_capacity(frames);
    for i in 0..frames {
        let t = (i as f64) / f64::from(sample_rate);
        let s = ((2.0 * std::f64::consts::PI * freq_hz * t).sin() * amp).round() as i16;
        out.push(s);
        buf.extend_from_slice(&s.to_le_bytes());
    }
    fs::write(path, buf).expect("write mono wav");
    out
}

/// Write a real 16-bit FLAC file (uses `ffmpeg`/`gst-launch-1.0` when available, otherwise pure-Rust verbatim FLAC).
fn write_flac_from_wav(wav_path: &Path, flac_path: &Path, depth_24: bool) {
    if has_tool("ffmpeg", "-version") {
        let mut args = vec![
            "-y",
            "-v",
            "error",
            "-i",
            wav_path.to_str().unwrap(),
            "-c:a",
            "flac",
        ];
        if depth_24 {
            args.extend_from_slice(&["-sample_fmt", "s32"]);
        }
        args.push(flac_path.to_str().unwrap());
        let st = Command::new("ffmpeg").args(&args).status().unwrap();
        assert!(st.success(), "ffmpeg flac encode failed");
        return;
    }
    if !depth_24 && has_tool("gst-launch-1.0", "--version") && has_gst_element("flacenc") {
        let st = Command::new("gst-launch-1.0")
            .args([
                "-q",
                "filesrc",
                &format!("location={}", wav_path.display()),
                "!",
                "wavparse",
                "!",
                "flacenc",
                "!",
                "filesink",
                &format!("location={}", flac_path.display()),
            ])
            .status()
            .unwrap();
        assert!(st.success(), "gst flacenc failed");
        return;
    }
    // Pure-Rust fallback: write a spec-compliant verbatim 16-bit FLAC file.
    let wav = fs::read(wav_path).unwrap();
    let channels = u16::from_le_bytes([wav[22], wav[23]]) as usize;
    let sr = u32::from_le_bytes([wav[24], wav[25], wav[26], wav[27]]);
    let pcm_bytes = &wav[44..];
    let samples: Vec<i16> = pcm_bytes
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect();
    let total_frames = samples.len() / channels;
    write_pure_rust_flac(flac_path, &samples, sr, channels, total_frames);
}

fn flac_crc8(data: &[u8]) -> u8 {
    let mut crc = 0u8;
    for &b in data {
        crc ^= b;
        for _ in 0..8 {
            crc = if (crc & 0x80) != 0 {
                (crc << 1) ^ 0x07
            } else {
                crc << 1
            };
        }
    }
    crc
}

fn flac_crc16(data: &[u8]) -> u16 {
    let mut crc = 0u16;
    for &b in data {
        crc ^= u16::from(b) << 8;
        for _ in 0..8 {
            crc = if (crc & 0x8000) != 0 {
                (crc << 1) ^ 0x8005
            } else {
                crc << 1
            };
        }
    }
    crc
}

fn write_pure_rust_flac(
    path: &Path,
    interleaved: &[i16],
    sr: u32,
    channels: usize,
    total_frames: usize,
) {
    let mut out = Vec::new();
    out.extend_from_slice(b"fLaC");
    // STREAMINFO (last metadata block = 0x80, length = 34)
    out.push(0x80);
    out.extend_from_slice(&[0x00, 0x00, 34]);
    let block_size = 1152u16;
    out.extend_from_slice(&block_size.to_be_bytes());
    out.extend_from_slice(&block_size.to_be_bytes());
    out.extend_from_slice(&[0u8; 6]); // min/max frame size unknown
    let sr_ch_bps_tot: u64 = (u64::from(sr) << 44)
        | (u64::from((channels - 1) as u32) << 41)
        | (15u64 << 36) // 16-bit
        | (total_frames as u64 & 0x000F_FFFF_FFFF);
    out.extend_from_slice(&sr_ch_bps_tot.to_be_bytes());
    out.extend_from_slice(&[0u8; 16]); // MD5 zeroed (allowed by FLAC spec)

    let sr_code: u8 = match sr {
        44_100 => 9,
        48_000 => 10,
        _ => 12,
    };
    let mut frame_num = 0u32;
    let mut pos = 0usize;
    while pos < total_frames {
        let bs = (total_frames - pos).min(usize::from(block_size));
        let start = out.len();
        out.push(0xFF);
        out.push(0xF8); // fixed blocksize sync
        let bs_code: u8 = if bs == 1152 { 0x03 } else { 0x07 };
        out.push((bs_code << 4) | sr_code);
        let ch_assign = ((channels - 1) as u8) << 4;
        out.push(ch_assign | (4 << 1)); // 16-bit
                                        // UTF-8 coded frame_num
        if frame_num < 0x80 {
            out.push(frame_num as u8);
        } else if frame_num < 0x800 {
            out.push(0xC0 | ((frame_num >> 6) as u8));
            out.push(0x80 | ((frame_num & 0x3F) as u8));
        } else {
            out.push(0xE0 | ((frame_num >> 12) as u8));
            out.push(0x80 | (((frame_num >> 6) & 0x3F) as u8));
            out.push(0x80 | ((frame_num & 0x3F) as u8));
        }
        if bs_code == 0x07 {
            out.extend_from_slice(&((bs - 1) as u16).to_be_bytes());
        }
        let crc8 = flac_crc8(&out[start..]);
        out.push(crc8);
        for ch in 0..channels {
            out.push(0x02); // SUBFRAME_VERBATIM (0_000001_0)
            for i in 0..bs {
                let s = interleaved[(pos + i) * channels + ch];
                out.extend_from_slice(&s.to_be_bytes());
            }
        }
        let crc16 = flac_crc16(&out[start..]);
        out.extend_from_slice(&crc16.to_be_bytes());
        pos += bs;
        frame_num += 1;
    }
    fs::write(path, out).expect("write pure-rust flac");
}

fn write_mpeg2_sample(path: &Path) {
    let bytes = build_mpeg2_es(160, 112, DvdAspect::Ratio16x9, 90, 140);
    fs::write(path, bytes).expect("write m2v");
}

/// Generate real animated colorful SMPTE-bar + diagonal-gradient + moving-box YUV420p frames.
fn generate_test_pattern_yuv420p(
    w: usize,
    h: usize,
    count: usize,
) -> Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    let cw = w / 2;
    let ch = h / 2;
    let bar_yuv: [(u8, u8, u8); 7] = [
        (235, 128, 128), // white
        (210, 16, 146),  // yellow
        (170, 166, 16),  // cyan
        (145, 54, 34),   // green
        (106, 202, 222), // magenta
        (81, 90, 240),   // red
        (41, 240, 110),  // blue
    ];
    let mut frames = Vec::with_capacity(count);
    for f in 0..count {
        let mut y = vec![16u8; w * h];
        let mut u = vec![128u8; cw * ch];
        let mut v = vec![128u8; cw * ch];
        let bx = ((f * 9) % (w.saturating_sub(32).max(1))) as usize;
        let by = ((f * 5) % (h.saturating_sub(24).max(1))) as usize;
        for py in 0..h {
            for px in 0..w {
                let idx = ((px * 7) / w.max(1)).min(6);
                let (mut ly, _, _) = bar_yuv[idx];
                if py > (h * 2) / 3 {
                    ly = (24 + ((px + f * 7) * 200 / w.max(1)) % 200) as u8;
                }
                if px >= bx && px < bx + 32 && py >= by && py < by + 24 {
                    ly = if ((px + py) / 4) % 2 == 0 { 235 } else { 20 };
                }
                y[py * w + px] = ly;
            }
        }
        for cy in 0..ch {
            let py = cy * 2;
            for cx in 0..cw {
                let px = cx * 2;
                let idx = ((px * 7) / w.max(1)).min(6);
                let (_, lu, lv) = bar_yuv[idx];
                u[cy * cw + cx] = if py > (h * 2) / 3 { 128 } else { lu };
                v[cy * cw + cx] = if py > (h * 2) / 3 { 128 } else { lv };
            }
        }
        frames.push((y, u, v));
    }
    frames
}

/// Author a real native H.264 MP4 (Baseline, Main/CABAC, or High/CABAC + B-frames) + 48 kHz AAC-LC audio,
/// returning the exact source YUV420p frames so callers can assert real decoded PSNR!
#[allow(clippy::too_many_arguments)]
fn write_native_h264_mp4(
    path: &Path,
    w: usize,
    h: usize,
    fps: u32,
    num_frames: usize,
    use_cabac: bool,
    b_frames: u8,
    freq_hz: f64,
) -> Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    let src_frames = generate_test_pattern_yuv420p(w, h, num_frames);
    let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let bitrate_kbps = (((w * h * fps as usize) / 35) as u32).max(2_000);
    let cfg = H264EncoderConfig {
        rate_control: RateControlMode::Cqp { qp: 18 },
        keyframe_interval: 12,
        use_cabac,
        b_frames,
        ..H264EncoderConfig::new(w, h, fps, bitrate_kbps)
    };
    let mut enc = RealH264Encoder::with_config(cfg);
    let mut coded = Vec::with_capacity(num_frames);
    let frame_us = 1_000_000u64 / u64::from(fps.max(1));
    for (idx, (y, u, v)) in src_frames.iter().enumerate() {
        let mut batch = enc.encode_picture(&topo, y, u, v, (idx as u64) * frame_us, idx == 0);
        coded.append(&mut batch);
    }
    coded.extend(enc.flush_pictures(&topo));
    assert_eq!(
        coded.len(),
        num_frames,
        "native H.264 encoder must emit all frames"
    );

    let mut mux = Mp4Writer::create(path, w as u32, h as u32, fps, &MediaTags::default(), &[])
        .expect("create Mp4Writer");
    mux.set_video_config(enc.avcc_record());

    // Add real 48 kHz stereo AAC-LC sine tone matching exact video duration!
    let dur_s = (num_frames as f64) / f64::from(fps.max(1));
    let total_audio_samples = ((dur_s * 48_000.0).round() as usize).max(2048);
    let mut pcm_i16 = Vec::with_capacity(total_audio_samples * 2);
    for i in 0..total_audio_samples {
        let t = (i as f64) / 48_000.0;
        let l = ((2.0 * std::f64::consts::PI * freq_hz * t).sin() * 18_000.0).round() as i16;
        let r =
            ((2.0 * std::f64::consts::PI * (freq_hz * 1.25) * t).sin() * 16_000.0).round() as i16;
        pcm_i16.push(l);
        pcm_i16.push(r);
    }
    let aac_enc = AacEncoder::new(48_000, 2, 192);
    let asc = aac_enc.audio_specific_config();
    let audio_track = mux.add_audio(AudioTrackSpec::aac("English", *b"eng", 48_000, 2, asc));
    let aac_frames = aac_enc.encode_pcm(&pcm_i16, 0);

    for (decode_idx, (cf, _)) in coded.iter().enumerate() {
        let display_idx = ((cf.pts_us + frame_us / 2) / frame_us) as i32;
        let ctts = display_idx - (decode_idx as i32) + i32::from(b_frames);
        mux.write_video_sample_at(&cf.avcc_sample, cf.keyframe, ctts)
            .expect("write H.264 video sample");
    }
    for af in &aac_frames {
        mux.write_audio_sample(audio_track, &af.data)
            .expect("write AAC audio sample");
    }
    mux.finish().expect("finish native H.264 MP4");
    src_frames
}

/// Minimal ITU-T H.265 Main Profile 8-bit 4:2:0 Intra CABAC bitstream generator (non-PCM, CTU=16,
/// conformance crop window, real DCT-16 DC residuals) wrapped in a real `hvc1`/`hvcC` MP4!
mod hevc_fixture {
    use super::*;

    struct BitWriter {
        bytes: Vec<u8>,
        pos: usize,
    }
    impl BitWriter {
        fn new() -> Self {
            Self {
                bytes: Vec::new(),
                pos: 0,
            }
        }
        fn bit(&mut self, b: bool) {
            if self.pos % 8 == 0 {
                self.bytes.push(0);
            }
            if b {
                let last = self.bytes.len() - 1;
                self.bytes[last] |= 1 << (7 - (self.pos & 7));
            }
            self.pos += 1;
        }
        fn bits(&mut self, n: usize, v: u64) {
            for i in (0..n).rev() {
                self.bit(((v >> i) & 1) != 0);
            }
        }
        fn ue(&mut self, v: u32) {
            let code = v + 1;
            let w = 32 - code.leading_zeros() as usize;
            for _ in 1..w {
                self.bit(false);
            }
            self.bits(w, u64::from(code));
        }
        fn se(&mut self, v: i32) {
            let code = if v <= 0 {
                (-v as u32) * 2
            } else {
                (v as u32) * 2 - 1
            };
            self.ue(code);
        }
        fn byte_align_one(&mut self) {
            self.bit(true);
            while self.pos % 8 != 0 {
                self.bit(false);
            }
        }
        fn rbsp_trailing(&mut self) -> Vec<u8> {
            self.byte_align_one();
            self.bytes.clone()
        }
    }

    const RANGE_LPS: [[u16; 4]; 64] = [
        [128, 176, 208, 240],
        [128, 167, 197, 227],
        [128, 158, 187, 216],
        [123, 150, 178, 205],
        [116, 142, 169, 195],
        [111, 135, 160, 185],
        [105, 128, 152, 175],
        [100, 122, 144, 166],
        [95, 116, 137, 158],
        [90, 110, 130, 150],
        [85, 104, 123, 142],
        [81, 99, 117, 135],
        [77, 94, 111, 128],
        [73, 89, 105, 122],
        [69, 85, 100, 116],
        [66, 80, 95, 110],
        [62, 76, 90, 104],
        [59, 72, 86, 99],
        [56, 69, 81, 94],
        [53, 65, 77, 89],
        [51, 62, 73, 85],
        [48, 59, 69, 80],
        [46, 56, 66, 76],
        [43, 53, 63, 72],
        [41, 50, 59, 69],
        [39, 48, 56, 65],
        [37, 45, 54, 62],
        [35, 43, 51, 59],
        [33, 41, 48, 56],
        [32, 39, 46, 53],
        [30, 37, 43, 50],
        [29, 35, 41, 48],
        [27, 33, 39, 45],
        [26, 31, 37, 43],
        [24, 30, 35, 41],
        [23, 28, 33, 39],
        [22, 27, 32, 37],
        [21, 26, 30, 35],
        [20, 24, 29, 33],
        [19, 23, 27, 31],
        [18, 22, 26, 30],
        [17, 21, 25, 28],
        [16, 20, 23, 27],
        [15, 19, 22, 25],
        [14, 18, 21, 24],
        [14, 17, 20, 23],
        [13, 16, 19, 22],
        [12, 15, 18, 21],
        [12, 14, 17, 20],
        [11, 14, 16, 19],
        [11, 13, 15, 18],
        [10, 12, 15, 17],
        [10, 12, 14, 16],
        [9, 11, 13, 15],
        [9, 11, 12, 14],
        [8, 10, 12, 14],
        [8, 9, 11, 13],
        [7, 9, 11, 12],
        [7, 9, 10, 12],
        [7, 8, 10, 11],
        [6, 8, 9, 11],
        [6, 7, 9, 10],
        [6, 7, 8, 9],
        [2, 2, 2, 2],
    ];
    const TRANS_LPS: [u8; 64] = [
        0, 0, 1, 2, 2, 4, 4, 5, 6, 7, 8, 9, 9, 11, 11, 12, 13, 13, 15, 15, 16, 16, 18, 18, 19, 19,
        21, 21, 22, 22, 23, 24, 24, 25, 26, 26, 27, 27, 28, 29, 29, 30, 30, 30, 31, 32, 32, 33, 33,
        33, 34, 34, 35, 35, 35, 36, 36, 36, 37, 37, 37, 38, 38, 63,
    ];
    const TRANS_MPS: [u8; 64] = [
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
        26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48,
        49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 62, 63,
    ];

    struct CabacEnc {
        low: u32,
        range: u16,
        outstanding: usize,
        first_bit: bool,
        bits: BitWriter,
    }
    impl CabacEnc {
        fn new() -> Self {
            Self {
                low: 0,
                range: 510,
                outstanding: 0,
                first_bit: true,
                bits: BitWriter::new(),
            }
        }
        fn put_bit(&mut self, b: bool) {
            if self.first_bit {
                self.first_bit = false;
            } else {
                self.bits.bit(b);
            }
            while self.outstanding > 0 {
                self.bits.bit(!b);
                self.outstanding -= 1;
            }
        }
        fn renorm(&mut self) {
            while self.range < 256 {
                if self.low < 256 {
                    self.put_bit(false);
                } else if self.low >= 512 {
                    self.low -= 512;
                    self.put_bit(true);
                } else {
                    self.low -= 256;
                    self.outstanding += 1;
                }
                self.range <<= 1;
                self.low <<= 1;
            }
        }
        fn init_ctx(init_val: u8, qp: i32) -> (u8, u8) {
            let slope = i32::from(init_val >> 4) * 5 - 45;
            let offset = (i32::from(init_val & 15) << 3) - 16;
            let pre = (((slope * qp) >> 4) + offset).clamp(1, 126);
            if pre <= 63 {
                ((63 - pre) as u8, 0)
            } else {
                ((pre - 64) as u8, 1)
            }
        }
        fn bin(&mut self, ctx: &mut (u8, u8), b: u8) {
            let q = usize::from((self.range >> 6) & 3);
            let r_lps = RANGE_LPS[usize::from(ctx.0)][q];
            self.range -= r_lps;
            if b != ctx.1 {
                self.low += u32::from(self.range);
                self.range = r_lps;
                if ctx.0 == 0 {
                    ctx.1 ^= 1;
                }
                ctx.0 = TRANS_LPS[usize::from(ctx.0)];
            } else {
                ctx.0 = TRANS_MPS[usize::from(ctx.0)];
            }
            self.renorm();
        }
        fn bypass(&mut self, b: u8) {
            self.low <<= 1;
            if b != 0 {
                self.low += u32::from(self.range);
            }
            if self.low >= 1024 {
                self.put_bit(true);
                self.low -= 1024;
            } else if self.low < 512 {
                self.put_bit(false);
            } else {
                self.low -= 512;
                self.outstanding += 1;
            }
        }
        fn terminate(&mut self, b: u8) {
            self.range -= 2;
            if b != 0 {
                self.low += u32::from(self.range);
                self.range = 2;
                self.renorm();
                self.put_bit(((self.low >> 9) & 1) != 0);
                self.bits.bits(2, u64::from(((self.low >> 7) & 3) | 1));
                while self.bits.pos % 8 != 0 {
                    self.bits.bit(false);
                }
            } else {
                self.renorm();
            }
        }
    }

    fn nal(unit_type: u8, rbsp: &[u8]) -> Vec<u8> {
        let mut out = vec![unit_type << 1, 1];
        out.extend_from_slice(&insert_emulation_prevention(rbsp));
        out
    }

    fn build_hevc_vps() -> Vec<u8> {
        let mut w = BitWriter::new();
        w.bits(4, 0);
        w.bits(2, 3);
        w.bits(6, 0);
        w.bits(3, 0);
        w.bit(true);
        w.bits(16, 0xFFFF);
        w.bits(2 + 1, 0);
        w.bits(5, 1); // Main profile
        w.bits(32, 0);
        w.bits(48, 0);
        w.bits(8, 93); // Level 3.1
        w.bit(true);
        w.ue(0);
        w.ue(0);
        w.ue(0);
        w.bits(6, 0);
        w.ue(0);
        w.bit(false);
        w.bit(false);
        nal(VIDEO_PARAMETER_SET, &w.rbsp_trailing())
    }

    fn build_hevc_sps(coded_w: usize, coded_h: usize, crop_bottom: usize) -> Vec<u8> {
        let mut w = BitWriter::new();
        w.bits(4, 0); // vps_id
        w.bits(3, 0); // max_sub_layers_minus1
        w.bit(true);
        w.bits(2 + 1, 0);
        w.bits(5, 1); // Main profile
        w.bits(32, 0);
        w.bits(48, 0);
        w.bits(8, 93);
        w.ue(0); // sps_id
        w.ue(1); // 4:2:0
        w.ue(coded_w as u32);
        w.ue(coded_h as u32);
        if crop_bottom > 0 {
            w.bit(true);
            w.ue(0);
            w.ue(0);
            w.ue(0);
            w.ue((crop_bottom / 2) as u32);
        } else {
            w.bit(false);
        }
        w.ue(0); // bd_luma_minus8
        w.ue(0); // bd_chroma_minus8
        w.ue(4); // log2_max_poc_lsb_minus4 = 4 -> 8 bits
        w.bit(true);
        w.ue(1); // max_dec_pic_buffering_minus1
        w.ue(0); // max_num_reorder_pics
        w.ue(0);
        w.ue(0); // log2_min_cb_size_minus3 = 0 -> 8
        w.ue(1); // log2_diff_max_min_cb = 1 -> CTU = 16 (NON-LEGACY!)
        w.ue(0); // log2_min_tb_minus2 = 0 -> 4
        w.ue(2); // log2_diff_max_min_tb = 2 -> max_tb = 16
        w.ue(0); // max_tb_depth_inter
        w.ue(0); // max_tb_depth_intra
        w.bit(false); // scaling_list_enabled
        w.bit(false); // amp
        w.bit(false); // sao
        w.bit(false); // pcm_enabled = 0 (STRICTLY NON-PCM!)
        w.ue(0); // num_st_rps
        w.bit(false); // lt_ref_pics
        w.bit(false); // temporal_mvp
        w.bit(false); // strong_intra_smoothing
        w.bit(false); // vui
        w.bit(false); // sps_ext
        nal(SEQUENCE_PARAMETER_SET, &w.rbsp_trailing())
    }

    fn build_hevc_pps() -> Vec<u8> {
        let mut w = BitWriter::new();
        w.ue(0); // pps_id
        w.ue(0); // sps_id
        w.bit(false); // dep_slice
        w.bit(false); // output_flag_present
        w.bits(3, 0); // extra_hdr_bits
        w.bit(false); // sign_data_hiding
        w.bit(false); // cabac_init_present
        w.ue(0);
        w.ue(0);
        w.se(0); // init_qp_minus26 -> QP = 26
        w.bit(false); // cip
        w.bit(false); // tskip
        w.bit(false); // cu_qp_delta
        w.se(0);
        w.se(0);
        w.bit(false); // slice_chroma_qp_off
        w.bit(false); // wp
        w.bit(false); // wbp
        w.bit(false); // tqb
        w.bit(false); // tiles
        w.bit(false); // wpp
        w.bit(true); // lf_across_slices
        w.bit(false); // deblock_ctrl
        w.bit(false); // pps_slist
        w.bit(false); // lists_mod
        w.ue(0); // parallel_merge
        w.bit(false); // slice_ext
        w.bit(false); // pps_ext
        nal(PICTURE_PARAMETER_SET, &w.rbsp_trailing())
    }

    fn encode_dc_residual(
        enc: &mut CabacEnc,
        ctx_last_x: &mut (u8, u8),
        ctx_last_y: &mut (u8, u8),
        ctx_gt1: &mut (u8, u8),
        ctx_gt2: &mut (u8, u8),
        level: i32,
    ) {
        // last_x = 0, last_y = 0 (first bin == 0)
        enc.bin(ctx_last_x, 0);
        enc.bin(ctx_last_y, 0);
        let abs = level.abs();
        let gt1 = u8::from(abs > 1);
        enc.bin(ctx_gt1, gt1);
        if gt1 != 0 {
            let gt2 = u8::from(abs > 2);
            enc.bin(ctx_gt2, gt2);
            enc.bypass(u8::from(level < 0));
            if gt2 != 0 {
                let rem = (abs - 3) as u32;
                // Golomb-Rice with rice_param = 0: prefix < 3 -> unary(rem)
                if rem < 3 {
                    for _ in 0..rem {
                        enc.bypass(1);
                    }
                    enc.bypass(0);
                } else {
                    // prefix >= 3: val = (1 << (p-3)) + 2 + suf
                    let mut p = 3u32;
                    while rem >= (1u32 << (p - 2)) + 2 {
                        p += 1;
                    }
                    let suf_bits = p - 3;
                    let suf = rem - ((1u32 << suf_bits) + 2);
                    for _ in 0..p {
                        enc.bypass(1);
                    }
                    enc.bypass(0);
                    for i in (0..suf_bits).rev() {
                        enc.bypass(((suf >> i) & 1) as u8);
                    }
                }
            }
        } else {
            enc.bypass(u8::from(level < 0));
        }
    }

    fn build_hevc_idr_slice(coded_w: usize, coded_h: usize, frame_idx: usize) -> Vec<u8> {
        let mut hdr = BitWriter::new();
        hdr.bit(true); // first_slice_in_pic
        hdr.bit(false); // no_output_of_prior_pics
        hdr.ue(0); // pps_id
        hdr.ue(2); // slice_type = I
        hdr.se(0); // slice_qp_delta -> QP = 26
        hdr.bit(true); // slice_loop_filter_across_slices_enabled_flag
        hdr.byte_align_one();

        let qp = 26;
        let mut ctx_split = CabacEnc::init_ctx(139, qp);
        let mut ctx_prev_luma = CabacEnc::init_ctx(184, qp);
        let mut ctx_chroma = CabacEnc::init_ctx(63, qp);
        let mut ctx_cbf_cb = CabacEnc::init_ctx(94, qp);
        let mut ctx_cbf_luma = CabacEnc::init_ctx(141, qp);
        let mut ctx_last_x_y = CabacEnc::init_ctx(125, qp); // log2_tb=4 -> off=6 -> init[53+6]=125
        let mut ctx_last_y_y = CabacEnc::init_ctx(125, qp);
        let mut ctx_last_x_c = CabacEnc::init_ctx(108, qp); // c_idx>0 -> off=15 -> init[53+15]=108
        let mut ctx_last_y_c = CabacEnc::init_ctx(108, qp);
        let mut ctx_gt1_y = CabacEnc::init_ctx(92, qp); // sub_idx=0, c_idx=0, ctx_set=0, gt1_ctx=1 -> init[137+1]=92
        let mut ctx_gt2_y = CabacEnc::init_ctx(138, qp); // init[161+0]=138
        let mut ctx_gt1_c = CabacEnc::init_ctx(179, qp); // c_idx>0, ctx_set=0, gt1_ctx=1 -> init[137+17]=179
        let mut ctx_gt2_c = CabacEnc::init_ctx(152, qp); // init[161+4]=152

        let mut cabac = CabacEnc::new();
        let ctb_w = coded_w / 16;
        let ctb_h = coded_h / 16;
        let total = ctb_w * ctb_h;
        for ctb in 0..total {
            let cx = ctb % ctb_w;
            let cy = ctb / ctb_w;
            // split_cu_flag = 0 (16x16 CU; depth=0, neighbors depth=0 -> ctx inc=0)
            cabac.bin(&mut ctx_split, 0);
            // prev_intra_luma_pred_flag = 1, mpm_idx = 1 (INTRA_DC! MPM of DC/DC = [0, 1, 26])
            cabac.bin(&mut ctx_prev_luma, 1);
            cabac.bypass(1);
            cabac.bypass(0);
            // intra_chroma_pred_mode = 0 (DM = DC)
            cabac.bin(&mut ctx_chroma, 0);
            // cbf_cb = 1, cbf_cr = 1, cbf_luma = 1
            cabac.bin(&mut ctx_cbf_cb, 1);
            cabac.bin(&mut ctx_cbf_cb, 1);
            cabac.bin(&mut ctx_cbf_luma, 1);
            // High-contrast moving checkerboard/color bars via real DC residuals!
            let shift = (cx + cy + frame_idx) % 4;
            let lvl_y = match shift {
                0 => 14,
                1 => -12,
                2 => 9,
                _ => -10,
            };
            let lvl_cb = if (cx + frame_idx) % 2 == 0 { 10 } else { -10 };
            let lvl_cr = if (cy + frame_idx) % 2 == 0 { -9 } else { 9 };
            encode_dc_residual(
                &mut cabac,
                &mut ctx_last_x_y,
                &mut ctx_last_y_y,
                &mut ctx_gt1_y,
                &mut ctx_gt2_y,
                lvl_y,
            );
            encode_dc_residual(
                &mut cabac,
                &mut ctx_last_x_c,
                &mut ctx_last_y_c,
                &mut ctx_gt1_c,
                &mut ctx_gt2_c,
                lvl_cb,
            );
            encode_dc_residual(
                &mut cabac,
                &mut ctx_last_x_c,
                &mut ctx_last_y_c,
                &mut ctx_gt1_c,
                &mut ctx_gt2_c,
                lvl_cr,
            );
            cabac.terminate(u8::from(ctb + 1 == total));
        }

        let mut rbsp = hdr.bytes;
        rbsp.extend_from_slice(&cabac.bits.bytes);
        nal(19, &rbsp)
    }

    fn mp4_box(fourcc: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + payload.len());
        out.extend_from_slice(&((8 + payload.len()) as u32).to_be_bytes());
        out.extend_from_slice(fourcc);
        out.extend_from_slice(payload);
        out
    }

    fn full_box(fourcc: &[u8; 4], version: u8, flags: u32, payload: &[u8]) -> Vec<u8> {
        let mut body = Vec::with_capacity(4 + payload.len());
        body.push(version);
        body.push((flags >> 16) as u8);
        body.push((flags >> 8) as u8);
        body.push(flags as u8);
        body.extend_from_slice(payload);
        mp4_box(fourcc, &body)
    }

    /// Write a real non-PCM HEVC Main Profile 8-bit 4:2:0 (`hvc1` + `hvcC`) MP4 file with
    /// conformance window crop (coded `coded_w x coded_h`, cropped to `coded_w x (coded_h - crop_bottom)`).
    pub fn write_hevc_hvc1_mp4(
        path: &Path,
        coded_w: usize,
        coded_h: usize,
        crop_bottom: usize,
        fps: u32,
        num_frames: usize,
    ) {
        let disp_w = coded_w as u16;
        let disp_h = (coded_h - crop_bottom) as u16;
        let vps = build_hevc_vps();
        let sps = build_hevc_sps(coded_w, coded_h, crop_bottom);
        let pps = build_hevc_pps();
        let hvcc = build_hvcc(&HevcConfiguration {
            profile_tier_level: ProfileTierLevel {
                profile_idc: 1,
                level_idc: 93,
                ..ProfileTierLevel::default()
            },
            min_spatial_segmentation_idc: 0,
            parallelism_type: 0,
            chroma_format: 1,
            bit_depth_luma: 8,
            bit_depth_chroma: 8,
            average_frame_rate: 0,
            constant_frame_rate: 0,
            temporal_layers: 1,
            temporal_id_nested: true,
            nal_length_size: 4,
            arrays: vec![
                NalArray {
                    unit_type: VIDEO_PARAMETER_SET,
                    complete: true,
                    units: vec![vps],
                },
                NalArray {
                    unit_type: SEQUENCE_PARAMETER_SET,
                    complete: true,
                    units: vec![sps],
                },
                NalArray {
                    unit_type: PICTURE_PARAMETER_SET,
                    complete: true,
                    units: vec![pps],
                },
            ],
        });

        let mut mdat_payload = Vec::new();
        let mut sizes = Vec::with_capacity(num_frames);
        for f in 0..num_frames {
            let slice = build_hevc_idr_slice(coded_w, coded_h, f);
            let sample_len = 4 + slice.len();
            mdat_payload.extend_from_slice(&(slice.len() as u32).to_be_bytes());
            mdat_payload.extend_from_slice(&slice);
            sizes.push(sample_len as u32);
        }

        let mut ftyp_body = Vec::new();
        ftyp_body.extend_from_slice(b"isom");
        ftyp_body.extend_from_slice(&512u32.to_be_bytes());
        ftyp_body.extend_from_slice(b"isomiso2mp41hvc1");
        let ftyp = mp4_box(b"ftyp", &ftyp_body);
        let mdat = mp4_box(b"mdat", &mdat_payload);
        let mdat_data_off = (ftyp.len() + 8) as u32;

        let timescale = fps * 1000;
        let sample_delta = 1000u32;
        let total_dur = sample_delta * (num_frames as u32);

        let mut mvhd = vec![0u8; 96];
        mvhd[8..12].copy_from_slice(&timescale.to_be_bytes());
        mvhd[12..16].copy_from_slice(&total_dur.to_be_bytes());
        mvhd[16..20].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        mvhd[20..22].copy_from_slice(&0x0100u16.to_be_bytes());
        mvhd[32..36].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        mvhd[48..52].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        mvhd[64..68].copy_from_slice(&0x4000_0000u32.to_be_bytes());
        mvhd[92..96].copy_from_slice(&2u32.to_be_bytes());
        let mvhd_box = full_box(b"mvhd", 0, 0, &mvhd);

        let mut tkhd = vec![0u8; 80];
        tkhd[8..12].copy_from_slice(&1u32.to_be_bytes());
        tkhd[16..20].copy_from_slice(&total_dur.to_be_bytes());
        tkhd[36..40].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        tkhd[52..56].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        tkhd[68..72].copy_from_slice(&0x4000_0000u32.to_be_bytes());
        tkhd[72..76].copy_from_slice(&(u32::from(disp_w) << 16).to_be_bytes());
        tkhd[76..80].copy_from_slice(&(u32::from(disp_h) << 16).to_be_bytes());
        let tkhd_box = full_box(b"tkhd", 0, 3, &tkhd);

        let mut mdhd = vec![0u8; 20];
        mdhd[8..12].copy_from_slice(&timescale.to_be_bytes());
        mdhd[12..16].copy_from_slice(&total_dur.to_be_bytes());
        mdhd[16..18].copy_from_slice(&0x55C4u16.to_be_bytes());
        let mdhd_box = full_box(b"mdhd", 0, 0, &mdhd);

        let mut hdlr = vec![0u8; 25];
        hdlr[4..8].copy_from_slice(b"vide");
        let hdlr_box = full_box(b"hdlr", 0, 0, &hdlr);

        let vmhd_box = full_box(b"vmhd", 0, 1, &[0u8; 8]);
        let url_box = full_box(b"url ", 0, 1, &[]);
        let mut dref_body = Vec::new();
        dref_body.extend_from_slice(&1u32.to_be_bytes());
        dref_body.extend_from_slice(&url_box);
        let dinf_box = mp4_box(b"dinf", &full_box(b"dref", 0, 0, &dref_body));

        let mut hvc1_body = vec![0u8; 78];
        hvc1_body[6..8].copy_from_slice(&1u16.to_be_bytes());
        hvc1_body[24..26].copy_from_slice(&disp_w.to_be_bytes());
        hvc1_body[26..28].copy_from_slice(&disp_h.to_be_bytes());
        hvc1_body[28..32].copy_from_slice(&0x0048_0000u32.to_be_bytes());
        hvc1_body[32..36].copy_from_slice(&0x0048_0000u32.to_be_bytes());
        hvc1_body[40..42].copy_from_slice(&1u16.to_be_bytes());
        hvc1_body[74..76].copy_from_slice(&0x0018u16.to_be_bytes());
        hvc1_body[76..78].copy_from_slice(&0xFFFFu16.to_be_bytes());
        hvc1_body.extend_from_slice(&mp4_box(b"hvcC", &hvcc));
        let hvc1_box = mp4_box(b"hvc1", &hvc1_body);

        let mut stsd_body = Vec::new();
        stsd_body.extend_from_slice(&1u32.to_be_bytes());
        stsd_body.extend_from_slice(&hvc1_box);
        let stsd_box = full_box(b"stsd", 0, 0, &stsd_body);

        let mut stts_body = Vec::new();
        stts_body.extend_from_slice(&1u32.to_be_bytes());
        stts_body.extend_from_slice(&(num_frames as u32).to_be_bytes());
        stts_body.extend_from_slice(&sample_delta.to_be_bytes());
        let stts_box = full_box(b"stts", 0, 0, &stts_body);

        let mut stsc_body = Vec::new();
        stsc_body.extend_from_slice(&1u32.to_be_bytes());
        stsc_body.extend_from_slice(&1u32.to_be_bytes());
        stsc_body.extend_from_slice(&(num_frames as u32).to_be_bytes());
        stsc_body.extend_from_slice(&1u32.to_be_bytes());
        let stsc_box = full_box(b"stsc", 0, 0, &stsc_body);

        let mut stsz_body = Vec::new();
        stsz_body.extend_from_slice(&0u32.to_be_bytes());
        stsz_body.extend_from_slice(&(sizes.len() as u32).to_be_bytes());
        for sz in &sizes {
            stsz_body.extend_from_slice(&sz.to_be_bytes());
        }
        let stsz_box = full_box(b"stsz", 0, 0, &stsz_body);

        let mut stco_body = Vec::new();
        stco_body.extend_from_slice(&1u32.to_be_bytes());
        stco_body.extend_from_slice(&mdat_data_off.to_be_bytes());
        let stco_box = full_box(b"stco", 0, 0, &stco_body);

        let mut stbl_body = Vec::new();
        stbl_body.extend_from_slice(&stsd_box);
        stbl_body.extend_from_slice(&stts_box);
        stbl_body.extend_from_slice(&stsc_box);
        stbl_body.extend_from_slice(&stsz_box);
        stbl_body.extend_from_slice(&stco_box);
        let stbl_box = mp4_box(b"stbl", &stbl_body);

        let mut minf_body = Vec::new();
        minf_body.extend_from_slice(&vmhd_box);
        minf_body.extend_from_slice(&dinf_box);
        minf_body.extend_from_slice(&stbl_box);
        let minf_box = mp4_box(b"minf", &minf_body);

        let mut mdia_body = Vec::new();
        mdia_body.extend_from_slice(&mdhd_box);
        mdia_body.extend_from_slice(&hdlr_box);
        mdia_body.extend_from_slice(&minf_box);
        let mdia_box = mp4_box(b"mdia", &mdia_body);

        let mut trak_body = Vec::new();
        trak_body.extend_from_slice(&tkhd_box);
        trak_body.extend_from_slice(&mdia_box);
        let trak_box = mp4_box(b"trak", &trak_body);

        let mut moov_body = Vec::new();
        moov_body.extend_from_slice(&mvhd_box);
        moov_body.extend_from_slice(&trak_box);
        let moov = mp4_box(b"moov", &moov_body);

        let mut file_bytes = Vec::with_capacity(ftyp.len() + mdat.len() + moov.len());
        file_bytes.extend_from_slice(&ftyp);
        file_bytes.extend_from_slice(&mdat);
        file_bytes.extend_from_slice(&moov);
        fs::write(path, file_bytes).expect("write HEVC hvc1 MP4");
    }
}

/// Extract video ES from a DVD VOB (0xE0 PES packets across 2048-byte pack sectors) and decode via native MPEG-2.
fn decode_dvd_vob_video_native(vob_path: &Path) -> Vec<mpeg2::DecodedFrame> {
    let bytes = fs::read(vob_path).expect("read VOB");
    assert_eq!(bytes.len() % SECTOR_SIZE, 0);
    let mut es = Vec::new();
    for sec in bytes.chunks_exact(SECTOR_SIZE) {
        if &sec[0..4] != [0x00, 0x00, 0x01, 0xBA] {
            continue;
        }
        let stuff = usize::from(sec[13] & 0x07);
        let mut pos = 14 + stuff;
        while pos + 6 <= SECTOR_SIZE && sec[pos..pos + 3] == [0x00, 0x00, 0x01] {
            let sid = sec[pos + 3];
            let plen = usize::from(u16::from_be_bytes([sec[pos + 4], sec[pos + 5]]));
            let next = (pos + 6 + plen).min(SECTOR_SIZE);
            if sid == 0xE0 && pos + 9 <= next {
                let hdr_len = usize::from(sec[pos + 8]);
                let pstart = (pos + 9 + hdr_len).min(next);
                es.extend_from_slice(&sec[pstart..next]);
            }
            if plen == 0 {
                break;
            }
            pos = next;
        }
    }
    mpeg2::decode_mpeg2(&es).expect("native MPEG-2 decode of VOB")
}

/// Extract H.264 ES from a Blu-ray M2TS (PID 0x1011) and decode all frames natively.
fn decode_bdmv_m2ts_h264_native(
    m2ts_path: &Path,
) -> Vec<disc_library::media_pipeline::h264::DecodedYuvFrame> {
    let bytes = fs::read(m2ts_path).expect("read M2TS");
    assert_eq!(bytes.len() % 192, 0);
    let mut cur_pes = Vec::new();
    let mut pes_list = Vec::new();
    for unit in bytes.chunks_exact(192) {
        let ts = &unit[4..192];
        assert_eq!(ts[0], 0x47);
        let pid = (u16::from(ts[1] & 0x1F) << 8) | u16::from(ts[2]);
        if pid != 0x1011 {
            continue;
        }
        let pusi = (ts[1] & 0x40) != 0;
        let afc = (ts[3] >> 4) & 0x03;
        if (afc & 1) == 0 {
            continue;
        }
        let pay_off = if (afc & 2) != 0 {
            5 + usize::from(ts[4])
        } else {
            4
        };
        if pay_off >= 188 {
            continue;
        }
        if pusi && !cur_pes.is_empty() {
            pes_list.push(std::mem::take(&mut cur_pes));
        }
        if pusi || !cur_pes.is_empty() {
            cur_pes.extend_from_slice(&ts[pay_off..188]);
        }
    }
    if !cur_pes.is_empty() {
        pes_list.push(cur_pes);
    }
    let mut es = Vec::new();
    for pes in &pes_list {
        let start = 9 + usize::from(pes[8]);
        es.extend_from_slice(&pes[start..]);
    }
    let mut dec = BaselineH264Decoder::from_annexb(&es).expect("init Annex-B H.264 decoder");
    dec.decode_annexb_stream(&es).expect("decode M2TS H.264 ES")
}

/// Measure dominant frequency (Hz) of a mono signal around expected range using exact Goertzel/DFT scan.
fn dominant_freq_hz(samples: &[f32], sample_rate: u32, min_hz: usize, max_hz: usize) -> f64 {
    let n = samples.len().min(sample_rate as usize / 2);
    let slice =
        &samples[samples.len().saturating_sub(n) / 2..samples.len().saturating_sub(n) / 2 + n];
    let mut best_f = min_hz as f64;
    let mut best_pow = -1.0f64;
    for f in (min_hz..=max_hz).step_by(2) {
        let w = 2.0 * std::f64::consts::PI * (f as f64) / f64::from(sample_rate);
        let (mut re, mut im) = (0.0f64, 0.0f64);
        for (i, &s) in slice.iter().enumerate() {
            let ang = w * (i as f64);
            re += f64::from(s) * ang.cos();
            im += f64::from(s) * ang.sin();
        }
        let p = re * re + im * im;
        if p > best_pow {
            best_pow = p;
            best_f = f as f64;
        }
    }
    best_f
}

fn rms_f32(samples: &[f32]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum: f64 = samples.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    (sum / samples.len() as f64).sqrt()
}

fn best_lag_correlation(a: &[f32], b: &[f32], max_lag: isize) -> f64 {
    let margin = (max_lag.unsigned_abs() + 2048)
        .min(a.len() / 4)
        .min(b.len() / 4);
    let len = a.len().min(b.len()).saturating_sub(margin * 2);
    if len < 256 {
        return 0.0;
    }
    let mut best = -1.0f64;
    for lag in -max_lag..=max_lag {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for i in 0..len {
            let ia = margin + i;
            let ib = (ia as isize + lag) as usize;
            let xa = f64::from(a[ia]);
            let xb = f64::from(b[ib]);
            dot += xa * xb;
            na += xa * xa;
            nb += xb * xb;
        }
        if na > 0.0 && nb > 0.0 {
            let c = dot / (na * nb).sqrt();
            if c > best {
                best = c;
            }
        }
    }
    best
}

/// Independent external ISO verification via `7z` and/or `xorriso` when available on the host.
fn verify_iso_external(iso_path: &Path, expected_files: &[(&str, &Path)], check_exact_case: bool) {
    if has_tool("7z", "--help") {
        let extract_dir = iso_path.with_extension("7z_extracted");
        let _ = fs::remove_dir_all(&extract_dir);
        fs::create_dir_all(&extract_dir).unwrap();
        let list_out = Command::new("7z")
            .args(["l", iso_path.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(
            list_out.status.success(),
            "7z l failed: {}",
            String::from_utf8_lossy(&list_out.stderr)
        );
        let ext_out = Command::new("7z")
            .args([
                "x",
                "-y",
                &format!("-o{}", extract_dir.display()),
                iso_path.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            ext_out.status.success(),
            "7z x failed: {}",
            String::from_utf8_lossy(&ext_out.stderr)
        );
        for &(rel_path, orig_path) in expected_files {
            let exact = extract_dir.join(rel_path);
            let candidate = if exact.is_file() || check_exact_case {
                exact
            } else {
                extract_dir.join(rel_path.to_ascii_uppercase())
            };
            assert!(
                candidate.is_file(),
                "7z extraction missing {rel_path} (listing:\n{})",
                String::from_utf8_lossy(&list_out.stdout)
            );
            assert_eq!(fs::read(&candidate).unwrap(), fs::read(orig_path).unwrap());
        }
        let _ = fs::remove_dir_all(&extract_dir);
    }

    if check_exact_case && has_tool("xorriso", "-version") {
        for (mode_label, rr, jol) in [("joliet", "off", "on"), ("rockridge", "on", "off")] {
            let ext_dir = iso_path.with_extension(format!("xorriso_{mode_label}"));
            let _ = fs::remove_dir_all(&ext_dir);
            fs::create_dir_all(&ext_dir).unwrap();
            let out = Command::new("xorriso")
                .args([
                    "-osirrox",
                    "on",
                    "-rockridge",
                    rr,
                    "-joliet",
                    jol,
                    "-indev",
                    iso_path.to_str().unwrap(),
                    "-extract",
                    "/",
                    ext_dir.to_str().unwrap(),
                ])
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "xorriso ({mode_label}) failed on {}:\n{}",
                iso_path.display(),
                String::from_utf8_lossy(&out.stderr)
            );
            for &(rel_path, orig_path) in expected_files {
                let extracted = ext_dir.join(rel_path);
                assert!(
                    extracted.is_file(),
                    "xorriso ({mode_label}) did not preserve exact filename {rel_path}"
                );
                assert_eq!(
                    fs::read(&extracted).unwrap(),
                    fs::read(orig_path).unwrap(),
                    "xorriso ({mode_label}) payload mismatch for {rel_path}"
                );
            }
            let _ = fs::remove_dir_all(&ext_dir);
        }
    }
}

fn ffprobe_video_info(path: &Path) -> (usize, usize, u64) {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=width,height,nb_read_frames",
            "-of",
            "csv=p=0",
            path.to_str().unwrap(),
        ])
        .output()
        .expect("run ffprobe");
    assert!(
        out.status.success(),
        "ffprobe failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let line = String::from_utf8_lossy(&out.stdout)
        .lines()
        .find(|l| !l.trim().is_empty())
        .unwrap()
        .trim()
        .to_owned();
    let parts: Vec<&str> = line.split(',').collect();
    assert!(parts.len() >= 3, "unexpected ffprobe csv: {line}");
    (
        parts[0].parse().unwrap(),
        parts[1].parse().unwrap(),
        parts[2].parse().unwrap(),
    )
}

fn decode_s16le_audio_with_ffmpeg(path: &Path) -> Vec<i16> {
    let out = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-xerror",
            "-i",
            path.to_str().unwrap(),
            "-vn",
            "-f",
            "s16le",
            "-acodec",
            "pcm_s16le",
            "pipe:1",
        ])
        .output()
        .expect("run ffmpeg audio decode");
    assert!(
        out.status.success() && out.stderr.is_empty(),
        "ffmpeg -v error -xerror audio decode failed on {}:\n{}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect()
}

fn decode_gray_frames_with_ffmpeg(path: &Path, width: usize, height: usize) -> Vec<Vec<u8>> {
    let out = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-xerror",
            "-i",
            path.to_str().unwrap(),
            "-an",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "pipe:1",
        ])
        .output()
        .expect("run ffmpeg video decode");
    assert!(
        out.status.success() && out.stderr.is_empty(),
        "ffmpeg -v error -xerror video decode failed on {}:\n{}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    let fb = width * height;
    assert_eq!(out.stdout.len() % fb, 0);
    out.stdout.chunks_exact(fb).map(|c| c.to_vec()).collect()
}

fn decode_gray_frames_scaled_with_ffmpeg(path: &Path, width: usize, height: usize) -> Vec<Vec<u8>> {
    let vf = format!("scale={width}:{height}:flags=bicubic");
    let out = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-xerror",
            "-i",
            path.to_str().unwrap(),
            "-an",
            "-vf",
            &vf,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "pipe:1",
        ])
        .output()
        .expect("run ffmpeg scaled video decode");
    assert!(
        out.status.success() && out.stderr.is_empty(),
        "ffmpeg -v error -xerror scaled video decode failed on {}:\n{}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    let fb = width * height;
    assert_eq!(out.stdout.len() % fb, 0);
    out.stdout.chunks_exact(fb).map(|c| c.to_vec()).collect()
}

// ---------------------------------------------------------------------------
// Blocker #8: Pure ISO 9660 Joliet + Rock Ridge & UDF 2.50 / 1.02 + Multisession
// ---------------------------------------------------------------------------

#[test]
fn iso9660_joliet_rock_ridge_and_udf_bridge_preserve_long_mixed_case_filenames() {
    let s = Scratch::new("iso-joliet-rr-udf");
    let doc_a = s.dir.join("long_doc.txt");
    let bin_b = s.dir.join("payload.bin");
    let empty_c = s.dir.join("empty.dat");

    fs::write(
        &doc_a,
        b"Optical Archive Master Verification Document With Long Filename\n",
    )
    .unwrap();
    let mut big = Vec::with_capacity(70_000);
    let mut x = 0x9E37_79B9u32;
    for _ in 0..70_000 {
        x = x.wrapping_mul(1664525).wrapping_add(1013904223);
        big.push((x >> 24) as u8);
    }
    fs::write(&bin_b, &big).unwrap();
    fs::write(&empty_c, b"").unwrap();

    for (fs_kind, expect_pvd, expect_joliet, expect_nsr) in [
        (DiscFilesystem::Iso9660, true, true, None),
        (DiscFilesystem::Iso9660Udf250, true, false, Some("NSR03")),
        (DiscFilesystem::Iso9660Udf102, true, false, Some("NSR02")),
        (DiscFilesystem::Udf250, false, false, Some("NSR03")),
    ] {
        let iso_path = s.dir.join(format!("test-{}.iso", fs_kind.as_str()));
        let spec = IsoImageSpec {
            volume_label: "ARCHIVE_MASTER".to_owned(),
            filesystem: fs_kind,
            entries: vec![
                ImageInputEntry {
                    disc_path: "My Long Folder/My Long File Name With Spaces.txt".to_owned(),
                    payload: ImagePayload::File(doc_a.clone()),
                },
                ImageInputEntry {
                    disc_path: "Data/Nested/Payload.bin".to_owned(),
                    payload: ImagePayload::File(bin_b.clone()),
                },
                ImageInputEntry {
                    disc_path: "Data/Empty.dat".to_owned(),
                    payload: ImagePayload::File(empty_c.clone()),
                },
            ],
            finalize: true,
        };
        let receipt = write_iso_image(&spec, &iso_path, &mut |_, _, _| {}).expect("author ISO");
        assert_eq!(receipt.file_count, 3);
        assert_eq!(receipt.total_bytes % SECTOR_SIZE as u64, 0);

        let report = verify_iso_image(&iso_path).expect("verify ISO");
        assert!(report.verified);
        assert_eq!(report.has_iso9660_pvd, expect_pvd);
        assert_eq!(report.has_joliet_svd, expect_joliet);
        assert_eq!(report.udf_nsr.as_deref(), expect_nsr);

        if expect_joliet {
            assert_eq!(
                report.joliet_files["My Long Folder/My Long File Name With Spaces.txt"].2,
                sha256_file(&doc_a).unwrap(),
                "Pure ISO 9660 Joliet SVD must preserve exact long mixed-case spaced filename"
            );
            verify_iso_external(
                &iso_path,
                &[
                    ("My Long Folder/My Long File Name With Spaces.txt", &doc_a),
                    ("Data/Nested/Payload.bin", &bin_b),
                    ("Data/Empty.dat", &empty_c),
                ],
                true,
            );
        }
        if expect_nsr.is_some() {
            assert!(
                report.has_udf_bea01
                    && report.has_udf_tea01
                    && report.has_udf_avdp
                    && report.has_udf_backup_avdp
            );
            assert_eq!(
                report.udf_files["My Long Folder/My Long File Name With Spaces.txt"].2,
                sha256_file(&doc_a).unwrap()
            );
            verify_iso_external(
                &iso_path,
                &[
                    ("My Long Folder/My Long File Name With Spaces.txt", &doc_a),
                    ("Data/Nested/Payload.bin", &bin_b),
                    ("Data/Empty.dat", &empty_c),
                ],
                false,
            );
        }
    }
}

#[test]
fn multisession_append_preserves_session1_lbas_and_long_filenames_on_iso_and_udf() {
    let s = Scratch::new("multisession");
    let f1 = s.dir.join("session1.txt");
    let f2 = s.dir.join("session2.txt");
    fs::write(&f1, b"Session 1 immutable archive payload\n").unwrap();
    fs::write(&f2, b"Session 2 appended document\n").unwrap();

    for fs_kind in [DiscFilesystem::Iso9660, DiscFilesystem::Iso9660Udf250] {
        let iso = s.dir.join(format!("multi-{}.iso", fs_kind.as_str()));
        let r1 = write_iso_image(
            &IsoImageSpec {
                volume_label: "MULTI_ARCHIVE".to_owned(),
                filesystem: fs_kind,
                entries: vec![ImageInputEntry {
                    disc_path: "Session One/My First Long Document.txt".to_owned(),
                    payload: ImagePayload::File(f1.clone()),
                }],
                finalize: false,
            },
            &iso,
            &mut |_, _, _| {},
        )
        .unwrap();
        assert_eq!(r1.session_count, 1);
        let orig_lba = r1.files[0].lba;

        let r2 = append_iso_session(
            &iso,
            &[ImageInputEntry {
                disc_path: "Session Two/My Second Long Document.txt".to_owned(),
                payload: ImagePayload::File(f2.clone()),
            }],
            None,
            true,
            &mut |_, _, _| {},
        )
        .unwrap();
        assert_eq!(r2.session_count, 2);
        assert!(r2.finalized);
        let s1_rec = r2
            .files
            .iter()
            .find(|f| f.disc_path == "Session One/My First Long Document.txt")
            .expect("Session 1 file preserved with exact long filename");
        assert_eq!(s1_rec.lba, orig_lba, "Session 1 LBA must remain immutable");

        let rep = verify_iso_image(&iso).unwrap();
        assert!(rep.verified);
        assert_eq!(rep.session_count, 2);
        if fs_kind == DiscFilesystem::Iso9660 {
            assert!(rep.has_joliet_svd);
            assert_eq!(
                rep.joliet_files["Session One/My First Long Document.txt"].0,
                orig_lba
            );
            assert!(rep
                .joliet_files
                .contains_key("Session Two/My Second Long Document.txt"));
            verify_iso_external(
                &iso,
                &[
                    ("Session One/My First Long Document.txt", &f1),
                    ("Session Two/My Second Long Document.txt", &f2),
                ],
                true,
            );
        } else {
            assert_eq!(
                rep.udf_files["Session One/My First Long Document.txt"].0,
                orig_lba
            );
            assert!(rep
                .udf_files
                .contains_key("Session Two/My Second Long Document.txt"));
        }
    }
}

// ---------------------------------------------------------------------------
// Blockers #5 & #9: Legal DVD Resolutions + Rendered Menu Title & Chapter Buttons
// ---------------------------------------------------------------------------

#[test]
fn dvd_video_enforces_legal_resolutions_and_visually_renders_menu_title() {
    let s = Scratch::new("dvd-legal-menu");
    let data = s.dir.join("data");
    fs::create_dir_all(&data).unwrap();

    // Non-legal 160x112 .m2v input MUST be scaled/conformed to legal 720x480 NTSC!
    let clip = s.dir.join("illegal_160x112.m2v");
    let audio = s.dir.join("soundtrack.wav");
    write_mpeg2_sample(&clip);
    write_tone_wav(&audio, 48_000, 2, 440.0, 500);

    let dvd_a = s.dir.join("dvd_menu_alpha");
    let dvd_b = s.dir.join("dvd_menu_omega");
    let dvd_iso = s.dir.join("dvd_master.iso");

    for (out_dir, title, iso_opt) in [
        (&dvd_a, "ALPHA CINEMA", Some(&dvd_iso)),
        (&dvd_b, "OMEGA STUDIO", None),
    ] {
        let mut req = json!({
            "source": clip,
            "source_audio": audio,
            "output": out_dir,
            "volume_label": "MOVIE_DVD",
            "menu_title": title,
            "aspect": "16:9",
            "audio_language": "en",
            "include_menu": true,
            "chapters": [
                {"start_ms": 0, "title": "Opening"},
                {"start_ms": 1000, "title": "Main Act"},
                {"start_ms": 2000, "title": "Finale"}
            ]
        });
        if let Some(iso) = iso_opt {
            req["iso_output"] = json!(iso);
        }
        let res = cli_json(&data, &["--disc-mastering", "author_dvd", &req.to_string()]);
        assert_eq!(res["verified"], true, "{res}");
        assert_eq!(res["aspect"], DvdAspect::Ratio16x9.as_str());
        assert_eq!(res["audio_coding"], DvdAudioCoding::Lpcm48k16.as_str());
        assert_eq!(res["chapters"].as_array().unwrap().len(), 3);
    }

    // Verify title VOB conforms to legal 720x480 NTSC (NEVER illegal 160x112!)
    let title_frames = decode_dvd_vob_video_native(&dvd_a.join("VIDEO_TS/VTS_01_1.VOB"));
    assert!(!title_frames.is_empty());
    assert_eq!(
        (title_frames[0].width, title_frames[0].height),
        (720, 480),
        "Non-legal .m2v must be conformed to legal NTSC 720x480 DVD-Video resolution"
    );

    // Verify menu VOB is legal 720x480 AND visually rasterizes `menu_title`!
    let menu_a = decode_dvd_vob_video_native(&dvd_a.join("VIDEO_TS/VIDEO_TS.VOB"));
    let menu_b = decode_dvd_vob_video_native(&dvd_b.join("VIDEO_TS/VIDEO_TS.VOB"));
    assert_eq!(
        (menu_a[0].width, menu_a[0].height),
        (720, 480),
        "Menu VOB must be legal 720x480"
    );
    assert_eq!((menu_b[0].width, menu_b[0].height), (720, 480));
    // Title banner lives in rows 40..130: ALPHA CINEMA vs OMEGA STUDIO MUST differ strongly there!
    let mut title_diff_pixels = 0usize;
    let mut bright_text_pixels = 0usize;
    for y in 40..130 {
        for x in 100..620 {
            let pa = menu_a[0].y[y * 720 + x];
            let pb = menu_b[0].y[y * 720 + x];
            if pa.abs_diff(pb) > 25 {
                title_diff_pixels += 1;
            }
            if pa > 200 {
                bright_text_pixels += 1;
            }
        }
    }
    assert!(
        bright_text_pixels >= 400,
        "DVD menu title banner must contain bright rasterized text glyphs, got {bright_text_pixels}"
    );
    assert!(
        title_diff_pixels >= 250,
        "Different menu_title values must visibly change rendered menu pixels, got {title_diff_pixels}"
    );

    // Cross-verify with `--dvd-nav`, `--disc-mastering verify`, and `7z` when present.
    let nav = cli_json(&data, &["--dvd-nav", dvd_a.to_str().unwrap()]);
    assert_eq!(nav["titles"].as_array().unwrap().len(), 1);
    assert_eq!(nav["titles"][0]["chapters"], 3);
    let ver = cli_json(
        &data,
        &[
            "--disc-mastering",
            "verify",
            &json!({"path": dvd_a}).to_string(),
        ],
    );
    assert_eq!(ver["verified"], true);
    assert_eq!(ver["bup_matches_ifo"], true);
    verify_iso_external(
        &dvd_iso,
        &[
            (
                "VIDEO_TS/VIDEO_TS.IFO",
                &dvd_a.join("VIDEO_TS/VIDEO_TS.IFO"),
            ),
            (
                "VIDEO_TS/VTS_01_0.IFO",
                &dvd_a.join("VIDEO_TS/VTS_01_0.IFO"),
            ),
            (
                "VIDEO_TS/VTS_01_1.VOB",
                &dvd_a.join("VIDEO_TS/VTS_01_1.VOB"),
            ),
        ],
        false,
    );
}

// ---------------------------------------------------------------------------
// Blocker #4: MPEG-2 Program Stream (`.mpg` with MP2 audio) -> DVD-Video
// ---------------------------------------------------------------------------

#[test]
fn mpeg2_program_stream_mpg_with_mp2_audio_authors_clean_dvd_video() {
    let s = Scratch::new("mpg-ps-dvd");
    let data = s.dir.join("data");
    fs::create_dir_all(&data).unwrap();

    let mpg_path = s.dir.join("capture.mpg");
    if has_tool("ffmpeg", "-version") {
        let out = Command::new("ffmpeg")
            .args([
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=640x480:rate=30000/1001:duration=1.0",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=48000:duration=1.0",
                "-c:v",
                "mpeg2video",
                "-b:v",
                "4000k",
                "-c:a",
                "mp2",
                "-b:a",
                "192k",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-f",
                "mpeg",
                mpg_path.to_str().unwrap(),
            ])
            .output()
            .expect("ffmpeg generate .mpg");
        assert!(
            out.status.success(),
            "ffmpeg .mpg failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    } else {
        // Build a real MPEG-2 Program Stream (.mpg) with MPEG-2 video ES + real TwoLAME MP2 audio!
        let m2v = build_mpeg2_es(320, 240, DvdAspect::Ratio16x9, 18, 120);
        let wav = s.dir.join("tone_48k.wav");
        write_tone_wav(&wav, 48_000, 2, 440.0, 600);
        let mp2_path = s.dir.join("tone.mp2");
        let mp2_bytes =
            if has_tool("gst-launch-1.0", "--version") && has_gst_element("twolamemp2enc") {
                let st = Command::new("gst-launch-1.0")
                    .args([
                        "-q",
                        "filesrc",
                        &format!("location={}", wav.display()),
                        "!",
                        "wavparse",
                        "!",
                        "audioconvert",
                        "!",
                        "twolamemp2enc",
                        "bitrate=192",
                        "!",
                        "filesink",
                        &format!("location={}", mp2_path.display()),
                    ])
                    .status()
                    .unwrap();
                assert!(st.success(), "twolamemp2enc failed");
                fs::read(&mp2_path).unwrap()
            } else {
                Vec::new()
            };
        // Mux into standard ISO/IEC 13818-1 MPEG-2 Program Stream packs (0xBA + 0xE0 video + 0xC0 MP2)
        let mut ps = Vec::new();
        let mut vid_off = 0usize;
        let mut aud_off = 0usize;
        let mut pack_idx = 0u64;
        while vid_off < m2v.len() || aud_off < mp2_bytes.len() {
            if vid_off < m2v.len() {
                let take = (m2v.len() - vid_off).min(1900);
                let mut pack = Vec::new();
                pack.extend_from_slice(&[
                    0x00, 0x00, 0x01, 0xBA, 0x44, 0x00, 0x04, 0x00, 0x04, 0x01, 0x01, 0x89, 0xC3,
                    0xF8,
                ]);
                let plen = (3 + take) as u16;
                pack.extend_from_slice(&[0x00, 0x00, 0x01, 0xE0]);
                pack.extend_from_slice(&plen.to_be_bytes());
                pack.extend_from_slice(&[0x80, 0x00, 0x00]);
                pack.extend_from_slice(&m2v[vid_off..vid_off + take]);
                ps.extend_from_slice(&pack);
                vid_off += take;
            }
            if aud_off < mp2_bytes.len() {
                let take = (mp2_bytes.len() - aud_off).min(1152);
                let mut pack = Vec::new();
                pack.extend_from_slice(&[
                    0x00, 0x00, 0x01, 0xBA, 0x44, 0x00, 0x04, 0x00, 0x04, 0x01, 0x01, 0x89, 0xC3,
                    0xF8,
                ]);
                let plen = (3 + take) as u16;
                pack.extend_from_slice(&[0x00, 0x00, 0x01, 0xC0]);
                pack.extend_from_slice(&plen.to_be_bytes());
                pack.extend_from_slice(&[0x80, 0x00, 0x00]);
                pack.extend_from_slice(&mp2_bytes[aud_off..aud_off + take]);
                ps.extend_from_slice(&pack);
                aud_off += take;
            }
            pack_idx += 1;
            let _ = pack_idx;
        }
        ps.extend_from_slice(&[0x00, 0x00, 0x01, 0xB9]); // MPEG program end code
        fs::write(&mpg_path, ps).unwrap();
    }

    let dvd_dir = s.dir.join("dvd_from_mpg");
    let req = json!({
        "source": mpg_path,
        "output": dvd_dir,
        "volume_label": "MPG_DVD",
        "menu_title": "Program Stream Disc",
        "include_menu": true
    });
    let res = cli_json(&data, &["--disc-mastering", "author_dvd", &req.to_string()]);
    assert_eq!(
        res["verified"], true,
        ".mpg -> author_dvd must succeed cleanly: {res}"
    );

    let vob_path = dvd_dir.join("VIDEO_TS/VTS_01_1.VOB");
    let frames = decode_dvd_vob_video_native(&vob_path);
    assert!(
        frames.len() >= 18,
        "decoded .mpg VOB frames: {}",
        frames.len()
    );
    assert_eq!(
        (frames[0].width, frames[0].height),
        (720, 480),
        "Non-legal .mpg (640x480 / 320x240) must conform to legal 720x480 NTSC DVD"
    );

    if has_tool("ffmpeg", "-version") {
        let null_dec = Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-xerror",
                "-i",
                vob_path.to_str().unwrap(),
                "-f",
                "null",
                "-",
            ])
            .output()
            .unwrap();
        assert!(
            null_dec.status.success() && null_dec.stderr.is_empty(),
            "ffmpeg -v error -xerror failed on .mpg-authored VOB:\n{}",
            String::from_utf8_lossy(&null_dec.stderr)
        );
        let pcm = decode_s16le_audio_with_ffmpeg(&vob_path);
        assert!(
            pcm.len() >= 80_000,
            "MP2 audio in .mpg VOB must stay intact, got {}",
            pcm.len()
        );
    }
}

// ---------------------------------------------------------------------------
// Blocker #2: H.264 Main/High (CABAC + B-frames) & 1080p Baseline MP4 -> DVD & Blu-ray
// (CLI + `--serve` MCP RPC, with real PSNR visual fidelity assertions!)
// ---------------------------------------------------------------------------

#[test]
fn h264_cabac_bframes_and_1080p_baseline_mp4_author_dvd_and_bdmv_with_real_psnr_cli_and_rpc() {
    let s = Scratch::new("h264-profiles-psnr");
    let data = s.dir.join("data");
    fs::create_dir_all(&data).unwrap();
    let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);

    // 1. Native High/Main CABAC + B-frames (320x240 @ 25fps -> PAL 720x576 DVD & 320x240 BDMV)
    let cabac_b_mp4 = s.dir.join("cabac_bframes_25fps.mp4");
    let cabac_b_src = write_native_h264_mp4(&cabac_b_mp4, 320, 240, 25, 16, true, 2, 440.0);

    let dvd_cabac_dir = s.dir.join("dvd_cabac_b");
    let dvd_res = cli_json(
        &data,
        &[
            "--disc-mastering",
            "author_dvd",
            &json!({
                "source": cabac_b_mp4,
                "output": dvd_cabac_dir,
                "volume_label": "CABAC_B_DVD",
                "menu_title": "CABAC B-Frames",
                "include_menu": true,
                "chapters": [
                    {"start_ms": 0, "title": "Part 1"},
                    {"start_ms": 320, "title": "Part 2"}
                ]
            })
            .to_string(),
        ],
    );
    assert_eq!(dvd_res["verified"], true, "{dvd_res}");
    assert_eq!(dvd_res["audio_coding"], "lpcm");
    let dvd_frames = decode_dvd_vob_video_native(&dvd_cabac_dir.join("VIDEO_TS/VTS_01_1.VOB"));
    assert_eq!(
        dvd_frames.len(),
        16,
        "zero frame drops on CABAC+B-frame DVD"
    );
    assert_eq!(
        (dvd_frames[0].width, dvd_frames[0].height),
        (720, 576),
        "25fps 320x240 MP4 MUST conform to legal PAL 720x576 DVD resolution"
    );
    let (ref_y0, _, _) = rescale_yuv420p(
        &topo,
        Resampler::Bicubic,
        &cabac_b_src[0].0,
        &cabac_b_src[0].1,
        &cabac_b_src[0].2,
        320,
        240,
        720,
        576,
    );
    let psnr_dvd_0 = compute_psnr_db(&ref_y0, &dvd_frames[0].y);
    assert!(
        psnr_dvd_0 >= 28.0,
        "CABAC+B-frame MP4 -> DVD frame 0 luma PSNR must be >= 28 dB (got {psnr_dvd_0:.2} dB)"
    );
    let (ref_y8, _, _) = rescale_yuv420p(
        &topo,
        Resampler::Bicubic,
        &cabac_b_src[8].0,
        &cabac_b_src[8].1,
        &cabac_b_src[8].2,
        320,
        240,
        720,
        576,
    );
    let psnr_dvd_8 = compute_psnr_db(&ref_y8, &dvd_frames[8].y);
    assert!(
        psnr_dvd_8 >= 26.0,
        "CABAC+B-frame MP4 -> DVD B/P frame 8 luma PSNR must be >= 26 dB (got {psnr_dvd_8:.2} dB)"
    );

    // 2. Author Blu-ray BDMV from the CABAC+B-frame MP4 over `--serve` MCP RPC!
    let rpc = RpcServer::start(&data);
    let bd_rpc_dir = s.dir.join("bdmv_cabac_rpc");
    let bd_rpc = rpc.call_disc_mastering(json!({
        "action": "author_bdmv",
        "source": cabac_b_mp4,
        "output": bd_rpc_dir,
        "volume_label": "CABAC_RPC_BD",
        "disc_title": "CABAC RPC Blu-ray",
        "chapters": [
            {"start_ms": 0, "title": "Ch 1"},
            {"start_ms": 320, "title": "Ch 2"}
        ]
    }));
    assert_eq!(bd_rpc["verified"], true, "{bd_rpc}");
    assert_eq!(bd_rpc["width"], 720);
    assert_eq!(bd_rpc["height"], 576);
    assert_eq!(bd_rpc["video_coding"], "h264");
    assert_eq!(bd_rpc["audio_coding"], "lpcm");
    let bd_frames = decode_bdmv_m2ts_h264_native(&bd_rpc_dir.join("BDMV/STREAM/00000.m2ts"));
    assert_eq!(
        bd_frames.len(),
        16,
        "zero frame drops on CABAC+B-frame BDMV"
    );
    assert_eq!(
        (bd_frames[0].width, bd_frames[0].height),
        (720, 576),
        "320x240 25fps input must conform to legal Blu-ray HDMV 720x576"
    );
    let (ref_bd_y0, _, _) = rescale_yuv420p(
        &topo,
        Resampler::Bicubic,
        &cabac_b_src[0].0,
        &cabac_b_src[0].1,
        &cabac_b_src[0].2,
        320,
        240,
        720,
        576,
    );
    let psnr_bd_0 = compute_psnr_db(&ref_bd_y0, &bd_frames[0].y);
    let psnr_bd_8 = compute_psnr_db(&ref_y8, &bd_frames[8].y);
    assert!(
        psnr_bd_0 >= 28.0,
        "CABAC+B-frame BDMV frame 0 PSNR {psnr_bd_0:.2} dB < 28 dB"
    );
    assert!(
        psnr_bd_8 >= 26.0,
        "CABAC+B-frame BDMV frame 8 PSNR {psnr_bd_8:.2} dB < 26 dB"
    );

    // 3. 1920x1080 Constrained Baseline MP4 -> DVD (720x480) & Blu-ray (1920x1080) with real PSNR!
    let hd_mp4 = s.dir.join("baseline_1080p.mp4");
    let hd_src = write_native_h264_mp4(&hd_mp4, 1920, 1080, 30, 4, false, 0, 523.25);

    let dvd_1080_dir = s.dir.join("dvd_from_1080p");
    let dvd_1080_rpc = rpc.call_disc_mastering(json!({
        "action": "author_dvd",
        "source": hd_mp4,
        "output": dvd_1080_dir,
        "volume_label": "HD1080_DVD",
        "menu_title": "1080p Master"
    }));
    assert_eq!(dvd_1080_rpc["verified"], true, "{dvd_1080_rpc}");
    let dvd_1080_frames = decode_dvd_vob_video_native(&dvd_1080_dir.join("VIDEO_TS/VTS_01_1.VOB"));
    assert_eq!(dvd_1080_frames.len(), 4);
    assert_eq!(
        (dvd_1080_frames[0].width, dvd_1080_frames[0].height),
        (720, 480)
    );
    let (ref_1080_dvd, _, _) = rescale_yuv420p(
        &topo,
        Resampler::Bicubic,
        &hd_src[0].0,
        &hd_src[0].1,
        &hd_src[0].2,
        1920,
        1080,
        720,
        480,
    );
    let psnr_1080_dvd = compute_psnr_db(&ref_1080_dvd, &dvd_1080_frames[0].y);
    assert!(
        psnr_1080_dvd >= 28.0,
        "1080p Baseline -> DVD PSNR {psnr_1080_dvd:.2} dB < 28 dB"
    );

    let bd_1080_dir = s.dir.join("bdmv_from_1080p");
    let bd_1080_res = cli_json(
        &data,
        &[
            "--disc-mastering",
            "author_bdmv",
            &json!({
                "source": hd_mp4,
                "output": bd_1080_dir,
                "volume_label": "HD1080_BD",
                "disc_title": "1080p Blu-ray"
            })
            .to_string(),
        ],
    );
    assert_eq!(bd_1080_res["verified"], true, "{bd_1080_res}");
    let bd_1080_frames = decode_bdmv_m2ts_h264_native(&bd_1080_dir.join("BDMV/STREAM/00000.m2ts"));
    assert_eq!(bd_1080_frames.len(), 4);
    assert_eq!(
        (bd_1080_frames[0].width, bd_1080_frames[0].height),
        (1920, 1080)
    );
    let psnr_1080_bd = compute_psnr_db(&hd_src[0].0, &bd_1080_frames[0].y);
    assert!(
        psnr_1080_bd >= 30.0,
        "1080p Baseline -> BDMV PSNR {psnr_1080_bd:.2} dB < 30 dB"
    );

    // 4. When `ffmpeg` + `libx264` is available on the host, ALSO test real ffmpeg High/CABAC/B-frames,
    //    Main/CABAC, and 1080p Baseline (`testsrc2` & `smptebars`) with PSNR against ffmpeg's own decode!
    if has_tool("ffmpeg", "-version") && has_ffmpeg_encoder("libx264") {
        for (tag, src_expr, w, h, fps, profile_args, exp_dvd_size) in [
            (
                "high_cabac_b_320",
                "testsrc2=size=320x240:rate=25:duration=1.0",
                320usize,
                240usize,
                25,
                vec!["-profile:v", "high", "-bf", "2"],
                (720usize, 576usize),
            ),
            (
                "main_cabac_720",
                "smptebars=size=720x480:rate=30:duration=0.6",
                720usize,
                480usize,
                30,
                vec!["-profile:v", "main", "-bf", "2"],
                (720usize, 480usize),
            ),
            (
                "baseline_1080p",
                "smptebars=size=1920x1080:rate=24:duration=0.25",
                1920usize,
                1080usize,
                24,
                vec!["-profile:v", "baseline", "-bf", "0"],
                (720usize, 480usize),
            ),
        ] {
            let mp4 = s.dir.join(format!("ff_{tag}.mp4"));
            let mut cmd = Command::new("ffmpeg");
            cmd.args([
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                src_expr,
                "-f",
                "lavfi",
                "-i",
                &format!(
                    "sine=frequency=440:sample_rate=48000:duration={}",
                    if fps == 24 { "0.25" } else { "0.6" }
                ),
                "-c:v",
                "libx264",
            ]);
            cmd.args(&profile_args);
            cmd.args([
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "18",
                "-c:a",
                "aac",
                "-ac",
                "2",
                "-b:a",
                "128k",
                mp4.to_str().unwrap(),
            ]);
            let st = cmd.status().unwrap();
            assert!(st.success(), "ffmpeg libx264 {tag} generation failed");

            let (exp_bd_w, exp_bd_h) = if w == 320 && h == 240 {
                (720usize, 576usize)
            } else {
                (w, h)
            };
            let ref_gray = if (exp_bd_w, exp_bd_h) == (w, h) {
                decode_gray_frames_with_ffmpeg(&mp4, w, h)
            } else {
                decode_gray_frames_scaled_with_ffmpeg(&mp4, exp_bd_w, exp_bd_h)
            };
            let bd_out = s.dir.join(format!("ff_bd_{tag}"));
            let bd_json = cli_json(
                &data,
                &[
                    "--disc-mastering",
                    "author_bdmv",
                    &json!({"source": mp4, "output": bd_out}).to_string(),
                ],
            );
            assert_eq!(
                bd_json["verified"], true,
                "ffmpeg libx264 {tag} -> BDMV failed: {bd_json}"
            );
            let m2ts = bd_out.join("BDMV/STREAM/00000.m2ts");
            let (mw, mh, mf) = ffprobe_video_info(&m2ts);
            assert_eq!((mw, mh, mf as usize), (exp_bd_w, exp_bd_h, ref_gray.len()));
            let bd_gray = decode_gray_frames_with_ffmpeg(&m2ts, exp_bd_w, exp_bd_h);
            let psnr_f0 = compute_psnr_db(&ref_gray[0], &bd_gray[0]);
            let psnr_mid =
                compute_psnr_db(&ref_gray[ref_gray.len() / 2], &bd_gray[ref_gray.len() / 2]);
            assert!(
                psnr_f0 >= 25.0 && psnr_mid >= 24.0,
                "libx264 {tag} -> BDMV fidelity too low: f0={psnr_f0:.2} dB, mid={psnr_mid:.2} dB"
            );

            let dvd_out = s.dir.join(format!("ff_dvd_{tag}"));
            let dvd_json = cli_json(
                &data,
                &[
                    "--disc-mastering",
                    "author_dvd",
                    &json!({"source": mp4, "output": dvd_out}).to_string(),
                ],
            );
            assert_eq!(
                dvd_json["verified"], true,
                "ffmpeg libx264 {tag} -> DVD failed: {dvd_json}"
            );
            let vob = dvd_out.join("VIDEO_TS/VTS_01_1.VOB");
            let (vw, vh, vf) = ffprobe_video_info(&vob);
            assert_eq!(
                (vw, vh),
                exp_dvd_size,
                "libx264 {tag} -> DVD must emit legal resolution"
            );
            assert_eq!(vf as usize, ref_gray.len());
            let aud = decode_s16le_audio_with_ffmpeg(&vob);
            assert!(aud.len() >= 16_000, "libx264 {tag} -> DVD audio dropped");
        }
    }
}

// ---------------------------------------------------------------------------
// Blocker #3: HEVC Main Profile MP4 (`hvc1`/`hev1`) -> DVD-Video & Blu-ray
// ---------------------------------------------------------------------------

#[test]
fn hevc_main_profile_mp4_authors_dvd_and_bdmv_with_real_visual_fidelity() {
    let s = Scratch::new("hevc-mp4-author");
    let data = s.dir.join("data");
    fs::create_dir_all(&data).unwrap();

    // 1. Pure-Rust non-PCM HEVC Main Profile 8-bit 4:2:0 (`hvc1` with conformance crop 64x64 -> 64x48)
    let hevc_mp4 = s.dir.join("native_hevc_main.mp4");
    hevc_fixture::write_hevc_hvc1_mp4(&hevc_mp4, 64, 64, 16, 25, 10);

    let dvd_dir = s.dir.join("dvd_from_hevc");
    let dvd_res = cli_json(
        &data,
        &[
            "--disc-mastering",
            "author_dvd",
            &json!({
                "source": hevc_mp4,
                "output": dvd_dir,
                "volume_label": "HEVC_DVD",
                "menu_title": "HEVC Main Title"
            })
            .to_string(),
        ],
    );
    assert_eq!(
        dvd_res["verified"], true,
        "HEVC Main MP4 -> DVD must succeed without PCM refusal: {dvd_res}"
    );
    let dvd_frames = decode_dvd_vob_video_native(&dvd_dir.join("VIDEO_TS/VTS_01_1.VOB"));
    assert_eq!(dvd_frames.len(), 10);
    assert_eq!((dvd_frames[0].width, dvd_frames[0].height), (720, 576));
    assert_ne!(
        dvd_frames[0].y, dvd_frames[1].y,
        "HEVC temporal motion must be preserved in DVD VOB"
    );

    let bd_dir = s.dir.join("bdmv_from_hevc");
    let bd_res = cli_json(
        &data,
        &[
            "--disc-mastering",
            "author_bdmv",
            &json!({
                "source": hevc_mp4,
                "output": bd_dir,
                "volume_label": "HEVC_BD",
                "disc_title": "HEVC Main Blu-ray"
            })
            .to_string(),
        ],
    );
    assert_eq!(
        bd_res["verified"], true,
        "HEVC Main MP4 -> BDMV must succeed: {bd_res}"
    );
    assert_eq!(bd_res["width"], 720);
    assert_eq!(bd_res["height"], 576);
    let bd_frames = decode_bdmv_m2ts_h264_native(&bd_dir.join("BDMV/STREAM/00000.m2ts"));
    assert_eq!(bd_frames.len(), 10);
    assert_eq!((bd_frames[0].width, bd_frames[0].height), (720, 576));
    assert_ne!(
        bd_frames[0].y, bd_frames[1].y,
        "HEVC temporal motion must be preserved in BDMV"
    );

    // 2. When `ffmpeg` + `libx265` is available on the host, ALSO test real `libx265` HEVC Main MP4
    //    (default WPP + SAO + B-pyramid + AMP!) -> DVD-Video & Blu-ray with real PSNR check!
    if has_tool("ffmpeg", "-version") && has_ffmpeg_encoder("libx265") {
        let x265_mp4 = s.dir.join("libx265_testsrc2.mp4");
        let st = Command::new("ffmpeg")
            .args([
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=320x240:rate=25:duration=0.8",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=523:sample_rate=48000:duration=0.8",
                "-c:v",
                "libx265",
                "-tag:v",
                "hvc1",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "20",
                "-c:a",
                "aac",
                "-ac",
                "2",
                "-b:a",
                "128k",
                x265_mp4.to_str().unwrap(),
            ])
            .status()
            .unwrap();
        assert!(st.success(), "ffmpeg libx265 generation failed");

        let ref_gray = decode_gray_frames_scaled_with_ffmpeg(&x265_mp4, 720, 576);
        let bd_x265 = s.dir.join("bdmv_libx265");
        let bd_j = cli_json(
            &data,
            &[
                "--disc-mastering",
                "author_bdmv",
                &json!({"source": x265_mp4, "output": bd_x265}).to_string(),
            ],
        );
        assert_eq!(bd_j["verified"], true, "libx265 -> BDMV failed: {bd_j}");
        assert_eq!(bd_j["width"], 720);
        assert_eq!(bd_j["height"], 576);
        let m2ts = bd_x265.join("BDMV/STREAM/00000.m2ts");
        let bd_gray = decode_gray_frames_with_ffmpeg(&m2ts, 720, 576);
        assert_eq!(bd_gray.len(), ref_gray.len());
        let psnr_0 = compute_psnr_db(&ref_gray[0], &bd_gray[0]);
        let psnr_mid = compute_psnr_db(&ref_gray[ref_gray.len() / 2], &bd_gray[ref_gray.len() / 2]);
        assert!(
            psnr_0 >= 25.0 && psnr_mid >= 24.0,
            "libx265 HEVC -> BDMV PSNR too low: f0={psnr_0:.2} dB, mid={psnr_mid:.2} dB"
        );

        let dvd_x265 = s.dir.join("dvd_libx265");
        let dvd_j = cli_json(
            &data,
            &[
                "--disc-mastering",
                "author_dvd",
                &json!({"source": x265_mp4, "output": dvd_x265}).to_string(),
            ],
        );
        assert_eq!(dvd_j["verified"], true, "libx265 -> DVD failed: {dvd_j}");
        let (vw, vh, vf) = ffprobe_video_info(&dvd_x265.join("VIDEO_TS/VTS_01_1.VOB"));
        assert_eq!(
            (vw, vh),
            (720, 576),
            "25fps libx265 -> DVD must conform to PAL 720x576"
        );
        assert_eq!(vf as usize, ref_gray.len());
    }
}

// ---------------------------------------------------------------------------
// Blocker #6: MP3 CD Encoding Fidelity (Pitch, Unity RMS, Unclipped, Passthrough)
// ---------------------------------------------------------------------------

#[test]
fn mp3_cd_authoring_preserves_pitch_unity_gain_and_bit_exact_passthrough() {
    let s = Scratch::new("mp3-cd-fidelity");
    let data = s.dir.join("data");
    fs::create_dir_all(&data).unwrap();

    cli_json(&data, &["--settings-set", "burn.mp3_bitrate_kbps=192"]);
    assert_eq!(
        cli_json(&data, &["--settings-get", "burn.mp3_bitrate_kbps"])["value"],
        192
    );

    let wav_track = s.dir.join("song1_440hz.wav");
    write_tone_wav(&wav_track, 44_100, 2, 440.0, 600);
    let flac_track = s.dir.join("song2_440hz.flac");
    write_flac_from_wav(&wav_track, &flac_track, false);

    // Pre-encoded MP3 track for bit-exact passthrough verification!
    let passthrough_mp3 = s.dir.join("song3_passthrough.mp3");
    let raw_src = disc_library::disc_mastering::cdda::decode_audio_file(&wav_track).unwrap();
    let stereo_44k = disc_library::disc_mastering::cdda::resample_to_stereo(&raw_src, 44_100);
    let (pt_bytes, _, _) = encode_stereo_44k1_to_mp3(&stereo_44k, 192).unwrap();
    fs::write(&passthrough_mp3, &pt_bytes).unwrap();

    let mp3_iso = s.dir.join("roadtrip_mp3.iso");
    let req = json!({
        "album_title": "Roadtrip Collection",
        "album_performer": "Acoustic Duo",
        "volume_label": "ROADTRIP_MP3",
        "genre": "Folk",
        "date": "2026",
        "output": mp3_iso,
        "write_playlist": true,
        "tracks": [
            {"source": wav_track, "title": "Sunrise Highway", "performer": "Acoustic Duo"},
            {"source": flac_track, "title": "Mountain Pass", "performer": "Acoustic Duo"},
            {"source": passthrough_mp3, "title": "Passthrough Cut", "performer": "Acoustic Duo"}
        ]
    });
    let res = cli_json(
        &data,
        &["--disc-mastering", "author_mp3_cd", &req.to_string()],
    );
    assert_eq!(res["verified"], true, "{res}");
    assert_eq!(res["bitrate_kbps"], 192);
    assert_eq!(res["track_count"], 3);
    assert_eq!(res["playlist_written"], true);

    // Verify passthrough MP3 audio frames pass through BIT-EXACT (zero re-encoding, playback-only ID3v2.3 header)!
    let rep = verify_iso_image(&mp3_iso).unwrap();
    assert!(rep.verified);
    let tracks_arr = res["tracks"].as_array().unwrap();
    assert_eq!(tracks_arr[0]["source_kind"], "encoded_mp3");
    assert_eq!(tracks_arr[1]["source_kind"], "encoded_mp3");
    assert_eq!(tracks_arr[2]["source_kind"], "verified_mp3");
    let iso_bytes = fs::read(&mp3_iso).unwrap();
    let pt_disc_path = tracks_arr[2]["disc_path"].as_str().unwrap();
    let (pt_lba, pt_size, _) = rep.udf_files[pt_disc_path];
    let pt_iso_bytes = &iso_bytes
        [(pt_lba as usize) * SECTOR_SIZE..(pt_lba as usize) * SECTOR_SIZE + pt_size as usize];
    assert!(
        pt_iso_bytes.starts_with(b"ID3\x03\x00"),
        "MP3 CD track should carry playback-only ID3v2.3 header"
    );
    let (_, _, _, _, pt_clean_frames) = verify_mp3_bytes(pt_iso_bytes).unwrap();
    assert_eq!(
        pt_clean_frames,
        pt_bytes.as_slice(),
        "Existing MP3 input in author_mp3_cd must pass through MPEG frames bit-for-bit!"
    );

    // Extract MP3 tracks directly from the ISO extents and check pitch, unity gain, and waveform correlation!
    let src_l: Vec<f32> = stereo_44k.iter().map(|lr| lr[0]).collect();
    let src_rms = rms_f32(&src_l);

    for (idx, tr) in tracks_arr.iter().enumerate() {
        let disc_rel = tr["disc_path"].as_str().unwrap();
        let (lba, size_bytes, _) = rep.udf_files[disc_rel];
        let start = (lba as usize) * SECTOR_SIZE;
        let mp3_bytes = &iso_bytes[start..start + size_bytes as usize];

        let decoded = decode_mp3_bytes(mp3_bytes, Path::new(disc_rel)).expect("decode MP3 track");
        assert_eq!(decoded.sample_rate, 44_100);
        assert_eq!(decoded.channels, 2);
        let dec_l: Vec<f32> = decoded.samples.iter().step_by(2).copied().collect();
        let dec_rms = rms_f32(&dec_l);
        let gain_db = 20.0 * (dec_rms / src_rms).log10();
        let peak = dec_l.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let dom_hz = dominant_freq_hz(&dec_l, 44_100, 380, 500);
        let corr = best_lag_correlation(&src_l, &dec_l, 1200);

        assert!(
            gain_db.abs() < 1.0,
            "MP3 CD track {idx} ({disc_rel}) RMS gain drifted {gain_db:+.2} dB (must be ~0 dB, NO +23 dB clipping!)"
        );
        assert!(peak < 0.98, "MP3 CD track {idx} clipped: peak={peak}");
        assert!(
            (dom_hz - 440.0).abs() <= 4.0,
            "MP3 CD track {idx} pitch wrong: dominant={dom_hz} Hz (expected 440 Hz)"
        );
        assert!(
            corr > 0.99,
            "MP3 CD track {idx} waveform correlation too low: {corr:.4}"
        );

        // External decoder cross-check via `ffmpeg` or `gst-launch-1.0 mpg123audiodec` when available!
        let tmp_mp3 = s.dir.join(format!("ext_check_{idx}.mp3"));
        fs::write(&tmp_mp3, mp3_bytes).unwrap();
        if has_tool("ffmpeg", "-version") {
            let ext_i16 = decode_s16le_audio_with_ffmpeg(&tmp_mp3);
            let ext_l: Vec<f32> = ext_i16
                .iter()
                .step_by(2)
                .map(|&v| f32::from(v) / 32768.0)
                .collect();
            let ext_corr = best_lag_correlation(&src_l, &ext_l, 1200);
            let ext_db = 20.0 * (rms_f32(&ext_l) / src_rms).log10();
            assert!(
                ext_corr > 0.99 && ext_db.abs() < 1.0,
                "ffmpeg MP3 decode fidelity check failed on track {idx}: corr={ext_corr:.4}, db={ext_db:+.2}"
            );
        } else if has_tool("gst-launch-1.0", "--version") && has_gst_element("mpg123audiodec") {
            let raw_out = s.dir.join(format!("ext_check_{idx}.s16"));
            let st = Command::new("gst-launch-1.0")
                .args([
                    "-q",
                    "filesrc",
                    &format!("location={}", tmp_mp3.display()),
                    "!",
                    "mpegaudioparse",
                    "!",
                    "mpg123audiodec",
                    "!",
                    "audioconvert",
                    "!",
                    "audio/x-raw,format=S16LE,channels=2,rate=44100",
                    "!",
                    "filesink",
                    &format!("location={}", raw_out.display()),
                ])
                .status()
                .unwrap();
            assert!(st.success(), "mpg123audiodec failed on track {idx}");
            let raw = fs::read(&raw_out).unwrap();
            let ext_l: Vec<f32> = raw
                .chunks_exact(4)
                .map(|c| f32::from(i16::from_le_bytes([c[0], c[1]])) / 32768.0)
                .collect();
            let ext_corr = best_lag_correlation(&src_l, &ext_l, 1200);
            let ext_db = 20.0 * (rms_f32(&ext_l) / src_rms).log10();
            assert!(
                ext_corr > 0.99 && ext_db.abs() < 1.0,
                "mpg123audiodec cross-check failed on track {idx}: corr={ext_corr:.4}, db={ext_db:+.2}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Blocker #7: Audio CD-DA MP3 Input + 48 kHz Mono->Stereo Unity Gain + Atomic Cleanup
// ---------------------------------------------------------------------------

#[test]
fn audio_cdda_supports_mp3_input_unity_mono_gain_flac_and_atomic_failure_cleanup() {
    let s = Scratch::new("cdda-mp3-mono");
    let data = s.dir.join("data");
    fs::create_dir_all(&data).unwrap();

    // Track 1: 48 kHz MONO sine wave -> MUST resample to 44.1 kHz stereo at 1.0x UNITY gain (NOT +3 dB / 1.414x)!
    let mono_wav = s.dir.join("t1_48k_mono.wav");
    let mono_src = write_mono_pure_sine_wav(&mono_wav, 48_000, 440.0, 16_000.0, 500);
    let mono_src_f32: Vec<f32> = mono_src.iter().map(|&v| f32::from(v) / 32768.0).collect();
    let expected_mono_rms = rms_f32(&mono_src_f32);

    // Track 2: Real MP3 input (use real LAME VBR Joint-Stereo when gst/ffmpeg present, plus native MP3!)
    let mp3_src_wav = s.dir.join("t2_src.wav");
    write_tone_wav(&mp3_src_wav, 44_100, 2, 554.37, 450);
    let mp3_track = s.dir.join("t2_real.mp3");
    if has_tool("ffmpeg", "-version") && has_ffmpeg_encoder("libmp3lame") {
        let st = Command::new("ffmpeg")
            .args([
                "-y",
                "-v",
                "error",
                "-i",
                mp3_src_wav.to_str().unwrap(),
                "-c:a",
                "libmp3lame",
                "-q:a",
                "2",
                mp3_track.to_str().unwrap(),
            ])
            .status()
            .unwrap();
        assert!(st.success());
    } else if has_tool("gst-launch-1.0", "--version") && has_gst_element("lamemp3enc") {
        let st = Command::new("gst-launch-1.0")
            .args([
                "-q",
                "filesrc",
                &format!("location={}", mp3_src_wav.display()),
                "!",
                "wavparse",
                "!",
                "audioconvert",
                "!",
                "lamemp3enc",
                "target=quality",
                "quality=2",
                "!",
                "xingmux",
                "!",
                "filesink",
                &format!("location={}", mp3_track.display()),
            ])
            .status()
            .unwrap();
        assert!(st.success(), "lamemp3enc failed");
    } else {
        let pcm = disc_library::disc_mastering::cdda::decode_audio_file(&mp3_src_wav).unwrap();
        let st = disc_library::disc_mastering::cdda::resample_to_stereo(&pcm, 44_100);
        let (bytes, _, _) = encode_stereo_44k1_to_mp3(&st, 192).unwrap();
        fs::write(&mp3_track, bytes).unwrap();
    }

    // Track 3: FLAC track
    let flac_track = s.dir.join("t3_lossless.flac");
    write_flac_from_wav(&mp3_src_wav, &flac_track, false);

    let cue_path = s.dir.join("mixed_album.cue");
    let req = json!({
        "album_title": "Mixed Format Concert",
        "album_performer": "Studio Ensemble",
        "catalog": "0123456789012",
        "genre": "Classical",
        "date": "2026",
        "output": cue_path,
        "write_cdtext_binary": true,
        "tracks": [
            {"source": mono_wav, "title": "Mono Unity 48k", "performer": "Ensemble", "isrc": "USRC12600001"},
            {"source": mp3_track, "title": "Native MP3 Cut", "performer": "Ensemble", "pregap_frames": 75, "isrc": "USRC12600002"},
            {"source": flac_track, "title": "FLAC Finale", "performer": "Ensemble", "isrc": "USRC12600003"}
        ]
    });
    let res = cli_json(
        &data,
        &["--disc-mastering", "author_cdda", &req.to_string()],
    );
    assert_eq!(res["verified"], true, "{res}");
    assert_eq!(res["tracks"].as_array().unwrap().len(), 3);
    assert_eq!(
        res["total_bytes"].as_u64().unwrap() % CDDA_FRAME_BYTES as u64,
        0
    );

    // Inspect Track 1 PCM directly in `.bin`: assert L == R and UNITY 1.0x gain (NOT +3 dB!)
    let bin_path = PathBuf::from(res["bin_path"].as_str().unwrap());
    let bin_bytes = fs::read(&bin_path).unwrap();
    let t1_frames = res["tracks"][0]["frame_count"].as_u64().unwrap() as usize;
    let t1_bytes = &bin_bytes[..t1_frames * CDDA_FRAME_BYTES];
    let mut t1_l = Vec::new();
    let mut max_lr_diff = 0i32;
    for chunk in t1_bytes.chunks_exact(4) {
        let l = i16::from_le_bytes([chunk[0], chunk[1]]);
        let r = i16::from_le_bytes([chunk[2], chunk[3]]);
        max_lr_diff = max_lr_diff.max((i32::from(l) - i32::from(r)).abs());
        t1_l.push(f32::from(l) / 32768.0);
    }
    assert_eq!(
        max_lr_diff, 0,
        "Mono-to-stereo CD-DA must duplicate L == R identically"
    );
    // Measure interior 300ms (excluding trailing CD-DA sector zero-padding)
    let interior_n = (CDDA_SAMPLE_RATE as usize * 400) / 1000;
    let t1_rms = rms_f32(&t1_l[1000..1000 + interior_n]);
    let mono_gain_db = 20.0 * (t1_rms / expected_mono_rms).log10();
    assert!(
        mono_gain_db.abs() < 0.25,
        "48kHz mono WAV -> CD-DA stereo MUST be unity 0.0 dB per channel, got {mono_gain_db:+.3} dB"
    );

    // Inspect Track 2 (MP3 input!) PCM in `.bin`: verify real 554 Hz audio signal!
    let t2_start = res["tracks"][1]["start_frame"].as_u64().unwrap() as usize * CDDA_FRAME_BYTES;
    let t2_len = res["tracks"][1]["frame_count"].as_u64().unwrap() as usize * CDDA_FRAME_BYTES;
    let t2_l: Vec<f32> = bin_bytes[t2_start..t2_start + t2_len]
        .chunks_exact(4)
        .map(|c| f32::from(i16::from_le_bytes([c[0], c[1]])) / 32768.0)
        .collect();
    let t2_dom = dominant_freq_hz(&t2_l, CDDA_SAMPLE_RATE, 500, 620);
    assert!(
        (t2_dom - 554.37).abs() <= 6.0,
        "CD-DA MP3 track decoded wrong pitch: {t2_dom} Hz (expected ~554 Hz)"
    );

    let ver = cli_json(
        &data,
        &[
            "--disc-mastering",
            "verify",
            &json!({"path": cue_path}).to_string(),
        ],
    );
    assert_eq!(ver["verified"], true);
    assert_eq!(ver["track_count"], 3);
    assert!(ver["cdt_packs_verified"].as_u64().unwrap() >= 5);

    // Atomic failure cleanup: corrupt second track leaves ZERO partial files!
    let corrupt_flac = s.dir.join("corrupt.flac");
    fs::write(
        &corrupt_flac,
        b"fLaC\x00\x00\x00\x22truncated_corrupt_stream",
    )
    .unwrap();
    let atomic_dir = s.dir.join("atomic_clean_dir");
    fs::create_dir_all(&atomic_dir).unwrap();
    let bad_out = bin_cmd(&data)
        .args([
            "--disc-mastering",
            "author_cdda",
            &json!({
                "album_title": "Atomic Rollback",
                "output": atomic_dir.join("broken.cue"),
                "write_cdtext_binary": true,
                "tracks": [
                    {"source": flac_track, "title": "Valid"},
                    {"source": corrupt_flac, "title": "Corrupt"}
                ]
            })
            .to_string(),
        ])
        .output()
        .unwrap();
    assert!(!bad_out.status.success());
    assert!(
        fs::read_dir(&atomic_dir).unwrap().next().is_none(),
        "Atomic CD-DA staging must leave zero partial files on failure"
    );
}

// ---------------------------------------------------------------------------
// Blocker #10 + Settings Persistence + R5 Anti-Spoofing + Honest Hardware Burn
// ---------------------------------------------------------------------------

#[test]
fn settings_persist_r5_rejects_spoofs_and_burns_fail_honestly_without_hardware() {
    let s = Scratch::new("persist-r5-honest");
    let data = s.dir.join("data");
    let default_out = s.dir.join("mastering_defaults_out");
    fs::create_dir_all(&data).unwrap();
    fs::create_dir_all(&default_out).unwrap();

    for pair in [
        "burn.write_speed=8",
        "burn.verify_after_burn=true",
        "burn.filesystem=udf250",
        "burn.finalize_disc=false",
        &format!("burn.output_dir={}", default_out.display()),
    ] {
        cli_json(&data, &["--settings-set", pair]);
    }
    assert_eq!(
        cli_json(&data, &["--settings-get", "burn.write_speed"])["value"],
        8
    );
    assert_eq!(
        cli_json(&data, &["--settings-get", "burn.verify_after_burn"])["value"],
        true
    );
    assert_eq!(
        cli_json(&data, &["--settings-get", "burn.filesystem"])["value"],
        "udf250"
    );
    assert_eq!(
        cli_json(&data, &["--settings-get", "burn.finalize_disc"])["value"],
        false
    );

    let sample = s.dir.join("notes.txt");
    fs::write(&sample, b"Persisted burn settings check\n").unwrap();
    let res = cli_json(
        &data,
        &[
            "--disc-mastering",
            "master_iso",
            &json!({"source": sample, "volume_label": "PERSIST_VOL"}).to_string(),
        ],
    );
    let expected_iso = default_out.join("PERSIST_VOL.iso");
    assert_eq!(res["output"], expected_iso.display().to_string());
    assert_eq!(res["filesystem"], "udf250");
    assert_eq!(res["finalized"], false);
    assert_eq!(res["verified"], true);

    // 1. Constant-grey H.264 MP4 video (pure Rust — runs on every host!) MUST be rejected by DVD & BDMV!
    let flat_grey_mp4 = s.dir.join("flat_grey.mp4");
    {
        let w = 160usize;
        let h = 112usize;
        let flat_y = vec![128u8; w * h];
        let flat_uv = vec![128u8; (w / 2) * (h / 2)];
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let enc_cfg = H264EncoderConfig {
            rate_control: RateControlMode::Cqp { qp: 18 },
            keyframe_interval: 8,
            use_cabac: false,
            b_frames: 0,
            ..H264EncoderConfig::new(w, h, 30, 1000)
        };
        let mut enc = RealH264Encoder::with_config(enc_cfg);
        let mut coded = Vec::new();
        for i in 0..4u64 {
            let pts_us = i * 33_333;
            coded.extend(enc.encode_picture(&topo, &flat_y, &flat_uv, &flat_uv, pts_us, i == 0));
        }
        coded.extend(enc.flush_pictures(&topo));
        let mut mux = Mp4Writer::create(
            &flat_grey_mp4,
            w as u32,
            h as u32,
            30,
            &MediaTags::default(),
            &[],
        )
        .expect("flat mp4");
        mux.set_video_config(enc.avcc_record());
        for (cf, _) in &coded {
            mux.write_video_sample_at(&cf.avcc_sample, cf.keyframe, 0)
                .expect("flat sample");
        }
        mux.finish().expect("finish flat mp4");
    }

    for (action, out_sub) in [
        ("author_dvd", "bad_grey_dvd"),
        ("author_bdmv", "bad_grey_bd"),
    ] {
        let out = bin_cmd(&data)
            .args([
                "--disc-mastering",
                action,
                &json!({"source": flat_grey_mp4, "output": s.dir.join(out_sub)}).to_string(),
            ])
            .output()
            .unwrap();
        assert!(
            !out.status.success(),
            "R5 violation: {action} accepted constant-grey video"
        );
        let err = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            err.contains("constant-value luma"),
            "unexpected error from {action}: {err}"
        );
    }

    // 2. HE-AAC (SBR AOT=5) config MUST be rejected cleanly per R5!
    assert!(
        aac_lc::validate_aac_lc_config(&[0x2B, 0x92]).is_err(),
        "HE-AAC SBR AudioSpecificConfig must be rejected cleanly"
    );

    // 3. Dropped-audio spoof in DVD VOB MUST be rejected by `verify`, with scoped-failure isolation!
    let real_clip = s.dir.join("real.m2v");
    let real_wav = s.dir.join("real.wav");
    write_mpeg2_sample(&real_clip);
    write_tone_wav(&real_wav, 48_000, 2, 440.0, 400);
    let good_dvd = s.dir.join("good_dvd");
    let good_res = cli_json(
        &data,
        &[
            "--disc-mastering",
            "author_dvd",
            &json!({"source": real_clip, "source_audio": real_wav, "output": good_dvd}).to_string(),
        ],
    );
    assert_eq!(good_res["verified"], true);

    let spoof_dvd = s.dir.join("spoof_dropped_audio_dvd");
    fs::create_dir_all(spoof_dvd.join("VIDEO_TS")).unwrap();
    for entry in fs::read_dir(good_dvd.join("VIDEO_TS")).unwrap().flatten() {
        fs::copy(
            entry.path(),
            spoof_dvd.join("VIDEO_TS").join(entry.file_name()),
        )
        .unwrap();
    }
    let spoof_vob_path = spoof_dvd.join("VIDEO_TS/VTS_01_1.VOB");
    let mut vob_bytes = fs::read(&spoof_vob_path).unwrap();
    for sec in vob_bytes.chunks_exact_mut(SECTOR_SIZE) {
        if sec[14..18] == [0x00, 0x00, 0x01, 0xBD] {
            sec[17] = 0xBE;
        }
    }
    fs::write(&spoof_vob_path, &vob_bytes).unwrap();
    assert!(!bin_cmd(&data)
        .args([
            "--disc-mastering",
            "verify",
            &json!({"path": spoof_dvd}).to_string()
        ])
        .output()
        .unwrap()
        .status
        .success());
    // Scoped failure isolation: unrelated subsequent verification of `good_dvd` still passes!
    assert_eq!(
        cli_json(
            &data,
            &[
                "--disc-mastering",
                "verify",
                &json!({"path": good_dvd}).to_string()
            ]
        )["verified"],
        true
    );

    // 4. Honest refusal on physical burn without hardware (both ISO and Audio CD `.cue`)!
    let cue_path = s.dir.join("honest_burn.cue");
    cli_json(
        &data,
        &[
            "--disc-mastering",
            "author_cdda",
            &json!({"output": cue_path, "tracks": [{"source": real_wav, "title": "T1"}]})
                .to_string(),
        ],
    );
    for (action, img) in [
        ("burn_disc", &expected_iso),
        ("burn_audio_cd", &cue_path),
        ("burn_disc", &cue_path),
    ] {
        let out = bin_cmd(&data)
            .args([
                "--disc-mastering",
                action,
                &json!({"image": img, "device": "/dev/nonexistent-optical-burner"}).to_string(),
            ])
            .output()
            .unwrap();
        assert!(
            !out.status.success(),
            "{action} without hardware must fail honestly"
        );
    }
    assert!(cli_json(&data, &["--disc-mastering", "list_burners"])["burners"].is_array());
}

// ---------------------------------------------------------------------------
// Loops Deep Pre-Audit Regression #1: Non-black DVD VOB video across all
// repro dimensions & framerates (640x480 @ 29.97/30/23.976, 854x480, 480x480, 720x400)
// ---------------------------------------------------------------------------

#[test]
fn dvd_vob_authors_non_black_high_psnr_frames_across_single_axis_and_ntsc_pal_rates() {
    let s = Scratch::new("dvd-single-axis-repro");
    let data = s.dir.join("data");
    fs::create_dir_all(&data).unwrap();
    let rpc = RpcServer::start(&data);
    let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);

    // 1. Native H.264 MP4 across 640x480 @ 30 & 24 fps, 854x480 @ 30 fps, 480x480 @ 30 fps, 720x400 @ 30 fps!
    for (idx, (w, h, fps, use_rpc)) in [
        (640usize, 480usize, 30u32, false),
        (640, 480, 24, true),
        (854, 480, 30, false),
        (480, 480, 30, true),
        (720, 400, 30, false),
    ]
    .into_iter()
    .enumerate()
    {
        let mp4 = s.dir.join(format!("repro_h264_{w}x{h}_{fps}fps.mp4"));
        let src = write_native_h264_mp4(&mp4, w, h, fps, 6, true, 0, 440.0);
        let dvd_out = s.dir.join(format!("dvd_h264_{idx}_{w}x{h}"));
        let res = if use_rpc {
            rpc.call_disc_mastering(json!({
                "action": "author_dvd",
                "source": mp4,
                "output": dvd_out,
                "volume_label": "REPRO_DVD"
            }))
        } else {
            cli_json(
                &data,
                &[
                    "--disc-mastering",
                    "author_dvd",
                    &json!({"source": mp4, "output": dvd_out, "volume_label": "REPRO_DVD"})
                        .to_string(),
                ],
            )
        };
        assert_eq!(res["verified"], true, "failed on {w}x{h}@{fps}: {res}");
        let vob = dvd_out.join("VIDEO_TS/VTS_01_1.VOB");
        let frames = decode_dvd_vob_video_native(&vob);
        assert_eq!(frames.len(), 6, "{w}x{h}@{fps} frame count");
        assert_eq!((frames[0].width, frames[0].height), (720, 480));
        // Assert real non-black luma AND non-zero chroma matching rescaled source!
        let (ref_y, ref_u, ref_v) = rescale_yuv420p(
            &topo,
            Resampler::Bicubic,
            &src[0].0,
            &src[0].1,
            &src[0].2,
            w,
            h,
            720,
            480,
        );
        let min_y = *frames[0].y.iter().min().unwrap();
        let max_y = *frames[0].y.iter().max().unwrap();
        assert!(
            max_y > 180 && max_y - min_y > 120,
            "{w}x{h}@{fps} VOB frame luma collapsed: min={min_y}, max={max_y}"
        );
        let psnr_y = compute_psnr_db(&ref_y, &frames[0].y);
        let psnr_u = compute_psnr_db(&ref_u, &frames[0].cb);
        let psnr_v = compute_psnr_db(&ref_v, &frames[0].cr);
        assert!(
            psnr_y >= 28.0 && psnr_u >= 28.0 && psnr_v >= 28.0,
            "{w}x{h}@{fps} VOB PSNR too low: Y={psnr_y:.2}, U={psnr_u:.2}, V={psnr_v:.2}"
        );
        if has_tool("ffmpeg", "-version") {
            let out = Command::new("ffmpeg")
                .args([
                    "-v",
                    "error",
                    "-xerror",
                    "-i",
                    vob.to_str().unwrap(),
                    "-an",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "yuv420p",
                    "pipe:1",
                ])
                .output()
                .expect("ffmpeg yuv420p decode");
            assert!(
                out.status.success() && out.stderr.is_empty(),
                "ffmpeg -v error -xerror failed on {w}x{h}@{fps} VOB: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            let y_len = 720 * 480;
            let uv_len = 360 * 240;
            let frame_bytes = y_len + 2 * uv_len;
            assert_eq!(out.stdout.len(), 6 * frame_bytes);
            let ff_y0 = &out.stdout[..y_len];
            let ff_u0 = &out.stdout[y_len..y_len + uv_len];
            let ff_v0 = &out.stdout[y_len + uv_len..frame_bytes];
            let ff_psnr_y = compute_psnr_db(&ref_y, ff_y0);
            let ff_psnr_u = compute_psnr_db(&ref_u, ff_u0);
            let ff_psnr_v = compute_psnr_db(&ref_v, ff_v0);
            assert!(
                ff_psnr_y >= 30.0 && ff_psnr_u >= 30.0 && ff_psnr_v >= 30.0,
                "ffmpeg yuv420p decode of {w}x{h}@{fps} VOB had low PSNR: Y={ff_psnr_y:.2}, U={ff_psnr_u:.2}, V={ff_psnr_v:.2}"
            );
        }
    }

    // 2. Real `ffmpeg` MPEG-2 `.mpg` & H.264 `.mp4` at 29.97 (`30000/1001`) and 23.976 (`24000/1001`) fps on 640x480 & 854x480!
    if has_tool("ffmpeg", "-version") {
        for (tag, size, rate) in [
            ("mpg_640_2997", "640x480", "30000/1001"),
            ("mpg_640_23976", "640x480", "24000/1001"),
            ("mpg_854_30", "854x480", "30"),
            ("mpg_720x400_2997", "720x400", "30000/1001"),
        ] {
            let mpg = s.dir.join(format!("{tag}.mpg"));
            let st = Command::new("ffmpeg")
                .args([
                    "-y",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    &format!("testsrc2=size={size}:rate={rate}:duration=0.5"),
                    "-c:v",
                    "mpeg2video",
                    "-b:v",
                    "4000k",
                    "-f",
                    "mpeg",
                    mpg.to_str().unwrap(),
                ])
                .status()
                .unwrap();
            assert!(st.success(), "ffmpeg {tag} encode failed");
            let dvd_out = s.dir.join(format!("dvd_{tag}"));
            let res = rpc.call_disc_mastering(json!({
                "action": "author_dvd",
                "source": mpg,
                "output": dvd_out
            }));
            assert_eq!(res["verified"], true, "{tag} -> DVD failed: {res}");
            let vob = dvd_out.join("VIDEO_TS/VTS_01_1.VOB");
            let ff_frames = decode_gray_frames_with_ffmpeg(&vob, 720, 480);
            assert!(!ff_frames.is_empty());
            for (fi, frame) in ff_frames.iter().enumerate() {
                let min_v = *frame.iter().min().unwrap();
                let max_v = *frame.iter().max().unwrap();
                assert!(
                    max_v > 180 && max_v - min_v > 100,
                    "{tag} VOB frame {fi} is black/flat: min={min_v}, max={max_v}"
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Loops Deep Pre-Audit Regression #2: Failed `author_dvd` leaves zero broken
// output on disk and never overwrites existing output paths (CLI & RPC)
// ---------------------------------------------------------------------------

#[test]
fn author_dvd_cleans_up_atomically_on_failure_and_never_overwrites_existing_paths() {
    let s = Scratch::new("dvd-atomic-cleanup");
    let data = s.dir.join("data");
    fs::create_dir_all(&data).unwrap();
    let rpc = RpcServer::start(&data);

    // Build a synthetic constant-grey MP4 that fails DVD verification (`constant-value luma`).
    let flat_mp4 = s.dir.join("flat_grey_atomic.mp4");
    {
        let (w, h) = (160usize, 112usize);
        let flat_y = vec![128u8; w * h];
        let flat_uv = vec![128u8; (w / 2) * (h / 2)];
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let cfg = H264EncoderConfig {
            rate_control: RateControlMode::Cqp { qp: 18 },
            use_cabac: false,
            b_frames: 0,
            ..H264EncoderConfig::new(w, h, 30, 1000)
        };
        let mut enc = RealH264Encoder::with_config(cfg);
        let mut coded = Vec::new();
        for i in 0..4u64 {
            coded.extend(enc.encode_picture(
                &topo,
                &flat_y,
                &flat_uv,
                &flat_uv,
                i * 33_333,
                i == 0,
            ));
        }
        coded.extend(enc.flush_pictures(&topo));
        let mut mux = Mp4Writer::create(
            &flat_mp4,
            w as u32,
            h as u32,
            30,
            &MediaTags::default(),
            &[],
        )
        .unwrap();
        mux.set_video_config(enc.avcc_record());
        for (cf, _) in &coded {
            mux.write_video_sample_at(&cf.avcc_sample, cf.keyframe, 0)
                .unwrap();
        }
        mux.finish().unwrap();
    }

    // 1. CLI failure (including nested non-existent parent + iso_output) leaves ZERO dirs/files!
    let cli_fail_parent = s.dir.join("cli_nested_parent");
    let cli_fail_dir = cli_fail_parent.join("broken_dvd_cli");
    let cli_fail_iso = s.dir.join("broken_dvd_cli.iso");
    let out = bin_cmd(&data)
        .args([
            "--disc-mastering",
            "author_dvd",
            &json!({
                "source": flat_mp4,
                "output": cli_fail_dir,
                "iso_output": cli_fail_iso
            })
            .to_string(),
        ])
        .output()
        .unwrap();
    assert!(!out.status.success(), "constant-grey DVD must fail on CLI");
    assert!(
        !cli_fail_dir.exists(),
        "CLI failed author_dvd left output dir behind"
    );
    assert!(
        !cli_fail_parent.exists(),
        "CLI failed author_dvd left created parent dir behind"
    );
    assert!(
        !cli_fail_iso.exists(),
        "CLI failed author_dvd left iso_output behind"
    );

    // 2. RPC failure leaves ZERO dirs/files or `.staging` remnants!
    let rpc_workspace = s.dir.join("rpc_clean_workspace");
    fs::create_dir_all(&rpc_workspace).unwrap();
    let rpc_fail_dir = rpc_workspace.join("broken_dvd_rpc");
    let err = rpc.call_disc_mastering_err(json!({
        "action": "author_dvd",
        "source": flat_mp4,
        "output": rpc_fail_dir
    }));
    assert!(
        err.contains("constant-value luma"),
        "unexpected RPC error: {err}"
    );
    assert!(
        fs::read_dir(&rpc_workspace).unwrap().next().is_none(),
        "RPC failed author_dvd must leave zero files or staging directories in workspace"
    );

    // 3. Never overwrite an existing directory OR existing file on CLI or RPC!
    let real_clip = s.dir.join("valid_clip.m2v");
    write_mpeg2_sample(&real_clip);

    let existing_dir = s.dir.join("existing_user_dir");
    fs::create_dir_all(&existing_dir).unwrap();
    let sentinel = existing_dir.join("precious.txt");
    fs::write(&sentinel, b"DO NOT OVERWRITE\n").unwrap();

    let cli_overwrite_dir = bin_cmd(&data)
        .args([
            "--disc-mastering",
            "author_dvd",
            &json!({"source": real_clip, "output": existing_dir}).to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        !cli_overwrite_dir.status.success(),
        "CLI author_dvd must not overwrite existing dir"
    );
    assert_eq!(fs::read(&sentinel).unwrap(), b"DO NOT OVERWRITE\n");
    assert!(!existing_dir.join("VIDEO_TS").exists());

    let rpc_err_dir = rpc.call_disc_mastering_err(json!({
        "action": "author_dvd",
        "source": real_clip,
        "output": existing_dir
    }));
    assert!(
        rpc_err_dir.contains("already exists"),
        "unexpected error: {rpc_err_dir}"
    );
    assert_eq!(fs::read(&sentinel).unwrap(), b"DO NOT OVERWRITE\n");

    let existing_file = s.dir.join("existing_user_file");
    fs::write(&existing_file, b"KEEP FILE\n").unwrap();
    let rpc_err_file = rpc.call_disc_mastering_err(json!({
        "action": "author_dvd",
        "source": real_clip,
        "output": existing_file
    }));
    assert!(
        rpc_err_file.contains("already exists"),
        "unexpected error: {rpc_err_file}"
    );
    assert_eq!(fs::read(&existing_file).unwrap(), b"KEEP FILE\n");
}

// ---------------------------------------------------------------------------
// Loops Deep Pre-Audit Regression #3 & #5: Strict numeric validation (zero
// `as u32` wrap, clamp, or silent fallback), `operation_defaults` across all 3
// settings surfaces, and strict MCP `tools/list` schema
// ---------------------------------------------------------------------------

#[test]
fn strict_numeric_validation_operation_defaults_and_mcp_schema_across_all_surfaces() {
    let s = Scratch::new("strict-numeric-all-surfaces");
    let data = s.dir.join("data");
    fs::create_dir_all(&data).unwrap();

    // Seed clean initial studio.json so we can verify rejected writes leave it byte-identical.
    cli_json(&data, &["--settings-set", "burn.write_speed=8"]);
    cli_json(&data, &["--settings-set", "burn.mp3_bitrate_kbps=192"]);
    let studio_path = data.join("studio.json");
    let baseline_studio = fs::read(&studio_path).expect("studio.json written");

    let rpc = RpcServer::start(&data);

    // 1. Verify MCP `tools/list` declares strict `disc_mastering` schema (`additionalProperties: false`).
    let tools_env = rpc.request(json!({
        "jsonrpc": "2.0",
        "id": 100,
        "method": "tools/list",
        "params": {}
    }));
    let dm_tool = tools_env["result"]["tools"]
        .as_array()
        .expect("tools array")
        .iter()
        .find(|t| t["name"] == "disc_mastering")
        .expect("disc_mastering tool in tools/list");
    assert_eq!(dm_tool["inputSchema"]["additionalProperties"], json!(false));
    assert_eq!(
        dm_tool["inputSchema"]["properties"]["write_speed"]["maximum"],
        json!(4_294_967_295u64)
    );
    assert_eq!(
        dm_tool["inputSchema"]["properties"]["mp3_bitrate_kbps"]["enum"],
        json!([32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320])
    );

    // Mixing `"input"` and sibling arguments on MCP `tools/call` must be rejected.
    let mixed_err = rpc.call_disc_mastering_err(json!({
        "input": {"action": "list_burners"},
        "action": "list_burners"
    }));
    assert!(
        mixed_err.contains("Use either input or direct"),
        "{mixed_err}"
    );

    // 2. `write_speed` overflow (`4294967297` = 2^32 + 1), negative, & float rejected everywhere!
    for bad_ws_cli in ["4294967297", "4294967296", "-1", "1.5", "not_int"] {
        let out = bin_cmd(&data)
            .args(["--settings-set", &format!("burn.write_speed={bad_ws_cli}")])
            .output()
            .unwrap();
        assert!(
            !out.status.success(),
            "CLI accepted burn.write_speed={bad_ws_cli}"
        );
        assert_eq!(fs::read(&studio_path).unwrap(), baseline_studio);
    }
    for bad_ws_val in [
        json!(4_294_967_297u64),
        json!(4_294_967_296u64),
        json!(-1),
        json!(1.5),
        json!("bad"),
    ] {
        // MCP `tools/call` `settings_set`
        let mcp_res = rpc.call_tool_raw(
            "settings_set",
            json!({"key": "burn.write_speed", "value": bad_ws_val.clone()}),
        );
        assert_eq!(
            mcp_res["result"]["isError"],
            json!(true),
            "MCP settings_set accepted write_speed={bad_ws_val}: {mcp_res}"
        );
        // Dotted JSON-RPC `settings.set`
        let dot_res = rpc.request(json!({"jsonrpc": "2.0", "id": 2, "method": "settings.set", "params": {"key": "burn.write_speed", "value": bad_ws_val.clone()}}));
        assert!(
            dot_res.get("error").is_some(),
            "dotted settings.set accepted write_speed={bad_ws_val}: {dot_res}"
        );
        assert_eq!(fs::read(&studio_path).unwrap(), baseline_studio);
        // CLI `--disc-mastering` & MCP `disc_mastering`
        let cli_dm = bin_cmd(&data)
            .args([
                "--disc-mastering",
                "list_burners",
                &json!({"write_speed": bad_ws_val}).to_string(),
            ])
            .output()
            .unwrap();
        assert!(
            !cli_dm.status.success(),
            "CLI disc_mastering accepted write_speed={bad_ws_val}"
        );
        let _ = rpc
            .call_disc_mastering_err(json!({"action": "list_burners", "write_speed": bad_ws_val}));
    }

    // 3. `mp3_bitrate_kbps`: reject `4294967488` (2^32 + 192), `100` (no silent clamp to 96!), `0`, `-128` everywhere!
    let wav = s.dir.join("tone.wav");
    write_tone_wav(&wav, 44_100, 2, 440.0, 250);
    for bad_br_cli in ["4294967488", "100", "0", "-128", "321", "192.5"] {
        let out = bin_cmd(&data)
            .args([
                "--settings-set",
                &format!("burn.mp3_bitrate_kbps={bad_br_cli}"),
            ])
            .output()
            .unwrap();
        assert!(
            !out.status.success(),
            "CLI accepted burn.mp3_bitrate_kbps={bad_br_cli}"
        );
        assert_eq!(fs::read(&studio_path).unwrap(), baseline_studio);
    }
    for bad_br_val in [
        json!(4_294_967_488u64),
        json!(100),
        json!(0),
        json!(-128),
        json!(321),
        json!(192.5),
    ] {
        let mcp_res = rpc.call_tool_raw(
            "settings_set",
            json!({"key": "burn.mp3_bitrate_kbps", "value": bad_br_val.clone()}),
        );
        assert_eq!(
            mcp_res["result"]["isError"],
            json!(true),
            "MCP settings_set accepted mp3_bitrate_kbps={bad_br_val}"
        );
        let dot_res = rpc.request(json!({"jsonrpc": "2.0", "id": 3, "method": "settings.set", "params": {"key": "burn.mp3_bitrate_kbps", "value": bad_br_val.clone()}}));
        assert!(
            dot_res.get("error").is_some(),
            "dotted settings.set accepted mp3_bitrate_kbps={bad_br_val}"
        );
        assert_eq!(fs::read(&studio_path).unwrap(), baseline_studio);

        let bad_iso = s.dir.join("never_written_mp3.iso");
        let cli_mp3 = bin_cmd(&data)
            .args([
                "--disc-mastering",
                "author_mp3_cd",
                &json!({"source": wav, "output": bad_iso, "mp3_bitrate_kbps": bad_br_val})
                    .to_string(),
            ])
            .output()
            .unwrap();
        assert!(
            !cli_mp3.status.success(),
            "CLI author_mp3_cd accepted mp3_bitrate_kbps={bad_br_val}"
        );
        assert!(!bad_iso.exists());
        let _ = rpc.call_disc_mastering_err(json!({
            "action": "author_mp3_cd",
            "source": wav,
            "output": bad_iso,
            "mp3_bitrate_kbps": bad_br_val
        }));
        assert!(!bad_iso.exists());
    }

    // 4. `pregap_frames`: reject `-5`, `1.5`, `"75"`, and `500000` (> 449,999 Red Book max) on CLI & RPC!
    for bad_pregap in [json!(-5), json!(1.5), json!("75"), json!(500_000)] {
        let bad_cue = s.dir.join("never_written.cue");
        let cli_cdda = bin_cmd(&data)
            .args([
                "--disc-mastering",
                "author_cdda",
                &json!({
                    "output": bad_cue,
                    "tracks": [{"source": wav, "title": "T1", "pregap_frames": bad_pregap}]
                })
                .to_string(),
            ])
            .output()
            .unwrap();
        assert!(
            !cli_cdda.status.success(),
            "CLI author_cdda accepted pregap_frames={bad_pregap}"
        );
        assert!(!bad_cue.exists());
        let _ = rpc.call_disc_mastering_err(json!({
            "action": "author_cdda",
            "output": bad_cue,
            "tracks": [{"source": wav, "title": "T1", "pregap_frames": bad_pregap}]
        }));
        assert!(!bad_cue.exists());
    }

    // 5. Menu chapter buttons: reject > 10 NTSC and > 12 PAL when `include_menu: true` (zero silent `.clamp`),
    //    while `include_menu: false` allows > 12 chapters cleanly!
    let ntsc_clip = s.dir.join("ntsc_long.m2v");
    fs::write(
        &ntsc_clip,
        build_mpeg2_es(720, 480, DvdAspect::Ratio16x9, 60, 128),
    )
    .unwrap();
    let chapters_11: Vec<Value> = (0..11)
        .map(|i| json!({"start_ms": i * 100, "title": format!("Ch {}", i + 1)}))
        .collect();
    let ntsc_11_menu_dir = s.dir.join("ntsc_11_with_menu");
    let err_ntsc_11 = rpc.call_disc_mastering_err(json!({
        "action": "author_dvd",
        "source": ntsc_clip,
        "output": ntsc_11_menu_dir,
        "include_menu": true,
        "chapters": chapters_11
    }));
    assert!(
        err_ntsc_11.contains("1..=10"),
        "expected NTSC 10-button menu error, got: {err_ntsc_11}"
    );
    assert!(
        !ntsc_11_menu_dir.exists(),
        "rejected 11-chapter NTSC menu DVD left output behind"
    );

    let ntsc_11_nomenu_dir = s.dir.join("ntsc_11_no_menu");
    let ok_nomenu = rpc.call_disc_mastering(json!({
        "action": "author_dvd",
        "source": ntsc_clip,
        "output": ntsc_11_nomenu_dir,
        "include_menu": false,
        "chapters": chapters_11
    }));
    assert_eq!(ok_nomenu["verified"], true);
    assert_eq!(ok_nomenu["chapters"].as_array().unwrap().len(), 11);

    let pal_mp4 = s.dir.join("pal_25fps.mp4");
    let _ = write_native_h264_mp4(&pal_mp4, 320, 240, 25, 45, false, 0, 440.0);
    let chapters_13: Vec<Value> = (0..13)
        .map(|i| json!({"start_ms": i * 100, "title": format!("PAL Ch {}", i + 1)}))
        .collect();
    let pal_13_menu_dir = s.dir.join("pal_13_with_menu");
    let err_pal_13 = rpc.call_disc_mastering_err(json!({
        "action": "author_dvd",
        "source": pal_mp4,
        "output": pal_13_menu_dir,
        "include_menu": true,
        "chapters": chapters_13
    }));
    assert!(
        err_pal_13.contains("1..=12"),
        "expected PAL 12-button menu error, got: {err_pal_13}"
    );
    assert!(!pal_13_menu_dir.exists());

    // 6. Blu-ray MP4 out-of-range dimensions (> 1920 or > 1080) rejected honestly instead of `.clamp(16, 1920)`!
    let oversize_mp4 = s.dir.join("oversize_1936x1080.mp4");
    let _ = write_native_h264_mp4(&oversize_mp4, 1936, 1080, 24, 2, false, 0, 440.0);
    let oversize_bd_dir = s.dir.join("oversize_bdmv");
    let err_bd = rpc.call_disc_mastering_err(json!({
        "action": "author_bdmv",
        "source": oversize_mp4,
        "output": oversize_bd_dir
    }));
    assert!(
        err_bd.contains("1936x1080") && err_bd.contains("16..=1920"),
        "expected honest BDMV dimension rejection, got: {err_bd}"
    );
    assert!(
        !oversize_bd_dir.exists(),
        "rejected BDMV left partial directory behind"
    );

    // 7. Saved `operation_defaults` (`disc_mastering={...}`) across ALL 3 settings write surfaces!
    let pre_defaults_studio = fs::read(&studio_path).unwrap();
    for bad_default in [
        r#"{"bogus_key":true}"#,
        r#"{"action":"list_burners"}"#,
        r#"{"source":"/tmp/x.mp4"}"#,
        r#"{"source_audio":"/tmp/x.wav"}"#,
        r#"{"output":"/tmp/out.iso"}"#,
        r#"{"output_dir":"/tmp/out"}"#,
        r#"{"iso_output":"/tmp/out.iso"}"#,
        r#"{"image":"/tmp/out.iso"}"#,
        r#"{"path":"/tmp/out.iso"}"#,
        r#"{"device":"/dev/sr0"}"#,
        r#"{"tracks":["/tmp/a.wav"]}"#,
        r#"{"sources":["/tmp/a.txt"]}"#,
        r#"{"write_speed":4294967297}"#,
        r#"{"write_speed":-1}"#,
        r#"{"write_speed":"8"}"#,
        r#"{"write_speed":null}"#,
        r#"{"mp3_bitrate_kbps":4294967488}"#,
        r#"{"mp3_bitrate_kbps":100}"#,
        r#"{"filesystem":"ntfs"}"#,
        r#"{"aspect":"21:9"}"#,
        "not-json",
    ] {
        let cli_set = bin_cmd(&data)
            .args(["--settings-set", &format!("disc_mastering={bad_default}")])
            .output()
            .unwrap();
        assert!(
            !cli_set.status.success(),
            "CLI --settings-set accepted disc_mastering={bad_default}"
        );
        let mcp_set = rpc.call_tool_raw(
            "settings_set",
            json!({"key": "disc_mastering", "value": bad_default}),
        );
        assert_eq!(
            mcp_set["result"]["isError"],
            json!(true),
            "MCP settings_set accepted disc_mastering={bad_default}"
        );
        let dot_set = rpc.request(json!({"jsonrpc": "2.0", "id": 4, "method": "settings.set", "params": {"key": "disc_mastering", "value": bad_default}}));
        assert!(
            dot_set.get("error").is_some(),
            "dotted settings.set accepted disc_mastering={bad_default}"
        );
        assert_eq!(fs::read(&studio_path).unwrap(), pre_defaults_studio);
    }

    // Valid `disc_mastering` saved defaults succeed across all 3 surfaces.
    let valid_def = r#"{"write_speed":12,"mp3_bitrate_kbps":256,"filesystem":"udf250","verify_after_burn":true}"#;
    let dot_ok = rpc.request(json!({
        "jsonrpc": "2.0",
        "id": 5,
        "method": "settings.set",
        "params": {"key": "disc_mastering", "value": valid_def}
    }));
    assert!(
        dot_ok.get("error").is_none(),
        "valid dotted settings.set failed: {dot_ok}"
    );
}

// ---------------------------------------------------------------------------
// Loops Deep Pre-Audit Regression #4: `author_mp3_cd` output path validation
// (reject extension spoofing like `mp3spoof.mp4` and `..` traversal cleanly)
// ---------------------------------------------------------------------------

#[test]
fn author_mp3_cd_rejects_spoofed_extensions_and_path_traversal_on_cli_and_rpc() {
    let s = Scratch::new("mp3-cd-path-validation");
    let data = s.dir.join("data");
    let work = s.dir.join("work");
    fs::create_dir_all(&data).unwrap();
    fs::create_dir_all(&work).unwrap();
    let rpc = RpcServer::start(&data);

    let wav = s.dir.join("track.wav");
    write_tone_wav(&wav, 44_100, 2, 440.0, 250);

    // 1. Reject spoofed non-ISO file extensions (`mp3spoof.mp4`, `.mp3`, `.wav`, `.cue`, `.mkv`, trailing `.`)
    //    on BOTH CLI and RPC before creating any directory or file!
    for spoof_name in [
        "mp3spoof.mp4",
        "spoof.mp3",
        "spoof.wav",
        "spoof.cue",
        "spoof.mkv",
        "spoof.m3u",
        "trailingdot.",
    ] {
        let spoof_path = work.join(spoof_name);
        let cli_out = bin_cmd(&data)
            .args([
                "--disc-mastering",
                "author_mp3_cd",
                &json!({"source": wav, "output": spoof_path}).to_string(),
            ])
            .output()
            .unwrap();
        assert!(
            !cli_out.status.success(),
            "CLI author_mp3_cd accepted spoofed output {spoof_name}"
        );
        assert!(
            !spoof_path.exists(),
            "CLI author_mp3_cd created spoofed path {}",
            spoof_path.display()
        );

        let rpc_err = rpc.call_disc_mastering_err(json!({
            "action": "author_mp3_cd",
            "source": wav,
            "output": spoof_path
        }));
        assert!(!rpc_err.is_empty());
        assert!(
            !spoof_path.exists(),
            "RPC author_mp3_cd created spoofed path {}",
            spoof_path.display()
        );
    }
    assert!(
        fs::read_dir(&work).unwrap().next().is_none(),
        "work directory must remain completely empty after spoofed extension rejections"
    );

    // 2. Reject `..` parent-directory traversal on `output`, `iso_output`, `output_dir`, and `burn.output_dir`!
    for bad_rel in [
        format!("{}/../escape_mp3.iso", work.display()),
        format!("{}/../escape_mp3_dir", work.display()),
        "../escape_rel_dir".to_owned(),
        "sub/../../escape_rel.iso".to_owned(),
    ] {
        let cli_out = bin_cmd(&data)
            .args([
                "--disc-mastering",
                "author_mp3_cd",
                &json!({"source": wav, "output": bad_rel}).to_string(),
            ])
            .output()
            .unwrap();
        assert!(
            !cli_out.status.success(),
            "CLI author_mp3_cd accepted '..' path traversal {bad_rel}"
        );
        let rpc_err = rpc.call_disc_mastering_err(json!({
            "action": "author_mp3_cd",
            "source": wav,
            "output": bad_rel
        }));
        assert!(
            rpc_err.contains(".."),
            "expected traversal error, got: {rpc_err}"
        );
    }
    assert!(!s.dir.join("escape_mp3.iso").exists());
    assert!(!s.dir.join("escape_mp3_dir").exists());

    // Reject `..` in `burn.output_dir` across CLI, MCP `settings_set`, and dotted `settings.set`!
    assert!(!bin_cmd(&data)
        .args(["--settings-set", "burn.output_dir=../escape"])
        .output()
        .unwrap()
        .status
        .success());
    assert_eq!(
        rpc.call_tool_raw(
            "settings_set",
            json!({"key": "burn.output_dir", "value": "../escape"})
        )["result"]["isError"],
        json!(true)
    );
    assert!(rpc
        .request(json!({"jsonrpc": "2.0", "id": 9, "method": "settings.set", "params": {"key": "burn.output_dir", "value": "../escape"}}))
        .get("error")
        .is_some());

    // 3. Clean extensionless directory output AND clean `.iso` output both succeed and refuse overwrite!
    let clean_dir = work.join("clean_mp3_cd_folder");
    let dir_res = rpc.call_disc_mastering(json!({
        "action": "author_mp3_cd",
        "source": wav,
        "output": clean_dir,
        "mp3_bitrate_kbps": 192
    }));
    assert_eq!(dir_res["verified"], true);
    assert!(clean_dir.join("PLAYLIST.M3U").is_file());
    let overwrite_err = rpc.call_disc_mastering_err(json!({
        "action": "author_mp3_cd",
        "source": wav,
        "output": clean_dir
    }));
    assert!(overwrite_err.contains("already exists"), "{overwrite_err}");
}

// ---------------------------------------------------------------------------
// Regression: Never overwrite pre-existing outputs, `.cue`/`.bin`/`.cdt`
// siblings, dangling symlinks, or own sources (including symlinks & hardlinks)
// ---------------------------------------------------------------------------

#[test]
fn disc_mastering_refuses_overwriting_existing_outputs_siblings_dangling_symlinks_and_sources() {
    let s = Scratch::new("no-overwrite-or-self-clobber");
    let data = s.dir.join("data");
    fs::create_dir_all(&data).unwrap();
    let rpc = RpcServer::start(&data);

    let src_file = s.dir.join("payload.txt");
    let src_bytes = b"PRECIOUS SOURCE FILE DO NOT CLOBBER\n";
    fs::write(&src_file, src_bytes).unwrap();

    let wav = s.dir.join("tone.wav");
    write_tone_wav(&wav, 44_100, 2, 440.0, 250);
    let wav_bytes = fs::read(&wav).unwrap();

    // --- 1. `master_iso`: refuse existing file, dangling symlink, output==source, symlink/hardlink to source, and output inside source dir ---
    let existing_iso = s.dir.join("existing_archive.iso");
    let sentinel_iso = b"EXISTING ISO BYTES MUST STAY UNTOUCHED\n";
    fs::write(&existing_iso, sentinel_iso).unwrap();

    let cli_iso_over = bin_cmd(&data)
        .args([
            "--disc-mastering",
            "master_iso",
            &json!({"source": src_file, "output": existing_iso}).to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        !cli_iso_over.status.success(),
        "CLI master_iso overwrote existing .iso"
    );
    assert_eq!(fs::read(&existing_iso).unwrap(), sentinel_iso);

    let rpc_iso_over = rpc.call_disc_mastering_err(json!({
        "action": "master_iso",
        "source": src_file,
        "output": existing_iso
    }));
    assert!(rpc_iso_over.contains("already exists"), "{rpc_iso_over}");
    assert_eq!(fs::read(&existing_iso).unwrap(), sentinel_iso);

    // Source itself named `.iso` (`output == source`).
    let self_src_iso = s.dir.join("self_source.iso");
    fs::write(&self_src_iso, src_bytes).unwrap();
    let self_err = rpc.call_disc_mastering_err(json!({
        "action": "master_iso",
        "source": self_src_iso,
        "output": self_src_iso
    }));
    assert!(
        self_err.contains("source") || self_err.contains("already exists"),
        "{self_err}"
    );
    assert_eq!(fs::read(&self_src_iso).unwrap(), src_bytes);

    // Hardlink between output `.iso` and source!
    let hardlink_iso = s.dir.join("hardlinked_to_source.iso");
    fs::hard_link(&src_file, &hardlink_iso).unwrap();
    let hl_err = rpc.call_disc_mastering_err(json!({
        "action": "master_iso",
        "source": src_file,
        "output": hardlink_iso
    }));
    assert!(
        hl_err.contains("source") || hl_err.contains("already exists"),
        "{hl_err}"
    );
    assert_eq!(fs::read(&src_file).unwrap(), src_bytes);
    assert_eq!(fs::read(&hardlink_iso).unwrap(), src_bytes);

    // Output inside source directory!
    let src_tree = s.dir.join("source_tree");
    fs::create_dir_all(&src_tree).unwrap();
    fs::write(src_tree.join("doc.txt"), src_bytes).unwrap();
    let nested_iso = src_tree.join("nested_inside_source.iso");
    let nested_err = rpc.call_disc_mastering_err(json!({
        "action": "master_iso",
        "source": src_tree,
        "output": nested_iso
    }));
    assert!(nested_err.contains("source"), "{nested_err}");
    assert!(!nested_iso.exists());

    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;

        // Dangling symlink at `master_iso` output path!
        let missing_target = s.dir.join("never_create_this_iso_target.dat");
        let dangling_iso = s.dir.join("dangling_out.iso");
        symlink(&missing_target, &dangling_iso).unwrap();
        let dang_err = rpc.call_disc_mastering_err(json!({
            "action": "master_iso",
            "source": src_file,
            "output": dangling_iso
        }));
        assert!(dang_err.contains("already exists"), "{dang_err}");
        assert!(
            fs::symlink_metadata(&dangling_iso)
                .unwrap()
                .file_type()
                .is_symlink(),
            "dangling symlink at output must remain untouched"
        );
        assert!(
            !missing_target.exists(),
            "dangling symlink target must not be created"
        );

        // Valid symlink pointing to source!
        let sym_to_src_iso = s.dir.join("symlink_to_source.iso");
        symlink(&src_file, &sym_to_src_iso).unwrap();
        let sym_err = rpc.call_disc_mastering_err(json!({
            "action": "master_iso",
            "source": src_file,
            "output": sym_to_src_iso
        }));
        assert!(
            sym_err.contains("source") || sym_err.contains("already exists"),
            "{sym_err}"
        );
        assert_eq!(fs::read(&src_file).unwrap(), src_bytes);

        // `append_session`: refuse appending own ISO via direct path, symlink, or hardlink!
        let base_iso = s.dir.join("session_base.iso");
        let ok = rpc.call_disc_mastering(json!({
            "action": "master_iso",
            "source": src_file,
            "output": base_iso,
            "finalize_disc": false
        }));
        assert_eq!(ok["verified"], true);
        let base_iso_bytes = fs::read(&base_iso).unwrap();
        let sym_base = s.dir.join("alias_of_base.dat");
        symlink(&base_iso, &sym_base).unwrap();
        let hard_base = s.dir.join("hard_of_base.dat");
        fs::hard_link(&base_iso, &hard_base).unwrap();
        for alias in [&base_iso, &sym_base, &hard_base] {
            let app_err = rpc.call_disc_mastering_err(json!({
                "action": "append_session",
                "image": base_iso,
                "source": alias
            }));
            assert!(
                app_err.contains("source"),
                "append_session must reject self-alias: {app_err}"
            );
            assert_eq!(fs::read(&base_iso).unwrap(), base_iso_bytes);
        }
    }

    // --- 2. `author_cdda`: refuse existing `.cue`, `.bin`, or `.cdt` siblings, dangling symlinks, and source collisions ---
    // 2a. Pre-existing `.cue`
    let c1 = s.dir.join("album_c1.cue");
    fs::write(&c1, b"EXISTING CUE\n").unwrap();
    let e_c1 = rpc.call_disc_mastering_err(json!({
        "action": "author_cdda",
        "source": wav,
        "output": c1
    }));
    assert!(e_c1.contains("already exists"), "{e_c1}");
    assert_eq!(fs::read(&c1).unwrap(), b"EXISTING CUE\n");
    assert!(!c1.with_extension("bin").exists());
    assert!(!c1.with_extension("cdt").exists());

    // 2b. Pre-existing `.bin` sibling (when `.cue` does NOT exist!)
    let c2 = s.dir.join("album_c2.cue");
    let b2 = c2.with_extension("bin");
    fs::write(&b2, b"EXISTING BIN SIBLING\n").unwrap();
    let cli_b2 = bin_cmd(&data)
        .args([
            "--disc-mastering",
            "author_cdda",
            &json!({"source": wav, "output": c2}).to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        !cli_b2.status.success(),
        "CLI author_cdda overwrote existing .bin sibling"
    );
    assert_eq!(fs::read(&b2).unwrap(), b"EXISTING BIN SIBLING\n");
    assert!(!c2.exists());
    assert!(!c2.with_extension("cdt").exists());

    // 2c. Pre-existing `.cdt` sibling (both `write_cdtext_binary: true` AND `false`!)
    for write_cdt in [true, false] {
        let c3 = s.dir.join(format!("album_c3_{write_cdt}.cue"));
        let cdt3 = c3.with_extension("cdt");
        fs::write(&cdt3, b"EXISTING CDT SIBLING\n").unwrap();
        let e_cdt3 = rpc.call_disc_mastering_err(json!({
            "action": "author_cdda",
            "source": wav,
            "output": c3,
            "write_cdtext_binary": write_cdt
        }));
        assert!(e_cdt3.contains("already exists"), "{e_cdt3}");
        assert_eq!(fs::read(&cdt3).unwrap(), b"EXISTING CDT SIBLING\n");
        assert!(!c3.exists());
        assert!(!c3.with_extension("bin").exists());
    }

    // 2d. Source collision on `.bin` sibling (source named `collide.bin` with `output: collide.cue`, plus hardlink!)
    let collide_cue = s.dir.join("collide.cue");
    let collide_bin_src = collide_cue.with_extension("bin");
    fs::write(&collide_bin_src, &wav_bytes).unwrap();
    let e_col = rpc.call_disc_mastering_err(json!({
        "action": "author_cdda",
        "source": collide_bin_src,
        "output": collide_cue
    }));
    assert!(
        e_col.contains("source") || e_col.contains("already exists"),
        "{e_col}"
    );
    assert_eq!(fs::read(&collide_bin_src).unwrap(), wav_bytes);
    assert!(!collide_cue.exists());

    let hl_cue = s.dir.join("hardlink_sib.cue");
    let hl_bin = hl_cue.with_extension("bin");
    fs::hard_link(&wav, &hl_bin).unwrap();
    let e_hl_cdda = rpc.call_disc_mastering_err(json!({
        "action": "author_cdda",
        "source": wav,
        "output": hl_cue
    }));
    assert!(
        e_hl_cdda.contains("source") || e_hl_cdda.contains("already exists"),
        "{e_hl_cdda}"
    );
    assert_eq!(fs::read(&wav).unwrap(), wav_bytes);
    assert!(!hl_cue.exists());

    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;

        // Dangling symlinks on `.cue`, `.bin`, and `.cdt` siblings!
        for ext in ["cue", "bin", "cdt"] {
            let base_cue = s.dir.join(format!("dang_sib_{ext}.cue"));
            let sib = base_cue.with_extension(ext);
            let phantom = s.dir.join(format!("phantom_target_{ext}.dat"));
            symlink(&phantom, &sib).unwrap();
            let err = rpc.call_disc_mastering_err(json!({
                "action": "author_cdda",
                "source": wav,
                "output": base_cue,
                "write_cdtext_binary": false
            }));
            assert!(err.contains("already exists"), "ext={ext}: {err}");
            assert!(fs::symlink_metadata(&sib).unwrap().file_type().is_symlink());
            assert!(!phantom.exists());
        }
    }
}

// ---------------------------------------------------------------------------
// Regression: R5 strict whole-stream MP3 frame validation in `author_cdda`
// and DVD / Blu-ray `source_audio` rejects 200,000 random bytes (`garbage.mp3`)
// ---------------------------------------------------------------------------

#[test]
fn strict_mp3_stream_validation_rejects_spoofed_garbage_mp3_in_cdda_and_dvd() {
    let s = Scratch::new("strict-mp3-antispoof");
    let data = s.dir.join("data");
    fs::create_dir_all(&data).unwrap();
    let rpc = RpcServer::start(&data);

    // 1. 200,000 deterministic pseudo-random bytes named `garbage.mp3`
    //    (contains accidental 0xFF 0xEx false syncwords that lenient scanners used to accept!).
    let garbage_mp3 = s.dir.join("garbage.mp3");
    let mut prng_state = 0x9E37_79B9_7F4A_7C15u64;
    let mut garbage = vec![0u8; 200_000];
    for b in &mut garbage {
        prng_state ^= prng_state << 13;
        prng_state ^= prng_state >> 7;
        prng_state ^= prng_state << 17;
        *b = (prng_state & 0xFF) as u8;
    }
    // Also inject a plausible 4-byte MPEG-1 Layer III header at byte 0 followed by random bytes
    // in a second spoof file `leading_header_garbage.mp3`.
    let mut header_plus_garbage = garbage.clone();
    header_plus_garbage[0..4].copy_from_slice(&[0xFF, 0xFB, 0xB0, 0x00]); // 192 kbps 44.1 kHz
    let header_garbage_mp3 = s.dir.join("leading_header_garbage.mp3");

    // Also test a WAV file spoofed with `.mp3` extension!
    let spoofed_wav_mp3 = s.dir.join("spoofed_wav.mp3");
    write_tone_wav(&spoofed_wav_mp3, 44_100, 2, 440.0, 200);

    fs::write(&garbage_mp3, &garbage).unwrap();
    fs::write(&header_garbage_mp3, &header_plus_garbage).unwrap();

    let valid_video = s.dir.join("clip.m2v");
    write_mpeg2_sample(&valid_video);

    for bad_mp3 in [&garbage_mp3, &header_garbage_mp3, &spoofed_wav_mp3] {
        // Direct decoder APIs must reject!
        assert!(
            disc_library::disc_mastering::cdda::decode_audio_file(bad_mp3).is_err(),
            "decode_audio_file accepted {}",
            bad_mp3.display()
        );
        assert!(
            decode_mp3_bytes(&fs::read(bad_mp3).unwrap(), bad_mp3).is_err(),
            "decode_mp3_bytes accepted {}",
            bad_mp3.display()
        );

        // `author_cdda` on CLI & RPC must reject and leave zero files or parent folders!
        let nested_parent = s.dir.join("never_keep_parent");
        let bad_cue = nested_parent.join("bad_cdda.cue");
        let cli_cdda = bin_cmd(&data)
            .args([
                "--disc-mastering",
                "author_cdda",
                &json!({"source": bad_mp3, "output": bad_cue}).to_string(),
            ])
            .output()
            .unwrap();
        assert!(
            !cli_cdda.status.success(),
            "CLI author_cdda accepted spoofed {}",
            bad_mp3.display()
        );
        assert!(!bad_cue.exists());
        assert!(!bad_cue.with_extension("bin").exists());
        assert!(!nested_parent.exists());

        let rpc_cdda_err = rpc.call_disc_mastering_err(json!({
            "action": "author_cdda",
            "source": bad_mp3,
            "output": bad_cue
        }));
        assert!(
            rpc_cdda_err.contains("MP3"),
            "unexpected error: {rpc_cdda_err}"
        );
        assert!(!nested_parent.exists());

        // `author_dvd` `source_audio` on CLI & RPC must reject and leave zero output directories!
        let bad_dvd_dir = s.dir.join("bad_dvd_out");
        let cli_dvd = bin_cmd(&data)
            .args([
                "--disc-mastering",
                "author_dvd",
                &json!({
                    "source": valid_video,
                    "source_audio": bad_mp3,
                    "output": bad_dvd_dir
                })
                .to_string(),
            ])
            .output()
            .unwrap();
        assert!(
            !cli_dvd.status.success(),
            "CLI author_dvd accepted spoofed source_audio {}",
            bad_mp3.display()
        );
        assert!(!bad_dvd_dir.exists());

        let rpc_dvd_err = rpc.call_disc_mastering_err(json!({
            "action": "author_dvd",
            "source": valid_video,
            "source_audio": bad_mp3,
            "output": bad_dvd_dir
        }));
        assert!(
            rpc_dvd_err.contains("MP3"),
            "unexpected DVD error: {rpc_dvd_err}"
        );
        assert!(!bad_dvd_dir.exists());
    }

    // Genuine valid MP3 continues to succeed in both `author_cdda` and `author_dvd` `source_audio`!
    let clean_wav = s.dir.join("clean_440.wav");
    write_tone_wav(&clean_wav, 44_100, 2, 440.0, 300);
    let pcm = disc_library::disc_mastering::cdda::decode_audio_file(&clean_wav).unwrap();
    let stereo = disc_library::disc_mastering::cdda::resample_to_stereo(&pcm, 44_100);
    let (valid_mp3_bytes, _, _) = encode_stereo_44k1_to_mp3(&stereo, 192).unwrap();
    let valid_mp3 = s.dir.join("genuine.mp3");
    fs::write(&valid_mp3, &valid_mp3_bytes).unwrap();

    let good_cue = s.dir.join("good_mp3_cdda.cue");
    let cdda_ok = rpc.call_disc_mastering(json!({
        "action": "author_cdda",
        "source": valid_mp3,
        "output": good_cue
    }));
    assert_eq!(cdda_ok["verified"], true);

    let good_dvd = s.dir.join("good_mp3_dvd");
    let dvd_ok = rpc.call_disc_mastering(json!({
        "action": "author_dvd",
        "source": valid_video,
        "source_audio": valid_mp3,
        "output": good_dvd
    }));
    assert_eq!(dvd_ok["verified"], true);
}

// ---------------------------------------------------------------------------
// Regression: Third-party encoder tags (`Lavc60.31`, `LAME3.100`, `Lavf...`)
// in Xing/Info frames and ancillary padding are stripped on MP3 CD passthrough
// ---------------------------------------------------------------------------

#[test]
fn mp3_cd_passthrough_strips_xing_info_and_ancillary_encoder_tags() {
    let s = Scratch::new("mp3-cd-strip-encoder-tags");
    let data = s.dir.join("data");
    fs::create_dir_all(&data).unwrap();
    let rpc = RpcServer::start(&data);

    let wav = s.dir.join("src_440.wav");
    write_tone_wav(&wav, 44_100, 2, 440.0, 450);
    let pcm = disc_library::disc_mastering::cdda::decode_audio_file(&wav).unwrap();
    let stereo = disc_library::disc_mastering::cdda::resample_to_stereo(&pcm, 44_100);
    let (audio_frames, _, audio_fc) = encode_stereo_44k1_to_mp3(&stereo, 192).unwrap();

    // 1. Deterministic pure-Rust MP3 fixture containing:
    //    - Leading ID3v2.3 `TSSE` frame with `Lavf60.16.100`
    //    - MPEG-1 Layer III 192 kbps 44.1 kHz stereo `Xing` Frame 0 (626 bytes) with `Lavc60.31`
    //      at the exact 36-byte LAME/Lavc Info Tag offset (4 + 32 + 8 + 4 + 4 + 100 + 4 = 156)
    //    - Trailing silence audio frame carrying `LAME3.100UUUUUUUUUUUU` in unused ancillary bytes!
    let lavc_tag = concat!("Lavc", "60.31");
    let lavf_tag = concat!("Lavf", "60.16.100");
    let lame_tag = concat!("LAME", "3.100");

    let mut tagged_mp3 = Vec::new();
    // ID3v2.3 TSSE frame
    let mut tsse_payload = vec![0x00];
    tsse_payload.extend_from_slice(lavf_tag.as_bytes());
    let mut id3_body = Vec::new();
    id3_body.extend_from_slice(b"TSSE");
    id3_body.extend_from_slice(&(tsse_payload.len() as u32).to_be_bytes());
    id3_body.extend_from_slice(&[0x00, 0x00]);
    id3_body.extend_from_slice(&tsse_payload);
    let sz = id3_body.len() as u32;
    tagged_mp3.extend_from_slice(b"ID3\x03\x00\x00");
    tagged_mp3.extend_from_slice(&[
        ((sz >> 21) & 0x7F) as u8,
        ((sz >> 14) & 0x7F) as u8,
        ((sz >> 7) & 0x7F) as u8,
        (sz & 0x7F) as u8,
    ]);
    tagged_mp3.extend_from_slice(&id3_body);

    // Frame 0: MPEG-1 Layer III 192 kbps 44.1 kHz stereo (frame_len = 626, header = FF FB B0 00)
    let xing_frame_len = (144_000 * 192) / 44_100;
    assert_eq!(xing_frame_len, 626);
    let mut xing_frame = vec![0u8; xing_frame_len];
    xing_frame[0..4].copy_from_slice(&[0xFF, 0xFB, 0xB0, 0x00]);
    let xoff = 4 + 32; // stereo MPEG-1 side_info = 32 bytes
    xing_frame[xoff..xoff + 4].copy_from_slice(b"Xing");
    xing_frame[xoff + 4..xoff + 8].copy_from_slice(&0x0000_000Fu32.to_be_bytes());
    xing_frame[xoff + 8..xoff + 12].copy_from_slice(&(audio_fc + 1).to_be_bytes());
    xing_frame[xoff + 12..xoff + 16]
        .copy_from_slice(&((audio_frames.len() + xing_frame_len * 2) as u32).to_be_bytes());
    for i in 0..100usize {
        xing_frame[xoff + 16 + i] = ((i * 255) / 100) as u8;
    }
    xing_frame[xoff + 116..xoff + 120].copy_from_slice(&78u32.to_be_bytes());
    let tag_off = xoff + 120; // offset 156
    xing_frame[tag_off..tag_off + lavc_tag.len()].copy_from_slice(lavc_tag.as_bytes());
    tagged_mp3.extend_from_slice(&xing_frame);

    // Real encoded audio frames
    tagged_mp3.extend_from_slice(&audio_frames);

    // Final valid 192 kbps frame with 0 part2_3_length (all main_data is unused ancillary padding)
    // carrying `LAME3.100UUUUUUUUUUUU`!
    let mut anc_frame = vec![0u8; xing_frame_len];
    anc_frame[0..4].copy_from_slice(&[0xFF, 0xFB, 0xB0, 0x00]);
    anc_frame[36..36 + lame_tag.len()].copy_from_slice(lame_tag.as_bytes());
    anc_frame[36 + lame_tag.len()..36 + lame_tag.len() + 32].fill(b'U');
    tagged_mp3.extend_from_slice(&anc_frame);

    // Sanity check: our synthetic tagged MP3 has valid MP3 frames AND contains all 3 third-party tags!
    assert!(verify_mp3_bytes(&tagged_mp3).is_ok());
    assert!(tagged_mp3
        .windows(lavc_tag.len())
        .any(|w| w == lavc_tag.as_bytes()));
    assert!(tagged_mp3
        .windows(lavf_tag.len())
        .any(|w| w == lavf_tag.as_bytes()));
    assert!(tagged_mp3
        .windows(lame_tag.len())
        .any(|w| w == lame_tag.as_bytes()));

    let synth_tagged_path = s.dir.join("synthetic_lavc_xing.mp3");
    fs::write(&synth_tagged_path, &tagged_mp3).unwrap();

    let mut tracks = vec![json!({
        "source": synth_tagged_path,
        "title": "Clean Passthrough One",
        "performer": "Clean Ensemble"
    })];

    // 2. Also include a real `ffmpeg -c:a libmp3lame` VBR MP3 when available on host!
    if has_tool("ffmpeg", "-version") && has_ffmpeg_encoder("libmp3lame") {
        let ff_mp3 = s.dir.join("ffmpeg_lavc_real.mp3");
        let st = Command::new("ffmpeg")
            .args([
                "-y",
                "-v",
                "error",
                "-i",
                wav.to_str().unwrap(),
                "-c:a",
                "libmp3lame",
                "-q:a",
                "2",
                ff_mp3.to_str().unwrap(),
            ])
            .status()
            .unwrap();
        assert!(st.success());
        let raw_ff = fs::read(&ff_mp3).unwrap();
        assert!(
            raw_ff.windows(4).any(|w| w == b"Lavc" || w == b"LAME"),
            "expected ffmpeg MP3 input to carry Lavc/LAME encoder tag before passthrough"
        );
        tracks.push(json!({
            "source": ff_mp3,
            "title": "Clean Passthrough Two",
            "performer": "Clean Ensemble"
        }));
    }

    let out_iso = s.dir.join("clean_passthrough.iso");
    let out_dir = s.dir.join("clean_passthrough_dir");
    let res = rpc.call_disc_mastering(json!({
        "action": "author_mp3_cd",
        "album_title": "Sanitized Collection",
        "album_performer": "Clean Ensemble",
        "output": out_dir,
        "iso_output": out_iso,
        "tracks": tracks
    }));
    assert_eq!(res["verified"], true, "{res}");

    let iso_bytes = fs::read(&out_iso).unwrap();
    for forbidden in [
        b"Lavc".as_slice(),
        b"lavc",
        b"Lavf",
        b"lavf",
        b"LAME",
        b"lame",
    ] {
        assert!(
            !iso_bytes.windows(forbidden.len()).any(|w| w == forbidden),
            "Authored MP3 CD ISO still contains third-party encoder tag {:?}",
            String::from_utf8_lossy(forbidden)
        );
    }

    for tr in res["tracks"].as_array().unwrap() {
        assert_eq!(tr["source_kind"], "verified_mp3");
        let disc_rel = tr["disc_path"].as_str().unwrap();
        let mp3_out = fs::read(out_dir.join(disc_rel)).unwrap();
        for forbidden in [
            b"Lavc".as_slice(),
            b"lavc",
            b"Lavf",
            b"lavf",
            b"LAME",
            b"lame",
        ] {
            assert!(
                !mp3_out.windows(forbidden.len()).any(|w| w == forbidden),
                "Authored MP3 track {disc_rel} still contains {:?}",
                String::from_utf8_lossy(forbidden)
            );
        }
        let (fc, sr, _, _, clean) =
            verify_mp3_bytes(&mp3_out).expect("valid MP3 frames after scrub");
        assert!(fc >= audio_fc && sr == 44_100);
        // Confirm Xing header magic & seek TOC remain intact on Track 1 while tag bytes are zeroed!
        if disc_rel.starts_with("01_") {
            assert_eq!(&clean[36..40], b"Xing");
            assert_eq!(&clean[156..165], &[0u8; 9]);
        }
        let dec = decode_mp3_bytes(&mp3_out, Path::new(disc_rel)).expect("decode scrubbed MP3");
        let dec_l: Vec<f32> = dec.samples.iter().step_by(2).copied().collect();
        let dom_hz = dominant_freq_hz(&dec_l, 44_100, 380, 500);
        assert!(
            (dom_hz - 440.0).abs() <= 5.0,
            "Scrubbed MP3 track {disc_rel} lost audio pitch: {dom_hz} Hz"
        );
    }
}

#[test]
fn cue_references_and_mastering_inputs_reject_escape_on_cli_and_rpc() {
    let s = Scratch::new("cue-input-containment");
    let data = s.dir.join("data");
    fs::create_dir_all(&data).unwrap();
    let rpc = RpcServer::start(&data);

    let wav = s.dir.join("tone.wav");
    write_tone_wav(&wav, 44_100, 2, 440.0, 250);

    // A small real album gives a genuine .cue + .bin whose references get rewritten.
    let cue_path = s.dir.join("album.cue");
    let res = cli_json(
        &data,
        &[
            "--disc-mastering",
            "author_cdda",
            &json!({
                "album_title": "Containment Probe",
                "output": cue_path,
                "tracks": [{"source": wav, "title": "Tone"}]
            })
            .to_string(),
        ],
    );
    assert_eq!(res["verified"], true, "{res}");
    let cue_text = fs::read_to_string(&cue_path).unwrap();
    assert!(cue_text.contains("FILE \"album.bin\" BINARY"), "{cue_text}");

    // 1. A FILE reference that escapes the sheet's directory is rejected by verify
    //    on both surfaces, and by burn dispatch before any device is touched.
    let escaped_cue = cue_text.replace("FILE \"album.bin\"", "FILE \"../../etc/passwd\"");
    fs::write(&cue_path, &escaped_cue).unwrap();
    let cli_ver = bin_cmd(&data)
        .args([
            "--disc-mastering",
            "verify",
            &json!({"path": cue_path}).to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        !cli_ver.status.success(),
        "CLI verify accepted an escaping CUE FILE reference"
    );
    let ver_err = rpc.call_disc_mastering_err(json!({"action": "verify", "path": cue_path}));
    assert!(ver_err.contains("plain file name"), "{ver_err}");
    let burn_err = rpc.call_disc_mastering_err(json!({
        "action": "burn_audio_cd",
        "image": cue_path
    }));
    assert!(burn_err.contains("plain file name"), "{burn_err}");

    // 2. A CDTEXTFILE reference escapes the same way.
    fs::write(
        &cue_path,
        format!("{cue_text}CDTEXTFILE \"../outside.cdt\"\n"),
    )
    .unwrap();
    let cdt_err = rpc.call_disc_mastering_err(json!({"action": "verify", "path": cue_path}));
    assert!(cdt_err.contains("CDTEXTFILE"), "{cdt_err}");
    assert!(cdt_err.contains("plain file name"), "{cdt_err}");

    // 3. The verify target itself rejects `..` traversal on both surfaces.
    let escape_target = s.dir.join("../escape_probe.iso");
    let ver_target_err =
        rpc.call_disc_mastering_err(json!({"action": "verify", "path": escape_target}));
    assert!(ver_target_err.contains("traversal"), "{ver_target_err}");
    let cli_ver_target = bin_cmd(&data)
        .args([
            "--disc-mastering",
            "verify",
            &json!({"path": escape_target}).to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        !cli_ver_target.status.success(),
        "CLI verify accepted a '..' traversal target"
    );

    // 4. append_session reports traversal on the input image before existence,
    //    not the other way around.
    let append_err = rpc.call_disc_mastering_err(json!({
        "action": "append_session",
        "image": s.dir.join("../no_such.iso"),
        "sources": [wav]
    }));
    assert!(append_err.contains("traversal"), "{append_err}");
    assert!(
        !append_err.contains("does not exist"),
        "append_session reported existence before traversal: {append_err}"
    );

    // 5. Track/entry sources reject `..` traversal.
    let source_err = rpc.call_disc_mastering_err(json!({
        "action": "author_cdda",
        "album_title": "Escape Source",
        "output": s.dir.join("escape_source.cue"),
        "tracks": [{"source": s.dir.join("../../etc/passwd"), "title": "Escape"}]
    }));
    assert!(source_err.contains("traversal"), "{source_err}");

    let iso_source_err = rpc.call_disc_mastering_err(json!({
        "action": "master_iso",
        "source": s.dir.join("../../../etc/passwd"),
        "output": s.dir.join("escape_iso.iso")
    }));
    assert!(iso_source_err.contains("traversal"), "{iso_source_err}");

    // 6. burn_disc rejects a traversal image path before touching hardware.
    let burn_image_err = rpc.call_disc_mastering_err(json!({
        "action": "burn_disc",
        "image": s.dir.join("../no_such.iso")
    }));
    assert!(burn_image_err.contains("traversal"), "{burn_image_err}");

    // A restored, plain-name sheet still verifies: containment rejects escapes,
    // not ordinary references.
    fs::write(&cue_path, &cue_text).unwrap();
    let ver = cli_json(
        &data,
        &[
            "--disc-mastering",
            "verify",
            &json!({"path": cue_path}).to_string(),
        ],
    );
    assert_eq!(ver["verified"], true, "{ver}");
}

#[test]
fn remediation_blockers_hdmv_conformance_cue_containment_streaming_and_r16_policy() {
    let s = Scratch::new("remediation-blockers-e2e");
    let data = s.dir.join("data");
    fs::create_dir_all(&data).unwrap();

    // 1. P2-2: Non-HDMV 640x360 widescreen MP4 conforms cleanly to legal 1280x720 HDMV Blu-ray,
    //    and tampered CLPI video_format is rejected honestly by verify_bdmv_dir.
    let widescreen_mp4 = s.dir.join("clip_640x360.mp4");
    let _ = write_native_h264_mp4(&widescreen_mp4, 640, 360, 24, 4, false, 0, 440.0);
    let bd_720_dir = s.dir.join("bdmv_640x360_conformed");
    let bd_res = cli_json(
        &data,
        &[
            "--disc-mastering",
            "author_bdmv",
            &json!({
                "source": widescreen_mp4,
                "output": bd_720_dir,
                "volume_label": "HDMV_720P"
            })
            .to_string(),
        ],
    );
    assert_eq!(bd_res["verified"], true, "{bd_res}");
    assert_eq!(
        bd_res["width"], 1280,
        "640x360 must conform to legal 1280x720 HDMV"
    );
    assert_eq!(
        bd_res["height"], 720,
        "640x360 must conform to legal 1280x720 HDMV"
    );
    let bd_frames = decode_bdmv_m2ts_h264_native(&bd_720_dir.join("BDMV/STREAM/00000.m2ts"));
    assert_eq!(bd_frames.len(), 4);
    assert_eq!((bd_frames[0].width, bd_frames[0].height), (1280, 720));

    // Tamper CLPI video_format nibble (5 = 720p -> 6 = 1080p) and mirror to BACKUP: verifier must reject mismatch!
    let clpi_path = bd_720_dir.join("BDMV/CLIPINF/00000.clpi");
    let clpi_bak = bd_720_dir.join("BDMV/BACKUP/CLIPINF/00000.clpi");
    let mut clpi = fs::read(&clpi_path).unwrap();
    let prog_pos = u32::from_be_bytes(clpi[12..16].try_into().unwrap()) as usize;
    // ProgramInfo body starts at prog_pos + 4; first stream starts at +10; format|rate is at +4 of stream entry.
    let fmt_off = prog_pos + 4 + 10 + 4;
    assert_eq!(
        (clpi[fmt_off] >> 4) & 0x0F,
        5,
        "720p CLPI must encode video_format=5"
    );
    clpi[fmt_off] = (6 << 4) | (clpi[fmt_off] & 0x0F);
    fs::write(&clpi_path, &clpi).unwrap();
    fs::write(&clpi_bak, &clpi).unwrap();
    let clpi_err =
        disc_library::disc_mastering::bdmv_author::verify_bdmv_dir(&bd_720_dir).unwrap_err();
    assert!(
        clpi_err.contains("video_format"),
        "expected CLPI video_format mismatch rejection, got: {clpi_err}"
    );

    // 2. P2-3: CUE verification rejects multi-segment relative paths, Windows backslash traversal,
    //    and symlinked BIN/CDTEXTFILE references pointing outside the sheet directory.
    let wav = s.dir.join("tone_p23.wav");
    write_tone_wav(&wav, 44_100, 2, 440.0, 1000);
    let cue_dir = s.dir.join("cue_contain");
    fs::create_dir_all(&cue_dir).unwrap();
    let cue_path = cue_dir.join("disc.cue");
    let cdda_res = cli_json(
        &data,
        &[
            "--disc-mastering",
            "author_cdda",
            &json!({
                "source": wav,
                "output": cue_path,
                "album_title": "Containment",
                "album_performer": "Tester",
                "write_cdtext_binary": true
            })
            .to_string(),
        ],
    );
    assert_eq!(cdda_res["verified"], true, "{cdda_res}");
    let orig_cue = fs::read_to_string(&cue_path).unwrap();

    // Multi-segment subpath inside CUE dir must be rejected even if the subdirectory file exists.
    let sub_dir = cue_dir.join("sub");
    fs::create_dir_all(&sub_dir).unwrap();
    fs::copy(cue_dir.join("disc.bin"), sub_dir.join("nested.bin")).unwrap();
    let sub_cue = orig_cue.replace("disc.bin", "sub/nested.bin");
    fs::write(&cue_path, &sub_cue).unwrap();
    let err_sub = disc_library::disc_mastering::cdda::verify_cdda_cue(&cue_path).unwrap_err();
    assert!(err_sub.contains("single plain file name"), "{err_sub}");

    // Backslash escape must be rejected on Unix as well as Windows.
    let bs_cue = orig_cue.replace("disc.bin", "..\\..\\escape.bin");
    fs::write(&cue_path, &bs_cue).unwrap();
    let err_bs = disc_library::disc_mastering::cdda::verify_cdda_cue(&cue_path).unwrap_err();
    assert!(err_bs.contains("single plain file name"), "{err_bs}");

    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        let outside_bin = s.dir.join("outside_secret.bin");
        fs::copy(cue_dir.join("disc.bin"), &outside_bin).unwrap();
        let sym_bin = cue_dir.join("sym_track.bin");
        symlink(&outside_bin, &sym_bin).unwrap();
        let sym_cue = orig_cue.replace("disc.bin", "sym_track.bin");
        fs::write(&cue_path, &sym_cue).unwrap();
        let err_sym = disc_library::disc_mastering::cdda::verify_cdda_cue(&cue_path).unwrap_err();
        assert!(err_sym.contains("symbolic link"), "{err_sym}");
    }

    // 3. P1-2: Streaming MP4 decoder matches full decode frame-for-frame and honors live R16 policy.
    let mut stream = disc_library::disc_mastering::aac_dec::open_mp4_media_stream(&widescreen_mp4)
        .expect("open streaming MP4");
    assert_eq!(
        (stream.width(), stream.height(), stream.total_frames()),
        (640, 360, 4)
    );
    let mut streamed_y = Vec::new();
    while let Some(f) = stream.next_frame().unwrap() {
        streamed_y.push(f.y);
    }
    let full = disc_library::disc_mastering::aac_dec::decode_mp4_media(&widescreen_mp4).unwrap();
    assert_eq!(streamed_y.len(), full.frames.len());
    for (a, b) in streamed_y.iter().zip(full.frames.iter()) {
        assert_eq!(a, &b.y);
    }

    let prev_cfg = disc_library::memory_budget::shared_config();
    disc_library::memory_budget::apply_shared_config(
        disc_library::memory_budget::BudgetConfig::new(
            disc_library::memory_budget::ResourceMode::Performance,
        ),
    );
    assert_eq!(
        disc_library::disc_mastering::active_memory_policy(),
        disc_library::media_pipeline::types::MemoryPolicy::Performance
    );
    let perf_batch = disc_library::disc_mastering::active_streaming_frame_batch_len(1920, 1080, 4);
    disc_library::memory_budget::apply_shared_config(
        disc_library::memory_budget::BudgetConfig::new(
            disc_library::memory_budget::ResourceMode::Yolo,
        ),
    );
    assert_eq!(
        disc_library::disc_mastering::active_memory_policy(),
        disc_library::media_pipeline::types::MemoryPolicy::Yolo
    );
    let yolo_batch = disc_library::disc_mastering::active_streaming_frame_batch_len(1920, 1080, 4);
    assert!(yolo_batch >= perf_batch.min(64));
    disc_library::memory_budget::apply_shared_config(prev_cfg);

    // 4. P1-1 / P2-1: MMC-6 CD-Text Lead-In R-W packing, Feature 0x0000 Profile List on empty
    //    drive, SCSI INQUIRY parsing, and Mode Page 0x05 data profiles work end-to-end.
    let mut cfg_buf = vec![0u8; 48];
    cfg_buf[0..4].copy_from_slice(&36u32.to_be_bytes());
    cfg_buf[6..8].copy_from_slice(&0x0000u16.to_be_bytes());
    cfg_buf[8..10].copy_from_slice(&0x0000u16.to_be_bytes());
    cfg_buf[11] = 12;
    cfg_buf[12..14].copy_from_slice(&0x0009u16.to_be_bytes());
    cfg_buf[16..18].copy_from_slice(&0x0011u16.to_be_bytes());
    cfg_buf[20..22].copy_from_slice(&0x0041u16.to_be_bytes());
    cfg_buf[24..26].copy_from_slice(&0x002Eu16.to_be_bytes());
    cfg_buf[27] = 4;
    cfg_buf[28] = 0x21;
    let mut caps = disc_os_ffi::optical_burn::BurnerCapabilities::default();
    let (prof, sao_rw) =
        disc_os_ffi::optical_burn::parse_mmc_get_configuration(&cfg_buf, &mut caps);
    assert_eq!(prof, 0);
    assert!(caps.any_write() && caps.cd_r && caps.dvd_r && caps.bd_r);
    assert!(sao_rw);
    assert!(disc_os_ffi::optical_burn::build_mmc_data_mode_page_05(0x0009, true).is_some());
    assert!(disc_os_ffi::optical_burn::build_mmc_data_mode_page_05(0x0011, false).is_some());
    assert!(disc_os_ffi::optical_burn::build_mmc_data_mode_page_05(0x0041, true).is_none());
}

#[test]
fn pure_udf250_multisession_finalization_dvd_menu_vm_and_mmc6_burn_protocol_e2e() {
    let s = Scratch::new("audit-remediation-e2e");
    let data = s.dir.join("data");
    fs::create_dir_all(&data).unwrap();

    // 1. Pure UDF 2.50 open -> append session 2 -> finalize -> reject session 3 via real CLI.
    let f1 = s.dir.join("session1.txt");
    let f2 = s.dir.join("session2.txt");
    let f3 = s.dir.join("session3.txt");
    fs::write(&f1, b"pure-udf250-session-one-payload\n").unwrap();
    fs::write(&f2, b"pure-udf250-session-two-payload\n").unwrap();
    fs::write(&f3, b"pure-udf250-session-three-rejected\n").unwrap();
    let udf_iso = s.dir.join("pure_udf250_multi.iso");

    let m1 = cli_json(
        &data,
        &[
            "--disc-mastering",
            "master_iso",
            &json!({
                "output": udf_iso,
                "volume_label": "PURE_UDF_E2E",
                "filesystem": "udf250",
                "finalize_disc": false,
                "sources": [{"source": f1, "disc_path": "s1/one.txt"}]
            })
            .to_string(),
        ],
    );
    assert_eq!(m1["verified"], true);
    assert_eq!(m1["finalized"], false);
    assert_eq!(m1["session_count"], 1);

    let v1 = cli_json(
        &data,
        &[
            "--disc-mastering",
            "verify",
            &json!({"path": udf_iso}).to_string(),
        ],
    );
    assert_eq!(v1["verified"], true);
    assert_eq!(v1["finalized"], false);
    assert_eq!(v1["session_count"], 1);

    let m2 = cli_json(
        &data,
        &[
            "--disc-mastering",
            "append_session",
            &json!({
                "image": udf_iso,
                "finalize_disc": true,
                "sources": [{"source": f2, "disc_path": "s2/two.txt"}]
            })
            .to_string(),
        ],
    );
    assert_eq!(m2["verified"], true);
    assert_eq!(m2["finalized"], true);
    assert_eq!(m2["session_count"], 2);

    let v2 = cli_json(
        &data,
        &[
            "--disc-mastering",
            "verify",
            &json!({"path": udf_iso}).to_string(),
        ],
    );
    assert_eq!(v2["verified"], true);
    assert_eq!(v2["finalized"], true);
    assert_eq!(v2["session_count"], 2);
    verify_iso_external(&udf_iso, &[("s1/one.txt", &f1), ("s2/two.txt", &f2)], false);

    // Appending onto a finalized pure UDF 2.50 image must fail cleanly.
    let rej = bin_cmd(&data)
        .args([
            "--disc-mastering",
            "append_session",
            &json!({
                "image": udf_iso,
                "finalize_disc": true,
                "sources": [{"source": f3, "disc_path": "s3/three.txt"}]
            })
            .to_string(),
        ])
        .output()
        .expect("run disc-library append_session");
    assert!(
        !rej.status.success(),
        "append_session must fail on finalized pure UDF 2.50 image"
    );
    let rej_err = String::from_utf8_lossy(&rej.stderr);
    assert!(
        rej_err.contains("finalized"),
        "expected finalized refusal, got: {rej_err}"
    );

    // 2. DVD-Video menu PGC pre-commands == 0, post-commands == 1 (JumpTT 1), infinite still,
    //    and Nav Pack JumpVTS_PTT operand byte order [0x30, 0x05, 0x00, ch, 0x01, 0x01, 0x00, 0x00].
    let src_mp4 = s.dir.join("dvd_menu_clip.mp4");
    write_native_h264_mp4(&src_mp4, 640, 360, 30, 12, false, 0, 440.0);
    let dvd_with_menu = s.dir.join("dvd_with_menu");
    let dvd_no_menu = s.dir.join("dvd_no_menu");

    let authored_menu = cli_json(
        &data,
        &[
            "--disc-mastering",
            "author_dvd",
            &json!({
                "source": src_mp4,
                "output": dvd_with_menu,
                "menu_title": "CHAPTER TEST",
                "include_menu": true,
                "chapters": [
                    {"start_ms": 0, "title": "Opening"},
                    {"start_ms": 150, "title": "Middle"},
                    {"start_ms": 300, "title": "Finale"}
                ]
            })
            .to_string(),
        ],
    );
    assert_eq!(authored_menu["verified"], true);

    let vmg_ifo = fs::read(dvd_with_menu.join("VIDEO_TS/VIDEO_TS.IFO")).unwrap();
    let pgc = 2 * 2048 + 32;
    let cmd_off = u16::from_be_bytes([vmg_ifo[pgc + 0xE4], vmg_ifo[pgc + 0xE5]]) as usize;
    let pre_cmds = u16::from_be_bytes([vmg_ifo[pgc + cmd_off], vmg_ifo[pgc + cmd_off + 1]]);
    let post_cmds = u16::from_be_bytes([vmg_ifo[pgc + cmd_off + 2], vmg_ifo[pgc + cmd_off + 3]]);
    assert_eq!(
        pre_cmds, 0,
        "VMGM menu PGC must not jump past menu in pre-commands"
    );
    assert_eq!(
        post_cmds, 1,
        "VMGM menu PGC must keep JumpTT 1 in post-commands"
    );
    assert_eq!(
        &vmg_ifo[pgc + cmd_off + 8..pgc + cmd_off + 16],
        &[0x30, 0x02, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00]
    );
    let cpb_off = u16::from_be_bytes([vmg_ifo[pgc + 0xE8], vmg_ifo[pgc + 0xE9]]) as usize;
    assert_eq!(
        vmg_ifo[pgc + cpb_off + 2],
        0xFF,
        "menu cell must pause indefinitely"
    );

    let menu_vob = fs::read(dvd_with_menu.join("VIDEO_TS/VIDEO_TS.VOB")).unwrap();
    let hli = 45 + 0x5E;
    let btn_base = hli + 46;
    assert_eq!(
        menu_vob[hli + 17],
        3,
        "menu Nav Pack must expose 3 chapter buttons"
    );
    for ch in 1..=3u8 {
        let b = btn_base + usize::from(ch - 1) * 18;
        assert_eq!(
            &menu_vob[b + 10..b + 18],
            &[0x30, 0x05, 0x00, ch, 0x01, 0x01, 0x00, 0x00],
            "chapter {ch} button must carry spec JumpVTS_PTT(pttn={ch}, vtsn=1, vts_ttn=1)"
        );
    }

    let authored_no_menu = cli_json(
        &data,
        &[
            "--disc-mastering",
            "author_dvd",
            &json!({
                "source": src_mp4,
                "output": dvd_no_menu,
                "include_menu": false
            })
            .to_string(),
        ],
    );
    assert_eq!(authored_no_menu["verified"], true);
    let vmg_no_menu = fs::read(dvd_no_menu.join("VIDEO_TS/VIDEO_TS.IFO")).unwrap();
    let cmd_off_nm =
        u16::from_be_bytes([vmg_no_menu[pgc + 0xE4], vmg_no_menu[pgc + 0xE5]]) as usize;
    assert_eq!(
        u16::from_be_bytes([
            vmg_no_menu[pgc + cmd_off_nm],
            vmg_no_menu[pgc + cmd_off_nm + 1]
        ]),
        1
    );
    assert_eq!(
        u16::from_be_bytes([
            vmg_no_menu[pgc + cmd_off_nm + 2],
            vmg_no_menu[pgc + cmd_off_nm + 3]
        ]),
        0
    );

    // 3. MMC-6 binary SAO CUE sheet, Track 1 pregap -150 anchor, and profile-aware finalization.
    let tracks: Vec<disc_os_ffi::optical_burn::CddaCueTrackEntry> = (1..=12u8)
        .map(|t| disc_os_ffi::optical_burn::CddaCueTrackEntry {
            track_number: t,
            index00_frame: if t > 1 {
                Some(u64::from(t - 1) * 3655 - 75)
            } else {
                None
            },
            index01_frame: u64::from(t - 1) * 3655,
            pregap_frames: if t == 1 { 300 } else { 75 },
        })
        .collect();
    let cue = disc_os_ffi::optical_burn::build_mmc_sao_cue_sheet(&tracks, 45_000, false);
    let t12 = cue
        .chunks_exact(8)
        .find(|l| l[1] == 12 && l[2] == 1)
        .expect("Track 12 binary TNO 0x0C");
    // 300 + 11 * 3655 = 40505 frames = 09:00:05
    assert_eq!(t12, &[0x01, 0x0C, 0x01, 0x00, 0x00, 9, 0, 5]);
    let layout = disc_os_ffi::optical_burn::compute_cdda_sao_layout(&tracks, Some(-11_634), 45_000);
    assert_eq!(layout.pregap_start_lba, -150);
    assert_eq!(layout.audio_start_lba, 150);
    assert_eq!(layout.leadin_rw_span, Some((-11_634, 11_484)));
    assert_eq!(
        disc_os_ffi::optical_burn::build_mmc_finalize_plan(0x0043),
        disc_os_ffi::optical_burn::MmcFinalizePlan::SkipSyncOnly
    );
    assert_eq!(
        disc_os_ffi::optical_burn::build_mmc_finalize_plan(0x0012),
        disc_os_ffi::optical_burn::MmcFinalizePlan::SkipSyncOnly
    );
    assert!(matches!(
        disc_os_ffi::optical_burn::build_mmc_finalize_plan(0x001A),
        disc_os_ffi::optical_burn::MmcFinalizePlan::BestEffortStopFormat([0x5B, 0, 0x02, ..])
    ));
    assert!(matches!(
        disc_os_ffi::optical_burn::build_mmc_finalize_plan(0x001B),
        disc_os_ffi::optical_burn::MmcFinalizePlan::CloseRequired {
            primary_close: [0x5B, 0, 0x06, ..],
            fallback_close: Some([0x5B, 0, 0x05, ..]),
            ..
        }
    ));
    assert!(matches!(
        disc_os_ffi::optical_burn::build_mmc_finalize_plan(0x0041),
        disc_os_ffi::optical_burn::MmcFinalizePlan::CloseRequired {
            primary_close: [0x5B, 0, 0x05, ..],
            fallback_close: Some([0x5B, 0, 0x06, ..]),
            ..
        }
    ));
}
