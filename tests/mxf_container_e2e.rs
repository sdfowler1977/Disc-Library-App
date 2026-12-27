//! End-to-end test suite for MXF OP1a container reader and writer
//! (SMPTE ST 377-1 and ST 378) across core KLV/metadata/index/seeking/codecs,
//! settings, CLI, headless MCP/JSON-RPC `--serve`, `--convert`, `--probe`,
//! `operations.dzv3` GUI contract, and zero-provenance output hygiene.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use disc_library::media_pipeline::{
    ac3,
    compute::ComputeTopology,
    h264::{H264EncoderConfig, RealH264Encoder},
    metadata, mp4,
    mxf::{
        self, IndexMode, MxfAudioCodec, MxfColorSpace, MxfPcmTrackInput, MxfReader,
        MxfVideoCodec, MxfYuv420pFrame, Rational, SmpteTimecode,
    },
    profile, source,
    types::{MediaTags, MemoryPolicy},
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "disc-library-mxf-e2e-{tag}-{}-{seq}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl std::ops::Deref for ScratchDir {
    type Target = Path;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn bin_cmd(data_dir: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    cmd.env("DISC_LIBRARY_DATA", data_dir);
    cmd
}

fn cli_mxf_ok(data_dir: &Path, request: &Value) -> Value {
    let out = bin_cmd(data_dir)
        .args(["--mxf-container", &request.to_string()])
        .output()
        .expect("run disc-library --mxf-container");
    assert!(
        out.status.success(),
        "CLI --mxf-container failed for {request}: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout)
        .unwrap_or_else(|e| panic!("CLI stdout not valid JSON: {e}"))
}

fn cli_mxf_err(data_dir: &Path, request: &Value) -> String {
    let out = bin_cmd(data_dir)
        .args(["--mxf-container", &request.to_string()])
        .output()
        .expect("run disc-library --mxf-container");
    assert_eq!(
        out.status.code(),
        Some(1),
        "expected exit code 1 for {request}, got {:?}: stdout={} stderr={}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stderr).into_owned()
}

struct ServeHarness {
    child: Child,
    port: u16,
    key: String,
}

impl ServeHarness {
    fn start(data_dir: &Path) -> Self {
        fs::create_dir_all(data_dir).unwrap();
        fs::write(
            data_dir.join("settings"),
            "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
        )
        .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);

        let mut child = bin_cmd(data_dir)
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn disc-library --serve");
        let mut line = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut line)
            .unwrap();
        assert!(
            line.starts_with("http://127.0.0.1:"),
            "unexpected --serve startup banner: {line:?}"
        );
        let key = fs::read_to_string(data_dir.join("server.key")).unwrap();
        Self { child, port, key }
    }

    fn raw_rpc(&self, payload: Value) -> Value {
        let body = payload.to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.port,
            self.key.trim(),
            body.len(),
            body
        )
        .unwrap();
        let mut resp = Vec::new();
        stream.read_to_end(&mut resp).unwrap();
        let sep = resp
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("HTTP header separator");
        serde_json::from_slice(&resp[sep + 4..]).expect("JSON-RPC response body")
    }

    fn call_tool(&self, name: &str, arguments: Value) -> Value {
        let reply = self.raw_rpc(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }));
        assert!(
            reply.get("error").is_none(),
            "unexpected RPC protocol error: {reply}"
        );
        reply["result"].clone()
    }
}

impl Drop for ServeHarness {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn make_gradient_yuv420p(width: usize, height: usize, count: usize) -> Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    let mut frames = Vec::with_capacity(count);
    for f in 0..count {
        let mut y = vec![0u8; width * height];
        let base_y = (36 + f * 18).min(220) as u8;
        for row in 0..height {
            for col in 0..width {
                let delta = ((row + col) % 16) as u8;
                y[row * width + col] = base_y.saturating_add(delta / 2);
            }
        }
        let u = vec![(110 + f * 4).min(200) as u8; (width / 2) * (height / 2)];
        let v = vec![(146usize.saturating_sub(f * 3)).max(60) as u8; (width / 2) * (height / 2)];
        frames.push((y, u, v));
    }
    frames
}

fn make_sine_pcm16(sample_rate: u32, channels: usize, frames: usize, freq_hz: f64, amp: f64) -> Vec<i16> {
    let mut out = Vec::with_capacity(frames * channels);
    for i in 0..frames {
        let t = i as f64 / f64::from(sample_rate);
        let s = ((2.0 * std::f64::consts::PI * freq_hz * t).sin() * amp * 32767.0).round() as i16;
        for c in 0..channels {
            out.push(if c % 2 == 0 { s } else { s / 2 });
        }
    }
    out
}

fn write_wav_file(path: &Path, sample_rate: u32, channels: u16, pcm: &[i16]) {
    let data_bytes = (pcm.len() * 2) as u32;
    let byte_rate = sample_rate * u32::from(channels) * 2;
    let block_align = channels * 2;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in pcm {
        out.extend_from_slice(&s.to_le_bytes());
    }
    fs::write(path, &out).unwrap();
}

fn make_real_mp4(path: &Path, width: usize, height: usize, frame_count: usize) {
    let mut enc = RealH264Encoder::with_config(H264EncoderConfig::new(width, height, 25, 1500));
    let mut writer = mp4::Mp4Writer::create(
        path,
        width as u32,
        height as u32,
        25,
        &metadata::playback_tags(&MediaTags::default()),
        &[],
    )
    .unwrap();
    writer.set_video_config(enc.avcc_record());
    let aidx = writer.add_audio(mp4::AudioTrackSpec::ac3("Main", *b"eng", 48_000, 2));
    let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let ac3_frames = ac3::split_syncframes(&ac3::generate_ac3_stream(frame_count, ac3::Ac3Role::Main)).frames;
    let frames = make_gradient_yuv420p(width, height, frame_count);
    for (i, (y, u, v)) in frames.iter().enumerate() {
        let (sample, _) = enc.encode_yuv420p(&topo, y, u, v, (i as u64) * 40_000, i == 0 || i == 4);
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .unwrap();
        if let Some(af) = ac3_frames.get(i) {
            writer.set_audio_frame_samples(aidx, 1536);
            writer.write_audio_sample(aidx, af).unwrap();
        }
    }
    writer.finish().unwrap();
}

#[test]
fn mxf_op1a_all_inhouse_video_and_multitrack_audio_codecs_roundtrip() {
    let dir = ScratchDir::new("codecs");
    let w = 64usize;
    let h = 48usize;
    let frame_count = 8usize;
    let frames = make_gradient_yuv420p(w, h, frame_count);
    let yuv_refs: Vec<MxfYuv420pFrame<'_>> = frames
        .iter()
        .map(|(y, u, v)| MxfYuv420pFrame { y, u, v })
        .collect();

    let pcm_a = make_sine_pcm16(48_000, 2, 48_000, 440.0, 0.4);
    let pcm_b = make_sine_pcm16(48_000, 2, 48_000, 880.0, 0.3);
    let pcm_c = make_sine_pcm16(48_000, 2, 48_000, 660.0, 0.25);
    let pcm_d = make_sine_pcm16(48_000, 2, 48_000, 330.0, 0.35);
    let pcm_e = make_sine_pcm16(48_000, 2, 48_000, 520.0, 0.35);

    // 5 simultaneous distinct audio tracks (24-bit BWF PCM + 16-bit AES3 PCM BE + AC-3 + AAC-LC + MP2)
    let multi_audio = vec![
        MxfPcmTrackInput {
            track_name: "Mix 24-bit".into(),
            codec: MxfAudioCodec::Pcm24Le,
            sample_rate: 48_000,
            channels: 2,
            pcm_i16: &pcm_a,
        },
        MxfPcmTrackInput {
            track_name: "AES3 16-bit BE".into(),
            codec: MxfAudioCodec::Pcm16Be,
            sample_rate: 48_000,
            channels: 2,
            pcm_i16: &pcm_b,
        },
        MxfPcmTrackInput {
            track_name: "Dolby AC-3".into(),
            codec: MxfAudioCodec::Ac3,
            sample_rate: 48_000,
            channels: 2,
            pcm_i16: &pcm_c,
        },
        MxfPcmTrackInput {
            track_name: "AAC-LC".into(),
            codec: MxfAudioCodec::Aac,
            sample_rate: 48_000,
            channels: 2,
            pcm_i16: &pcm_d,
        },
        MxfPcmTrackInput {
            track_name: "MPEG Layer II".into(),
            codec: MxfAudioCodec::Mp2,
            sample_rate: 48_000,
            channels: 2,
            pcm_i16: &pcm_e,
        },
    ];

    // Test EVERY advertised in-house video codec (including HEVC, DV, spatial MPEG-2)!
    let codecs = [
        (MxfVideoCodec::H264, MxfColorSpace::Bt709, IndexMode::Vbr, 4u32),
        (MxfVideoCodec::AvcIntra, MxfColorSpace::Bt709, IndexMode::Vbr, 0u32),
        (MxfVideoCodec::ProRes422, MxfColorSpace::PqBt2020, IndexMode::Vbr, 4u32),
        (MxfVideoCodec::ProRes422Hq, MxfColorSpace::HlgBt2020, IndexMode::Vbr, 0u32),
        (MxfVideoCodec::Hevc, MxfColorSpace::Bt709, IndexMode::Vbr, 0u32),
        (MxfVideoCodec::Ffv1, MxfColorSpace::Bt709, IndexMode::Vbr, 0u32),
        (MxfVideoCodec::Mpeg2, MxfColorSpace::Bt601, IndexMode::Vbr, 0u32),
        (MxfVideoCodec::Dv, MxfColorSpace::Bt601, IndexMode::Cbr, 0u32),
        (MxfVideoCodec::UncompressedYuv422, MxfColorSpace::Bt709, IndexMode::Cbr, 0u32),
    ];

    for (vcodec, colour, idx_mode, body_interval) in codecs {
        let path = dir.join(format!("codec_{}.mxf", vcodec.key()));
        let tracks_for_file = if matches!(
            vcodec,
            MxfVideoCodec::UncompressedYuv422 | MxfVideoCodec::Dv
        ) {
            // CBR requires constant-size audio packets per frame (PCM)
            &multi_audio[..2]
        } else {
            &multi_audio[..]
        };

        let summary = mxf::encode_yuv420p_to_mxf(
            &path,
            w as u32,
            h as u32,
            Rational::new(25, 1),
            vcodec,
            4_000,
            colour,
            SmpteTimecode::parse("10:00:00:00").unwrap(),
            512,
            idx_mode,
            body_interval,
            true,
            true,
            "Codec Matrix",
            &yuv_refs,
            tracks_for_file,
        )
        .unwrap_or_else(|e| panic!("encode MXF {}: {e}", vcodec.key()));
        assert_eq!(summary.edit_units, frame_count as u64);
        if idx_mode == IndexMode::Cbr {
            assert!(summary.index_cbr, "expected CBR index for {}", vcodec.key());
        }

        let (exp_w, exp_h) = if vcodec == MxfVideoCodec::Dv {
            (720usize, 576usize)
        } else {
            (w, h)
        };

        // Verify source::detect, source::probe, and profile::profile
        assert_eq!(source::detect(&path).unwrap(), source::SourceKind::Mxf);
        let probed = source::probe(&path).unwrap();
        assert_eq!(probed.size, (exp_w as u32, exp_h as u32));
        let prof = profile::profile(&path).unwrap();
        assert_eq!(prof.width, exp_w as u32);
        assert_eq!(prof.height, exp_h as u32);
        assert_eq!(prof.audio_tracks, tracks_for_file.len() as u64);
        if matches!(colour, MxfColorSpace::PqBt2020 | MxfColorSpace::HlgBt2020) {
            assert!(prof.colour.hdr(), "HDR colour must survive MXF round-trip for {:?}", colour);
        }

        // Verify clean metadata & SMPTE ST 377-1 / ST 378 streaming validation
        let mut reader = MxfReader::open(&path).unwrap();
        let report = reader.validate_streaming();
        assert!(report.is_valid(), "{} validation findings: {:?}", vcodec.key(), report.findings);
        assert!(report.has_header_partition && report.has_footer_partition && report.has_rip && report.has_index_table);

        // Seek into middle frame (frame 6) via timecode (10:00:00:06) and decode!
        let seek = reader
            .seek_timecode(SmpteTimecode::parse("10:00:00:06").unwrap())
            .unwrap();
        assert_eq!(seek.resolved_edit_unit, 6);
        assert!(seek.via_index_table);
        let decoded = reader.decode_video_frame(6).unwrap();
        assert_eq!(decoded.width, exp_w);
        assert_eq!(decoded.height, exp_h);
        assert_eq!(decoded.timecode.format(), "10:00:00:06");

        // FFV1, HEVC (I_PCM), and Uncompressed must be bit-exact on Y plane!
        if matches!(
            vcodec,
            MxfVideoCodec::Ffv1 | MxfVideoCodec::Hevc | MxfVideoCodec::UncompressedYuv422
        ) {
            assert_eq!(decoded.y, frames[6].0, "{} Y plane must be bit-exact", vcodec.key());
        } else if vcodec == MxfVideoCodec::Mpeg2 {
            // Finding #1 regression: MPEG-2 must preserve actual spatial Y/U/V detail (NOT flat!)
            let mse: f64 = frames[6]
                .0
                .iter()
                .zip(decoded.y.iter())
                .map(|(&a, &b)| {
                    let d = f64::from(a) - f64::from(b);
                    d * d
                })
                .sum::<f64>()
                / decoded.y.len() as f64;
            let psnr = 10.0 * (255.0 * 255.0 / mse.max(1e-9)).log10();
            assert!(psnr > 34.0, "MPEG-2 decoded spatial PSNR too low: {psnr:.2} dB");
        } else if vcodec == MxfVideoCodec::Dv {
            // DV must preserve both mean luma (~147.5 for frame 6) and spatial stripe detail (144..151)
            let mean_y = decoded.y.iter().map(|&b| f64::from(b)).sum::<f64>() / decoded.y.len() as f64;
            let min_y = *decoded.y.iter().min().unwrap();
            let max_y = *decoded.y.iter().max().unwrap();
            assert!((mean_y - 147.5).abs() < 4.0, "DV decoded frame 6 mean luma mismatch: {mean_y:.2}");
            assert!(max_y.saturating_sub(min_y) >= 6, "DV decoded frame looks flat: {min_y}..{max_y}");
        }

        // Decode ALL audio tracks and verify non-empty audio samples
        for ti in 0..tracks_for_file.len() {
            let a = reader.decode_audio_track(ti, 0, None).unwrap();
            assert!(!a.pcm_i16.is_empty(), "{} audio track {ti} empty", vcodec.key());
            assert_eq!(a.sample_rate, 48_000);
            assert_eq!(a.channels, 2);
        }
    }

    // Verify FLAC audio inside MXF too
    let flac_mxf = dir.join("flac_audio.mxf");
    let flac_track = vec![MxfPcmTrackInput {
        track_name: "FLAC Master".into(),
        codec: MxfAudioCodec::Flac,
        sample_rate: 48_000,
        channels: 2,
        pcm_i16: &pcm_a[..4800 * 2],
    }];
    mxf::encode_yuv420p_to_mxf(
        &flac_mxf,
        w as u32,
        h as u32,
        Rational::new(25, 1),
        MxfVideoCodec::AvcIntra,
        2_000,
        MxfColorSpace::Bt709,
        SmpteTimecode::parse("01:00:00:00").unwrap(),
        512,
        IndexMode::Vbr,
        0,
        true,
        true,
        "",
        &yuv_refs[..4],
        &flac_track,
    )
    .unwrap();
    let mut fr = MxfReader::open(&flac_mxf).unwrap();
    let dec_flac = fr.decode_audio_track(0, 0, None).unwrap();
    assert_eq!(dec_flac.pcm_i16.len(), 4800 * 2);
}

#[test]
fn mxf_op1a_drop_frame_timecode_run_in_and_keyframe_seeking() {
    let dir = ScratchDir::new("seek-df");
    let path = dir.join("ntsc_df.mxf");
    let w = 64usize;
    let h = 48usize;
    let frames = make_gradient_yuv420p(w, h, 10);
    let yuv_refs: Vec<MxfYuv420pFrame<'_>> = frames
        .iter()
        .map(|(y, u, v)| MxfYuv420pFrame { y, u, v })
        .collect();
    let pcm = make_sine_pcm16(48_000, 2, 48_000, 1000.0, 0.35);
    let audio = vec![MxfPcmTrackInput {
        track_name: "NTSC Stereo".into(),
        codec: MxfAudioCodec::Pcm24Le,
        sample_rate: 48_000,
        channels: 2,
        pcm_i16: &pcm,
    }];

    // Start 2 frames before the drop-frame minute boundary (`00:00:59;28`) at 29.97 fps!
    let start_tc = SmpteTimecode::parse("00:00:59;28").unwrap();
    assert!(start_tc.drop_frame);
    mxf::encode_yuv420p_to_mxf(
        &path,
        w as u32,
        h as u32,
        Rational::new(30_000, 1_001),
        MxfVideoCodec::H264,
        2_000,
        MxfColorSpace::Bt709,
        start_tc,
        512,
        IndexMode::Vbr,
        5,
        true,
        true,
        "",
        &yuv_refs,
        &audio,
    )
    .unwrap();

    // Verify frame 2 crosses drop-frame minute boundary cleanly (`00:01:00;02`, skipping ;00 and ;01)
    let mut reader = MxfReader::open(&path).unwrap();
    let s2 = reader.seek_frame(2).unwrap();
    assert_eq!(s2.timecode.format(), "00:01:00;02");
    let cp2 = reader.read_content_package(2).unwrap();
    assert_eq!(cp2.timecode.unwrap().format(), "00:01:00;02");

    // Verify seeking by drop-frame timecode lands back on exact edit unit 2
    let s_tc = reader
        .seek_timecode(SmpteTimecode::parse("00:01:00;02").unwrap())
        .unwrap();
    assert_eq!(s_tc.resolved_edit_unit, 2);

    // Verify keyframe seek from a non-keyframe P-frame (frame 3) resolves to keyframe 0
    let skf = reader.seek_keyframe(3).unwrap();
    assert_eq!(skf.requested_edit_unit, 3);
    assert_eq!(skf.resolved_edit_unit, 0);
    assert_eq!(skf.flags & 0x80, 0x80);

    // Verify Run-In tolerance (SMPTE ST 377-1 allows up to 65536 bytes of run-in)
    let raw = fs::read(&path).unwrap();
    let run_in_path = dir.join("with_run_in.mxf");
    let mut with_run_in = vec![0xAAu8; 256];
    with_run_in.extend_from_slice(&raw);
    fs::write(&run_in_path, &with_run_in).unwrap();
    assert_eq!(source::detect(&run_in_path).unwrap(), source::SourceKind::Mxf);
    let mut rr = MxfReader::open(&run_in_path).unwrap();
    assert_eq!(rr.edit_unit_count(), 10);
    assert_eq!(rr.seek_frame(7).unwrap().resolved_edit_unit, 7);
}

#[test]
fn mxf_container_cli_settings_convert_and_mcp_rpc_e2e() {
    let dir = ScratchDir::new("cli-rpc");
    let data_dir = dir.join("data");
    fs::create_dir_all(&data_dir).unwrap();

    // 1. Settings CLI: configure MXF settings and output.container = mxf (no artificial caps!)
    for (k, v) in [
        ("output.container", "mxf"),
        ("mxf.video_codec", "prores_422"),
        ("mxf.audio_codec", "pcm24"),
        ("mxf.audio_tracks", "16"),
        ("mxf.kag_size", "4096"),
        ("mxf.timecode_start", "02:30:00:00"),
        ("mxf.body_partition_interval_frames", "3"),
        ("mxf.video_bitrate_kbps", "250000"),
    ] {
        let out = bin_cmd(&data_dir)
            .args(["--settings-set", &format!("{k}={v}")])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "--settings-set {k}={v} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // Invalid timecode setting must be rejected cleanly without corrupting prior valid settings
    let bad_tc = bin_cmd(&data_dir)
        .args(["--settings-set", "mxf.timecode_start=99:99:99:99"])
        .output()
        .unwrap();
    assert!(!bad_tc.status.success());

    let get_out = bin_cmd(&data_dir)
        .args(["--settings-get", "mxf.timecode_start"])
        .output()
        .unwrap();
    assert!(get_out.status.success());
    let get_json: Value = serde_json::from_slice(&get_out.stdout).unwrap();
    assert_eq!(get_json["value"], json!("02:30:00:00"));

    // 2. Prepare real MP4 source + 2 external WAV audio tracks for multi-track MXF wrap
    let src_mp4 = dir.join("source.mp4");
    make_real_mp4(&src_mp4, 64, 48, 6);
    let wav_extra = dir.join("commentary.wav");
    write_wav_file(&wav_extra, 48_000, 2, &make_sine_pcm16(48_000, 2, 24_000, 660.0, 0.3));

    // 3. CLI --mxf-container wrap (uses studio.json defaults: prores_422, pcm24, mxf.audio_tracks=16, kag_size 4096, tc 02:30:00:00!)
    let wrapped_mxf = dir.join("wrapped.mxf");
    let wrap_res = cli_mxf_ok(
        &data_dir,
        &json!({
            "action": "wrap",
            "source": src_mp4.to_str().unwrap(),
            "output": wrapped_mxf.to_str().unwrap(),
            "audio_sources": [
                {"path": wav_extra.to_str().unwrap(), "track_name": "Commentary", "codec": "pcm16"}
            ]
        }),
    );
    assert_eq!(wrap_res["valid"], json!(true));
    assert_eq!(wrap_res["clean_metadata"], json!(true));
    assert_eq!(wrap_res["edit_units"], json!(6));
    // Finding #5: mxf.audio_tracks=16 setting is wired and honored!
    assert_eq!(wrap_res["audio_tracks"], json!(16));
    assert_eq!(wrap_res["start_timecode"], json!("02:30:00:00"));
    assert_eq!(wrap_res["video_codec"], json!("prores_422"));
    assert!(wrap_res["partition_count"].as_u64().unwrap() >= 3); // Header + Body + Footer

    // Also verify explicit request fields audio_tracks, sample_rate, channels override settings!
    let custom_layout_mxf = dir.join("custom_layout.mxf");
    let layout_res = cli_mxf_ok(
        &data_dir,
        &json!({
            "action": "wrap",
            "source": src_mp4.to_str().unwrap(),
            "output": custom_layout_mxf.to_str().unwrap(),
            "audio_tracks": 2,
            "sample_rate": 44100,
            "channels": 1,
            "audio_sources": [
                {"path": wav_extra.to_str().unwrap(), "track_name": "Commentary", "codec": "pcm16"}
            ]
        }),
    );
    assert_eq!(layout_res["valid"], json!(true));
    assert_eq!(layout_res["audio_tracks"], json!(2));
    let layout_inspect = cli_mxf_ok(
        &data_dir,
        &json!({"action": "inspect", "source": custom_layout_mxf.to_str().unwrap()}),
    );
    let layout_atrks = layout_inspect["audio_tracks"].as_array().unwrap();
    assert_eq!(layout_atrks.len(), 2);
    assert_eq!(layout_atrks[0]["sample_rate"], json!(44100));
    assert_eq!(layout_atrks[0]["channels"], json!(1));
    assert_eq!(layout_atrks[1]["sample_rate"], json!(44100));
    assert_eq!(layout_atrks[1]["channels"], json!(1));

    // 4. CLI --mxf-container inspect & validate
    let inspect_res = cli_mxf_ok(
        &data_dir,
        &json!({"action": "inspect", "source": wrapped_mxf.to_str().unwrap()}),
    );
    assert_eq!(inspect_res["is_op1a"], json!(true));
    assert_eq!(inspect_res["audio_tracks"].as_array().unwrap().len(), 16);
    assert_eq!(inspect_res["video"]["width"], json!(64));
    assert_eq!(inspect_res["video"]["height"], json!(48));
    assert_eq!(inspect_res["validation"]["valid"], json!(true));

    let val_res = cli_mxf_ok(
        &data_dir,
        &json!({"action": "validate", "source": wrapped_mxf.to_str().unwrap()}),
    );
    assert_eq!(val_res["valid"], json!(true));
    assert_eq!(val_res["clean"], json!(true));
    assert_eq!(val_res["container"], json!("mxf"));

    // 5. CLI --mxf-container seek (by timecode, decoding frame + saving PNG preview!)
    let preview_png = dir.join("seek_preview.png");
    let seek_res = cli_mxf_ok(
        &data_dir,
        &json!({
            "action": "seek",
            "source": wrapped_mxf.to_str().unwrap(),
            "timecode": "02:30:00:04",
            "decode": true,
            "preview_output": preview_png.to_str().unwrap(),
        }),
    );
    assert_eq!(seek_res["resolved_edit_unit"], json!(4));
    assert_eq!(seek_res["via_index_table"], json!(true));
    assert_eq!(seek_res["system_item_timecode"], json!("02:30:00:04"));
    assert!(preview_png.is_file());
    let png_bytes = fs::read(&preview_png).unwrap();
    assert_eq!(&png_bytes[..8], b"\x89PNG\r\n\x1a\n");

    // 6. CLI --mxf-container unwrap (extract video essence + all audio tracks to WAV dir)
    let raw_vid_out = dir.join("extracted_video.prores");
    let audio_dir = dir.join("extracted_audio");
    let unwrap_res = cli_mxf_ok(
        &data_dir,
        &json!({
            "action": "unwrap",
            "source": wrapped_mxf.to_str().unwrap(),
            "extract_video": raw_vid_out.to_str().unwrap(),
            "extract_audio_dir": audio_dir.to_str().unwrap(),
            "start_frame": 1,
            "frame_count": 4,
        }),
    );
    assert_eq!(unwrap_res["video_frames_written"], json!(4));
    assert!(raw_vid_out.is_file());
    assert_eq!(unwrap_res["audio_outputs"].as_array().unwrap().len(), 16);
    assert!(audio_dir.join("track_01.wav").is_file());
    assert!(audio_dir.join("track_02.wav").is_file());
    assert!(audio_dir.join("track_16.wav").is_file());

    // 7. CLI --probe and --convert (MP4 -> MXF -> MP4 and MXF -> WAV)
    let probe_out = bin_cmd(&data_dir)
        .args(["--probe", wrapped_mxf.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(probe_out.status.success(), "--probe MXF failed: {}", String::from_utf8_lossy(&probe_out.stderr));

    let converted_mp4 = dir.join("from_mxf.mp4");
    let conv_out = bin_cmd(&data_dir)
        .args([
            "--convert",
            wrapped_mxf.to_str().unwrap(),
            converted_mp4.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        conv_out.status.success(),
        "--convert MXF->MP4 failed: {}",
        String::from_utf8_lossy(&conv_out.stderr)
    );
    assert!(converted_mp4.is_file());
    assert_eq!(source::detect(&converted_mp4).unwrap(), source::SourceKind::Mp4);

    let converted_mxf = dir.join("from_mp4.mxf");
    let conv_mxf_out = bin_cmd(&data_dir)
        .args([
            "--convert",
            src_mp4.to_str().unwrap(),
            converted_mxf.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        conv_mxf_out.status.success(),
        "--convert MP4->MXF failed: {}",
        String::from_utf8_lossy(&conv_mxf_out.stderr)
    );
    assert_eq!(source::detect(&converted_mxf).unwrap(), source::SourceKind::Mxf);

    // 8. Scoped CLI failure isolation (out-of-range seek & unknown field fail cleanly)
    let err_oob = cli_mxf_err(
        &data_dir,
        &json!({"action": "seek", "source": wrapped_mxf.to_str().unwrap(), "frame": 999}),
    );
    assert!(err_oob.contains("out of range"), "{err_oob}");
    let err_field = cli_mxf_err(
        &data_dir,
        &json!({"action": "inspect", "source": wrapped_mxf.to_str().unwrap(), "bogus": 1}),
    );
    assert!(err_field.contains("unsupported field"), "{err_field}");

    // 9. Headless MCP / JSON-RPC --serve verification (tools/list + tools/call + scoped failure isolation)
    let serve_data = dir.join("serve_data");
    let server = ServeHarness::start(&serve_data);
    let tools_list = server.raw_rpc(json!({"jsonrpc": "2.0", "id": 10, "method": "tools/list", "params": {}}));
    let tools = tools_list["result"]["tools"]
        .as_array()
        .expect("tools array");
    assert!(
        tools.iter().any(|t| t["name"] == json!("mxf_container")),
        "MCP tools/list must advertise mxf_container"
    );

    let rpc_inspect = server.call_tool(
        "mxf_container",
        json!({"action": "inspect", "source": wrapped_mxf.to_str().unwrap()}),
    );
    assert_eq!(rpc_inspect["isError"], json!(false), "{rpc_inspect}");
    assert_eq!(rpc_inspect["structuredContent"]["is_op1a"], json!(true));
    assert_eq!(rpc_inspect["structuredContent"]["edit_units"], json!(6));

    let rpc_seek = server.call_tool(
        "mxf_container",
        json!({"action": "seek", "source": wrapped_mxf.to_str().unwrap(), "frame": 3, "decode": true}),
    );
    assert_eq!(rpc_seek["isError"], json!(false), "{rpc_seek}");
    assert_eq!(rpc_seek["structuredContent"]["resolved_edit_unit"], json!(3));

    // Scoped RPC failure must NOT affect server health or subsequent valid calls
    let rpc_bad = server.call_tool(
        "mxf_container",
        json!({"action": "seek", "source": wrapped_mxf.to_str().unwrap(), "frame": 5000}),
    );
    assert_eq!(rpc_bad["isError"], json!(true));

    let rpc_after = server.call_tool(
        "mxf_container",
        json!({"action": "validate", "source": wrapped_mxf.to_str().unwrap()}),
    );
    assert_eq!(rpc_after["isError"], json!(false));
    assert_eq!(rpc_after["structuredContent"]["valid"], json!(true));

    // 10. GUI operations.dzv3 contract & canonical SHA-256 content_digest verification
    let ops_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("design/widgets/widget.disc-library.operations.dzv3");
    let ops: Value = serde_json::from_str(&fs::read_to_string(&ops_path).unwrap()).unwrap();
    let ctrl = &ops["controls"]["mxf_container"];
    assert!(ctrl.is_object(), "operations.dzv3 must declare mxf_container");
    assert_eq!(
        ctrl["actions"],
        json!(["inspect", "wrap", "seek", "unwrap", "validate"])
    );
    let declared = ops["content_digest"].as_str().expect("content_digest");
    let mut body = ops.clone();
    body.as_object_mut().unwrap().remove("content_digest");
    let canonical = serde_json::to_string(&body).unwrap();
    let computed = format!("sha256:{:x}", Sha256::digest(canonical.as_bytes()));
    assert_eq!(declared, computed, "operations.dzv3 content_digest mismatch");
}

#[test]
fn mxf_precision_preservation_10bit_422_and_24bit_32bit_pcm_roundtrip() {
    let dir = ScratchDir::new("precision");
    let data_dir = dir.join("data");
    fs::create_dir_all(&data_dir).unwrap();

    // 1. Build a 10-bit 4:2:2 ProRes MXF with distinct odd/even chroma rows
    // and non-zero low 2 bits in 10-bit luma, plus 24-bit & 32-bit PCM with sub-16-bit LSBs.
    let w = 64usize;
    let h = 48usize;
    let cw = w / 2;
    let mut y10 = vec![0u16; w * h];
    let mut u10 = vec![512u16; cw * h];
    let mut v10 = vec![512u16; cw * h];
    for r in 0..h {
        for c in 0..w {
            y10[r * w + c] = (128 + ((c * 11 + r * 7) % 700)) as u16;
        }
        // Alternate chroma every single row so 4:2:0 vertical downsampling would destroy it!
        let cu = if r % 2 == 0 { 260u16 } else { 760u16 };
        let cv = if r % 2 == 0 { 740u16 } else { 280u16 };
        for c in 0..cw {
            u10[r * cw + c] = cu;
            v10[r * cw + c] = cv;
        }
    }
    let frames_10: Vec<mxf::MxfNativeVideoFrame> = (0..4)
        .map(|_| mxf::MxfNativeVideoFrame::Yuv422p10 {
            width: w,
            height: h,
            y10: y10.clone(),
            u10: u10.clone(),
            v10: v10.clone(),
        })
        .collect();

    // Full 32-bit PCM samples with non-zero bits in bits [8..15] (24-bit LSBs) and [0..7] (32-bit LSBs)
    let total_audio_samples = 4 * 1920 * 2;
    let pcm_full_24: Vec<i32> = (0..total_audio_samples)
        .map(|i| (((i as i32 * 37) % 1000) << 16) | (0x5A << 8))
        .collect();
    let pcm_full_32: Vec<i32> = (0..total_audio_samples)
        .map(|i| (((i as i32 * 53) % 1000) << 16) | (0x5A << 8) | 0x3C)
        .collect();

    let src_mxf = dir.join("master_10bit_24_32.mxf");
    mxf::encode_native_frames_to_mxf(
        &src_mxf,
        w as u32,
        h as u32,
        Rational::new(25, 1),
        MxfVideoCodec::ProRes422Hq,
        200_000,
        MxfColorSpace::Bt709,
        SmpteTimecode::parse("01:00:00:00").unwrap(),
        512,
        IndexMode::Vbr,
        0,
        true,
        true,
        "",
        frames_10.len(),
        10,
        |start, count| Ok(frames_10[start..start + count].to_vec()),
        vec![
            mxf::MxfHighPrecisionAudioTrack {
                track_name: "PCM24".into(),
                codec: MxfAudioCodec::Pcm24Le,
                sample_rate: 48_000,
                channels: 2,
                samples: mxf::MxfAudioSamples::FullI32(&pcm_full_24),
            },
            mxf::MxfHighPrecisionAudioTrack {
                track_name: "PCM32".into(),
                codec: MxfAudioCodec::Pcm32Le,
                sample_rate: 48_000,
                channels: 2,
                samples: mxf::MxfAudioSamples::FullI32(&pcm_full_32),
            },
        ],
    )
    .expect("write 10-bit 4:2:2 + 24/32-bit PCM master MXF");

    // Verify MxfReader preserves 10-bit 4:2:2 video and exact 24/32-bit PCM!
    let mut reader = MxfReader::open(&src_mxf).unwrap();
    let dec_v = reader.decode_video_frame(0).unwrap();
    assert_eq!(dec_v.bit_depth, 10);
    assert!(dec_v.chroma_422);
    match &dec_v.native {
        mxf::MxfNativeVideoFrame::Yuv422p10 { u10: du, .. } => {
            // Even rows vs odd rows must preserve strong 4:2:2 vertical chroma separation!
            let even_mean = du[..cw].iter().map(|&x| f64::from(x)).sum::<f64>() / cw as f64;
            let odd_mean = du[cw..2 * cw].iter().map(|&x| f64::from(x)).sum::<f64>() / cw as f64;
            assert!(
                (odd_mean - even_mean).abs() > 250.0,
                "4:2:2 vertical chroma lost: even={even_mean:.1}, odd={odd_mean:.1}"
            );
        }
        other => panic!("Expected Yuv422p10 from ProRes decode, got {:?}", other),
    }

    let dec_a24 = reader.decode_audio_track(0, 0, None).unwrap();
    assert_eq!(&dec_a24.pcm_full_i32[..64], &pcm_full_24[..64]);
    let dec_a32 = reader.decode_audio_track(1, 0, None).unwrap();
    assert_eq!(&dec_a32.pcm_full_i32[..64], &pcm_full_32[..64]);

    // Transcode MXF -> MXF via CLI keeping ProRes422Hq + PCM32 and verify zero precision loss!
    let rewrapped = dir.join("rewrapped_32bit.mxf");
    let res = cli_mxf_ok(
        &data_dir,
        &json!({
            "action": "wrap",
            "source": src_mxf.to_str().unwrap(),
            "output": rewrapped.to_str().unwrap(),
            "video_codec": "prores_422_hq",
            "audio_codec": "pcm32"
        }),
    );
    assert_eq!(res["valid"], json!(true));
    let mut r2 = MxfReader::open(&rewrapped).unwrap();
    let dec2_v = r2.decode_video_frame(0).unwrap();
    assert_eq!(dec2_v.bit_depth, 10);
    assert!(dec2_v.chroma_422);
    match &dec2_v.native {
        mxf::MxfNativeVideoFrame::Yuv422p10 { u10: du, .. } => {
            let even_mean = du[..cw].iter().map(|&x| f64::from(x)).sum::<f64>() / cw as f64;
            let odd_mean = du[cw..2 * cw].iter().map(|&x| f64::from(x)).sum::<f64>() / cw as f64;
            assert!(
                (odd_mean - even_mean).abs() > 200.0,
                "4:2:2 chroma lost after CLI MXF->MXF transcode: even={even_mean:.1}, odd={odd_mean:.1}"
            );
        }
        other => panic!("Expected Yuv422p10 after transcode, got {:?}", other),
    }
    let dec2_a32 = r2.decode_audio_track(1, 0, None).unwrap();
    assert_eq!(
        &dec2_a32.pcm_full_i32[..64],
        &pcm_full_32[..64],
        "32-bit PCM precision lost across CLI MXF->MXF transcode"
    );

    // Unwrap 32-bit audio to WAV and verify WAV header reports 32 bits_per_sample!
    let wav_dir = dir.join("unwrapped_32");
    let unw = cli_mxf_ok(
        &data_dir,
        &json!({
            "action": "unwrap",
            "source": rewrapped.to_str().unwrap(),
            "extract_audio_dir": wav_dir.to_str().unwrap(),
            "audio_track": 1,
            "start_frame": 0,
            "frame_count": 2
        }),
    );
    assert_eq!(unw["audio_outputs"][0]["bits_per_sample"], json!(32));
    let wav_bytes = fs::read(wav_dir.join("track_02.wav")).unwrap();
    assert_eq!(u16::from_le_bytes([wav_bytes[34], wav_bytes[35]]), 32);
}

#[test]
fn mxf_real_media_grainy_film_copy_and_transcode_codecs_e2e() {
    let real_mp4 = Path::new(r"C:\Users\sdfow\Videos\Disc Library comparisons\Grainy film - 1080p.mp4");
    if !real_mp4.is_file() {
        eprintln!("Skipping real-media test (source not present): {}", real_mp4.display());
        return;
    }

    let dir = ScratchDir::new("real-grainy");
    let data_dir = dir.join("data");
    fs::create_dir_all(&data_dir).unwrap();

    // 1. Real copy-wrap (`video_codec: copy`, `audio_codec: copy`) must strip ALL `Lavc`
    // encoder metadata from AAC ID_FIL elements and validate 100% clean!
    let copy_mxf = dir.join("grainy_copy_aac.mxf");
    let copy_res = cli_mxf_ok(
        &data_dir,
        &json!({
            "action": "wrap",
            "source": real_mp4.to_str().unwrap(),
            "output": copy_mxf.to_str().unwrap(),
            "video_codec": "copy",
            "audio_codec": "copy",
            "index_mode": "vbr"
        }),
    );
    assert_eq!(copy_res["valid"], json!(true), "real copy-wrap failed validation: {copy_res}");
    assert_eq!(copy_res["clean_metadata"], json!(true), "real copy-wrap leaked metadata: {copy_res}");
    assert_eq!(copy_res["findings"], json!([]));
    assert_eq!(copy_res["edit_units"], json!(720));
    assert_eq!(copy_res["audio_tracks"], json!(1));
    assert_eq!(copy_res["audio_track_details"][0]["codec"], json!("aac"));

    let val_copy = cli_mxf_ok(
        &data_dir,
        &json!({"action": "validate", "source": copy_mxf.to_str().unwrap()}),
    );
    assert_eq!(val_copy["valid"], json!(true), "{val_copy}");
    assert_eq!(val_copy["clean"], json!(true), "{val_copy}");

    // Seek & decode real 1080p frame 100 via VBR index table
    let seek_100 = cli_mxf_ok(
        &data_dir,
        &json!({
            "action": "seek",
            "source": copy_mxf.to_str().unwrap(),
            "frame": 100,
            "decode": true
        }),
    );
    assert_eq!(seek_100["resolved_edit_unit"], json!(100));
    assert_eq!(seek_100["via_index_table"], json!(true));
    assert_eq!(seek_100["decoded"]["width"], json!(1920));
    assert_eq!(seek_100["decoded"]["height"], json!(1080));

    // 2. Real copy-video + selected `audio_codec: pcm24` MUST honor pcm24 (NOT leave AAC!)
    let copy_pcm24_mxf = dir.join("grainy_copy_pcm24.mxf");
    let pcm24_res = cli_mxf_ok(
        &data_dir,
        &json!({
            "action": "wrap",
            "source": real_mp4.to_str().unwrap(),
            "output": copy_pcm24_mxf.to_str().unwrap(),
            "video_codec": "copy",
            "audio_codec": "pcm24",
            "index_mode": "vbr"
        }),
    );
    assert_eq!(pcm24_res["valid"], json!(true), "{pcm24_res}");
    assert_eq!(pcm24_res["clean_metadata"], json!(true), "{pcm24_res}");
    assert_eq!(pcm24_res["audio_track_details"][0]["codec"], json!("pcm24"));
    assert_eq!(pcm24_res["audio_track_details"][0]["bits_per_sample"], json!(24));

    // 3. Real copy-video + selected `audio_codec: mp2` MUST produce valid MP2 audio in MXF!
    let copy_mp2_mxf = dir.join("grainy_copy_mp2.mxf");
    let mp2_res = cli_mxf_ok(
        &data_dir,
        &json!({
            "action": "wrap",
            "source": real_mp4.to_str().unwrap(),
            "output": copy_mp2_mxf.to_str().unwrap(),
            "video_codec": "copy",
            "audio_codec": "mp2",
            "index_mode": "vbr"
        }),
    );
    assert_eq!(mp2_res["valid"], json!(true), "{mp2_res}");
    assert_eq!(mp2_res["clean_metadata"], json!(true), "{mp2_res}");
    assert_eq!(mp2_res["audio_track_details"][0]["codec"], json!("mp2"));
    let mut mp2_reader = MxfReader::open(&copy_mp2_mxf).unwrap();
    let dec_mp2 = mp2_reader.decode_audio_track(0, 0, Some(24)).unwrap();
    assert!(
        dec_mp2.pcm_i16.iter().any(|&s| s.abs() > 100),
        "decoded real MP2 audio track from MXF should be non-silent"
    );

    // 4. Real `--convert` MP4 -> MXF must also strip `Lavc` and pass `validate`!
    let conv_mxf = dir.join("grainy_convert.mxf");
    let conv_out = bin_cmd(&data_dir)
        .args([
            "--convert",
            real_mp4.to_str().unwrap(),
            conv_mxf.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        conv_out.status.success(),
        "--convert real MP4->MXF failed: {}",
        String::from_utf8_lossy(&conv_out.stderr)
    );
    let val_conv = cli_mxf_ok(
        &data_dir,
        &json!({"action": "validate", "source": conv_mxf.to_str().unwrap()}),
    );
    assert_eq!(val_conv["valid"], json!(true), "{val_conv}");
    assert_eq!(val_conv["clean"], json!(true), "{val_conv}");

    // 5. Extract a real 4-frame 1080p MXF clip from Grainy film and verify real
    // spatial transcode fidelity across MPEG-2, ProRes 422, HEVC, and DV!
    let mut src_reader = MxfReader::open(&copy_pcm24_mxf).unwrap();
    let mut ref_frames = Vec::with_capacity(4);
    for eu in 0..4u64 {
        ref_frames.push(src_reader.decode_video_frame(eu).unwrap());
    }
    let ref_audio = src_reader.decode_audio_track(0, 0, Some(4)).unwrap();
    let clip_src = dir.join("grainy_clip_4f.mxf");
    mxf::encode_native_frames_to_mxf(
        &clip_src,
        1920,
        1080,
        Rational::new(24000, 1001),
        MxfVideoCodec::UncompressedYuv422,
        0,
        MxfColorSpace::Bt709,
        SmpteTimecode::parse("01:00:00:00").unwrap(),
        512,
        IndexMode::Cbr,
        0,
        true,
        true,
        "",
        4,
        8,
        |start, count| Ok(ref_frames[start..start + count].iter().map(|f| f.native.clone()).collect()),
        vec![mxf::MxfHighPrecisionAudioTrack {
            track_name: "Real Audio".into(),
            codec: MxfAudioCodec::Pcm24Le,
            sample_rate: ref_audio.sample_rate,
            channels: ref_audio.channels,
            samples: mxf::MxfAudioSamples::FullI32(&ref_audio.pcm_full_i32),
        }],
    )
    .unwrap();

    for (codec, expected_w, expected_h) in [
        ("mpeg2", 1920usize, 1080usize),
        ("prores_422", 1920, 1080),
        ("hevc", 1920, 1080),
        ("dv", 720, 480),
    ] {
        let out_mxf = dir.join(format!("real_clip_{codec}.mxf"));
        let wres = cli_mxf_ok(
            &data_dir,
            &json!({
                "action": "wrap",
                "source": clip_src.to_str().unwrap(),
                "output": out_mxf.to_str().unwrap(),
                "video_codec": codec,
                "audio_codec": "pcm24"
            }),
        );
        assert_eq!(wres["valid"], json!(true), "{codec}: {wres}");
        assert_eq!(wres["clean_metadata"], json!(true), "{codec}: {wres}");
        let mut r = MxfReader::open(&out_mxf).unwrap();
        let dec = r.decode_video_frame(2).unwrap();
        assert_eq!((dec.width, dec.height), (expected_w, expected_h));
        // Assert spatial variance (never flat!) and high PSNR on full-res codecs
        let mean = dec.y.iter().map(|&b| f64::from(b)).sum::<f64>() / dec.y.len() as f64;
        let var = dec
            .y
            .iter()
            .map(|&b| {
                let d = f64::from(b) - mean;
                d * d
            })
            .sum::<f64>()
            / dec.y.len() as f64;
        assert!(var > 10.0, "real 1080p {codec} decoded frame has suspiciously low variance: {var:.2}");
        if expected_w == 1920 && expected_h == 1080 {
            let mse: f64 = ref_frames[2]
                .y
                .iter()
                .zip(dec.y.iter())
                .map(|(&a, &b)| {
                    let d = f64::from(a) - f64::from(b);
                    d * d
                })
                .sum::<f64>()
                / dec.y.len() as f64;
            let psnr = 10.0 * (255.0 * 255.0 / mse.max(1e-9)).log10();
            assert!(
                psnr > 32.0,
                "real 1080p {codec} PSNR vs reference too low: {psnr:.2} dB"
            );
        }
    }

    // 6. Verify streaming MP4 AAC audio resample + mono downmix + explicit user title
    // preservation + --yolo runtime mode on real 1080p material.
    let real_titled_mxf = dir.join("grainy_titled_yolo.mxf");
    let yolo_out = bin_cmd(&data_dir)
        .args([
            "--yolo",
            "--mxf-container",
            &json!({
                "action": "wrap",
                "source": real_mp4.to_str().unwrap(),
                "output": real_titled_mxf.to_str().unwrap(),
                "video_codec": "copy",
                "audio_codec": "pcm24",
                "sample_rate": 44_100,
                "channels": 1,
                "title": "Grainy Film Master Copy",
                "index_mode": "vbr"
            })
            .to_string(),
        ])
        .output()
        .expect("run --yolo --mxf-container on real 1080p");
    assert!(
        yolo_out.status.success(),
        "real 1080p --yolo wrap failed: {}",
        String::from_utf8_lossy(&yolo_out.stderr)
    );
    let yolo_json: Value = serde_json::from_slice(&yolo_out.stdout).unwrap();
    assert_eq!(yolo_json["valid"], json!(true), "{yolo_json}");
    assert_eq!(yolo_json["clean_metadata"], json!(true), "{yolo_json}");
    assert_eq!(yolo_json["resource_mode"], json!("yolo"), "{yolo_json}");
    assert_eq!(yolo_json["uncapped_yolo"], json!(true), "{yolo_json}");
    assert_eq!(yolo_json["audio_track_details"][0]["sample_rate"], json!(44_100));
    assert_eq!(yolo_json["audio_track_details"][0]["channels"], json!(1));
    let insp = cli_mxf_ok(
        &data_dir,
        &json!({"action": "inspect", "source": real_titled_mxf.to_str().unwrap()}),
    );
    assert_eq!(insp["title"], json!("Grainy Film Master Copy"));
}

#[test]
fn mxf_streaming_mp4_audio_hevc_mpeg2_mkv_and_runtime_batch_modes_e2e() {
    use disc_library::media_pipeline::{ffv1, hevc, mkv, mpeg2};

    let dir = ScratchDir::new("streaming-all-inputs");
    let data_dir = dir.join("data");
    fs::create_dir_all(&data_dir).unwrap();

    // 1. Streaming MP4 HEVC (10-bit Main 10) + MP4 AC-3 audio -> MXF ProRes 422 HQ + PCM24
    let hevc_mp4 = dir.join("source_hevc10_ac3.mp4");
    {
        let w = 64usize;
        let h = 48usize;
        let frame_count = 6usize;
        let hvcc_record = hevc::build_hevc_hvcc(w, h, 10, 25, 1, 1, 1, 1).expect("hvcC record");
        let mut hevc_samples: Vec<Vec<u8>> = Vec::with_capacity(frame_count);
        for f in 0..frame_count {
            let mut y10 = vec![0u16; w * h];
            let mut u10 = vec![512u16; (w / 2) * (h / 2)];
            let mut v10 = vec![512u16; (w / 2) * (h / 2)];
            for r in 0..h {
                for c in 0..w {
                    y10[r * w + c] = (120 + ((c * 9 + r * 5 + f * 31) % 720)) as u16;
                }
            }
            for i in 0..u10.len() {
                u10[i] = (300 + ((i + f * 17) % 400)) as u16;
                v10[i] = (700 - ((i + f * 13) % 350)) as u16;
            }
            let annexb = hevc::encode_annexb_idr_yuv420p10(&y10, &u10, &v10, w, h, 25, 1, 1, 1, 1)
                .expect("encode 10-bit HEVC IDR");
            // Convert Annex-B 4-byte start-code NAL units into 4-byte length-prefixed hvcC sample
            let mut starts = Vec::new();
            let mut pos = 0usize;
            while pos + 4 <= annexb.len() {
                if annexb[pos..pos + 4] == [0, 0, 0, 1] {
                    starts.push(pos);
                    pos += 4;
                } else {
                    pos += 1;
                }
            }
            let mut hvcc_sample = Vec::new();
            for (idx, &st) in starts.iter().enumerate() {
                let nal_start = st + 4;
                let nal_end = starts.get(idx + 1).copied().unwrap_or(annexb.len());
                let nal = &annexb[nal_start..nal_end];
                hvcc_sample.extend_from_slice(&(nal.len() as u32).to_be_bytes());
                hvcc_sample.extend_from_slice(nal);
            }
            hevc_samples.push(hvcc_sample);
        }
        let mut writer = mp4::Mp4Writer::create(
            &hevc_mp4,
            w as u32,
            h as u32,
            25,
            &metadata::playback_tags(&MediaTags::default()),
            &[],
        )
        .unwrap();
        writer.set_video_codec(*b"hvc1", *b"hvcC", hvcc_record);
        let aidx = writer.add_audio(mp4::AudioTrackSpec::ac3("Main", *b"eng", 48_000, 2));
        let ac3_frames =
            ac3::split_syncframes(&ac3::generate_ac3_stream(frame_count, ac3::Ac3Role::Main)).frames;
        for (i, sample) in hevc_samples.iter().enumerate() {
            writer.write_video_sample(sample, true).unwrap();
            if let Some(af) = ac3_frames.get(i) {
                writer.set_audio_frame_samples(aidx, 1536);
                writer.write_audio_sample(aidx, af).unwrap();
            }
        }
        writer.finish().unwrap();
    }

    let hevc_mxf = dir.join("from_mp4_hevc10.mxf");
    let hevc_res = cli_mxf_ok(
        &data_dir,
        &json!({
            "action": "wrap",
            "source": hevc_mp4.to_str().unwrap(),
            "output": hevc_mxf.to_str().unwrap(),
            "video_codec": "prores_422_hq",
            "audio_codec": "pcm24",
            "batch_frames": 2,
            "title": "HEVC 10-bit Streaming Master"
        }),
    );
    assert_eq!(hevc_res["valid"], json!(true), "{hevc_res}");
    assert_eq!(hevc_res["clean_metadata"], json!(true), "{hevc_res}");
    assert_eq!(hevc_res["edit_units"], json!(6));
    assert_eq!(hevc_res["batch_frames"], json!(2));
    assert_eq!(hevc_res["audio_tracks"], json!(1));
    assert_eq!(hevc_res["audio_track_details"][0]["codec"], json!("pcm24"));
    let mut hevc_r = MxfReader::open(&hevc_mxf).unwrap();
    assert_eq!(hevc_r.metadata().title, "HEVC 10-bit Streaming Master");
    let dec_h = hevc_r.decode_video_frame(3).unwrap();
    assert_eq!((dec_h.width, dec_h.height, dec_h.bit_depth), (64, 48, 10));
    let dec_ha = hevc_r.decode_audio_track(0, 0, None).unwrap();
    assert!(!dec_ha.pcm_full_i32.is_empty());

    // 2. Streaming MPEG-2 Elementary (.m2v) + external WAV audio -> MXF
    let m2v_path = dir.join("source_stream.m2v");
    let m2v_bytes = mpeg2::generate_mpeg2_clip(&mpeg2::Mpeg2ClipSpec {
        width: 64,
        height: 48,
        aspect: mpeg2::VideoAspect::Ratio4x3,
        frame_count: 15,
        telecined: false,
        letterboxed: false,
        luma_level: 3,
    });
    fs::write(&m2v_path, &m2v_bytes).unwrap();
    let wav_path = dir.join("ext_track.wav");
    let ext_pcm = make_sine_pcm16(48_000, 2, 48_000, 520.0, 0.45);
    write_wav_file(&wav_path, 48_000, 2, &ext_pcm);

    let m2v_mxf = dir.join("from_mpeg2_es.mxf");
    let m2v_res = cli_mxf_ok(
        &data_dir,
        &json!({
            "action": "wrap",
            "source": m2v_path.to_str().unwrap(),
            "output": m2v_mxf.to_str().unwrap(),
            "video_codec": "prores_422",
            "audio_codec": "pcm24",
            "audio_sources": [{"path": wav_path.to_str().unwrap(), "track_name": "Broadcast Mix"}],
            "batch_frames": 4,
            "title": "MPEG-2 Stream Archive"
        }),
    );
    assert_eq!(m2v_res["valid"], json!(true), "{m2v_res}");
    assert_eq!(m2v_res["clean_metadata"], json!(true), "{m2v_res}");
    assert_eq!(m2v_res["edit_units"], json!(15));
    assert_eq!(m2v_res["audio_tracks"], json!(1));
    let mut m2v_r = MxfReader::open(&m2v_mxf).unwrap();
    assert_eq!(m2v_r.metadata().title, "MPEG-2 Stream Archive");
    let m2v_frame = m2v_r.decode_video_frame(12).unwrap();
    assert_eq!((m2v_frame.width, m2v_frame.height), (64, 48));
    let m2v_audio = m2v_r.decode_audio_track(0, 0, Some(6)).unwrap();
    assert!(
        m2v_audio.pcm_i16.iter().any(|&s| s.abs() > 1000),
        "streamed external WAV audio in MPEG-2 MXF must be non-silent"
    );

    // 3. Streaming Matroska (.mkv) with H.264 + embedded AC-3 AND Matroska with FFV1 -> MXF
    let mkv_h264 = dir.join("source_h264_ac3.mkv");
    {
        let w = 64usize;
        let h = 48usize;
        let frame_count = 10usize;
        let mut enc = RealH264Encoder::with_config(H264EncoderConfig::new(w, h, 25, 1200));
        let tracks = vec![
            mkv::MkvTrackSpec {
                track_number: 1,
                codec_id: "V_MPEG4/ISO/AVC".into(),
                codec_private: enc.avcc_record(),
                language: *b"und",
                name: "Video".into(),
                default_track: true,
                kind: mkv::MkvTrackKind::Video {
                    width: w as u32,
                    height: h as u32,
                    default_duration_ns: 40_000_000,
                    colour: profile::Colour::default(),
                    bits_per_channel: 8,
                },
            },
            mkv::MkvTrackSpec {
                track_number: 2,
                codec_id: "A_AC3".into(),
                codec_private: Vec::new(),
                language: *b"eng",
                name: "Embedded AC-3".into(),
                default_track: true,
                kind: mkv::MkvTrackKind::Audio {
                    sample_rate: 48_000,
                    channels: 2,
                },
            },
        ];
        let mut wtr = mkv::MkvWriter::create(&mkv_h264, "", &tracks).unwrap();
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let frames = make_gradient_yuv420p(w, h, frame_count);
        let ac3_frames =
            ac3::split_syncframes(&ac3::generate_ac3_stream(frame_count, ac3::Ac3Role::Main)).frames;
        for (i, (y, u, v)) in frames.iter().enumerate() {
            let (cf, _) = enc.encode_yuv420p(&topo, y, u, v, (i as u64) * 40_000, i % 5 == 0);
            wtr.write_block(1, (i as u64) * 40, cf.keyframe, &cf.avcc_sample)
                .unwrap();
            if let Some(af) = ac3_frames.get(i) {
                wtr.write_block(2, (i as u64) * 32, true, af).unwrap();
            }
        }
        wtr.finish(Some(400)).unwrap();
    }

    let mkv_mxf = dir.join("from_mkv_h264.mxf");
    let mkv_res = cli_mxf_ok(
        &data_dir,
        &json!({
            "action": "wrap",
            "source": mkv_h264.to_str().unwrap(),
            "output": mkv_mxf.to_str().unwrap(),
            "video_codec": "prores_422",
            "audio_codec": "pcm24",
            "batch_frames": 3
        }),
    );
    assert_eq!(mkv_res["valid"], json!(true), "{mkv_res}");
    assert_eq!(mkv_res["clean_metadata"], json!(true), "{mkv_res}");
    assert_eq!(mkv_res["edit_units"], json!(10));
    assert_eq!(mkv_res["audio_tracks"], json!(1));
    let mut mkv_r = MxfReader::open(&mkv_mxf).unwrap();
    let mkv_v = mkv_r.decode_video_frame(5).unwrap();
    assert_eq!((mkv_v.width, mkv_v.height), (64, 48));
    let mkv_a = mkv_r.decode_audio_track(0, 0, None).unwrap();
    assert!(!mkv_a.pcm_full_i32.is_empty());

    // Matroska FFV1 streaming input -> MXF
    let mkv_ffv1 = dir.join("source_ffv1.mkv");
    {
        let w = 64usize;
        let h = 48usize;
        let mut enc = ffv1::Ffv1Encoder::new(w, h);
        let tracks = vec![mkv::MkvTrackSpec {
            track_number: 1,
            codec_id: "V_FFV1".into(),
            codec_private: enc.config.configuration_record().to_vec(),
            language: *b"und",
            name: "FFV1".into(),
            default_track: true,
            kind: mkv::MkvTrackKind::Video {
                width: w as u32,
                height: h as u32,
                default_duration_ns: 40_000_000,
                colour: profile::Colour::default(),
                bits_per_channel: 8,
            },
        }];
        let mut wtr = mkv::MkvWriter::create(&mkv_ffv1, "", &tracks).unwrap();
        let frames = make_gradient_yuv420p(w, h, 8);
        for (i, (y, u, v)) in frames.iter().enumerate() {
            let payload = enc.encode_yuv420p(y, u, v);
            wtr.write_block(1, (i as u64) * 40, true, &payload).unwrap();
        }
        wtr.finish(Some(320)).unwrap();
    }
    let mkv_ffv1_mxf = dir.join("from_mkv_ffv1.mxf");
    let ffv1_res = cli_mxf_ok(
        &data_dir,
        &json!({
            "action": "wrap",
            "source": mkv_ffv1.to_str().unwrap(),
            "output": mkv_ffv1_mxf.to_str().unwrap(),
            "video_codec": "ffv1",
            "audio_tracks": 0,
            "batch_frames": 3
        }),
    );
    assert_eq!(ffv1_res["valid"], json!(true), "{ffv1_res}");
    assert_eq!(ffv1_res["edit_units"], json!(8));

    // 4. Runtime memory-mode batching (Standard with tight ceiling vs Performance vs uncapped YOLO > 64 frames!)
    let long_mp4 = dir.join("source_72frames.mp4");
    make_real_mp4(&long_mp4, 64, 48, 72);

    // Set a tight 64 KiB software ceiling in Standard mode:
    // bytes_per_frame = 64 * 48 * 2 = 6144 -> Standard budget = 64 KiB / 4 = 16 KiB -> 2 frames/batch!
    for kv in [
        "memory_budget.mode=standard",
        "memory_budget.ceiling_bytes=65536",
    ] {
        let out = bin_cmd(&data_dir).args(["--settings-set", kv]).output().unwrap();
        assert!(
            out.status.success(),
            "--settings-set {kv} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let std_mxf = dir.join("batch_standard_tight.mxf");
    let std_res = cli_mxf_ok(
        &data_dir,
        &json!({
            "action": "wrap",
            "source": long_mp4.to_str().unwrap(),
            "output": std_mxf.to_str().unwrap(),
            "video_codec": "ffv1",
            "audio_codec": "pcm24"
        }),
    );
    assert_eq!(std_res["valid"], json!(true), "{std_res}");
    assert_eq!(std_res["edit_units"], json!(72));
    assert_eq!(std_res["resource_mode"], json!("standard"));
    assert_eq!(std_res["uncapped_yolo"], json!(false));
    let std_batch = std_res["batch_frames"].as_u64().unwrap();
    assert!(
        std_batch <= 4,
        "Standard mode with 64 KiB ceiling must tightly bound batch_frames (got {std_batch})"
    );

    // Performance mode with explicit CLI flag raises batching even under the same 64 KiB ceiling
    let perf_mxf = dir.join("batch_performance.mxf");
    let perf_out = bin_cmd(&data_dir)
        .args([
            "--memory-budget-mode",
            "performance",
            "--mxf-container",
            &json!({
                "action": "wrap",
                "source": long_mp4.to_str().unwrap(),
                "output": perf_mxf.to_str().unwrap(),
                "video_codec": "ffv1",
                "audio_codec": "pcm24"
            })
            .to_string(),
        ])
        .output()
        .unwrap();
    assert!(perf_out.status.success());
    let perf_res: Value = serde_json::from_slice(&perf_out.stdout).unwrap();
    assert_eq!(perf_res["valid"], json!(true), "{perf_res}");
    assert_eq!(perf_res["resource_mode"], json!("performance"));
    assert_eq!(perf_res["uncapped_yolo"], json!(false));
    let perf_batch = perf_res["batch_frames"].as_u64().unwrap();
    assert!(
        perf_batch >= std_batch,
        "Performance batch_frames ({perf_batch}) must be >= Standard ({std_batch})"
    );

    // YOLO mode lifts ALL software caps (both the 64 KiB ceiling AND the old 64-frame cap!)
    // so all 72 frames (> 64!) batch cleanly using available host RAM!
    let yolo_mxf = dir.join("batch_yolo_uncapped.mxf");
    let yolo_out = bin_cmd(&data_dir)
        .args([
            "--yolo",
            "--mxf-container",
            &json!({
                "action": "wrap",
                "source": long_mp4.to_str().unwrap(),
                "output": yolo_mxf.to_str().unwrap(),
                "video_codec": "ffv1",
                "audio_codec": "pcm24"
            })
            .to_string(),
        ])
        .output()
        .unwrap();
    assert!(yolo_out.status.success());
    let yolo_res: Value = serde_json::from_slice(&yolo_out.stdout).unwrap();
    assert_eq!(yolo_res["valid"], json!(true), "{yolo_res}");
    assert_eq!(yolo_res["edit_units"], json!(72));
    assert_eq!(yolo_res["resource_mode"], json!("yolo"));
    assert_eq!(yolo_res["uncapped_yolo"], json!(true));
    let yolo_batch = yolo_res["batch_frames"].as_u64().unwrap();
    assert_eq!(
        yolo_batch, 72,
        "YOLO mode must lift both software memory ceiling and the old 64-frame cap (got {yolo_batch})"
    );
}

#[test]
fn e2e_mp4_pcm_alac_and_unsupported_audio_codecs_in_wrap_and_convert() {
    let dir = ScratchDir::new("mp4-audio-regression");
    let data_dir = dir.join("data");
    fs::create_dir_all(&data_dir).unwrap();

    let w = 64usize;
    let h = 48usize;
    let fps = 25u32;
    let frame_count = 10usize;
    let sr = 48_000u32;
    let ch = 2usize;
    let samples_per_frame = (sr / fps) as usize; // 1920 audio frames per 25fps video frame
    let total_audio_frames = samples_per_frame * frame_count;

    let frames = make_gradient_yuv420p(w, h, frame_count);
    let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut enc = RealH264Encoder::with_config(H264EncoderConfig::new(w, h, fps, 1200));
    let mut encoded_video = Vec::with_capacity(frame_count);
    for (i, (y, u, v)) in frames.iter().enumerate() {
        let (cf, _) = enc.encode_yuv420p(&topo, y, u, v, (i as u64) * 40_000, i % 5 == 0);
        encoded_video.push(cf);
    }
    let avcc = enc.avcc_record();

    // Generate deterministic stereo 16-bit PCM sine wave (440 Hz L, 660 Hz R)
    let pcm16: Vec<i16> = (0..total_audio_frames)
        .flat_map(|i| {
            let t = i as f64 / f64::from(sr);
            let l = ((2.0 * std::f64::consts::PI * 440.0 * t).sin() * 14_000.0).round() as i16;
            let r = ((2.0 * std::f64::consts::PI * 660.0 * t).sin() * 10_000.0).round() as i16;
            [l, r]
        })
        .collect();

    // 1. Real MP4 with H.264 video + stereo 16-bit PCM (`sowt`)
    let pcm16_mp4 = dir.join("h264_pcm16_sowt.mp4");
    {
        let mut writer = mp4::Mp4Writer::create(
            &pcm16_mp4,
            w as u32,
            h as u32,
            fps,
            &metadata::playback_tags(&MediaTags::default()),
            &[],
        )
        .unwrap();
        writer.set_video_config(avcc.clone());
        let aidx = writer.add_audio(mp4::AudioTrackSpec::pcm("PCM Stereo", *b"eng", sr, ch as u16, 16));
        for (i, cf) in encoded_video.iter().enumerate() {
            writer.write_video_sample(&cf.avcc_sample, cf.keyframe).unwrap();
            let start = i * samples_per_frame * ch;
            let end = (i + 1) * samples_per_frame * ch;
            let mut raw = Vec::with_capacity((end - start) * 2);
            for &s in &pcm16[start..end] {
                raw.extend_from_slice(&s.to_le_bytes());
            }
            writer.set_audio_frame_samples(aidx, samples_per_frame as u32);
            writer.write_audio_sample(aidx, &raw).unwrap();
        }
        writer.finish().unwrap();
    }

    // 1a. Wrap with video copy + pcm24 audio (exact P1 repro path!)
    let mxf_pcm24 = dir.join("from_sowt_copy_pcm24.mxf");
    let res_pcm24 = cli_mxf_ok(
        &data_dir,
        &json!({
            "action": "wrap",
            "source": pcm16_mp4.to_str().unwrap(),
            "output": mxf_pcm24.to_str().unwrap(),
            "video_codec": "copy",
            "audio_codec": "pcm24"
        }),
    );
    assert_eq!(res_pcm24["valid"], json!(true), "{res_pcm24}");
    assert_eq!(res_pcm24["clean_metadata"], json!(true), "{res_pcm24}");
    assert_eq!(
        res_pcm24["audio_tracks"],
        json!(1),
        "MP4 16-bit PCM audio track must never be silently dropped: {res_pcm24}"
    );
    assert_eq!(res_pcm24["audio_track_details"][0]["codec"], json!("pcm24"));
    let mut r_pcm24 = MxfReader::open(&mxf_pcm24).unwrap();
    let dec_pcm24 = r_pcm24.decode_audio_track(0, 0, None).unwrap();
    assert_eq!(dec_pcm24.pcm_i16.len(), pcm16.len());
    assert_eq!(&dec_pcm24.pcm_i16[..128], &pcm16[..128]);

    // 1b. Wrap with video copy + audio copy (must map sowt -> pcm16le losslessly)
    let mxf_copy = dir.join("from_sowt_copy_copy.mxf");
    let res_copy = cli_mxf_ok(
        &data_dir,
        &json!({
            "action": "wrap",
            "source": pcm16_mp4.to_str().unwrap(),
            "output": mxf_copy.to_str().unwrap(),
            "video_codec": "copy",
            "audio_codec": "copy"
        }),
    );
    assert_eq!(res_copy["valid"], json!(true), "{res_copy}");
    assert_eq!(res_copy["audio_tracks"], json!(1), "{res_copy}");
    assert_eq!(res_copy["audio_track_details"][0]["codec"], json!("pcm16"));
    let mut r_copy = MxfReader::open(&mxf_copy).unwrap();
    let dec_copy = r_copy.decode_audio_track(0, 0, None).unwrap();
    assert_eq!(dec_copy.pcm_i16, pcm16);

    // 1c. Wrap with transcode video (ProRes 422) + pcm24 audio
    let mxf_prores = dir.join("from_sowt_prores_pcm24.mxf");
    let res_prores = cli_mxf_ok(
        &data_dir,
        &json!({
            "action": "wrap",
            "source": pcm16_mp4.to_str().unwrap(),
            "output": mxf_prores.to_str().unwrap(),
            "video_codec": "prores_422",
            "audio_codec": "pcm24"
        }),
    );
    assert_eq!(res_prores["valid"], json!(true), "{res_prores}");
    assert_eq!(res_prores["audio_tracks"], json!(1), "{res_prores}");
    let mut r_prores = MxfReader::open(&mxf_prores).unwrap();
    let dec_prores = r_prores.decode_audio_track(0, 0, None).unwrap();
    assert_eq!(&dec_prores.pcm_i16[..128], &pcm16[..128]);

    // 1d. --convert MP4 (sowt PCM) -> MXF
    let conv_sowt_mxf = dir.join("convert_from_sowt.mxf");
    let out_conv_sowt = bin_cmd(&data_dir)
        .args([
            "--convert",
            pcm16_mp4.to_str().unwrap(),
            conv_sowt_mxf.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out_conv_sowt.status.success(),
        "--convert sowt MP4->MXF failed: {}",
        String::from_utf8_lossy(&out_conv_sowt.stderr)
    );
    let mut r_conv_sowt = MxfReader::open(&conv_sowt_mxf).unwrap();
    assert!(r_conv_sowt.validate_streaming().is_valid());
    assert_eq!(r_conv_sowt.metadata().audio_tracks.len(), 1);
    assert_eq!(r_conv_sowt.metadata().audio_tracks[0].codec, MxfAudioCodec::Pcm16Le);
    let dec_conv_sowt = r_conv_sowt.decode_audio_track(0, 0, None).unwrap();
    assert_eq!(dec_conv_sowt.pcm_i16, pcm16);

    // 2. Real MP4 with H.264 video + stereo 24-bit BE PCM (`in24`)
    let pcm24_mp4 = dir.join("h264_pcm24_in24.mp4");
    let pcm24_i32: Vec<i32> = (0..total_audio_frames)
        .flat_map(|i| {
            let t = i as f64 / f64::from(sr);
            let l = ((2.0 * std::f64::consts::PI * 330.0 * t).sin() * 4_500_000.0).round() as i32;
            let r = ((2.0 * std::f64::consts::PI * 550.0 * t).sin() * 3_200_000.0).round() as i32;
            [l, r]
        })
        .collect();
    {
        let mut writer = mp4::Mp4Writer::create(
            &pcm24_mp4,
            w as u32,
            h as u32,
            fps,
            &metadata::playback_tags(&MediaTags::default()),
            &[],
        )
        .unwrap();
        writer.set_video_config(avcc.clone());
        let aidx = writer.add_audio(mp4::AudioTrackSpec::pcm("PCM 24-bit", *b"eng", sr, ch as u16, 24));
        for (i, cf) in encoded_video.iter().enumerate() {
            writer.write_video_sample(&cf.avcc_sample, cf.keyframe).unwrap();
            let start = i * samples_per_frame * ch;
            let end = (i + 1) * samples_per_frame * ch;
            let mut raw = Vec::with_capacity((end - start) * 3);
            for &s in &pcm24_i32[start..end] {
                let b = s.to_be_bytes();
                raw.extend_from_slice(&b[1..4]);
            }
            writer.set_audio_frame_samples(aidx, samples_per_frame as u32);
            writer.write_audio_sample(aidx, &raw).unwrap();
        }
        writer.finish().unwrap();
    }
    let mxf_in24 = dir.join("from_in24_copy.mxf");
    let res_in24 = cli_mxf_ok(
        &data_dir,
        &json!({
            "action": "wrap",
            "source": pcm24_mp4.to_str().unwrap(),
            "output": mxf_in24.to_str().unwrap(),
            "video_codec": "copy",
            "audio_codec": "copy"
        }),
    );
    assert_eq!(res_in24["valid"], json!(true), "{res_in24}");
    assert_eq!(res_in24["audio_tracks"], json!(1), "{res_in24}");
    assert_eq!(res_in24["audio_track_details"][0]["codec"], json!("pcm24be"));
    let mut r_in24 = MxfReader::open(&mxf_in24).unwrap();
    let dec_in24 = r_in24.decode_audio_track(0, 0, None).unwrap();
    assert_eq!(dec_in24.pcm_i32, pcm24_i32);

    // 3. Real MP4 with H.264 video + compressed ALAC audio:
    // Both --mxf-container wrap AND --convert MUST decode ALAC into real PCM,
    // never dropping the track and never labeling compressed ALAC bytes as PCM16Le!
    let alac_mp4 = dir.join("h264_alac.mp4");
    let alac_f32: Vec<f32> = pcm16.iter().map(|&s| f32::from(s) / 32768.0).collect();
    {
        let pcm_track = disc_library::audio_codecs::PcmTrack::new(sr, ch, alac_f32.clone());
        let (cookie, packets) =
            disc_library::audio_codecs::alac::encode_alac_packets(&pcm_track).unwrap();
        let mut writer = mp4::Mp4Writer::create(
            &alac_mp4,
            w as u32,
            h as u32,
            fps,
            &metadata::playback_tags(&MediaTags::default()),
            &[],
        )
        .unwrap();
        writer.set_video_config(avcc.clone());
        let aidx = writer.add_audio(mp4::AudioTrackSpec::alac(
            "ALAC Master",
            *b"eng",
            sr,
            ch as u16,
            cookie,
        ));
        for cf in &encoded_video {
            writer.write_video_sample(&cf.avcc_sample, cf.keyframe).unwrap();
        }
        for (pkt, dur) in &packets {
            writer
                .write_audio_sample_with_duration(aidx, pkt, *dur)
                .unwrap();
        }
        writer.finish().unwrap();
    }

    let mxf_alac_wrap = dir.join("from_alac_wrap.mxf");
    let res_alac_wrap = cli_mxf_ok(
        &data_dir,
        &json!({
            "action": "wrap",
            "source": alac_mp4.to_str().unwrap(),
            "output": mxf_alac_wrap.to_str().unwrap(),
            "video_codec": "copy",
            "audio_codec": "copy"
        }),
    );
    assert_eq!(res_alac_wrap["valid"], json!(true), "{res_alac_wrap}");
    assert_eq!(res_alac_wrap["audio_tracks"], json!(1), "{res_alac_wrap}");
    assert_eq!(res_alac_wrap["audio_track_details"][0]["codec"], json!("pcm24"));
    let mut r_alac_wrap = MxfReader::open(&mxf_alac_wrap).unwrap();
    let dec_alac_wrap = r_alac_wrap.decode_audio_track(0, 0, None).unwrap();
    assert_eq!(dec_alac_wrap.pcm_i16.len(), pcm16.len());
    for (a, b) in dec_alac_wrap.pcm_i16.iter().zip(&pcm16).take(1024) {
        assert!(
            (i32::from(*a) - i32::from(*b)).abs() <= 2,
            "ALAC wrap must decode lossless PCM, got {a} vs {b}"
        );
    }

    let mxf_alac_conv = dir.join("from_alac_convert.mxf");
    let out_alac_conv = bin_cmd(&data_dir)
        .args([
            "--convert",
            alac_mp4.to_str().unwrap(),
            mxf_alac_conv.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out_alac_conv.status.success(),
        "--convert ALAC MP4->MXF failed: {}",
        String::from_utf8_lossy(&out_alac_conv.stderr)
    );
    let mut r_alac_conv = MxfReader::open(&mxf_alac_conv).unwrap();
    assert!(r_alac_conv.validate_streaming().is_valid());
    assert_eq!(r_alac_conv.metadata().audio_tracks.len(), 1);
    assert_eq!(
        r_alac_conv.metadata().audio_tracks[0].codec,
        MxfAudioCodec::Pcm24Le,
        "--convert must decode ALAC to real PCM24Le, never raw bytes labeled as PCM16Le"
    );
    let dec_alac_conv = r_alac_conv.decode_audio_track(0, 0, None).unwrap();
    assert_eq!(dec_alac_conv.pcm_i16.len(), pcm16.len());
    for (a, b) in dec_alac_conv.pcm_i16.iter().zip(&pcm16).take(1024) {
        assert!(
            (i32::from(*a) - i32::from(*b)).abs() <= 2,
            "--convert ALAC must decode lossless PCM, got {a} vs {b}"
        );
    }

    // 4. Unsupported MP4 audio codec (`Opus`): must FAIL cleanly in BOTH wrap and --convert
    // without dropping the track or writing compressed bytes labeled as PCM, while keeping
    // failures scoped so subsequent valid operations still succeed!
    let unsupported_mp4 = dir.join("h264_opus_unsupported.mp4");
    {
        let mut raw_mp4 = fs::read(&pcm16_mp4).unwrap();
        let pos = raw_mp4
            .windows(4)
            .position(|w| w == b"sowt")
            .expect("find sowt stsd entry");
        raw_mp4[pos..pos + 4].copy_from_slice(b"Opus");
        fs::write(&unsupported_mp4, &raw_mp4).unwrap();
    }

    for (label, req_vcodec, req_acodec) in [
        ("wrap-copy-pcm24", "copy", "pcm24"),
        ("wrap-copy-copy", "copy", "copy"),
        ("wrap-prores-pcm24", "prores_422", "pcm24"),
    ] {
        let bad_out = dir.join(format!("should_not_exist_{label}.mxf"));
        let err = cli_mxf_err(
            &data_dir,
            &json!({
                "action": "wrap",
                "source": unsupported_mp4.to_str().unwrap(),
                "output": bad_out.to_str().unwrap(),
                "video_codec": req_vcodec,
                "audio_codec": req_acodec
            }),
        );
        assert!(
            err.contains("Opus") && err.contains("Unsupported MP4 audio codec"),
            "{label} must report unsupported Opus codec cleanly, got: {err}"
        );
        assert!(
            !bad_out.exists(),
            "{label} must not leave a partial/corrupt MXF output behind"
        );
    }

    let bad_conv_out = dir.join("should_not_exist_convert.mxf");
    let out_bad_conv = bin_cmd(&data_dir)
        .args([
            "--convert",
            unsupported_mp4.to_str().unwrap(),
            bad_conv_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        !out_bad_conv.status.success(),
        "--convert must fail cleanly on unsupported MP4 audio codec"
    );
    let conv_err = String::from_utf8_lossy(&out_bad_conv.stderr);
    assert!(
        conv_err.contains("Opus") && conv_err.contains("Unsupported MP4 audio codec"),
        "--convert must report unsupported Opus codec cleanly, got: {conv_err}"
    );
    assert!(
        !bad_conv_out.exists(),
        "--convert must not leave a corrupt MXF labeled as PCM behind"
    );

    // Explicit audio_tracks=0 on the unsupported-audio MP4 strips audio as requested.
    let strip_out = dir.join("explicit_strip_audio.mxf");
    let res_strip = cli_mxf_ok(
        &data_dir,
        &json!({
            "action": "wrap",
            "source": unsupported_mp4.to_str().unwrap(),
            "output": strip_out.to_str().unwrap(),
            "video_codec": "copy",
            "audio_tracks": 0
        }),
    );
    assert_eq!(res_strip["valid"], json!(true), "{res_strip}");
    assert_eq!(res_strip["audio_tracks"], json!(0), "{res_strip}");

    // Scoped-failure isolation: immediately wrapping a valid PCM MP4 still succeeds!
    let recovery_mxf = dir.join("after_scoped_failure.mxf");
    let res_recovery = cli_mxf_ok(
        &data_dir,
        &json!({
            "action": "wrap",
            "source": pcm16_mp4.to_str().unwrap(),
            "output": recovery_mxf.to_str().unwrap(),
            "video_codec": "copy",
            "audio_codec": "pcm24"
        }),
    );
    assert_eq!(res_recovery["valid"], json!(true), "{res_recovery}");
    assert_eq!(res_recovery["audio_tracks"], json!(1), "{res_recovery}");
}

#[test]
fn e2e_yolo_unknown_length_stream_has_no_artificial_batch_limit_and_stays_configurable() {
    use disc_library::media_pipeline::{ffv1, mkv, mpeg2};

    let dir = ScratchDir::new("yolo-unknown-len");
    let data_dir = dir.join("data");
    fs::create_dir_all(&data_dir).unwrap();

    // Real MPEG-2 elementary stream (.m2v -> total_frames = None)
    let m2v_path = dir.join("unknown_len.m2v");
    let m2v_bytes = mpeg2::generate_mpeg2_clip(&mpeg2::Mpeg2ClipSpec {
        width: 64,
        height: 48,
        aspect: mpeg2::VideoAspect::Ratio4x3,
        frame_count: 12,
        telecined: false,
        letterboxed: false,
        luma_level: 3,
    });
    fs::write(&m2v_path, &m2v_bytes).unwrap();

    // Real Matroska FFV1 stream (.mkv -> total_frames = None)
    let mkv_path = dir.join("unknown_len.mkv");
    {
        let w = 64usize;
        let h = 48usize;
        let mut enc = ffv1::Ffv1Encoder::new(w, h);
        let tracks = vec![mkv::MkvTrackSpec {
            track_number: 1,
            codec_id: "V_FFV1".into(),
            codec_private: enc.config.configuration_record().to_vec(),
            language: *b"und",
            name: "FFV1".into(),
            default_track: true,
            kind: mkv::MkvTrackKind::Video {
                width: w as u32,
                height: h as u32,
                default_duration_ns: 40_000_000,
                colour: profile::Colour::default(),
                bits_per_channel: 8,
            },
        }];
        let mut wtr = mkv::MkvWriter::create(&mkv_path, "", &tracks).unwrap();
        let frames = make_gradient_yuv420p(w, h, 10);
        for (i, (y, u, v)) in frames.iter().enumerate() {
            let payload = enc.encode_yuv420p(y, u, v);
            wtr.write_block(1, (i as u64) * 40, true, &payload).unwrap();
        }
        wtr.finish(Some(400)).unwrap();
    }

    for (label, src_path, expected_frames) in [
        ("m2v", &m2v_path, 12u64),
        ("mkv", &mkv_path, 10u64),
    ] {
        // 1. YOLO with automatic batching: uncapped (no workers*64 software cap)
        let yolo_auto_mxf = dir.join(format!("yolo_auto_{label}.mxf"));
        let out_auto = bin_cmd(&data_dir)
            .args([
                "--yolo",
                "--mxf-container",
                &json!({
                    "action": "wrap",
                    "source": src_path.to_str().unwrap(),
                    "output": yolo_auto_mxf.to_str().unwrap(),
                    "video_codec": "ffv1",
                    "audio_tracks": 0,
                    "workers": 2
                })
                .to_string(),
            ])
            .output()
            .unwrap();
        assert!(
            out_auto.status.success(),
            "YOLO auto wrap for {label} failed: {}",
            String::from_utf8_lossy(&out_auto.stderr)
        );
        let res_auto: Value = serde_json::from_slice(&out_auto.stdout).unwrap();
        assert_eq!(res_auto["valid"], json!(true), "{res_auto}");
        assert_eq!(res_auto["edit_units"], json!(expected_frames), "{res_auto}");
        assert_eq!(res_auto["resource_mode"], json!("yolo"), "{res_auto}");
        assert_eq!(res_auto["uncapped_yolo"], json!(true), "{res_auto}");
        let bf = res_auto["batch_frames"].as_u64().unwrap();
        assert!(
            bf > 2 * 64,
            "YOLO {label} auto batch_frames ({bf}) must not hit an artificial workers*64 cap"
        );

        // 2. YOLO with explicit runtime-configured batch_frames override
        let yolo_cfg_mxf = dir.join(format!("yolo_cfg_{label}.mxf"));
        let out_cfg = bin_cmd(&data_dir)
            .args([
                "--yolo",
                "--mxf-container",
                &json!({
                    "action": "wrap",
                    "source": src_path.to_str().unwrap(),
                    "output": yolo_cfg_mxf.to_str().unwrap(),
                    "video_codec": "ffv1",
                    "audio_tracks": 0,
                    "batch_frames": 3,
                    "workers": 2
                })
                .to_string(),
            ])
            .output()
            .unwrap();
        assert!(
            out_cfg.status.success(),
            "YOLO configured batch wrap for {label} failed: {}",
            String::from_utf8_lossy(&out_cfg.stderr)
        );
        let res_cfg: Value = serde_json::from_slice(&out_cfg.stdout).unwrap();
        assert_eq!(res_cfg["valid"], json!(true), "{res_cfg}");
        assert_eq!(res_cfg["edit_units"], json!(expected_frames), "{res_cfg}");
        assert_eq!(res_cfg["resource_mode"], json!("yolo"), "{res_cfg}");
        assert_eq!(res_cfg["uncapped_yolo"], json!(true), "{res_cfg}");
        assert_eq!(
            res_cfg["batch_frames"],
            json!(3),
            "Explicit batch_frames must remain runtime-configurable in YOLO"
        );
    }
}
