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

    // 4 simultaneous distinct audio tracks (24-bit BWF PCM + 16-bit AES3 PCM BE + AC-3 + AAC-LC)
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
    ];

    // Test every integrated in-house video codec!
    let codecs = [
        (MxfVideoCodec::H264, MxfColorSpace::Bt709, IndexMode::Vbr, 4u32),
        (MxfVideoCodec::AvcIntra, MxfColorSpace::Bt709, IndexMode::Vbr, 0u32),
        (MxfVideoCodec::ProRes422, MxfColorSpace::PqBt2020, IndexMode::Vbr, 4u32),
        (MxfVideoCodec::ProRes422Hq, MxfColorSpace::HlgBt2020, IndexMode::Vbr, 0u32),
        (MxfVideoCodec::Ffv1, MxfColorSpace::Bt709, IndexMode::Vbr, 0u32),
        (MxfVideoCodec::Mpeg2, MxfColorSpace::Bt601, IndexMode::Vbr, 0u32),
        (MxfVideoCodec::UncompressedYuv422, MxfColorSpace::Bt709, IndexMode::Cbr, 0u32),
    ];

    for (vcodec, colour, idx_mode, body_interval) in codecs {
        let path = dir.join(format!("codec_{}.mxf", vcodec.key()));
        let tracks_for_file = if vcodec == MxfVideoCodec::UncompressedYuv422 {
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

        // Verify source::detect, source::probe, and profile::profile
        assert_eq!(source::detect(&path).unwrap(), source::SourceKind::Mxf);
        let probed = source::probe(&path).unwrap();
        assert_eq!(probed.size, (w as u32, h as u32));
        let prof = profile::profile(&path).unwrap();
        assert_eq!(prof.width, w as u32);
        assert_eq!(prof.height, h as u32);
        assert_eq!(prof.audio_tracks, tracks_for_file.len() as u64);
        if matches!(colour, MxfColorSpace::PqBt2020 | MxfColorSpace::HlgBt2020) {
            assert!(prof.colour.hdr(), "HDR colour must survive MXF round-trip for {:?}", colour);
        }

        // Verify clean metadata & SMPTE ST 377-1 / ST 378 validation
        let raw = fs::read(&path).unwrap();
        metadata::verify_clean_metadata(&raw).unwrap();
        let mut reader = MxfReader::open(&path).unwrap();
        let report = reader.validate(Some(&raw));
        assert!(report.is_valid(), "{} validation findings: {:?}", vcodec.key(), report.findings);
        assert!(report.has_header_partition && report.has_footer_partition && report.has_rip && report.has_index_table);

        // Seek into middle frame (frame 6) via timecode (10:00:00:06) and decode!
        let seek = reader
            .seek_timecode(SmpteTimecode::parse("10:00:00:06").unwrap())
            .unwrap();
        assert_eq!(seek.resolved_edit_unit, 6);
        assert!(seek.via_index_table);
        let decoded = reader.decode_video_frame(6).unwrap();
        assert_eq!(decoded.width, w);
        assert_eq!(decoded.height, h);
        assert_eq!(decoded.timecode.format(), "10:00:00:06");

        // FFV1 and Uncompressed must be bit-exact on Y plane!
        if matches!(vcodec, MxfVideoCodec::Ffv1 | MxfVideoCodec::UncompressedYuv422) {
            assert_eq!(decoded.y, frames[6].0, "{} Y plane must be bit-exact", vcodec.key());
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

    // 3. CLI --mxf-container wrap (uses studio.json defaults: prores_422, pcm24, kag_size 4096, tc 02:30:00:00!)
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
    assert_eq!(wrap_res["audio_tracks"], json!(2)); // MP4 AC-3 decoded->PCM24 + Commentary PCM16
    assert_eq!(wrap_res["start_timecode"], json!("02:30:00:00"));
    assert_eq!(wrap_res["video_codec"], json!("prores_422"));
    assert!(wrap_res["partition_count"].as_u64().unwrap() >= 3); // Header + Body + Footer

    // 4. CLI --mxf-container inspect & validate
    let inspect_res = cli_mxf_ok(
        &data_dir,
        &json!({"action": "inspect", "source": wrapped_mxf.to_str().unwrap()}),
    );
    assert_eq!(inspect_res["is_op1a"], json!(true));
    assert_eq!(inspect_res["audio_tracks"].as_array().unwrap().len(), 2);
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
    assert_eq!(unwrap_res["audio_outputs"].as_array().unwrap().len(), 2);
    assert!(audio_dir.join("track_01.wav").is_file());
    assert!(audio_dir.join("track_02.wav").is_file());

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
