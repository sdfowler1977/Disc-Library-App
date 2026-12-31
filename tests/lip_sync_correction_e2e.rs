//! Exercise the shipped command and paired server using playable movies with
//! recorded speech. Reopen the result and measure its residual alignment.
#[path = "support/lip_sync_media.rs"]
mod fixture;
#[path = "support/movie_rpc.rs"]
mod rpc;
use disc_library::media_pipeline::{h264::BaselineH264Decoder, mp4};
use serde_json::{json, Value};
use std::{
    fs::{self, File},
    path::{Path, PathBuf},
    process::{Command, Output},
    time::{SystemTime, UNIX_EPOCH},
};

const NAME: &str = "lip_sync_correction";
struct Workspace(PathBuf);
impl Workspace {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "speech-timing-{name}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
    fn command(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        cmd.env("DISC_LIBRARY_DATA", &self.0)
            .arg("--lip-sync-correction");
        cmd
    }
    fn run(&self, request: Value) -> Value {
        parse(self.command().arg(request.to_string()).output().unwrap())
    }
    fn fail(&self, request: Value) {
        let out = self.command().arg(request.to_string()).output().unwrap();
        assert_eq!(out.status.code(), Some(1), "{request} {out:?}");
        assert!(!out.stderr.is_empty());
    }
}
impl Drop for Workspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn parse(out: Output) -> Value {
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap()
}

fn verify_movie(input: &Path, output: &Path) {
    let before = mp4::read_tracks(input).unwrap();
    let after = mp4::read_tracks(output).unwrap();
    assert_eq!(before.len(), 4);
    assert_eq!(after.len(), before.len());
    assert_eq!(
        mp4::read_chapters(input).unwrap(),
        mp4::read_chapters(output).unwrap()
    );
    assert_eq!(
        mp4::read_mp4_title(output).unwrap().as_deref(),
        Some("Dialogue")
    );
    let mut a = File::open(input).unwrap();
    let mut b = File::open(output).unwrap();
    for (i, (left, right)) in before.iter().zip(&after).enumerate() {
        assert_eq!(left.codec, right.codec);
        assert_eq!(left.language, right.language);
        assert_eq!(left.name, right.name);
        assert_eq!(left.enabled, right.enabled);
        assert_eq!(left.duration_ticks, right.duration_ticks);
        assert_eq!(left.timescale, right.timescale);
        assert_eq!(left.composition_offsets, right.composition_offsets);
        assert_eq!(left.sample_durations, right.sample_durations);
        assert_eq!(left.channels, right.channels);
        assert_eq!(left.sample_rate, right.sample_rate);
        assert_eq!((left.width, left.height), (right.width, right.height));
        if i == 1 {
            continue;
        }
        for index in 0..left.sizes.len() {
            assert_eq!(
                mp4::read_sample(&mut a, left, index).unwrap(),
                mp4::read_sample(&mut b, right, index).unwrap()
            );
        }
    }
    let mut decoder = BaselineH264Decoder::from_avcc(&after[0].avcc_record).unwrap();
    for index in 0..after[0].sizes.len() {
        let raw = mp4::read_sample(&mut b, &after[0], index).unwrap();
        let image = decoder.decode_avcc_sample(&raw).unwrap();
        assert_eq!((image.width, image.height), (96, 80));
    }
    let pcm = after[1].read_pcm_samples_f64(&mut b).unwrap();
    assert!(pcm.iter().any(|&v| v.abs() > 0.01));
    assert!(pcm.chunks_exact(2).all(|f| (f[0] + f[1]).abs() < 0.000001));
}

#[test]
fn cli_drift_correction_reduces_measured_lag_and_retains_playback() {
    let data = Workspace::new("drift");
    let source = data.0.join("speech.mov");
    let output = data.0.join("aligned.mov");
    fixture::movie(&source, 110, 18000, 12);
    let report = data.run(
        json!({"source":source,"output":output,"window_ms":2200,"max_offset_ms":500,"workers":3}),
    );
    eprintln!("drift {report}");
    assert_eq!(report["workers"], 3);
    assert_eq!(report["frames"], 300);
    assert!((report["offset_ms"].as_f64().unwrap() - 110.).abs() < 35.);
    assert!((report["drift_ppm"].as_f64().unwrap() - 18000.).abs() < 4000.);
    verify_movie(&source, &output);
    let residual =
        data.run(json!({"source":output,"mode":"analyze","window_ms":2200,"max_offset_ms":500}));
    eprintln!("residual {residual}");
    assert!(residual["constant_ms"].as_f64().unwrap().abs() < 25.);
    assert!(residual["drift_ppm"].as_f64().unwrap().abs() < 4000.);
    assert!(residual.get("output").is_none());
    if std::thread::available_parallelism().unwrap().get() > 1 {
        assert!(residual["workers"].as_u64().unwrap() > 1);
    }
}

#[test]
fn cli_manual_signed_samples_defaults_and_failed_replacement() {
    let data = Workspace::new("manual");
    let source = data.0.join("speech.mov");
    let output = data.0.join("corrected.mov");
    fixture::movie(&source, -120, 0, 4);
    fs::write(&output, b"existing file").unwrap();
    for invalid in [
        json!({"source":source,"output":output}),
        json!({"source":source,"output":output,"overwrite":true,"sensitivity":1.1}),
        json!({"source":source,"output":output,"overwrite":true,"offset_mode":"manual","offset_ms":100000}),
        json!({"source":source,"output":output,"overwrite":true,"mouth_width":0.95,"mouth_x":0.6}),
        json!({"source":source,"output":output,"overwrite":true,"step_ms":0}),
        json!({"source":source,"output":output,"overwrite":true,"speech_low_hz":10000}),
        json!({"source":source,"output":output,"overwrite":true,"audio_track":2}),
        json!({"source":source,"output":output,"overwrite":true,"drift_ppn":42}),
        json!({"source":source,"output":source,"overwrite":true}),
    ] {
        data.fail(invalid);
        assert_eq!(fs::read(&output).unwrap(), b"existing file");
    }
    let measured = data.run(json!({"source":source,"mode":"analyze","output":output,"workers":1}));
    assert_eq!(fs::read(&output).unwrap(), b"existing file");
    assert!(
        (measured["constant_ms"].as_f64().unwrap() + 120.).abs() < 30.,
        "{measured}"
    );
    let result = parse(
        data.command()
            .args([
                "--source",
                source.to_str().unwrap(),
                "--output",
                output.to_str().unwrap(),
                "--mode",
                "constant",
                "--offset-mode",
                "manual",
                "--offset-ms",
                "-115",
                "--target-ms",
                "5",
                "--workers",
                "1",
                "--overwrite",
                "true",
                "--mouth-mode",
                "region",
                "--mouth-x",
                "0.25",
                "--mouth-y",
                "0.45",
                "--mouth-width",
                "0.5",
                "--mouth-height",
                "0.45",
            ])
            .output()
            .unwrap(),
    );
    assert_eq!(result["applied_offset_ms"], -120.);
    assert_eq!(result["applied_drift_ppm"], 0.);
    let mut f = File::open(&source).unwrap();
    let original = mp4::read_tracks(&source).unwrap()[1]
        .read_pcm_samples_f64(&mut f)
        .unwrap();
    let mut f = File::open(&output).unwrap();
    let changed = mp4::read_tracks(&output).unwrap()[1]
        .read_pcm_samples_f64(&mut f)
        .unwrap();
    let skip = 2 * 16000 * 120 / 1000;
    assert!(changed[..skip].iter().all(|v| *v == 0.));
    assert_eq!(changed[skip..], original[..original.len() - skip]);
    assert!(fs::read_dir(&data.0)
        .unwrap()
        .flatten()
        .all(|e| !e.file_name().to_string_lossy().contains(".tmp-")));
}

#[test]
fn served_rpc_missing_movie_is_local_then_automatic_correction_succeeds() {
    let data = Workspace::new("rpc");
    let source = data.0.join("speech.mov");
    let output = data.0.join("result.mov");
    fixture::movie(&source, 200, 0, 5);
    rpc::enable_mcp_settings(&data.0);
    let (_server, port, key) = rpc::start_serve(&data.0);
    let catalog = rpc::rpc_call(port, &key, "tools/list", json!({}));
    let tool = catalog["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == NAME)
        .unwrap();
    let schema = &tool["inputSchema"];
    assert_eq!(schema["additionalProperties"], false);
    let defaults: Value =
        serde_json::from_str(disc_library::settings_registry::LIP_SYNC_DEFAULTS).unwrap();
    for name in defaults.as_object().unwrap().keys() {
        assert!(schema["properties"].get(name).is_some(), "{name}");
    }
    fs::write(&output, b"existing").unwrap();
    let missing = json!({"source":data.0.join("missing.mp4"),"output":output,"overwrite":true});
    let err = rpc::rpc_call(
        port,
        &key,
        "tools/call",
        json!({"name":NAME,"arguments":{"input":missing.to_string()}}),
    );
    assert_eq!(err["isError"], true, "{err}");
    assert!(err.to_string().contains("missing.mp4"));
    assert_eq!(fs::read(&output).unwrap(), b"existing");
    let budget = rpc::tool_call(port, &key, "memory_budget", json!({"action":"status"}));
    assert!(budget.is_object());
    let request =
        json!({"source":source,"output":output,"mode":"constant","overwrite":true,"workers":37});
    let report = rpc::tool_call(port, &key, NAME, request);
    assert_eq!(report["workers"], 37);
    assert!(
        (report["applied_offset_ms"].as_f64().unwrap() - 200.).abs() < 30.,
        "{report}"
    );
    verify_movie(&source, &output);
    let checked = rpc::tool_call(
        port,
        &key,
        NAME,
        json!({"input":{"source":output,"mode":"analyze"}}),
    );
    assert!(
        checked["constant_ms"].as_f64().unwrap().abs() < 25.,
        "{checked}"
    );
}

#[test]
fn lossless_audio_edits_and_variable_picture_times_are_applied_once() {
    use disc_library::audio_codecs::alac::{AlacStreamDecoder, AlacStreamEncoder};
    use disc_library::media_pipeline::{
        mp4::{AudioTrackSpec, Mp4Brand, Mp4Writer},
        types::MediaTags,
    };
    let data = Workspace::new("edits");
    let source = data.0.join("edits.mov");
    let output = data.0.join("aligned.mov");
    let mut writer = Mp4Writer::create(&source, 32, 24, 25, &MediaTags::default(), &[]).unwrap();
    writer.set_brand(Mp4Brand::QuickTime);
    writer.set_picture_rate(1000, 40).unwrap();
    writer.set_video_codec(*b"b64a", *b"    ", Vec::new());
    writer.set_video_sample_depth(64);
    writer.set_color_info(1, 1, 1, true);
    let mut encoder = AlacStreamEncoder::new(16000, 1).unwrap();
    let id = writer.add_audio(AudioTrackSpec::alac(
        "Voice",
        *b"eng",
        16000,
        1,
        encoder.magic_cookie(),
    ));
    writer.set_audio_lead_ms(id, 100);
    writer.set_audio_media_start(id, 800).unwrap();
    let mut audio: Vec<_> = (0..15200).map(|i| ((i % 100) - 50) as f32 / 128.).collect();
    audio[..800].fill(0.5);
    let mut packets = encoder.push_f32(&audio).unwrap();
    packets.extend(encoder.finish().unwrap());
    for (bytes, frames) in packets {
        writer
            .write_audio_sample_with_duration(id, &bytes, frames)
            .unwrap();
    }
    for _ in 0..20 {
        writer
            .write_video_sample(&vec![128; 32 * 24 * 8], true)
            .unwrap();
    }
    writer.set_video_durations(&[30, 70].repeat(10)).unwrap();
    writer.finish().unwrap();
    fs::write(&output, b"saved").unwrap();
    data.fail(json!({"source":source,"output":output,"overwrite":true}));
    assert_eq!(fs::read(&output).unwrap(), b"saved");
    let report=data.run(json!({"source":source,"output":output,"overwrite":true,"offset_mode":"manual","offset_ms":100,"mode":"constant"}));
    assert!(report["confidence"].is_null());
    assert!(report["analysis_note"]
        .as_str()
        .unwrap()
        .contains("Insufficient"));
    assert_eq!(report["audio_codec"], "alac");
    assert_eq!(report["audio_frames"], 16000);
    let before = mp4::read_tracks(&source).unwrap();
    let after = mp4::read_tracks(&output).unwrap();
    assert_eq!(before[0].sample_durations, after[0].sample_durations);
    assert_ne!(after[0].sample_durations[0], after[0].sample_durations[1]);
    assert_eq!(before[0].color_nclx, after[0].color_nclx);
    assert_eq!(after[1].media_start, 0);
    assert_eq!(after[1].edit_delay_ticks, 0);
    let mut file = File::open(&output).unwrap();
    let decoder = AlacStreamDecoder::new(&after[1].alac_cookie).unwrap();
    let mut samples = Vec::new();
    for i in 0..after[1].sizes.len() {
        let packet = mp4::read_sample(&mut file, &after[1], i).unwrap();
        decoder.decode_packet(&packet, &mut samples).unwrap();
    }
    assert_eq!(samples.len(), 16000);
    assert!(samples[..14400]
        .iter()
        .zip(&audio[800..])
        .all(|(a, b)| (a - b).abs() < 0.000001));
    assert!(samples[14400..].iter().all(|&x| x == 0.));

    // A file claiming a single clock tick for each complete audio packet
    // would otherwise truncate nearly the entire soundtrack in manual mode.
    let invalid = data.0.join("invalid-clock.mov");
    let mut bytes = fs::read(&source).unwrap();
    let stts = bytes.windows(4).rposition(|tag| tag == b"stts").unwrap();
    assert_eq!(&bytes[stts + 16..stts + 20], &4096u32.to_be_bytes());
    bytes[stts + 16..stts + 20].copy_from_slice(&1u32.to_be_bytes());
    fs::write(&invalid, bytes).unwrap();
    let saved = fs::read(&output).unwrap();
    let out = data
        .command()
        .arg(
            json!({
                "source":invalid, "output":output, "overwrite":true,
                "offset_mode":"manual", "offset_ms":0
            })
            .to_string(),
        )
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    let reason = String::from_utf8_lossy(&out.stderr);
    assert!(reason.contains("declared duration"), "{reason}");
    assert_eq!(fs::read(&output).unwrap(), saved);
}

#[test]
fn cli_preserves_32bit_alac_precision_and_honors_configurable_output_codec_and_depth() {
    use disc_library::audio_codecs::alac::{AlacStreamDecoder, AlacStreamEncoder};
    use disc_library::media_pipeline::{
        mp4::{AudioTrackSpec, Mp4Brand, Mp4Writer},
        types::MediaTags,
    };
    let data = Workspace::new("precision-codec");
    let source = data.0.join("alac32.mov");
    let auto_out = data.0.join("alac32-auto.mov");
    let flac16_out = data.0.join("flac16.mov");
    let pcm64_out = data.0.join("pcm64.mov");
    let aac_out = data.0.join("aac.mov");

    let rate = 16000u32;
    let frames = 16000usize;
    let scale = 2_147_483_648.0f64;
    // Samples include low 8-bit values that cannot survive an f32 downcast.
    let samples_f64: Vec<f64> = (0..frames)
        .map(|i| {
            let raw = (((i as i32) * 19_661) % 1_000_000_000 - 500_000_000) & !0xFF
                | (((i as i32 * 13 + 7) & 0xFF));
            f64::from(raw) / scale
        })
        .collect();
    let mut enc = AlacStreamEncoder::new_with_bit_depth(rate, 1, 32).unwrap();
    let mut writer = Mp4Writer::create(&source, 32, 24, 25, &MediaTags::default(), &[]).unwrap();
    writer.set_brand(Mp4Brand::QuickTime);
    writer.set_video_codec(*b"b64a", *b"    ", Vec::new());
    writer.set_video_sample_depth(64);
    let aid = writer.add_audio(AudioTrackSpec::alac(
        "Master",
        *b"eng",
        rate,
        1,
        enc.magic_cookie(),
    ));
    let mut packets = enc.push_f64(&samples_f64).unwrap();
    packets.extend(enc.finish().unwrap());
    for (bytes, n) in packets {
        writer
            .write_audio_sample_with_duration(aid, &bytes, n)
            .unwrap();
    }
    for _ in 0..25 {
        writer
            .write_video_sample(&vec![128; 32 * 24 * 8], true)
            .unwrap();
    }
    writer.finish().unwrap();

    // 1. Default auto mode preserves 32-bit ALAC precision bit-for-bit without f32 loss.
    let auto_report = data.run(json!({
        "source": source,
        "output": auto_out,
        "mode": "constant",
        "offset_mode": "manual",
        "offset_ms": 50
    }));
    assert_eq!(auto_report["source_audio_codec"], "alac");
    assert_eq!(auto_report["source_audio_bit_depth"], "32");
    assert_eq!(auto_report["audio_codec"], "alac");
    assert_eq!(auto_report["audio_bit_depth"], "32");

    let tracks = mp4::read_tracks(&auto_out).unwrap();
    let dec = AlacStreamDecoder::new(&tracks[1].alac_cookie).unwrap();
    assert_eq!(dec.bit_depth(), 32);
    let mut f = File::open(&auto_out).unwrap();
    let mut decoded = Vec::new();
    for i in 0..tracks[1].sizes.len() {
        let pkt = mp4::read_sample(&mut f, &tracks[1], i).unwrap();
        dec.decode_packet_f64(&pkt, &mut decoded).unwrap();
    }
    assert_eq!(decoded.len(), frames);
    // 50 ms at 16 kHz = 800 samples shifted left; every remaining sample matches exact 32-bit int.
    for i in 0..(frames - 800) {
        assert_eq!(
            (decoded[i] * scale).round() as i64,
            (samples_f64[i + 800] * scale).round() as i64,
            "32-bit ALAC LSB lost at sample {i}"
        );
    }
    assert!(decoded[frames - 800..].iter().all(|&x| x == 0.0));

    // 2. Explicit FLAC 16-bit via CLI flags.
    let flac_report = parse(
        data.command()
            .args([
                "--source",
                source.to_str().unwrap(),
                "--output",
                flac16_out.to_str().unwrap(),
                "--mode",
                "constant",
                "--offset-mode",
                "manual",
                "--offset-ms",
                "25",
                "--audio-codec",
                "flac",
                "--audio-bit-depth",
                "16",
            ])
            .output()
            .unwrap(),
    );
    assert_eq!(flac_report["audio_codec"], "fLaC");
    assert_eq!(flac_report["audio_bit_depth"], "16");
    let flac_tracks = mp4::read_tracks(&flac16_out).unwrap();
    assert_eq!(flac_tracks[1].codec, "fLaC");

    // 3. Explicit PCM 64-bit float output.
    let pcm64_report = data.run(json!({
        "source": source,
        "output": pcm64_out,
        "mode": "constant",
        "offset_mode": "manual",
        "offset_ms": 0,
        "audio_codec": "pcm",
        "audio_bit_depth": "64f"
    }));
    assert_eq!(pcm64_report["audio_codec"], "fl64");
    assert_eq!(pcm64_report["audio_bit_depth"], "64f");
    let pcm64_tracks = mp4::read_tracks(&pcm64_out).unwrap();
    let mut pf = File::open(&pcm64_out).unwrap();
    let pcm64_samples = pcm64_tracks[1].read_pcm_samples_f64(&mut pf).unwrap();
    assert_eq!(pcm64_samples.len(), frames);
    assert!((pcm64_samples[100] - samples_f64[100]).abs() < 1e-12);

    // 4. Explicit AAC-LC with custom bitrate.
    let aac_report = data.run(json!({
        "source": source,
        "output": aac_out,
        "mode": "constant",
        "offset_mode": "manual",
        "offset_ms": 0,
        "audio_codec": "aac",
        "audio_bitrate_kbps": 192
    }));
    assert_eq!(aac_report["audio_codec"], "mp4a");
    let aac_tracks = mp4::read_tracks(&aac_out).unwrap();
    assert_eq!(aac_tracks[1].codec, "mp4a");

    // 5. Scoped failures for invalid codec/depth/container combinations leave existing file intact.
    fs::write(&aac_out, b"keep-me").unwrap();
    for bad in [
        json!({"source": source, "output": aac_out, "overwrite": true, "offset_mode": "manual", "audio_codec": "opus"}),
        json!({"source": source, "output": aac_out, "overwrite": true, "offset_mode": "manual", "audio_codec": "alac", "audio_bit_depth": "32f"}),
        json!({"source": source, "output": aac_out, "overwrite": true, "offset_mode": "manual", "audio_codec": "flac", "audio_bitrate_kbps": 128}),
    ] {
        data.fail(bad);
        assert_eq!(fs::read(&aac_out).unwrap(), b"keep-me");
    }
}

#[test]
fn cli_mkv_container_corrects_lag_preserves_tracks_and_supports_codec_selection() {
    use disc_library::media_pipeline::mkv;
    let data = Workspace::new("mkv");
    let source = data.0.join("dialogue.mkv");
    let aligned_flac = data.0.join("aligned-flac.mkv");
    let aligned_pcm = data.0.join("aligned-pcm.mkv");
    let aligned_opus = data.0.join("aligned-opus.mkv");
    fixture::mkv_movie(&source, 140, 5);

    // 1. Auto-mode MKV correction preserves lossless FLAC and reduces lag.
    let report = data.run(json!({
        "source": source,
        "output": aligned_flac,
        "mode": "constant",
        "max_offset_ms": 400
    }));
    eprintln!("mkv flac {report}");
    assert_eq!(report["source_audio_codec"], "A_FLAC");
    assert_eq!(report["audio_codec"], "A_FLAC");
    assert_eq!(report["audio_bit_depth"], "24");
    assert!((report["applied_offset_ms"].as_f64().unwrap() - 140.0).abs() < 35.0);

    let meta = mkv::read_mkv_metadata(&aligned_flac).unwrap();
    assert_eq!(meta.tracks.len(), 4);
    assert_eq!(meta.tracks[0].codec_id, "V_MPEG4/ISO/AVC");
    assert_eq!(meta.tracks[1].codec_id, "A_FLAC");
    assert_eq!(meta.tracks[2].codec_id, "A_PCM/INT/LIT");
    assert_eq!(meta.tracks[3].codec_id, "S_TEXT/UTF8");
    assert_eq!(meta.chapters.len(), 1);
    assert_eq!(meta.title.as_deref(), Some("MKV Dialogue"));

    let residual = data.run(json!({
        "source": aligned_flac,
        "mode": "analyze",
        "max_offset_ms": 400
    }));
    assert!(
        residual["constant_ms"].as_f64().unwrap().abs() < 25.0,
        "MKV residual too large: {residual}"
    );

    // 2. Explicit PCM 32-bit float output in MKV.
    let pcm_report = data.run(json!({
        "source": source,
        "output": aligned_pcm,
        "mode": "constant",
        "offset_mode": "manual",
        "offset_ms": 140,
        "audio_codec": "pcm",
        "audio_bit_depth": "32f"
    }));
    assert_eq!(pcm_report["audio_codec"], "A_PCM/FLOAT/IEEE");
    assert_eq!(pcm_report["audio_bit_depth"], "32f");
    let pcm_meta = mkv::read_mkv_metadata(&aligned_pcm).unwrap();
    assert_eq!(pcm_meta.tracks[1].codec_id, "A_PCM/FLOAT/IEEE");
    assert_eq!(pcm_meta.tracks[1].bit_depth, 32);

    // 3. Explicit Opus output in MKV with custom bitrate.
    let opus_report = data.run(json!({
        "source": source,
        "output": aligned_opus,
        "mode": "constant",
        "offset_mode": "manual",
        "offset_ms": 140,
        "audio_codec": "opus",
        "audio_bitrate_kbps": 128
    }));
    assert_eq!(opus_report["audio_codec"], "A_OPUS");
    let opus_meta = mkv::read_mkv_metadata(&aligned_opus).unwrap();
    assert_eq!(opus_meta.tracks[1].codec_id, "A_OPUS");
}

#[test]
fn cli_and_rpc_multi_segment_timing_corrects_abrupt_sync_jump() {
    let data = Workspace::new("segments");
    let source = data.0.join("abrupt-jump.mov");
    let output = data.0.join("abrupt-fixed.mov");
    // 10-second clip: [0, 5000ms) has +160ms lag; [5000, 10000ms) abruptly jumps to -150ms.
    fixture::segmented_movie(&source, &[(5000, 160), (10000, -150)], 10);

    let segments = json!([
        {"start_ms": 0.0, "end_ms": 5000.0},
        {"start_ms": 5000.0, "end_ms": 10000.0}
    ]);
    let report = data.run(json!({
        "source": source,
        "output": output,
        "mode": "constant",
        "max_offset_ms": 400,
        "segments": segments
    }));
    eprintln!("segmented {report}");
    let segs = report["segments"].as_array().unwrap();
    assert_eq!(segs.len(), 2);
    assert!(
        (segs[0]["applied_offset_ms"].as_f64().unwrap() - 160.0).abs() < 35.0,
        "segment 0: {report}"
    );
    assert!(
        (segs[1]["applied_offset_ms"].as_f64().unwrap() + 150.0).abs() < 35.0,
        "segment 1: {report}"
    );

    // Re-analyze the corrected movie across both segments to prove residual alignment.
    let check_report = data.run(json!({
        "source": output,
        "mode": "analyze",
        "max_offset_ms": 400,
        "segments": segments
    }));
    eprintln!("segmented residual {check_report}");
    let check_segs = check_report["segments"].as_array().unwrap();
    assert_eq!(check_segs.len(), 2);
    assert!(
        check_segs[0]["constant_ms"].as_f64().unwrap().abs() < 30.0,
        "segment 0 residual: {check_report}"
    );
    assert!(
        check_segs[1]["constant_ms"].as_f64().unwrap().abs() < 30.0,
        "segment 1 residual: {check_report}"
    );

    // Verify served RPC exposes and executes segments + output codec/depth controls.
    rpc::enable_mcp_settings(&data.0);
    let (_server, port, key) = rpc::start_serve(&data.0);
    let catalog = rpc::rpc_call(port, &key, "tools/list", json!({}));
    let tool = catalog["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == NAME)
        .unwrap();
    let props = &tool["inputSchema"]["properties"];
    for field in ["audio_codec", "audio_bit_depth", "audio_bitrate_kbps", "segments"] {
        assert!(props.get(field).is_some(), "missing RPC schema field {field}");
    }
    let rpc_out = data.0.join("rpc-fixed.mov");
    let rpc_report = rpc::tool_call(
        port,
        &key,
        NAME,
        json!({
            "source": source,
            "output": rpc_out,
            "mode": "constant",
            "max_offset_ms": 400,
            "audio_codec": "alac",
            "audio_bit_depth": "24",
            "segments": segments
        }),
    );
    assert_eq!(rpc_report["audio_codec"], "alac");
    assert_eq!(rpc_report["audio_bit_depth"], "24");
    assert_eq!(rpc_report["segments"].as_array().unwrap().len(), 2);
}

#[test]
fn segment_fade_is_configurable_via_cli_and_rpc() {
    let data = Workspace::new("fade");
    let source = data.0.join("jumps.mov");
    // 3-second clip: [0, 1000ms) carries +120ms lag, [1000, 3000ms) jumps to -80ms.
    fixture::segmented_movie(&source, &[(1000, 120), (3000, -80)], 3);

    let segments = json!([
        {"start_ms": 0, "end_ms": 1000, "offset_ms": 120},
        {"start_ms": 1000, "end_ms": 3000, "offset_ms": -80}
    ]);
    let base = json!({
        "source": source,
        "mode": "constant",
        "segments": segments,
        "analysis_width": 64,
        "workers": 2
    });
    // The movie writer is deterministic (zero creation time), so two runs
    // with identical settings must produce identical bytes; any difference
    // between settings is then attributable to the setting itself.
    let run = |name: &str, fade: f64| -> Vec<u8> {
        let out = data.0.join(name);
        let mut request = base.clone();
        request["output"] = json!(out);
        request["fade_ms"] = json!(fade);
        let report = data.run(request);
        assert!(report["output"].is_string(), "{report}");
        fs::read(&out).unwrap()
    };

    let hard = run("fade_hard.mov", 0.);
    let legacy = run("fade_legacy.mov", 4.);
    let wider = run("fade_wider.mov", 8.);
    let again = run("fade_wider_again.mov", 8.);
    assert_eq!(
        wider, again,
        "identical fade settings must produce identical output"
    );
    assert_ne!(
        hard, legacy,
        "a zero-length fade must hard-cut the segment seam"
    );
    // The former hard-coded 4 ms ceiling made larger fades inert; the
    // runtime setting must keep changing the boundary blend beyond it.
    assert_ne!(
        legacy, wider,
        "fade_ms must control the boundary fade beyond 4 ms"
    );

    // The served RPC schema exposes the validated runtime setting.
    rpc::enable_mcp_settings(&data.0);
    let (_server, port, key) = rpc::start_serve(&data.0);
    let catalog = rpc::rpc_call(port, &key, "tools/list", json!({}));
    let tool = catalog["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == NAME)
        .unwrap();
    let props = &tool["inputSchema"]["properties"];
    assert_eq!(props["fade_ms"]["minimum"], json!(0));
    let rpc_out = data.0.join("fade_rpc.mov");
    let rpc_report = rpc::tool_call(
        port,
        &key,
        NAME,
        json!({
            "source": source,
            "output": rpc_out,
            "mode": "constant",
            "segments": segments,
            "analysis_width": 64,
            "fade_ms": 2
        }),
    );
    assert!(rpc_report["output"].is_string(), "{rpc_report}");
    assert_eq!(rpc_report["segments"].as_array().unwrap().len(), 2);
    assert!(rpc_out.exists());
    drop(_server);

    // A negative fade is a scoped failure: the movie is not published and
    // the error names the offending setting.
    let failure = data
        .command()
        .arg(
            json!({
                "source": source,
                "output": data.0.join("fade_invalid.mov"),
                "mode": "constant",
                "segments": segments,
                "fade_ms": -1
            })
            .to_string(),
        )
        .output()
        .unwrap();
    assert_eq!(failure.status.code(), Some(1));
    let message = String::from_utf8_lossy(&failure.stderr);
    assert!(message.contains("fade"), "{message}");
    assert!(!data.0.join("fade_invalid.mov").exists());

    // Saved defaults are validated where they are saved, and a valid saved
    // default reaches the next operation like any request field.
    let settings = |args: &[&str]| -> Output {
        Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", &data.0)
            .args(args)
            .output()
            .unwrap()
    };
    let saved = settings(&["--settings-set", r#"lip_sync_correction={"fade_ms":0}"#]);
    assert!(
        saved.status.success(),
        "{}",
        String::from_utf8_lossy(&saved.stderr)
    );
    let saved_run = data.0.join("fade_saved.mov");
    let mut request = base.clone();
    request["output"] = json!(saved_run);
    let report = data.run(request);
    assert!(report["output"].is_string(), "{report}");
    assert_eq!(
        fs::read(&saved_run).unwrap(),
        hard,
        "a saved fade_ms must reach the operation like any other field"
    );
    let bad = settings(&["--settings-set", r#"lip_sync_correction={"fade_ms":-1}"#]);
    assert_eq!(bad.status.code(), Some(1));
    let refusal = String::from_utf8_lossy(&bad.stderr);
    assert!(refusal.contains("fade"), "{refusal}");
    let kept = settings(&["--settings-get", "lip_sync_correction"]);
    assert!(
        kept.status.success(),
        "{}",
        String::from_utf8_lossy(&kept.stderr)
    );
    let view: Value = serde_json::from_slice(&kept.stdout).unwrap();
    assert_eq!(view["origin"], json!("user override"));
    assert_eq!(view["value"], json!(r#"{"fade_ms":0}"#));
}

#[test]
fn cli_default_lossy_bitrates_succeed_without_artificial_clamps() {
    use disc_library::media_pipeline::mkv;
    let data = Workspace::new("default-bitrates");
    let source_mov = data.0.join("speech.mov");
    let aac_mov = data.0.join("aac-auto-br.mov");
    fixture::movie(&source_mov, 80, 0, 3);

    // Mono commentary track (audio_track=1, 1 channel) with audio_bitrate_kbps=0
    // uses the unclamped 96 kbps/channel AAC-LC default and real avgBitrate in esds.
    let aac_report = data.run(json!({
        "source": source_mov,
        "output": aac_mov,
        "mode": "constant",
        "offset_mode": "manual",
        "offset_ms": 80,
        "audio_track": 1,
        "audio_codec": "aac",
        "audio_bitrate_kbps": 0
    }));
    assert_eq!(aac_report["audio_codec"], "mp4a");
    let aac_tracks = mp4::read_tracks(&aac_mov).unwrap();
    assert_eq!(aac_tracks[2].codec, "mp4a");
    assert_eq!(aac_tracks[2].channels, 1);

    // MKV Opus and Vorbis with audio_bitrate_kbps=0 delegate directly to codec defaults.
    let source_mkv = data.0.join("dialogue.mkv");
    let opus_mkv = data.0.join("opus-auto-br.mkv");
    let vorbis_mkv = data.0.join("vorbis-auto-br.mkv");
    fixture::mkv_movie(&source_mkv, 80, 3);

    let opus_report = data.run(json!({
        "source": source_mkv,
        "output": opus_mkv,
        "mode": "constant",
        "offset_mode": "manual",
        "offset_ms": 80,
        "audio_codec": "opus",
        "audio_bitrate_kbps": 0
    }));
    assert_eq!(opus_report["audio_codec"], "A_OPUS");
    assert_eq!(mkv::read_mkv_metadata(&opus_mkv).unwrap().tracks[1].codec_id, "A_OPUS");

    let vorbis_report = data.run(json!({
        "source": source_mkv,
        "output": vorbis_mkv,
        "mode": "constant",
        "offset_mode": "manual",
        "offset_ms": 80,
        "audio_codec": "vorbis",
        "audio_bitrate_kbps": 0
    }));
    assert_eq!(vorbis_report["audio_codec"], "A_VORBIS");
    assert_eq!(mkv::read_mkv_metadata(&vorbis_mkv).unwrap().tracks[1].codec_id, "A_VORBIS");
}
