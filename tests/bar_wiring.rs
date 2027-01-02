use serde_json::{json, Value};
#[path = "../src/media_pipeline/mpeg2.rs"]
pub mod mpeg2;
#[path = "../src/media_pipeline/aac_lc.rs"]
mod aac_lc;
#[path = "../src/media_pipeline/aac.rs"]
mod product_aac;
mod media_pipeline {
    pub mod aac {
        pub use crate::product_aac::{wrap_ac3_passthrough, AacEncoder, AacEncoderConfig};
    }
}
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::Path,
    process::{Child, Command, Stdio},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

fn process(dir: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.env("DISC_LIBRARY_DATA", dir);
    command
}
fn cli(dir: &Path, args: &[&str]) -> Value {
    let output = process(dir).args(args).output().unwrap();
    assert!(
        output.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}
fn wave(path: &Path) {
    let rate = 48_000u32;
    let samples = rate * 3;
    let bytes = samples * 2;
    let mut data = Vec::with_capacity(bytes as usize + 44);
    data.extend_from_slice(b"RIFF");
    data.extend_from_slice(&(bytes + 36).to_le_bytes());
    data.extend_from_slice(b"WAVEfmt ");
    data.extend_from_slice(&16u32.to_le_bytes());
    data.extend_from_slice(&1u16.to_le_bytes());
    data.extend_from_slice(&1u16.to_le_bytes());
    data.extend_from_slice(&rate.to_le_bytes());
    data.extend_from_slice(&(rate * 2).to_le_bytes());
    data.extend_from_slice(&2u16.to_le_bytes());
    data.extend_from_slice(&16u16.to_le_bytes());
    data.extend_from_slice(b"data");
    data.extend_from_slice(&bytes.to_le_bytes());
    let mut state = 0x1234_5678u32;
    for _ in 0..samples {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        let sample = ((state >> 16) as i16) / 4;
        data.extend_from_slice(&sample.to_le_bytes());
    }
    fs::write(path, data).unwrap();
}
fn mp4_samples(bytes: &[u8]) -> (u64,u64,u64,Vec<Vec<u8>>) {
    fn boxes(data: &[u8]) -> Vec<(&[u8;4],&[u8])> {
        let mut result=Vec::new(); let mut at=0;
        while at<data.len() {
            assert!(data.len()-at>=8);
            let size=u32::from_be_bytes(data[at..at+4].try_into().unwrap()) as usize;
            assert!(size>=8 && size<=data.len()-at);
            result.push((data[at+4..at+8].try_into().unwrap(),&data[at+8..at+size]));
            at+=size;
        }
        assert_eq!(at,data.len()); result
    }
    fn one<'a>(data: &'a [u8],name: &[u8;4]) -> &'a [u8] {
        boxes(data).into_iter().find(|(kind,_)|*kind==name).unwrap().1
    }
    let top=boxes(bytes);
    assert_eq!(*top[0].0,*b"ftyp");
    let moov=one(bytes,b"moov");
    let media=one(bytes,b"mdat");
    let tracks=boxes(moov).into_iter().filter(|(kind,_)|*kind==b"trak").map(|(_,body)|body).collect::<Vec<_>>();
    assert_eq!(tracks.len(),2);
    let mut count=0u64; let mut encoded=0u64; let mut audio=0u64; let mut video_bytes=0usize; let mut audio_sizes=Vec::new();
    for (index,track) in tracks.iter().enumerate() {
        let sizes=one(one(one(track,b"mdia"),b"minf"),b"stbl");
        let table=one(sizes,b"stsz");
        assert!(table.len()>=12);
        let samples=u32::from_be_bytes(table[8..12].try_into().unwrap()) as usize;
        assert_eq!(table.len(),12+4*samples);
        assert!(samples>0);
        count+=samples as u64;
        if index==1 { audio=samples as u64; }
        for size in table[12..].chunks_exact(4) {
            let size=u32::from_be_bytes(size.try_into().unwrap());
            assert!(size>0);
            encoded+=u64::from(size);
            if index==0 { video_bytes+=size as usize; } else { audio_sizes.push(size as usize); }
        }
    }
    assert_eq!(encoded,media.len() as u64);
    let mut at=video_bytes;
    let mut frames=Vec::new();
    for size in audio_sizes {
        frames.push(media[at..at+size].to_vec());
        at+=size;
    }
    assert_eq!(at,media.len());
    (count,audio,encoded,frames)
}
fn ppm(path: &Path) {
    fs::write(
        path,
        b"P6\n2 2\n255\n\x10\x20\x30\x40\x50\x60\x70\x80\x90\xa0\xb0\xc0",
    )
    .unwrap();
}
fn rendered_mp4(dir: &Path, path: &Path) {
    let source = dir.join("frames.m2v");
    fs::write(
        &source,
        mpeg2::generate_mpeg2_clip(&mpeg2::Mpeg2ClipSpec {
            width: 64,
            height: 32,
            aspect: mpeg2::VideoAspect::Ratio4x3,
            frame_count: 3,
            telecined: false,
            letterboxed: false,
            luma_level: 100,
        }),
    )
    .unwrap();
    let result = cli(dir, &["--render-queue", &json!({"action":"render","source":source,"output":path,"workers":2,"bitrate_kbps":600,"height":0}).to_string()]);
    assert!(result["frames"].as_u64().unwrap_or(0) > 0, "{result}");
}
fn assert_media(path: &Path, expect_signal: bool) {
    let bytes = fs::read(path).unwrap();
    match path.extension().unwrap().to_str().unwrap() {
        "wav" => {
            assert!(bytes.starts_with(b"RIFF") && &bytes[8..12] == b"WAVE");
            let mut at = 12;
            let mut audio = None;
            while at + 8 <= bytes.len() {
                let length = u32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap()) as usize;
                at += 8;
                assert!(at + length <= bytes.len());
                if &bytes[at - 8..at - 4] == b"data" {
                    audio = Some(&bytes[at..at + length]);
                }
                at += length + length % 2;
            }
            let samples = audio.expect("WAV data chunk");
            assert!(!samples.is_empty() && samples.len() % 4 == 0);
            if expect_signal {
                assert!(samples
                    .chunks_exact(4)
                    .any(|s| f32::from_le_bytes(s.try_into().unwrap()).abs() > 0.0));
            } else {
                assert!(samples
                    .chunks_exact(4)
                    .all(|s| f32::from_le_bytes(s.try_into().unwrap()) == 0.0));
            }
        }
        "ppm" => {
            assert!(bytes.starts_with(b"P6\n2 2\n255\n"));
            assert_eq!(bytes.len(), 23);
            assert!(bytes[11..].iter().any(|b| *b != 0));
        }
        "mp4" => {
            let mut at = 0;
            let mut media_bytes = 0;
            while at + 8 <= bytes.len() {
                let size = u32::from_be_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
                assert!(size >= 8 && at + size <= bytes.len());
                if &bytes[at + 4..at + 8] == b"mdat" {
                    media_bytes += size - 8;
                }
                at += size;
            }
            assert_eq!(at, bytes.len());
            assert!(media_bytes > 0);
            assert!(bytes.windows(4).any(|w| w == b"pasp"));
            assert!(bytes.windows(12).any(|w| w == b"pasp\0\0\0\x04\0\0\0\x03"));
        }
        other => panic!("Unexpected media format {other}"),
    }
}
#[test]
fn corrupt_studio_settings_fail_explicitly() {
    let dir = Path::new("bloat/tmp").join(format!(
        "disc-studio-corrupt-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("studio.json"), "{broken").unwrap();
    for args in [
        vec!["--settings-describe"],
        vec!["--time-remap", r#"{"duration":2}"#],
    ] {
        let output = process(&dir).args(&args).output().unwrap();
        assert!(!output.status.success(), "{args:?} unexpectedly succeeded");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("studio.json"),
            "{args:?} gave no studio.json diagnostic"
        );
    }
    fs::remove_dir_all(dir).unwrap();
}
struct Server(Child);
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}
fn validate_and_normalize_execution_telemetry(
    name: &str,
    cli_receipt: &mut Value,
    served_receipt: &mut Value,
) -> Result<(), String> {
    let (Some(e_exec), Some(a_exec)) = (
        cli_receipt
            .pointer_mut("/detail/execution")
            .and_then(Value::as_object_mut),
        served_receipt
            .pointer_mut("/detail/execution")
            .and_then(Value::as_object_mut),
    ) else {
        return Ok(());
    };

    if e_exec.contains_key("elapsed_us") || a_exec.contains_key("elapsed_us") {
        if e_exec.get("elapsed_us").and_then(Value::as_u64).is_none() {
            return Err(format!(
                "{name}: missing non-negative integer elapsed_us in CLI receipt: {e_exec:?}"
            ));
        }
        if a_exec.get("elapsed_us").and_then(Value::as_u64).is_none() {
            return Err(format!(
                "{name}: missing non-negative integer elapsed_us in served receipt: {a_exec:?}"
            ));
        }
        e_exec.insert("elapsed_us".into(), json!(0));
        a_exec.insert("elapsed_us".into(), json!(0));
    }

    let has_measured = e_exec.contains_key("process_memory_measured")
        || a_exec.contains_key("process_memory_measured");
    let e_measured = e_exec.get("process_memory_measured").and_then(Value::as_bool);
    let a_measured = a_exec.get("process_memory_measured").and_then(Value::as_bool);
    if has_measured && (e_measured.is_none() || e_measured != a_measured) {
        return Err(format!(
            "{name}: process_memory_measured mismatch (CLI={e_measured:?}, served={a_measured:?})"
        ));
    }
    let measured = e_measured.unwrap_or(true);
    let has_ws = e_exec.contains_key("process_working_set_bytes")
        || a_exec.contains_key("process_working_set_bytes");
    let has_peak = e_exec.contains_key("process_peak_working_set_bytes")
        || a_exec.contains_key("process_peak_working_set_bytes");
    if has_ws || has_peak {
        for (label, exec) in [("CLI", &mut *e_exec), ("served", &mut *a_exec)] {
            if measured {
                let ws = if has_ws {
                    let Some(v) = exec
                        .get("process_working_set_bytes")
                        .and_then(Value::as_u64)
                    else {
                        return Err(format!(
                            "{name}: missing integer process_working_set_bytes in {label} receipt: {exec:?}"
                        ));
                    };
                    if v == 0 {
                        return Err(format!(
                            "{name}: process_working_set_bytes must be > 0 in {label} receipt: {exec:?}"
                        ));
                    }
                    Some(v)
                } else {
                    None
                };
                if has_peak {
                    let Some(peak) = exec
                        .get("process_peak_working_set_bytes")
                        .and_then(Value::as_u64)
                    else {
                        return Err(format!(
                            "{name}: missing integer process_peak_working_set_bytes in {label} receipt: {exec:?}"
                        ));
                    };
                    if peak == 0 {
                        return Err(format!(
                            "{name}: process_peak_working_set_bytes must be > 0 in {label} receipt: {exec:?}"
                        ));
                    }
                    if let Some(ws) = ws {
                        if peak < ws {
                            return Err(format!(
                                "{name}: process_peak_working_set_bytes ({peak}) < process_working_set_bytes ({ws}) in {label} receipt"
                            ));
                        }
                    }
                }
            } else {
                if has_ws
                    && !exec
                        .get("process_working_set_bytes")
                        .is_some_and(Value::is_null)
                {
                    return Err(format!(
                        "{name}: unmeasured process_working_set_bytes must be null in {label} receipt: {exec:?}"
                    ));
                }
                if has_peak
                    && !exec
                        .get("process_peak_working_set_bytes")
                        .is_some_and(Value::is_null)
                {
                    return Err(format!(
                        "{name}: unmeasured process_peak_working_set_bytes must be null in {label} receipt: {exec:?}"
                    ));
                }
            }
            if has_ws {
                exec.insert("process_working_set_bytes".into(), json!(0));
            }
            if has_peak {
                exec.insert("process_peak_working_set_bytes".into(), json!(0));
            }
        }
    }

    for array_key in ["executed_devices", "pipeline_stages"] {
        if e_exec.contains_key(array_key) || a_exec.contains_key(array_key) {
            let Some(e_rows) = e_exec.get_mut(array_key).and_then(Value::as_array_mut) else {
                return Err(format!(
                    "{name}: {array_key} must be an array in CLI receipt"
                ));
            };
            let Some(a_rows) = a_exec.get_mut(array_key).and_then(Value::as_array_mut) else {
                return Err(format!(
                    "{name}: {array_key} must be an array in served receipt"
                ));
            };
            if e_rows.len() != a_rows.len() {
                return Err(format!(
                    "{name}: {array_key} length mismatch between CLI ({}) and served ({}) receipts",
                    e_rows.len(),
                    a_rows.len()
                ));
            }
            for (idx, (e_row, a_row)) in e_rows.iter_mut().zip(a_rows.iter_mut()).enumerate() {
                if let (Some(e_obj), Some(a_obj)) = (e_row.as_object_mut(), a_row.as_object_mut()) {
                    if e_obj.contains_key("elapsed_us") || a_obj.contains_key("elapsed_us") {
                        if e_obj.get("elapsed_us").and_then(Value::as_u64).is_none() {
                            return Err(format!(
                                "{name}: missing non-negative integer {array_key}[{idx}].elapsed_us in CLI receipt: {e_obj:?}"
                            ));
                        }
                        if a_obj.get("elapsed_us").and_then(Value::as_u64).is_none() {
                            return Err(format!(
                                "{name}: missing non-negative integer {array_key}[{idx}].elapsed_us in served receipt: {a_obj:?}"
                            ));
                        }
                        e_obj.insert("elapsed_us".into(), json!(0));
                        a_obj.insert("elapsed_us".into(), json!(0));
                    }
                }
            }
        }
    }

    if let (Some(e_mem), Some(a_mem)) = (
        e_exec
            .get_mut("topology")
            .and_then(|t| t.get_mut("memory"))
            .and_then(Value::as_object_mut),
        a_exec
            .get_mut("topology")
            .and_then(|t| t.get_mut("memory"))
            .and_then(Value::as_object_mut),
    ) {
        if e_mem.contains_key("available_system_bytes")
            || a_mem.contains_key("available_system_bytes")
            || e_mem.contains_key("total_system_bytes")
            || a_mem.contains_key("total_system_bytes")
        {
            for (label, mem) in [("CLI", e_mem), ("served", a_mem)] {
                match mem.get("total_system_bytes") {
                    Some(Value::Null) | None => {
                        if !mem
                            .get("available_system_bytes")
                            .is_some_and(Value::is_null)
                        {
                            return Err(format!(
                                "{name}: available_system_bytes must be null when total_system_bytes is null in {label} receipt: {mem:?}"
                            ));
                        }
                    }
                    Some(total_val) => {
                        let Some(total) = total_val.as_u64() else {
                            return Err(format!(
                                "{name}: total_system_bytes must be an integer in {label} receipt: {mem:?}"
                            ));
                        };
                        if total == 0 {
                            return Err(format!(
                                "{name}: total_system_bytes must be > 0 in {label} receipt: {mem:?}"
                            ));
                        }
                        let Some(avail) = mem.get("available_system_bytes").and_then(Value::as_u64)
                        else {
                            return Err(format!(
                                "{name}: missing non-negative integer available_system_bytes in {label} receipt: {mem:?}"
                            ));
                        };
                        // `available_system_bytes` is `Option<u64>` from `HostComputeTopology`
                        // (`crates/disc-os-ffi/src/fs.rs`), where Linux `/proc/meminfo` fallback
                        // or full memory pressure can truthfully report `0`; valid range is
                        // `0..=total`.
                        if avail > total {
                            return Err(format!(
                                "{name}: available_system_bytes ({avail}) out of range (0..={total}) in {label} receipt"
                            ));
                        }
                    }
                }
                mem.insert("available_system_bytes".into(), json!(0));
            }
        }
    }

    Ok(())
}

#[test]
fn time_remap_telemetry_validation_checks_types_and_ranges() {
    let base = json!({
        "frames": 288000,
        "detail": {
            "speed": 2.0,
            "execution": {
                "device_id": "cpu:0",
                "elapsed_us": 471582,
                "process_memory_measured": true,
                "process_working_set_bytes": 95_461_376_u64,
                "process_peak_working_set_bytes": 97_308_672_u64,
                "executed_devices": [{
                    "id": "cpu:0",
                    "bytes_computed": 1_728_000_u64,
                    "elapsed_us": 471582
                }],
                "pipeline_stages": [{
                    "stage": "audio_retime",
                    "bytes_computed": 1_728_000_u64,
                    "elapsed_us": 12000
                }],
                "topology": {
                    "memory": {
                        "total_system_bytes": 134_977_732_608_u64,
                        "available_system_bytes": 27_941_867_520_u64,
                        "ceiling_bytes": 67_488_866_304_u64,
                        "policy": "standard"
                    }
                }
            }
        }
    });
    let mut cli_receipt = base.clone();
    let mut served_receipt = base.clone();
    served_receipt["detail"]["execution"]["elapsed_us"] = json!(469545);
    served_receipt["detail"]["execution"]["process_working_set_bytes"] = json!(101_000_000_u64);
    served_receipt["detail"]["execution"]["process_peak_working_set_bytes"] =
        json!(104_000_000_u64);
    served_receipt["detail"]["execution"]["executed_devices"][0]["elapsed_us"] = json!(469545);
    served_receipt["detail"]["execution"]["pipeline_stages"][0]["elapsed_us"] = json!(11500);
    served_receipt["detail"]["execution"]["topology"]["memory"]["available_system_bytes"] =
        json!(27_895_848_960_u64);

    validate_and_normalize_execution_telemetry("time_remap", &mut cli_receipt, &mut served_receipt)
        .expect("legitimately differing live telemetry must validate and normalize");
    assert_eq!(served_receipt, cli_receipt);

    // Deterministic fields remain untouched so genuine mismatches still fail.
    let mut det_a = base.clone();
    let mut det_b = base.clone();
    det_b["detail"]["execution"]["executed_devices"][0]["bytes_computed"] = json!(1_000_000_u64);
    validate_and_normalize_execution_telemetry("time_remap", &mut det_a, &mut det_b).unwrap();
    assert_ne!(det_a, det_b);

    // Unmeasured process memory accepts explicit null on both sides.
    let mut unmeasured_a = base.clone();
    let mut unmeasured_b = base.clone();
    for r in [&mut unmeasured_a, &mut unmeasured_b] {
        r["detail"]["execution"]["process_memory_measured"] = json!(false);
        r["detail"]["execution"]["process_working_set_bytes"] = Value::Null;
        r["detail"]["execution"]["process_peak_working_set_bytes"] = Value::Null;
    }
    validate_and_normalize_execution_telemetry("time_remap", &mut unmeasured_a, &mut unmeasured_b)
        .expect("unmeasured null process memory must validate");
    assert_eq!(unmeasured_a, unmeasured_b);

    // Zero available_system_bytes is valid when total_system_bytes is nonzero
    // (for example, Linux MemAvailable fallback or zero free memory) on CLI,
    // served, or both receipts, and zero elapsed_us remains valid.
    for (label, set_cli_zero, set_served_zero) in [
        ("CLI zero available memory", true, false),
        ("served zero available memory", false, true),
        ("both zero available memory", true, true),
    ] {
        let mut zero_a = base.clone();
        let mut zero_b = base.clone();
        if set_cli_zero {
            zero_a["detail"]["execution"]["topology"]["memory"]["available_system_bytes"] =
                json!(0);
        }
        if set_served_zero {
            zero_b["detail"]["execution"]["topology"]["memory"]["available_system_bytes"] =
                json!(0);
        }
        zero_b["detail"]["execution"]["elapsed_us"] = json!(0);
        zero_b["detail"]["execution"]["executed_devices"][0]["elapsed_us"] = json!(0);
        zero_b["detail"]["execution"]["pipeline_stages"][0]["elapsed_us"] = json!(0);
        validate_and_normalize_execution_telemetry("time_remap", &mut zero_a, &mut zero_b)
            .unwrap_or_else(|e| panic!("{label} must validate: {e}"));
        assert_eq!(zero_a, zero_b, "{label}");
    }

    // Reject nonsensical or mistyped telemetry fields on either side.
    let bad_cases: [(&str, Box<dyn Fn(&mut Value)>); 8] = [
        (
            "negative elapsed_us",
            Box::new(|v| v["detail"]["execution"]["elapsed_us"] = json!(-1)),
        ),
        (
            "zero measured working set",
            Box::new(|v| v["detail"]["execution"]["process_working_set_bytes"] = json!(0)),
        ),
        (
            "peak below working set",
            Box::new(|v| {
                v["detail"]["execution"]["process_working_set_bytes"] = json!(100_000_u64);
                v["detail"]["execution"]["process_peak_working_set_bytes"] = json!(50_000_u64);
            }),
        ),
        (
            "non-numeric device elapsed_us",
            Box::new(|v| {
                v["detail"]["execution"]["executed_devices"][0]["elapsed_us"] = json!("fast");
            }),
        ),
        (
            "available memory exceeding total",
            Box::new(|v| {
                v["detail"]["execution"]["topology"]["memory"]["available_system_bytes"] =
                    json!(200_000_000_000_u64);
            }),
        ),
        (
            "negative available memory",
            Box::new(|v| {
                v["detail"]["execution"]["topology"]["memory"]["available_system_bytes"] =
                    json!(-1);
            }),
        ),
        (
            "missing available memory when total is nonzero",
            Box::new(|v| {
                v["detail"]["execution"]["topology"]["memory"]
                    .as_object_mut()
                    .unwrap()
                    .remove("available_system_bytes");
            }),
        ),
        (
            "null available memory when total is nonzero",
            Box::new(|v| {
                v["detail"]["execution"]["topology"]["memory"]["available_system_bytes"] =
                    Value::Null;
            }),
        ),
    ];
    for (label, mutate) in bad_cases {
        let mut a = base.clone();
        let mut b = base.clone();
        mutate(&mut b);
        assert!(
            validate_and_normalize_execution_telemetry("time_remap", &mut a, &mut b).is_err(),
            "expected validation error for served {label}"
        );
        let mut c = base.clone();
        let mut d = base.clone();
        mutate(&mut c);
        assert!(
            validate_and_normalize_execution_telemetry("time_remap", &mut c, &mut d).is_err(),
            "expected validation error for CLI {label}"
        );
    }

    // Missing available_system_bytes on both sides when total_system_bytes is nonzero
    // must also be rejected.
    let mut missing_a = base.clone();
    let mut missing_b = base.clone();
    for r in [&mut missing_a, &mut missing_b] {
        r["detail"]["execution"]["topology"]["memory"]
            .as_object_mut()
            .unwrap()
            .remove("available_system_bytes");
    }
    assert!(
        validate_and_normalize_execution_telemetry("time_remap", &mut missing_a, &mut missing_b)
            .is_err(),
        "expected validation error when both receipts omit available_system_bytes"
    );
}

#[test]
fn served_audio_measurements_keep_cli_precision() {
    // A result may pass through both the operation and the RPC envelope.
    let peak = -15.405027966107253_f64;
    let measurement = json!({"tracks": [{"true_peak_after_dbtp": peak}]});
    let operation: Value = serde_json::from_str(&measurement.to_string()).unwrap();
    let envelope = json!({"structuredContent": operation});
    let reply: Value = serde_json::from_str(&envelope.to_string()).unwrap();
    assert_eq!(reply["structuredContent"], measurement);
}

#[test]
fn commands_and_served_operations_share_settings_and_results() {
    let dir = Path::new("bloat/tmp").join(format!(
        "disc-studio-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let books = dir.join("capture-playbooks");
    fs::create_dir_all(&books).unwrap();
    let source = dir.join("Lake.S02E03.wav");
    wave(&source);
    let picture = dir.join("source.ppm");
    ppm(&picture);
    let movie = dir.join("source.mp4");
    rendered_mp4(&dir, &movie);
    for i in 0..70 {
        fs::write(books.join(format!("{i}.md")), "# Capture").unwrap();
    }
    let mut rows = [""; 11];
    rows[9] = "true";
    fs::write(dir.join("settings"), rows.join("\n")).unwrap();
    for pair in [
        "studio.audio_tracks=12",
        "studio.event_history=2",
        "studio.playbook_listing=68",
        "studio.replay_min_seconds=2",
        "studio.replay_max_seconds=90000",
        r#"time_remap={"speed":2}"#,
        r#"render_queue={"base_ms":125}"#,
    ] {
        cli(&dir, &["--settings-set", pair]);
    }
    assert_eq!(
        cli(&dir, &["--settings-get", "studio.audio_tracks"])["value"],
        12
    );
    let invalid = process(&dir)
        .args(["--settings-set", "studio.audio_tracks=-1"])
        .output()
        .unwrap();
    assert!(!invalid.status.success());
    assert_eq!(
        cli(&dir, &["--settings-get", "studio.audio_tracks"])["value"],
        12
    );
    cli(&dir, &["--settings-set", "studio.track_page=12"]);
    cli(
        &dir,
        &["--settings-set", "studio.audio_tracks=9223372036854775807"],
    );
    let settings = cli(&dir, &["--settings-describe"]);
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut server = Server(
        process(&dir)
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
    let key = fs::read_to_string(dir.join("server.key")).unwrap();
    let rpc = |method: &str, params: Value| {
        let body = json!({"jsonrpc":"2.0","id":1,"method":method,"params":params}).to_string();
        let mut stream = TcpStream::connect(&addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .unwrap();
        write!(stream,"POST /mcp HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\n\r\n{body}",key.trim(),body.len()).unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        let reply: Value =
            serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap();
        reply["result"].clone()
    };
    let tools = rpc("tools/list", json!({}));
    let call = |name: &str, args: Value| rpc("tools/call", json!({"name":name,"arguments":args}));
    cli(&dir, &["--settings-set", "studio.audio_tracks=14"]);
    assert_eq!(
        call("studio_status", json!({}))["structuredContent"]["track_count"],
        14
    );
    cli(&dir, &["--settings-set", "studio.audio_tracks=12"]);
    assert_eq!(
        call("studio_status", json!({}))["structuredContent"]["audio_tracks"]
            .as_array()
            .unwrap()
            .len(),
        12
    );
    cli(
        &dir,
        &["--settings-set", "studio.audio_tracks=9223372036854775807"],
    );
    assert_eq!(call("time_remap", json!({"input":"{"}))["isError"], true);
    let wav = source.to_str().unwrap();
    let ppm = picture.to_str().unwrap();
    let mp4 = movie.to_str().unwrap();
    let cases = [
        (
            "timeline_edl",
            json!({"source":wav,"output":dir.join("timeline.wav"),"text":"TITLE: Edit\nFCM: NON-DROP FRAME\n\n001  REEL01   A     C  01:00:00:00 01:00:01:00 00:00:00:00 00:00:01:00\n002  REEL01   A     C  01:00:01:00 01:00:02:00 00:00:01:00 00:00:02:00\n","fps":25,"denominator":1}),
        ),
        (
            "capture_playbooks",
            json!({"source":wav,"output":dir.join("playbook.wav"),"text":"# Recording\n```action\ntrim start_ms=0 end_ms=100\n```\n"}),
        ),
        (
            "hotkey_macros",
            json!({"source":wav,"output":dir.join("hotkey.wav"),"stroke":"control+k","bindings":{"control+k":{"kind":"toggle_source_mute"}}}),
        ),
        (
            "proxy_smartrender",
            json!({"source":wav,"output":dir.join("proxy.wav"),"source_rate":30,"source_den":1,"proxy_rate":25,"proxy_den":1,"frame":30}),
        ),
        (
            "media_organizer",
            json!({"source":wav,"output":dir.join("organizer.wav")}),
        ),
        (
            "studio_audio_mixer",
            json!({"source":wav,"output":dir.join("studio_mixer.wav")}),
        ),
        (
            "mixer_widgets",
            json!({"source":wav,"output":dir.join("mixer.wav")}),
        ),
        (
            "audio_restoration",
            json!({"source":wav,"output":dir.join("restoration.wav")}),
        ),
        (
            "audio_loudness",
            json!({"source":wav,"output":dir.join("loudness.wav")}),
        ),
        (
            "audio_mastering",
            json!({"source":wav,"output":dir.join("mastered.wav")}),
        ),
        (
            "audio_route",
            json!({"sources":[{"source":wav}],"buses":[{"name":"master","channels":2}],"output":dir.join("route.wav")}),
        ),
        (
            "time_remap",
            json!({"source":wav,"output":dir.join("remap.wav"),"speed":2}),
        ),
        (
            "scene_transitions",
            json!({"source":wav,"second":wav,"output":dir.join("transition.wav"),"duration_seconds":0.1}),
        ),
        (
            "multicam_sync",
            json!({"source":wav,"second":wav,"output":dir.join("sync.wav"),"max_lag":100}),
        ),
        (
            "video_filters",
            json!({"source":ppm,"output":dir.join("filter.ppm"),"amount":1,"radius":1,"threshold":0}),
        ),
        (
            "keyframe_motion",
            json!({"source":ppm,"output":dir.join("motion.ppm"),"degrees":90}),
        ),
        (
            "motion_graphics",
            json!({"source":ppm,"output":dir.join("graphics.ppm"),"template":{"format":"motion_graphics_template","name":"example","width":2,"height":2,"parameters":{},"layers":[{"kind":"shape","shape":{"kind":"rectangle","rect":[0,0,2,2]},"fill":{"kind":"solid","color":[65535,0,0,65535]}}]}}),
        ),
        (
            "interchange_atoms",
            json!({"source":mp4,"output":dir.join("aspect.mp4"),"horizontal":4,"vertical":3}),
        ),
    ];
    for (name, input) in cases {
        assert!(
            settings
                .as_array()
                .unwrap()
                .iter()
                .any(|s| s["key"] == name),
            "{name}"
        );
        assert!(
            tools["tools"]
                .as_array()
                .unwrap()
                .iter()
                .any(|t| t["name"] == name),
            "{name}"
        );
        let output = cli(
            &dir,
            &[&format!("--{}", name.replace('_', "-")), &input.to_string()],
        );
        assert!(
            output["frames"].as_u64().unwrap_or(0) > 0,
            "{name}: {output}"
        );
        let path = output["output"]
            .as_str()
            .expect("operation must publish a media path");
        assert_media(Path::new(path), name != "hotkey_macros");
        if matches!(
            name,
            "motion_graphics" | "video_filters" | "keyframe_motion"
        ) {
            assert_ne!(fs::read(path).unwrap(), fs::read(&picture).unwrap());
        }
        let mut served_input = input.clone();
        if name == "audio_route" {
            for bus in output["detail"]["buses"].as_array().into_iter().flatten() {
                if let Some(stem_out) = bus["output"].as_str() {
                    assert!(Path::new(stem_out).is_file(), "{stem_out}");
                    fs::remove_file(stem_out).unwrap();
                }
            }
        }
        let served_path = dir.join(format!(
            "{name}-served.{}",
            Path::new(path).extension().unwrap().to_str().unwrap()
        ));
        served_input["output"] = json!(served_path);
        let served = call(name, json!({"input":served_input.to_string()}));
        assert_eq!(served["isError"], false, "{name}: {served}");
        let served_output = &served["structuredContent"];
        assert_media(
            Path::new(served_output["output"].as_str().unwrap()),
            name != "hotkey_macros",
        );
        let mut expected = output.clone();
        let mut actual = served_output.clone();
        assert_eq!(
            fs::read(path).unwrap(),
            fs::read(&served_path).unwrap(),
            "{name}"
        );
        expected["output"] = json!(served_path);
        validate_and_normalize_execution_telemetry(name, &mut expected, &mut actual)
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(actual, expected, "{name}: {served}");
        if name == "time_remap" {
            // Confirm persisted time_remap settings (speed=2) are shared between
            // CLI and served RPC when omitted from the request while preserving
            // live telemetry and deterministic outputs.
            let cli_default_path = dir.join("remap-default.wav");
            let served_default_path = dir.join("remap-default-served.wav");
            let cli_default = cli(
                &dir,
                &[
                    "--time-remap",
                    &json!({"source": wav, "output": cli_default_path}).to_string(),
                ],
            );
            let served_default_reply = call(
                "time_remap",
                json!({"input": json!({"source": wav, "output": served_default_path}).to_string()}),
            );
            assert_eq!(
                served_default_reply["isError"], false,
                "time_remap(saved_settings): {served_default_reply}"
            );
            let served_default = &served_default_reply["structuredContent"];
            assert_eq!(cli_default["detail"]["speed"].as_f64(), Some(2.0));
            assert_eq!(served_default["detail"]["speed"].as_f64(), Some(2.0));
            assert_media(&cli_default_path, true);
            assert_media(&served_default_path, true);
            assert_eq!(
                fs::read(&cli_default_path).unwrap(),
                fs::read(&served_default_path).unwrap(),
                "time_remap(saved_settings): output media bytes differ"
            );
            assert_eq!(
                fs::read(&cli_default_path).unwrap(),
                fs::read(path).unwrap(),
                "time_remap(saved_settings): saved speed=2 must match explicit speed=2"
            );
            let mut expected_default = cli_default.clone();
            let mut actual_default = served_default.clone();
            expected_default["output"] = json!(served_default_path);
            validate_and_normalize_execution_telemetry(
                "time_remap(saved_settings)",
                &mut expected_default,
                &mut actual_default,
            )
            .unwrap_or_else(|e| panic!("{e}"));
            assert_eq!(
                actual_default, expected_default,
                "time_remap(saved_settings): {served_default_reply}"
            );
        }
        if name == "audio_loudness" {
            // The output meter must describe the exact floating-point WAV
            // samples that a subsequent operation reads back.
            let measured = cli(&dir, &[
                "--audio-loudness",
                &json!({"source": served_path, "output": dir.join("measured.wav"),
                    "dialogue": false, "limit": false}).to_string(),
            ]);
            let detail = &measured["detail"];
            assert!(detail["true_peak_before_dbtp"].is_number());
            assert!(detail["measured_lufs"].is_number());
            assert_eq!(detail["true_peak_before_dbtp"], output["detail"]["true_peak_after_dbtp"]);
            assert_eq!(detail["measured_lufs"], output["detail"]["output_lufs"]);
        }
    }
    for track in [9, 10, 12, i64::MAX] {
        assert_eq!(call("audio_mute", json!({"track":track}))["isError"], false);
    }
    assert_eq!(
        call("audio_mute", json!({"track":i64::MAX as u64 + 1}))["isError"],
        true
    );
    let status = call("studio_status", json!({}));
    let data = &status["structuredContent"];
    assert_eq!(data["audio_tracks"].as_array().unwrap().len(), 12);
    assert_eq!(data["track_count"], i64::MAX);
    let last = call("studio_status", json!({"track_offset":i64::MAX-1}));
    let tracks = &last["structuredContent"]["audio_tracks"];
    assert_eq!(tracks.as_array().unwrap().len(), 1);
    assert_eq!(tracks[0]["track"], i64::MAX);
    assert_eq!(tracks[0]["muted"], true);
    assert_eq!(data["events"]["count"], 2);
    assert_eq!(data["playbooks"].as_array().unwrap().len(), 68);
    for seconds in [1, 90001] {
        assert_eq!(
            call("replay_save", json!({"duration_seconds":seconds}))["isError"],
            true
        );
    }
    assert_eq!(
        call("replay_save", json!({"duration_seconds":2}))["isError"],
        true
    );
    for seconds in [2, 90000] {
        let reply = call(
            "replay_save",
            json!({"duration_seconds":seconds,"name":format!("clip-{seconds}"),"source_wav":source}),
        );
        let receipt = &reply["structuredContent"];
        assert_eq!(receipt["requested_duration_seconds"], seconds, "{reply}");
        assert!(receipt["packet_count"].as_u64().unwrap_or(0) > 0, "{reply}");
        assert!(
            receipt["audio_packet_count"].as_u64().unwrap_or(0) > 0,
            "{reply}"
        );
        assert!(receipt["byte_count"].as_u64().unwrap_or(0) > 0, "{reply}");
        let saved = fs::read(receipt["saved"].as_str().unwrap()).unwrap();
        assert_eq!(receipt["format"],"mp4");
        assert_eq!(receipt["audio_encoding"],"aac");
        assert_eq!(Path::new(receipt["saved"].as_str().unwrap()).extension().and_then(|s|s.to_str()),Some("mp4"));
        let (packets,audio,bytes,frames)=mp4_samples(&saved);
        assert_eq!(packets,receipt["packet_count"].as_u64().unwrap());
        assert_eq!(audio,receipt["audio_packet_count"].as_u64().unwrap());
        assert_eq!(bytes,receipt["byte_count"].as_u64().unwrap());
        let decoded=aac_lc::decode_audio(&frames,receipt["audio_channels"].as_u64().unwrap() as usize).unwrap();
        assert!(decoded.iter().any(|sample|sample.abs()>0.0),"the encoded soundtrack is audible");
        assert_eq!(receipt["duration_ms"],if seconds==2 { 2000 } else { 3000 });
    }
    for gain in ["40", "-100"] {
        let result = call("audio_gain", json!({"track":1,"gain_db":gain}));
        assert_eq!(
            result["structuredContent"]["gain_db"].as_f64(),
            Some(gain.parse().unwrap()),
            "{result}"
        );
    }
    let scene = call("scene_new", json!({"name":"wide","width":16384,"height":8}));
    assert_eq!(scene["isError"], false, "{scene}");
    let path = dir.join("studio.json");
    let original = fs::read(&path).unwrap();
    fs::write(&path, "{broken").unwrap();
    let error = call("studio_status", json!({}));
    assert_eq!(error["isError"], true, "{error}");
    assert!(error.to_string().contains("studio.json"));
    assert_eq!(call("list_jobs", json!({}))["isError"], false);
    fs::write(path, original).unwrap();
    assert_eq!(call("studio_status", json!({}))["isError"], false);
    drop(server);
    fs::remove_dir_all(dir).unwrap();
}
