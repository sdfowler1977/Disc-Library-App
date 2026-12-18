// The program-stream probe opens every audio stream before applying
// -map. In particular it can try an AC-3 decoder on DVD DTS packets.
// An audio-block warning must be checked against the isolated chosen
// Dolby stream. Do not excuse video errors or a failed decoder process.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DecodeStatus {
    Clean,
    AudioCheck,
    Damage,
}
fn decode_status(log: &str) -> DecodeStatus {
    let mut status = DecodeStatus::Clean;
    for line in log.lines() {
        let l = line.to_ascii_lowercase();
        if l.contains("corrupt decoded frame")
            || l.contains("error submitting packet to decoder")
            || l.contains("error processing packet in decoder")
            || l.contains("mpeg2video") && l.contains("damaged")
            || l.contains("packet corrupt")
            || l.contains("corrupt input packet")
        {
            return DecodeStatus::Damage;
        }
        if l.contains("error decoding the audio block")
            || l.contains("invalid bitstream id")
            || l.contains("unable to determine channel mode")
            || l.contains("crc mismatch")
            || l.contains("new coupling coordinates must be present")
        {
            status = DecodeStatus::AudioCheck;
        }
    }
    status
}
fn decode_log(job: &Path) -> DecodeStatus {
    decode_status(&fs::read_to_string(job.join("encode.log")).unwrap_or_default())
}
pub fn damaged_source(job: &Path) -> bool {
    decode_log(job) == DecodeStatus::Damage || job.join("audio-failure.txt").exists()
}
fn audio_error(job: &Path) -> String {
    let error = "Damaged DVD picture or sound. Selected Dolby track failed verification.";
    let _ = save(&job.join("audio-failure.txt"), error);
    error.to_owned()
}
fn validate_dolby(job: &Path, exe: &Path, idx: &V) -> R<()> {
    let path = job.join("original.ac3");
    let expected = fs::read_to_string(job.join("source.sha")).msg()?;
    let actual = crate::net::digest(&path)?;
    if expected.trim() != format!("SHA256={actual}") {
        return Err("Selected Dolby track differs from source".into());
    }
    let ac3 = crate::mp4_mux::validate_ac3_file(&path).map_err(|_| audio_error(job))?;
    if ac3.crc_errors > 0 || ac3.frames == 0 {
        return Err(audio_error(job));
    }
    let duration = dolby_duration(&path).map_err(|_| audio_error(job))?;
    let checked = ff(exe, job)
        .args([
            "-xerror",
            "-err_detect",
            "crccheck+explode",
            "-f",
            "ac3",
            "-i",
            "original.ac3",
            "-map",
            "0:a:0",
            "-progress",
            "audio-check.txt",
            "-f",
            "null",
            "-",
        ])
        .output()
        .msg()?;
    fs::write(job.join("audio-check.log"), &checked.stderr).msg()?;
    if !checked.status.success()
        || !checked.stderr.is_empty()
        || duration == 0
        || (progress(&job.join("audio-check.txt"), "out_time_us=")? / 1000).abs_diff(duration) > 1
    {
        return Err(audio_error(job));
    }
    save(
        &job.join("audio-check.json"),
        &json!({"stream":selected(idx)?,"sha256":actual,
        "duration_ms":duration,"isolated_decode":true,"crc_checked":true})
        .to_string(),
    )
}
// An older build stopped after a completed encode but before writing
// encoded.json. Revalidate all inputs and counters, then use the ordinary
// full decode, audio comparison and network delivery checks.
pub(crate) fn pending_audio_check(job: &Path) -> bool {
    !job.join("encoded.json").exists()
        && !job.join("audio-failure.txt").exists()
        && decode_log(job) == DecodeStatus::AudioCheck
        && [
            "source.sha",
            "encoder.txt",
            "original.ac3",
            "encoded.mp4",
            "queen.json",
            "timeline.checked",
        ]
        .iter()
        .all(|n| {
            job.join(n)
                .metadata()
                .is_ok_and(|m| m.is_file() && m.len() > 0)
        })
        && progress(&job.join("convert.txt"), "frame=").is_ok_and(|n| n > 0)
}
pub(crate) fn recheck_audio(job: &Path, exe: &Path) -> R<String> {
    let job = std::path::absolute(job).msg()?;
    if !pending_audio_check(&job) {
        return Err("No finished encode to recheck".into());
    }
    let bytes = crate::playback::complete_read(&job)?;
    crate::queue::verify_sector_bytes(&job)?;
    let idx = read(&job.join("selection.json"))?;
    let vf = plan(&job, exe)?;
    let p = job.join("convert.txt");
    let frames = progress(&p, "frame=")?;
    if progress(&p, "drop_frames=")? != 0
        || progress(&p, "dup_frames=")? != 0
        || progress(&p, "total_size=")? != job.join("encoded.mp4").metadata().msg()?.len()
        || fs::read_to_string(job.join("timeline.checked"))
            .msg()?
            .trim()
            != bytes.to_string()
    {
        return Err("Cached encode counters do not match".into());
    }
    let source = inspect_source(exe, &job, &idx, None)?;
    if source.frames != frames {
        return Err("Cached encode has a different frame count".into());
    }
    validate_dolby(&job, exe, &idx)?;
    let (_, fps, unit) = source.cadence.timing();
    let millis = (frames as f64 * unit).round() as u64;
    let name = fs::read_to_string(job.join("encoder.txt")).msg()?;
    let codec = match name.trim() {
        "Media Foundation" => "h264_mf",
        "CPU" => "libx264",
        "NVENC HQ" | "NVENC" => "h264_nvenc",
        "Quick Sync" => "h264_qsv",
        "AMD AMF" => "h264_amf",
        "VA-API" => "h264_vaapi",
        _ => return Err("Unknown cached encoder".into()),
    };
    let receipt = json!({"encoder":name.trim(),"codec":codec,"selection":idx,"frame_rate":fps,"source_bytes":bytes,
        "frames":frames,"video_ms":millis,"filter":vf,"audio":selected(&idx)?,"audio_rechecked":true});
    save(&job.join("encoded.json"), &receipt.to_string())?;
    Ok(receipt.to_string())
}
#[test]
fn audio_probe_is_distinct_from_decoder_damage() {
    let probe="[ac3 @ 1234] new coupling coordinates must be present in block 0\n[ac3 @ 1234] error decoding the audio block";
    assert_eq!(decode_status(probe), DecodeStatus::AudioCheck);
    assert_eq!(
        decode_status("[ac3] invalid bitstream id"),
        DecodeStatus::AudioCheck
    );
    assert_eq!(
        decode_status(&format!("{probe}\n[mpeg2video] mb damaged")),
        DecodeStatus::Damage
    );
    assert_eq!(
        decode_status("Error processing packet in decoder"),
        DecodeStatus::Damage
    );
    assert_eq!(decode_status(""), DecodeStatus::Clean);
}
#[test]
#[ignore = "Requires isolated movie sample and audio decoder"]
fn isolated_audio_rejects_damage_even_with_matching_hash() {
    let dir = PathBuf::from(std::env::var_os("DISC_LIBRARY_DATA").unwrap()).join("audio-crc");
    fs::create_dir_all(&dir).unwrap();
    let exe = PathBuf::from(std::env::var_os("DISC_FFMPEG").unwrap());
    run(ff(&exe, &dir).args([
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000:duration=2",
        "-c:a",
        "ac3",
        "-b:a",
        "448k",
        "original.ac3",
    ]))
    .unwrap();
    let idx = json!({"audio_id":48512});
    let path = dir.join("original.ac3");
    let hash = || {
        save(
            &dir.join("source.sha"),
            &format!("SHA256={}", crate::net::digest(&path).unwrap()),
        )
        .unwrap()
    };
    hash();
    validate_dolby(&dir, &exe, &idx).unwrap();
    let mut bad = fs::read(&path).unwrap();
    bad[8192] ^= 1;
    fs::write(&path, bad).unwrap();
    assert!(validate_dolby(&dir, &exe, &idx)
        .unwrap_err()
        .contains("differs"));
    hash();
    assert!(validate_dolby(&dir, &exe, &idx).is_err());
    assert!(damaged_source(&dir));
}
