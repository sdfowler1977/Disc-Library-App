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
/// Check the chosen Dolby Digital track on its own.
///
/// The track is read frame by frame in process: every frame is read as a
/// whole syncframe, its check word is read again and the bit stream
/// information of the frame is read, so a track that was damaged on the way
/// is refused before it can reach a delivery file.
fn validate_dolby(job: &Path, idx: &V) -> R<()> {
    let path = job.join("original.ac3");
    let expected = fs::read_to_string(job.join("source.sha")).msg()?;
    let actual = crate::net::digest(&path)?;
    if expected.trim() != format!("SHA256={actual}") {
        return Err("Selected Dolby track differs from source".into());
    }
    let bytes = fs::read(&path).msg()?;
    let check = crate::media_pipeline::ac3::validate_stream(&bytes).map_err(|_| audio_error(job))?;
    if check.crc_errors > 0 || check.frames == 0 {
        return Err(audio_error(job));
    }
    let duration = dolby_duration(&path).map_err(|_| audio_error(job))?;
    if duration == 0 {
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
        && decode_log(job) != DecodeStatus::Damage
        // A render interrupted mid-write leaves scratch parts beside the
        // target; the target is then an older, possibly mismatched encode.
        && !fs::read_dir(job)
            .map(|entries| {
                entries.flatten().any(|entry| {
                    entry
                        .file_name()
                        .to_string_lossy()
                        .starts_with("encoded.mp4.part.")
                })
            })
            .unwrap_or(false)
        && [
            "source.sha",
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
}
pub(crate) fn recheck_audio(job: &Path) -> R<String> {
    let job = std::path::absolute(job).msg()?;
    if !pending_audio_check(&job) {
        return Err("No finished encode to recheck".into());
    }
    let bytes = crate::playback::complete_read(&job)?;
    crate::queue::verify_sector_bytes(&job)?;
    let idx = read(&job.join("selection.json"))?;
    let vf = plan(&job)?;
    let frames = crate::media_pipeline::analysis::count_pictures(&job.join("encoded.mp4"))?;
    if fs::read_to_string(job.join("timeline.checked"))
        .msg()?
        .trim()
        != bytes.to_string()
    {
        return Err("Cached encode counters do not match".into());
    }
    let source = inspect_source(&job, &idx, None)?;
    if source.frames != frames {
        return Err("Cached encode has a different frame count".into());
    }
    validate_dolby(&job, &idx)?;
    let (_, fps, unit) = source.cadence.timing();
    let millis = (frames as f64 * unit).round() as u64;
    let receipt = json!({"encoder":"CPU","codec":"H.264","selection":idx,"frame_rate":fps,"source_bytes":bytes,
        "frames":frames,"video_ms":millis,"filter":vf,"audio":selected(&idx)?,"audio_rechecked":true});
    save(&job.join("encoded.json"), &receipt.to_string())?;
    Ok(receipt.to_string())
}
