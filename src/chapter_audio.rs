// A DVD chapter starts at a video boundary. The selected audio PES can
// begin or end part-way through an AC-3 sync frame. Keep every whole frame
// without re-encoding it and never skip forward over an interior error.
fn frame_size(h: &[u8]) -> Option<usize> {
    if h.len() < 5 || h[..2] != [0x0b, 0x77] || h[4] >= 38 {
        return None;
    }
    Some(
        4 * [
            32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512, 576, 640,
        ][h[4] as usize / 2],
    )
}
fn complete_ac3(p: &Path) -> R<(u64, u64)> {
    let mut f = BufReader::new(File::open(p).msg()?);
    let mut sample = vec![0u8; 7680];
    f.read_exact(&mut sample).msg()?;
    let (begin, size) = (0..2560)
        .find_map(|n| {
            let size = frame_size(&sample[n..])?;
            (n < size
                && frame_size(&sample[n + size..]) == Some(size)
                && frame_size(&sample[n + 2 * size..]) == Some(size))
            .then_some((n, size))
        })
        .ok_or("No intact Dolby frame at chapter boundary")?;
    let mut data = vec![0u8; size];
    let length = f.get_ref().metadata().msg()?.len();
    let end = length - (length - begin as u64) % size as u64;
    let mut f = BufReader::new(File::open(p).msg()?);
    f.read_exact(&mut data[..begin]).msg()?;
    for _ in 0..(end - begin as u64) / size as u64 {
        f.read_exact(&mut data).msg()?;
        if frame_size(&data) != Some(size) {
            return Err("Broken Dolby frame inside chapter".into());
        }
    }
    let tail = (length - end) as usize;
    if tail > 0 {
        f.read_exact(&mut data[..tail]).msg()?;
        if data[0] != 11
            || tail >= 2 && data[1] != 119
            || tail >= 5 && frame_size(&data[..tail]) != Some(size)
        {
            return Err("Unknown audio data after chapter".into());
        }
    }
    Ok((begin as u64, end))
}
// DVD private stream 1 records the PTS of its first new audio frame,
// even if the packet starts with the tail of the preceding frame.
fn first_pts(path: &Path, stream: u8) -> R<Option<i64>> {
    let mut bytes = vec![];
    File::open(path)
        .msg()?
        .take(4 * 1024 * 1024)
        .read_to_end(&mut bytes)
        .msg()?;
    let kind = if stream == 0xe0 { stream } else { 0xbd };
    for (i, _) in bytes
        .windows(4)
        .enumerate()
        .filter(|(_, x)| *x == [0, 0, 1, kind])
    {
        let p = &bytes[i..];
        if p.len() < 14 || p[6] & 0xc0 != 0x80 || p[7] & 0x80 == 0 || p[8] < 5 {
            continue;
        }
        if kind == 0xbd {
            let at = 9 + p[8] as usize;
            if p.get(at) != Some(&stream) || p.get(at + 1).copied().unwrap_or(0) == 0 {
                continue;
            }
        }
        let h = &p[9..14];
        if h[0] & h[2] & h[4] & 1 == 0 {
            continue;
        }
        return Ok(Some(
            ((h[0] as i64 & 14) << 29)
                | ((h[1] as i64) << 22)
                | ((h[2] as i64 & 254) << 14)
                | ((h[3] as i64) << 7)
                | (h[4] as i64 >> 1),
        ));
    }
    Ok(None)
}
// The sound of one chapter, taken out of the sound of a ripped title.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChapterAudio {
    /// The file that was written.
    pub output: String,
    /// The time the chapter starts at.
    pub start_ms: u64,
    /// The time the chapter ends at.
    pub end_ms: u64,
    /// The length of the sound that was taken out.
    pub audio_ms: u64,
    /// The number of bytes that were written.
    pub bytes: u64,
    /// The digest of the file that was written.
    pub sha256: String,
}

// A Dolby frame holds 1536 samples of 48 kHz sound, which is 32 ms.
const FRAME_MS: u64 = 32;

/// Take the sound of one chapter out of the sound of a ripped title.
///
/// The sound of a title is a run of Dolby frames. A chapter begins and ends
/// inside a frame, so the frames that carry the chapter are kept whole and
/// the parts of the frames that belong to the neighbouring chapters are left
/// out. The sound that is written is therefore the sound of the chapter
/// rounded out to whole frames.
pub fn extract_chapter_audio(
    program: &Path,
    output: &Path,
    start_ms: u64,
    end_ms: u64,
) -> R<ChapterAudio> {
    use std::io::{Seek, SeekFrom};
    if end_ms <= start_ms {
        return Err("The chapter ends before it begins".into());
    }
    let (begin, end) = complete_ac3(program)?;
    let mut header = [0u8; 5];
    let mut file = File::open(program).msg()?;
    file.seek(SeekFrom::Start(begin)).msg()?;
    file.read_exact(&mut header).msg()?;
    let size = frame_size(&header).ok_or("No Dolby frame")? as u64;
    // The first whole frame at or after the start of the chapter, and the
    // first whole frame at or after the end of it.
    let first = start_ms / FRAME_MS * size;
    let last = end_ms / FRAME_MS * size;
    let from = begin + first;
    let to = (begin + last).min(end);
    if from >= to {
        return Err("The chapter holds no whole sound frame".into());
    }
    file.seek(SeekFrom::Start(from)).msg()?;
    let mut target = File::create(output).msg()?;
    let copied = std::io::copy(&mut file.take(to - from), &mut target).msg()?;
    drop(target);
    if copied != to - from {
        return Err("Incomplete chapter sound".into());
    }
    let frames = (to - from) / size;
    Ok(ChapterAudio {
        output: output.to_string_lossy().to_string(),
        start_ms,
        end_ms,
        audio_ms: frames * FRAME_MS,
        bytes: copied,
        sha256: crate::net::digest(output)?,
    })
}

/// Run one chapter audio operation.
///
/// The action `extract` takes the sound of one chapter out of the sound of a
/// ripped title.
pub fn chapter_audio_operation(input: &V) -> R<V> {
    let program = input
        .get("program")
        .and_then(V::as_str)
        .ok_or("The chapter audio needs the sound of the title")?;
    let output = input
        .get("output")
        .and_then(V::as_str)
        .ok_or("The chapter audio needs the file to write")?;
    let start_ms = input
        .get("start_ms")
        .and_then(V::as_u64)
        .ok_or("The chapter audio needs the time the chapter starts at")?;
    let end_ms = input
        .get("end_ms")
        .and_then(V::as_u64)
        .ok_or("The chapter audio needs the time the chapter ends at")?;
    let report = extract_chapter_audio(Path::new(program), Path::new(output), start_ms, end_ms)?;
    Ok(json!({
        "output": report.output,
        "start_ms": report.start_ms,
        "end_ms": report.end_ms,
        "audio_ms": report.audio_ms,
        "bytes": report.bytes,
        "sha256": report.sha256,
    }))
}

fn chapter_audio(dir: &Path, idx: &V) -> R<()> {
    use std::io::{Seek, SeekFrom};
    let raw = dir.join("program-raw.ac3");
    let path = dir.join("program.ac3");
    let parts = ["program-prefix.mpg", "feature.mpg", "program-suffix.mpg"]
        .into_iter()
        .filter(|name| dir.join(name).is_file())
        .collect::<Vec<_>>();
    let video = first_pts(&dir.join("feature.mpg"), 0xe0)?.ok_or("Missing chapter video clock")?;
    let mut audio = None;
    for part in &parts {
        audio = first_pts(
            &dir.join(part),
            crate::playback::reader_audio(idx).ok_or("No stream")? as u8,
        )?;
        if audio.is_some() {
            break;
        }
    }
    // The sound and picture clocks are read through the drift tracker: it
    // unwraps the timestamps and separates a constant offset from a clock
    // rate error, so a wrapped or drifting stream reads correctly.
    let mut tracker = DriftTracker::new();
    tracker.observe(audio.ok_or("Missing chapter sound clock")?, video);
    let offset = -tracker.correct(48000)?.offset_ticks;
    let expected = idx["expected_ms"]
        .as_u64()
        .filter(|x| *x < 86400000)
        .ok_or("No chapter duration")?;
    if !(-9000..=90 * 90000).contains(&offset) {
        return Err("Discontinuous chapter sound clock".into());
    }
    // The parts of the title are joined and the chosen sound track is taken
    // out of them in process, so the frames keep the bytes they have on the
    // disc.
    {
        let stream = crate::playback::reader_audio(idx).ok_or("No stream")? as u8;
        let mut file = File::create(&raw).msg()?;
        for part in &parts {
            let mut demuxer = crate::media_pipeline::ps::PsDemuxer::open(&dir.join(part))?
                .only_audio(stream);
            while let Some(chunk) = demuxer.next_chunk()? {
                if chunk.kind == crate::media_pipeline::ps::EsKind::Audio {
                    use std::io::Write;
                    file.write_all(&chunk.data).msg()?;
                }
            }
        }
    }
    let (first, end) = complete_ac3(&raw)?;
    let mut file = File::open(&raw).msg()?;
    let len = file.metadata().msg()?.len();
    file.seek(SeekFrom::Start(first)).msg()?;
    let mut h = [0; 5];
    file.read_exact(&mut h).msg()?;
    let size = frame_size(&h).ok_or("No Dolby frame")? as u64;
    // Round both endpoints on the same 90 kHz clock. Adjacent chapters
    // share a boundary and a frame can belong to only one of them.
    let pos = |ticks: i64| first + ((ticks + 1440).max(0) as u64 / 2880) * size;
    let end = end.min(pos(offset + 90 * expected as i64));
    let first = pos(offset);
    if first >= end {
        return Err("No sound within this chapter".into());
    }
    file.seek(SeekFrom::Start(first)).msg()?;
    let mut target = File::create(&path).msg()?;
    if std::io::copy(&mut file.take(end - first), &mut target).msg()? != end - first {
        return Err("Incomplete chapter sound".into());
    }
    drop(target);
    let duration = dolby_duration(&path)?;
    let delta = duration.abs_diff(expected);
    if delta > 100 {
        return Err(format!("Chapter audio and video differ by {delta} ms"));
    }
    let hash = crate::net::digest(&path)?;
    save(
        &dir.join("chapter-audio.json"),
        &json!({"offset_ticks":offset,"leading_bytes":first,"trailing_bytes":len-end,"audio_ms":duration,"sha256":hash})
            .to_string(),
    )?;
    save(&dir.join("source.sha"), &format!("SHA256={hash}\n"))?;
    let _ = fs::remove_file(raw);
    Ok(())
}
#[test]
fn only_partial_edge_frames_are_removed() {
    let path = std::env::temp_dir().join(format!("{}.ac3", crate::queue::id()));
    let mut data = vec![13; 120];
    let mut packet = vec![0; 768];
    packet[..5].copy_from_slice(&[11, 119, 0, 0, 20]);
    for _ in 0..14 {
        data.extend(&packet)
    }
    let end = data.len();
    data.extend(&packet[..200]);
    fs::write(&path, &data).unwrap();
    assert_eq!(complete_ac3(&path).unwrap(), (120, end as u64));
    data[120 + 7 * 768] = 0;
    fs::write(&path, &data).unwrap();
    assert!(complete_ac3(&path).is_err());
    fs::remove_file(path).unwrap()
}
