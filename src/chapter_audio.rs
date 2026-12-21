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

/// Supported output audio formats for [`extract_chapter_audio`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ChapterAudioFormat {
    Ac3,
    Wav,
    Flac,
    M4a,
}

fn resolve_chapter_audio_format(output: &Path) -> R<ChapterAudioFormat> {
    let ext = output
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase());
    match ext.as_deref() {
        Some("ac3") => Ok(ChapterAudioFormat::Ac3),
        Some("wav") => Ok(ChapterAudioFormat::Wav),
        Some("flac") => Ok(ChapterAudioFormat::Flac),
        Some("m4a") => Ok(ChapterAudioFormat::M4a),
        Some(other) => Err(format!(
            "Unsupported chapter audio output extension '.{other}'; supported formats are .ac3, .wav, .flac, and .m4a"
        )),
        None => Err(
            "Chapter audio output path must specify a supported extension (.ac3, .wav, .flac, or .m4a)"
                .into(),
        ),
    }
}

fn ac3_channel_order(channels: usize) -> Vec<usize> {
    if channels == 6 {
        // AC-3 bitstream order (L, C, R, Ls, Rs, LFE) -> standard order (L, R, C, LFE, Ls, Rs).
        vec![0, 2, 1, 5, 3, 4]
    } else {
        (0..channels).collect()
    }
}

fn write_chapter_wav(output: &Path, pcm: &crate::media_pipeline::ac3::Ac3Pcm) -> R<u64> {
    let channels = pcm.channels;
    let frames = pcm.planes.first().map_or(0, Vec::len);
    if channels == 0 || frames == 0 || pcm.planes.len() != channels {
        return Err("Decoded chapter audio contains no PCM samples".into());
    }
    let order = ac3_channel_order(channels);
    let stride = 2usize;
    let body_len = frames
        .checked_mul(channels)
        .and_then(|n| n.checked_mul(stride))
        .ok_or("Chapter WAV payload exceeds size limit")?;
    let body_u32 =
        u32::try_from(body_len).map_err(|_| "Chapter WAV exceeds 4 GiB RIFF size limit")?;
    let extended = channels > 2;
    let fmt_len: u32 = if extended { 40 } else { 16 };
    let riff_size = 4u32
        .checked_add(8 + fmt_len)
        .and_then(|n| n.checked_add(8))
        .and_then(|n| n.checked_add(body_u32))
        .ok_or("Chapter WAV exceeds 4 GiB RIFF size limit")?;
    let byte_rate = u64::from(pcm.sample_rate) * channels as u64 * stride as u64;

    let mut out = Vec::with_capacity(12 + 8 + fmt_len as usize + 8 + body_len);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&fmt_len.to_le_bytes());
    let format_tag: u16 = if extended { 0xFFFE } else { 1 };
    out.extend_from_slice(&format_tag.to_le_bytes());
    out.extend_from_slice(&(channels as u16).to_le_bytes());
    out.extend_from_slice(&pcm.sample_rate.to_le_bytes());
    out.extend_from_slice(&(byte_rate.min(u64::from(u32::MAX)) as u32).to_le_bytes());
    out.extend_from_slice(&((channels * stride) as u16).to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    if extended {
        out.extend_from_slice(&22u16.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        let mask: u32 = match channels {
            6 => 0x0000_003F,
            4 => 0x0000_0033,
            n => (1u32 << n.min(31)) - 1,
        };
        out.extend_from_slice(&mask.to_le_bytes());
        let mut subformat = [0u8; 16];
        subformat[0..2].copy_from_slice(&1u16.to_le_bytes());
        subformat[6] = 0x10;
        subformat[8] = 0x80;
        subformat[10] = 0xAA;
        subformat[12] = 0x38;
        subformat[13] = 0x9B;
        subformat[14] = 0x71;
        out.extend_from_slice(&subformat);
    }
    out.extend_from_slice(b"data");
    out.extend_from_slice(&body_u32.to_le_bytes());
    for i in 0..frames {
        for &ch in &order {
            out.extend_from_slice(&pcm.planes[ch][i].to_le_bytes());
        }
    }
    fs::write(output, &out).msg()?;
    Ok(out.len() as u64)
}

fn write_flac_utf8(out: &mut Vec<u8>, v: u64) {
    if v < 0x80 {
        out.push(v as u8);
    } else if v < 0x800 {
        out.push(0xC0 | ((v >> 6) as u8));
        out.push(0x80 | ((v & 0x3F) as u8));
    } else if v < 0x1_0000 {
        out.push(0xE0 | ((v >> 12) as u8));
        out.push(0x80 | (((v >> 6) & 0x3F) as u8));
        out.push(0x80 | ((v & 0x3F) as u8));
    } else {
        out.push(0xF0 | (((v >> 18) & 0x07) as u8));
        out.push(0x80 | (((v >> 12) & 0x3F) as u8));
        out.push(0x80 | (((v >> 6) & 0x3F) as u8));
        out.push(0x80 | ((v & 0x3F) as u8));
    }
}

fn chapter_flac_crc8(data: &[u8]) -> u8 {
    let mut crc = 0u8;
    for &byte in data {
        crc ^= byte;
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

fn chapter_flac_crc16(data: &[u8]) -> u16 {
    let mut crc = 0u16;
    for &byte in data {
        crc ^= u16::from(byte) << 8;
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

/// Write a standalone RFC 9639 lossless 16-bit FLAC file from decoded AC-3 PCM.
fn write_chapter_flac(output: &Path, pcm: &crate::media_pipeline::ac3::Ac3Pcm) -> R<u64> {
    let channels = pcm.channels;
    let total_samples = pcm.planes.first().map_or(0, Vec::len);
    if channels == 0 || channels > 8 || total_samples == 0 || pcm.planes.len() != channels {
        return Err("Decoded chapter audio cannot be encoded as FLAC".into());
    }
    let order = ac3_channel_order(channels);
    // 1536 samples matches one AC-3 syncframe so every block has uniform size.
    const BLOCK_SIZE: usize = 1536;
    let sr = pcm.sample_rate;
    let sr_code: u8 = match sr {
        48_000 => 0x0A,
        44_100 => 0x09,
        32_000 => 0x07,
        _ if sr <= 65_535 => 0x0D,
        _ => 0x00,
    };

    let mut encoded_frames: Vec<Vec<u8>> = Vec::new();
    let mut min_block = u16::MAX;
    let mut max_block = 0u16;
    let mut min_frame = u32::MAX;
    let mut max_frame = 0u32;

    let mut offset = 0usize;
    let mut frame_no = 0u64;
    while offset < total_samples {
        let count = (total_samples - offset).min(BLOCK_SIZE);
        min_block = min_block.min(count as u16);
        max_block = max_block.max(count as u16);

        let mut frame = Vec::with_capacity(32 + count * channels * 2);
        frame.push(0xFF);
        frame.push(0xF8);
        frame.push(0x70 | sr_code);
        let ch_code = ((channels - 1) as u8) & 0x07;
        frame.push((ch_code << 4) | (0b100 << 1)); // 16-bit PCM
        write_flac_utf8(&mut frame, frame_no);
        frame.extend_from_slice(&((count - 1) as u16).to_be_bytes());
        if sr_code == 0x0D {
            frame.extend_from_slice(&(sr as u16).to_be_bytes());
        }
        let crc8 = chapter_flac_crc8(&frame);
        frame.push(crc8);

        // Verbatim 16-bit subframes (header 0x02 = 0 | 000001 | 0).
        for &ch in &order {
            frame.push(0x02);
            for sample in &pcm.planes[ch][offset..offset + count] {
                frame.extend_from_slice(&sample.to_be_bytes());
            }
        }
        let crc16 = chapter_flac_crc16(&frame);
        frame.extend_from_slice(&crc16.to_be_bytes());

        let flen = frame.len() as u32;
        min_frame = min_frame.min(flen);
        max_frame = max_frame.max(flen);
        encoded_frames.push(frame);
        offset += count;
        frame_no += 1;
    }

    let mut streaminfo = [0u8; 34];
    streaminfo[0..2].copy_from_slice(&min_block.to_be_bytes());
    streaminfo[2..4].copy_from_slice(&max_block.to_be_bytes());
    let min_f = min_frame.min(0xFF_FFFF);
    let max_f = max_frame.min(0xFF_FFFF);
    streaminfo[4..7].copy_from_slice(&min_f.to_be_bytes()[1..4]);
    streaminfo[7..10].copy_from_slice(&max_f.to_be_bytes()[1..4]);
    let total_u64 = total_samples as u64;
    let packed = ((sr & 0xF_FFFF) << 12)
        | (((channels as u32 - 1) & 0x07) << 9)
        | ((15u32 & 0x1F) << 4)
        | (((total_u64 >> 32) & 0x0F) as u32);
    streaminfo[10..14].copy_from_slice(&packed.to_be_bytes());
    streaminfo[14..18].copy_from_slice(&(total_u64 as u32).to_be_bytes());

    let total_bytes: usize = 4 + 4 + 34 + encoded_frames.iter().map(Vec::len).sum::<usize>();
    let mut out = Vec::with_capacity(total_bytes);
    out.extend_from_slice(b"fLaC");
    out.extend_from_slice(&[0x80, 0x00, 0x00, 34]);
    out.extend_from_slice(&streaminfo);
    for frame in encoded_frames {
        out.extend_from_slice(&frame);
    }
    fs::write(output, &out).msg()?;
    Ok(out.len() as u64)
}

fn write_chapter_m4a(output: &Path, pcm: &crate::media_pipeline::ac3::Ac3Pcm) -> R<u64> {
    use crate::media_pipeline::aac::{AacEncoder, AacPcmStream};
    use crate::media_pipeline::mp4::write_m4a_aac;

    let channels = pcm.channels;
    if !matches!(channels, 1 | 2 | 6) {
        return Err(format!(
            "Cannot encode {channels}-channel chapter audio as AAC-LC M4A (supported channel layouts: 1, 2, or 6)"
        ));
    }
    let frames = pcm.planes.first().map_or(0, Vec::len);
    if frames == 0 || pcm.planes.len() != channels {
        return Err("Decoded chapter audio contains no PCM samples".into());
    }
    let order = ac3_channel_order(channels);
    let mut interleaved = Vec::with_capacity(frames * channels);
    for i in 0..frames {
        for &ch in &order {
            interleaved.push(pcm.planes[ch][i]);
        }
    }
    let encoder = AacEncoder::new(pcm.sample_rate, channels as u16, 192);
    let asc = encoder.audio_specific_config();
    let mut stream = AacPcmStream::new(encoder);
    let mut packets = stream.push(&interleaved);
    packets.extend(stream.finish());
    let raw_frames: Vec<Vec<u8>> = packets.into_iter().map(|p| p.data).collect();
    write_m4a_aac(output, pcm.sample_rate, channels as u16, asc, 1024, &raw_frames)
}

/// Take the sound of one chapter out of the sound of a ripped title.
///
/// The sound of a title is a run of Dolby frames. A chapter begins and ends
/// inside a frame, so the frames that carry the chapter are kept whole and
/// the parts of the frames that belong to the neighbouring chapters are left
/// out. The output format is selected strictly from the extension of `output`
/// (`.ac3`, `.wav`, `.flac`, or `.m4a`); any other extension is refused
/// before any file is created.
pub fn extract_chapter_audio(
    program: &Path,
    output: &Path,
    start_ms: u64,
    end_ms: u64,
) -> R<ChapterAudio> {
    use std::io::{Seek, SeekFrom};
    let format = resolve_chapter_audio_format(output)?;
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
    let span = (to - from) as usize;
    let mut ac3_bytes = vec![0u8; span];
    file.seek(SeekFrom::Start(from)).msg()?;
    file.read_exact(&mut ac3_bytes).msg()?;

    let bytes = match format {
        ChapterAudioFormat::Ac3 => {
            fs::write(output, &ac3_bytes).msg()?;
            ac3_bytes.len() as u64
        }
        ChapterAudioFormat::Wav => {
            let pcm = crate::media_pipeline::ac3::decode_pcm(&ac3_bytes)?;
            write_chapter_wav(output, &pcm)?
        }
        ChapterAudioFormat::Flac => {
            let pcm = crate::media_pipeline::ac3::decode_pcm(&ac3_bytes)?;
            write_chapter_flac(output, &pcm)?
        }
        ChapterAudioFormat::M4a => {
            let pcm = crate::media_pipeline::ac3::decode_pcm(&ac3_bytes)?;
            write_chapter_m4a(output, &pcm)?
        }
    };

    let frames = (to - from) / size;
    Ok(ChapterAudio {
        output: output.to_string_lossy().to_string(),
        start_ms,
        end_ms,
        audio_ms: frames * FRAME_MS,
        bytes,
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
