//! Replace one presented waveform while retaining the original video clock,
//! composition order, sample descriptions, references and alternative tracks.
use super::*;
use disc_library::audio_codecs::alac::AlacStreamEncoder;

fn io(err: std::io::Error) -> String {
    format!("Movie storage: {err}")
}

/// Return the movie-time interval actually selected by a linear edit list.
/// Do not align hidden encoder priming samples or a discarded trailing edit.
pub fn presentation_span(moov: &[u8], index: usize, track: &Mp4Track) -> R<(f64, Option<f64>)> {
    let (_, (a, b)) = iter_boxes(moov)
        .filter(|(id, _)| id == b"trak")
        .nth(index)
        .ok_or("Missing movie track")?;
    let body = &moov[a..b];
    validate_source_elst(body)?;
    if track.movie_timescale == 0 || track.timescale == 0 {
        return Err("Invalid movie clock".into());
    }
    let scale = 1000. / track.movie_timescale as f64;
    let start = track.edit_delay_ticks as f64 * scale;
    let list = find_box(body, b"edts").and_then(|e| find_box(e, b"elst"));
    let end = if let Some(bytes) = list {
        let count = u32::from_be_bytes(bytes[4..8].try_into().unwrap()) as usize;
        let width = if bytes[0] == 1 { 20 } else { 12 };
        bytes[8..]
            .chunks_exact(width)
            .take(count)
            .last()
            .and_then(|edit| {
                let duration = if width == 20 {
                    u64::from_be_bytes(edit[..8].try_into().unwrap())
                } else {
                    u32::from_be_bytes(edit[..4].try_into().unwrap()) as u64
                };
                (duration != 0).then_some(start + duration as f64 * scale)
            })
    } else {
        None
    };
    Ok((start, end))
}

fn clock_header(id: &[u8; 4], original: &[u8]) -> R<Vec<u8>> {
    let mut body = original.to_vec();
    let end = if body.first() == Some(&1) { 20 } else { 12 };
    body.get_mut(4..end)
        .ok_or("Truncated movie clock header")?
        .fill(0);
    Ok(box_wrap(id, &body))
}

fn replace_child(
    original: &[u8],
    tag: &[u8; 4],
    field: &[u8; 4],
    value: &[u8],
    flatten: bool,
    track: &Mp4Track,
    frames: u64,
) -> R<Vec<u8>> {
    let mut body = Vec::new();
    for (id, (a, b)) in iter_boxes(original) {
        let part = &original[a..b];
        if &id == field {
            body.extend(value);
        } else if is_provenance_box(&id) || (flatten && &id == b"edts") {
            continue;
        } else if &id == b"hdlr" {
            body.extend(sanitize_hdlr(part));
        } else if &id == b"mdhd" && flatten {
            let mut header = part.to_vec();
            let pos = if part.first() == Some(&1) { 20 } else { 12 };
            header
                .get_mut(pos..pos + 4)
                .ok_or("Truncated sound header")?
                .copy_from_slice(&track.sample_rate.to_be_bytes());
            body.extend(timed_header(&id, &header, frames)?);
        } else if matches!(&id, b"mdhd" | b"tkhd") {
            body.extend(clock_header(&id, part)?);
        } else {
            body.extend(box_wrap(&id, part));
        }
    }
    Ok(box_wrap(tag, &body))
}

fn alac_description(t: &Mp4Track, cookie: &[u8]) -> Vec<u8> {
    let mut entry = vec![0; 28];
    entry[6..8].copy_from_slice(&1u16.to_be_bytes());
    entry[16..18].copy_from_slice(&t.channels.to_be_bytes());
    entry[18..20].copy_from_slice(&24u16.to_be_bytes());
    entry[24..28].copy_from_slice(&(t.sample_rate.min(65535) << 16).to_be_bytes());
    entry.extend(full_box(b"alac", 0, 0, cookie));
    let mut sd = 1u32.to_be_bytes().to_vec();
    sd.extend(box_wrap(b"alac", &entry));
    full_box(b"stsd", 0, 0, &sd)
}

fn sound_tables(
    out: &mut BufWriter<File>,
    t: &Mp4Track,
    stsd: &[u8],
    pcm: &[f64],
    offset: u64,
    check: &dyn Fn() -> R<()>,
) -> R<Vec<u8>> {
    let channels = t.channels as usize;
    if channels == 0 || t.sample_rate == 0 || pcm.is_empty() || pcm.len() % channels != 0 {
        return Err("Invalid replacement soundtrack".into());
    }
    let mut sizes = Vec::new();
    let mut durations = Vec::new();
    let mut packet = |bytes: &[u8], frames: u32| -> R<()> {
        sizes.push(u32::try_from(bytes.len()).map_err(|_| "Audio packet too large")?);
        durations.push(frames);
        out.write_all(bytes).map_err(io)
    };
    let mut tables = if let Some(format) = t.pcm {
        let mut bytes = Vec::new();
        for chunk in pcm.chunks(4096 * channels) {
            check()?;
            bytes.clear();
            format.encode_f64(chunk, &mut bytes);
            packet(&bytes, (chunk.len() / channels) as u32)?;
        }
        box_wrap(b"stsd", stsd)
    } else {
        // A corrected compressed stream is stored losslessly at 24 bits to
        // avoid another perceptual encode or any change of sample rate.
        let mut encoder = AlacStreamEncoder::new(t.sample_rate, channels)?;
        let mut data = Vec::new();
        for chunk in pcm.chunks(4096 * channels) {
            check()?;
            data.clear();
            data.extend(chunk.iter().map(|&s| s as f32));
            for (bytes, n) in encoder.push_f32(&data)? {
                packet(&bytes, n)?;
            }
        }
        if let Some((bytes, n)) = encoder.finish()? {
            packet(&bytes, n)?;
        }
        alac_description(t, &encoder.magic_cookie())
    };
    let count =
        u32::try_from(sizes.len()).map_err(|_| "Audio sample count exceeds container range")?;
    tables.extend(timing(b"stts", 0, durations.into_iter()));
    tables.extend(write_stsc_single_chunk(count));
    tables.extend(write_stsz(&sizes));
    tables.extend(write_stco_or_co64(offset, true));
    Ok(tables)
}

/// The caller owns the exclusive staging file. Rebuild media offsets and
/// sizes from the bytes written. Preserve every unrelated track in order,
/// including signed composition offsets, edit lists, keyframes and captions.
pub fn replace_soundtrack(
    source: &Path,
    output: File,
    tracks: &[Mp4Track],
    selected: usize,
    pcm: &[f64],
    check: &dyn Fn() -> R<()>,
) -> R<()> {
    let moov = top_level_box_budgeted(source, b"moov", false)?;
    let raw: Vec<_> = iter_boxes(&moov).filter(|(id, _)| id == b"trak").collect();
    if raw.len() != tracks.len()
        || !tracks.get(selected).is_some_and(Mp4Track::is_audio)
        || find_box(&moov, b"mvex").is_some()
    {
        return Err("A finalized movie with complete tracks is required".into());
    }
    let mut input = File::open(source).map_err(io)?;
    let mut out = BufWriter::new(output);
    let ftyp = box_wrap(b"ftyp", &top_level_box(source, b"ftyp")?);
    out.write_all(&ftyp).map_err(io)?;
    out.write_all(b"\0\0\0\x01mdat\0\0\0\0\0\0\0\0")
        .map_err(io)?;
    let mut header = clock_header(b"mvhd", required(&moov, b"mvhd")?)?;
    let mut sample = Vec::new();
    for (index, (t, (_, (a, b)))) in tracks.iter().zip(raw).enumerate() {
        check()?;
        let track = &moov[a..b];
        let mdia = required(track, b"mdia")?;
        let minf = required(mdia, b"minf")?;
        let stbl = required(minf, b"stbl")?;
        let stsd = required(stbl, b"stsd")?;
        if stsd.get(4..8) != Some(&1u32.to_be_bytes()) || find_box(stbl, b"senc").is_some() {
            return Err("Audio correction requires one clear description per track".into());
        }
        let offset = out.stream_position().map_err(io)?;
        let selected = index == selected;
        let frames = (pcm.len() / usize::from(t.channels.max(1))) as u64;
        let tables = if selected {
            sound_tables(&mut out, t, stsd, pcm, offset, check)?
        } else {
            let mut sizes = Vec::with_capacity(t.sizes.len());
            for i in 0..t.sizes.len() {
                if i % 128 == 0 {
                    check()?;
                }
                read_sample_into(&mut input, t, i, &mut sample)?;
                sanitize_track_sample(t, &mut sample)?;
                sizes.push(u32::try_from(sample.len()).map_err(|_| "Packet size overflow")?);
                out.write_all(&sample).map_err(io)?;
            }
            let mut tables = sanitize_stsd(stsd, t.is_video())?;
            for (id, (a, b)) in iter_boxes(stbl) {
                if !matches!(
                    &id,
                    b"stsd" | b"stsz" | b"stz2" | b"stco" | b"co64" | b"stsc"
                ) && !is_provenance_box(&id)
                {
                    tables.extend(box_wrap(&id, &stbl[a..b]));
                }
            }
            tables.extend(write_stsc_single_chunk(sizes.len() as u32));
            tables.extend(write_stsz(&sizes));
            tables.extend(write_stco_or_co64(offset, true));
            tables
        };
        let info = replace_child(
            minf,
            b"minf",
            b"stbl",
            &box_wrap(b"stbl", &tables),
            selected,
            t,
            frames,
        )?;
        let media = replace_child(mdia, b"mdia", b"minf", &info, selected, t, frames)?;
        header.extend(replace_child(
            track, b"trak", b"mdia", &media, selected, t, frames,
        )?);
    }
    let title = read_mp4_title(source)?
        .filter(|s| !looks_like_provenance(s))
        .unwrap_or_default();
    let chapters = find_box(&moov, b"udta")
        .and_then(|v| find_box(v, b"chpl"))
        .map(|c| box_wrap(b"chpl", c));
    if !title.is_empty() || chapters.is_some() {
        header.extend(rebuild_udta_with_title(chapters.as_deref(), &title, 0, 0));
    }
    let end = out.stream_position().map_err(io)?;
    let movie = box_wrap(b"moov", &header);
    verify_clean_metadata(&[ftyp.as_slice(), movie.as_slice()].concat())?;
    out.write_all(&movie).map_err(io)?;
    out.seek(SeekFrom::Start(ftyp.len() as u64 + 8))
        .map_err(io)?;
    out.write_all(&(end - ftyp.len() as u64).to_be_bytes())
        .map_err(io)?;
    out.flush().map_err(io)?;
    out.get_ref().sync_all().map_err(io)
}
