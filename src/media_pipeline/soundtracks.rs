//! Replace sound in a finalized movie without rebuilding the presentation
//! timeline. Preserve edit lists, composition times, track references, color,
//! subtitles and chapters. Only sample storage and edited audio tables change.
use super::*;
use disc_library::audio_codecs::alac::AlacStreamEncoder;

type Store<'a> = dyn FnMut(&[f32], Option<&[f64]>, u32, usize) -> R<()> + 'a;

fn playback_box(id: &[u8; 4], body: &[u8]) -> R<Vec<u8>> {
    match id {
        b"mvhd" | b"tkhd" | b"mdhd" => {
            let mut header = body.to_vec();
            let end = if body.first() == Some(&1) { 20 } else { 12 };
            header
                .get_mut(4..end)
                .ok_or("Truncated movie header")?
                .fill(0);
            Ok(box_wrap(id, &header))
        }
        b"hdlr" => Ok(sanitize_hdlr(body)),
        b"udta" => Ok(find_box(body, b"chpl")
            .map(|chapters| box_wrap(id, &box_wrap(b"chpl", chapters)))
            .unwrap_or_default()),
        _ if is_provenance_box(id) => Ok(Vec::new()),
        _ => Ok(box_wrap(id, body)),
    }
}

fn replace_child(body: &[u8], child: &[u8; 4], replacement: &[u8]) -> R<Vec<u8>> {
    let mut out = Vec::new();
    for (id, (start, end)) in iter_boxes(body) {
        if &id == child {
            out.extend(box_wrap(child, replacement));
        } else {
            out.extend(playback_box(&id, &body[start..end])?);
        }
    }
    Ok(out)
}

fn layout(tables: &mut Vec<u8>, sizes: &[u32], offset: u64) -> R<()> {
    if sizes.is_empty() {
        return Err("Empty movie track".into());
    }
    let count = u32::try_from(sizes.len()).map_err(|_| "Movie sample count overflow")?;
    tables.extend(write_stsc_single_chunk(count));
    tables.extend(write_stsz(sizes));
    tables.extend(write_stco_or_co64(offset, true));
    Ok(())
}

// Keep existing PCM depth and byte order. For compressed sources a lossless
// packet stream avoids a second encoder delay or a padded final frame.
fn edited_tables(
    writer: &mut BufWriter<File>,
    track: &Mp4Track,
    original: &[u8],
    offset: u64,
    samples: &[f32],
    exact: Option<&[f64]>,
    rate: u32,
    channels: usize,
    check: &impl Fn() -> R<()>,
) -> R<Vec<u8>> {
    if rate != track.sample_rate
        || channels != usize::from(track.channels)
        || channels == 0
        || rate == 0
        || !samples.len().is_multiple_of(channels)
    {
        return Err("Decoded sound differs from the movie layout".into());
    }
    if let Some(format) = track.pcm {
        let mut encoded = Vec::new();
        let mut total = 0u64;
        for (i, block) in samples.chunks(4096 * channels).enumerate() {
            check()?;
            encoded.clear();
            if let Some(exact) = exact {
                let start = i * 4096 * channels;
                format.encode_f64(
                    exact
                        .get(start..start + block.len())
                        .ok_or("Short PCM track")?,
                    &mut encoded,
                );
            } else {
                format.encode(block, &mut encoded);
            }
            writer.write_all(&encoded).map_err(|e| e.to_string())?;
            total += encoded.len() as u64;
        }
        if total != track.sizes.iter().map(|&n| u64::from(n)).sum::<u64>() {
            return Err("PCM frame count changed".into());
        }
        return copied_tables(original, track, &track.sizes, offset);
    }
    let mut encoder = AlacStreamEncoder::new(rate, channels)?;
    let mut sizes = Vec::new();
    let mut durations = Vec::new();
    let mut frames = 0u64;
    let mut ticks = 0u64;
    let mut packet = |(bytes, n): (Vec<u8>, u32)| -> R<()> {
        writer.write_all(&bytes).map_err(|e| e.to_string())?;
        sizes.push(u32::try_from(bytes.len()).map_err(|_| "Audio packet too large")?);
        frames += u64::from(n);
        let end = (u128::from(frames) * u128::from(track.timescale) + u128::from(rate / 2))
            / u128::from(rate);
        let next = u64::try_from(end).map_err(|_| "Audio duration overflow")?;
        durations.push(u32::try_from(next - ticks).map_err(|_| "Audio packet duration overflow")?);
        ticks = next;
        Ok(())
    };
    for block in samples.chunks(4096 * channels) {
        check()?;
        for data in encoder.push_f32(block)? {
            packet(data)?;
        }
    }
    if let Some(data) = encoder.finish()? {
        packet(data)?;
    }
    if ticks != track.duration_ticks || durations.contains(&0) {
        return Err(format!(
            "Decoded audio occupies {ticks} ticks, expected {} on the movie clock",
            track.duration_ticks
        ));
    }
    let cookie = encoder.magic_cookie();
    let mut tables = audio_description(
        b"alac",
        track.channels,
        u16::from(cookie[5]),
        rate,
        &full_box(b"alac", 0, 0, &cookie),
    );
    tables.extend(timing(b"stts", 0, durations.into_iter()));
    layout(&mut tables, &sizes, offset)?;
    Ok(tables)
}

fn copied_tables(original: &[u8], track: &Mp4Track, sizes: &[u32], offset: u64) -> R<Vec<u8>> {
    let mut tables = Vec::new();
    for (id, (a, b)) in iter_boxes(original) {
        match &id {
            b"stco" | b"co64" | b"stsc" | b"stsz" | b"stz2" => {}
            b"stsd" => tables.extend(sanitize_stsd(&original[a..b], track.is_video())?),
            _ => tables.extend(playback_box(&id, &original[a..b])?),
        }
    }
    layout(&mut tables, sizes, offset)?;
    Ok(tables)
}

/// Call the editor once per audio track in container order. It may stream
/// the edited samples to the supplied sink, or leave the track untouched.
pub fn write(
    source: &Path,
    output: File,
    brand: Mp4Brand,
    tracks: &[Mp4Track],
    check: impl Fn() -> R<()>,
    mut edit: impl FnMut(usize, &mut Store<'_>) -> R<bool>,
) -> R<()> {
    let moov = top_level_box(source, b"moov")?;
    if find_box(&moov, b"mvex").is_some()
        || iter_boxes(&moov).filter(|(id, _)| id == b"trak").count() != tracks.len()
    {
        return Err("Soundtrack editing needs complete movie track tables".into());
    }
    let mut reader = File::open(source).map_err(|e| e.to_string())?;
    let mut writer = BufWriter::new(output);
    let video_fourcc = tracks
        .iter()
        .find(|track| track.is_video())
        .and_then(|track| <[u8; 4]>::try_from(track.codec.as_bytes()).ok())
        .unwrap_or(*b"avc1");
    let mut ftyp = build_ftyp(brand, &video_fourcc);
    if let Ok(original) = top_level_box(source, b"ftyp") {
        if original.get(..4) == ftyp.get(8..12) {
            ftyp = box_wrap(b"ftyp", &original);
        }
    }
    writer.write_all(&ftyp).map_err(|e| e.to_string())?;
    writer
        .write_all(b"\0\0\0\x01mdat\0\0\0\0\0\0\0\0")
        .map_err(|e| e.to_string())?;
    let mut header = Vec::new();
    let mut stream = tracks.iter();
    let mut audio = 0;
    let mut sample = Vec::new();
    for (id, (a, b)) in iter_boxes(&moov) {
        let body = &moov[a..b];
        if &id != b"trak" {
            header.extend(playback_box(&id, body)?);
            continue;
        }
        check()?;
        let track = stream.next().ok_or("Missing movie track")?;
        let media = required(body, b"mdia")?;
        let info = required(media, b"minf")?;
        let original = required(info, b"stbl")?;
        if required(original, b"stsd")?.get(4..8) != Some(&1u32.to_be_bytes())
            || find_box(original, b"senc").is_some()
        {
            return Err("Cannot edit protected or changing sample descriptions".into());
        }
        let offset = writer.stream_position().map_err(|e| e.to_string())?;
        let mut replacement = None;
        if track.is_audio() {
            let changed = edit(audio, &mut |samples, exact, rate, channels| {
                replacement = Some(edited_tables(
                    &mut writer,
                    track,
                    original,
                    offset,
                    samples,
                    exact,
                    rate,
                    channels,
                    &check,
                )?);
                Ok(())
            })?;
            if changed != replacement.is_some() {
                return Err("Missing edited audio samples".into());
            }
            audio += 1;
        }
        let tables = if let Some(tables) = replacement {
            tables
        } else {
            let mut sizes = Vec::with_capacity(track.sizes.len());
            for index in 0..track.sizes.len() {
                check()?;
                read_sample_into(&mut reader, track, index, &mut sample)?;
                if track.is_video() {
                    sanitize_track_sample(track, &mut sample, track.sizes.len() == 1)?;
                }
                sizes.push(u32::try_from(sample.len()).map_err(|_| "Movie sample too large")?);
                writer.write_all(&sample).map_err(|e| e.to_string())?;
            }
            copied_tables(original, track, &sizes, offset)?
        };
        let info = replace_child(info, b"stbl", &tables)?;
        let media = replace_child(media, b"minf", &info)?;
        header.extend(box_wrap(b"trak", &replace_child(body, b"mdia", &media)?));
    }
    let length = writer.stream_position().map_err(|e| e.to_string())? - ftyp.len() as u64;
    writer
        .write_all(&box_wrap(b"moov", &header))
        .map_err(|e| e.to_string())?;
    writer
        .seek(SeekFrom::Start(ftyp.len() as u64 + 8))
        .map_err(|e| e.to_string())?;
    writer
        .write_all(&length.to_be_bytes())
        .map_err(|e| e.to_string())?;
    writer.flush().map_err(|e| e.to_string())
}
