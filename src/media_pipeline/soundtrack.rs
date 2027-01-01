//! Replace audio in a finalized movie on the original presentation clock.
//! Retain all other streams, edit lists, sample descriptions, track defaults,
//! references and chapters. Unlike a cut, no presentation times are removed.
use super::*;

pub struct Replacement {
    pub spec: AudioTrackSpec,
    /// Packet data and channel frames, before conversion to the movie clock.
    pub packets: Vec<(Vec<u8>, u32)>,
}

impl Replacement {
    pub fn pcm(spec: AudioTrackSpec, samples: &[f64]) -> R<Self> {
        let AudioCodec::Pcm { depth } = spec.codec else {
            return Err("Expected PCM".into());
        };
        let channels = usize::from(spec.channels);
        if channels == 0 || !samples.len().is_multiple_of(channels) {
            return Err("Incomplete movie PCM frames".into());
        }
        let format = PcmFormat::output(depth);
        let packets = samples
            .chunks(4096 * channels)
            .map(|chunk| {
                let mut bytes = Vec::new();
                format.encode_f64(chunk, &mut bytes);
                (bytes, (chunk.len() / channels) as u32)
            })
            .collect();
        Ok(Self { spec, packets })
    }
}

fn clean_header(id: &[u8; 4], body: &[u8]) -> R<Vec<u8>> {
    let mut body = body.to_vec();
    let end = if body.first() == Some(&1) { 20 } else { 12 };
    body.get_mut(4..end).ok_or("Truncated movie clock")?.fill(0);
    Ok(box_wrap(id, &body))
}

fn container(id: &[u8; 4], body: &[u8], child: &[u8; 4], replacement: &[u8]) -> R<Vec<u8>> {
    let mut out = Vec::new();
    for (key, (a, b)) in boxes(body) {
        let data = &body[a..b];
        if &key == child {
            out.extend_from_slice(replacement);
        } else if matches!(&key, b"tkhd" | b"mdhd") {
            out.extend(clean_header(&key, data)?);
        } else if &key == b"hdlr" {
            out.extend(sanitize_hdlr(data));
        } else if !is_provenance_box(&key) {
            out.extend(box_wrap(&key, data));
        }
    }
    Ok(box_wrap(id, &out))
}

fn replacement_table(track: &Mp4Track, audio: &Replacement) -> R<Vec<u8>> {
    let rate = u64::from(audio.spec.sample_rate);
    if rate == 0 || track.timescale == 0 || audio.packets.is_empty() {
        return Err("Empty audio or missing track clock".into());
    }
    let mut frames = 0u64;
    let mut ticks = 0u64;
    let mut durations = Vec::with_capacity(audio.packets.len());
    let mut bytes = 0u64;
    for (packet, count) in &audio.packets {
        bytes += packet.len() as u64;
        frames += u64::from(*count);
        let until = (u128::from(frames) * u128::from(track.timescale) + u128::from(rate) / 2)
            / u128::from(rate);
        let until = u64::try_from(until).map_err(|_| "Audio clock overflow")?;
        let duration =
            u32::try_from(until - ticks).map_err(|_| "Audio packet duration overflow")?;
        if duration == 0 {
            return Err("Audio packet shorter than one clock tick".into());
        }
        durations.push(duration);
        ticks = until;
    }
    // A decoded final compressed packet may contain zero padding. Keep
    // exactly the declared source track duration in its original ticks.
    let last = durations.last_mut().unwrap();
    let previous = ticks - u64::from(*last);
    if track.duration_ticks <= previous || track.duration_ticks > ticks + 1 {
        return Err("Rendered audio does not cover the original track duration".into());
    }
    *last = u32::try_from(track.duration_ticks - previous)
        .map_err(|_| "Final packet duration overflow")?;
    let bps =
        ((u128::from(bytes) * 8 * u128::from(rate)) / u128::from(frames)).min(u128::from(u32::MAX));
    let mut table = soundtrack_audio_description(&audio.spec, bps as u32, &[]);
    table.extend(timing(b"stts", 0, durations.into_iter()));
    Ok(table)
}

pub fn write(
    source: &Path,
    output: File,
    brand: Mp4Brand,
    tracks: &[Mp4Track],
    mut replacement: impl FnMut(usize, &Mp4Track) -> R<Option<Replacement>>,
    check: impl Fn() -> R<()>,
) -> R<()> {
    let moov = top_level_box(source, b"moov")?;
    let traks: Vec<_> = boxes(&moov)
        .into_iter()
        .filter(|(id, _)| id == b"trak")
        .collect();
    if traks.len() != tracks.len() || find_box(&moov, b"mvex").is_some() {
        return Err("Soundtrack replacement needs complete, finalized tracks".into());
    }
    let mut header = clean_header(b"mvhd", required(&moov, b"mvhd")?)?;
    let mut reader = File::open(source).map_err(|e| e.to_string())?;
    let mut writer = BufWriter::new(output);
    let video_fourcc = tracks
        .iter()
        .find(|track| track.is_video())
        .and_then(|track| <[u8; 4]>::try_from(track.codec.as_bytes()).ok())
        .unwrap_or(*b"avc1");
    let ftyp = build_ftyp(brand, &video_fourcc);
    writer.write_all(&ftyp).map_err(|e| e.to_string())?;
    writer
        .write_all(b"\0\0\0\x01mdat\0\0\0\0\0\0\0\0")
        .map_err(|e| e.to_string())?;
    let mut offset = ftyp.len() as u64 + 16;
    let mut buffer = Vec::new();
    let mut number = 0;
    for (track, (_, (start, end))) in tracks.iter().zip(traks) {
        check()?;
        let trak = &moov[start..end];
        let media = required(trak, b"mdia")?;
        let info = required(media, b"minf")?;
        let table = required(info, b"stbl")?;
        let stsd = required(table, b"stsd")?;
        if stsd.get(4..8) != Some(&1u32.to_be_bytes()) || find_box(table, b"senc").is_some() {
            return Err("Movie track requires a single unprotected sample description".into());
        }
        let audio = if track.is_audio() {
            number += 1;
            replacement(number, track)?
        } else {
            None
        };
        let chunk = offset;
        let mut sizes = Vec::new();
        let mut packet = |data: &[u8]| -> R<()> {
            check()?;
            let len = u32::try_from(data.len()).map_err(|_| "Movie sample size overflow")?;
            writer.write_all(data).map_err(|e| e.to_string())?;
            sizes.push(len);
            offset = offset
                .checked_add(u64::from(len))
                .ok_or("Movie offset overflow")?;
            Ok(())
        };
        let mut tables = if let Some(audio) = audio {
            let tables = replacement_table(track, &audio)?;
            for (data, _) in audio.packets {
                packet(&data)?;
            }
            tables
        } else {
            let mut tables = sanitize_stsd(stsd, track.is_video())?;
            for (key, (a, b)) in boxes(table) {
                if matches!(
                    &key,
                    b"stts" | b"ctts" | b"stss" | b"sdtp" | b"cslg" | b"sgpd" | b"sbgp" | b"stps"
                ) {
                    tables.extend(box_wrap(&key, &table[a..b]));
                }
            }
            for index in 0..track.sizes.len() {
                read_sample_into(&mut reader, track, index, &mut buffer)?;
                sanitize_track_sample(track, &mut buffer, track.sizes.len() == 1)?;
                packet(&buffer)?;
            }
            tables
        };
        let count = u32::try_from(sizes.len()).map_err(|_| "Movie sample count overflow")?;
        tables.extend(write_stsc_single_chunk(count));
        tables.extend(write_stsz(&sizes));
        tables.extend(write_stco_or_co64(chunk, true));
        let minf = container(b"minf", info, b"stbl", &box_wrap(b"stbl", &tables))?;
        let mdia = container(b"mdia", media, b"minf", &minf)?;
        header.extend(container(b"trak", trak, b"mdia", &mdia)?);
    }
    if let Some(chapters) = find_box(&moov, b"udta").and_then(|u| find_box(u, b"chpl")) {
        header.extend(box_wrap(b"udta", &box_wrap(b"chpl", chapters)));
    }
    writer
        .write_all(&box_wrap(b"moov", &header))
        .map_err(|e| e.to_string())?;
    writer
        .seek(SeekFrom::Start(ftyp.len() as u64 + 8))
        .map_err(|e| e.to_string())?;
    writer
        .write_all(&(offset - ftyp.len() as u64).to_be_bytes())
        .map_err(|e| e.to_string())?;
    writer.flush().map_err(|e| e.to_string())
}
