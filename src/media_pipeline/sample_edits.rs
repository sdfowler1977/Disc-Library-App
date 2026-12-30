//! Lossless selection of decode-order samples from a finalized movie.
//! Keep playback sample descriptions (codec private data, colour, subtitle
//! styles/palettes, and geometry) while stripping non-playback sample metadata
//! (such as encoder SEI signatures), provenance boxes, and authoring dates.
//! Rebuild tables, offsets, edit lists, durations and chapter data on the new
//! clock, then verify the finished output.
use super::super::h264::{
    strip_non_playback_sei_with_len_size, verify_avcc_sample_clean_with_len_size,
};
use super::super::metadata::{looks_like_provenance, FORBIDDEN_MP4_BOXES};
use super::*;
use disc_library::interchange_atoms::{write_chpl, Chapter};

/// One output sample for an MP4 track copy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SampleEntry {
    /// Copy sample `index` from the source track, optionally overriding its
    /// `stts` duration (used when trimming subtitle intervals across cuts).
    Copy { index: usize, duration: Option<u32> },
    /// Write a synthetic sample payload (such as a 2-byte clear subtitle
    /// sample when every cue on a subtitle track was removed by cuts).
    Synthetic { data: Vec<u8>, duration: u32 },
}

/// Sample selection and recomputed `elst` timing for one MP4 track.
#[derive(Clone, Debug)]
pub struct TrackEdit {
    pub samples: Vec<SampleEntry>,
    /// Recomputed `elst` media start in track timescale ticks.
    pub media_start: u64,
    /// Recomputed `elst` empty-edit delay in movie timescale ticks (`mvhd`).
    pub delay_movie: u64,
}

fn required<'a>(data: &'a [u8], id: &[u8; 4]) -> R<&'a [u8]> {
    find_box(data, id).ok_or_else(|| format!("Missing {} in movie", String::from_utf8_lossy(id)))
}

fn avcc_nal_length_size(avcc: &[u8]) -> usize {
    avcc.get(4)
        .map(|b| usize::from(b & 0x03) + 1)
        .unwrap_or(4)
}

fn hvcc_nal_length_size(hvcc: &[u8]) -> usize {
    hvcc.get(21)
        .map(|b| usize::from(b & 0x03) + 1)
        .unwrap_or(4)
}

fn ebsp_to_rbsp(ebsp: &[u8]) -> Vec<u8> {
    let mut rbsp = Vec::with_capacity(ebsp.len());
    let mut i = 0usize;
    while i < ebsp.len() {
        if i + 2 < ebsp.len() && ebsp[i] == 0 && ebsp[i + 1] == 0 && ebsp[i + 2] == 3 {
            rbsp.push(0);
            rbsp.push(0);
            i += 3;
        } else {
            rbsp.push(ebsp[i]);
            i += 1;
        }
    }
    rbsp
}

fn rbsp_to_ebsp_with_header(header: &[u8], rbsp: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(header.len() + rbsp.len() + 8);
    out.extend_from_slice(header);
    let mut zeros = 0usize;
    for &b in rbsp {
        if zeros >= 2 && b <= 3 {
            out.push(0x03);
            zeros = 0;
        }
        out.push(b);
        zeros = if b == 0 { zeros + 1 } else { 0 };
    }
    out
}

fn parse_len_prefixed_nals(sample: &[u8], nal_length_size: usize) -> R<Vec<&[u8]>> {
    if !(1..=4).contains(&nal_length_size) {
        return Err(format!("Invalid NAL length size {nal_length_size}"));
    }
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < sample.len() {
        if pos + nal_length_size > sample.len() {
            return Err("Truncated NAL length prefix in video sample".into());
        }
        let mut len = 0usize;
        for &b in &sample[pos..pos + nal_length_size] {
            len = (len << 8) | usize::from(b);
        }
        pos += nal_length_size;
        if len == 0 || pos + len > sample.len() {
            return Err("Invalid or truncated NAL unit in video sample".into());
        }
        out.push(&sample[pos..pos + len]);
        pos += len;
    }
    if out.is_empty() {
        return Err("The video sample carries no NAL unit".into());
    }
    Ok(out)
}

fn write_len_prefixed_nal(out: &mut Vec<u8>, nal: &[u8], nal_length_size: usize) -> R<()> {
    let max_len = if nal_length_size == 4 {
        u32::MAX as usize
    } else {
        (1usize << (nal_length_size * 8)) - 1
    };
    if nal.is_empty() || nal.len() > max_len {
        return Err("NAL unit length exceeds length prefix range".into());
    }
    let be = (nal.len() as u32).to_be_bytes();
    out.extend_from_slice(&be[4 - nal_length_size..]);
    out.extend_from_slice(nal);
    Ok(())
}

fn parse_hevc_sei_messages(nal: &[u8]) -> Option<Vec<(u32, Vec<u8>)>> {
    if nal.len() < 3 {
        return None;
    }
    let rbsp = ebsp_to_rbsp(&nal[2..]);
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < rbsp.len() {
        if rbsp[pos] == 0x80 && rbsp[pos + 1..].iter().all(|&b| b == 0) {
            break;
        }
        let mut payload_type = 0u32;
        while pos < rbsp.len() && rbsp[pos] == 0xFF {
            payload_type = payload_type.checked_add(255)?;
            pos += 1;
        }
        let &last_type = rbsp.get(pos)?;
        payload_type = payload_type.checked_add(u32::from(last_type))?;
        pos += 1;

        let mut payload_size = 0usize;
        while pos < rbsp.len() && rbsp[pos] == 0xFF {
            payload_size = payload_size.checked_add(255)?;
            pos += 1;
        }
        let &last_size = rbsp.get(pos)?;
        payload_size = payload_size.checked_add(usize::from(last_size))?;
        pos += 1;

        let end = pos.checked_add(payload_size)?;
        if end > rbsp.len() {
            return None;
        }
        out.push((payload_type, rbsp[pos..end].to_vec()));
        pos = end;
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

fn strip_hevc_non_playback_sei_with_len_size(sample: &[u8], nal_length_size: usize) -> R<Vec<u8>> {
    let nals = parse_len_prefixed_nals(sample, nal_length_size)?;
    let mut out = Vec::with_capacity(sample.len());
    for nal in nals {
        if nal.len() < 2 {
            return Err("Truncated HEVC NAL header in video sample".into());
        }
        let nal_type = (nal[0] >> 1) & 0x3F;
        if nal_type != 39 && nal_type != 40 {
            write_len_prefixed_nal(&mut out, nal, nal_length_size)?;
            continue;
        }
        let Some(messages) = parse_hevc_sei_messages(nal) else {
            continue;
        };
        if messages.iter().all(|(ptype, _)| *ptype != 5) {
            write_len_prefixed_nal(&mut out, nal, nal_length_size)?;
        } else {
            let kept: Vec<(u32, Vec<u8>)> = messages
                .into_iter()
                .filter(|(ptype, _)| *ptype != 5)
                .collect();
            if !kept.is_empty() {
                let mut rbsp = Vec::new();
                for (mut ptype, payload) in kept {
                    while ptype >= 255 {
                        rbsp.push(0xFF);
                        ptype -= 255;
                    }
                    rbsp.push(ptype as u8);
                    let mut psize = payload.len();
                    while psize >= 255 {
                        rbsp.push(0xFF);
                        psize -= 255;
                    }
                    rbsp.push(psize as u8);
                    rbsp.extend_from_slice(&payload);
                }
                rbsp.push(0x80);
                let rebuilt = rbsp_to_ebsp_with_header(&nal[..2], &rbsp);
                write_len_prefixed_nal(&mut out, &rebuilt, nal_length_size)?;
            }
        }
    }
    Ok(out)
}

fn verify_hevc_sample_clean_with_len_size(sample: &[u8], nal_length_size: usize) -> R<()> {
    let nals = parse_len_prefixed_nals(sample, nal_length_size)?;
    for nal in nals {
        if nal.len() < 2 {
            return Err("Truncated HEVC NAL header in video sample".into());
        }
        let nal_type = (nal[0] >> 1) & 0x3F;
        if nal_type == 39 || nal_type == 40 {
            let Some(messages) = parse_hevc_sei_messages(nal) else {
                return Err("Malformed HEVC SEI NAL unit in a production sample".into());
            };
            for (ptype, _) in messages {
                if ptype == 5 {
                    return Err(
                        "Forbidden unregistered user data SEI in a production HEVC sample".into(),
                    );
                }
            }
        }
    }
    Ok(())
}

fn sanitize_track_sample(t: &Mp4Track, buf: &mut Vec<u8>) -> R<()> {
    if t.is_video() && matches!(t.codec.as_str(), "avc1" | "avc3") {
        let nal_len_size = avcc_nal_length_size(&t.avcc_record);
        let cleaned = strip_non_playback_sei_with_len_size(buf, nal_len_size)?;
        verify_avcc_sample_clean_with_len_size(&cleaned, nal_len_size)?;
        *buf = cleaned;
    } else if t.is_video() && matches!(t.codec.as_str(), "hvc1" | "hev1") {
        let nal_len_size = hvcc_nal_length_size(&t.avcc_record);
        let cleaned = strip_hevc_non_playback_sei_with_len_size(buf, nal_len_size)?;
        verify_hevc_sample_clean_with_len_size(&cleaned, nal_len_size)?;
        *buf = cleaned;
    } else if t.is_audio() && t.codec == "mp4a" && t.audio_specific_config != [0, 0] {
        clean_aac_sample(buf)?;
    }
    Ok(())
}

fn verify_track_sample_clean(t: &Mp4Track, sample: &[u8]) -> R<()> {
    if t.is_video() && matches!(t.codec.as_str(), "avc1" | "avc3") {
        let nal_len_size = avcc_nal_length_size(&t.avcc_record);
        verify_avcc_sample_clean_with_len_size(sample, nal_len_size)
    } else if t.is_video() && matches!(t.codec.as_str(), "hvc1" | "hev1") {
        let nal_len_size = hvcc_nal_length_size(&t.avcc_record);
        verify_hevc_sample_clean_with_len_size(sample, nal_len_size)
    } else {
        Ok(())
    }
}

fn is_provenance_box(id: &[u8; 4]) -> bool {
    FORBIDDEN_MP4_BOXES.contains(&id) || matches!(id, b"udta" | b"meta")
}

fn sanitize_hdlr(body: &[u8]) -> Vec<u8> {
    if body.len() <= 24 {
        return box_wrap(b"hdlr", body);
    }
    let raw = &body[24..];
    let text_bytes = if let Some(&first) = raw.first() {
        let plen = usize::from(first);
        if plen > 0 && plen + 1 == raw.len() {
            &raw[1..1 + plen]
        } else {
            let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
            &raw[..end]
        }
    } else {
        raw
    };
    let name = String::from_utf8_lossy(text_bytes);
    if looks_like_provenance(&name) {
        let mut out = Vec::with_capacity(25);
        out.extend_from_slice(&body[..24]);
        out.push(0);
        box_wrap(b"hdlr", &out)
    } else {
        box_wrap(b"hdlr", body)
    }
}

fn sanitize_stsd(stsd: &[u8], is_video: bool) -> R<Vec<u8>> {
    if !is_video || stsd.len() < 16 {
        return Ok(box_wrap(b"stsd", stsd));
    }
    let Some((entry_id, (ea, eb))) = boxes(&stsd[8..]).into_iter().next() else {
        return Ok(box_wrap(b"stsd", stsd));
    };
    let entry_body = &stsd[8 + ea..8 + eb];
    if entry_body.len() < 78 {
        return Ok(box_wrap(b"stsd", stsd));
    }
    let mut fixed = entry_body[..78].to_vec();
    let comp = &fixed[42..74];
    let comp_len = usize::from(comp[0]).min(31);
    let pascal = String::from_utf8_lossy(&comp[1..1 + comp_len]);
    let raw_end = comp.iter().position(|&b| b == 0).unwrap_or(comp.len());
    let raw_str = String::from_utf8_lossy(&comp[..raw_end]);
    if looks_like_provenance(&pascal) || looks_like_provenance(&raw_str) {
        fixed[42..74].fill(0);
    }
    let mut children = Vec::with_capacity(entry_body.len().saturating_sub(78));
    for (cid, (ca, cb)) in boxes(&entry_body[78..]) {
        if is_provenance_box(&cid) {
            continue;
        }
        children.extend(box_wrap(&cid, &entry_body[78 + ca..78 + cb]));
    }
    let mut new_entry = fixed;
    new_entry.extend(children);
    let mut out = stsd[..8].to_vec();
    out.extend(box_wrap(&entry_id, &new_entry));
    Ok(box_wrap(b"stsd", &out))
}

fn timed_header(id: &[u8; 4], bytes: &[u8], duration: u64) -> R<Vec<u8>> {
    let mut body = bytes.to_vec();
    let wide = body.first() == Some(&1);
    let pos = if wide { 24 } else { 16 } + if id == b"tkhd" { 4 } else { 0 };
    let width = if wide { 8 } else { 4 };
    if !wide && duration > u32::MAX as u64 {
        return Err("Duration exceeds the source clock".into());
    }
    body.get_mut(pos..pos + width)
        .ok_or("Truncated movie header")?
        .copy_from_slice(&duration.to_be_bytes()[8 - width..]);
    // No creation or modification dates on the derivative.
    body[4..if wide { 20 } else { 12 }].fill(0);
    Ok(box_wrap(id, &body))
}

fn write_stsz(sizes: &[u32]) -> Vec<u8> {
    let mut body = Vec::with_capacity(8 + sizes.len() * 4);
    body.extend_from_slice(&0u32.to_be_bytes());
    body.extend_from_slice(&(sizes.len() as u32).to_be_bytes());
    for &sz in sizes {
        body.extend_from_slice(&sz.to_be_bytes());
    }
    full_box(b"stsz", 0, 0, &body)
}

fn timing(id: &[u8; 4], version: u8, values: impl Iterator<Item = u32>) -> Vec<u8> {
    let mut body = vec![0; 4];
    let mut prev = None;
    let mut count = 0u32;
    for value in values {
        if prev != Some(value) {
            if let Some(last) = prev {
                body.extend(count.to_be_bytes());
                body.extend(u32::to_be_bytes(last));
            }
            prev = Some(value);
            count = 0;
        }
        count += 1;
    }
    if let Some(last) = prev {
        body.extend(count.to_be_bytes());
        body.extend(last.to_be_bytes());
    }
    let runs = ((body.len() - 4) / 8) as u32;
    body[..4].copy_from_slice(&runs.to_be_bytes());
    full_box(id, version, 0, &body)
}

/// Validate that a source `edts`/`elst` box (if present) represents a single
/// linear media edit (optionally preceded by one or more empty edits at 1.0x
/// rate) rather than a multi-segment non-linear edit list.
fn validate_source_elst(trak: &[u8]) -> R<()> {
    let Some(edts) = find_box(trak, b"edts") else {
        return Ok(());
    };
    let list = required(edts, b"elst")?;
    let count = u32::from_be_bytes(
        list.get(4..8)
            .ok_or("Invalid edit list")?
            .try_into()
            .unwrap(),
    ) as usize;
    if count == 0 {
        return Ok(());
    }
    let width = match list[0] {
        0 => 12,
        1 => 20,
        _ => return Err("Unsupported edit list version".into()),
    };
    let payload = list.get(8..).ok_or("Truncated edit list")?;
    if payload.len() < count * width {
        return Err("Truncated edit list".into());
    }
    let mut saw_media = false;
    for entry in payload.chunks_exact(width).take(count) {
        let (media_time, rate) = if width == 12 {
            (
                i64::from(i32::from_be_bytes(entry[4..8].try_into().unwrap())),
                u32::from_be_bytes(entry[8..12].try_into().unwrap()),
            )
        } else {
            (
                i64::from_be_bytes(entry[8..16].try_into().unwrap()),
                u32::from_be_bytes(entry[16..20].try_into().unwrap()),
            )
        };
        if media_time < 0 {
            if saw_media {
                return Err(
                    "Multiple source edits require a flattened movie before sample copying".into(),
                );
            }
        } else {
            if saw_media || rate != 0x0001_0000 {
                return Err(
                    "Multiple source edits require a flattened movie before sample copying".into(),
                );
            }
            saw_media = true;
        }
    }
    if !saw_media {
        return Err("Multiple source edits require a flattened movie before sample copying".into());
    }
    Ok(())
}

fn entry_duration(t: &Mp4Track, entry: &SampleEntry) -> R<u32> {
    let d = match *entry {
        SampleEntry::Copy { index, duration } => duration.unwrap_or(t.sample_durations[index]),
        SampleEntry::Synthetic { duration, .. } => duration,
    };
    if d == 0 {
        return Err("Sample has zero duration".into());
    }
    Ok(d)
}

fn track_body(
    trak: &[u8],
    t: &Mp4Track,
    edit: &TrackEdit,
    actual_sizes: &[u32],
    offset: u64,
    movie_clock: u64,
) -> R<(Vec<u8>, u64)> {
    let mdia = required(trak, b"mdia")?;
    let minf = required(mdia, b"minf")?;
    let stbl = required(minf, b"stbl")?;
    let stsd = required(stbl, b"stsd")?;
    if stsd.get(4..8) != Some(&1u32.to_be_bytes()) || find_box(stbl, b"senc").is_some() {
        return Err("Sample changes or protected samples cannot be spliced".into());
    }
    if actual_sizes.len() != edit.samples.len() {
        return Err("Sanitized sample size table length mismatch".into());
    }
    validate_source_elst(trak)?;

    let mut durations = Vec::with_capacity(edit.samples.len());
    let mut ticks = 0u64;
    let mut max_cts_end = 0u64;
    let has_ctts = !t.composition_offsets.is_empty();
    if has_ctts && t.composition_offsets.len() != t.sizes.len() {
        return Err("Incomplete composition times".into());
    }
    for entry in &edit.samples {
        let d = entry_duration(t, entry)?;
        let ctts = if has_ctts {
            match *entry {
                SampleEntry::Copy { index, .. } => i128::from(t.composition_offsets[index]),
                SampleEntry::Synthetic { .. } => 0,
            }
        } else {
            0
        };
        let end = i128::from(ticks) + i128::from(d) + ctts;
        if end > 0 {
            let end_u64 = u64::try_from(end).map_err(|_| "Track composition overflow")?;
            max_cts_end = max_cts_end.max(end_u64);
        }
        durations.push(d);
        ticks = ticks
            .checked_add(u64::from(d))
            .ok_or("Track tick duration overflow")?;
    }

    let mut tables = sanitize_stsd(stsd, t.is_video())?;
    tables.extend(timing(b"stts", 0, durations.iter().copied()));
    if has_ctts {
        let ctts_vals: Vec<i64> = edit
            .samples
            .iter()
            .map(|entry| match *entry {
                SampleEntry::Copy { index, .. } => t.composition_offsets[index],
                SampleEntry::Synthetic { .. } => 0,
            })
            .collect();
        let has_negative = ctts_vals.iter().any(|&v| v < 0);
        let raw_vals: Vec<u32> = if has_negative {
            ctts_vals
                .into_iter()
                .map(|v| {
                    i32::try_from(v)
                        .map(|s| s as u32)
                        .map_err(|_| "Composition offset exceeds MP4 ctts signed 32-bit range".to_string())
                })
                .collect::<R<Vec<u32>>>()?
        } else {
            ctts_vals
                .into_iter()
                .map(|v| {
                    u32::try_from(v)
                        .map_err(|_| "Composition offset exceeds MP4 ctts unsigned 32-bit range".to_string())
                })
                .collect::<R<Vec<u32>>>()?
        };
        tables.extend(timing(b"ctts", u8::from(has_negative), raw_vals.into_iter()));
    }
    if !t.sync_samples.is_empty() {
        let mut sync = vec![0u8; 4];
        for (pos, entry) in edit.samples.iter().enumerate() {
            if let SampleEntry::Copy { index, .. } = *entry {
                if t.sync_samples.binary_search(&(index as u32 + 1)).is_ok() {
                    sync.extend((pos as u32 + 1).to_be_bytes());
                }
            }
        }
        let count = (sync.len() / 4 - 1) as u32;
        sync[..4].copy_from_slice(&count.to_be_bytes());
        tables.extend(full_box(b"stss", 0, 0, &sync));
    }
    tables.extend(write_stsc_single_chunk(edit.samples.len() as u32));
    tables.extend(write_stsz(actual_sizes));
    tables.extend(write_stco_or_co64(offset, true));

    let mut info = Vec::new();
    for (id, (a, b)) in boxes(minf) {
        if &id == b"stbl" {
            info.extend(box_wrap(b"stbl", &tables));
        } else if !is_provenance_box(&id) {
            info.extend(box_wrap(&id, &minf[a..b]));
        }
    }
    let mut media = Vec::new();
    for (id, (a, b)) in boxes(mdia) {
        if &id == b"mdhd" {
            media.extend(timed_header(b"mdhd", &mdia[a..b], ticks)?);
        } else if &id == b"hdlr" {
            media.extend(sanitize_hdlr(&mdia[a..b]));
        } else if &id == b"minf" {
            media.extend(box_wrap(b"minf", &info));
        } else if !is_provenance_box(&id) {
            media.extend(box_wrap(&id, &mdia[a..b]));
        }
    }

    let start = edit.media_start;
    let delay = edit.delay_movie;
    if start > i64::MAX as u64 {
        return Err("Edit media start exceeds MP4 range".into());
    }
    let end_ticks = if has_ctts { max_cts_end } else { ticks };
    let play_ticks = end_ticks
        .checked_sub(start)
        .ok_or("Edit removes the entire track")?;
    let scaled = (u128::from(play_ticks) * u128::from(movie_clock) + u128::from(t.timescale) / 2)
        / u128::from(t.timescale);
    let duration = u64::try_from(scaled).map_err(|_| "Track duration overflow")?;
    let duration = if play_ticks > 0 { duration.max(1) } else { 0 };
    let track_duration = duration.checked_add(delay).ok_or("Track delay overflow")?;
    let mut body = timed_header(b"tkhd", required(trak, b"tkhd")?, track_duration)?;
    if delay != 0 || start != 0 {
        let mut edits = (1 + u32::from(delay > 0)).to_be_bytes().to_vec();
        if delay > 0 {
            edits.extend(delay.to_be_bytes());
            edits.extend((-1i64).to_be_bytes());
            edits.extend(65536u32.to_be_bytes());
        }
        edits.extend(duration.to_be_bytes());
        edits.extend(start.to_be_bytes());
        edits.extend(65536u32.to_be_bytes());
        body.extend(box_wrap(b"edts", &full_box(b"elst", 1, 0, &edits)));
    }
    body.extend(box_wrap(b"mdia", &media));
    Ok((box_wrap(b"trak", &body), track_duration))
}

/// Samples are selected independently on each track's original time base, with
/// recomputed `elst` edit lists and optional duration overrides for trimmed
/// subtitle intervals. Non-playback sample metadata (such as H.264/HEVC
/// unregistered SEI and AAC leading fill padding) is stripped, every video
/// sample is validated against the playback-only rule, and `stsz`/`mdat` sizes
/// are rebuilt from the exact sanitized payloads. User-supplied chapters are
/// written into `chpl` without alteration. The caller owns publication and
/// supplies a newly created, empty file.
pub fn copy_selection(
    source: &Path,
    output: File,
    tracks: &[Mp4Track],
    edits: &[TrackEdit],
    chapters: &[Chapter],
) -> R<()> {
    let moov = top_level_box(source, b"moov")?;
    let original: Vec<_> = boxes(&moov)
        .into_iter()
        .filter(|(id, _)| id == b"trak")
        .collect();
    if tracks.len() != original.len()
        || tracks.len() != edits.len()
        || find_box(&moov, b"mvex").is_some()
    {
        return Err("Sample copying needs complete, finalized tracks".into());
    }
    let mvhd = required(&moov, b"mvhd")?;
    let at = if mvhd.first() == Some(&1) { 20 } else { 12 };
    let clock = u32::from_be_bytes(
        mvhd.get(at..at + 4)
            .ok_or("Missing movie timescale")?
            .try_into()
            .unwrap(),
    ) as u64;
    if clock == 0 {
        return Err("Invalid movie timescale".into());
    }

    // Validate track clocks, sample ordering, and video sync resume points upfront.
    for (t, edit) in tracks.iter().zip(edits) {
        if edit.samples.is_empty() {
            if t.is_subtitle() {
                continue;
            }
            return Err("Missing samples or invalid track clock".into());
        }
        if t.timescale == 0 || t.sizes.len() != t.sample_durations.len() {
            return Err("Missing samples or invalid track clock".into());
        }
        let mut prev_copy: Option<usize> = None;
        for (pos, entry) in edit.samples.iter().enumerate() {
            match entry {
                SampleEntry::Copy { index, duration } => {
                    if let Some(prev) = prev_copy {
                        if *index <= prev {
                            return Err("Missing samples or invalid track clock".into());
                        }
                    }
                    let _ = t.sizes.get(*index).ok_or("Invalid sample index")?;
                    if duration.is_some_and(|d| d == 0) || t.sample_durations[*index] == 0 {
                        return Err("Missing samples or invalid track clock".into());
                    }
                    if t.is_video()
                        && (pos == 0 || prev_copy != Some(index.wrapping_sub(1)))
                        && !t.sync_samples.is_empty()
                        && t.sync_samples.binary_search(&(*index as u32 + 1)).is_err()
                    {
                        return Err("Video must resume on a sync sample".into());
                    }
                    prev_copy = Some(*index);
                }
                SampleEntry::Synthetic { data, duration } => {
                    if !t.is_subtitle() || *duration == 0 {
                        return Err("Synthetic samples are only valid for subtitle tracks".into());
                    }
                    u32::try_from(data.len()).map_err(|_| "Movie size overflow")?;
                }
            }
        }
    }

    let mut reader = File::open(source).map_err(|e| e.to_string())?;
    let mut writer = BufWriter::new(output);
    let ftyp = box_wrap(b"ftyp", &top_level_box(source, b"ftyp")?);
    writer.write_all(&ftyp).map_err(|e| e.to_string())?;

    // Write a placeholder 64-bit extended `mdat` header; patch its exact
    // post-sanitization byte length once all track payloads have been written.
    let mdat_pos = ftyp.len() as u64;
    writer
        .write_all(b"\0\0\0\x01mdat")
        .map_err(|e| e.to_string())?;
    writer
        .write_all(&0u64.to_be_bytes())
        .map_err(|e| e.to_string())?;

    let mut offset = mdat_pos + 16;
    let mut bodies = Vec::new();
    let mut max_duration = 0;
    let mut buf = Vec::new();
    for ((t, edit), (_, (a, b))) in tracks.iter().zip(edits).zip(original) {
        if edit.samples.is_empty() && t.is_subtitle() {
            continue;
        }
        let track_offset = offset;
        let mut actual_sizes = Vec::with_capacity(edit.samples.len());
        for entry in &edit.samples {
            match entry {
                SampleEntry::Copy { index, .. } => {
                    read_sample_into(&mut reader, t, *index, &mut buf)?;
                    sanitize_track_sample(t, &mut buf)?;
                    let sz = u32::try_from(buf.len()).map_err(|_| "Movie size overflow")?;
                    writer.write_all(&buf).map_err(|e| e.to_string())?;
                    actual_sizes.push(sz);
                    offset = offset
                        .checked_add(u64::from(sz))
                        .ok_or("Movie size overflow")?;
                }
                SampleEntry::Synthetic { data, .. } => {
                    let sz = u32::try_from(data.len()).map_err(|_| "Movie size overflow")?;
                    writer.write_all(data).map_err(|e| e.to_string())?;
                    actual_sizes.push(sz);
                    offset = offset
                        .checked_add(u64::from(sz))
                        .ok_or("Movie size overflow")?;
                }
            }
        }
        let (trak, duration) =
            track_body(&moov[a..b], t, edit, &actual_sizes, track_offset, clock)?;
        max_duration = max_duration.max(duration);
        bodies.extend(trak);
    }

    let mut header = timed_header(b"mvhd", mvhd, max_duration)?;
    header.extend(bodies);

    // Verify container headers before appending user-supplied chapter titles
    // so explicit user chapter names are preserved while provenance is refused.
    let mut clean_header = ftyp;
    clean_header.extend_from_slice(&box_wrap(b"moov", &header));
    verify_clean_metadata(&clean_header)?;

    if !chapters.is_empty()
        && chapters.len() <= 255
        && chapters.iter().all(|c| c.label.len() <= 255)
    {
        header.extend(box_wrap(b"udta", &write_chpl(chapters)?));
    }
    writer
        .write_all(&box_wrap(b"moov", &header))
        .map_err(|e| e.to_string())?;
    writer.flush().map_err(|e| e.to_string())?;

    let mdat_size = offset
        .checked_sub(mdat_pos)
        .ok_or("Movie size underflow")?;
    let mut file = writer.into_inner().map_err(|e| e.to_string())?;
    file.seek(SeekFrom::Start(mdat_pos + 8))
        .map_err(|e| e.to_string())?;
    file.write_all(&mdat_size.to_be_bytes())
        .map_err(|e| e.to_string())?;
    file.flush().map_err(|e| e.to_string())
}

/// Re-read and verify a finished copied MP4 on disk:
/// 1. Sample tables parse cleanly and match `expected_counts`.
/// 2. Container metadata (`ftyp` + `moov` excluding user `chpl` chapters)
///    obeys the playback-only metadata rule.
/// 3. Every video sample resolves cleanly from `stsz`/`stco` and passes
///    playback-only NAL/SEI validation.
pub fn verify_copied_movie(path: &Path, expected_counts: &[usize]) -> R<()> {
    let delivered = read_tracks(path)?;
    if delivered.len() != expected_counts.len()
        || delivered
            .iter()
            .zip(expected_counts)
            .any(|(t, &count)| t.sizes.len() != count)
    {
        return Err("Incomplete copied movie".into());
    }

    let ftyp = top_level_box(path, b"ftyp")?;
    let moov = top_level_box(path, b"moov")?;
    let mut moov_without_chpl = Vec::with_capacity(moov.len());
    for (id, (a, b)) in boxes(&moov) {
        if &id == b"udta" {
            let children = boxes(&moov[a..b]);
            if !children.is_empty() && children.iter().all(|(cid, _)| cid == b"chpl") {
                continue;
            }
        }
        moov_without_chpl.extend(box_wrap(&id, &moov[a..b]));
    }
    let mut clean_header = box_wrap(b"ftyp", &ftyp);
    clean_header.extend(box_wrap(b"moov", &moov_without_chpl));
    verify_clean_metadata(&clean_header)?;

    let mut file = File::open(path).map_err(|e| e.to_string())?;
    let mut buf = Vec::new();
    for track in &delivered {
        if !track.is_video() {
            continue;
        }
        for idx in 0..track.sizes.len() {
            read_sample_into(&mut file, track, idx, &mut buf)?;
            verify_track_sample_clean(track, &buf)?;
        }
    }
    Ok(())
}

/// An equal-duration replacement for one physical audio track.
pub enum AudioSamples {
    Pcm(Vec<f64>),
    Packets(AudioTrackSpec, Vec<(Vec<u8>, u32)>),
}

// AAC's overlap buffer introduces a frame of decoder priming. Shift media
// offsets, including any pre-existing trims, without moving a presentation
// time. Empty edits stay empty. Emit wide offsets even on a narrow source.
fn primed_edits(trak: &[u8], priming: u64) -> R<Vec<u8>> {
    let mut entries = Vec::new();
    if let Some(edts) = find_box(trak, b"edts") {
        let list = required(edts, b"elst")?;
        let count = u32::from_be_bytes(
            list.get(4..8)
                .ok_or("Invalid edit list")?
                .try_into()
                .unwrap(),
        );
        let width = match list[0] {
            0 => 12,
            1 => 20,
            _ => return Err("Unsupported edit list version".into()),
        };
        if (list.len() - 8) / width < count as usize {
            return Err("Truncated edit list".into());
        }
        for entry in list[8..].chunks_exact(width).take(count as usize) {
            let (duration, offset) = if width == 12 {
                (
                    u64::from(u32::from_be_bytes(entry[..4].try_into().unwrap())),
                    i64::from(i32::from_be_bytes(entry[4..8].try_into().unwrap())),
                )
            } else {
                (
                    u64::from_be_bytes(entry[..8].try_into().unwrap()),
                    i64::from_be_bytes(entry[8..16].try_into().unwrap()),
                )
            };
            let offset = if offset < 0 {
                offset
            } else {
                offset
                    .checked_add_unsigned(priming)
                    .ok_or("Audio edit overflow")?
            };
            entries.extend(duration.to_be_bytes());
            entries.extend(offset.to_be_bytes());
            entries.extend(&entry[width - 4..]);
        }
    }
    if entries.is_empty() {
        let tkhd = required(trak, b"tkhd")?;
        let duration = if tkhd.first() == Some(&1) {
            u64::from_be_bytes(
                tkhd.get(28..36)
                    .ok_or("Invalid track duration")?
                    .try_into()
                    .unwrap(),
            )
        } else {
            u64::from(u32::from_be_bytes(
                tkhd.get(20..24)
                    .ok_or("Invalid track duration")?
                    .try_into()
                    .unwrap(),
            ))
        };
        entries.extend(duration.to_be_bytes());
        entries.extend(priming.to_be_bytes());
        entries.extend(0x00010000u32.to_be_bytes());
    }
    let mut list = ((entries.len() / 20) as u32).to_be_bytes().to_vec();
    list.extend(entries);
    Ok(box_wrap(b"edts", &full_box(b"elst", 1, 0, &list)))
}

// This edit keeps the original timeline, including non-integral composition
// offsets, variable frame durations, empty edits, priming and end trims.
fn soundtrack_header(
    container: &[u8],
    level: usize,
    table: &[u8],
    priming: u64,
    duration: u64,
) -> R<Vec<u8>> {
    let mut result = Vec::new();
    let child = [b"mdia", b"minf", b"stbl"][level];
    for (id, (a, b)) in iter_boxes(container) {
        let payload = &container[a..b];
        if &id == child {
            if level == 2 {
                result.extend(box_wrap(child, table));
            } else {
                result.extend(box_wrap(
                    child,
                    &soundtrack_header(payload, level + 1, table, priming, duration)?,
                ));
            }
        } else if priming > 0 && &id == b"edts" {
            continue;
        } else if priming > 0 && &id == b"mdhd" {
            result.extend(timed_header(&id, payload, duration)?);
        } else if &id == b"hdlr" {
            result.extend(sanitize_hdlr(payload));
        } else if matches!(&id, b"tkhd" | b"mdhd") {
            result.extend(undated_header(&id, payload)?);
            if &id == b"tkhd" && priming > 0 {
                result.extend(primed_edits(container, priming)?);
            }
        } else if !is_provenance_box(&id) {
            result.extend(box_wrap(&id, payload));
        }
    }
    Ok(result)
}

fn undated_header(id: &[u8; 4], payload: &[u8]) -> R<Vec<u8>> {
    let mut body = payload.to_vec();
    let end = if body.first() == Some(&1) { 20 } else { 12 };
    body.get_mut(4..end).ok_or("Truncated movie clock")?.fill(0);
    Ok(box_wrap(id, &body))
}

/// Preserve the picture, other soundtracks, chapters and subtitle samples
/// on their own clocks. Only the offsets and the selected sound sample
/// tables change. Pictures are streamed directly from the source.
pub fn replace_soundtracks(
    source: &Path,
    output: File,
    tracks: &[Mp4Track],
    mut replacements: Vec<Option<AudioSamples>>,
    check: impl Fn() -> R<()>,
) -> R<()> {
    let moov = top_level_box(source, b"moov")?;
    let original: Vec<_> = iter_boxes(&moov).filter(|(id, _)| id == b"trak").collect();
    if tracks.len() != original.len()
        || tracks.len() != replacements.len()
        || find_box(&moov, b"mvex").is_some()
    {
        return Err("Soundtrack edits need complete, finalized movie tracks".into());
    }
    let mut file = File::open(source).map_err(|e| e.to_string())?;
    let mut out = BufWriter::new(output);
    let ftyp = box_wrap(b"ftyp", &top_level_box(source, b"ftyp")?);
    let start = ftyp.len() as u64;
    out.write_all(&ftyp)
        .and_then(|_| out.write_all(b"\0\0\0\x01mdat\0\0\0\0\0\0\0\0"))
        .map_err(|e| e.to_string())?;
    let mut offset = start + 16;
    let mut header = undated_header(b"mvhd", required(&moov, b"mvhd")?)?;
    let mut buf = Vec::new();
    for ((track, (_, (a, b))), replacement) in
        tracks.iter().zip(original).zip(replacements.drain(..))
    {
        check()?;
        let trak = &moov[a..b];
        let stbl = required(required(required(trak, b"mdia")?, b"minf")?, b"stbl")?;
        let stsd = required(stbl, b"stsd")?;
        if stsd.get(4..8) != Some(&1u32.to_be_bytes())
            || find_box(stbl, b"senc").is_some()
            || (replacement.is_some() && !track.is_audio())
        {
            return Err("Invalid, protected or changing movie sample description".into());
        }
        let mut sizes = Vec::new();
        let mut tables = Vec::new();
        let mut priming = 0;
        let mut duration = track.duration_ticks;
        if let Some(AudioSamples::Packets(spec, packets)) = replacement {
            if matches!(spec.codec, AudioCodec::Aac { .. }) {
                let rate = u64::from(spec.sample_rate.max(1));
                priming = (1024 * u64::from(track.timescale) + rate / 2) / rate;
                duration = duration
                    .checked_add(priming)
                    .ok_or("Audio duration overflow")?;
            }
            let mut durations = Vec::new();
            let mut frames = 0u64;
            let mut ticks = 0u64;
            for (data, count) in packets {
                check()?;
                sizes.push(u32::try_from(data.len()).map_err(|_| "Movie packet too large")?);
                frames += u64::from(count);
                let end = (u128::from(frames) * u128::from(track.timescale)
                    + u128::from(spec.sample_rate / 2))
                    / u128::from(spec.sample_rate.max(1));
                let end = u64::try_from(end).map_err(|_| "Audio clock overflow")?;
                durations.push(u32::try_from(end - ticks).map_err(|_| "Audio duration overflow")?);
                ticks = end;
                out.write_all(&data).map_err(|e| e.to_string())?;
            }
            if ticks != duration || durations.contains(&0) {
                return Err("Encoded soundtrack does not match the original movie clock".into());
            }
            let avg = sizes.iter().map(|&s| u64::from(s)).sum::<u64>() as f64
                * 8.0
                * f64::from(spec.sample_rate)
                / frames.max(1) as f64;
            tables.extend(audio_sample_description(&spec, &[], avg as u32));
            tables.extend(timing(b"stts", 0, durations.into_iter()));
        } else {
            for (id, (a, b)) in iter_boxes(stbl) {
                match &id {
                    b"stsd" => tables.extend(sanitize_stsd(stsd, track.is_video())?),
                    b"stco" | b"co64" | b"stsc" | b"stsz" | b"stz2" => (),
                    _ if !is_provenance_box(&id) => tables.extend(box_wrap(&id, &stbl[a..b])),
                    _ => (),
                }
            }
            if let Some(AudioSamples::Pcm(samples)) = replacement {
                let format = track.pcm.ok_or("Missing movie PCM description")?;
                if samples.len() as u64 * u64::from(format.depth.bits() / 8)
                    != track.sizes.iter().map(|&s| u64::from(s)).sum::<u64>()
                {
                    return Err("PCM length changed during soundtrack edit".into());
                }
                for chunk in samples.chunks(16384) {
                    check()?;
                    buf.clear();
                    format.encode_f64(chunk, &mut buf);
                    out.write_all(&buf).map_err(|e| e.to_string())?;
                }
                sizes.extend(&track.sizes);
            } else {
                for index in 0..track.sizes.len() {
                    check()?;
                    read_sample_into(&mut file, track, index, &mut buf)?;
                    sanitize_track_sample(track, &mut buf)?;
                    sizes.push(u32::try_from(buf.len()).map_err(|_| "Movie sample too large")?);
                    out.write_all(&buf).map_err(|e| e.to_string())?;
                }
            }
        }
        tables.extend(write_stsc_single_chunk(
            u32::try_from(sizes.len()).map_err(|_| "Too many movie samples")?,
        ));
        tables.extend(write_stsz(&sizes));
        tables.extend(write_stco_or_co64(offset, true));
        offset = offset
            .checked_add(sizes.iter().map(|&s| u64::from(s)).sum())
            .ok_or("Movie length overflow")?;
        header.extend(box_wrap(
            b"trak",
            &soundtrack_header(trak, 0, &tables, priming, duration)?,
        ));
    }
    // Keep navigation and player-facing tags, without carrying across
    // authoring information or file offsets into the previous mdat.
    let udta = find_box(&moov, b"udta").unwrap_or(&[]);
    let mut playback = Vec::new();
    if let Some(chapters) = find_box(udta, b"chpl") {
        playback.extend(box_wrap(b"chpl", chapters));
    }
    if let Some(meta) = find_box(udta, b"meta").or_else(|| find_box(&moov, b"meta")) {
        if let Some(ilst) = meta.get(4..).and_then(|b| find_box(b, b"ilst")) {
            let mut items = Vec::new();
            for (id, (a, b)) in iter_boxes(ilst) {
                if matches!(
                    &id,
                    b"\xa9nam"
                        | b"\xa9alb"
                        | b"\xa9gen"
                        | b"gnre"
                        | b"trkn"
                        | b"disk"
                        | b"tvsn"
                        | b"tvsh"
                        | b"tves"
                        | b"tven"
                        | b"stik"
                        | b"pgap"
                        | b"cpil"
                        | b"hdvd"
                        | b"tmpo"
                ) {
                    items.extend(box_wrap(&id, &ilst[a..b]));
                }
            }
            if !items.is_empty() {
                let mut body = full_box(b"hdlr", 0, 0, b"\0\0\0\0mdir\0\0\0\0\0\0\0\0\0\0\0\0\0");
                body.extend(box_wrap(b"ilst", &items));
                playback.extend(full_box(b"meta", 0, 0, &body));
            }
        }
    }
    if !playback.is_empty() {
        header.extend(box_wrap(b"udta", &playback));
    }
    out.write_all(&box_wrap(b"moov", &header))
        .map_err(|e| e.to_string())?;
    out.seek(SeekFrom::Start(start + 8))
        .map_err(|e| e.to_string())?;
    out.write_all(&(offset - start).to_be_bytes())
        .and_then(|_| out.flush())
        .map_err(|e| e.to_string())
}
