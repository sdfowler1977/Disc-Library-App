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
#[path = "audio_replacement.rs"]
mod audio_replacement;
pub use audio_replacement::{
    presentation_span, replace_soundtrack, replace_soundtrack_with_spec, AudioOutputSpec,
    OutputBitDepth, OutputCodec,
};

#[path = "soundtracks.rs"]
pub mod soundtracks;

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
                return Err("Malformed HEVC supplemental enhancement information NAL unit in a production sample".into());
            };
            for (ptype, _) in messages {
                if ptype == 5 {
                    return Err(
                        "Forbidden unregistered user data in supplemental HEVC messages".into(),
                    );
                }
            }
        }
    }
    Ok(())
}

fn sanitize_track_sample(t: &Mp4Track, buf: &mut Vec<u8>, isolated: bool) -> R<()> {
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
    } else if t.is_subtitle() && t.codec == "tx3g" && buf.is_empty() && isolated {
        // A copied gap may be the only sample in a cut. Carry an explicit
        // zero-length text field so players can parse and clear that cue. An
        // interior gap beside real cues stays byte-identical so a wholesale
        // track copy preserves the source exactly.
        buf.extend_from_slice(&0u16.to_be_bytes());
    }
    Ok(())
}

#[test]
fn sanitize_track_sample_clears_only_an_isolated_subtitle_gap() {
    let track = Mp4Track {
        handler: *b"subt",
        language: *b"eng",
        name: "captions".into(),
        enabled: true,
        alternate_group: 0,
        codec: "tx3g".into(),
        width: 0,
        height: 0,
        pixel_aspect: None,
        sample_rate: 0,
        channels: 0,
        avcc_record: Vec::new(),
        field_order: None,
        color_primaries: None,
        transfer_characteristics: None,
        matrix_coefficients: None,
        full_range: None,
        color_nclx: None,
        color_description: None,
        color_icc: None,
        hdr_boxes: Vec::new(),
        audio_specific_config: [0, 0],
        audio_specific_config_raw: Vec::new(),
        alac_cookie: Vec::new(),
        pcm: None,
        is_ac3: false,
        timescale: 1000,
        pcm_little_endian: false,
        sample_delta: 0,
        sample_durations: Vec::new(),
        duration_ticks: 0,
        media_start: 0,
        start_delay_ticks: 0,
        start_delay_timescale: 1,
        edit_delay_ticks: 0,
        movie_timescale: 0,
        start_delay_ms: 0,
        sizes: Vec::new(),
        offsets: Vec::new(),
        sync_samples: Vec::new(),
        composition_offsets: Vec::new(),
    };
    // A gap a cut leaves alone must be parseable and clearable.
    let mut isolated = Vec::new();
    sanitize_track_sample(&track, &mut isolated, true).unwrap();
    assert_eq!(isolated, [0, 0]);
    // Interior gaps beside real cues stay byte-identical, so a wholesale
    // track copy preserves the source exactly.
    let mut interior = Vec::new();
    sanitize_track_sample(&track, &mut interior, false).unwrap();
    assert!(interior.is_empty());
    // Real cues are never rewritten.
    let mut cue = vec![0, 5, b'H', b'i'];
    sanitize_track_sample(&track, &mut cue, true).unwrap();
    assert_eq!(cue, [0, 5, b'H', b'i']);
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
    // A finer output movie clock can overflow a 32-bit duration even if the
    // source movie was representable. Promote the time fields together.
    if body.first() == Some(&0) && duration > u64::from(u32::MAX) {
        let at = if id == b"tkhd" { 20 } else { 16 };
        if body.len() < at + 4 {
            return Err("Truncated movie header".into());
        }
        body[0] = 1;
        body.splice(at..at, [0; 4]);
        body.splice(4..4, [0; 8]);
    }
    let wide = body.first() == Some(&1);
    let pos = if wide { 24 } else { 16 } + if id == b"tkhd" { 4 } else { 0 };
    let width = if wide { 8 } else { 4 };
    if !wide && body.first() != Some(&0) {
        return Err("Invalid movie header version".into());
    }
    body.get_mut(pos..pos + width)
        .ok_or("Truncated movie header")?
        .copy_from_slice(&duration.to_be_bytes()[8 - width..]);
    // No creation or modification dates on the derivative.
    body[4..if wide { 20 } else { 12 }].fill(0);
    Ok(box_wrap(id, &body))
}

fn original_header(id: &[u8; 4], bytes: &[u8]) -> R<Vec<u8>> {
    let mut body = bytes.to_vec();
    let end = if body.first() == Some(&1) { 20 } else { 12 };
    body.get_mut(4..end).ok_or("Truncated movie header")?.fill(0);
    Ok(box_wrap(id, &body))
}

#[test]
fn silence_splitting_long_presentation_widens_movie_and_track_headers() {
    let duration = u64::from(u32::MAX) + 1;
    for id in [b"mvhd", b"tkhd", b"mdhd"] {
        let at = if id == b"tkhd" { 20 } else { 16 };
        let mut header = vec![5; at + 8];
        header[0] = 0;
        let result = timed_header(id, &header, duration).unwrap();
        let body = &result[8..];
        assert_eq!(&body[..4], &[1,5,5,5]);
        assert_eq!(&body[4..20], &[0;16]);
        assert_eq!(&body[20..at+8], &header[12..at]);
        assert_eq!(&body[at+8..at+16], &duration.to_be_bytes());
        assert_eq!(&body[at+16..], &header[at+4..]);
    }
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
    original_timeline: bool,
    audio: Option<&AudioTrackSpec>,
    play_limit: Option<u64>,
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
    if !original_timeline {
        validate_source_elst(trak)?;
    }

    let mut durations = Vec::with_capacity(edit.samples.len());
    let mut ticks = 0u64;
    let mut max_cts_end = 0u64;
    let has_ctts = audio.is_none() && !t.composition_offsets.is_empty();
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

    let mut tables = if let Some(spec) = audio {
        if ticks != t.duration_ticks {
            return Err("The rendered soundtrack changed the track duration".into());
        }
        let bytes: u64 = actual_sizes.iter().map(|&n| u64::from(n)).sum();
        let bps = (bytes as f64 * 8.0 * f64::from(t.timescale) / ticks as f64) as u32;
        Mp4Writer::audio_sample_description(spec, &[], bps, None)
    } else {
        sanitize_stsd(stsd, t.is_video())?
    };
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
    if audio.is_none() && !t.sync_samples.is_empty() {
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
        if &id == b"mdhd" && original_timeline {
            media.extend(original_header(b"mdhd", &mdia[a..b])?);
        } else if &id == b"mdhd" {
            let mut header = mdia[a..b].to_vec();
            if play_limit.is_some() {
                let at = if header.first() == Some(&1) { 20 } else { 12 };
                header.get_mut(at..at + 4).ok_or("Truncated media clock")?
                    .copy_from_slice(&t.timescale.to_be_bytes());
            }
            media.extend(timed_header(b"mdhd", &header, ticks)?);
        } else if &id == b"hdlr" {
            media.extend(sanitize_hdlr(&mdia[a..b]));
        } else if &id == b"minf" {
            media.extend(box_wrap(b"minf", &info));
        } else if !is_provenance_box(&id) {
            media.extend(box_wrap(&id, &mdia[a..b]));
        }
    }

    if original_timeline {
        // Keep the exact presentation window, including priming, trailing
        // trims, empty edits, alternate groups, rotation and track references.
        let mut body = original_header(b"tkhd", required(trak, b"tkhd")?)?;
        for id in [b"edts", b"tref", b"tapt"] {
            if let Some(child) = find_box(trak, id) {
                body.extend(box_wrap(id, child));
            }
        }
        body.extend(box_wrap(b"mdia", &media));
        return Ok((box_wrap(b"trak", &body), 0));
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
    // A selection may need whole decode packets on either side of its
    // presentation interval, e.g. an AAC packet or a reordered video GOP.
    let duration = play_limit.map_or(duration, |limit| duration.min(limit));
    let track_duration = duration.checked_add(delay).ok_or("Track delay overflow")?;
    let mut body = timed_header(b"tkhd", required(trak, b"tkhd")?, track_duration)?;
    if delay != 0 || start != 0 || play_limit.is_some() {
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
    copy_tracks(source, output, tracks, edits, chapters, None, None, &|| Ok(()), None)
}

/// Replacement packets with durations in PCM frames. An absent replacement
/// copies the corresponding audio track without a decode / encode cycle.
pub struct SoundtrackPackets {
    pub spec: AudioTrackSpec,
    pub packets: Vec<(Vec<u8>, u32)>,
}

impl SoundtrackPackets {
    pub fn pcm(spec: AudioTrackSpec, samples: &[f64], frames: usize) -> R<Self> {
        let AudioCodec::Pcm { depth } = spec.codec else {
            return Err("Expected a PCM soundtrack".into());
        };
        let channels = usize::from(spec.channels);
        if channels == 0 || samples.len() % channels != 0 || frames == 0 {
            return Err("Incomplete PCM frames".into());
        }
        let format = PcmFormat::output(depth);
        let mut packets = Vec::new();
        for frame in samples.chunks(frames.saturating_mul(channels)) {
            let mut data = Vec::new();
            format.encode_f64(frame, &mut data);
            packets.push((data, u32::try_from(frame.len() / channels).map_err(|_| "PCM packet too large")?));
        }
        Ok(Self { spec, packets })
    }
}

/// Remux a finalized movie on its original clocks, changing only selected
/// soundtracks. Video and subtitle packets remain in decode order.
pub fn copy_with_audio(
    source: &Path,
    output: File,
    tracks: &[Mp4Track],
    audio: Vec<Option<SoundtrackPackets>>,
    brand: Mp4Brand,
    check: &dyn Fn() -> R<()>,
) -> R<()> {
    let mut audio = audio.into_iter();
    let mut edits = Vec::with_capacity(tracks.len());
    let mut specs = Vec::with_capacity(tracks.len());
    for t in tracks {
        let replacement = if t.is_audio() {
            audio.next().ok_or("Missing soundtrack selection")?
        } else {
            None
        };
        let samples = if let Some(sound) = replacement {
            let rate = u64::from(sound.spec.sample_rate);
            if rate == 0 || t.timescale == 0 || t.duration_ticks == 0 {
                return Err("Invalid soundtrack clock".into());
            }
            let mut frames = 0u64;
            let mut ticks = 0u64;
            let mut samples = Vec::with_capacity(sound.packets.len());
            for (data, count) in sound.packets {
                if ticks == t.duration_ticks {
                    break;
                }
                frames = frames.checked_add(u64::from(count)).ok_or("Soundtrack length overflow")?;
                let at = (u128::from(frames) * u128::from(t.timescale) + u128::from(rate / 2))
                    / u128::from(rate);
                let end = at.min(u128::from(t.duration_ticks)) as u64;
                let duration = u32::try_from(end - ticks).map_err(|_| "Packet duration overflow")?;
                samples.push(SampleEntry::Synthetic { data, duration });
                ticks = end;
            }
            specs.push(Some(sound.spec));
            samples
        } else {
            specs.push(None);
            (0..t.sizes.len()).map(|index| SampleEntry::Copy { index, duration: None }).collect()
        };
        edits.push(TrackEdit { samples, media_start: t.media_start, delay_movie: t.edit_delay_ticks });
    }
    if audio.next().is_some() {
        return Err("Unexpected soundtrack selection".into());
    }
    copy_tracks(source, output, tracks, &edits, &[], Some(&specs), Some(brand), check, None)
}

/// Replace one encoded soundtrack without changing any presentation clock.
/// Packet lengths are PCM frame counts. Cumulative rounding prevents drift
/// when the track's media time scale differs from the sample rate.
pub fn replace_soundtrack_packets(
    source: &Path,
    output: File,
    tracks: &[Mp4Track],
    index: usize,
    spec: &AudioTrackSpec,
    packets: Vec<(Vec<u8>, u32)>,
    cancel: Option<&std::sync::atomic::AtomicBool>,
) -> R<()> {
    let audio = tracks.get(index).filter(|t| t.is_audio()).ok_or("Missing soundtrack")?;
    if spec.sample_rate == 0 || spec.sample_rate != audio.sample_rate || spec.channels != audio.channels {
        return Err("Soundtrack replacement must retain the source rate and channels".into());
    }
    let rate = u128::from(spec.sample_rate);
    let mut frames = 0u128;
    let mut ticks = 0u64;
    let mut samples = Vec::with_capacity(packets.len());
    for (data, length) in packets {
        frames += u128::from(length);
        let end = u64::try_from((frames * u128::from(audio.timescale) + rate / 2) / rate)
            .map_err(|_| "Soundtrack duration overflow")?.min(audio.duration_ticks);
        let duration = u32::try_from(end - ticks).map_err(|_| "Audio packet duration overflow")?;
        if duration == 0 {
            return Err("Audio packet has no presentation interval".into());
        }
        ticks = end;
        samples.push(SampleEntry::Synthetic { data, duration });
    }
    if ticks != audio.duration_ticks || frames == 0 {
        return Err("Encoded soundtrack does not cover its source timeline".into());
    }
    let specs: Vec<Option<AudioTrackSpec>> = tracks.iter().enumerate()
        .map(|(i, _)| if i == index { Some(spec.clone()) } else { None })
        .collect();
    let edits: Vec<TrackEdit> = tracks.iter().enumerate().map(|(i, track)| TrackEdit {
        samples: if i == index { std::mem::take(&mut samples) } else {
            (0..track.sizes.len()).map(|index| SampleEntry::Copy { index, duration: None }).collect()
        },
        media_start: track.media_start,
        delay_movie: track.edit_delay_ticks,
    }).collect();
    let check = || -> R<()> {
        if cancel.is_some_and(|flag| flag.load(std::sync::atomic::Ordering::Acquire)) {
            return Err("Soundtrack replacement cancelled".into());
        }
        Ok(())
    };
    copy_tracks(source, output, tracks, &edits, &[], Some(&specs), None, &check, None)
}

/// A bounded presentation on a new clock. Durations exclude empty edits.
pub struct PresentationWindow<'a> {
    pub clock: u32,
    pub durations: &'a [u64],
    pub check: &'a dyn Fn() -> R<()>,
}

/// Express picture and cue times on a clock that can also represent cuts
/// between pictures. Every source tick becomes an integral number of ticks,
/// so this preserves variable durations and signed composition offsets.
pub fn align_presentation_clocks(tracks: &mut BudgetedMp4Tracks, rate: u32) -> R<()> {
    for t in tracks.tracks.iter_mut().filter(|t| t.is_video() || t.is_subtitle()) {
        if t.timescale == 0 || rate == 0 {
            return Err("Invalid presentation clock".into());
        }
        let (mut a, mut b) = (rate, t.timescale);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        let factor = rate / a;
        if factor == 1 {
            continue;
        }
        // stts/ctts and mdhd timescales are 32-bit fields. When the common
        // multiple can't be represented, keep the original media clock.
        let Some(scale) = t.timescale.checked_mul(factor) else { continue };
        let signed = t.composition_offsets.iter().any(|&n| n < 0);
        if t.sample_durations.iter().any(|n| n.checked_mul(factor).is_none())
            || t.composition_offsets.iter().any(|&n| {
                let wide = i128::from(n) * i128::from(factor);
                if signed { i32::try_from(wide).is_err() } else { u32::try_from(wide).is_err() }
            })
        {
            continue;
        }
        let widen = |n: u64| n.checked_mul(u64::from(factor)).ok_or("Media clock overflow");
        t.duration_ticks = widen(t.duration_ticks)?;
        t.media_start = widen(t.media_start)?;
        t.sample_delta = t.sample_delta.checked_mul(factor).ok_or("Sample duration overflow")?;
        for duration in &mut t.sample_durations {
            *duration *= factor;
        }
        for offset in &mut t.composition_offsets {
            *offset *= i64::from(factor);
        }
        t.timescale = scale;
    }
    Ok(())
}

pub fn copy_window(
    source: &Path,
    output: File,
    tracks: &[Mp4Track],
    edits: &[TrackEdit],
    window: PresentationWindow<'_>,
) -> R<()> {
    if window.clock == 0 || window.durations.len() != tracks.len() {
        return Err("Invalid presentation window".into());
    }
    copy_tracks(source, output, tracks, edits, &[], None, None, &|| Ok(()), Some(window))
}

/// Media portion of each source edit, in movie ticks. Decode duration
/// includes padding and must not be used to infer an edited track's end.
pub fn presentation_lengths(moov: &[u8]) -> R<Vec<Option<u64>>> {
    let mut lengths = Vec::new();
    for (tag, (a, b)) in iter_boxes(moov) {
        if &tag != b"trak" { continue; }
        let trak = &moov[a..b];
        validate_source_elst(trak)?;
        let mut length = None;
        if let Some(list) = find_box(trak, b"edts").and_then(|e| find_box(e, b"elst")) {
            let count = u32::from_be_bytes(list[4..8].try_into().unwrap()) as usize;
            let width = if list[0] == 1 { 20 } else { 12 };
            if let Some(entry) = list[8..].chunks_exact(width).take(count).last() {
                length = Some(if width == 12 {
                    u64::from(u32::from_be_bytes(entry[..4].try_into().unwrap()))
                } else {
                    u64::from_be_bytes(entry[..8].try_into().unwrap())
                });
            }
        }
        lengths.push(length);
    }
    Ok(lengths)
}

fn copy_tracks(
    source: &Path,
    output: File,
    tracks: &[Mp4Track],
    edits: &[TrackEdit],
    chapters: &[Chapter],
    audio: Option<&[Option<AudioTrackSpec>]>,
    brand: Option<Mp4Brand>,
    check: &dyn Fn() -> R<()>,
    window: Option<PresentationWindow<'_>>,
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
    let clock = window.as_ref().map_or(clock, |w| u64::from(w.clock));

    // Validate track clocks, sample ordering, and video sync resume points upfront.
    for (t, edit) in tracks.iter().zip(edits) {
        if edit.samples.is_empty() {
            if t.is_subtitle() || window.is_some() {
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
                    let pcm_slice = window.is_some() && t.pcm.is_some_and(|fmt| {
                        t.timescale == t.sample_rate && t.channels != 0 &&
                        data.len() as u64 == u64::from(*duration) * u64::from(t.channels)
                            * u64::from(fmt.depth.bits() / 8)
                    });
                    if !(t.is_subtitle() || (audio.is_some() && t.is_audio()) || pcm_slice) || *duration == 0 {
                        return Err(if audio.is_some() {
                            "Invalid synthetic sample or duration"
                        } else {
                            "Invalid partial sample for the selected track"
                        }.into());
                    }
                    u32::try_from(data.len()).map_err(|_| "Movie size overflow")?;
                }
            }
        }
    }

    let mut reader = File::open(source).map_err(|e| e.to_string())?;
    let mut writer = BufWriter::new(output);
    let video_fourcc = tracks
        .iter()
        .find(|t| t.is_video())
        .and_then(|t| <[u8; 4]>::try_from(t.codec.as_bytes()).ok())
        .unwrap_or(*b"avc1");
    let ftyp = match brand {
        Some(brand) => build_ftyp(brand, &video_fourcc),
        None => box_wrap(b"ftyp", &top_level_box(source, b"ftyp")?),
    };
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
    for (index, ((t, edit), (_, (a, b)))) in tracks.iter().zip(edits).zip(original).enumerate() {
        if edit.samples.is_empty() && (t.is_subtitle() || window.is_some()) {
            continue;
        }
        let track_offset = offset;
        let mut actual_sizes = Vec::with_capacity(edit.samples.len());
        for entry in &edit.samples {
            check()?;
            if let Some(w) = &window { (w.check)()?; }
            match entry {
                SampleEntry::Copy { index, .. } => {
                    read_sample_into(&mut reader, t, *index, &mut buf)?;
                    sanitize_track_sample(t, &mut buf, edit.samples.len() == 1)?;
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
        let spec = audio.and_then(|specs| specs[index].as_ref());
        let (trak, duration) = track_body(
            &moov[a..b], t, edit, &actual_sizes, track_offset, clock, audio.is_some(), spec,
            window.as_ref().map(|w| w.durations[index]),
        )?;
        max_duration = max_duration.max(duration);
        bodies.extend(trak);
    }

    let mut header = if audio.is_some() {
        original_header(b"mvhd", mvhd)?
    } else {
        let mut mvhd = mvhd.to_vec();
        mvhd[at..at + 4].copy_from_slice(&(clock as u32).to_be_bytes());
        timed_header(b"mvhd", &mvhd, max_duration)?
    };
    header.extend(bodies);

    // Verify container headers before appending user-supplied chapter titles
    // so explicit user chapter names are preserved while provenance is refused.
    let mut clean_header = ftyp;
    clean_header.extend_from_slice(&box_wrap(b"moov", &header));
    verify_clean_metadata(&clean_header)?;

    if audio.is_some() {
        if let Some(chpl) = find_box(&moov, b"udta").and_then(|udta| find_box(udta, b"chpl")) {
            header.extend(box_wrap(b"udta", &box_wrap(b"chpl", chpl)));
        }
    } else if !chapters.is_empty()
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

#[path = "soundtrack.rs"]
pub mod soundtrack;
