//! Playback-only metadata rules for everything the pipeline writes.
//!
//! The rule is simple: a file the pipeline produces must describe the work for
//! a player and nothing else. Tool names, encoder versions, muxing
//! applications, geodata, watermarks, host and user identity and creation
//! dates are all provenance, not playback information, and none of them are
//! written. This module both produces the allowed metadata and proves that a
//! finished file obeys the rule.

use super::types::MediaTags;

/// Byte strings that must never appear anywhere in a file the pipeline wrote.
///
/// These are the fingerprints of the tools and libraries that produced a file.
/// A player does not need them, and they leak the machine that made the file.
pub const FORBIDDEN_STRINGS: &[&[u8]] = &[
    b"Lavf",
    b"Lavc",
    b"lavf",
    b"lavc",
    b"x264",
    b"x265",
    b"Media Foundation",
    b"FFmpeg",
    b"ffmpeg",
    b"libav",
    b"HandBrake",
    b"MakeMKV",
    b"mkvmerge",
    b"mp4box",
    b"MP4Box",
    b"GPAC",
    b"Matroska",
    b"DISCLIB-STATS-01",
    b"Disc Library",
    b"DiscLibrary",
    b"disc-library",
    b"DISCLIB",
    b"disclib",
];

/// MP4 metadata boxes that carry provenance rather than playback information.
///
/// The check walks the box tree rather than scanning the file for the four
/// byte names, so a media payload that happens to spell one of these is not
/// mistaken for a metadata box.
pub const FORBIDDEN_MP4_BOXES: &[&[u8; 4]] = &[
    b"\xa9too", // encoded-by
    b"\xa9xyz", // location / geodata
    b"\xa9enc", // encoded-by (alternate spelling)
    b"\xa9day", // date
    b"\xa9cmt", // comment
    b"\xa9des", // description
    b"loci",    // location box
    b"gps ",    // geodata
    b"uuid",    // vendor or user identifier
    b"c2pa",    // content credentials
];

/// Matroska `Info` elements that carry provenance.
pub const FORBIDDEN_MKV_ELEMENTS: &[(&[u8; 2], &str)] = &[
    (&[0x4D, 0x80], "MuxingApp"),
    (&[0x57, 0x41], "WritingApp"),
    (&[0x44, 0x61], "DateUTC"),
    (&[0x73, 0xA4], "SegmentUID"),
];

/// The ISO base media boxes whose payload holds child boxes.
const MP4_CONTAINER_BOXES: &[&[u8; 4]] = &[
    b"moov", b"trak", b"mdia", b"minf", b"stbl", b"edts", b"udta", b"dinf", b"mvex", b"moof", b"traf",
    b"mfra", b"sinf", b"schi",
];

/// The ISO boxes whose header carries a creation and a modification time.
const ISO_TIMESTAMP_BOXES: &[&[u8; 4]] = &[b"mvhd", b"tkhd", b"mdhd"];

/// The ASF object that carries an author, a copyright and a description.
const ASF_CONTENT_DESCRIPTION: [u8; 16] = [
    0x33, 0x26, 0xB2, 0x75, 0x8E, 0x66, 0xCF, 0x11, 0xA6, 0xD9, 0x00, 0xAA, 0x00, 0x62, 0xCE, 0x6C,
];

/// The ASF object that carries named description strings.
const ASF_EXTENDED_CONTENT_DESCRIPTION: [u8; 16] = [
    0x40, 0xA4, 0xD0, 0xD2, 0x07, 0xE3, 0xD2, 0x11, 0x97, 0xF0, 0x00, 0xA0, 0xC9, 0x5E, 0xA8, 0x50,
];

/// The ASF object that carries the file creation date.
const ASF_FILE_PROPERTIES: [u8; 16] = [
    0xA1, 0xDC, 0xAB, 0x8C, 0x47, 0xA9, 0xCF, 0x11, 0x8E, 0xE4, 0x00, 0xC0, 0x0C, 0x20, 0x53, 0x65,
];

/// Walk the boxes of an ISO base media file and hand each one to `visit`.
///
/// A box that cannot be parsed ends the walk: a truncated file is not a
/// licence to read past the end of it.
fn walk_mp4_boxes(bytes: &[u8], start: usize, end: usize, visit: &mut dyn FnMut(&[u8; 4], &[u8])) {
    let mut pos = start;
    while pos + 8 <= end {
        let size32 = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]);
        let tag: [u8; 4] = [bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]];
        let (header_len, box_size) = match size32 {
            1 => {
                if pos + 16 > end {
                    return;
                }
                let mut wide = [0u8; 8];
                wide.copy_from_slice(&bytes[pos + 8..pos + 16]);
                (16usize, u64::from_be_bytes(wide) as usize)
            }
            0 => (8usize, end - pos),
            n => (8usize, n as usize),
        };
        if box_size < header_len || pos + box_size > end {
            return;
        }
        let body = &bytes[pos + header_len..pos + box_size];
        visit(&tag, body);
        // `meta` is a full box, so its children start after the version and
        // the flags rather than at the head of the payload.
        let is_meta = tag == *b"meta";
        if MP4_CONTAINER_BOXES.contains(&&tag) || is_meta {
            let child_start = pos + header_len + usize::from(is_meta) * 4;
            if child_start < pos + box_size {
                walk_mp4_boxes(bytes, child_start, pos + box_size, visit);
            }
        }
        pos += box_size;
    }
}

/// Refuse a creation or modification time that is not zero.
fn verify_iso_timestamps(tag: &[u8; 4], body: &[u8]) -> Result<(), String> {
    if !ISO_TIMESTAMP_BOXES.contains(&&tag) || body.len() < 12 {
        return Ok(());
    }
    let (ctime, mtime) = if body[0] == 1 {
        if body.len() < 20 {
            return Ok(());
        }
        (
            u64::from_be_bytes(body[4..12].try_into().unwrap()),
            u64::from_be_bytes(body[12..20].try_into().unwrap()),
        )
    } else {
        (
            u64::from(u32::from_be_bytes(body[4..8].try_into().unwrap())),
            u64::from(u32::from_be_bytes(body[8..12].try_into().unwrap())),
        )
    };
    if ctime != 0 || mtime != 0 {
        return Err(format!(
            "non-zero MP4 {} timestamps: creation={ctime} mod={mtime}",
            String::from_utf8_lossy(tag)
        ));
    }
    Ok(())
}

/// Walk the chunks of a RIFF file and hand each one to `visit`.
fn walk_riff_chunks(bytes: &[u8], start: usize, end: usize, visit: &mut dyn FnMut(&[u8; 4], &[u8])) {
    let mut pos = start;
    while pos + 8 <= end {
        let id: [u8; 4] = [bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]];
        let size = u32::from_le_bytes([bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]]) as usize;
        let body_start = pos + 8;
        let body_end = body_start.saturating_add(size).min(end);
        if body_end > body_start {
            visit(&id, &bytes[body_start..body_end]);
        }
        if id == *b"LIST" && body_end - body_start >= 4 {
            let list_type: [u8; 4] = [
                bytes[body_start],
                bytes[body_start + 1],
                bytes[body_start + 2],
                bytes[body_start + 3],
            ];
            if list_type == *b"INFO" {
                visit(b"INFO", &bytes[body_start..body_end]);
            } else {
                walk_riff_chunks(bytes, body_start + 4, body_end, visit);
            }
        }
        pos = body_end + (size & 1);
    }
}

/// Refuse an AVI file that carries software, comment or trailer metadata.
fn verify_avi_clean(bytes: &[u8]) -> Result<(), String> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"AVI " {
        return Ok(());
    }
    let mut offender: Option<&str> = None;
    walk_riff_chunks(bytes, 12, bytes.len(), &mut |id, _body| {
        if offender.is_some() {
            return;
        }
        offender = match id {
            b"ISFT" => Some("software identification"),
            b"ICMT" => Some("comment"),
            b"IDIT" => Some("digital trailer"),
            b"ID3 " => Some("ID3 tag"),
            b"ID32" => Some("ID3v2 tag"),
            b"INFO" => Some("authoring information list"),
            _ => None,
        };
    });
    if let Some(name) = offender {
        return Err(format!("forbidden AVI chunk found: {name}"));
    }
    Ok(())
}

/// Refuse an ASF file that carries description metadata or a creation date.
fn verify_asf_clean(bytes: &[u8]) -> Result<(), String> {
    let mut pos = 0usize;
    while pos + 24 <= bytes.len() {
        let mut guid = [0u8; 16];
        guid.copy_from_slice(&bytes[pos..pos + 16]);
        let size = u64::from_le_bytes(bytes[pos + 16..pos + 24].try_into().unwrap()) as usize;
        if size < 24 || pos + size > bytes.len() {
            break;
        }
        let body = &bytes[pos + 24..pos + size];
        if guid == ASF_CONTENT_DESCRIPTION {
            return Err("forbidden ASF content description object found".to_string());
        }
        if guid == ASF_EXTENDED_CONTENT_DESCRIPTION {
            return Err("forbidden ASF extended content description object found".to_string());
        }
        if guid == ASF_FILE_PROPERTIES && body.len() >= 32 {
            let created = u64::from_le_bytes(body[24..32].try_into().unwrap());
            if created != 0 {
                return Err(format!("non-zero ASF file creation date: {created}"));
            }
        }
        pos += size;
    }
    Ok(())
}

/// Read one EBML element ID (1..=4 bytes) preserving its leading VINT marker bit.
fn read_ebml_id(bytes: &[u8], pos: usize) -> Option<(u32, usize)> {
    let b0 = *bytes.get(pos)?;
    if b0 == 0 {
        return None;
    }
    let len = (b0.leading_zeros() as usize) + 1;
    if len > 4 || pos + len > bytes.len() {
        return None;
    }
    let mut id = 0u32;
    for k in 0..len {
        id = (id << 8) | u32::from(bytes[pos + k]);
    }
    Some((id, len))
}

/// Read one EBML VINT element data size (1..=8 bytes).
/// Returns `Ok(None)` for the RFC 8794 unknown-size all-ones sentinel.
fn read_ebml_size(bytes: &[u8], pos: usize) -> Option<(Option<usize>, usize)> {
    let b0 = *bytes.get(pos)?;
    if b0 == 0 {
        return None;
    }
    let len = (b0.leading_zeros() as usize) + 1;
    if len > 8 || pos + len > bytes.len() {
        return None;
    }
    let data_mask = if len == 8 {
        0u8
    } else {
        (1u8 << (8 - len)) - 1
    };
    let first = b0 & data_mask;
    let mut val = u64::from(first);
    let mut all_ones = first == data_mask;
    for k in 1..len {
        let b = bytes[pos + k];
        if b != 0xFF {
            all_ones = false;
        }
        val = (val << 8) | u64::from(b);
    }
    if all_ones {
        Some((None, len))
    } else {
        usize::try_from(val).ok().map(|size| (Some(size), len))
    }
}

/// Walk child elements strictly within a parsed Matroska `Info` element body
/// and reject any forbidden provenance element ID without scanning into
/// sibling `Tracks`/`Cluster` sections or matching payload bytes.
fn verify_mkv_info_body(body: &[u8], unknown_parent_size: bool) -> Result<(), String> {
    let mut pos = 0usize;
    while pos < body.len() {
        let Some((child_id, id_len)) = read_ebml_id(body, pos) else {
            break;
        };
        if unknown_parent_size
            && matches!(
                child_id,
                0x114D_9B74
                    | 0x1549_A966
                    | 0x1654_AE6B
                    | 0x1F43_B675
                    | 0x1C53_BB6B
                    | 0x1043_A770
                    | 0x1941_A469
                    | 0x1254_C367
            )
        {
            break;
        }
        let Some((size_opt, sz_len)) = read_ebml_size(body, pos + id_len) else {
            break;
        };
        for (tag, name) in FORBIDDEN_MKV_ELEMENTS {
            if child_id == u32::from(u16::from_be_bytes(**tag)) {
                return Err(format!("forbidden Matroska Info element found: {name}"));
            }
        }
        let payload_start = pos + id_len + sz_len;
        let Some(size) = size_opt else {
            break;
        };
        pos = payload_start.saturating_add(size);
    }
    Ok(())
}

/// Refuse a Matroska file whose `Segment -> Info` contains forbidden elements.
fn verify_mkv_clean(bytes: &[u8]) -> Result<(), String> {
    if bytes.len() < 4 || bytes[0..4] != [0x1A, 0x45, 0xDF, 0xA3] {
        return Ok(());
    }
    let mut pos = 0usize;
    while pos < bytes.len() {
        let Some((top_id, top_id_len)) = read_ebml_id(bytes, pos) else {
            break;
        };
        let Some((top_size_opt, top_sz_len)) = read_ebml_size(bytes, pos + top_id_len) else {
            break;
        };
        let top_start = pos + top_id_len + top_sz_len;
        let top_end = top_size_opt
            .map(|s| top_start.saturating_add(s).min(bytes.len()))
            .unwrap_or(bytes.len());
        if top_id == 0x1853_8067 {
            let mut seg_pos = top_start;
            while seg_pos < top_end {
                let Some((el_id, el_id_len)) = read_ebml_id(bytes, seg_pos) else {
                    break;
                };
                let Some((el_size_opt, el_sz_len)) = read_ebml_size(bytes, seg_pos + el_id_len)
                else {
                    break;
                };
                let el_start = seg_pos + el_id_len + el_sz_len;
                let el_end = el_size_opt
                    .map(|s| el_start.saturating_add(s).min(top_end))
                    .unwrap_or(top_end);
                if el_id == 0x1549_A966 {
                    verify_mkv_info_body(&bytes[el_start..el_end], el_size_opt.is_none())?;
                }
                if el_size_opt.is_none() {
                    break;
                }
                seg_pos = el_end;
            }
        }
        if top_size_opt.is_none() {
            break;
        }
        pos = top_end;
    }
    Ok(())
}

/// Verify that a finished container obeys the playback-only metadata rule.
///
/// Checks for tool and encoder strings, provenance and geodata boxes, author
/// and comment metadata in the other container families, and non-zero creation
/// or modification timestamps in every ISO header that carries one.
pub fn verify_clean_metadata(bytes: &[u8]) -> Result<(), String> {
    for needle in FORBIDDEN_STRINGS {
        if bytes.windows(needle.len()).any(|w| w == *needle) {
            return Err(format!(
                "forbidden metadata/encoder string found: {}",
                String::from_utf8_lossy(needle)
            ));
        }
    }
    if bytes.len() >= 12 && &bytes[4..8] == b"ftyp" {
        let mut error: Option<String> = None;
        walk_mp4_boxes(bytes, 0, bytes.len(), &mut |tag, body| {
            if error.is_some() {
                return;
            }
            if FORBIDDEN_MP4_BOXES.contains(&&tag) {
                error = Some(format!(
                    "forbidden MP4 metadata box found: {:?}",
                    String::from_utf8_lossy(tag)
                ));
                return;
            }
            if let Err(found) = verify_iso_timestamps(tag, body) {
                error = Some(found);
            }
        });
        if let Some(found) = error {
            return Err(found);
        }
    }
    verify_avi_clean(bytes)?;
    verify_asf_clean(bytes)?;
    verify_mkv_clean(bytes)?;
    Ok(())
}

/// True when free text names a tool, a user or a host rather than the work.
pub fn looks_like_provenance(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    if FORBIDDEN_STRINGS
        .iter()
        .any(|needle| lower.contains(&String::from_utf8_lossy(needle).to_ascii_lowercase()))
    {
        return true;
    }
    // A user at a host, a UNC share or a home path names the machine, not
    // the work. A plain slash is left alone, so a title such as "AC/DC"
    // keeps its name.
    lower.contains('@')
        || lower.starts_with("c:\\")
        || lower.contains("users\\")
        || lower.contains("/home/")
        || lower.contains("/mnt/")
        || lower.contains("/media/")
        || lower.contains(concat!("/", "tmp/"))
}

/// Reduce free text to a safe, playback-facing value.
///
/// Removes control characters, turns path separators into spaces and bounds the
/// length so a malformed title cannot bloat a container header. Text that names
/// a host or a user is dropped before it reaches this point.
pub fn sanitize_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        if ch.is_control() {
            continue;
        }
        if ch == '/' || ch == '\\' || ch == '@' {
            out.push(' ');
            continue;
        }
        out.push(ch);
    }
    let trimmed = out.split_whitespace().collect::<Vec<_>>().join(" ");
    if trimmed.chars().count() > 240 {
        trimmed.chars().take(240).collect()
    } else {
        trimmed
    }
}

/// Reduce one free-text field to a value a player may show.
///
/// A value that names a tool, a host or a user is provenance rather than a
/// title, so it is dropped rather than rewritten: a path is not a name, and
/// the user it names is not part of the work. Everything else is sanitized.
fn playable(text: &str) -> Option<String> {
    if looks_like_provenance(text) {
        return None;
    }
    let clean = sanitize_text(text);
    if clean.is_empty() {
        None
    } else {
        Some(clean)
    }
}

/// Build the playback-only tag set the pipeline is allowed to write.
///
/// Every field is sanitized, and every provenance-bearing field is dropped
/// rather than rewritten, so an unset tag stays unset.
pub fn playback_tags(tags: &MediaTags) -> MediaTags {
    let title = playable(&tags.title).unwrap_or_default();
    let show = tags.show.as_deref().and_then(playable);
    let episode_title = tags.episode_title.as_deref().and_then(playable);
    let genre = tags.genre.as_deref().and_then(playable);
    let description = tags.description.as_deref().and_then(playable);
    MediaTags {
        title,
        show,
        season: tags.season,
        episode: tags.episode,
        episode_title,
        year: tags.year,
        genre,
        description,
        source_service: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build one ISO base media box.
    fn box_of(tag: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(body.len() + 8);
        out.extend_from_slice(&((body.len() + 8) as u32).to_be_bytes());
        out.extend_from_slice(tag);
        out.extend_from_slice(body);
        out
    }

    /// Build a movie header that carries the given creation and modification
    /// times in its `mvhd` box.
    fn movie_with_times(ctime: u32, mtime: u32) -> Vec<u8> {
        let mut mvhd_body = vec![0u8; 4];
        mvhd_body.extend_from_slice(&ctime.to_be_bytes());
        mvhd_body.extend_from_slice(&mtime.to_be_bytes());
        let mut file = box_of(b"ftyp", b"isom\x00\x00\x02\x00isomiso2");
        file.extend_from_slice(&box_of(b"moov", &box_of(b"mvhd", &mvhd_body)));
        file
    }

    #[test]
    fn tool_strings_are_rejected() {
        let mut file = b"....ftypisom".to_vec();
        file.extend_from_slice(concat!("Lavf", "60.", "16.100").as_bytes());
        let err = verify_clean_metadata(&file).unwrap_err();
        assert!(err.contains("Lavf"), "{err}");
    }

    #[test]
    fn the_pipeline_own_name_is_rejected() {
        let mut file = b"....ftypisom".to_vec();
        file.extend_from_slice(b"Disc Library 1.0");
        let err = verify_clean_metadata(&file).unwrap_err();
        assert!(err.contains("Disc Library"), "{err}");
    }

    #[test]
    fn geodata_and_provenance_boxes_are_rejected() {
        let mut file = box_of(b"ftyp", b"isom\x00\x00\x02\x00isomiso2");
        let udta = box_of(b"\xa9xyz", b"here");
        file.extend_from_slice(&box_of(b"moov", &box_of(b"udta", &udta)));
        let err = verify_clean_metadata(&file).unwrap_err();
        assert!(err.contains("xyz"), "{err}");
    }

    #[test]
    fn a_vendor_uuid_box_is_rejected() {
        let mut file = box_of(b"ftyp", b"isom\x00\x00\x02\x00isomiso2");
        let mut uuid_body = [0u8; 16];
        uuid_body[0] = 0xAB;
        file.extend_from_slice(&box_of(b"moov", &box_of(b"uuid", &uuid_body)));
        let err = verify_clean_metadata(&file).unwrap_err();
        assert!(err.contains("uuid"), "{err}");
    }

    #[test]
    fn a_clean_file_passes() {
        let file = movie_with_times(0, 0);
        verify_clean_metadata(&file).expect("clean file");
    }

    #[test]
    fn non_zero_movie_header_timestamps_are_rejected() {
        let file = movie_with_times(0x1234_5678, 0);
        let err = verify_clean_metadata(&file).unwrap_err();
        assert!(err.contains("timestamps"), "{err}");
    }

    #[test]
    fn non_zero_track_and_media_header_timestamps_are_rejected() {
        let mut tkhd_body = vec![0u8; 4];
        tkhd_body.extend_from_slice(&7u32.to_be_bytes());
        tkhd_body.extend_from_slice(&0u32.to_be_bytes());
        let mut mdhd_body = vec![0u8; 4];
        mdhd_body.extend_from_slice(&9u32.to_be_bytes());
        mdhd_body.extend_from_slice(&0u32.to_be_bytes());
        let mut file = box_of(b"ftyp", b"isom\x00\x00\x02\x00isomiso2");
        let trak = box_of(b"trak", &box_of(b"tkhd", &tkhd_body));
        file.extend_from_slice(&box_of(b"moov", &trak));
        let err = verify_clean_metadata(&file).unwrap_err();
        assert!(err.contains("tkhd"), "{err}");

        let mut file = box_of(b"ftyp", b"isom\x00\x00\x02\x00isomiso2");
        let mut mdia_body = box_of(b"mdhd", &mdhd_body);
        mdia_body.extend_from_slice(&box_of(b"hdlr", b"\x00\x00\x00\x00"));
        file.extend_from_slice(&box_of(b"moov", &box_of(b"trak", &box_of(b"mdia", &mdia_body))));
        let err = verify_clean_metadata(&file).unwrap_err();
        assert!(err.contains("mdhd"), "{err}");
    }

    #[test]
    fn an_avi_software_chunk_is_rejected() {
        // A RIFF chunk carries its length in little endian, unlike an ISO box.
        let mut chunk = b"ISFT".to_vec();
        chunk.extend_from_slice(&10u32.to_le_bytes());
        chunk.extend_from_slice(b"some encoder");
        let mut body = b"AVI ".to_vec();
        body.extend_from_slice(&chunk);
        let mut file = b"RIFF".to_vec();
        file.extend_from_slice(&(body.len() as u32).to_le_bytes());
        file.extend_from_slice(&body);
        let err = verify_clean_metadata(&file).unwrap_err();
        assert!(err.contains("AVI"), "{err}");
    }

    #[test]
    fn an_asf_content_description_is_rejected() {
        let mut file = ASF_CONTENT_DESCRIPTION.to_vec();
        file.extend_from_slice(&24u64.to_le_bytes());
        file.extend_from_slice(&[0u8; 8]);
        let err = verify_clean_metadata(&file).unwrap_err();
        assert!(err.contains("ASF"), "{err}");
    }

    #[test]
    fn text_sanitising_drops_paths_and_control_characters() {
        assert_eq!(
            sanitize_text("/home/shawn/Movies/Dune.mp4"),
            "home shawn Movies Dune.mp4"
        );
        assert_eq!(sanitize_text("Dune\u{0}\u{1} Part Two"), "Dune Part Two");
        assert!(looks_like_provenance("encoded by x264"));
        assert!(!looks_like_provenance("Dune"));
    }

    #[test]
    fn playback_tags_drop_the_source_service() {
        let tags = MediaTags {
            title: "Dune".into(),
            source_service: Some("internal-node-7".into()),
            ..MediaTags::default()
        };
        let clean = playback_tags(&tags);
        assert_eq!(clean.title, "Dune");
        assert!(clean.source_service.is_none());
    }

    #[test]
    fn a_title_that_names_the_host_is_dropped_not_rewritten() {
        let tags = MediaTags {
            title: "/home/shawn/Movies/Dune.mp4".into(),
            show: Some("shawn@shawnbox".into()),
            genre: Some("Action".into()),
            ..MediaTags::default()
        };
        let clean = playback_tags(&tags);
        assert_eq!(clean.title, "");
        assert_eq!(clean.show, None);
        assert_eq!(clean.genre.as_deref(), Some("Action"));
    }

    #[test]
    fn a_title_with_a_plain_slash_keeps_its_name() {
        let tags = MediaTags {
            title: "AC/DC".into(),
            ..MediaTags::default()
        };
        assert_eq!(playback_tags(&tags).title, "AC DC");
    }

    fn mkv_elem(id: &[u8], payload: &[u8]) -> Vec<u8> {
        let mut out = id.to_vec();
        let len = payload.len();
        if len < 0x7F {
            out.push(0x80 | (len as u8));
        } else {
            out.push(0x40 | ((len >> 8) as u8));
            out.push((len & 0xFF) as u8);
        }
        out.extend_from_slice(payload);
        out
    }

    #[test]
    fn mkv_info_scan_is_strictly_bounded_to_info_element_and_skips_payloads() {
        // Title contains ASCII "WA" (0x57 0x41 = WritingApp tag bytes) and
        // Tracks/Cluster immediately following Info (well within 256 bytes)
        // contain every forbidden 2-byte tag pattern inside payload bytes.
        let mut info = Vec::new();
        info.extend_from_slice(&mkv_elem(&[0x2A, 0xD7, 0xB1], &[0x0F, 0x42, 0x40]));
        info.extend_from_slice(&mkv_elem(&[0x7B, 0xA9], b"STAR WARS"));

        let mut tracks = Vec::new();
        tracks.extend_from_slice(&mkv_elem(
            &[0xAE],
            &mkv_elem(&[0x63, 0xA2], &[0x4D, 0x80, 0x57, 0x41, 0x44, 0x61, 0x73, 0xA4]),
        ));

        let mut cluster = Vec::new();
        cluster.extend_from_slice(&mkv_elem(&[0xE7], &[0x00]));
        cluster.extend_from_slice(&mkv_elem(&[0xA3], &[0x81, 0x00, 0x00, 0x80, 0x4D, 0x80, 0x57, 0x41]));

        let mut segment = Vec::new();
        segment.extend_from_slice(&mkv_elem(&[0x15, 0x49, 0xA9, 0x66], &info));
        segment.extend_from_slice(&mkv_elem(&[0x16, 0x54, 0xAE, 0x6B], &tracks));
        segment.extend_from_slice(&mkv_elem(&[0x1F, 0x43, 0xB6, 0x75], &cluster));

        let mut file = mkv_elem(&[0x1A, 0x45, 0xDF, 0xA3], &mkv_elem(&[0x42, 0x86], &[1]));
        file.extend_from_slice(&mkv_elem(&[0x18, 0x53, 0x80, 0x67], &segment));

        verify_clean_metadata(&file)
            .expect("clean MKV with forbidden byte pairs in Title/Tracks/Cluster must pass");
    }

    #[test]
    fn mkv_info_larger_than_256_bytes_still_rejects_trailing_forbidden_element() {
        let mut info = Vec::new();
        info.extend_from_slice(&mkv_elem(&[0x2A, 0xD7, 0xB1], &[0x0F, 0x42, 0x40]));
        info.extend_from_slice(&mkv_elem(&[0x7B, 0xA9], &vec![b'A'; 300]));
        info.extend_from_slice(&mkv_elem(&[0x4D, 0x80], b""));

        let mut segment = Vec::new();
        segment.extend_from_slice(&mkv_elem(&[0x15, 0x49, 0xA9, 0x66], &info));

        let mut file = mkv_elem(&[0x1A, 0x45, 0xDF, 0xA3], &mkv_elem(&[0x42, 0x86], &[1]));
        file.extend_from_slice(&mkv_elem(&[0x18, 0x53, 0x80, 0x67], &segment));

        let err = verify_clean_metadata(&file).unwrap_err();
        assert!(err.contains("MuxingApp"), "{err}");
    }
}
