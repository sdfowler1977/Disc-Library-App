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
    if bytes.len() >= 4 && &bytes[0..4] == &[0x1A, 0x45, 0xDF, 0xA3] {
        if let Some(pos) = bytes.windows(4).position(|w| w == [0x15, 0x49, 0xA9, 0x66]) {
            let info_slice = matroska_info_slice(bytes, pos);
            for (tag, name) in FORBIDDEN_MKV_ELEMENTS {
                if info_slice.windows(2).any(|w| w == *tag) {
                    return Err(format!("forbidden Matroska Info element found: {name}"));
                }
            }
        }
    }
    Ok(())
}

/// Stream-scan any `Read` source in bounded chunks (~1 MiB) for `FORBIDDEN_STRINGS`
/// without loading the entire file into memory.
pub fn verify_no_forbidden_strings_streaming<R: std::io::Read>(
    mut reader: R,
) -> Result<(), String> {
    let max_needle = FORBIDDEN_STRINGS
        .iter()
        .map(|s| s.len())
        .max()
        .unwrap_or(1);
    let overlap = max_needle.saturating_sub(1);
    const CHUNK_BYTES: usize = 1024 * 1024;
    let mut buf = vec![0u8; overlap + CHUNK_BYTES];
    let mut carry = 0usize;
    loop {
        let n = reader
            .read(&mut buf[carry..carry + CHUNK_BYTES])
            .map_err(|e| format!("Stream scan metadata: {e}"))?;
        if n == 0 {
            break;
        }
        let valid_len = carry + n;
        let valid = &buf[..valid_len];
        for needle in FORBIDDEN_STRINGS {
            if valid.windows(needle.len()).any(|w| w == *needle) {
                return Err(format!(
                    "forbidden metadata/encoder string found: {}",
                    String::from_utf8_lossy(needle)
                ));
            }
        }
        if overlap > 0 {
            let keep = valid_len.min(overlap);
            buf.copy_within(valid_len - keep..valid_len, 0);
            carry = keep;
        }
    }
    Ok(())
}

/// Stream-scan a file on disk for `FORBIDDEN_STRINGS` using constant (~1 MiB) RAM.
pub fn verify_no_forbidden_strings_file(path: &std::path::Path) -> Result<(), String> {
    let file = std::fs::File::open(path)
        .map_err(|e| format!("Open {} for metadata scan: {e}", path.display()))?;
    verify_no_forbidden_strings_streaming(file)
}

/// Slice the exact payload of a Matroska/WebM `Info` element when its EBML
/// size field is well-formed, falling back to a bounded prefix otherwise.
fn matroska_info_slice(bytes: &[u8], info_pos: usize) -> &[u8] {
    let size_pos = info_pos + 4;
    if let Some(&first) = bytes.get(size_pos) {
        if first != 0 {
            let width = first.leading_zeros() as usize + 1;
            if width <= 8 && size_pos + width <= bytes.len() {
                let mask = if width == 8 { 0u8 } else { (1u8 << (8 - width)) - 1 };
                let mut len = u64::from(first & mask);
                let mut unknown = (first & mask) == mask;
                for &b in &bytes[size_pos + 1..size_pos + width] {
                    len = (len << 8) | u64::from(b);
                    if b != 0xFF {
                        unknown = false;
                    }
                }
                if !unknown {
                    let start = size_pos + width;
                    let end = start
                        .saturating_add(usize::try_from(len).unwrap_or(usize::MAX))
                        .min(bytes.len());
                    return &bytes[start..end];
                }
            }
        }
    }
    &bytes[info_pos..bytes.len().min(info_pos + 256)]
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
}
