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
];

/// MP4 metadata boxes that carry provenance rather than playback information.
pub const FORBIDDEN_MP4_BOXES: &[&[u8; 4]] = &[
    b"\xa9too", // encoded-by
    b"\xa9xyz", // location / geodata
    b"\xa9enc", // encoded-by (alternate spelling)
    b"\xa9day", // date
    b"loci",    // location box
    b"gps ",    // geodata
];

/// Matroska `Info` elements that carry provenance.
pub const FORBIDDEN_MKV_ELEMENTS: &[(&[u8; 2], &str)] = &[
    (&[0x4D, 0x80], "MuxingApp"),
    (&[0x57, 0x41], "WritingApp"),
    (&[0x44, 0x61], "DateUTC"),
];

/// Verify that a finished container obeys the playback-only metadata rule.
///
/// Checks for tool and encoder strings, provenance and geodata boxes, and
/// non-zero creation or modification timestamps in the MP4 movie header.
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
        for tag in FORBIDDEN_MP4_BOXES {
            if bytes.windows(4).any(|w| w == tag.as_slice()) {
                return Err(format!(
                    "forbidden MP4 metadata box found: {:?}",
                    String::from_utf8_lossy(*tag)
                ));
            }
        }
        if let Some(pos) = bytes.windows(4).position(|w| w == b"mvhd") {
            if pos + 16 <= bytes.len() && bytes[pos + 4] == 0 {
                let ctime = u32::from_be_bytes([
                    bytes[pos + 8],
                    bytes[pos + 9],
                    bytes[pos + 10],
                    bytes[pos + 11],
                ]);
                let mtime = u32::from_be_bytes([
                    bytes[pos + 12],
                    bytes[pos + 13],
                    bytes[pos + 14],
                    bytes[pos + 15],
                ]);
                if ctime != 0 || mtime != 0 {
                    return Err(format!(
                        "non-zero MP4 mvhd timestamps: creation={ctime} mod={mtime}"
                    ));
                }
            }
        }
    }
    if bytes.len() >= 4 && &bytes[0..4] == &[0x1A, 0x45, 0xDF, 0xA3] {
        if let Some(pos) = bytes.windows(4).position(|w| w == [0x15, 0x49, 0xA9, 0x66]) {
            let info_slice = &bytes[pos..bytes.len().min(pos + 256)];
            for (tag, name) in FORBIDDEN_MKV_ELEMENTS {
                if info_slice.windows(2).any(|w| w == *tag) {
                    return Err(format!("forbidden Matroska Info element found: {name}"));
                }
            }
        }
    }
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
        || lower.contains("/tmp/")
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

    #[test]
    fn tool_strings_are_rejected() {
        let mut file = b"....ftypisom".to_vec();
        file.extend_from_slice(b"Lavf60.16.100");
        let err = verify_clean_metadata(&file).unwrap_err();
        assert!(err.contains("Lavf"), "{err}");
    }

    #[test]
    fn geodata_and_provenance_boxes_are_rejected() {
        let mut file = b"....ftypisom".to_vec();
        file.extend_from_slice(b"\xa9xyz");
        let err = verify_clean_metadata(&file).unwrap_err();
        assert!(err.contains("xyz"), "{err}");
    }

    #[test]
    fn a_clean_file_passes() {
        let file = b"....ftypisom\x00\x00\x00\x18moov....mvhd\x00\x00\x00\x00\x00\x00\x00\x00";
        verify_clean_metadata(file).expect("clean file");
    }

    #[test]
    fn non_zero_movie_header_timestamps_are_rejected() {
        let mut file = b"....ftypisom".to_vec();
        file.extend_from_slice(b"mvhd");
        file.extend_from_slice(&[0, 0, 0, 0]);
        file.extend_from_slice(&0x1234_5678u32.to_be_bytes());
        file.extend_from_slice(&0u32.to_be_bytes());
        let err = verify_clean_metadata(&file).unwrap_err();
        assert!(err.contains("timestamps"), "{err}");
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
