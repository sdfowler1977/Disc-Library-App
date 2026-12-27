//! CD-TEXT: the metadata an audio CD can carry about its album and tracks.
//!
//! A CD-TEXT pack is 18 bytes: a type, the item it belongs to, a sequence
//! number, a character position, twelve character bytes, and a CRC-16
//! checkword over the first sixteen bytes. Packs of one type carry a list of
//! items - the album first, then every track - with a NUL between them.
//!
//! Two pack numberings exist. The MMC numbers the title pack `0x81` and the
//! performer pack `0x82`; this product's authoring writes the title pack as
//! `0x80` and the performer pack as `0x81`. The size-information pack says
//! how many title and performer packs the disc holds, which is enough to
//! tell the two numberings apart.

use crate::disc_mastering::cdda::cdtext_crc16;
use std::collections::BTreeMap;

/// The size of one CD-TEXT pack.
pub const PACK_BYTES: usize = 18;
/// The size of a pack's header and body, before the checkword.
pub const PACK_BODY_BYTES: usize = 16;
/// The number of character bytes one pack carries.
pub const PACK_TEXT_BYTES: usize = 12;

/// The pack type the MMC gives the size information.
pub const PACK_SIZE_INFO: u8 = 0x8f;

/// The pack numbering the MMC defines.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Convention {
    /// The MMC numbering: `0x81` carries the title, `0x82` the performer.
    #[default]
    Mmc,
    /// The numbering this product's authoring writes: `0x80` carries the
    /// title, `0x81` the performer.
    Product,
}

/// What a pack holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackKind {
    /// The pack header the MMC places at the head of the block.
    PackHeader,
    AlbumTitle,
    Performer,
    Songwriter,
    Composer,
    Arranger,
    Message,
    Genre,
    Keywords,
    /// The closed information, which carries the recording's codes.
    ClosedInfo,
    SizeInfo,
    /// A pack type this parser does not name.
    Other(u8),
}

/// One CD-TEXT pack.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pack {
    pub kind: PackKind,
    /// The pack type byte exactly as the disc carries it.
    pub raw_type: u8,
    /// The item the pack belongs to: zero for the disc, the track number for
    /// a track.
    pub track: u8,
    pub sequence: u8,
    pub character_position: u8,
    /// The pack's character bytes, decoded.
    pub text: String,
    /// The pack's character bytes, exactly as the disc carries them. The
    /// items are cut apart on the NUL bytes, so the raw bytes are what the
    /// parser needs and the decoded text is only for reading.
    pub bytes: [u8; PACK_TEXT_BYTES],
    /// Whether the checkword over the pack's first sixteen bytes matched.
    pub checkword_valid: bool,
}

/// The CD-TEXT of one track.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TrackText {
    pub title: Option<String>,
    pub performer: Option<String>,
    pub songwriter: Option<String>,
    pub composer: Option<String>,
    pub arranger: Option<String>,
}

/// The CD-TEXT of a disc.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CdText {
    /// The album title.
    pub album_title: Option<String>,
    /// The album performer (track 0 of the performer packs).
    pub album_performer: Option<String>,
    /// The CD-TEXT of every track that carries any.
    pub tracks: BTreeMap<u8, TrackText>,
    /// The disc message.
    pub message: Option<String>,
    /// The audio genre.
    pub genre: Option<String>,
    /// The keywords.
    pub keywords: Option<String>,
    /// The closed information, as the raw bytes the disc carries.
    pub closed_info: Vec<u8>,
    /// The character code the disc declares.
    pub character_code: Option<u8>,
    /// The first and last track the disc declares in its size information.
    pub first_track: Option<u8>,
    pub last_track: Option<u8>,
    /// Every pack the disc carried, in the order they arrived.
    pub packs: Vec<Pack>,
    /// The pack numbering the disc uses.
    pub convention: Convention,
}

impl CdText {
    /// The CD-TEXT of one track.
    pub fn track(&self, number: u8) -> Option<&TrackText> {
        self.tracks.get(&number)
    }

    /// The title of one track.
    pub fn track_title(&self, number: u8) -> Option<&str> {
        self.track(number).and_then(|t| t.title.as_deref())
    }

    /// The performer of one track.
    pub fn track_performer(&self, number: u8) -> Option<&str> {
        self.track(number).and_then(|t| t.performer.as_deref())
    }

    /// Whether the disc carries any CD-TEXT at all.
    pub fn is_empty(&self) -> bool {
        self.album_title.is_none()
            && self.album_performer.is_none()
            && self.tracks.is_empty()
            && self.message.is_none()
            && self.genre.is_none()
            && self.keywords.is_none()
    }
}

/// Parse the CD-TEXT pack area of a disc or a `.cdt` file.
///
/// The packs may sit at the head of the buffer or behind a short header, so
/// the alignment is found by checking which offset gives the most packs a
/// valid checkword.
pub fn parse(bytes: &[u8]) -> Result<CdText, String> {
    let offset = discover_offset(bytes);
    if offset == usize::MAX {
        return Err("cd_rip: the CD-TEXT area holds no 18-byte pack".to_owned());
    }
    let pack_count = (bytes.len() - offset) / PACK_BYTES;
    if pack_count == 0 {
        return Err("cd_rip: the CD-TEXT area holds no 18-byte pack".to_owned());
    }
    let mut packs = Vec::new();
    packs
        .try_reserve_exact(pack_count)
        .map_err(|e| format!("cd_rip: cannot allocate CD-TEXT pack list ({pack_count} packs): {e}"))?;
    let mut cursor = offset;
    while cursor + PACK_BYTES <= bytes.len() {
        let raw = &bytes[cursor..cursor + PACK_BYTES];
        packs.push(parse_pack(raw));
        cursor += PACK_BYTES;
    }
    Ok(assemble(packs))
}

/// Find the offset the packs start at.
fn discover_offset(bytes: &[u8]) -> usize {
    let mut best = (0usize, 0usize, usize::MAX); // (valid, packs, offset)
    let limit = PACK_BYTES.min(bytes.len());
    for offset in 0..limit {
        let total = (bytes.len() - offset) / PACK_BYTES;
        if total == 0 {
            continue;
        }
        let mut valid = 0usize;
        let mut cursor = offset;
        while cursor + PACK_BYTES <= bytes.len() {
            let raw = &bytes[cursor..cursor + PACK_BYTES];
            if checkword_valid(raw) {
                valid += 1;
            }
            cursor += PACK_BYTES;
        }
        let candidate = (valid, total, offset);
        if candidate.0 > best.0 || (candidate.0 == best.0 && candidate.1 > best.1) {
            best = candidate;
        }
    }
    best.2
}

/// Whether the checkword over a pack's first sixteen bytes matches.
pub fn checkword_valid(pack: &[u8]) -> bool {
    if pack.len() < PACK_BYTES {
        return false;
    }
    let mut body = [0u8; PACK_BODY_BYTES];
    body.copy_from_slice(&pack[..PACK_BODY_BYTES]);
    let expected = u16::from_be_bytes([pack[16], pack[17]]);
    cdtext_crc16(&body) == expected
}

/// Parse one pack.
fn parse_pack(raw: &[u8]) -> Pack {
    let body = &raw[..PACK_BODY_BYTES];
    let expected = u16::from_be_bytes([raw[16], raw[17]]);
    let mut body16 = [0u8; PACK_BODY_BYTES];
    body16.copy_from_slice(body);
    let mut bytes = [0u8; PACK_TEXT_BYTES];
    bytes.copy_from_slice(&body[4..4 + PACK_TEXT_BYTES]);
    Pack {
        kind: PackKind::Other(raw[0]),
        raw_type: raw[0],
        track: raw[1] & 0x7f,
        sequence: raw[2],
        character_position: raw[3] & 0x0f,
        text: decode_text(&bytes),
        bytes,
        checkword_valid: cdtext_crc16(&body16) == expected,
    }
}

/// Decode the character bytes of a pack or assembled item.
///
/// The MMC's character set is ISO 8859-1, but tools that write CD-TEXT
/// files often use UTF-8, so a buffer that is valid UTF-8 is read as UTF-8
/// and anything else is read as ISO 8859-1.
fn decode_text(bytes: &[u8]) -> String {
    let trimmed = match bytes.iter().rposition(|&b| b != 0) {
        Some(last) => &bytes[..=last],
        None => &[],
    };
    let text = match std::str::from_utf8(trimmed) {
        Ok(valid) => valid.to_owned(),
        Err(_) => trimmed.iter().map(|&b| b as char).collect(),
    };
    text.trim_end().to_owned()
}

/// Group the packs into the disc's CD-TEXT.
fn assemble(mut packs: Vec<Pack>) -> CdText {
    let size_info = read_size_info(&packs);
    let convention = detect_convention(&packs, size_info.as_deref());
    for pack in &mut packs {
        pack.kind = classify(convention, pack.raw_type);
    }

    let titles = items_of_kind(&packs, convention, |kind| {
        kind == PackKind::AlbumTitle
    });
    let performers = items_of_kind(&packs, convention, |kind| {
        kind == PackKind::Performer
    });
    let songwriters = items_of_kind(&packs, convention, |kind| {
        kind == PackKind::Songwriter
    });
    let composers = items_of_kind(&packs, convention, |kind| {
        kind == PackKind::Composer
    });
    let arrangers = items_of_kind(&packs, convention, |kind| {
        kind == PackKind::Arranger
    });
    let message = items_of_kind(&packs, convention, |kind| kind == PackKind::Message)
        .into_iter()
        .map(|(_, text)| text)
        .find(|item| !item.is_empty());
    let genre = items_of_kind(&packs, convention, |kind| kind == PackKind::Genre)
        .into_iter()
        .map(|(_, text)| text)
        .find(|item| !item.is_empty());
    let keywords = items_of_kind(&packs, convention, |kind| kind == PackKind::Keywords)
        .into_iter()
        .map(|(_, text)| text)
        .find(|item| !item.is_empty());

    let mut text = CdText {
        packs,
        convention,
        character_code: size_info.as_ref().map(|s| s[0]),
        first_track: size_info.as_ref().map(|s| s[1]),
        last_track: size_info.as_ref().map(|s| s[2]),
        message,
        genre,
        keywords,
        ..CdText::default()
    };
    if let Some(info) = size_info.as_ref() {
        text.closed_info = info[6..19.min(info.len())].to_vec();
    }

    if let Some((_, album)) = titles.iter().find(|(number, _)| *number == 0) {
        if !album.is_empty() {
            text.album_title = Some(album.clone());
        }
    }
    if let Some((_, album_performer)) = performers.iter().find(|(number, _)| *number == 0) {
        if !album_performer.is_empty() {
            text.album_performer = Some(album_performer.clone());
        }
    }
    for (number, title) in &titles {
        if *number == 0 || title.is_empty() {
            continue;
        }
        text.tracks
            .entry(*number)
            .or_default()
            .title = Some(title.clone());
    }
    for (number, performer) in &performers {
        if *number == 0 || performer.is_empty() {
            continue;
        }
        text.tracks
            .entry(*number)
            .or_default()
            .performer = Some(performer.clone());
    }
    for (number, songwriter) in &songwriters {
        if *number == 0 || songwriter.is_empty() {
            continue;
        }
        text.tracks
            .entry(*number)
            .or_default()
            .songwriter = Some(songwriter.clone());
    }
    for (number, composer) in &composers {
        if *number == 0 || composer.is_empty() {
            continue;
        }
        text.tracks
            .entry(*number)
            .or_default()
            .composer = Some(composer.clone());
    }
    for (number, arranger) in &arrangers {
        if *number == 0 || arranger.is_empty() {
            continue;
        }
        text.tracks
            .entry(*number)
            .or_default()
            .arranger = Some(arranger.clone());
    }
    text
}

/// The size-information block: three packs of twelve bytes each.
fn read_size_info(packs: &[Pack]) -> Option<Vec<u8>> {
    let mut block = Vec::new();
    for pack in packs.iter().filter(|p| p.raw_type == PACK_SIZE_INFO) {
        block.extend_from_slice(&pack.bytes);
        if block.len() >= 36 {
            break;
        }
    }
    if block.len() >= 6 {
        Some(block)
    } else {
        None
    }
}

/// Tell the MMC numbering from the one this product's authoring writes.
fn detect_convention(packs: &[Pack], size_info: Option<&[u8]>) -> Convention {
    let count = |kind: u8| packs.iter().filter(|p| p.raw_type == kind).count();
    if let Some(info) = size_info {
        let titles = usize::from(info[4]);
        let performers = usize::from(info[5]);
        if count(0x80) == titles && count(0x81) == performers && count(0x82) == 0 {
            return Convention::Product;
        }
        if count(0x81) == titles && count(0x82) == performers {
            return Convention::Mmc;
        }
    }
    if count(0x82) == 0 && count(0x80) > 0 {
        return Convention::Product;
    }
    Convention::Mmc
}

/// The items a pack type carries, each with the number the disc gave it.
///
/// The MMC splits the items of one pack type across the packs of that type.
/// A NUL between the items ends one, and the character position tells where
/// in an item a pack's data begins: a pack whose character position is zero
/// begins an item and names it, while a pack that continues an item carries
/// on where the last one stopped.
fn items_of_kind(
    packs: &[Pack],
    convention: Convention,
    wanted: impl Fn(PackKind) -> bool,
) -> Vec<(u8, String)> {
    let mut items: Vec<(u8, String)> = Vec::new();
    let mut current: Vec<u8> = Vec::new();
    // The number the item being built will carry.
    let mut pending: Option<u8> = None;
    // The number the last item that ended was given.
    let mut last: Option<u8> = None;

    for pack in packs {
        if !wanted(classify(convention, pack.raw_type)) {
            continue;
        }
        if pack.character_position == 0 {
            // The pack begins an item and names it, so the item still open
            // ends here.
            end_item(&mut items, &mut current, &mut pending, &mut last);
            pending = Some(pack.track);
        }
        for &byte in &pack.bytes {
            if byte == 0 {
                // A NUL ends the item, even when the item carried no text.
                end_item(&mut items, &mut current, &mut pending, &mut last);
            } else {
                current.push(byte);
            }
        }
    }
    end_item(&mut items, &mut current, &mut pending, &mut last);
    items
}

/// End the item being built, decode its assembled bytes as UTF-8 (with
/// ISO 8859-1 fallback), and give it the number it carries.
fn end_item(
    items: &mut Vec<(u8, String)>,
    current: &mut Vec<u8>,
    pending: &mut Option<u8>,
    last: &mut Option<u8>,
) {
    let number = pending
        .take()
        .unwrap_or_else(|| last.map(|seen| seen.saturating_add(1)).unwrap_or(0));
    if !current.is_empty() {
        let raw = std::mem::take(current);
        let decoded = decode_text(&raw);
        if !decoded.is_empty() {
            items.push((number, decoded));
        }
    }
    *last = Some(number);
}

/// Name the pack type under a numbering.
fn classify(convention: Convention, raw_type: u8) -> PackKind {
    match convention {
        Convention::Product => match raw_type {
            0x80 => PackKind::AlbumTitle,
            0x81 => PackKind::Performer,
            PACK_SIZE_INFO => PackKind::SizeInfo,
            other => PackKind::Other(other),
        },
        Convention::Mmc => match raw_type {
            0x80 => PackKind::PackHeader,
            0x81 => PackKind::AlbumTitle,
            0x82 => PackKind::Performer,
            0x83 => PackKind::Songwriter,
            0x84 => PackKind::Composer,
            0x85 => PackKind::Arranger,
            0x86 => PackKind::Message,
            0x87 => PackKind::Genre,
            0x88 => PackKind::Keywords,
            0x8d => PackKind::ClosedInfo,
            PACK_SIZE_INFO => PackKind::SizeInfo,
            other => PackKind::Other(other),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::disc_mastering::cdda::{CddaMasterSpec, CddaTrackSpec};

    fn pack(raw_type: u8, track: u8, sequence: u8, text: &str) -> [u8; 18] {
        pack_at(raw_type, track, sequence, 0, text)
    }

    fn pack_bytes_at(
        raw_type: u8,
        track: u8,
        sequence: u8,
        character_position: u8,
        bytes: &[u8],
    ) -> [u8; 18] {
        let mut body = [0u8; PACK_BODY_BYTES];
        body[0] = raw_type;
        body[1] = track;
        body[2] = sequence;
        body[3] = character_position & 0x0f;
        let take = bytes.len().min(PACK_TEXT_BYTES);
        body[4..4 + take].copy_from_slice(&bytes[..take]);
        let crc = cdtext_crc16(&body);
        let mut pack = [0u8; 18];
        pack[..PACK_BODY_BYTES].copy_from_slice(&body);
        pack[16..18].copy_from_slice(&crc.to_be_bytes());
        pack
    }

    fn pack_at(
        raw_type: u8,
        track: u8,
        sequence: u8,
        character_position: u8,
        text: &str,
    ) -> [u8; 18] {
        pack_bytes_at(raw_type, track, sequence, character_position, text.as_bytes())
    }

    #[test]
    fn the_products_own_cdtext_file_reads_back() {
        let scratch = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat")
            .join("tmp");
        let spec = CddaMasterSpec {
            album_title: "Night Sessions".to_owned(),
            album_performer: "The Lantern Orchestra".to_owned(),
            songwriter: None,
            genre: None,
            date: None,
            catalog: None,
            tracks: vec![
                CddaTrackSpec {
                    source_path: scratch.join("a.wav"),
                    title: "Opening".to_owned(),
                    performer: "The Lantern".to_owned(),
                    songwriter: None,
                    isrc: None,
                    pregap_frames: 0,
                },
                CddaTrackSpec {
                    source_path: scratch.join("b.wav"),
                    title: "Closing".to_owned(),
                    performer: "Guest Soloist".to_owned(),
                    songwriter: None,
                    isrc: None,
                    pregap_frames: 0,
                },
            ],
            write_cdtext_binary: true,
        };
        let bytes = crate::disc_mastering::cdda::build_cdtext_binary(&spec);
        let text = parse(&bytes).expect("the product's CD-TEXT reads back");
        assert_eq!(text.convention, Convention::Product);
        assert_eq!(text.album_title.as_deref(), Some("Night Sessions"));
        assert_eq!(
            text.album_performer.as_deref(),
            Some("The Lantern Orchestra")
        );
        assert_eq!(text.track_title(1), Some("Opening"));
        assert_eq!(text.track_title(2), Some("Closing"));
        assert_eq!(text.track_performer(1), Some("The Lantern"));
        assert_eq!(text.track_performer(2), Some("Guest Soloist"));
        assert!(text.packs.iter().any(|p| p.kind == PackKind::AlbumTitle));
        assert!(text.packs.iter().any(|p| p.kind == PackKind::Performer));
    }

    #[test]
    fn a_pack_behind_a_short_header_is_still_found() {
        let mut bytes = vec![0u8; 4];
        bytes.extend_from_slice(&pack(0x81, 0, 0, "Album"));
        bytes.extend_from_slice(&pack(0x81, 1, 1, "Track One"));
        let text = parse(&bytes).expect("the packs behind a header parse");
        assert_eq!(text.convention, Convention::Mmc);
        assert_eq!(text.album_title.as_deref(), Some("Album"));
        assert_eq!(text.track_title(1), Some("Track One"));
    }

    #[test]
    fn a_pack_that_holds_two_items_keeps_both() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&pack(0x81, 0, 0, "Album\0Second"));
        let text = parse(&bytes).expect("the split pack parses");
        assert_eq!(text.album_title.as_deref(), Some("Album"));
        assert_eq!(text.track_title(1), Some("Second"));
    }

    #[test]
    fn an_item_that_spans_two_packs_is_joined() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&pack(0x81, 0, 0, "Very Long Ti"));
        // The second pack continues the item: its character position says
        // where in the item its data begins.
        bytes.extend_from_slice(&pack_at(0x81, 0, 1, 12, "tle Name"));
        let text = parse(&bytes).expect("the spanning packs parse");
        assert_eq!(text.album_title.as_deref(), Some("Very Long Title Name"));
    }

    #[test]
    fn a_broken_checkword_is_reported() {
        let mut bytes = pack(0x81, 0, 0, "Album").to_vec();
        bytes[16] ^= 0xff;
        let text = parse(&bytes).expect("the pack still parses");
        assert!(!text.packs[0].checkword_valid);
    }

    #[test]
    fn utf8_and_album_performer_decode_across_pack_boundaries_with_latin1_fallback() {
        // Multi-byte UTF-8 title split across two 12-byte packs:
        // "01234567890" (11 bytes) + first byte of 'é' (0xC3) in pack 0,
        // second byte of 'é' (0xA9) + " 東京" in pack 1.
        let title_bytes = "01234567890é 東京".as_bytes();
        assert_eq!(title_bytes[11], 0xc3);
        assert_eq!(title_bytes[12], 0xa9);

        let album_perf = "Björk & Ensemble".as_bytes();
        let track1_perf = "Élodie".as_bytes();

        let mut bytes = Vec::new();
        bytes.extend_from_slice(&pack_bytes_at(0x81, 0, 0, 0, &title_bytes[..12]));
        bytes.extend_from_slice(&pack_bytes_at(0x81, 0, 1, 12, &title_bytes[12..]));
        // Track 1 title in ISO-8859-1 (invalid UTF-8 0xE9 -> 'é' via fallback).
        bytes.extend_from_slice(&pack_bytes_at(0x81, 1, 2, 0, b"Caf\xe9 Noir"));
        // Album performer (track 0) spanning two packs with UTF-8 'ö', plus Track 1 performer
        // whose trailing byte continues into pack 5.
        bytes.extend_from_slice(&pack_bytes_at(0x82, 0, 3, 0, &album_perf[..12]));
        let mut perf_tail = Vec::new();
        perf_tail.extend_from_slice(&album_perf[12..]);
        perf_tail.push(0);
        perf_tail.extend_from_slice(track1_perf);
        assert_eq!(perf_tail.len(), PACK_TEXT_BYTES + 1);
        bytes.extend_from_slice(&pack_bytes_at(0x82, 0, 4, 12, &perf_tail[..PACK_TEXT_BYTES]));
        let track1_continued_pos = (track1_perf.len() - (perf_tail.len() - PACK_TEXT_BYTES)) as u8;
        bytes.extend_from_slice(&pack_bytes_at(
            0x82,
            1,
            5,
            track1_continued_pos,
            &perf_tail[PACK_TEXT_BYTES..],
        ));

        let text = parse(&bytes).expect("UTF-8 and Latin-1 CD-TEXT parses");
        assert!(text.packs.iter().all(|pack| pack.checkword_valid));
        assert_eq!(text.convention, Convention::Mmc);
        assert_eq!(text.album_title.as_deref(), Some("01234567890é 東京"));
        assert_eq!(text.track_title(1), Some("Café Noir"));
        assert_eq!(text.album_performer.as_deref(), Some("Björk & Ensemble"));
        assert_eq!(text.track_performer(1), Some("Élodie"));
    }
}
