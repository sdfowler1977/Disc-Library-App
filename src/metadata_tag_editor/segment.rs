// ---------------------------------------------------------------------------
// Matroska / WebM (RFC 9559 EBML Tags + streaming Segment rewrite)
// ---------------------------------------------------------------------------

const EBML_ID: u32 = 0x1A45_DFA3;
const SEGMENT_ID: u32 = 0x1853_8067;
const DOCTYPE_ID: u32 = 0x4282;
const TAGS_ID: u32 = 0x1254_C367;
const INFO_ID: u32 = 0x1549_A966;
/// Segment Info Title (`0x7BA9`).
const TITLE_ID: u32 = 0x7BA9;
/// RFC 9559 Matroska `Tag` (`0x7373`).
const TAG_ID: u32 = 0x7373;
/// RFC 9559 Matroska `Targets` (`0x63C0`), mandatory master element under `Tag`.
const TARGETS_ID: u32 = 0x63C0;
/// RFC 9559 Matroska `TargetTypeValue` (`0x68CA`) under `Targets`.
const TARGET_TYPE_VALUE_ID: u32 = 0x68CA;
/// RFC 9559 Matroska `TagTrackUID` (`0x63C5`) under `Targets`.
const TAG_TRACK_UID_ID: u32 = 0x63C5;
/// RFC 9559 Matroska `TagEditionUID` (`0x63C9`) under `Targets`.
const TAG_EDITION_UID_ID: u32 = 0x63C9;
/// RFC 9559 Matroska `TagChapterUID` (`0x63C4`) under `Targets`.
const TAG_CHAPTER_UID_ID: u32 = 0x63C4;
/// RFC 9559 Matroska `TagAttachmentUID` (`0x63C6`) under `Targets`.
const TAG_ATTACHMENT_UID_ID: u32 = 0x63C6;
const SIMPLE_TAG_ID: u32 = 0x67C8;
const TAG_NAME_ID: u32 = 0x45A3;
const TAG_STRING_ID: u32 = 0x4487;
const BINARY_TAG_ID: u32 = 0x4485;
const CRC_ID: u32 = 0xBF;
const WRITING_APP_ID: u32 = 0x5741;
const MUXING_APP_ID: u32 = 0x4D80;
const SEGMENT_FILENAME_ID: u32 = 0x7384;
const PREV_FILENAME_ID: u32 = 0x3C83AB;
const NEXT_FILENAME_ID: u32 = 0x3E83BB;
const SEEK_HEAD_ID: u32 = 0x114D_9B74;
const SEEK_ID: u32 = 0x4DBB;
const SEEK_POSITION_ID: u32 = 0x53AC;
const SEEK_TARGET_ID: u32 = 0x53AB;
const CUES_ID: u32 = 0x1C53_BB6B;
const CUE_POINT_ID: u32 = 0x00BB;
const CUE_TRACK_POSITIONS_ID: u32 = 0x00B7;
const CUE_CLUSTER_POSITION_ID: u32 = 0x00F1;

#[derive(Clone)]
struct EbmlFileSpan {
    id: u32,
    start: u64,
    data_start: u64,
    data_end: u64,
}

#[derive(Clone)]
struct Ebml {
    id: u32,
    start: usize,
    data_start: usize,
    data_end: usize,
}

fn ebml_id_len(first: u8) -> usize {
    if first & 0x80 != 0 {
        1
    } else if first & 0x40 != 0 {
        2
    } else if first & 0x20 != 0 {
        3
    } else {
        4
    }
}

fn ebml_size_len(first: u8) -> usize {
    if first & 0x80 != 0 {
        1
    } else if first & 0x40 != 0 {
        2
    } else if first & 0x20 != 0 {
        3
    } else if first & 0x10 != 0 {
        4
    } else if first & 0x08 != 0 {
        5
    } else if first & 0x04 != 0 {
        6
    } else if first & 0x02 != 0 {
        7
    } else {
        8
    }
}

fn scan_ebml_elem_file(file: &mut File, pos: u64, hi: u64) -> R<EbmlFileSpan> {
    if pos >= hi {
        return Err("The EBML element does not fit".into());
    }
    let avail = (hi - pos).min(12) as usize;
    let mut buf = [0u8; 12];
    file.seek(SeekFrom::Start(pos))
        .map_err(|e| format!("Failed to seek EBML element: {e}"))?;
    file.read_exact(&mut buf[..avail])
        .map_err(|e| format!("Failed to read EBML element header: {e}"))?;
    let id_len = ebml_id_len(buf[0]);
    if id_len + 1 > avail {
        return Err("The EBML element header is truncated".into());
    }
    let mut id: u32 = 0;
    for byte in &buf[..id_len] {
        id = (id << 8) | (*byte as u32);
    }
    let size_len = ebml_size_len(buf[id_len]);
    if id_len + size_len > avail {
        return Err("The EBML element size is truncated".into());
    }
    let mask = (1u64 << (8 - size_len)) - 1;
    let mut size: u64 = (buf[id_len] as u64) & mask;
    for byte in &buf[id_len + 1..id_len + size_len] {
        size = (size << 8) | (*byte as u64);
    }
    let data_start = pos + (id_len + size_len) as u64;
    let unknown = size == (1u64 << (7 * size_len)) - 1;
    let data_end = if unknown {
        hi
    } else {
        data_start
            .checked_add(size)
            .ok_or_else(|| "The EBML element size overflows".to_owned())?
    };
    if data_end > hi {
        return Err("The EBML element does not fit its parent".into());
    }
    Ok(EbmlFileSpan {
        id,
        start: pos,
        data_start,
        data_end,
    })
}

fn scan_ebml_children_file(file: &mut File, lo: u64, hi: u64) -> R<Vec<EbmlFileSpan>> {
    let mut out = Vec::new();
    let mut pos = lo;
    while pos < hi {
        let elem = scan_ebml_elem_file(file, pos, hi)?;
        pos = elem.data_end;
        reserve_entry(&mut out, "EBML file spans")?;
        out.push(elem);
    }
    Ok(out)
}

fn parse_ebml_elem(bytes: &[u8], pos: usize, hi: usize) -> R<Ebml> {
    if pos >= hi {
        return Err("The EBML element does not fit".into());
    }
    let id_len = ebml_id_len(bytes[pos]);
    if pos + id_len + 1 > hi {
        return Err("The EBML element header is truncated".into());
    }
    let mut id: u32 = 0;
    for index in 0..id_len {
        id = (id << 8) | bytes[pos + index] as u32;
    }
    let size_pos = pos + id_len;
    let size_len = ebml_size_len(bytes[size_pos]);
    if size_pos + size_len > hi {
        return Err("The EBML element size is truncated".into());
    }
    let mask = (1u64 << (8 - size_len)) - 1;
    let mut size: u64 = (bytes[size_pos] as u64) & mask;
    for index in 1..size_len {
        size = (size << 8) | bytes[size_pos + index] as u64;
    }
    let data_start = size_pos + size_len;
    let unknown = size == (1u64 << (7 * size_len)) - 1;
    let data_end = if unknown {
        hi
    } else {
        data_start
            .checked_add(usize::try_from(size).map_err(|_| "EBML element size overflow")?)
            .ok_or_else(|| "EBML element size overflow".to_owned())?
    };
    if data_end > hi {
        return Err("The EBML element does not fit its parent".into());
    }
    Ok(Ebml {
        id,
        start: pos,
        data_start,
        data_end,
    })
}

fn walk_ebml(bytes: &[u8], lo: usize, hi: usize) -> R<Vec<Ebml>> {
    let mut out = Vec::new();
    let mut pos = lo;
    while pos < hi {
        let elem = parse_ebml_elem(bytes, pos, hi)?;
        pos = elem.data_end;
        reserve_entry(&mut out, "EBML spans")?;
        out.push(elem);
    }
    Ok(out)
}

fn read_ebml_uint(bytes: &[u8], elem: &Ebml) -> Option<u64> {
    let data = &bytes[elem.data_start..elem.data_end];
    if data.len() > 8 {
        return None;
    }
    let mut value: u64 = 0;
    for byte in data {
        value = (value << 8) | *byte as u64;
    }
    Some(value)
}

fn uint_bytes(value: u64) -> Vec<u8> {
    let bytes = value.to_be_bytes();
    let first = bytes.iter().position(|byte| *byte != 0).unwrap_or(7);
    bytes[first..].to_vec()
}

fn ebml_write_id(out: &mut Vec<u8>, id: u32) {
    if id > 0x00FF_FFFF {
        out.extend_from_slice(&id.to_be_bytes());
    } else if id > 0x0000_FFFF {
        out.extend_from_slice(&id.to_be_bytes()[1..4]);
    } else if id > 0x0000_00FF {
        out.extend_from_slice(&(id as u16).to_be_bytes());
    } else {
        out.push(id as u8);
    }
}

fn ebml_write_size_u64(out: &mut Vec<u8>, len: u64) {
    if len < 0x7F {
        out.push(0x80 | (len as u8));
    } else if len < 0x3FFF {
        out.extend_from_slice(&(0x4000u16 | (len as u16)).to_be_bytes());
    } else if len < 0x1F_FFFF {
        out.extend_from_slice(&(0x20_0000u32 | (len as u32)).to_be_bytes()[1..4]);
    } else if len < 0x0FFF_FFFF {
        out.extend_from_slice(&(0x1000_0000u32 | (len as u32)).to_be_bytes());
    } else {
        out.extend_from_slice(&(0x0100_0000_0000_0000u64 | len).to_be_bytes());
    }
}

fn ebml_elem(id: u32, body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + body.len());
    ebml_write_id(&mut out, id);
    ebml_write_size_u64(&mut out, body.len() as u64);
    out.extend_from_slice(body);
    out
}

fn ebml_reemit(bytes: &[u8], elem: &Ebml) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + elem.data_end - elem.data_start);
    ebml_write_id(&mut out, elem.id);
    ebml_write_size_u64(&mut out, (elem.data_end - elem.data_start) as u64);
    out.extend_from_slice(&bytes[elem.data_start..elem.data_end]);
    out
}

fn ebml_reemit_verbatim(bytes: &[u8], elem: &Ebml) -> Vec<u8> {
    bytes[elem.start..elem.data_end].to_vec()
}

fn ebml_crc32(bytes: &[u8]) -> u32 {
    !ebml_crc32_update(!0u32, bytes)
}

fn ebml_crc32_update(mut crc: u32, bytes: &[u8]) -> u32 {
    if let Some(updated) = active_ebml_crc32_update(crc, bytes) {
        return updated;
    }
    for byte in bytes {
        crc ^= *byte as u32;
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xEDB8_8320 & (0u32.wrapping_sub(crc & 1)));
        }
    }
    crc
}

fn ebml_master_with_crc(id: u32, old: &[u8], body: &[u8]) -> R<Vec<u8>> {
    let old_children = walk_ebml(old, 0, old.len())?;
    if old_children.first().is_some_and(|child| child.id == CRC_ID) {
        let mut with_crc = ebml_elem(CRC_ID, &ebml_crc32(body).to_le_bytes());
        with_crc.extend_from_slice(body);
        Ok(ebml_elem(id, &with_crc))
    } else {
        Ok(ebml_elem(id, body))
    }
}

fn ebml_body_without_crc(bytes: &[u8]) -> R<Vec<u8>> {
    let children = walk_ebml(bytes, 0, bytes.len())?;
    let start = children
        .first()
        .filter(|child| child.id == CRC_ID)
        .map_or(0, |child| child.data_end);
    Ok(bytes[start..].to_vec())
}

fn read_ebml_doctype_file(file: &mut File, file_len: u64, budget: &IoBudget) -> R<String> {
    let header = scan_ebml_elem_file(file, 0, file_len)?;
    if header.id != EBML_ID {
        return Err("The file does not start with the EBML header".into());
    }
    let header_body = budget.read_exact_at(
        file,
        header.data_start,
        header.data_end - header.data_start,
        "EBML header",
    )?;
    let children = walk_ebml(&header_body, 0, header_body.len())?;
    for child in children {
        if child.id == DOCTYPE_ID {
            return Ok(
                String::from_utf8_lossy(&header_body[child.data_start..child.data_end])
                    .into_owned(),
            );
        }
    }
    Err("The EBML header carries no DocType".into())
}

fn mkv_atom(tag: &str) -> &'static str {
    match tag {
        "title" => "TITLE",
        "artist" => "ARTIST",
        "album" => "ALBUM",
        "date" => "DATE",
        "genre" => "GENRE",
        "comment" => "COMMENT",
        "track" => "TRACKNUMBER",
        "show" => "SHOW",
        "season" => "SEASON",
        "episode" => "EPISODE",
        "copyright" => "COPYRIGHT",
        "language" => "LANGUAGE",
        "album_artist" => "ALBUM_ARTIST",
        "composer" => "COMPOSER",
        "conductor" => "CONDUCTOR",
        "disc" => "DISCNUMBER",
        "subtitle" => "SUBTITLE",
        "grouping" => "GROUPING",
        "publisher" => "PUBLISHER",
        "bpm" => "BPM",
        "isrc" => "ISRC",
        "catalog_number" => "CATALOG_NUMBER",
        "lyrics" => "LYRICS",
        "network" => "NETWORK",
        "synopsis" => "SUMMARY",
        "sort_title" => "TITLESORT",
        "sort_artist" => "ARTISTSORT",
        "sort_album" => "ALBUMSORT",
        _ => "",
    }
}

fn mkv_tag(name: &str) -> Option<&'static str> {
    let upper = name.to_ascii_uppercase();
    Some(match upper.as_str() {
        "TITLE" => "title",
        "ARTIST" => "artist",
        "ALBUM" => "album",
        "DATE" => "date",
        "GENRE" => "genre",
        "COMMENT" => "comment",
        "TRACKNUMBER" => "track",
        "SHOW" => "show",
        "SEASON" => "season",
        "EPISODE" => "episode",
        "COPYRIGHT" => "copyright",
        "LANGUAGE" => "language",
        "ALBUM_ARTIST" | "ALBUMARTIST" => "album_artist",
        "COMPOSER" => "composer",
        "CONDUCTOR" => "conductor",
        "DISCNUMBER" | "PART_NUMBER" => "disc",
        "SUBTITLE" => "subtitle",
        "GROUPING" => "grouping",
        "PUBLISHER" | "LABEL" => "publisher",
        "BPM" => "bpm",
        "ISRC" => "isrc",
        "CATALOG_NUMBER" | "CATALOGNUMBER" => "catalog_number",
        "LYRICS" | "UNSYNCEDLYRICS" => "lyrics",
        "NETWORK" => "network",
        "SUMMARY" | "SYNOPSIS" => "synopsis",
        "TITLESORT" => "sort_title",
        "ARTISTSORT" => "sort_artist",
        "ALBUMSORT" => "sort_album",
        _ => return None,
    })
}

struct MkvSimpleTag {
    name: String,
    value: String,
}

struct MkvGlobalTag {
    simple_tags: Vec<MkvSimpleTag>,
}

enum MkvTagItem {
    Global(MkvGlobalTag),
    /// A `<Tag>` targeting a specific track, edition, chapter, or attachment
    /// via nonzero UIDs; preserved byte-for-byte verbatim across writes/strips.
    Scoped,
    /// Non-`<Tag>` element inside `<Tags>` (e.g. `Void`), preserved verbatim.
    Other,
}

struct MkvFileLayout {
    segment: EbmlFileSpan,
    children: Vec<EbmlFileSpan>,
    tags_index: Option<usize>,
    info_index: Option<usize>,
    info_bytes: Option<Vec<u8>>,
    info_title: Option<String>,
    tag_items: Vec<MkvTagItem>,
    tag_payloads: Vec<(usize, Vec<u8>)>,
}

fn mkv_info_title(info_payload: &[u8]) -> Option<String> {
    let children = walk_ebml(info_payload, 0, info_payload.len()).ok()?;
    let title = children.iter().find(|elem| elem.id == TITLE_ID)?;
    let text = String::from_utf8(info_payload[title.data_start..title.data_end].to_vec()).ok()?;
    if text.is_empty() {
        None
    } else {
        Some(text)
    }
}

fn is_scoped_uid_id(id: u32) -> bool {
    matches!(
        id,
        TAG_TRACK_UID_ID | TAG_EDITION_UID_ID | TAG_CHAPTER_UID_ID | TAG_ATTACHMENT_UID_ID
    )
}

fn parse_mkv_tag_items(tags_payload: &[u8]) -> R<Vec<MkvTagItem>> {
    let tag_children = walk_ebml(tags_payload, 0, tags_payload.len())?;
    let mut items = Vec::with_capacity(tag_children.len());
    for child in &tag_children {
        if child.id != TAG_ID {
            items.push(MkvTagItem::Other);
            continue;
        }
        let inner = walk_ebml(tags_payload, child.data_start, child.data_end)?;
        let mut scoped = false;
        if let Some(targets) = inner.iter().find(|elem| elem.id == TARGETS_ID) {
            let target_fields = walk_ebml(tags_payload, targets.data_start, targets.data_end)?;
            for field in &target_fields {
                if is_scoped_uid_id(field.id) {
                    if read_ebml_uint(tags_payload, field).is_some_and(|uid| uid != 0) {
                        scoped = true;
                        break;
                    }
                }
            }
        }
        if scoped {
            items.push(MkvTagItem::Scoped);
            continue;
        }
        let mut simple_tags = Vec::new();
        for simple in inner.iter().filter(|elem| elem.id == SIMPLE_TAG_ID) {
            let fields = walk_ebml(tags_payload, simple.data_start, simple.data_end)?;
            let name = fields
                .iter()
                .find(|elem| elem.id == TAG_NAME_ID)
                .and_then(|elem| {
                    String::from_utf8(tags_payload[elem.data_start..elem.data_end].to_vec()).ok()
                });
            let value = fields
                .iter()
                .find(|elem| elem.id == TAG_STRING_ID)
                .and_then(|elem| {
                    String::from_utf8(tags_payload[elem.data_start..elem.data_end].to_vec()).ok()
                });
            if let Some(name) = name {
                simple_tags.push(MkvSimpleTag {
                    name,
                    value: value.unwrap_or_default(),
                });
            }
        }
        items.push(MkvTagItem::Global(MkvGlobalTag { simple_tags }));
    }
    Ok(items)
}

fn parse_mkv_file(file: &mut File, file_len: u64, budget: &IoBudget) -> R<MkvFileLayout> {
    let header = scan_ebml_elem_file(file, 0, file_len)?;
    if header.id != EBML_ID {
        return Err("The file does not start with the EBML header".into());
    }
    let top = scan_ebml_children_file(file, header.data_end, file_len)?;
    let segment = top
        .iter()
        .find(|elem| elem.id == SEGMENT_ID)
        .cloned()
        .ok_or_else(|| "The file carries no Segment element".to_owned())?;
    let children = scan_ebml_children_file(file, segment.data_start, segment.data_end)?;
    let tags_index = children.iter().position(|elem| elem.id == TAGS_ID);
    let info_index = children.iter().position(|elem| elem.id == INFO_ID);
    let info_bytes = match info_index {
        Some(idx) => {
            let info = &children[idx];
            Some(budget.read_exact_at(
                file,
                info.data_start,
                info.data_end - info.data_start,
                "Matroska Info element",
            )?)
        }
        None => None,
    };
    let info_title = info_bytes.as_deref().and_then(mkv_info_title);
    let mut tag_payloads = Vec::new();
    let mut tag_items = Vec::new();
    for (idx, tags) in children
        .iter()
        .enumerate()
        .filter(|(_, child)| child.id == TAGS_ID)
    {
        let tags_payload = budget.read_exact_at(
            file,
            tags.data_start,
            tags.data_end - tags.data_start,
            "Matroska Tags element",
        )?;
        tag_items.extend(parse_mkv_tag_items(&tags_payload)?);
        reserve_entry(&mut tag_payloads, "Matroska Tags masters")?;
        tag_payloads.push((idx, tags_payload));
    }
    Ok(MkvFileLayout {
        segment,
        children,
        tags_index,
        info_index,
        info_bytes,
        info_title,
        tag_items,
        tag_payloads,
    })
}

fn read_mkv_tags_file(file: &mut File, file_len: u64, budget: &IoBudget) -> R<TagMap> {
    let layout = parse_mkv_file(file, file_len, budget)?;
    let mut tags = TagMap::new();
    for item in &layout.tag_items {
        if let MkvTagItem::Global(global) = item {
            for simple in &global.simple_tags {
                if let Some(tag) = mkv_tag(&simple.name) {
                    if !tags.contains_key(tag) && !simple.value.is_empty() {
                        tags.insert(tag.to_owned(), simple.value.clone());
                    }
                }
            }
        }
    }
    if let Some(title) = &layout.info_title {
        if !tags.contains_key("title") {
            tags.insert("title".to_owned(), title.clone());
        }
    }
    Ok(tags)
}

fn build_simple_tag(name: &str, value: &str) -> Vec<u8> {
    let mut simple = Vec::new();
    simple.extend_from_slice(&ebml_elem(TAG_NAME_ID, name.as_bytes()));
    simple.extend_from_slice(&ebml_elem(TAG_STRING_ID, value.as_bytes()));
    ebml_elem(SIMPLE_TAG_ID, &simple)
}

/// Build an RFC 9559 Matroska `<Tag>` (`0x7373`) whose `<TargetTypeValue>`
/// (`0x68CA`) is wrapped inside the mandatory `<Targets>` (`0x63C0`) master
/// element.
fn build_global_tag(
    target_type_value: u64,
    targets_extra: &[Vec<u8>],
    simple_tags: &[Vec<u8>],
) -> Vec<u8> {
    let mut targets_body = Vec::new();
    targets_body.extend_from_slice(&ebml_elem(
        TARGET_TYPE_VALUE_ID,
        &uint_bytes(target_type_value),
    ));
    for extra in targets_extra {
        targets_body.extend_from_slice(extra);
    }
    let mut body = Vec::new();
    body.extend_from_slice(&ebml_elem(TARGETS_ID, &targets_body));
    for simple in simple_tags {
        body.extend_from_slice(simple);
    }
    ebml_elem(TAG_ID, &body)
}

struct MkvPositions {
    old: Vec<u64>,
    new: Vec<u64>,
}

impl MkvPositions {
    fn apply(&self, position: u64) -> u64 {
        let mut result = position;
        for index in 0..self.old.len() {
            if self.old[index] > position {
                break;
            }
            result = self.new[index] + (position - self.old[index]);
        }
        result
    }
}

fn mkv_positions(old: &[u64], lengths: &[u64]) -> MkvPositions {
    let mut new = Vec::with_capacity(old.len());
    let mut running = 0u64;
    for length in lengths {
        new.push(running);
        running += *length;
    }
    MkvPositions {
        old: old.to_vec(),
        new,
    }
}

enum MkvChildPlan {
    Keep(EbmlFileSpan),
    Replace(Option<Vec<u8>>),
    SeekHead(Vec<u8>),
    Cues(Vec<u8>),
}

fn rebuild_seekhead(head_payload: &[u8], positions: &MkvPositions, live: &[u32]) -> R<Vec<u8>> {
    let seeks = walk_ebml(head_payload, 0, head_payload.len())?;
    let mut body = Vec::new();
    for seek in &seeks {
        if seek.id == CRC_ID {
            continue;
        }
        if seek.id != SEEK_ID {
            body.extend_from_slice(&ebml_reemit_verbatim(head_payload, seek));
            continue;
        }
        let fields = walk_ebml(head_payload, seek.data_start, seek.data_end)?;
        let target = fields
            .iter()
            .find(|field| field.id == SEEK_TARGET_ID)
            .and_then(|field| {
                let data = &head_payload[field.data_start..field.data_end];
                if data.len() == 4 {
                    Some(u32::from_be_bytes([data[0], data[1], data[2], data[3]]))
                } else {
                    None
                }
            });
        if target.is_some_and(|target| !live.contains(&target)) {
            continue;
        }
        let mut seek_body = Vec::new();
        for field in &fields {
            if field.id == SEEK_POSITION_ID {
                if let Some(old) = read_ebml_uint(head_payload, field) {
                    let shifted = positions.apply(old);
                    seek_body.extend_from_slice(&ebml_elem(SEEK_POSITION_ID, &uint_bytes(shifted)));
                } else {
                    seek_body.extend_from_slice(&ebml_reemit_verbatim(head_payload, field));
                }
            } else {
                seek_body.extend_from_slice(&ebml_reemit_verbatim(head_payload, field));
            }
        }
        body.extend_from_slice(&ebml_master_with_crc(
            SEEK_ID,
            &head_payload[seek.data_start..seek.data_end],
            &ebml_body_without_crc(&seek_body)?,
        )?);
    }
    ebml_master_with_crc(SEEK_HEAD_ID, head_payload, &body)
}

fn rebuild_cues(cues_payload: &[u8], positions: &MkvPositions) -> R<Vec<u8>> {
    let points = walk_ebml(cues_payload, 0, cues_payload.len())?;
    let mut body = Vec::new();
    for point in &points {
        if point.id == CRC_ID {
            continue;
        }
        if point.id != CUE_POINT_ID {
            body.extend_from_slice(&ebml_reemit_verbatim(cues_payload, point));
            continue;
        }
        let fields = walk_ebml(cues_payload, point.data_start, point.data_end)?;
        let mut point_body = Vec::new();
        for field in &fields {
            if field.id == CRC_ID {
                continue;
            }
            if field.id == CUE_TRACK_POSITIONS_ID {
                let inner = walk_ebml(cues_payload, field.data_start, field.data_end)?;
                let mut inner_body = Vec::new();
                for sub in &inner {
                    if sub.id == CRC_ID {
                        continue;
                    }
                    if sub.id == CUE_CLUSTER_POSITION_ID {
                        if let Some(old) = read_ebml_uint(cues_payload, sub) {
                            let shifted = positions.apply(old);
                            inner_body.extend_from_slice(&ebml_elem(
                                CUE_CLUSTER_POSITION_ID,
                                &uint_bytes(shifted),
                            ));
                        } else {
                            inner_body.extend_from_slice(&ebml_reemit_verbatim(cues_payload, sub));
                        }
                    } else {
                        inner_body.extend_from_slice(&ebml_reemit_verbatim(cues_payload, sub));
                    }
                }
                point_body.extend_from_slice(&ebml_master_with_crc(
                    CUE_TRACK_POSITIONS_ID,
                    &cues_payload[field.data_start..field.data_end],
                    &inner_body,
                )?);
            } else {
                point_body.extend_from_slice(&ebml_reemit_verbatim(cues_payload, field));
            }
        }
        body.extend_from_slice(&ebml_master_with_crc(
            CUE_POINT_ID,
            &cues_payload[point.data_start..point.data_end],
            &point_body,
        )?);
    }
    ebml_master_with_crc(CUES_ID, cues_payload, &body)
}

fn rebuild_info(info_payload: &[u8], title: Option<&str>) -> R<Option<Vec<u8>>> {
    let children = walk_ebml(info_payload, 0, info_payload.len())?;
    let mut body = Vec::new();
    let mut found = false;
    for child in &children {
        if child.id == CRC_ID {
            continue;
        }
        if child.id == TITLE_ID {
            found = true;
            if let Some(title) = title {
                body.extend_from_slice(&ebml_elem(TITLE_ID, title.as_bytes()));
            }
            continue;
        }
        if matches!(child.id, WRITING_APP_ID | MUXING_APP_ID) {
            body.extend_from_slice(&ebml_elem(child.id, b"media"));
            continue;
        }
        if matches!(
            child.id,
            SEGMENT_FILENAME_ID | PREV_FILENAME_ID | NEXT_FILENAME_ID
        ) {
            continue;
        }
        body.extend_from_slice(&ebml_reemit(info_payload, child));
    }
    if !found {
        if let Some(title) = title {
            body.extend_from_slice(&ebml_elem(TITLE_ID, title.as_bytes()));
        }
    }
    if body.is_empty() {
        Ok(None)
    } else {
        Ok(Some(ebml_master_with_crc(INFO_ID, info_payload, &body)?))
    }
}

fn rewrite_simple_tag(
    bytes: &[u8],
    simple: &Ebml,
    changes: Option<&TagChanges>,
    strip: bool,
) -> R<Option<Vec<u8>>> {
    let fields = walk_ebml(bytes, simple.data_start, simple.data_end)?;
    let name = fields
        .iter()
        .find(|field| field.id == TAG_NAME_ID)
        .and_then(|field| std::str::from_utf8(&bytes[field.data_start..field.data_end]).ok());
    if strip {
        return Ok(None);
    }
    let Some(name) = name else {
        return Ok(Some(ebml_reemit_verbatim(bytes, simple)));
    };
    if identity_field(name) {
        return Ok(None);
    }
    let tag = mkv_tag(name);
    let change = tag.and_then(|tag| changes.and_then(|changes| changes.get(tag)));
    match change {
        Some(TagChange::Remove) => Ok(None),
        Some(TagChange::Set(value)) => {
            let value = if tag == Some("language") {
                normalize_language(value)?
            } else {
                value.clone()
            };
            if fields.iter().any(|field| field.id == BINARY_TAG_ID)
                && !fields.iter().any(|field| field.id == TAG_STRING_ID)
            {
                let mut preserved = ebml_reemit_verbatim(bytes, simple);
                preserved.extend_from_slice(&build_simple_tag(name, &value));
                return Ok(Some(preserved));
            }
            let mut body = Vec::new();
            let mut replaced = false;
            for field in &fields {
                if field.id == TAG_STRING_ID && !replaced {
                    body.extend_from_slice(&ebml_elem(TAG_STRING_ID, value.as_bytes()));
                    replaced = true;
                } else {
                    body.extend_from_slice(&ebml_reemit_verbatim(bytes, field));
                }
            }
            if !replaced {
                body.extend_from_slice(&ebml_elem(TAG_STRING_ID, value.as_bytes()));
            }
            Ok(Some(ebml_master_with_crc(
                SIMPLE_TAG_ID,
                &bytes[simple.data_start..simple.data_end],
                &ebml_body_without_crc(&body)?,
            )?))
        }
        None => {
            let mut body = Vec::new();
            let mut changed = false;
            for field in &fields {
                if field.id == SIMPLE_TAG_ID {
                    changed = true;
                    if let Some(nested) = rewrite_simple_tag(bytes, field, changes, strip)? {
                        body.extend_from_slice(&nested);
                    }
                } else {
                    body.extend_from_slice(&ebml_reemit_verbatim(bytes, field));
                }
            }
            if changed {
                Ok(Some(ebml_master_with_crc(
                    SIMPLE_TAG_ID,
                    &bytes[simple.data_start..simple.data_end],
                    &ebml_body_without_crc(&body)?,
                )?))
            } else {
                Ok(Some(ebml_reemit_verbatim(bytes, simple)))
            }
        }
    }
}

fn rewrite_tags_master(
    payload: &[u8],
    changes: Option<&TagChanges>,
    strip: bool,
    add_missing: bool,
    existing: &BTreeSet<&str>,
    suppress_title: bool,
) -> R<Option<Vec<u8>>> {
    let children = walk_ebml(payload, 0, payload.len())?;
    let mut body = Vec::new();
    let mut seen = existing.clone();
    let mut added = false;
    for child in &children {
        if child.id == CRC_ID {
            continue;
        }
        if child.id != TAG_ID {
            body.extend_from_slice(&ebml_reemit_verbatim(payload, child));
            continue;
        }
        let fields = walk_ebml(payload, child.data_start, child.data_end)?;
        let scoped = fields
            .iter()
            .filter(|field| field.id == TARGETS_ID)
            .try_fold(false, |scoped, target| -> R<bool> {
                let target_fields = walk_ebml(payload, target.data_start, target.data_end)?;
                Ok(scoped
                    || target_fields.iter().any(|field| {
                        is_scoped_uid_id(field.id)
                            && read_ebml_uint(payload, field).is_some_and(|uid| uid != 0)
                    }))
            })?;
        let mut tag_body = Vec::new();
        let mut has_simple = false;
        for field in &fields {
            if field.id == CRC_ID {
                continue;
            }
            if field.id == SIMPLE_TAG_ID {
                if let Some(simple) = rewrite_simple_tag(
                    payload,
                    field,
                    if scoped { None } else { changes },
                    strip && !scoped,
                )? {
                    tag_body.extend_from_slice(&simple);
                    has_simple = true;
                }
            } else {
                tag_body.extend_from_slice(&ebml_reemit_verbatim(payload, field));
            }
        }
        if add_missing && !scoped && !added {
            // Missing values are appended to the first global tag only.
            for key in TAGS {
                if seen.contains(key) || (suppress_title && key == "title") {
                    continue;
                }
                if let Some(TagChange::Set(value)) = changes.and_then(|changes| changes.get(key)) {
                    let value = if key == "language" {
                        normalize_language(value)?
                    } else {
                        value.clone()
                    };
                    tag_body.extend_from_slice(&build_simple_tag(mkv_atom(key), &value));
                    has_simple = true;
                    seen.insert(key);
                }
            }
            added = true;
        }
        if strip && !scoped && !has_simple {
            continue;
        }
        body.extend_from_slice(&ebml_master_with_crc(
            TAG_ID,
            &payload[child.data_start..child.data_end],
            &tag_body,
        )?);
    }
    if add_missing && !added {
        let mut simples = Vec::new();
        for key in TAGS {
            if seen.contains(key) || (suppress_title && key == "title") {
                continue;
            }
            if let Some(TagChange::Set(value)) = changes.and_then(|changes| changes.get(key)) {
                let value = if key == "language" {
                    normalize_language(value)?
                } else {
                    value.clone()
                };
                simples.push(build_simple_tag(mkv_atom(key), &value));
            }
        }
        if !simples.is_empty() {
            body.extend_from_slice(&build_global_tag(50, &[], &simples));
        }
    }
    if body.is_empty() {
        Ok(None)
    } else {
        Ok(Some(ebml_master_with_crc(TAGS_ID, payload, &body)?))
    }
}

fn emit_mkv_stream(
    src: &mut File,
    file_len: u64,
    dst: &mut File,
    layout: &MkvFileLayout,
    new_tags: Option<Vec<u8>>,
    new_info: Option<Vec<u8>>,
    replace_info: bool,
    changes: Option<&TagChanges>,
    strip: bool,
    full_tags: Option<&[Option<Vec<u8>>]>,
    budget: &IoBudget,
) -> R<u64> {
    let segment_start = layout.segment.data_start;
    let mut new_tags_opt = new_tags;
    let mut new_info_opt = new_info;
    let mut plans: Vec<MkvChildPlan> = Vec::with_capacity(layout.children.len());
    for (index, child) in layout.children.iter().enumerate() {
        if child.id == TAGS_ID {
            let payload = layout
                .tag_payloads
                .iter()
                .find(|(idx, _)| *idx == index)
                .map(|(_, payload)| payload.as_slice())
                .ok_or("Missing Matroska Tags payload")?;
            let replacement = if let Some(full) = full_tags {
                let ordinal = layout
                    .tag_payloads
                    .iter()
                    .position(|(idx, _)| *idx == index)
                    .ok_or("Missing Tags ordinal")?;
                full.get(ordinal)
                    .ok_or("Missing Tags master replacement")?
                    .clone()
            } else if layout.tags_index == Some(index) {
                new_tags_opt.take()
            } else {
                rewrite_tags_master(payload, changes, strip, false, &BTreeSet::new(), false)?
            };
            plans.push(MkvChildPlan::Replace(replacement));
        } else if replace_info && layout.info_index == Some(index) {
            plans.push(MkvChildPlan::Replace(new_info_opt.take()));
        } else if child.id == SEEK_HEAD_ID {
            let payload = budget.read_exact_at(
                src,
                child.data_start,
                child.data_end - child.data_start,
                "Matroska SeekHead element",
            )?;
            plans.push(MkvChildPlan::SeekHead(payload));
        } else if child.id == CUES_ID {
            let payload = budget.read_exact_at(
                src,
                child.data_start,
                child.data_end - child.data_start,
                "Matroska Cues element",
            )?;
            plans.push(MkvChildPlan::Cues(payload));
        } else {
            plans.push(MkvChildPlan::Keep(child.clone()));
        }
    }

    let old: Vec<u64> = layout
        .children
        .iter()
        .map(|child| child.start - segment_start)
        .collect();
    let live: Vec<u32> = layout
        .children
        .iter()
        .enumerate()
        .filter(|(index, _)| !matches!(plans[*index], MkvChildPlan::Replace(None)))
        .map(|(_, child)| child.id)
        .collect();
    let mut lengths: Vec<u64> = layout
        .children
        .iter()
        .enumerate()
        .map(|(index, child)| match &plans[index] {
            MkvChildPlan::Keep(_) => child.data_end - child.start,
            MkvChildPlan::Replace(Some(body)) => body.len() as u64,
            MkvChildPlan::Replace(None) => 0,
            MkvChildPlan::SeekHead(_) | MkvChildPlan::Cues(_) => child.data_end - child.start,
        })
        .collect();
    for _ in 0..8 {
        let positions = mkv_positions(&old, &lengths);
        let mut settled = true;
        for (index, plan) in plans.iter().enumerate() {
            let length = match plan {
                MkvChildPlan::SeekHead(payload) => {
                    rebuild_seekhead(payload, &positions, &live)?.len() as u64
                }
                MkvChildPlan::Cues(payload) => rebuild_cues(payload, &positions)?.len() as u64,
                _ => lengths[index],
            };
            if length != lengths[index] {
                lengths[index] = length;
                settled = false;
            }
        }
        if settled {
            break;
        }
    }
    let positions = mkv_positions(&old, &lengths);
    let appended_tags = if layout.tags_index.is_none() {
        new_tags_opt
    } else {
        None
    };

    // Build final SeekHead / Cues buffers and exact total segment body length
    // before streaming a single Cluster byte to disk.
    let mut final_heads: BTreeMap<usize, Vec<u8>> = BTreeMap::new();
    let mut segment_body_len = 0u64;
    for (index, plan) in plans.iter().enumerate() {
        match plan {
            MkvChildPlan::Keep(span) => segment_body_len += span.data_end - span.start,
            MkvChildPlan::Replace(Some(rep)) => segment_body_len += rep.len() as u64,
            MkvChildPlan::Replace(None) => {}
            MkvChildPlan::SeekHead(payload) => {
                let rebuilt = rebuild_seekhead(payload, &positions, &live)?;
                segment_body_len += rebuilt.len() as u64;
                final_heads.insert(index, rebuilt);
            }
            MkvChildPlan::Cues(payload) => {
                let rebuilt = rebuild_cues(payload, &positions)?;
                segment_body_len += rebuilt.len() as u64;
                final_heads.insert(index, rebuilt);
            }
        }
    }
    if let Some(tags) = &appended_tags {
        segment_body_len += tags.len() as u64;
    }

    // Stream file in one bounded pass: EBML header + Segment header + children + trailing bytes.
    let mut written = budget.copy_range(src, dst, 0, layout.segment.start)?;
    let mut seg_hdr = Vec::with_capacity(16);
    ebml_write_id(&mut seg_hdr, SEGMENT_ID);
    ebml_write_size_u64(&mut seg_hdr, segment_body_len);
    dst.write_all(&seg_hdr)
        .map_err(|e| format!("Failed to write Matroska Segment header: {e}"))?;
    written += seg_hdr.len() as u64;
    let output_segment_data = written;

    for (index, plan) in plans.iter().enumerate() {
        match plan {
            MkvChildPlan::Keep(span) => {
                written += budget.copy_range(src, dst, span.start, span.data_end - span.start)?;
            }
            MkvChildPlan::Replace(Some(replacement)) => {
                dst.write_all(replacement)
                    .map_err(|e| format!("Failed to write Matroska element: {e}"))?;
                written += replacement.len() as u64;
            }
            MkvChildPlan::Replace(None) => {}
            MkvChildPlan::SeekHead(_) | MkvChildPlan::Cues(_) => {
                if let Some(rebuilt) = final_heads.get(&index) {
                    dst.write_all(rebuilt)
                        .map_err(|e| format!("Failed to write Matroska index: {e}"))?;
                    written += rebuilt.len() as u64;
                }
            }
        }
    }
    if let Some(tags) = &appended_tags {
        dst.write_all(tags)
            .map_err(|e| format!("Failed to write Matroska Tags: {e}"))?;
        written += tags.len() as u64;
    }
    if let Some(first) = layout.children.first().filter(|child| child.id == CRC_ID) {
        if first.data_end - first.data_start != 4 {
            return Err("Invalid Matroska Segment CRC width".into());
        }
        let segment_end = output_segment_data + segment_body_len;
        let mut cursor = output_segment_data + first.data_end - first.start;
        let mut crc = !0u32;
        let block_len = budget.chunk_bytes.min(65536).max(1);
        let _window = Reservation::new(block_len as u64, "Matroska CRC buffer")?;
        let mut block = Vec::new();
        block
            .try_reserve_exact(block_len)
            .map_err(|_| "Failed to allocate Matroska CRC buffer")?;
        block.resize(block_len, 0);
        while cursor < segment_end {
            check_cancelled()?;
            let n = (segment_end - cursor).min(block.len() as u64) as usize;
            dst.seek(SeekFrom::Start(cursor))
                .map_err(|e| format!("Failed to seek Matroska CRC range: {e}"))?;
            dst.read_exact(&mut block[..n])
                .map_err(|e| format!("Failed to read Matroska CRC range: {e}"))?;
            crc = ebml_crc32_update(crc, &block[..n]);
            cursor += n as u64;
        }
        dst.seek(SeekFrom::Start(
            output_segment_data + first.data_start - first.start,
        ))
        .map_err(|e| format!("Failed to seek Matroska CRC: {e}"))?;
        dst.write_all(&(!crc).to_le_bytes())
            .map_err(|e| format!("Failed to update Matroska CRC: {e}"))?;
        dst.seek(SeekFrom::Start(segment_end))
            .map_err(|e| format!("Failed to restore Matroska stream: {e}"))?;
    }
    if layout.segment.data_end < file_len {
        written += budget.copy_range(
            src,
            dst,
            layout.segment.data_end,
            file_len - layout.segment.data_end,
        )?;
    }
    Ok(written)
}

fn field_hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len().saturating_mul(2));
    for byte in bytes {
        out.push(DIGITS[(byte >> 4) as usize] as char);
        out.push(DIGITS[(byte & 15) as usize] as char);
    }
    out
}

fn field_unhex(text: &str, budget: &IoBudget) -> R<Vec<u8>> {
    if text.len() % 2 != 0 || !text.is_ascii() {
        return Err("Invalid EBML field hexadecimal data".into());
    }
    budget.check_allocation((text.len() / 2) as u64, "EBML field")?;
    let mut out = Vec::new();
    out.try_reserve_exact(text.len() / 2)
        .map_err(|_| "Failed to reserve EBML field")?;
    for pair in text.as_bytes().chunks_exact(2) {
        let hi = (pair[0] as char)
            .to_digit(16)
            .ok_or("Invalid EBML field hexadecimal digit")?;
        let lo = (pair[1] as char)
            .to_digit(16)
            .ok_or("Invalid EBML field hexadecimal digit")?;
        out.push(((hi << 4) | lo) as u8);
    }
    Ok(out)
}

fn field_master(id: u32) -> bool {
    matches!(id, TAG_ID | TARGETS_ID | SIMPLE_TAG_ID)
}
fn field_text(id: u32) -> bool {
    matches!(id, TAG_NAME_ID | TAG_STRING_ID | 0x447A | 0x447B)
}

fn field_node(bytes: &[u8], elem: &Ebml, depth: usize) -> R<Value> {
    if depth > 16 {
        return Err("Matroska tag nesting exceeds 16 levels".into());
    }
    if field_master(elem.id) {
        let mut children = Vec::new();
        for child in walk_ebml(bytes, elem.data_start, elem.data_end)? {
            if child.id == CRC_ID {
                continue;
            }
            reserve_entry(&mut children, "Matroska field nodes")?;
            children.push(field_node(bytes, &child, depth + 1)?);
        }
        let crc = walk_ebml(bytes, elem.data_start, elem.data_end)?
            .first()
            .is_some_and(|first| first.id == CRC_ID);
        Ok(json!({"id":elem.id,"children":children,"crc":crc}))
    } else {
        let data = &bytes[elem.data_start..elem.data_end];
        let mut node = json!({"id":elem.id,"data_hex":field_hex(data)});
        if field_text(elem.id) {
            if let Ok(text) = std::str::from_utf8(data) {
                node["text"] = json!(text);
            }
        }
        if is_scoped_uid_id(elem.id) {
            if let Some(uid) = read_ebml_uint(bytes, elem) {
                node["uint"] = json!(uid);
            }
        }
        Ok(node)
    }
}

fn field_decode(node: &Value, budget: &IoBudget, depth: usize, parent: u32) -> R<Vec<u8>> {
    if depth > 16 {
        return Err("Matroska tag nesting exceeds 16 levels".into());
    }
    let obj = node
        .as_object()
        .ok_or("Matroska field node must be an object")?;
    let id = obj
        .get("id")
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok())
        .ok_or("Matroska field ID is missing")?;
    if id == CRC_ID
        || (parent == TAGS_ID && !matches!(id, TAG_ID | 0xEC))
        || (parent == TAG_ID && !matches!(id, TARGETS_ID | SIMPLE_TAG_ID | 0xEC))
        || (parent == TARGETS_ID && field_master(id))
        || (parent == SIMPLE_TAG_ID && matches!(id, TAG_ID | TARGETS_ID))
    {
        return Err("Invalid Matroska tag element placement".into());
    }
    if field_master(id) {
        let children = obj
            .get("children")
            .and_then(Value::as_array)
            .ok_or("Matroska master needs children")?;
        let mut body = Vec::new();
        for child in children {
            let bytes = field_decode(child, budget, depth + 1, id)?;
            budget.check_allocation((body.len() + bytes.len()) as u64, "Matroska master")?;
            body.extend_from_slice(&bytes);
        }
        if obj.get("crc").and_then(Value::as_bool).unwrap_or(false) {
            let mut checked = ebml_elem(CRC_ID, &ebml_crc32(&body).to_le_bytes());
            checked.extend_from_slice(&body);
            Ok(ebml_elem(id, &checked))
        } else {
            Ok(ebml_elem(id, &body))
        }
    } else {
        if obj.contains_key("children") {
            return Err("Matroska leaf cannot have children".into());
        }
        let hex = obj
            .get("data_hex")
            .and_then(Value::as_str)
            .ok_or("Matroska leaf needs data_hex")?;
        let mut data = field_unhex(hex, budget)?;
        if let Some(text) = obj.get("text") {
            if !field_text(id) {
                return Err("Text edit is not valid for this Matroska field".into());
            }
            let text = text.as_str().ok_or("Matroska text must be a string")?;
            budget.check_allocation(text.len() as u64, "Matroska field text")?;
            data = text.as_bytes().to_vec();
        }
        if let Some(uid) = obj.get("uint") {
            if !is_scoped_uid_id(id) {
                return Err("UID edit is not valid for this Matroska field".into());
            }
            let value = uid.as_u64().ok_or("Matroska UID must be unsigned")?;
            let old = data.iter().fold(0u64, |n, byte| (n << 8) | *byte as u64);
            if data.len() > 8 || old != value {
                data = uint_bytes(value);
            }
        }
        if id == TAG_NAME_ID
            && identity_field(std::str::from_utf8(&data).map_err(|_| "Invalid tag name encoding")?)
        {
            return Err("Identity-bearing Matroska tag field is not allowed".into());
        }
        Ok(ebml_elem(id, &data))
    }
}

fn field_targets(bytes: &[u8]) -> R<Vec<Vec<u8>>> {
    let mut result = Vec::new();
    for tag in walk_ebml(bytes, 0, bytes.len())?
        .into_iter()
        .filter(|node| node.id == TAG_ID)
    {
        let targets = walk_ebml(bytes, tag.data_start, tag.data_end)?
            .into_iter()
            .find(|node| node.id == TARGETS_ID);
        let identity = targets
            .map(|node| ebml_body_without_crc(&bytes[node.data_start..node.data_end]))
            .transpose()?
            .unwrap_or_default();
        reserve_entry(&mut result, "Matroska target identities")?;
        result.push(identity);
    }
    Ok(result)
}

fn available_target_uids(
    src: &mut File,
    layout: &MkvFileLayout,
    budget: &IoBudget,
) -> R<BTreeSet<(u32, u64)>> {
    let mut available = BTreeSet::new();
    for child in &layout.children {
        if !matches!(child.id, 0x1654AE6B | 0x1043A770 | 0x1941A469) {
            continue;
        }
        let bytes = budget.read_exact_at(
            src,
            child.data_start,
            child.data_end - child.data_start,
            "Matroska target inventory",
        )?;
        let mut stack = vec![(0usize, bytes.len(), 0usize)];
        while let Some((lo, hi, depth)) = stack.pop() {
            if depth > 16 {
                return Err("Matroska target nesting exceeds 16 levels".into());
            }
            for node in walk_ebml(&bytes, lo, hi)? {
                let target = match node.id {
                    0x73C5 => Some(TAG_TRACK_UID_ID),
                    0x45BC => Some(TAG_EDITION_UID_ID),
                    0x73C4 => Some(TAG_CHAPTER_UID_ID),
                    0x46AE => Some(TAG_ATTACHMENT_UID_ID),
                    _ => None,
                };
                if let Some(id) = target {
                    if let Some(uid) = read_ebml_uint(&bytes, &node) {
                        available.insert((id, uid));
                    }
                }
                if matches!(
                    node.id,
                    0xAE | 0x45B9 | 0xB6 | 0x61A7 | 0x1043A770 | 0x1654AE6B | 0x1941A469
                ) {
                    reserve_entry(&mut stack, "Matroska target traversal")?;
                    stack.push((node.data_start, node.data_end, depth + 1));
                }
            }
        }
    }
    Ok(available)
}

fn validate_target_uids(bytes: &[u8], available: &BTreeSet<(u32, u64)>) -> R<()> {
    for tag in walk_ebml(bytes, 0, bytes.len())?
        .into_iter()
        .filter(|node| node.id == TAG_ID)
    {
        for targets in walk_ebml(bytes, tag.data_start, tag.data_end)?
            .into_iter()
            .filter(|node| node.id == TARGETS_ID)
        {
            for uid in walk_ebml(bytes, targets.data_start, targets.data_end)? {
                if is_scoped_uid_id(uid.id) {
                    let value = read_ebml_uint(bytes, &uid).ok_or("Invalid Matroska target UID")?;
                    if value != 0 && !available.contains(&(uid.id, value)) {
                        return Err("Matroska target UID is unavailable in source".into());
                    }
                }
            }
        }
    }
    Ok(())
}

fn mkv_fields(path: &Path, budget: &IoBudget) -> R<Value> {
    let mut file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let len = file
        .metadata()
        .map_err(|e| format!("{}: {e}", path.display()))?
        .len();
    let doctype = read_ebml_doctype_file(&mut file, len, budget)?;
    if doctype != "matroska" && doctype != "webm" {
        return Err("Unsupported Matroska document type".into());
    }
    let layout = parse_mkv_file(&mut file, len, budget)?;
    let mut masters = Vec::new();
    for (_, payload) in &layout.tag_payloads {
        let cleaned = rewrite_tags_master(payload, None, false, false, &BTreeSet::new(), false)?;
        let Some(cleaned) = cleaned else {
            continue;
        };
        let root = parse_ebml_elem(&cleaned, 0, cleaned.len())?;
        let mut elements = Vec::new();
        for elem in walk_ebml(&cleaned, root.data_start, root.data_end)? {
            if elem.id != CRC_ID {
                reserve_entry(&mut elements, "Matroska field nodes")?;
                elements.push(field_node(&cleaned, &elem, 0)?);
            }
        }
        reserve_entry(&mut masters, "Matroska Tags inventory")?;
        let crc = walk_ebml(&cleaned, root.data_start, root.data_end)?
            .first()
            .is_some_and(|first| first.id == CRC_ID);
        masters.push(json!({"elements":elements,"crc":crc}));
    }
    Ok(json!({"container":"matroska","info_title":layout.info_title,"tags_masters":masters}))
}

fn write_mkv_stream(
    src: &mut File,
    file_len: u64,
    dst: &mut File,
    changes: &TagChanges,
    budget: &IoBudget,
    fields: Option<&Value>,
) -> R<u64> {
    let layout = parse_mkv_file(src, file_len, budget)?;
    if let Some(fields) = fields {
        let object = fields
            .as_object()
            .ok_or("Matroska fields must be an object")?;
        if object.get("container").and_then(Value::as_str) != Some("matroska") {
            return Err("Matroska fields container must be matroska".into());
        }
        let info_title = match object.get("info_title") {
            Some(Value::Null) => None,
            Some(Value::String(text)) => Some(text.as_str()),
            _ => return Err("Matroska fields require info_title as text or null".into()),
        };
        if !changes.is_empty() {
            return Err(
                "Scalar tag changes conflict with the full Matroska fields inventory".into(),
            );
        }
        let masters = object
            .get("tags_masters")
            .and_then(Value::as_array)
            .ok_or("Matroska fields require tags_masters")?;
        let available = available_target_uids(src, &layout, budget)?;
        if masters.len() != layout.tag_payloads.len()
            && !(layout.tag_payloads.is_empty() && masters.len() == 1)
        {
            return Err("Matroska Tags master count differs from source".into());
        }
        let mut replacements = Vec::new();
        for (ordinal, master) in masters.iter().enumerate() {
            let elements = master
                .get("elements")
                .and_then(Value::as_array)
                .ok_or("Matroska Tags master needs elements")?;
            let mut body = Vec::new();
            for element in elements {
                let id = element
                    .get("id")
                    .and_then(Value::as_u64)
                    .ok_or("Matroska field ID is missing")?;
                if id != TAG_ID as u64 && id != 0xEC {
                    return Err("Tags inventory contains an invalid top-level element".into());
                }
                let encoded = field_decode(element, budget, 0, TAGS_ID)?;
                budget.check_allocation(
                    (body.len() + encoded.len()) as u64,
                    "Matroska Tags inventory",
                )?;
                body.extend_from_slice(&encoded);
            }
            if let Some((_, old)) = layout.tag_payloads.get(ordinal) {
                if field_targets(old)? != field_targets(&body)? {
                    return Err("Matroska target identities differ from source".into());
                }
            } else if !field_targets(&body)?.iter().all(|target| target.is_empty()) {
                return Err("New Matroska tag cannot target an unavailable UID".into());
            }
            validate_target_uids(&body, &available)?;
            let old_crc = layout.tag_payloads.get(ordinal).is_some_and(|(_, old)| {
                walk_ebml(old, 0, old.len())
                    .ok()
                    .and_then(|nodes| nodes.first().map(|node| node.id == CRC_ID))
                    .unwrap_or(false)
            });
            let crc = master
                .get("crc")
                .and_then(Value::as_bool)
                .unwrap_or(old_crc);
            let empty = body.is_empty();
            if crc && !empty {
                let mut checked = ebml_elem(CRC_ID, &ebml_crc32(&body).to_le_bytes());
                checked.extend_from_slice(&body);
                body = checked;
            }
            reserve_entry(&mut replacements, "Matroska Tags replacements")?;
            replacements.push(if empty {
                None
            } else {
                Some(ebml_elem(TAGS_ID, &body))
            });
        }
        let new_info = if let Some(old) = layout.info_bytes.as_deref() {
            rebuild_info(old, info_title)?
        } else if let Some(title) = info_title {
            Some(ebml_elem(INFO_ID, &ebml_elem(TITLE_ID, title.as_bytes())))
        } else {
            None
        };
        if layout.info_bytes.is_none() && new_info.is_some() {
            return Err("Cannot add Segment Info through fields inventory".into());
        }
        let first = if layout.tag_payloads.is_empty() {
            replacements.first().cloned().flatten()
        } else {
            None
        };
        return emit_mkv_stream(
            src,
            file_len,
            dst,
            &layout,
            first,
            new_info,
            layout.info_bytes.is_some(),
            None,
            false,
            Some(&replacements),
            budget,
        );
    }
    let existing: BTreeSet<&str> = layout
        .tag_items
        .iter()
        .filter_map(|item| match item {
            MkvTagItem::Global(global) => Some(global),
            _ => None,
        })
        .flat_map(|global| {
            global
                .simple_tags
                .iter()
                .filter_map(|simple| mkv_tag(&simple.name))
        })
        .collect();
    let new_tags = if let Some((_, payload)) = layout.tag_payloads.first() {
        rewrite_tags_master(
            payload,
            Some(changes),
            false,
            true,
            &existing,
            layout.info_title.is_some(),
        )?
    } else {
        let mut simples = Vec::new();
        for key in TAGS {
            if let Some(TagChange::Set(value)) = changes.get(key) {
                if key == "title" && layout.info_title.is_some() {
                    continue;
                }
                let value = if key == "language" {
                    normalize_language(value)?
                } else {
                    value.clone()
                };
                simples.push(build_simple_tag(mkv_atom(key), &value));
            }
        }
        if simples.is_empty() {
            None
        } else {
            Some(ebml_elem(TAGS_ID, &build_global_tag(50, &[], &simples)))
        }
    };
    let replace_info = layout.info_bytes.is_some();
    let new_info = if replace_info {
        let info_bytes = layout.info_bytes.as_deref().unwrap_or(&[]);
        let title = match changes.get("title") {
            Some(TagChange::Set(value)) => Some(value.as_str()),
            Some(TagChange::Remove) => None,
            None => layout.info_title.as_deref(),
        };
        rebuild_info(info_bytes, title)?
    } else {
        None
    };
    emit_mkv_stream(
        src,
        file_len,
        dst,
        &layout,
        new_tags,
        new_info,
        replace_info,
        Some(changes),
        false,
        None,
        budget,
    )
}

fn strip_mkv_stream(src: &mut File, file_len: u64, dst: &mut File, budget: &IoBudget) -> R<u64> {
    let layout = parse_mkv_file(src, file_len, budget)?;
    let new_tags = if let Some((_, payload)) = layout.tag_payloads.first() {
        rewrite_tags_master(payload, None, true, false, &BTreeSet::new(), false)?
    } else {
        None
    };
    let replace_info = layout.info_bytes.is_some();
    let new_info = if replace_info {
        rebuild_info(layout.info_bytes.as_deref().unwrap_or(&[]), None)?
    } else {
        None
    };
    emit_mkv_stream(
        src,
        file_len,
        dst,
        &layout,
        new_tags,
        new_info,
        replace_info,
        None,
        true,
        None,
        budget,
    )
}
