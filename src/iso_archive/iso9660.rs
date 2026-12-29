//! Reading an ISO 9660 volume without mounting it.
//!
//! The reader follows the volume descriptor sequence to find the primary
//! volume descriptor and, when the disc carries one, the supplementary
//! descriptor that holds the Joliet names. It then walks the directory tree
//! from the root extent, so a caller can list and extract the files of an
//! image that was never mounted anywhere.

use super::image::ImageReader;

/// The sector the volume descriptor sequence starts in.
pub const DESCRIPTOR_SECTOR: u64 = 16;

/// How many descriptors the reader walks before it gives up on a malformed
/// image.
pub const MAX_DESCRIPTORS: u32 = 64;

/// How deep a directory tree may be before the reader calls the image
/// malformed.
pub const MAX_DEPTH: u32 = 64;

/// One file or directory in an ISO 9660 volume.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IsoEntry {
    /// The path of the entry inside the volume, starting with a slash.
    pub path: String,
    /// The logical block the entry's data starts in.
    pub lba: u64,
    /// The size of the entry's data in bytes.
    pub size: u64,
    /// Whether the entry is a directory.
    pub is_dir: bool,
}

/// The fields of an ISO 9660 volume descriptor the archive reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IsoVolume {
    /// The volume label.
    pub label: String,
    /// The system identifier.
    pub system_id: String,
    /// The publisher field.
    pub publisher: String,
    /// The data preparer field.
    pub preparer: String,
    /// The application field.
    pub application: String,
    /// The size of a logical block.
    pub block_size: u64,
    /// The size of the path table.
    pub path_table_size: u64,
    /// The logical block the path table starts in.
    pub path_table_lba: u64,
    /// The logical block the root directory starts in.
    pub root_lba: u64,
    /// The size of the root directory.
    pub root_size: u64,
    /// The number of volumes in the set.
    pub volume_set_size: u64,
    /// Whether the descriptor holds the Joliet escape sequence.
    pub joliet: bool,
}

/// A record read from a directory extent.
#[derive(Debug, Clone)]
struct RawRecord {
    lba: u64,
    size: u64,
    flags: u8,
    identifier: String,
}

/// Read the volume descriptors of an image.
///
/// The primary descriptor is returned first and the supplementary descriptor
/// is returned second when the disc carries one.
pub fn read_volumes(reader: &mut ImageReader) -> Result<(IsoVolume, Option<IsoVolume>), String> {
    let mut primary: Option<IsoVolume> = None;
    let mut supplementary: Option<IsoVolume> = None;
    for index in 0..MAX_DESCRIPTORS {
        let sector = DESCRIPTOR_SECTOR + u64::from(index);
        let Some(block) = reader.read_block(sector)? else {
            break;
        };
        if block.len() < 7 || &block[1..6] != b"CD001" {
            break;
        }
        match block[0] {
            1 => {
                if primary.is_none() {
                    primary = Some(parse_descriptor(&block)?);
                }
            }
            2 => {
                let candidate = parse_descriptor(&block)?;
                if supplementary.is_none()
                    || (candidate.joliet && !supplementary.as_ref().is_some_and(|v| v.joliet))
                {
                    supplementary = Some(candidate);
                }
            }
            255 => break,
            _ => {}
        }
    }
    let primary = primary.ok_or("The image carries no ISO 9660 volume descriptor")?;
    Ok((primary, supplementary))
}

/// Parse one volume descriptor.
fn parse_descriptor(block: &[u8]) -> Result<IsoVolume, String> {
    if block.len() < 2048 {
        return Err("A volume descriptor is shorter than the standard allows".to_owned());
    }
    let joliet = block[88..120]
        .windows(3)
        .any(|window| window == b"%/@" || window == b"%/C" || window == b"%/E");
    let root = parse_dir_record(&block[156..190], joliet);
    let (root_lba, root_size) = match root {
        Some(record) => (record.lba, record.size),
        None => (0, 0),
    };
    Ok(IsoVolume {
        label: decode_text(&block[40..72], joliet),
        system_id: decode_text(&block[8..40], joliet),
        publisher: decode_text(&block[190..318], joliet),
        preparer: decode_text(&block[318..446], joliet),
        application: decode_text(&block[446..574], joliet),
        block_size: u64::from(both_u16(block, 128)),
        path_table_size: u64::from(both_u32(block, 132)),
        path_table_lba: u64::from(both_u32(block, 140)),
        root_lba,
        root_size,
        volume_set_size: u64::from(both_u16(block, 120)),
        joliet,
    })
}

/// Read a directory record, decoding its identifier as UCS-2BE when `joliet`
/// is set for a supplementary volume descriptor tree.
fn parse_dir_record(record: &[u8], joliet: bool) -> Option<RawRecord> {
    if record.len() < 33 {
        return None;
    }
    let length = record[0] as usize;
    if length < 33 || length > record.len() {
        return None;
    }
    let flags = record[25];
    let name_len = record[32] as usize;
    if 33 + name_len > length {
        return None;
    }
    let name = &record[33..33 + name_len];
    let identifier = if name_len == 1 && (name[0] == 0x00 || name[0] == 0x01) {
        // A directory record names itself or its parent with a single byte.
        String::new()
    } else if joliet {
        strip_version_str(&decode_ucs2be(name))
    } else {
        strip_version(name)
    };
    Some(RawRecord {
        lba: u64::from(both_u32(record, 2)),
        size: u64::from(both_u32(record, 10)),
        flags,
        identifier,
    })
}

/// Read every record of a directory extent.
fn parse_records(data: &[u8], joliet: bool) -> Vec<RawRecord> {
    let mut records = Vec::new();
    let mut offset = 0usize;
    while offset + 33 <= data.len() {
        let length = data[offset] as usize;
        if length == 0 {
            // A record may not straddle a logical block, so the rest of the
            // block is padding.
            let next = (offset / 2048 + 1) * 2048;
            if next <= offset {
                break;
            }
            offset = next;
            continue;
        }
        if length < 33 || offset + length > data.len() {
            break;
        }
        if let Some(record) = parse_dir_record(&data[offset..offset + length], joliet) {
            if !record.identifier.is_empty() {
                records.push(record);
            }
        } else if joliet {
            break;
        }
        offset += length;
    }
    records
}

/// The bytes of one file in a volume.
pub fn read_file(reader: &mut ImageReader, entry: &IsoEntry) -> Result<Vec<u8>, String> {
    if entry.size == 0 {
        return Ok(Vec::new());
    }
    let blocks = entry.size.div_ceil(2048);
    let bytes = reader.read_blocks(entry.lba, blocks)?;
    Ok(bytes[..entry.size as usize].to_vec())
}

/// Walk a directory tree and return every entry it holds.
///
/// The root itself is not part of the result; the result holds the children of
/// the root and, recursively, everything below them.
pub fn walk(
    reader: &mut ImageReader,
    volume: &IsoVolume,
    joliet: bool,
) -> Result<Vec<IsoEntry>, String> {
    let mut entries = Vec::new();
    let mut visited: Vec<(u64, u64)> = Vec::new();
    walk_into(
        reader,
        volume.root_lba,
        volume.root_size,
        joliet,
        "",
        0,
        &mut entries,
        &mut visited,
    )?;
    entries.sort_by(|left, right| left.path.cmp(&right.path));
    Ok(entries)
}

fn walk_into(
    reader: &mut ImageReader,
    lba: u64,
    size: u64,
    joliet: bool,
    prefix: &str,
    depth: u32,
    entries: &mut Vec<IsoEntry>,
    visited: &mut Vec<(u64, u64)>,
) -> Result<(), String> {
    if depth > MAX_DEPTH {
        return Err("The directory tree is deeper than a readable image can be".to_owned());
    }
    if size == 0 {
        return Ok(());
    }
    if visited.contains(&(lba, size)) {
        return Err("The directory tree points back at itself".to_owned());
    }
    visited.push((lba, size));
    let blocks = size.div_ceil(2048);
    let data = reader.read_blocks(lba, blocks)?;
    let data = &data[..size as usize];
    for record in parse_records(data, joliet) {
        let path = format!("{prefix}/{}", record.identifier);
        let is_dir = record.flags & 0x02 != 0;
        entries.push(IsoEntry {
            path: path.clone(),
            lba: record.lba,
            size: record.size,
            is_dir,
        });
        if is_dir {
            walk_into(
                reader,
                record.lba,
                record.size,
                joliet,
                &path,
                depth + 1,
                entries,
                visited,
            )?;
        }
    }
    visited.pop();
    Ok(())
}

/// Read a 16-bit value stored in both byte orders.
fn both_u16(data: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([data[offset], data[offset + 1]])
}

/// Read a 32-bit value stored in both byte orders.
fn both_u32(data: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        data[offset],
        data[offset + 1],
        data[offset + 2],
        data[offset + 3],
    ])
}

/// Decode a fixed-width text field, dropping the padding.
fn decode_text(field: &[u8], joliet: bool) -> String {
    if joliet {
        return decode_ucs2be(field).trim().to_owned();
    }
    let text = field
        .iter()
        .take_while(|byte| **byte != 0)
        .map(|byte| char::from(*byte))
        .collect::<String>();
    text.trim().to_owned()
}

/// Decode a UCS-2 big-endian string.
pub fn decode_ucs2be(bytes: &[u8]) -> String {
    let mut out = String::new();
    let mut index = 0usize;
    while index + 1 < bytes.len() {
        let unit = u16::from_be_bytes([bytes[index], bytes[index + 1]]);
        index += 2;
        if unit == 0 {
            break;
        }
        match char::from_u32(u32::from(unit)) {
            Some(character) => out.push(character),
            None => out.push('\u{fffd}'),
        }
    }
    out
}

/// Drop the version suffix an ISO 9660 or Joliet file identifier carries.
fn strip_version_str(text: &str) -> String {
    match text.rsplit_once(';') {
        Some((stem, ver)) if !ver.is_empty() && ver.bytes().all(|b| b.is_ascii_digit()) => {
            stem.to_owned()
        }
        _ => match text.find(';') {
            Some(index) => text[..index].to_owned(),
            None => text.to_owned(),
        },
    }
}

/// Drop the version suffix an ISO 9660 file identifier carries.
fn strip_version(name: &[u8]) -> String {
    let text: String = name
        .iter()
        .take_while(|byte| **byte != 0)
        .map(|byte| char::from(*byte))
        .collect();
    strip_version_str(&text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_version_suffix_is_dropped() {
        assert_eq!(strip_version(b"NOTES.TXT;1"), "NOTES.TXT");
        assert_eq!(strip_version(b"NOTES.TXT"), "NOTES.TXT");
        assert_eq!(
            strip_version_str("Long Note Name.txt;1"),
            "Long Note Name.txt"
        );
    }

    #[test]
    fn a_joliet_name_is_decoded() {
        let bytes = [0x00, b'N', 0x00, b'o', 0x00, b't', 0x00, b'e'];
        assert_eq!(decode_ucs2be(&bytes), "Note");
    }

    #[test]
    fn joliet_directory_record_decodes_ucs2be_without_multi_extent_flag() {
        let ucs2: Vec<u8> = "Mixed Case (2026).txt;1"
            .encode_utf16()
            .flat_map(u16::to_be_bytes)
            .collect();
        let len = 33 + ucs2.len() + (33 + ucs2.len()) % 2;
        let mut record = vec![0u8; len];
        record[0] = len as u8;
        record[25] = 0x00; // Regular file, bit 7 NOT set
        record[32] = ucs2.len() as u8;
        record[33..33 + ucs2.len()].copy_from_slice(&ucs2);
        let parsed = parse_dir_record(&record, true).expect("Joliet record parses");
        assert_eq!(parsed.identifier, "Mixed Case (2026).txt");

        // Non-Joliet multi-extent record (bit 7 set) still decodes as ISO single-byte.
        let iso_name = b"LARGE.BIN;1";
        let iso_len = 33 + iso_name.len();
        let mut iso_record = vec![0u8; iso_len];
        iso_record[0] = iso_len as u8;
        iso_record[25] = 0x80; // Multi-extent bit
        iso_record[32] = iso_name.len() as u8;
        iso_record[33..33 + iso_name.len()].copy_from_slice(iso_name);
        let parsed_iso = parse_dir_record(&iso_record, false).expect("ISO multi-extent parses");
        assert_eq!(parsed_iso.identifier, "LARGE.BIN");
    }

    #[test]
    fn a_text_field_drops_its_padding() {
        let mut field = [0u8; 32];
        field[..5].copy_from_slice(b"DISC1");
        assert_eq!(decode_text(&field, false), "DISC1");
    }
}
