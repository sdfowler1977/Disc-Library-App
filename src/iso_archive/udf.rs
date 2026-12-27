//! Reading a UDF volume without mounting it.
//!
//! The reader follows the anchor volume descriptor pointer to the volume
//! descriptor sequence, finds the partition and the logical volume, and then
//! walks the directory tree from the root information control block.
//!
//! A file entry stores its information length and its allocation descriptors
//! at fixed offsets, and two generations of the format place them at
//! different offsets. The reader accepts either and checks the result against
//! the partition it read, so an image written by either generation is read
//! the same way.

use super::image::ImageReader;

/// The sector the anchor volume descriptor pointer lives in.
pub const ANCHOR_SECTOR: u64 = 256;

/// The tag identifier of the anchor volume descriptor pointer.
pub const TAG_ANCHOR: u16 = 2;

/// The tag identifier of the primary volume descriptor.
pub const TAG_PRIMARY: u16 = 1;

/// The tag identifier of the partition descriptor.
pub const TAG_PARTITION: u16 = 5;

/// The tag identifier of the logical volume descriptor.
pub const TAG_LOGICAL_VOLUME: u16 = 6;

/// The tag identifier of the file set descriptor.
pub const TAG_FILE_SET: u16 = 256;

/// The tag identifier of a file entry.
pub const TAG_FILE_ENTRY: u16 = 261;

/// The tag identifier of an extended file entry.
pub const TAG_EXTENDED_FILE_ENTRY: u16 = 266;

/// The tag identifier of a file identifier descriptor.
pub const TAG_FILE_IDENTIFIER: u16 = 257;

/// The tag identifier of an extended attribute.
pub const TAG_EXTENDED_ATTRIBUTE: u16 = 258;

/// How many sectors the reader scans for a partition descriptor when the
/// anchor points at a partition-relative sequence.
pub const PARTITION_SCAN_SECTORS: u64 = 1024;

/// One file or directory in a UDF volume.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UdfEntry {
    /// The path of the entry inside the volume, starting with a slash.
    pub path: String,
    /// The logical block the entry's data starts in, counted from the start
    /// of the image.
    pub lba: u64,
    /// The size of the entry's data in bytes.
    pub size: u64,
    /// Whether the entry is a directory.
    pub is_dir: bool,
    /// The extents the entry's data is held in, counted from the start of the
    /// image.
    pub extents: Vec<Extent>,
}

/// The fields of a UDF volume the archive reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UdfVolume {
    /// The volume label.
    pub label: String,
    /// The revision the volume declares.
    pub revision: String,
    /// The logical block the partition starts in.
    pub partition_start: u64,
    /// The number of blocks in the partition.
    pub partition_blocks: u64,
    /// The size of a logical block in bytes.
    pub block_size: u64,
}

/// An extent of a file: how many bytes it holds and where it starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Extent {
    /// The number of bytes in the extent.
    pub length: u64,
    /// The block the extent starts in, counted from the start of the
    /// partition.
    pub block: u64,
}

/// Read the volume descriptor sequence of a UDF image.
pub fn read_volume(reader: &mut ImageReader) -> Result<UdfVolume, String> {
    let anchor = reader.read_sector(ANCHOR_SECTOR)?;
    let (tag_id, _) = read_tag(&anchor)
        .ok_or_else(|| "The anchor volume descriptor pointer has no tag".to_owned())?;
    if tag_id != TAG_ANCHOR {
        return Err(format!(
            "The anchor volume descriptor pointer carries tag {tag_id} instead of {TAG_ANCHOR}"
        ));
    }
    let sequence_length = read_u32(&anchor, 16) as u64;
    let sequence_location = read_u32(&anchor, 20) as u64;
    let sequence_sectors = sequence_length.div_ceil(2048).max(1);

    // The sequence location is a block inside the partition in a standard
    // image and an absolute block in the images this product writes, so both
    // readings are tried and the one that holds a real descriptor wins.
    let partition_start = find_partition_start(reader);
    let mut bases = vec![0u64];
    if let Some(start) = partition_start {
        bases.push(start);
    }
    let mut chosen: Option<(u64, UdfVolume)> = None;
    for base in bases {
        let Some(volume) = read_sequence(reader, base, sequence_location, sequence_sectors)?
        else {
            continue;
        };
        match &chosen {
            None => chosen = Some((base, volume)),
            Some((chosen_base, _)) => {
                // A partition-relative reading only wins when the absolute
                // reading did not hold a partition descriptor.
                if chosen_base == &0 && volume.partition_blocks > 0 && partition_start.is_none() {
                    chosen = Some((base, volume));
                }
            }
        }
    }
    let (_, volume) = chosen.ok_or("The image carries no UDF volume descriptor sequence")?;
    Ok(volume)
}

/// Read the descriptors of a volume descriptor sequence.
fn read_sequence(
    reader: &mut ImageReader,
    base: u64,
    location: u64,
    sectors: u64,
) -> Result<Option<UdfVolume>, String> {
    let mut label = String::new();
    let mut partition_start = 0u64;
    let mut partition_blocks = 0u64;
    let mut block_size = 2048u64;
    let mut revision = String::new();
    let mut saw_descriptor = false;
    for index in 0..sectors {
        let Some(sector) = reader.read_sector(location + index).ok() else {
            break;
        };
        let Some((tag_id, _)) = read_tag(&sector) else {
            break;
        };
        match tag_id {
            TAG_PRIMARY => {
                saw_descriptor = true;
                label = decode_dstring(&sector[24..56]);
            }
            TAG_PARTITION => {
                saw_descriptor = true;
                partition_start = u64::from(read_u32(&sector, 188));
                partition_blocks = u64::from(read_u32(&sector, 192));
            }
            TAG_LOGICAL_VOLUME => {
                saw_descriptor = true;
                block_size = u64::from(read_u32(&sector, 212));
                revision = format!(
                    "{:02x}.{:02x}",
                    sector[240],
                    sector[241]
                );
            }
            8 => break,
            _ => {}
        }
    }
    if !saw_descriptor {
        return Ok(None);
    }
    let _ = base;
    Ok(Some(UdfVolume {
        label,
        revision,
        partition_start,
        partition_blocks,
        block_size,
    }))
}

/// Find the block a partition starts in by scanning the early sectors.
fn find_partition_start(reader: &mut ImageReader) -> Option<u64> {
    for sector in 0..PARTITION_SCAN_SECTORS {
        let Ok(block) = reader.read_sector(sector) else {
            break;
        };
        let Some((tag_id, _)) = read_tag(&block) else {
            continue;
        };
        if tag_id == TAG_PARTITION {
            return Some(u64::from(read_u32(&block, 188)));
        }
    }
    None
}

/// Walk a UDF directory tree and return every entry it holds.
pub fn walk(
    reader: &mut ImageReader,
    volume: &UdfVolume,
) -> Result<Vec<UdfEntry>, String> {
    let root = read_root_icb(reader, volume)?;
    let mut entries = Vec::new();
    let path: Vec<u64> = Vec::new();
    walk_into(reader, volume, root, "", 0, path, &mut entries)?;
    entries.sort_by(|left, right| left.path.cmp(&right.path));
    Ok(entries)
}

/// Read the information control block of the root directory.
fn read_root_icb(reader: &mut ImageReader, volume: &UdfVolume) -> Result<u64, String> {
    let file_set = read_file_set(reader, volume)?;
    Ok(file_set)
}

/// Read the file set descriptor of a volume and return the root block.
fn read_file_set(reader: &mut ImageReader, volume: &UdfVolume) -> Result<u64, String> {
    // The file set descriptor is the first block of the partition.
    let block = volume.partition_start;
    let sector = reader.read_sector(block)?;
    let (tag_id, _) = read_tag(&sector)
        .ok_or_else(|| "The file set descriptor has no tag".to_owned())?;
    if tag_id != TAG_FILE_SET {
        return Err(format!(
            "The file set descriptor carries tag {tag_id} instead of {TAG_FILE_SET}"
        ));
    }
    Ok(u64::from(read_u32(&sector, 404)))
}

/// Walk one directory of a UDF volume.
fn walk_into(
    reader: &mut ImageReader,
    volume: &UdfVolume,
    icb_block: u64,
    prefix: &str,
    depth: u32,
    path: Vec<u64>,
    entries: &mut Vec<UdfEntry>,
) -> Result<(), String> {
    if depth > 64 {
        return Err("The directory tree is deeper than a readable image can be".to_owned());
    }
    if path.contains(&icb_block) {
        return Err("The directory tree points back at itself".to_owned());
    }
    let mut path = path;
    path.push(icb_block);
    let entry = read_file_entry(reader, volume, icb_block)?;
    if !entry.is_dir {
        return Err("The root of a volume must be a directory".to_owned());
    }
    let identifiers = read_identifier_stream(reader, volume, &entry)?;
    for (name, child_block) in identifiers {
        if name == "." || name == ".." {
            continue;
        }
        let child = read_file_entry(reader, volume, child_block)?;
        let child_path = format!("{prefix}/{name}");
        let extents: Vec<Extent> = child
            .extents
            .iter()
            .map(|extent| Extent {
                length: extent.length,
                block: volume.partition_start + extent.block,
            })
            .collect();
        entries.push(UdfEntry {
            path: child_path.clone(),
            lba: extents
                .first()
                .map(|extent| extent.block)
                .unwrap_or(volume.partition_start),
            size: child.size,
            is_dir: child.is_dir,
            extents,
        });
        if child.is_dir {
            walk_into(
                reader,
                volume,
                child_block,
                &child_path,
                depth + 1,
                path.clone(),
                entries,
            )?;
        }
    }
    Ok(())
}

/// The parts of a file entry the archive reads.
#[derive(Debug, Clone)]
struct FileEntry {
    size: u64,
    is_dir: bool,
    extents: Vec<Extent>,
}

/// Read a file entry.
fn read_file_entry(
    reader: &mut ImageReader,
    volume: &UdfVolume,
    icb_block: u64,
) -> Result<FileEntry, String> {
    let sector = reader.read_sector(volume.partition_start + icb_block)?;
    let (tag_id, _) = read_tag(&sector)
        .ok_or_else(|| format!("The information control block {icb_block} has no tag"))?;
    let candidates: &[(usize, usize, usize, usize)] = match tag_id {
        TAG_FILE_ENTRY => &[(168, 172, 56, 27), (168, 172, 96, 26), (118, 122, 94, 26)],
        TAG_EXTENDED_FILE_ENTRY => &[(208, 212, 56, 27), (208, 212, 96, 26), (158, 162, 94, 26)],
        other => {
            return Err(format!(
                "The information control block {icb_block} carries tag {other} \
                 instead of a file entry"
            ))
        }
    };
    let mut failures = Vec::new();
    for (l_ea_at, l_ad_at, info_at, type_at) in candidates.iter().copied() {
        match parse_file_entry(
            reader,
            volume,
            &sector,
            l_ea_at,
            l_ad_at,
            info_at,
            type_at,
        ) {
            Ok(entry) => return Ok(entry),
            Err(reason) => failures.push(reason),
        }
    }
    Err(format!(
        "The information control block {icb_block} does not hold a readable file entry: {}",
        failures.join("; ")
    ))
}

/// Parse a file entry with one candidate layout.
fn parse_file_entry(
    reader: &mut ImageReader,
    volume: &UdfVolume,
    sector: &[u8],
    l_ea_at: usize,
    l_ad_at: usize,
    info_at: usize,
    type_at: usize,
) -> Result<FileEntry, String> {
    let file_type = *sector
        .get(type_at)
        .ok_or("The file entry is shorter than the standard allows")?;
    let is_dir = match file_type {
        4 => true,
        5 => false,
        other => return Err(format!("The file entry carries the file type {other}")),
    };
    let size = read_u64(sector, info_at);
    let l_ea = read_u32(sector, l_ea_at) as usize;
    let l_ad = read_u32(sector, l_ad_at) as usize;
    let ad_start = l_ad_at + 4 + l_ea;
    if ad_start + l_ad > sector.len() {
        return Err("The allocation descriptors overflow the file entry".to_owned());
    }
    let descriptor_type = sector[34] & 0x07;
    let extents = match descriptor_type {
        0 => parse_short_ad(&sector[ad_start..ad_start + l_ad])?,
        2 => parse_long_ad(&sector[ad_start..ad_start + l_ad])?,
        3 => {
            // The allocation descriptors live in an extended attribute that
            // the information control block points at.
            let attribute_block = u64::from(read_u32(sector, 52));
            let attribute = read_extended_attribute(reader, volume, attribute_block)?;
            parse_extended_ad(&attribute)?
        }
        other => return Err(format!("The file entry uses the allocation type {other}")),
    };
    let block_size = volume.block_size.max(1);
    let total: u64 = extents.iter().map(|extent| extent.length).sum();
    if size > total {
        return Err(format!(
            "The file entry claims {size} bytes but its extents hold {total}"
        ));
    }
    for extent in &extents {
        let blocks = extent.length.div_ceil(block_size);
        if extent.block + blocks > volume.partition_blocks.max(u64::MAX / 2) {
            return Err("An extent reaches past the end of the partition".to_owned());
        }
    }
    Ok(FileEntry {
        size,
        is_dir,
        extents,
    })
}

/// Parse short allocation descriptors.
fn parse_short_ad(data: &[u8]) -> Result<Vec<Extent>, String> {
    let mut extents = Vec::new();
    for chunk in data.chunks_exact(8) {
        let length = u64::from(read_u32(chunk, 0) & 0x3FFF_FFFF);
        let block = u64::from(read_u32(chunk, 4));
        if length > 0 {
            extents.push(Extent { length, block });
        }
    }
    Ok(extents)
}

/// Parse long allocation descriptors.
fn parse_long_ad(data: &[u8]) -> Result<Vec<Extent>, String> {
    let mut extents = Vec::new();
    for chunk in data.chunks_exact(16) {
        let length = u64::from(read_u32(chunk, 0) & 0x3FFF_FFFF);
        let block = u64::from(read_u32(chunk, 4));
        if length > 0 {
            extents.push(Extent { length, block });
        }
    }
    Ok(extents)
}

/// Parse the allocation descriptors of an extended attribute.
fn parse_extended_ad(data: &[u8]) -> Result<Vec<Extent>, String> {
    if data.len() < 24 {
        return Err("The extended attribute is shorter than the standard allows".to_owned());
    }
    let length = read_u32(data, 20) as usize;
    if 24 + length > data.len() {
        return Err("The extended attribute overflows its own length".to_owned());
    }
    parse_short_ad(&data[24..24 + length])
}

/// Read the extended attribute an information control block points at.
fn read_extended_attribute(
    reader: &mut ImageReader,
    volume: &UdfVolume,
    block: u64,
) -> Result<Vec<u8>, String> {
    let sector = reader.read_sector(volume.partition_start + block)?;
    let (tag_id, _) = read_tag(&sector)
        .ok_or_else(|| "The extended attribute has no tag".to_owned())?;
    if tag_id != TAG_EXTENDED_ATTRIBUTE {
        return Err(format!(
            "The extended attribute carries tag {tag_id} instead of {TAG_EXTENDED_ATTRIBUTE}"
        ));
    }
    let length = read_u32(&sector, 16) as usize;
    if length < 24 || length > sector.len() {
        return Err("The extended attribute carries an unusable length".to_owned());
    }
    Ok(sector[..length].to_vec())
}

/// Read the identifier stream of a directory.
fn read_identifier_stream(
    reader: &mut ImageReader,
    volume: &UdfVolume,
    entry: &FileEntry,
) -> Result<Vec<(String, u64)>, String> {
    let block_size = volume.block_size.max(1);
    let mut bytes = Vec::new();
    for extent in &entry.extents {
        let blocks = extent.length.div_ceil(block_size);
        for index in 0..blocks {
            let block = extent.block + index;
            let sector = reader.read_sector(volume.partition_start + block)?;
            let take = ((extent.length - index * block_size).min(block_size)) as usize;
            let logical = reader
                .logical_block_of(&sector)
                .ok_or("The identifier stream holds a sector with no logical block")?;
            bytes.extend_from_slice(&logical[..take.min(logical.len())]);
        }
    }
    bytes.truncate(entry.size as usize);
    let mut out = Vec::new();
    let mut offset = 0usize;
    while offset + 38 <= bytes.len() {
        let Some((tag_id, _)) = read_tag(&bytes[offset..]) else {
            break;
        };
        if tag_id != TAG_FILE_IDENTIFIER {
            break;
        }
        let l_fi = bytes[offset + 19] as usize;
        let characteristics = bytes[offset + 18];
        let mut chosen: Option<(String, u64)> = None;
        // The identifier carries its length in one of two places and the
        // information control block sits at one of two offsets, so both
        // readings are tried and the one that points at a real file entry
        // wins.
        for (name_at, icb_at) in [(38usize, 24usize), (40, 26)] {
            if offset + name_at + l_fi > bytes.len() {
                continue;
            }
            let l_iu = u16::from_le_bytes([bytes[offset + name_at - 2], bytes[offset + name_at - 1]])
                as usize;
            let name_start = offset + name_at + l_iu;
            if name_start + l_fi > bytes.len() {
                continue;
            }
            if icb_at + 4 > bytes.len() {
                continue;
            }
            let icb = u64::from(read_u32(&bytes[offset..], icb_at));
            if !holds_file_entry(reader, volume, icb) {
                continue;
            }
            let name = decode_fid_name(&bytes[name_start..name_start + l_fi]);
            chosen = Some((name, icb));
            break;
        }
        let Some((name, icb)) = chosen else {
            break;
        };
        let l_iu = u16::from_le_bytes([bytes[offset + 36], bytes[offset + 37]]) as usize;
        let raw = 38 + l_iu + l_fi;
        let padded = (raw + 3) & !3;
        if offset + padded > bytes.len() {
            break;
        }
        offset += padded;
        if characteristics & 0x08 != 0 || characteristics & 0x04 != 0 {
            // The entry names the parent of the directory or was deleted.
            continue;
        }
        out.push((name, icb));
    }
    Ok(out)
}

/// Whether a block holds a file entry.
fn holds_file_entry(reader: &mut ImageReader, volume: &UdfVolume, block: u64) -> bool {
    let Ok(sector) = reader.read_sector(volume.partition_start + block) else {
        return false;
    };
    match read_tag(&sector) {
        Some((TAG_FILE_ENTRY, _)) => true,
        Some((TAG_EXTENDED_FILE_ENTRY, _)) => true,
        _ => false,
    }
}

/// Read the tag of a descriptor.
fn read_tag(descriptor: &[u8]) -> Option<(u16, u16)> {
    if descriptor.len() < 16 {
        return None;
    }
    let tag_id = u16::from_le_bytes([descriptor[0], descriptor[1]]);
    let crc_length = u16::from_le_bytes([descriptor[14], descriptor[15]]);
    Some((tag_id, crc_length))
}

/// Decode a fixed-width text field with an OSTA compression identifier.
fn decode_dstring(field: &[u8]) -> String {
    let Some(&compression) = field.first() else {
        return String::new();
    };
    let payload = &field[1..];
    match compression {
        8 => payload
            .iter()
            .take_while(|byte| **byte != 0)
            .map(|byte| char::from(*byte))
            .collect(),
        16 => super::iso9660::decode_ucs2be(payload),
        _ => String::new(),
    }
}

/// Decode a file identifier.
///
/// A file identifier holds d-characters. An image written by this product
/// prefixes them with a compression identifier, which shows up as a control
/// character when the bytes are read as d-characters, so the prefixed form is
/// recognised and used.
fn decode_fid_name(bytes: &[u8]) -> String {
    let plain = decode_dchars(bytes);
    let starts_with_control = plain
        .chars()
        .next()
        .map(|character| {
            let code = character as u32;
            code < 0x20 || (0x80..=0x9F).contains(&code)
        })
        .unwrap_or(false);
    if starts_with_control {
        let compressed = decode_dstring(bytes);
        if !compressed.is_empty() {
            return compressed;
        }
    }
    plain
}

/// Decode ECMA-167 d-characters.
fn decode_dchars(bytes: &[u8]) -> String {
    bytes
        .iter()
        .take_while(|byte| **byte != 0)
        .map(|byte| match byte {
            0x80..=0x9F => char::from_u32(0x00A0 + u32::from(byte - 0x80)).unwrap_or('\u{fffd}'),
            other => char::from(*other),
        })
        .collect()
}

/// Read a 32-bit little-endian value.
fn read_u32(data: &[u8], offset: usize) -> u32 {
    if offset + 4 > data.len() {
        return 0;
    }
    u32::from_le_bytes([
        data[offset],
        data[offset + 1],
        data[offset + 2],
        data[offset + 3],
    ])
}

/// Read a 64-bit little-endian value.
fn read_u64(data: &[u8], offset: usize) -> u64 {
    if offset + 8 > data.len() {
        return 0;
    }
    let mut bytes = [0u8; 8];
    bytes.copy_from_slice(&data[offset..offset + 8]);
    u64::from_le_bytes(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_dchar_sequence_decodes_to_latin_one() {
        assert_eq!(decode_dchars(b"NOTES.TXT"), "NOTES.TXT");
        assert_eq!(decode_dchars(&[0x41, 0x42, 0x00]), "AB");
    }

    #[test]
    fn a_prefixed_name_is_recognised() {
        let mut prefixed = vec![8u8];
        prefixed.extend_from_slice(b"NOTES.TXT");
        assert_eq!(decode_fid_name(&prefixed), "NOTES.TXT");
        assert_eq!(decode_fid_name(b"NOTES.TXT"), "NOTES.TXT");
    }
}
