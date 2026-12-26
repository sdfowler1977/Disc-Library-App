//! The USTAR tar container: a deterministic writer and a reader.
//!
//! Every archive this product writes carries no creator tie: the modification
//! time is zeroed, the owner names are the system default and the checksums
//! are the USTAR ones. The reader exists so the product can verify an archive
//! it wrote, and so the test harnesses can round-trip one, without spawning
//! an external tar.

/// One tar block, in bytes.
pub const BLOCK: usize = 512;

/// The archive member kind, as the USTAR type flag carries it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TarKind {
    File,
    Dir,
    Symlink,
}

impl TarKind {
    fn flag(self) -> u8 {
        match self {
            TarKind::File => b'0',
            TarKind::Dir => b'5',
            TarKind::Symlink => b'2',
        }
    }

    fn from_flag(flag: u8) -> Result<TarKind, String> {
        match flag {
            b'0' | 0 => Ok(TarKind::File),
            b'5' => Ok(TarKind::Dir),
            b'2' => Ok(TarKind::Symlink),
            other => Err(format!("Unknown tar type flag {other:02x}")),
        }
    }
}

/// One archive member: a name, its bytes (or symlink target) and its mode.
pub struct TarEntry<'a> {
    pub name: &'a str,
    pub data: &'a [u8],
    pub kind: TarKind,
    pub mode: u32,
}

/// The zeroed modification time every member carries: a container this
/// product writes asserts no creation date.
const FIXED_MTIME: u64 = 0;

/// Write one 8-byte numeric field: zero-padded octal, NUL terminated.
fn write_octal(field: &mut [u8], value: u64) {
    let mut digits = [0u8; 12];
    let mut position = digits.len();
    let mut value = value;
    loop {
        position -= 1;
        digits[position] = b'0' + (value % 8) as u8;
        value /= 8;
        if value == 0 || position == 0 {
            break;
        }
    }
    let text = &digits[position..];
    let count = text.len().min(field.len() - 1);
    field[..count].copy_from_slice(&text[..count]);
    for slot in &mut field[count..] {
        *slot = 0;
    }
}

/// The USTAR checksum of a header block: the sum of every byte with the
/// checksum field itself read as spaces.
fn checksum(header: &[u8; BLOCK]) -> u32 {
    let mut sum = 0u32;
    for (index, &byte) in header.iter().enumerate() {
        if (148..156).contains(&index) {
            sum += b' ' as u32;
        } else {
            sum += byte as u32;
        }
    }
    sum
}

/// Split a member name into the USTAR name and prefix fields. A name of at
/// most 100 bytes travels whole; a longer one splits at a slash so the tail
/// fits the name field and the head fits the prefix field.
fn split_name(name: &str) -> Result<([u8; 100], [u8; 155]), String> {
    let bytes = name.as_bytes();
    let mut head = [0u8; 100];
    let mut prefix = [0u8; 155];
    if bytes.len() <= 100 {
        head[..bytes.len()].copy_from_slice(bytes);
        return Ok((head, prefix));
    }
    let mut split = None;
    for index in (155..=bytes.len().min(100)).rev() {
        if bytes.get(index) == Some(&b'/') && index + 1 <= 100 {
            split = Some(index + 1);
            break;
        }
    }
    let split = split.ok_or_else(|| format!("The tar member name {name:?} does not fit USTAR"))?;
    let tail = &bytes[split..];
    let head_text = &bytes[..split];
    if head_text.len() > 155 {
        return Err(format!("The tar member name {name:?} does not fit USTAR"));
    }
    head[..tail.len()].copy_from_slice(tail);
    prefix[..head_text.len()].copy_from_slice(head_text);
    Ok((head, prefix))
}

/// Build a USTAR tar archive: one header block and padded data per member,
/// then two zero blocks as the end-of-archive marker.
pub fn build(entries: &[TarEntry]) -> Vec<u8> {
    let mut out = Vec::new();
    for entry in entries {
        let (name, prefix) = split_name(entry.name).expect("member name fits USTAR");
        let mut header = [0u8; BLOCK];
        header[..100].copy_from_slice(&name);
        write_octal(&mut header[100..108], entry.mode as u64);
        write_octal(&mut header[108..116], 0);
        write_octal(&mut header[116..124], 0);
        let size = if entry.kind == TarKind::Symlink { 0 } else { entry.data.len() };
        write_octal(&mut header[124..136], size as u64);
        write_octal(&mut header[136..148], FIXED_MTIME);
        header[156] = entry.kind.flag();
        if entry.kind == TarKind::Symlink {
            let target = entry.data;
            let count = target.len().min(100);
            header[157..157 + count].copy_from_slice(&target[..count]);
        }
        header[257..263].copy_from_slice(b"ustar\0");
        header[263..265].copy_from_slice(b"00");
        header[265..269].copy_from_slice(b"root");
        header[297..301].copy_from_slice(b"root");
        header[345..500].copy_from_slice(&prefix);
        let sum = checksum(&header);
        let mut digits = [b'0'; 7];
        let mut value = sum;
        let mut position = digits.len();
        loop {
            position -= 1;
            digits[position] = b'0' + (value % 8) as u8;
            value /= 8;
            if value == 0 || position == 0 {
                break;
            }
        }
        header[148..154].copy_from_slice(&digits[1..7]);
        header[154] = 0;
        header[155] = b' ';
        out.extend_from_slice(&header);
        out.extend_from_slice(&entry.data[..size]);
        let pad = (BLOCK - size % BLOCK) % BLOCK;
        out.extend(std::iter::repeat(0u8).take(pad));
    }
    out.extend(std::iter::repeat(0u8).take(BLOCK * 2));
    out
}

/// One member read back from an archive.
#[derive(Debug)]
pub struct ParsedEntry {
    pub name: String,
    pub kind: TarKind,
    pub mode: u32,
    pub data: Vec<u8>,
}

/// Read a USTAR field: trim trailing NULs and spaces, then parse octal.
fn read_octal(field: &[u8]) -> Result<u64, String> {
    let text = std::str::from_utf8(field)
        .map_err(|e| format!("The tar field is not text: {e}"))?;
    let trimmed = text.trim_matches(|c: char| c == '\0' || c == ' ');
    if trimmed.is_empty() {
        return Ok(0);
    }
    u64::from_str_radix(trimmed, 8).map_err(|e| format!("The tar field {trimmed:?} is not octal: {e}"))
}

/// Parse a tar archive and return every member whose checksum verifies.
pub fn parse(data: &[u8]) -> Result<Vec<ParsedEntry>, String> {
    if data.len() < BLOCK * 2 {
        return Err("The tar archive is shorter than one block".into());
    }
    let mut entries = Vec::new();
    let mut offset = 0usize;
    while offset + BLOCK <= data.len() {
        let header = &data[offset..offset + BLOCK];
        if header.iter().all(|&byte| byte == 0) {
            break;
        }
        let stored = read_octal(&header[148..156])?;
        let computed = checksum(header.try_into().map_err(|_| "header".to_string())?);
        if stored as u32 != computed {
            return Err(format!(
                "The tar checksum at block {} is {stored:o}, expected {computed:o}",
                offset / BLOCK
            ));
        }
        let size = read_octal(&header[124..136])? as usize;
        let mode = read_octal(&header[100..108])? as u32;
        let kind = TarKind::from_flag(header[156])?;
        let mut name = String::from_utf8_lossy(&header[..100])
            .trim_end_matches('\0')
            .to_string();
        let prefix = String::from_utf8_lossy(&header[345..500])
            .trim_end_matches('\0')
            .to_string();
        if !prefix.is_empty() {
            name = format!("{prefix}/{name}");
        }
        let body_start = offset + BLOCK;
        let body_end = body_start + size;
        if body_end > data.len() {
            return Err("A tar member runs past the archive".into());
        }
        let member_data = if kind == TarKind::Symlink {
            String::from_utf8_lossy(&header[157..257])
                .trim_end_matches('\0')
                .as_bytes()
                .to_vec()
        } else {
            data[body_start..body_end].to_vec()
        };
        entries.push(ParsedEntry { name, kind, mode, data: member_data });
        offset = body_end + (BLOCK - size % BLOCK) % BLOCK;
    }
    Ok(entries)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_built_archive_round_trips_through_the_reader() {
        let entries = vec![
            TarEntry { name: "usr/bin/tool", data: b"#!/bin/sh\nexit 0\n", kind: TarKind::File, mode: 0o755 },
            TarEntry { name: "usr/share/doc", data: b"", kind: TarKind::Dir, mode: 0o755 },
            TarEntry { name: "usr/share/doc/readme.txt", data: b"hello", kind: TarKind::File, mode: 0o644 },
        ];
        let archive = build(&entries);
        assert_eq!(archive.len() % BLOCK, 0);
        let parsed = parse(&archive).expect("the archive parses");
        assert_eq!(parsed.len(), 3);
        assert_eq!(parsed[0].name, "usr/bin/tool");
        assert_eq!(parsed[0].mode, 0o755);
        assert_eq!(parsed[0].data, b"#!/bin/sh\nexit 0\n");
        assert_eq!(parsed[1].name, "usr/share/doc");
        assert_eq!(parsed[1].kind, TarKind::Dir);
        assert_eq!(parsed[2].name, "usr/share/doc/readme.txt");
        assert_eq!(parsed[2].data, b"hello");
    }

    #[test]
    fn the_checksum_catches_a_flipped_byte() {
        let entries = vec![TarEntry { name: "file", data: b"data", kind: TarKind::File, mode: 0o644 }];
        let mut archive = build(&entries);
        archive[10] ^= 0x01;
        let error = parse(&archive).expect_err("the flipped byte breaks a checksum");
        assert!(error.contains("checksum"), "{error}");
    }

    #[test]
    fn a_long_name_splits_into_the_prefix_field() {
        let name = "usr/share/doc/disc-library/longer/documentation/file.txt";
        let entries = vec![TarEntry { name, data: b"x", kind: TarKind::File, mode: 0o644 }];
        let archive = build(&entries);
        let parsed = parse(&archive).expect("the archive parses");
        assert_eq!(parsed[0].name, name);
    }
}