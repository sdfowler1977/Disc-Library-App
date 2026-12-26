//! The RPM package container: a 96-byte lead, a signature header, a main
//! header and a gzip-compressed `cpio newc` payload. Every byte is written by
//! the product's own code - no `rpm`, no `cpio`, no external tool - and the
//! reader exists so a package this product writes can be verified and inspected
//! without spawning anything.
//!
//! The layout follows rpm 4.18: the lead carries the name-version-release and a
//! constant architecture number, the signature header carries the SHA-1,
//! SHA-256 and MD5 over the main header and payload plus the reserved space,
//! and the main header carries the package metadata, the file list and the
//! payload digests. Both headers end in a region marker that ties the index to
//! the store.

use super::{Package, R};
use crate::packaging::deflate;
use crate::packaging::digest;

/// Header entry type codes.
const TYPE_INT16: u32 = 3;
const TYPE_INT32: u32 = 4;
const TYPE_STRING: u32 = 6;
const TYPE_BIN: u32 = 7;
const TYPE_STRING_ARRAY: u32 = 8;
const TYPE_I18NSTRING: u32 = 9;

/// The lead and header magic numbers.
const LEAD_MAGIC: [u8; 4] = [0xed, 0xab, 0xee, 0xdb];
const LEAD_SIZE: usize = 96;
const HEADER_MAGIC: [u8; 4] = [0x8e, 0xad, 0xe8, 0x01];

/// The region marker tag of each header.
const SIG_REGION: u32 = 62;
const MAIN_REGION: u32 = 63;

/// The signature header tags.
const SIG_SHA1: u32 = 269;
const SIG_SHA256: u32 = 273;
const SIG_SIZE: u32 = 1000;
const SIG_MD5: u32 = 1004;
const SIG_PAYLOADSIZE: u32 = 1007;
const SIG_RESERVEDSPACE: u32 = 1008;

/// The main header tags this writer emits.
const TAG_I18NTABLE: u32 = 100;
const TAG_NAME: u32 = 1000;
const TAG_VERSION: u32 = 1001;
const TAG_RELEASE: u32 = 1002;
const TAG_SUMMARY: u32 = 1004;
const TAG_DESCRIPTION: u32 = 1005;
const TAG_BUILDTIME: u32 = 1006;
const TAG_BUILDHOST: u32 = 1007;
const TAG_SIZE: u32 = 1009;
const TAG_LICENSE: u32 = 1014;
const TAG_OS: u32 = 1021;
const TAG_ARCH: u32 = 1022;
const TAG_FILESIZES: u32 = 1028;
const TAG_FILEMODES: u32 = 1030;
const TAG_FILERDEVS: u32 = 1033;
const TAG_FILEMTIMES: u32 = 1034;
const TAG_FILEDIGESTS: u32 = 1035;
const TAG_FILELINKTOS: u32 = 1036;
const TAG_FILEFLAGS: u32 = 1037;
const TAG_FILEUSERNAME: u32 = 1039;
const TAG_FILEGROUPNAME: u32 = 1040;
const TAG_PROVIDENAME: u32 = 1047;
const TAG_DIRINDEXES: u32 = 1116;
const TAG_BASENAMES: u32 = 1117;
const TAG_DIRNAMES: u32 = 1118;
const TAG_PAYLOADFORMAT: u32 = 1124;
const TAG_PAYLOADCOMPRESSOR: u32 = 1125;
const TAG_PAYLOADFLAGS: u32 = 1126;
const TAG_FILEDIGESTALGO: u32 = 5011;
const TAG_ENCODING: u32 = 5062;
const TAG_PAYLOADSHA256: u32 = 5092;
const TAG_PAYLOADSHA256ALGO: u32 = 5093;
const TAG_PAYLOADSHA256ALT: u32 = 5097;

/// The provenance-free constants: a container this product writes asserts no
/// creation date and no build host, so the timestamps are zero and the host is
/// empty, exactly as the tar writer zeroes its modification times.
const BUILD_TIME: i32 = 0;
const BUILD_HOST: &str = "";
const FIXED_MTIME: u32 = 0;

/// The reserved space the signature header carries ahead of any future
/// signature: 32 bytes of header alignment plus the 4096 bytes rpm reserves.
const RESERVED_SPACE: usize = 4128;

/// The file-type bits a full mode carries.
const MODE_FILE: u32 = 0o100_000;
const MODE_SYMLINK: u32 = 0o120_000;

/// One header entry before it is placed in the store: a tag, its type code,
/// the already-encoded store bytes and the element count.
struct Entry {
    tag: u32,
    type_: u32,
    data: Vec<u8>,
    count: u32,
}

/// The natural alignment of a header entry type: the integer types align to
/// their width, everything else packs tightly.
fn type_size(type_: u32) -> usize {
    match type_ {
        TYPE_INT16 => 2,
        TYPE_INT32 => 4,
        _ => 1,
    }
}

/// Append one NUL-terminated string.
fn put_string(out: &mut Vec<u8>, text: &str) {
    out.extend_from_slice(text.as_bytes());
    out.push(0);
}

/// Append one big-endian 32-bit integer.
fn put_i32(out: &mut Vec<u8>, value: i32) {
    out.extend_from_slice(&value.to_be_bytes());
}

/// Append one big-endian 16-bit integer. The full file mode needs sixteen
/// unsigned bits, so the value is stored as its raw two's-complement pattern.
fn put_u16(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&(value as u16).to_be_bytes());
}

/// Encode one string entry.
fn string_entry(tag: u32, text: &str) -> Entry {
    let mut data = Vec::new();
    put_string(&mut data, text);
    Entry { tag, type_: TYPE_STRING, data, count: 1 }
}

/// Encode one i18n string entry. rpm 4.18 stores the text with no language
/// prefix, so this is the same encoding a string uses.
fn i18n_entry(tag: u32, text: &str) -> Entry {
    let mut data = Vec::new();
    put_string(&mut data, text);
    Entry { tag, type_: TYPE_I18NSTRING, data, count: 1 }
}

/// Encode one string-array entry.
fn string_array_entry(tag: u32, items: &[String]) -> Entry {
    let mut data = Vec::new();
    for item in items {
        put_string(&mut data, item);
    }
    Entry { tag, type_: TYPE_STRING_ARRAY, data, count: items.len() as u32 }
}

/// Encode one 32-bit integer-array entry.
fn i32_array_entry(tag: u32, values: &[i32]) -> Entry {
    let mut data = Vec::new();
    for value in values {
        put_i32(&mut data, *value);
    }
    Entry { tag, type_: TYPE_INT32, data, count: values.len() as u32 }
}

/// Encode one 16-bit integer-array entry.
fn u16_array_entry(tag: u32, values: &[u32]) -> Entry {
    let mut data = Vec::new();
    for value in values {
        put_u16(&mut data, *value);
    }
    Entry { tag, type_: TYPE_INT16, data, count: values.len() as u32 }
}

/// Encode one binary entry.
fn bin_entry(tag: u32, data: Vec<u8>) -> Entry {
    let count = data.len() as u32;
    Entry { tag, type_: TYPE_BIN, data, count }
}

/// Write one header blob: the magic, the index count and size, the index
/// entries sorted by tag, then the store. The non-region entries are laid out
/// in tag order with each one aligned to its type, and the region trailer is
/// appended last and pointed at by the region index entry.
fn build_header(region_tag: u32, mut entries: Vec<Entry>) -> R<Vec<u8>> {
    if entries.is_empty() {
        return Err("A package header needs at least one entry".into());
    }
    let nindex = entries.len() + 1;
    entries.sort_by_key(|entry| entry.tag);
    let mut store = Vec::new();
    let mut index: Vec<[u32; 4]> = Vec::new();
    for entry in &entries {
        let align = type_size(entry.type_);
        while store.len() % align != 0 {
            store.push(0);
        }
        let offset = store.len() as u32;
        store.extend_from_slice(&entry.data);
        index.push([entry.tag, entry.type_, offset, entry.count]);
    }
    let region_offset = store.len() as u32;
    let negative = 0u32.wrapping_sub((nindex as u32).wrapping_mul(16));
    store.extend_from_slice(&region_tag.to_be_bytes());
    store.extend_from_slice(&TYPE_BIN.to_be_bytes());
    store.extend_from_slice(&negative.to_be_bytes());
    store.extend_from_slice(&16u32.to_be_bytes());
    index.push([region_tag, TYPE_BIN, region_offset, 16]);
    index.sort_by_key(|row| row[0]);
    let hsize = store.len() as u32;
    let mut out = Vec::with_capacity(16 + index.len() * 16 + store.len());
    out.extend_from_slice(&HEADER_MAGIC);
    out.extend_from_slice(&[0, 0, 0, 0]);
    out.extend_from_slice(&(index.len() as u32).to_be_bytes());
    out.extend_from_slice(&hsize.to_be_bytes());
    for row in &index {
        out.extend_from_slice(&row[0].to_be_bytes());
        out.extend_from_slice(&row[1].to_be_bytes());
        out.extend_from_slice(&row[2].to_be_bytes());
        out.extend_from_slice(&row[3].to_be_bytes());
    }
    out.extend_from_slice(&store);
    Ok(out)
}

/// The 96-byte lead: the magic, the version, the constant architecture number,
/// the name-version-release, the operating system and the signature type.
fn build_lead(pkg: &Package) -> R<Vec<u8>> {
    let name = format!("{}-{}-{}", pkg.name, pkg.version, pkg.release);
    if name.len() > 66 {
        return Err(format!("The package name-version-release {name:?} exceeds 66 bytes"));
    }
    let mut out = Vec::with_capacity(LEAD_SIZE);
    out.extend_from_slice(&LEAD_MAGIC);
    out.push(3);
    out.push(0);
    out.extend_from_slice(&0u16.to_be_bytes());
    out.extend_from_slice(&1u16.to_be_bytes());
    let mut name_field = [0u8; 66];
    name_field[..name.len()].copy_from_slice(name.as_bytes());
    out.extend_from_slice(&name_field);
    out.extend_from_slice(&1u16.to_be_bytes());
    out.extend_from_slice(&5u16.to_be_bytes());
    out.extend_from_slice(&[0u8; 16]);
    Ok(out)
}

/// Split an absolute file path into its directory and base name.
fn split_path(path: &str) -> (String, String) {
    match path.rfind('/') {
        Some(index) => (path[..index].to_string(), path[index + 1..].to_string()),
        None => (String::new(), path.to_string()),
    }
}

/// The full mode a file carries: the regular-file type bits over the manifest
/// permission bits, or the symlink type bits for a link.
fn full_mode(file: &super::PackageFile) -> u32 {
    match &file.linkto {
        Some(_) => MODE_SYMLINK | 0o777,
        None => MODE_FILE | (file.mode & 0o7777),
    }
}

/// The bytes a file contributes to the payload: its content, or the target of
/// a symlink.
fn file_bytes(file: &super::PackageFile) -> &[u8] {
    match &file.linkto {
        Some(target) => target.as_bytes(),
        None => &file.content,
    }
}

/// Write one `cpio newc` entry: the `070701` magic, thirteen big-endian
/// 8-digit hex fields, the name, then the data, each padded to a four-byte
/// boundary.
fn cpio_entry(out: &mut Vec<u8>, ino: u32, mode: u32, mtime: u32, name: &str, data: &[u8]) {
    const TABLE: &[u8; 16] = b"0123456789abcdef";
    let field = |value: u32| {
        let mut digits = [0u8; 8];
        let mut value = value;
        for slot in digits.iter_mut().rev() {
            *slot = TABLE[(value & 0xf) as usize];
            value >>= 4;
        }
        digits
    };
    out.extend_from_slice(b"070701");
    for value in [
        ino,
        mode,
        0,
        0,
        1,
        mtime,
        data.len() as u32,
        0,
        0,
        0,
        0,
        (name.len() + 1) as u32,
        0,
    ] {
        out.extend_from_slice(&field(value));
    }
    out.extend_from_slice(name.as_bytes());
    out.push(0);
    while out.len() % 4 != 0 {
        out.push(0);
    }
    out.extend_from_slice(data);
    while out.len() % 4 != 0 {
        out.push(0);
    }
}

/// The gzip-compressed `cpio newc` payload: one entry per file with a `./`
/// prefixed name, then the trailer. Directory entries are not carried - the
/// header's directory names and indexes describe the tree.
fn build_payload(pkg: &Package) -> R<Vec<u8>> {
    let mut payload = Vec::new();
    let mut ino = 1u32;
    for file in &pkg.files {
        let name = format!("./{}", file.path.trim_start_matches('/'));
        if name.len() + 1 > u32::MAX as usize {
            return Err(format!("The package file {name:?} is too long"));
        }
        cpio_entry(&mut payload, ino, full_mode(file), FIXED_MTIME, &name, file_bytes(file));
        ino += 1;
    }
    cpio_entry(&mut payload, 0, 0, 0, "TRAILER!!!", &[]);
    Ok(payload)
}

/// The main header: the package metadata, the file list and the payload
/// digests, tied together by the immutable region marker.
fn build_main_header(pkg: &Package, compressed: &[u8], payload: &[u8]) -> R<Vec<u8>> {
    let mut filesizes: Vec<i32> = Vec::new();
    let mut filemodes: Vec<u32> = Vec::new();
    let mut filerdevs: Vec<u32> = Vec::new();
    let mut filemtimes: Vec<i32> = Vec::new();
    let mut filedigests: Vec<String> = Vec::new();
    let mut filelinktos: Vec<String> = Vec::new();
    let mut fileflags: Vec<i32> = Vec::new();
    let mut fileusernames: Vec<String> = Vec::new();
    let mut filegroupnames: Vec<String> = Vec::new();
    let mut dirnames: Vec<String> = Vec::new();
    let mut dirindexes: Vec<i32> = Vec::new();
    let mut basenames: Vec<String> = Vec::new();
    let mut total_size: i64 = 0;
    for file in &pkg.files {
        let bytes = file_bytes(file);
        filesizes.push(bytes.len() as i32);
        total_size += bytes.len() as i64;
        filemodes.push(full_mode(file));
        filerdevs.push(0);
        filemtimes.push(FIXED_MTIME as i32);
        filedigests.push(digest::hex(&digest::sha256(bytes)));
        filelinktos.push(file.linkto.clone().unwrap_or_default());
        fileflags.push(0);
        fileusernames.push("root".to_string());
        filegroupnames.push("root".to_string());
        let (dir, base) = split_path(&file.path);
        let stored = if dir.is_empty() { "/".to_string() } else { format!("{dir}/") };
        let index = match dirnames.iter().position(|name| *name == stored) {
            Some(position) => position,
            None => {
                dirnames.push(stored);
                dirnames.len() - 1
            }
        };
        dirindexes.push(index as i32);
        basenames.push(base);
    }
    let entries = vec![
        string_array_entry(TAG_I18NTABLE, &["C".to_string()]),
        string_entry(TAG_NAME, &pkg.name),
        string_entry(TAG_VERSION, &pkg.version),
        string_entry(TAG_RELEASE, &pkg.release),
        i18n_entry(TAG_SUMMARY, &pkg.summary),
        i18n_entry(TAG_DESCRIPTION, &pkg.description),
        i32_array_entry(TAG_BUILDTIME, &[BUILD_TIME]),
        string_entry(TAG_BUILDHOST, BUILD_HOST),
        i32_array_entry(TAG_SIZE, &[total_size as i32]),
        string_entry(TAG_LICENSE, &pkg.license),
        string_entry(TAG_OS, &pkg.os),
        string_entry(TAG_ARCH, &pkg.arch),
        i32_array_entry(TAG_FILESIZES, &filesizes),
        u16_array_entry(TAG_FILEMODES, &filemodes),
        u16_array_entry(TAG_FILERDEVS, &filerdevs),
        i32_array_entry(TAG_FILEMTIMES, &filemtimes),
        string_array_entry(TAG_FILEDIGESTS, &filedigests),
        string_array_entry(TAG_FILELINKTOS, &filelinktos),
        i32_array_entry(TAG_FILEFLAGS, &fileflags),
        string_array_entry(TAG_FILEUSERNAME, &fileusernames),
        string_array_entry(TAG_FILEGROUPNAME, &filegroupnames),
        string_array_entry(TAG_PROVIDENAME, &[pkg.name.clone()]),
        i32_array_entry(TAG_DIRINDEXES, &dirindexes),
        string_array_entry(TAG_BASENAMES, &basenames),
        string_array_entry(TAG_DIRNAMES, &dirnames),
        string_entry(TAG_PAYLOADFORMAT, "cpio"),
        string_entry(TAG_PAYLOADCOMPRESSOR, "gzip"),
        string_entry(TAG_PAYLOADFLAGS, "9"),
        i32_array_entry(TAG_FILEDIGESTALGO, &[8]),
        string_entry(TAG_ENCODING, "utf-8"),
        string_array_entry(TAG_PAYLOADSHA256, &[digest::hex(&digest::sha256(compressed))]),
        i32_array_entry(TAG_PAYLOADSHA256ALGO, &[8]),
        string_array_entry(TAG_PAYLOADSHA256ALT, &[digest::hex(&digest::sha256(payload))]),
    ];
    build_header(MAIN_REGION, entries)
}

/// The signature header: the SHA-1 and SHA-256 over the main header alone, the
/// MD5 and size over the main header and payload together, the uncompressed
/// payload size and the reserved space, tied by the signatures region marker.
fn build_sig_header(main_header: &[u8], compressed: &[u8], payload_size: usize) -> R<Vec<u8>> {
    let mut combined = Vec::with_capacity(main_header.len() + compressed.len());
    combined.extend_from_slice(main_header);
    combined.extend_from_slice(compressed);
    let entries = vec![
        string_entry(SIG_SHA1, &digest::hex(&digest::sha1(main_header))),
        string_entry(SIG_SHA256, &digest::hex(&digest::sha256(main_header))),
        i32_array_entry(SIG_SIZE, &[(main_header.len() + compressed.len()) as i32]),
        bin_entry(SIG_MD5, digest::md5(&combined).to_vec()),
        i32_array_entry(SIG_PAYLOADSIZE, &[payload_size as i32]),
        bin_entry(SIG_RESERVEDSPACE, vec![0u8; RESERVED_SPACE]),
    ];
    build_header(SIG_REGION, entries)
}

/// Build a complete RPM package from a manifest.
pub fn build(pkg: &Package) -> R<Vec<u8>> {
    if pkg.name.is_empty() {
        return Err("The package needs a name".into());
    }
    if pkg.version.is_empty() {
        return Err("The package needs a version".into());
    }
    let payload = build_payload(pkg)?;
    let compressed = deflate::gzip(&payload);
    let main_header = build_main_header(pkg, &compressed, &payload)?;
    let sig_header = build_sig_header(&main_header, &compressed, payload.len())?;
    let lead = build_lead(pkg)?;
    let mut out = Vec::with_capacity(lead.len() + sig_header.len() + main_header.len() + compressed.len());
    out.extend_from_slice(&lead);
    out.extend_from_slice(&sig_header);
    let pad = (8 - ((LEAD_SIZE + sig_header.len()) % 8)) % 8;
    out.extend(std::iter::repeat(0u8).take(pad));
    out.extend_from_slice(&main_header);
    out.extend_from_slice(&compressed);
    Ok(out)
}

/// One index entry of a parsed header: tag, type, store offset and count.
#[derive(Debug, Clone)]
pub struct HeaderEntry {
    pub tag: u32,
    pub type_: u32,
    pub offset: u32,
    pub count: u32,
}

/// One parsed header: its index entries and its store.
#[derive(Debug)]
pub struct ParsedHeader {
    pub entries: Vec<HeaderEntry>,
    pub store: Vec<u8>,
}

impl ParsedHeader {
    /// Find one entry by tag.
    pub fn find(&self, tag: u32) -> Option<&HeaderEntry> {
        self.entries.iter().find(|entry| entry.tag == tag)
    }

    /// Read one NUL-terminated string entry.
    pub fn string(&self, tag: u32) -> R<String> {
        let entry = self.find(tag).ok_or_else(|| format!("The header carries no tag {tag}"))?;
        let end = self.store[entry.offset as usize..]
            .iter()
            .position(|byte| *byte == 0)
            .ok_or_else(|| format!("The string tag {tag} is not terminated"))?;
        String::from_utf8(self.store[entry.offset as usize..entry.offset as usize + end].to_vec())
            .map_err(|e| format!("The string tag {tag} is not text: {e}"))
    }

    /// Read one string-array entry.
    pub fn string_array(&self, tag: u32) -> R<Vec<String>> {
        let entry = self.find(tag).ok_or_else(|| format!("The header carries no tag {tag}"))?;
        let mut out = Vec::new();
        let mut cursor = entry.offset as usize;
        for _ in 0..entry.count {
            let end = self.store[cursor..]
                .iter()
                .position(|byte| *byte == 0)
                .ok_or_else(|| format!("The string array tag {tag} is truncated"))?;
            out.push(
                String::from_utf8(self.store[cursor..cursor + end].to_vec())
                    .map_err(|e| format!("The string array tag {tag} is not text: {e}"))?,
            );
            cursor += end + 1;
        }
        Ok(out)
    }

    /// Read one 32-bit integer-array entry.
    pub fn i32_array(&self, tag: u32) -> R<Vec<i32>> {
        let entry = self.find(tag).ok_or_else(|| format!("The header carries no tag {tag}"))?;
        let mut out = Vec::new();
        for index in 0..entry.count as usize {
            let at = entry.offset as usize + index * 4;
            out.push(i32::from_be_bytes(
                self.store[at..at + 4].try_into().map_err(|_| "short int array")?,
            ));
        }
        Ok(out)
    }

    /// Read one 16-bit integer-array entry as unsigned values.
    pub fn u16_array(&self, tag: u32) -> R<Vec<u32>> {
        let entry = self.find(tag).ok_or_else(|| format!("The header carries no tag {tag}"))?;
        let mut out = Vec::new();
        for index in 0..entry.count as usize {
            let at = entry.offset as usize + index * 2;
            out.push(u16::from_be_bytes(
                self.store[at..at + 2].try_into().map_err(|_| "short int array")?,
            ) as u32);
        }
        Ok(out)
    }

    /// Read one binary entry.
    pub fn bin(&self, tag: u32) -> R<Vec<u8>> {
        let entry = self.find(tag).ok_or_else(|| format!("The header carries no tag {tag}"))?;
        Ok(self.store[entry.offset as usize..entry.offset as usize + entry.count as usize].to_vec())
    }

    /// Verify the region marker ties the index to the store trailer.
    fn verify_region(&self, region_tag: u32) -> R<()> {
        let entry = self
            .find(region_tag)
            .ok_or_else(|| format!("The header carries no region tag {region_tag}"))?;
        if entry.type_ != TYPE_BIN || entry.count != 16 || entry.offset as usize + 16 != self.store.len() {
            return Err("The region entry does not point at the store trailer".into());
        }
        let trailer = &self.store[entry.offset as usize..];
        let tag = u32::from_be_bytes(trailer[0..4].try_into().unwrap());
        let type_ = u32::from_be_bytes(trailer[4..8].try_into().unwrap());
        let negative = u32::from_be_bytes(trailer[8..12].try_into().unwrap());
        let size = u32::from_be_bytes(trailer[12..16].try_into().unwrap());
        let expected = 0u32.wrapping_sub((self.entries.len() as u32).wrapping_mul(16));
        if tag != region_tag || type_ != TYPE_BIN || negative != expected || size != 16 {
            return Err("The region trailer does not match the index".into());
        }
        Ok(())
    }
}

/// Parse one header blob at an offset, returning the header and the offset of
/// the byte that follows it.
fn parse_header(data: &[u8], offset: usize) -> R<(ParsedHeader, usize)> {
    if offset + 16 > data.len() {
        return Err("The header is shorter than its magic and counts".into());
    }
    if data[offset..offset + 4] != HEADER_MAGIC {
        return Err(format!("The header at byte {offset} lacks the header magic"));
    }
    let nindex = u32::from_be_bytes(data[offset + 8..offset + 12].try_into().unwrap()) as usize;
    let hsize = u32::from_be_bytes(data[offset + 12..offset + 16].try_into().unwrap()) as usize;
    let index_start = offset + 16;
    let store_start = index_start + nindex * 16;
    let store_end = store_start + hsize;
    if store_end > data.len() {
        return Err("The header store runs past the package".into());
    }
    let mut entries = Vec::with_capacity(nindex);
    for index in 0..nindex {
        let at = index_start + index * 16;
        entries.push(HeaderEntry {
            tag: u32::from_be_bytes(data[at..at + 4].try_into().unwrap()),
            type_: u32::from_be_bytes(data[at + 4..at + 8].try_into().unwrap()),
            offset: u32::from_be_bytes(data[at + 8..at + 12].try_into().unwrap()),
            count: u32::from_be_bytes(data[at + 12..at + 16].try_into().unwrap()),
        });
    }
    Ok((
        ParsedHeader { entries, store: data[store_start..store_end].to_vec() },
        store_end,
    ))
}

/// One file read back from a package.
#[derive(Debug, Clone)]
pub struct ParsedFile {
    pub path: String,
    pub mode: u32,
    pub size: i32,
    pub digest: String,
    pub linkto: String,
}

/// One package read back: its metadata, its file list and its payload digests.
#[derive(Debug)]
pub struct ParsedRpm {
    pub name: String,
    pub version: String,
    pub release: String,
    pub summary: String,
    pub description: String,
    pub license: String,
    pub arch: String,
    pub os: String,
    pub size: i32,
    pub buildtime: i32,
    pub buildhost: String,
    pub payload_format: String,
    pub payload_compressor: String,
    pub payload_sha256: String,
    pub payload_sha256_alt: String,
    pub signature_sha256: String,
    pub files: Vec<ParsedFile>,
    pub payload: Vec<u8>,
}

/// Parse a complete RPM package: verify the lead, both headers and their
/// regions, verify the signature digests over the main header and payload, and
/// return the metadata, the reconstructed file list and the decompressed
/// payload.
pub fn parse(data: &[u8]) -> R<ParsedRpm> {
    if data.len() < LEAD_SIZE {
        return Err("The package is shorter than its lead".into());
    }
    if data[..4] != LEAD_MAGIC {
        return Err("The package does not open with the RPM lead magic".into());
    }
    let (sig, after_sig) = parse_header(data, LEAD_SIZE)?;
    sig.verify_region(SIG_REGION)?;
    let pad = (8 - (after_sig % 8)) % 8;
    let main_offset = after_sig + pad;
    let (main, after_main) = parse_header(data, main_offset)?;
    main.verify_region(MAIN_REGION)?;
    let main_header = &data[main_offset..after_main];
    let compressed = &data[after_main..];
    if compressed.len() < 2 || compressed[0] != 0x1f || compressed[1] != 0x8b {
        return Err("The payload is not gzip-compressed".into());
    }
    let payload = deflate::gunzip(compressed)?;
    let signature_sha256 = sig.string(SIG_SHA256)?;
    let expected_sha256 = digest::hex(&digest::sha256(main_header));
    if signature_sha256 != expected_sha256 {
        return Err("The signature SHA-256 does not match the main header".into());
    }
    let expected_size = (main_header.len() + compressed.len()) as i32;
    if sig.i32_array(SIG_SIZE)?[0] != expected_size {
        return Err("The signature size does not match the header and payload".into());
    }
    let mut combined = main_header.to_vec();
    combined.extend_from_slice(compressed);
    if sig.bin(SIG_MD5)? != digest::md5(&combined) {
        return Err("The signature MD5 does not match the header and payload".into());
    }
    if sig.i32_array(SIG_PAYLOADSIZE)?[0] != payload.len() as i32 {
        return Err("The signature payload size does not match the decompressed payload".into());
    }
    let payload_sha256 = main.string_array(TAG_PAYLOADSHA256)?;
    if payload_sha256[0] != digest::hex(&digest::sha256(compressed)) {
        return Err("The payload SHA-256 does not match the compressed payload".into());
    }
    let payload_sha256_alt = main.string_array(TAG_PAYLOADSHA256ALT)?;
    if payload_sha256_alt[0] != digest::hex(&digest::sha256(&payload)) {
        return Err("The payload SHA-256 does not match the decompressed payload".into());
    }
    let dirnames = main.string_array(TAG_DIRNAMES)?;
    let basenames = main.string_array(TAG_BASENAMES)?;
    let dirindexes = main.i32_array(TAG_DIRINDEXES)?;
    let filesizes = main.i32_array(TAG_FILESIZES)?;
    let filemodes = main.u16_array(TAG_FILEMODES)?;
    let filedigests = main.string_array(TAG_FILEDIGESTS)?;
    let filelinktos = main.string_array(TAG_FILELINKTOS)?;
    let count = basenames.len();
    let mut files = Vec::with_capacity(count);
    for index in 0..count {
        let dir = dirnames
            .get(dirindexes[index] as usize)
            .ok_or_else(|| format!("File {index} points at a missing directory"))?;
        files.push(ParsedFile {
            path: format!("{dir}{}", basenames[index]),
            mode: filemodes[index],
            size: filesizes[index],
            digest: filedigests[index].clone(),
            linkto: filelinktos[index].clone(),
        });
    }
    Ok(ParsedRpm {
        name: main.string(TAG_NAME)?,
        version: main.string(TAG_VERSION)?,
        release: main.string(TAG_RELEASE)?,
        summary: main.string(TAG_SUMMARY)?,
        description: main.string(TAG_DESCRIPTION)?,
        license: main.string(TAG_LICENSE)?,
        arch: main.string(TAG_ARCH)?,
        os: main.string(TAG_OS)?,
        size: main.i32_array(TAG_SIZE)?[0],
        buildtime: main.i32_array(TAG_BUILDTIME)?[0],
        buildhost: main.string(TAG_BUILDHOST)?,
        payload_format: main.string(TAG_PAYLOADFORMAT)?,
        payload_compressor: main.string(TAG_PAYLOADCOMPRESSOR)?,
        payload_sha256: payload_sha256[0].clone(),
        payload_sha256_alt: payload_sha256_alt[0].clone(),
        signature_sha256,
        files,
        payload,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Package {
        Package {
            name: "disc-library".into(),
            version: "0.4.41".into(),
            release: "1".into(),
            summary: "Optical disc library".into(),
            description: "A pure-Rust optical disc engine.".into(),
            license: "Proprietary".into(),
            arch: "x86_64".into(),
            os: "linux".into(),
            maintainer: "Shawn Fowler <sdfowler1977@gmail.com>".into(),
            files: vec![
                super::super::PackageFile {
                    path: "/usr/bin/disc-library".into(),
                    mode: 0o755,
                    content: b"#!/bin/sh\nexec disc-library \"$@\"\n".to_vec(),
                    linkto: None,
                },
                super::super::PackageFile {
                    path: "/usr/share/doc/disc-library/README".into(),
                    mode: 0o644,
                    content: b"readme body".to_vec(),
                    linkto: None,
                },
                super::super::PackageFile {
                    path: "/usr/bin/disc-node".into(),
                    mode: 0o777,
                    content: Vec::new(),
                    linkto: Some("disc-library".into()),
                },
            ],
        }
    }

    #[test]
    fn a_built_package_round_trips_through_the_reader() {
        let pkg = sample();
        let data = build(&pkg).expect("the package builds");
        let parsed = parse(&data).expect("the package parses");
        assert_eq!(parsed.name, "disc-library");
        assert_eq!(parsed.version, "0.4.41");
        assert_eq!(parsed.release, "1");
        assert_eq!(parsed.summary, "Optical disc library");
        assert_eq!(parsed.arch, "x86_64");
        assert_eq!(parsed.os, "linux");
        assert_eq!(parsed.license, "Proprietary");
        assert_eq!(parsed.payload_format, "cpio");
        assert_eq!(parsed.payload_compressor, "gzip");
        assert_eq!(parsed.files.len(), 3);
        assert_eq!(parsed.files[0].path, "/usr/bin/disc-library");
        assert_eq!(parsed.files[0].mode, MODE_FILE | 0o755);
        assert_eq!(parsed.files[1].path, "/usr/share/doc/disc-library/README");
        assert_eq!(parsed.files[2].path, "/usr/bin/disc-node");
        assert_eq!(parsed.files[2].linkto, "disc-library");
        assert_eq!(parsed.files[2].mode, MODE_SYMLINK | 0o777);
    }

    #[test]
    fn the_file_digests_cover_the_file_bytes() {
        let pkg = sample();
        let data = build(&pkg).expect("the package builds");
        let parsed = parse(&data).expect("the package parses");
        assert_eq!(
            parsed.files[0].digest,
            digest::hex(&digest::sha256(b"#!/bin/sh\nexec disc-library \"$@\"\n"))
        );
        assert_eq!(parsed.files[1].digest, digest::hex(&digest::sha256(b"readme body")));
        assert_eq!(parsed.files[2].digest, digest::hex(&digest::sha256(b"disc-library")));
    }

    #[test]
    fn the_payload_decompresses_to_the_cpio_stream() {
        let pkg = sample();
        let data = build(&pkg).expect("the package builds");
        let parsed = parse(&data).expect("the package parses");
        assert!(parsed.payload.starts_with(b"070701"));
        let trailer = parsed.payload.windows(10).rposition(|w| w == b"TRAILER!!!");
        assert!(trailer.is_some(), "the cpio stream ends with the trailer");
    }

    #[test]
    fn the_lead_carries_the_name_version_release() {
        let pkg = sample();
        let data = build(&pkg).expect("the package builds");
        assert_eq!(&data[..4], &LEAD_MAGIC);
        assert_eq!(data[4], 3);
        assert_eq!(&data[10..31], b"disc-library-0.4.41-1");
        assert_eq!(u16::from_be_bytes([data[76], data[77]]), 1);
        assert_eq!(u16::from_be_bytes([data[78], data[79]]), 5);
    }

    #[test]
    fn a_flipped_header_byte_breaks_the_signature() {
        let pkg = sample();
        let mut data = build(&pkg).expect("the package builds");
        let first = (0..data.len() - 3)
            .find(|&p| data[p..p + 4] == HEADER_MAGIC)
            .expect("the signature header magic");
        let main = (first + 4..data.len() - 3)
            .find(|&p| data[p..p + 4] == HEADER_MAGIC)
            .expect("the main header magic");
        let nindex = u32::from_be_bytes(data[main + 8..main + 12].try_into().unwrap()) as usize;
        let store = main + 16 + nindex * 16;
        data[store + 4] ^= 0x01;
        let error = parse(&data).expect_err("the flipped byte breaks a digest");
        assert!(error.contains("SHA-256"), "{error}");
    }

    #[test]
    fn a_package_without_files_still_parses() {
        let mut pkg = sample();
        pkg.files.clear();
        let data = build(&pkg).expect("the empty package builds");
        let parsed = parse(&data).expect("the empty package parses");
        assert!(parsed.files.is_empty());
        assert_eq!(parsed.size, 0);
    }
}