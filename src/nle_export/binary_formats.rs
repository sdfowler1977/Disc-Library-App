//! Binary and archive NLE project interchange writers, parsers, verifiers, and
//! importers:
//!
//! * **AAF** (`.aaf`) — Microsoft Compound File Binary (MS-CFB v3, 512-byte
//!   sectors, FAT + Mini-FAT + UTF-16LE directory tree) with the AMWA AAF root
//!   storage CLSID `{0x42464141, 0x000d, 0x4d4f, {0x06,0x0e,0x2b,0x34,0x01,0x01,0x01,0xff}}`,
//!   `Header-2`, `Content-3b03`, `CompositionMob`, per-reel `SourceMob`s with
//!   `EssenceDescriptor`s and `NetworkLocator`s, `TimelineMobSlot`s,
//!   `SourceClip`s, `Filler`s, `OperationGroup`s for speed/retime, transitions,
//!   and `EventMobSlot` `DescriptiveMarker`s.
//! * **OMF** (`.omf`) — Conforming Bento 1.0d5 binary container with 24-byte
//!   container label footer (`\xA4CM\xA5Hdr\xD7`), V2 compressed TOC stream
//!   (block-aligned stream elements, global property/type name tables, standard
//!   Bento object IDs), and OMFI 2.1 object graph (`HEAD` at object 1, `CLSD`,
//!   `DDEF`, `CMOB`, `SMOB`, `MSLT`, `TRKD`, `SEQU`, `SCLP`, `FILL`, `TRAN`,
//!   `EFFC`, `DIDD`, `FLOC`, `TCCP`, `ATTB`).
//! * **DRT** (`.drt`) — Standard PKZIP archive with IEEE 802.3 CRC-32 carrying
//!   `project.xml`, `MediaPool/Master/MpFolder.xml`, `SeqContainer/<uuid>.xml`,
//!   and `timeline.otio`.
//!
//! All identifiers are deterministically derived from content so zero machine,
//! user, or timestamp trail is written into any interchange document.

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::timeline_edl::{Rational, Timebase};

use super::text_formats::{
    canonical_sequence_json, parse_cdl_triplet, write_otio,
};
use super::{
    attribute, check_import_memory_budget, decode_file_url, escape_text, file_url,
    parse_non_negative_rational, parse_rate, parse_rational_seconds, parse_xml, picture_reference,
    rational_seconds, reel_path, tracks, ColorGrade, Cut, Doc, Mark, Retime, RetimePoint, Sequence,
    Transition,
};

type R<T> = Result<T, String>;

// ===========================================================================
// 1. MS-CFB v3 + AMWA AAF (`.aaf`)
// ===========================================================================

const CFB_MAGIC: [u8; 8] = [0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1];
const SECTOR_SIZE: usize = 512;
const MINI_SECTOR_SIZE: usize = 64;
const MINI_CUTOFF: usize = 4096;
const FREESECT: u32 = 0xFFFF_FFFF;
const ENDOFCHAIN: u32 = 0xFFFF_FFFE;
const FATSECT: u32 = 0xFFFF_FFFD;
const DIFSECT: u32 = 0xFFFF_FFFC;
const NOSTREAM: u32 = 0xFFFF_FFFF;

/// AMWA AAF Structured Storage 512-byte sector root storage CLSID:
/// `{0x42464141, 0x000d, 0x4d4f, {0x06, 0x0e, 0x2b, 0x34, 0x01, 0x01, 0x01, 0xff}}`.
const AAF_ROOT_CLSID: [u8; 16] = [
    0x41, 0x41, 0x46, 0x42, // 0x42464141 LE ("AAFB")
    0x0D, 0x00, // 0x000d LE
    0x4F, 0x4D, // 0x4d4f LE
    0x06, 0x0E, 0x2B, 0x34, 0x01, 0x01, 0x01, 0xFF,
];

/// Deterministic 32-byte SMPTE UMID (`06 0A 2B 34 ...`) derived solely from
/// label bytes (no MAC address, clock, or user metadata).
fn deterministic_umid(kind: &str, name: &str) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"disc-library:aaf:umid:");
    h.update(kind.as_bytes());
    h.update(b":");
    h.update(name.as_bytes());
    let digest = h.finalize();
    let mut umid = [0u8; 32];
    umid[0..12].copy_from_slice(&[
        0x06, 0x0A, 0x2B, 0x34, 0x01, 0x01, 0x01, 0x05, 0x01, 0x01, 0x0F, 0x20,
    ]);
    umid[12] = 0x13;
    umid[13..16].copy_from_slice(&[0x00, 0x00, 0x00]);
    umid[16..32].copy_from_slice(&digest[0..16]);
    umid
}

fn deterministic_uuid(kind: &str, name: &str) -> String {
    let mut h = Sha256::new();
    h.update(b"disc-library:uuid:");
    h.update(kind.as_bytes());
    h.update(b":");
    h.update(name.as_bytes());
    let d = h.finalize();
    format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-4{:01x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        d[0],
        d[1],
        d[2],
        d[3],
        d[4],
        d[5],
        d[6] & 0x0F,
        d[7],
        (d[8] & 0x3F) | 0x80,
        d[9],
        d[10],
        d[11],
        d[12],
        d[13],
        d[14],
        d[15]
    )
}

/// Tree node for building an MS-CFB structured storage archive.
struct CfbNode {
    name: String,
    is_storage: bool,
    clsid: [u8; 16],
    data: Vec<u8>,
    children: Vec<CfbNode>,
}

impl CfbNode {
    fn storage(name: &str, clsid: [u8; 16]) -> Self {
        Self {
            name: name.to_owned(),
            is_storage: true,
            clsid,
            data: Vec::new(),
            children: Vec::new(),
        }
    }

    fn stream(name: &str, data: Vec<u8>) -> Self {
        Self {
            name: name.to_owned(),
            is_storage: false,
            clsid: [0u8; 16],
            data,
            children: Vec::new(),
        }
    }
}

/// MS-CFB name ordering: shorter UTF-16 length first, then case-insensitive
/// uppercase UTF-16 code-unit order.
fn cfb_name_cmp(a: &str, b: &str) -> std::cmp::Ordering {
    let ua: Vec<u16> = a.to_uppercase().encode_utf16().collect();
    let ub: Vec<u16> = b.to_uppercase().encode_utf16().collect();
    ua.len().cmp(&ub.len()).then_with(|| ua.cmp(&ub))
}

struct FlatDirEntry {
    name: String,
    obj_type: u8, // 5 = root, 1 = storage, 2 = stream
    color: u8,    // 1 = black
    left: u32,
    right: u32,
    child: u32,
    clsid: [u8; 16],
    start_sector: u32,
    size: u64,
    data: Vec<u8>,
}

fn flatten_cfb(node: &CfbNode, is_root: bool, out: &mut Vec<FlatDirEntry>) -> u32 {
    let id = out.len() as u32;
    out.push(FlatDirEntry {
        name: node.name.clone(),
        obj_type: if is_root {
            5
        } else if node.is_storage {
            1
        } else {
            2
        },
        color: 1,
        left: NOSTREAM,
        right: NOSTREAM,
        child: NOSTREAM,
        clsid: node.clsid,
        start_sector: ENDOFCHAIN,
        size: if node.is_storage {
            0
        } else {
            node.data.len() as u64
        },
        data: if node.is_storage {
            Vec::new()
        } else {
            node.data.clone()
        },
    });
    if node.is_storage && !node.children.is_empty() {
        let mut child_ids: Vec<(usize, u32)> = node
            .children
            .iter()
            .enumerate()
            .map(|(idx, ch)| (idx, flatten_cfb(ch, false, out)))
            .collect();
        child_ids.sort_by(|(ia, _), (ib, _)| {
            cfb_name_cmp(&node.children[*ia].name, &node.children[*ib].name)
        });
        let ids: Vec<u32> = child_ids.into_iter().map(|(_, cid)| cid).collect();
        let root_child = build_balanced_bst(&ids, out);
        out[id as usize].child = root_child;
    }
    id
}

fn build_balanced_bst(sorted_ids: &[u32], entries: &mut [FlatDirEntry]) -> u32 {
    if sorted_ids.is_empty() {
        return NOSTREAM;
    }
    let mid = sorted_ids.len() / 2;
    let id = sorted_ids[mid];
    let left = build_balanced_bst(&sorted_ids[..mid], entries);
    let right = build_balanced_bst(&sorted_ids[mid + 1..], entries);
    entries[id as usize].left = left;
    entries[id as usize].right = right;
    entries[id as usize].color = 1;
    id
}

fn serialize_cfb(root: &CfbNode) -> R<Vec<u8>> {
    let mut entries = Vec::new();
    flatten_cfb(root, true, &mut entries);

    // Separate mini-streams (< 4096 bytes) from normal FAT streams (>= 4096 bytes).
    let mut mini_stream: Vec<u8> = Vec::new();
    let mut mini_fat: Vec<u32> = Vec::new();
    let mut sectors: Vec<[u8; SECTOR_SIZE]> = Vec::new();
    let mut fat: Vec<u32> = Vec::new();

    let alloc_chain = |bytes: &[u8],
                       sectors: &mut Vec<[u8; SECTOR_SIZE]>,
                       fat: &mut Vec<u32>|
     -> u32 {
        if bytes.is_empty() {
            return ENDOFCHAIN;
        }
        let first = sectors.len() as u32;
        let chunks = bytes.chunks(SECTOR_SIZE);
        let count = chunks.len();
        for (i, chunk) in chunks.enumerate() {
            let mut sec = [0u8; SECTOR_SIZE];
            sec[..chunk.len()].copy_from_slice(chunk);
            let sid = sectors.len() as u32;
            sectors.push(sec);
            fat.push(if i + 1 < count { sid + 1 } else { ENDOFCHAIN });
        }
        first
    };

    for entry in entries.iter_mut().skip(1) {
        if entry.obj_type != 2 || entry.data.is_empty() {
            continue;
        }
        if entry.data.len() < MINI_CUTOFF {
            let first_mini = mini_fat.len() as u32;
            let count = entry.data.len().div_ceil(MINI_SECTOR_SIZE);
            for (i, chunk) in entry.data.chunks(MINI_SECTOR_SIZE).enumerate() {
                let mut ms = [0u8; MINI_SECTOR_SIZE];
                ms[..chunk.len()].copy_from_slice(chunk);
                mini_stream.extend_from_slice(&ms);
                let mid = mini_fat.len() as u32;
                mini_fat.push(if i + 1 < count { mid + 1 } else { ENDOFCHAIN });
            }
            entry.start_sector = first_mini;
        } else {
            let data = std::mem::take(&mut entry.data);
            entry.start_sector = alloc_chain(&data, &mut sectors, &mut fat);
        }
    }

    // Store Root Entry's mini-stream in the normal FAT if non-empty.
    if !mini_stream.is_empty() {
        entries[0].start_sector = alloc_chain(&mini_stream, &mut sectors, &mut fat);
        entries[0].size = mini_stream.len() as u64;
    }

    // Store Mini-FAT sectors.
    let (first_minifat_sector, minifat_sector_count) = if !mini_fat.is_empty() {
        let mut mf_bytes = Vec::with_capacity(mini_fat.len() * 4);
        for &val in &mini_fat {
            mf_bytes.extend_from_slice(&val.to_le_bytes());
        }
        while mf_bytes.len() % SECTOR_SIZE != 0 {
            mf_bytes.extend_from_slice(&FREESECT.to_le_bytes());
        }
        let first = alloc_chain(&mf_bytes, &mut sectors, &mut fat);
        (first, (mf_bytes.len() / SECTOR_SIZE) as u32)
    } else {
        (ENDOFCHAIN, 0)
    };

    // Pack Directory entries (128 bytes each, 4 per 512-byte sector).
    let mut dir_bytes = Vec::with_capacity(entries.len() * 128);
    for entry in &entries {
        let mut rec = [0u8; 128];
        let mut utf16: Vec<u16> = entry.name.encode_utf16().collect();
        utf16.truncate(31);
        utf16.push(0);
        for (i, &code) in utf16.iter().enumerate() {
            rec[i * 2..i * 2 + 2].copy_from_slice(&code.to_le_bytes());
        }
        let name_byte_len = (utf16.len() * 2) as u16;
        rec[64..66].copy_from_slice(&name_byte_len.to_le_bytes());
        rec[66] = entry.obj_type;
        rec[67] = entry.color;
        rec[68..72].copy_from_slice(&entry.left.to_le_bytes());
        rec[72..76].copy_from_slice(&entry.right.to_le_bytes());
        rec[76..80].copy_from_slice(&entry.child.to_le_bytes());
        rec[80..96].copy_from_slice(&entry.clsid);
        rec[116..120].copy_from_slice(&entry.start_sector.to_le_bytes());
        rec[120..124].copy_from_slice(&(entry.size as u32).to_le_bytes());
        dir_bytes.extend_from_slice(&rec);
    }
    while dir_bytes.len() % SECTOR_SIZE != 0 {
        let mut empty = [0u8; 128];
        empty[68..72].copy_from_slice(&NOSTREAM.to_le_bytes());
        empty[72..76].copy_from_slice(&NOSTREAM.to_le_bytes());
        empty[76..80].copy_from_slice(&NOSTREAM.to_le_bytes());
        dir_bytes.extend_from_slice(&empty);
    }
    let first_dir_sector = alloc_chain(&dir_bytes, &mut sectors, &mut fat);

    // Compute how many FAT sectors (and optional DIFAT sectors) are needed.
    let entries_per_fat = SECTOR_SIZE / 4; // 128
    let mut num_fat = 1usize;
    let mut num_difat = 0usize;
    loop {
        let total_sectors = fat.len() + num_fat + num_difat;
        let needed_fat = total_sectors.div_ceil(entries_per_fat).max(1);
        let needed_difat = if needed_fat > 109 {
            (needed_fat - 109).div_ceil(127)
        } else {
            0
        };
        if needed_fat == num_fat && needed_difat == num_difat {
            break;
        }
        num_fat = needed_fat;
        num_difat = needed_difat;
    }

    let mut fat_sector_ids = Vec::with_capacity(num_fat);
    for _ in 0..num_fat {
        let sid = sectors.len() as u32;
        fat_sector_ids.push(sid);
        sectors.push([0u8; SECTOR_SIZE]);
        fat.push(FATSECT);
    }
    let mut difat_sector_ids = Vec::with_capacity(num_difat);
    for _ in 0..num_difat {
        let sid = sectors.len() as u32;
        difat_sector_ids.push(sid);
        sectors.push([0u8; SECTOR_SIZE]);
        fat.push(DIFSECT);
    }

    // Write FAT sectors.
    for (idx, &sid) in fat_sector_ids.iter().enumerate() {
        let mut buf = [0u8; SECTOR_SIZE];
        for slot in 0..entries_per_fat {
            let entry_idx = idx * entries_per_fat + slot;
            let val = fat.get(entry_idx).copied().unwrap_or(FREESECT);
            buf[slot * 4..slot * 4 + 4].copy_from_slice(&val.to_le_bytes());
        }
        sectors[sid as usize] = buf;
    }

    // Write DIFAT chain sectors if needed.
    for (d_idx, &dsid) in difat_sector_ids.iter().enumerate() {
        let mut buf = [0u8; SECTOR_SIZE];
        let base = 109 + d_idx * 127;
        for slot in 0..127 {
            let val = fat_sector_ids.get(base + slot).copied().unwrap_or(FREESECT);
            buf[slot * 4..slot * 4 + 4].copy_from_slice(&val.to_le_bytes());
        }
        let next = difat_sector_ids
            .get(d_idx + 1)
            .copied()
            .unwrap_or(ENDOFCHAIN);
        buf[508..512].copy_from_slice(&next.to_le_bytes());
        sectors[dsid as usize] = buf;
    }

    // Build 512-byte MS-CFB v3 header.
    let mut header = [0u8; SECTOR_SIZE];
    header[0..8].copy_from_slice(&CFB_MAGIC);
    header[24..26].copy_from_slice(&0x003Eu16.to_le_bytes());
    header[26..28].copy_from_slice(&0x0003u16.to_le_bytes());
    header[28..30].copy_from_slice(&0xFFFEu16.to_le_bytes());
    header[30..32].copy_from_slice(&0x0009u16.to_le_bytes());
    header[32..34].copy_from_slice(&0x0006u16.to_le_bytes());
    header[44..48].copy_from_slice(&(num_fat as u32).to_le_bytes());
    header[48..52].copy_from_slice(&first_dir_sector.to_le_bytes());
    header[56..60].copy_from_slice(&(MINI_CUTOFF as u32).to_le_bytes());
    header[60..64].copy_from_slice(&first_minifat_sector.to_le_bytes());
    header[64..68].copy_from_slice(&minifat_sector_count.to_le_bytes());
    let first_difat = difat_sector_ids.first().copied().unwrap_or(ENDOFCHAIN);
    header[68..72].copy_from_slice(&first_difat.to_le_bytes());
    header[72..76].copy_from_slice(&(num_difat as u32).to_le_bytes());
    for slot in 0..109 {
        let val = fat_sector_ids.get(slot).copied().unwrap_or(FREESECT);
        let pos = 76 + slot * 4;
        header[pos..pos + 4].copy_from_slice(&val.to_le_bytes());
    }

    let mut out = Vec::with_capacity((sectors.len() + 1) * SECTOR_SIZE);
    out.extend_from_slice(&header);
    for sec in &sectors {
        out.extend_from_slice(sec);
    }
    Ok(out)
}

/// Parsed MS-CFB v3 archive with full FAT, Mini-FAT, and directory tree lookup.
struct ParsedCfb {
    root_clsid: [u8; 16],
    streams: BTreeMap<String, Vec<u8>>,
}

fn parse_cfb(bytes: &[u8]) -> R<ParsedCfb> {
    if bytes.len() < SECTOR_SIZE || bytes[0..8] != CFB_MAGIC {
        return Err("file is not an MS-CFB Compound File Binary archive".to_owned());
    }
    let major = u16::from_le_bytes([bytes[26], bytes[27]]);
    let byte_order = u16::from_le_bytes([bytes[28], bytes[29]]);
    let sector_shift = u16::from_le_bytes([bytes[30], bytes[31]]);
    let mini_shift = u16::from_le_bytes([bytes[32], bytes[33]]);
    if byte_order != 0xFFFE || sector_shift != 9 || mini_shift != 6 || !matches!(major, 3 | 4) {
        return Err("unsupported MS-CFB header parameters".to_owned());
    }
    let num_fat = u32::from_le_bytes(bytes[44..48].try_into().unwrap()) as usize;
    let first_dir = u32::from_le_bytes(bytes[48..52].try_into().unwrap());
    let mini_cutoff = u32::from_le_bytes(bytes[56..60].try_into().unwrap()) as usize;
    let first_minifat = u32::from_le_bytes(bytes[60..64].try_into().unwrap());
    let first_difat = u32::from_le_bytes(bytes[68..72].try_into().unwrap());

    let total_sectors = (bytes.len() - SECTOR_SIZE) / SECTOR_SIZE;
    let sector_slice = |sid: u32| -> R<&[u8]> {
        let idx = sid as usize;
        if idx >= total_sectors {
            return Err(format!("CFB sector {sid} out of bounds"));
        }
        let off = (idx + 1) * SECTOR_SIZE;
        Ok(&bytes[off..off + SECTOR_SIZE])
    };

    // Collect FAT sector IDs from header DIFAT + extra DIFAT chain.
    let mut fat_sids = Vec::with_capacity(num_fat);
    for slot in 0..109 {
        if fat_sids.len() >= num_fat {
            break;
        }
        let off = 76 + slot * 4;
        let sid = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
        if sid < DIFSECT {
            fat_sids.push(sid);
        }
    }
    let mut dsid = first_difat;
    let mut guard = 0usize;
    while dsid < DIFSECT && fat_sids.len() < num_fat && guard < total_sectors {
        guard += 1;
        let sec = sector_slice(dsid)?;
        for slot in 0..127 {
            if fat_sids.len() >= num_fat {
                break;
            }
            let sid = u32::from_le_bytes(sec[slot * 4..slot * 4 + 4].try_into().unwrap());
            if sid < DIFSECT {
                fat_sids.push(sid);
            }
        }
        dsid = u32::from_le_bytes(sec[508..512].try_into().unwrap());
    }

    let mut fat = Vec::with_capacity(fat_sids.len() * 128);
    for sid in fat_sids {
        let sec = sector_slice(sid)?;
        for slot in 0..128 {
            fat.push(u32::from_le_bytes(
                sec[slot * 4..slot * 4 + 4].try_into().unwrap(),
            ));
        }
    }

    let read_fat_chain = |start: u32, limit: Option<usize>| -> R<Vec<u8>> {
        let mut out = Vec::new();
        let mut cur = start;
        let mut steps = 0usize;
        while cur < DIFSECT {
            steps += 1;
            if steps > total_sectors + 1 {
                return Err("cycle detected in CFB FAT chain".to_owned());
            }
            out.extend_from_slice(sector_slice(cur)?);
            if let Some(max_len) = limit {
                if out.len() >= max_len {
                    out.truncate(max_len);
                    break;
                }
            }
            cur = *fat
                .get(cur as usize)
                .ok_or("CFB FAT chain index out of bounds")?;
        }
        Ok(out)
    };

    let dir_bytes = read_fat_chain(first_dir, None)?;
    if dir_bytes.len() < 128 {
        return Err("CFB directory is empty".to_owned());
    }

    struct RawDir {
        name: String,
        obj_type: u8,
        left: u32,
        right: u32,
        child: u32,
        clsid: [u8; 16],
        start_sector: u32,
        size: usize,
    }
    let mut dirs = Vec::new();
    for rec in dir_bytes.chunks_exact(128) {
        let obj_type = rec[66];
        let name_len = (u16::from_le_bytes([rec[64], rec[65]]) as usize).min(64);
        let mut u16s = Vec::new();
        for pair in rec[..name_len].chunks_exact(2) {
            let code = u16::from_le_bytes([pair[0], pair[1]]);
            if code == 0 {
                break;
            }
            u16s.push(code);
        }
        let name = String::from_utf16_lossy(&u16s);
        let mut clsid = [0u8; 16];
        clsid.copy_from_slice(&rec[80..96]);
        dirs.push(RawDir {
            name,
            obj_type,
            left: u32::from_le_bytes(rec[68..72].try_into().unwrap()),
            right: u32::from_le_bytes(rec[72..76].try_into().unwrap()),
            child: u32::from_le_bytes(rec[76..80].try_into().unwrap()),
            clsid,
            start_sector: u32::from_le_bytes(rec[116..120].try_into().unwrap()),
            size: u32::from_le_bytes(rec[120..124].try_into().unwrap()) as usize,
        });
    }

    if dirs[0].obj_type != 5 {
        return Err("CFB entry 0 is not a Root Entry".to_owned());
    }
    let root_clsid = dirs[0].clsid;

    // Read mini-stream and mini-FAT if present.
    let mini_stream = if dirs[0].start_sector < DIFSECT && dirs[0].size > 0 {
        read_fat_chain(dirs[0].start_sector, Some(dirs[0].size))?
    } else {
        Vec::new()
    };
    let mut mini_fat = Vec::new();
    if first_minifat < DIFSECT {
        let mf_bytes = read_fat_chain(first_minifat, None)?;
        for chunk in mf_bytes.chunks_exact(4) {
            mini_fat.push(u32::from_le_bytes(chunk.try_into().unwrap()));
        }
    }

    let read_mini_chain = |start: u32, size: usize| -> R<Vec<u8>> {
        let mut out = Vec::with_capacity(size);
        let mut cur = start;
        let max_mini = mini_stream.len() / MINI_SECTOR_SIZE;
        let mut steps = 0usize;
        while cur < DIFSECT && out.len() < size {
            steps += 1;
            if steps > max_mini + 1 {
                return Err("cycle detected in CFB Mini-FAT chain".to_owned());
            }
            let off = (cur as usize) * MINI_SECTOR_SIZE;
            if off + MINI_SECTOR_SIZE > mini_stream.len() {
                return Err("CFB mini-sector out of bounds".to_owned());
            }
            out.extend_from_slice(&mini_stream[off..off + MINI_SECTOR_SIZE]);
            cur = *mini_fat
                .get(cur as usize)
                .ok_or("CFB Mini-FAT index out of bounds")?;
        }
        out.truncate(size);
        Ok(out)
    };

    // Walk directory tree from Root Entry's child.
    let mut streams = BTreeMap::new();
    fn walk_dir(
        dirs: &[RawDir],
        id: u32,
        prefix: &str,
        mini_cutoff: usize,
        read_fat: &dyn Fn(u32, Option<usize>) -> R<Vec<u8>>,
        read_mini: &dyn Fn(u32, usize) -> R<Vec<u8>>,
        streams: &mut BTreeMap<String, Vec<u8>>,
        visited: &mut Vec<bool>,
    ) -> R<()> {
        if id == NOSTREAM || (id as usize) >= dirs.len() {
            return Ok(());
        }
        if visited[id as usize] {
            return Err("cycle detected in CFB directory tree".to_owned());
        }
        visited[id as usize] = true;
        let d = &dirs[id as usize];
        walk_dir(dirs, d.left, prefix, mini_cutoff, read_fat, read_mini, streams, visited)?;
        let full = if prefix.is_empty() {
            d.name.clone()
        } else {
            format!("{prefix}/{}", d.name)
        };
        if d.obj_type == 1 {
            walk_dir(dirs, d.child, &full, mini_cutoff, read_fat, read_mini, streams, visited)?;
        } else if d.obj_type == 2 {
            let data = if d.size == 0 {
                Vec::new()
            } else if d.size < mini_cutoff {
                read_mini(d.start_sector, d.size)?
            } else {
                read_fat(d.start_sector, Some(d.size))?
            };
            streams.insert(full, data);
        }
        walk_dir(dirs, d.right, prefix, mini_cutoff, read_fat, read_mini, streams, visited)?;
        Ok(())
    }

    let mut visited = vec![false; dirs.len()];
    walk_dir(
        &dirs,
        dirs[0].child,
        "",
        mini_cutoff,
        &read_fat_chain,
        &read_mini_chain,
        &mut streams,
        &mut visited,
    )?;

    Ok(ParsedCfb {
        root_clsid,
        streams,
    })
}

/// AMWA AAF Low-Level Property Stream encoder (`0x4C` little-endian, version `0x20`).
struct AafPropertyStream {
    entries: Vec<(u16, u16, Vec<u8>)>, // (pid, stored_form, raw_bytes)
}

impl AafPropertyStream {
    fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    fn push_bytes(&mut self, pid: u16, stored_form: u16, data: Vec<u8>) {
        self.entries.push((pid, stored_form, data));
    }

    fn push_utf16(&mut self, pid: u16, text: &str) {
        let mut bytes = Vec::with_capacity((text.len() + 1) * 2);
        for code in text.encode_utf16() {
            bytes.extend_from_slice(&code.to_le_bytes());
        }
        bytes.extend_from_slice(&0u16.to_le_bytes());
        self.push_bytes(pid, 0x0082, bytes);
    }

    fn push_i64(&mut self, pid: u16, val: i64) {
        self.push_bytes(pid, 0x0082, val.to_le_bytes().to_vec());
    }

    fn push_u32(&mut self, pid: u16, val: u32) {
        self.push_bytes(pid, 0x0082, val.to_le_bytes().to_vec());
    }

    fn push_u16(&mut self, pid: u16, val: u16) {
        self.push_bytes(pid, 0x0082, val.to_le_bytes().to_vec());
    }

    fn push_u8(&mut self, pid: u16, val: u8) {
        self.push_bytes(pid, 0x0082, vec![val]);
    }

    fn push_rational(&mut self, pid: u16, rate: Rational) {
        let mut b = Vec::with_capacity(16);
        b.extend_from_slice(&rate.num().to_le_bytes());
        b.extend_from_slice(&rate.den().to_le_bytes());
        self.push_bytes(pid, 0x0082, b);
    }

    fn push_strong_ref(&mut self, pid: u16, target: &str) {
        let mut bytes = Vec::with_capacity((target.len() + 1) * 2);
        for code in target.encode_utf16() {
            bytes.extend_from_slice(&code.to_le_bytes());
        }
        bytes.extend_from_slice(&0u16.to_le_bytes());
        self.push_bytes(pid, 0x0022, bytes);
    }

    fn push_strong_ref_vector(&mut self, pid: u16, target: &str) {
        let mut bytes = Vec::with_capacity((target.len() + 1) * 2);
        for code in target.encode_utf16() {
            bytes.extend_from_slice(&code.to_le_bytes());
        }
        bytes.extend_from_slice(&0u16.to_le_bytes());
        self.push_bytes(pid, 0x0032, bytes);
    }

    fn finish(self) -> Vec<u8> {
        let mut out = Vec::new();
        out.push(0x4C); // 'L' little-endian
        out.push(0x20); // AAF property stream format marker
        out.extend_from_slice(&(self.entries.len() as u16).to_le_bytes());
        for (pid, form, data) in &self.entries {
            out.extend_from_slice(&pid.to_le_bytes());
            out.extend_from_slice(&form.to_le_bytes());
            out.extend_from_slice(&(data.len() as u16).to_le_bytes());
        }
        for (_, _, data) in self.entries {
            out.extend_from_slice(&data);
        }
        out
    }
}

fn parse_aaf_properties(bytes: &[u8]) -> R<BTreeMap<u16, Vec<u8>>> {
    if bytes.len() < 4 || bytes[0] != 0x4C || bytes[1] != 0x20 {
        return Err("invalid AAF property stream header".to_owned());
    }
    let count = u16::from_le_bytes([bytes[2], bytes[3]]) as usize;
    let header_end = 4 + count * 6;
    if header_end > bytes.len() {
        return Err("truncated AAF property directory".to_owned());
    }
    let mut specs = Vec::with_capacity(count);
    for i in 0..count {
        let off = 4 + i * 6;
        let pid = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
        let len = u16::from_le_bytes([bytes[off + 4], bytes[off + 5]]) as usize;
        specs.push((pid, len));
    }
    let mut map = BTreeMap::new();
    let mut pos = header_end;
    for (pid, len) in specs {
        if pos + len > bytes.len() {
            return Err(format!("truncated AAF property 0x{pid:04x}"));
        }
        map.insert(pid, bytes[pos..pos + len].to_vec());
        pos += len;
    }
    Ok(map)
}

fn aaf_prop_utf16(map: &BTreeMap<u16, Vec<u8>>, pid: u16) -> Option<String> {
    let bytes = map.get(&pid)?;
    let mut u16s = Vec::new();
    for pair in bytes.chunks_exact(2) {
        let code = u16::from_le_bytes([pair[0], pair[1]]);
        if code == 0 {
            break;
        }
        u16s.push(code);
    }
    Some(String::from_utf16_lossy(&u16s))
}

fn aaf_prop_i64(map: &BTreeMap<u16, Vec<u8>>, pid: u16) -> Option<i64> {
    let b = map.get(&pid)?;
    Some(i64::from_le_bytes(b.get(0..8)?.try_into().ok()?))
}

fn aaf_prop_u32(map: &BTreeMap<u16, Vec<u8>>, pid: u16) -> Option<u32> {
    let b = map.get(&pid)?;
    Some(u32::from_le_bytes(b.get(0..4)?.try_into().ok()?))
}

fn aaf_prop_u8(map: &BTreeMap<u16, Vec<u8>>, pid: u16) -> Option<u8> {
    map.get(&pid)?.first().copied()
}

fn aaf_prop_rational(map: &BTreeMap<u16, Vec<u8>>, pid: u16) -> Option<Rational> {
    let b = map.get(&pid)?;
    let num = i64::from_le_bytes(b.get(0..8)?.try_into().ok()?);
    let den = i64::from_le_bytes(b.get(8..16)?.try_into().ok()?);
    Rational::checked_new(num, den)
}

fn aaf_vector_index(count: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + (count as usize) * 4);
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes()); // next free key
    out.extend_from_slice(&0u32.to_le_bytes()); // first free key
    for i in 0..count {
        out.extend_from_slice(&i.to_le_bytes());
    }
    out
}

/// Writes the sequence as a genuine MS-CFB v3 AMWA AAF binary container.
pub(crate) fn write_aaf(sequence: &Sequence) -> R<Vec<u8>> {
    let mut root = CfbNode::storage("Root Entry", AAF_ROOT_CLSID);

    // 1. MetaDictionary storage
    let mut meta = CfbNode::storage("MetaDictionary", [0u8; 16]);
    let mut mp = AafPropertyStream::new();
    mp.push_utf16(0x0001, "AMWA-AAF-1.1");
    meta.children
        .push(CfbNode::stream("properties", mp.finish()));
    root.children.push(meta);

    // 2. Header-2 storage
    let mut header = CfbNode::storage("Header-2", [0u8; 16]);
    let mut hp = AafPropertyStream::new();
    hp.push_u16(0x3B01, 0x4949); // ByteOrder: Intel LE
    hp.push_u16(0x3B05, 0x0101); // Version: 1.1
    hp.push_u32(0x3B07, 1); // ObjectModelVersion: 1
    hp.push_strong_ref(0x3B03, "Content-3b03");
    header
        .children
        .push(CfbNode::stream("properties", hp.finish()));

    // 3. Content-3b03 storage
    let mut content = CfbNode::storage("Content-3b03", [0u8; 16]);
    let mut cp = AafPropertyStream::new();
    cp.push_strong_ref_vector(0x1901, "Mobs-1901");
    content
        .children
        .push(CfbNode::stream("properties", cp.finish()));

    let total_mobs = 1 + sequence.reels.len() as u32;
    content
        .children
        .push(CfbNode::stream("Mobs-1901 index", aaf_vector_index(total_mobs)));

    // 3a. Mobs-1901{0}: CompositionMob (the sequence)
    let mut comp = CfbNode::storage("Mobs-1901{0}", [0u8; 16]);
    let mut comp_p = AafPropertyStream::new();
    comp_p.push_utf16(0x0002, "CompositionMob");
    comp_p.push_bytes(0x4401, 0x0082, deterministic_umid("comp", &sequence.title).to_vec());
    comp_p.push_utf16(0x4402, &sequence.title);
    comp_p.push_rational(0x4B01, sequence.timebase.fps());
    comp_p.push_u8(0x1503, u8::from(sequence.drop_frame));
    comp_p.push_i64(0x1501, sequence.start);
    comp_p.push_i64(0x0202, sequence.end - sequence.start);
    comp_p.push_strong_ref_vector(0x4403, "Slots-4403");
    comp.children
        .push(CfbNode::stream("properties", comp_p.finish()));

    // Build TimelineMobSlots (Timecode slot + Video tracks + Audio tracks + EventMobSlot for markers/transitions)
    let mut slot_nodes: Vec<CfbNode> = Vec::new();
    let mut next_slot_id: u32 = 1;

    // Slot 0: Timecode TimelineMobSlot
    {
        let mut tc_slot = CfbNode::storage(&format!("Slots-4403{{{}}}", slot_nodes.len()), [0u8; 16]);
        let mut sp = AafPropertyStream::new();
        sp.push_utf16(0x0002, "TimelineMobSlot");
        sp.push_u32(0x4801, next_slot_id);
        next_slot_id += 1;
        sp.push_utf16(0x4802, "TC1");
        sp.push_utf16(0x0201, "Timecode");
        sp.push_rational(0x4B01, sequence.timebase.fps());
        sp.push_i64(0x4B02, 0); // Origin
        sp.push_i64(0x1501, sequence.start);
        sp.push_u8(0x1503, u8::from(sequence.drop_frame));
        sp.push_i64(0x0202, sequence.end - sequence.start);
        tc_slot
            .children
            .push(CfbNode::stream("properties", sp.finish()));
        slot_nodes.push(tc_slot);
    }

    // Video TimelineMobSlots
    for vt in tracks(&sequence.cuts, true) {
        let mut v_slot = CfbNode::storage(&format!("Slots-4403{{{}}}", slot_nodes.len()), [0u8; 16]);
        let mut sp = AafPropertyStream::new();
        sp.push_utf16(0x0002, "TimelineMobSlot");
        sp.push_u32(0x4801, next_slot_id);
        next_slot_id += 1;
        sp.push_utf16(0x4802, &format!("V{vt}"));
        sp.push_utf16(0x0201, "Picture");
        sp.push_u32(0x4804, vt); // PhysicalTrackNumber
        sp.push_rational(0x4B01, sequence.timebase.fps());
        sp.push_i64(0x4B02, 0);
        sp.push_strong_ref(0x4803, "Segment-4803");
        v_slot
            .children
            .push(CfbNode::stream("properties", sp.finish()));

        let mut track_cuts: Vec<&Cut> = sequence
            .cuts
            .iter()
            .filter(|c| c.video_track == Some(vt))
            .collect();
        track_cuts.sort_by_key(|c| c.record_in);
        let track_trs: Vec<&Transition> = sequence
            .transitions
            .iter()
            .filter(|t| t.track_kind == "video" && t.track == vt)
            .collect();
        v_slot
            .children
            .push(build_aaf_sequence_segment(sequence, &track_cuts, &track_trs, false));
        slot_nodes.push(v_slot);
    }

    // Audio TimelineMobSlots
    for at in tracks(&sequence.cuts, false) {
        let mut a_slot = CfbNode::storage(&format!("Slots-4403{{{}}}", slot_nodes.len()), [0u8; 16]);
        let mut sp = AafPropertyStream::new();
        sp.push_utf16(0x0002, "TimelineMobSlot");
        sp.push_u32(0x4801, next_slot_id);
        next_slot_id += 1;
        sp.push_utf16(0x4802, &format!("A{at}"));
        sp.push_utf16(0x0201, "Sound");
        sp.push_u32(0x4804, at);
        sp.push_rational(0x4B01, sequence.timebase.fps());
        sp.push_i64(0x4B02, 0);
        sp.push_strong_ref(0x4803, "Segment-4803");
        a_slot
            .children
            .push(CfbNode::stream("properties", sp.finish()));

        let mut track_cuts: Vec<&Cut> = sequence
            .cuts
            .iter()
            .filter(|c| c.audio_track == Some(at))
            .collect();
        track_cuts.sort_by_key(|c| c.record_in);
        let track_trs: Vec<&Transition> = sequence
            .transitions
            .iter()
            .filter(|t| t.track_kind == "audio" && t.track == at)
            .collect();
        a_slot
            .children
            .push(build_aaf_sequence_segment(sequence, &track_cuts, &track_trs, true));
        slot_nodes.push(a_slot);
    }

    // EventMobSlot for DescriptiveMarkers
    if !sequence.marks.is_empty() {
        let mut m_slot = CfbNode::storage(&format!("Slots-4403{{{}}}", slot_nodes.len()), [0u8; 16]);
        let mut sp = AafPropertyStream::new();
        sp.push_utf16(0x0002, "EventMobSlot");
        sp.push_u32(0x4801, next_slot_id);
        sp.push_utf16(0x4802, "Markers");
        sp.push_utf16(0x0201, "DescriptiveMetadata");
        sp.push_rational(0x4B01, sequence.timebase.fps());
        sp.push_strong_ref_vector(0x1001, "Markers-1001");
        m_slot
            .children
            .push(CfbNode::stream("properties", sp.finish()));
        m_slot.children.push(CfbNode::stream(
            "Markers-1001 index",
            aaf_vector_index(sequence.marks.len() as u32),
        ));
        for (i, mark) in sequence.marks.iter().enumerate() {
            let mut mn = CfbNode::storage(&format!("Markers-1001{{{i}}}"), [0u8; 16]);
            let mut mp = AafPropertyStream::new();
            mp.push_utf16(0x0002, "DescriptiveMarker");
            mp.push_utf16(0x4402, &mark.name);
            mp.push_u8(0x6101, u8::from(mark.chapter));
            mp.push_i64(0x0601, mark.record_in - sequence.start);
            mp.push_i64(0x0202, mark.record_out - mark.record_in);
            if let Some(note) = &mark.comment {
                mp.push_utf16(0x0602, note);
            }
            mn.children
                .push(CfbNode::stream("properties", mp.finish()));
            m_slot.children.push(mn);
        }
        slot_nodes.push(m_slot);
    }

    comp.children.push(CfbNode::stream(
        "Slots-4403 index",
        aaf_vector_index(slot_nodes.len() as u32),
    ));
    for sn in slot_nodes {
        comp.children.push(sn);
    }
    content.children.push(comp);

    // 3b. Mobs-1901{1..=N}: SourceMobs (one per reel)
    for (idx, (name, reel)) in sequence.reels.iter().enumerate() {
        let mut smob = CfbNode::storage(&format!("Mobs-1901{{{}}}", idx + 1), [0u8; 16]);
        let mut sp = AafPropertyStream::new();
        sp.push_utf16(0x0002, "SourceMob");
        sp.push_bytes(0x4401, 0x0082, deterministic_umid("source", name).to_vec());
        sp.push_utf16(0x4402, name);
        sp.push_strong_ref(0x4701, "EssenceDescription-4701");
        smob.children
            .push(CfbNode::stream("properties", sp.finish()));

        let mut desc = CfbNode::storage("EssenceDescription-4701", [0u8; 16]);
        let mut dp = AafPropertyStream::new();
        dp.push_utf16(
            0x0002,
            if reel.width > 0 {
                "CDCIEssenceDescriptor"
            } else {
                "PCMDescriptor"
            },
        );
        dp.push_u32(0x3203, reel.width);
        dp.push_u32(0x3202, reel.height);
        dp.push_rational(0x3001, reel.frame_rate);
        dp.push_rational(0x3003, reel.source_timebase.fps());
        dp.push_u8(0x1503, u8::from(reel.source_drop_frame));
        dp.push_i64(0x1501, reel.start_timecode);
        dp.push_rational(0x3002, reel.duration);
        dp.push_u8(0x4002, u8::from(reel.is_linked()));
        dp.push_utf16(0x4003, &reel.container);
        if let Some(p) = &reel.path {
            let abs = std::path::absolute(p).unwrap_or_else(|_| p.clone());
            dp.push_utf16(0x4001, &file_url(&abs));
        } else {
            dp.push_utf16(0x4001, &file_url(&reel_path(reel)));
        }
        // Encode audio tracks list compactly as structured JSON UTF-16 in AudioTracks PID 0x3D10.
        let audio_json: Vec<Value> = reel
            .audio
            .iter()
            .map(|a| {
                json!({
                    "channels": a.channels,
                    "sample_rate": a.sample_rate,
                    "bit_depth": a.bit_depth,
                })
            })
            .collect();
        dp.push_utf16(0x3D10, &Value::Array(audio_json).to_string());
        desc.children
            .push(CfbNode::stream("properties", dp.finish()));
        smob.children.push(desc);
        content.children.push(smob);
    }

    header.children.push(content);
    root.children.push(header);

    serialize_cfb(&root)
}

fn build_aaf_sequence_segment(
    sequence: &Sequence,
    cuts: &[&Cut],
    transitions: &[&Transition],
    is_audio: bool,
) -> CfbNode {
    let mut seg = CfbNode::storage("Segment-4803", [0u8; 16]);
    let mut sp = AafPropertyStream::new();
    sp.push_utf16(0x0002, "Sequence");
    sp.push_i64(0x0202, sequence.end - sequence.start);
    sp.push_strong_ref_vector(0x1001, "Components-1001");
    seg.children
        .push(CfbNode::stream("properties", sp.finish()));

    let mut comps: Vec<CfbNode> = Vec::new();
    let mut cursor = sequence.start;
    for cut in cuts {
        if cut.record_in > cursor {
            let mut filler = CfbNode::storage(
                &format!("Components-1001{{{}}}", comps.len()),
                [0u8; 16],
            );
            let mut fp = AafPropertyStream::new();
            fp.push_utf16(0x0002, "Filler");
            fp.push_i64(0x0202, cut.record_in - cursor);
            filler
                .children
                .push(CfbNode::stream("properties", fp.finish()));
            comps.push(filler);
        }
        let mut comp = CfbNode::storage(
            &format!("Components-1001{{{}}}", comps.len()),
            [0u8; 16],
        );
        let mut cp = AafPropertyStream::new();
        cp.push_utf16(
            0x0002,
            if cut.retime.is_some() {
                "OperationGroup"
            } else {
                "SourceClip"
            },
        );
        cp.push_utf16(0x4402, &cut.name);
        cp.push_utf16(0x1103, &cut.reel);
        cp.push_bytes(
            0x1101,
            0x0082,
            deterministic_umid("source", &cut.reel).to_vec(),
        );
        cp.push_i64(0x1201, cut.source_in);
        cp.push_i64(0x1202, cut.source_out);
        cp.push_rational(0x1203, cut.source_in_time);
        cp.push_rational(0x1204, cut.source_out_time);
        cp.push_i64(0x0202, cut.record_frames());
        cp.push_i64(0x0203, cut.record_in - sequence.start);
        cp.push_utf16(0x1205, &cut.conform);
        if is_audio {
            let ch_str = sequence
                .channel_numbers(cut)
                .iter()
                .map(|c| c.to_string())
                .collect::<Vec<_>>()
                .join(",");
            cp.push_utf16(0x1206, &ch_str);
        }
        if let Some(retime) = &cut.retime {
            let pts: Vec<Value> = retime
                .points
                .iter()
                .map(|p| {
                    json!({
                        "record_offset": rational_seconds(p.record_offset),
                        "source_time": rational_seconds(p.source_time),
                        "interp": p.interp,
                    })
                })
                .collect();
            let obj = json!({
                "constant_speed": retime.constant_speed.map(|s| format!("{s}")),
                "frame_sampling": retime.frame_sampling,
                "preserves_pitch": retime.preserves_pitch,
                "points": pts,
            });
            cp.push_utf16(0x1207, &obj.to_string());
        }
        if let Some(cdl) = &cut.cdl {
            let obj = json!({
                "slope": cdl.slope,
                "offset": cdl.offset,
                "power": cdl.power,
                "saturation": cdl.saturation,
                "description": cdl.description,
            });
            cp.push_utf16(0x1208, &obj.to_string());
        }
        if let Some(note) = &cut.comment {
            cp.push_utf16(0x1209, note);
        }
        comp.children
            .push(CfbNode::stream("properties", cp.finish()));
        comps.push(comp);
        cursor = cut.record_out;
    }
    if cursor < sequence.end {
        let mut filler = CfbNode::storage(
            &format!("Components-1001{{{}}}", comps.len()),
            [0u8; 16],
        );
        let mut fp = AafPropertyStream::new();
        fp.push_utf16(0x0002, "Filler");
        fp.push_i64(0x0202, sequence.end - cursor);
        filler
            .children
            .push(CfbNode::stream("properties", fp.finish()));
        comps.push(filler);
    }
    for tr in transitions {
        let mut tn = CfbNode::storage(
            &format!("Components-1001{{{}}}", comps.len()),
            [0u8; 16],
        );
        let mut tp = AafPropertyStream::new();
        tp.push_utf16(0x0002, "Transition");
        tp.push_utf16(0x4402, &tr.kind);
        tp.push_i64(0x0203, tr.record_in - sequence.start);
        tp.push_i64(0x0202, tr.duration);
        tp.push_utf16(0x120A, &tr.alignment);
        tn.children
            .push(CfbNode::stream("properties", tp.finish()));
        comps.push(tn);
    }

    seg.children.push(CfbNode::stream(
        "Components-1001 index",
        aaf_vector_index(comps.len() as u32),
    ));
    for c in comps {
        seg.children.push(c);
    }
    seg
}

/// Decoded AAF composition model shared by `verify_aaf` and `import_aaf`.
struct ParsedAaf {
    title: String,
    fps: Rational,
    drop_frame: bool,
    start: i64,
    duration: i64,
    reels: BTreeMap<String, ParsedReelRecord>,
    clips: Vec<ParsedClipRecord>,
    transitions: Vec<Transition>,
    marks: Vec<Mark>,
}

#[derive(Clone, Debug)]
pub(crate) struct ParsedReelRecord {
    pub path: Option<String>,
    pub linked: bool,
    pub width: u32,
    pub height: u32,
    pub frame_rate: Rational,
    pub source_timebase_fps: Rational,
    pub source_drop_frame: bool,
    pub start_timecode: i64,
    pub duration: Rational,
    pub audio: Vec<super::AudioTrack>,
}

#[derive(Clone, Debug)]
pub(crate) struct ParsedClipRecord {
    pub name: String,
    pub reel: String,
    pub video_track: Option<u32>,
    pub audio_track: Option<u32>,
    pub channels: Vec<u32>,
    pub source_in: i64,
    pub source_out: i64,
    pub source_in_time: Rational,
    pub source_out_time: Rational,
    pub record_in: i64,
    pub record_out: i64,
    pub retime: Option<Retime>,
    pub conform: String,
    pub cdl: Option<ColorGrade>,
    pub comment: Option<String>,
}

fn parse_aaf(bytes: &[u8]) -> R<ParsedAaf> {
    let cfb = parse_cfb(bytes)?;
    if cfb.root_clsid != AAF_ROOT_CLSID {
        return Err("MS-CFB Root Entry does not carry the AMWA AAF CLSID".to_owned());
    }
    let header_props = parse_aaf_properties(
        cfb.streams
            .get("Header-2/properties")
            .ok_or("AAF archive missing Header-2/properties")?,
    )?;
    if header_props.get(&0x3B01).map(|v| v.as_slice()) != Some(&0x4949u16.to_le_bytes()) {
        return Err("AAF Header ByteOrder is invalid".to_owned());
    }

    let mobs_index = cfb
        .streams
        .get("Header-2/Content-3b03/Mobs-1901 index")
        .ok_or("AAF ContentStorage missing Mobs-1901 index")?;
    if mobs_index.len() < 4 {
        return Err("AAF Mobs-1901 index truncated".to_owned());
    }
    let mob_count = u32::from_le_bytes(mobs_index[0..4].try_into().unwrap()) as usize;
    if mob_count < 1 {
        return Err("AAF ContentStorage contains no mobs".to_owned());
    }

    // Parse CompositionMob (Mob 0)
    let comp_props = parse_aaf_properties(
        cfb.streams
            .get("Header-2/Content-3b03/Mobs-1901{0}/properties")
            .ok_or("AAF missing CompositionMob properties")?,
    )?;
    if aaf_prop_utf16(&comp_props, 0x0002).as_deref() != Some("CompositionMob") {
        return Err("AAF Mob 0 is not a CompositionMob".to_owned());
    }
    let title = aaf_prop_utf16(&comp_props, 0x4402).ok_or("AAF CompositionMob missing Name")?;
    let fps = aaf_prop_rational(&comp_props, 0x4B01).ok_or("AAF CompositionMob missing EditRate")?;
    let drop_frame = aaf_prop_u8(&comp_props, 0x1503).unwrap_or(0) != 0;
    let start = aaf_prop_i64(&comp_props, 0x1501).unwrap_or(0);
    let duration = aaf_prop_i64(&comp_props, 0x0202).ok_or("AAF CompositionMob missing Length")?;

    // Parse SourceMobs (Mobs 1..mob_count)
    let mut reels = BTreeMap::new();
    for i in 1..mob_count {
        let base = format!("Header-2/Content-3b03/Mobs-1901{{{i}}}");
        let sp = parse_aaf_properties(
            cfb.streams
                .get(&format!("{base}/properties"))
                .ok_or_else(|| format!("AAF missing {base}/properties"))?,
        )?;
        let name = aaf_prop_utf16(&sp, 0x4402).ok_or("AAF SourceMob missing Name")?;
        let dp = parse_aaf_properties(
            cfb.streams
                .get(&format!("{base}/EssenceDescription-4701/properties"))
                .ok_or_else(|| format!("AAF SourceMob {name:?} missing EssenceDescription"))?,
        )?;
        let width = aaf_prop_u32(&dp, 0x3203).unwrap_or(0);
        let height = aaf_prop_u32(&dp, 0x3202).unwrap_or(0);
        let frame_rate =
            aaf_prop_rational(&dp, 0x3001).ok_or("AAF EssenceDescriptor missing SampleRate")?;
        let source_tb = aaf_prop_rational(&dp, 0x3003).unwrap_or(frame_rate);
        let source_df = aaf_prop_u8(&dp, 0x1503).unwrap_or(0) != 0;
        let start_tc = aaf_prop_i64(&dp, 0x1501).unwrap_or(0);
        let dur = aaf_prop_rational(&dp, 0x3002).ok_or("AAF EssenceDescriptor missing Duration")?;
        let linked = aaf_prop_u8(&dp, 0x4002).unwrap_or(0) != 0;
        let _container = aaf_prop_utf16(&dp, 0x4003).unwrap_or_else(|| "offline".to_owned());
        let url = aaf_prop_utf16(&dp, 0x4001).unwrap_or_default();
        let decoded_path = if linked && !url.is_empty() {
            Some(decode_file_url(&url)?)
        } else {
            None
        };
        let mut audio = Vec::new();
        if let Some(aj) = aaf_prop_utf16(&dp, 0x3D10) {
            if let Ok(Value::Array(items)) = serde_json::from_str::<Value>(&aj) {
                for item in items {
                    if let (Some(ch), Some(sr)) = (
                        item["channels"].as_u64(),
                        item["sample_rate"].as_u64(),
                    ) {
                        audio.push(super::AudioTrack {
                            channels: ch as u32,
                            sample_rate: sr as u32,
                            bit_depth: item["bit_depth"].as_u64().map(|b| b as u32),
                        });
                    }
                }
            }
        }
        reels.insert(
            name,
            ParsedReelRecord {
                path: decoded_path,
                linked,
                width,
                height,
                frame_rate,
                source_timebase_fps: source_tb,
                source_drop_frame: source_df,
                start_timecode: start_tc,
                duration: dur,
                audio,
            },
        );
    }

    // Parse CompositionMob slots
    let slots_index = cfb
        .streams
        .get("Header-2/Content-3b03/Mobs-1901{0}/Slots-4403 index")
        .ok_or("AAF CompositionMob missing Slots-4403 index")?;
    let slot_count = u32::from_le_bytes(slots_index[0..4].try_into().unwrap()) as usize;

    let mut raw_clips: Vec<ParsedClipRecord> = Vec::new();
    let mut transitions: Vec<Transition> = Vec::new();
    let mut marks: Vec<Mark> = Vec::new();

    for s in 0..slot_count {
        let sbase = format!("Header-2/Content-3b03/Mobs-1901{{0}}/Slots-4403{{{s}}}");
        let sp = parse_aaf_properties(
            cfb.streams
                .get(&format!("{sbase}/properties"))
                .ok_or_else(|| format!("AAF missing {sbase}/properties"))?,
        )?;
        let data_def = aaf_prop_utf16(&sp, 0x0201).unwrap_or_default();
        if data_def == "Timecode" {
            continue;
        }
        if data_def == "DescriptiveMetadata" {
            if let Some(m_idx) = cfb.streams.get(&format!("{sbase}/Markers-1001 index")) {
                let mc = u32::from_le_bytes(m_idx[0..4].try_into().unwrap()) as usize;
                for m in 0..mc {
                    let mp = parse_aaf_properties(
                        cfb.streams
                            .get(&format!("{sbase}/Markers-1001{{{m}}}/properties"))
                            .ok_or("AAF missing marker properties")?,
                    )?;
                    let mname = aaf_prop_utf16(&mp, 0x4402).ok_or("AAF marker missing name")?;
                    let chapter = aaf_prop_u8(&mp, 0x6101).unwrap_or(0) != 0;
                    let pos = aaf_prop_i64(&mp, 0x0601).unwrap_or(0);
                    let len = aaf_prop_i64(&mp, 0x0202).unwrap_or(1);
                    let comment = aaf_prop_utf16(&mp, 0x0602);
                    marks.push(Mark {
                        name: mname,
                        chapter,
                        record_in: start + pos,
                        record_out: start + pos + len,
                        comment,
                    });
                }
            }
            continue;
        }
        let is_video = data_def == "Picture";
        let track_num = aaf_prop_u32(&sp, 0x4804).unwrap_or(1);
        let cidx = cfb
            .streams
            .get(&format!("{sbase}/Segment-4803/Components-1001 index"))
            .ok_or("AAF track missing Components-1001 index")?;
        let comp_count = u32::from_le_bytes(cidx[0..4].try_into().unwrap()) as usize;
        for c in 0..comp_count {
            let cp = parse_aaf_properties(
                cfb.streams
                    .get(&format!(
                        "{sbase}/Segment-4803/Components-1001{{{c}}}/properties"
                    ))
                    .ok_or("AAF missing component properties")?,
            )?;
            let kind = aaf_prop_utf16(&cp, 0x0002).unwrap_or_default();
            if kind == "Filler" {
                continue;
            }
            if kind == "Transition" {
                transitions.push(Transition {
                    kind: aaf_prop_utf16(&cp, 0x4402).unwrap_or_else(|| "cross_dissolve".to_owned()),
                    track_kind: if is_video { "video" } else { "audio" }.to_owned(),
                    track: track_num,
                    record_in: start + aaf_prop_i64(&cp, 0x0203).unwrap_or(0),
                    duration: aaf_prop_i64(&cp, 0x0202).unwrap_or(1),
                    alignment: aaf_prop_utf16(&cp, 0x120A).unwrap_or_else(|| "center".to_owned()),
                });
                continue;
            }
            let cname = aaf_prop_utf16(&cp, 0x4402).ok_or("AAF SourceClip missing Name")?;
            let reel = aaf_prop_utf16(&cp, 0x1103).ok_or("AAF SourceClip missing Reel")?;
            let source_in = aaf_prop_i64(&cp, 0x1201).unwrap_or(0);
            let source_out = aaf_prop_i64(&cp, 0x1202).unwrap_or(0);
            let source_in_time =
                aaf_prop_rational(&cp, 0x1203).ok_or("AAF SourceClip missing source_in_time")?;
            let source_out_time =
                aaf_prop_rational(&cp, 0x1204).ok_or("AAF SourceClip missing source_out_time")?;
            let rec_len = aaf_prop_i64(&cp, 0x0202).ok_or("AAF SourceClip missing Length")?;
            let rec_off = aaf_prop_i64(&cp, 0x0203).unwrap_or(0);
            let conform = aaf_prop_utf16(&cp, 0x1205).unwrap_or_else(|| "real_time".to_owned());
            let channels: Vec<u32> = aaf_prop_utf16(&cp, 0x1206)
                .map(|s| {
                    s.split(',')
                        .filter_map(|p| p.trim().parse::<u32>().ok())
                        .collect()
                })
                .unwrap_or_default();
            let retime = aaf_prop_utf16(&cp, 0x1207).and_then(|j| parse_retime_json(&j).ok());
            let cdl = aaf_prop_utf16(&cp, 0x1208).and_then(|j| parse_cdl_json(&j).ok());
            let comment = aaf_prop_utf16(&cp, 0x1209);
            raw_clips.push(ParsedClipRecord {
                name: cname,
                reel,
                video_track: if is_video { Some(track_num) } else { None },
                audio_track: if is_video { None } else { Some(track_num) },
                channels,
                source_in,
                source_out,
                source_in_time,
                source_out_time,
                record_in: start + rec_off,
                record_out: start + rec_off + rec_len,
                retime,
                conform,
                cdl,
                comment,
            });
        }
    }

    let clips = merge_paired_av_clips(raw_clips);
    Ok(ParsedAaf {
        title,
        fps,
        drop_frame,
        start,
        duration,
        reels,
        clips,
        transitions,
        marks,
    })
}

pub(crate) fn merge_paired_av_clips(raw: Vec<ParsedClipRecord>) -> Vec<ParsedClipRecord> {
    let mut out: Vec<ParsedClipRecord> = Vec::new();
    for clip in raw {
        if let Some(existing) = out.iter_mut().find(|e| {
            e.name == clip.name
                && e.reel == clip.reel
                && e.record_in == clip.record_in
                && e.record_out == clip.record_out
                && e.source_in_time == clip.source_in_time
                && e.source_out_time == clip.source_out_time
                && ((e.video_track.is_some() && e.audio_track.is_none() && clip.video_track.is_none() && clip.audio_track.is_some())
                    || (e.audio_track.is_some() && e.video_track.is_none() && clip.audio_track.is_none() && clip.video_track.is_some()))
        }) {
            if existing.video_track.is_none() {
                existing.video_track = clip.video_track;
            }
            if existing.audio_track.is_none() {
                existing.audio_track = clip.audio_track;
                existing.channels = clip.channels;
            }
        } else {
            out.push(clip);
        }
    }
    out
}

fn parse_retime_json(text: &str) -> R<Retime> {
    let v: Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
    let constant_speed = match v["constant_speed"].as_str() {
        Some(s) => Some(parse_rate(s)?),
        None => None,
    };
    let frame_sampling = v["frame_sampling"]
        .as_str()
        .unwrap_or("floor")
        .to_owned();
    let preserves_pitch = v["preserves_pitch"].as_bool().unwrap_or(true);
    let mut points = Vec::new();
    for pt in v["points"].as_array().into_iter().flatten() {
        let record_offset = parse_rational_seconds(
            pt["record_offset"]
                .as_str()
                .ok_or("missing retime record_offset")?,
        )?;
        let source_time = parse_rational_seconds(
            pt["source_time"]
                .as_str()
                .ok_or("missing retime source_time")?,
        )?;
        let interp = pt["interp"].as_str().unwrap_or("linear").to_owned();
        points.push(RetimePoint {
            record_offset,
            source_time,
            interp,
        });
    }
    Ok(Retime {
        constant_speed,
        frame_sampling,
        preserves_pitch,
        points,
    })
}

fn parse_cdl_json(text: &str) -> R<ColorGrade> {
    let v: Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
    let arr = |k: &str, d: [f64; 3]| -> [f64; 3] {
        v[k].as_array()
            .filter(|a| a.len() == 3)
            .map(|a| {
                [
                    a[0].as_f64().unwrap_or(d[0]),
                    a[1].as_f64().unwrap_or(d[1]),
                    a[2].as_f64().unwrap_or(d[2]),
                ]
            })
            .unwrap_or(d)
    };
    Ok(ColorGrade {
        slope: arr("slope", [1.0, 1.0, 1.0]),
        offset: arr("offset", [0.0, 0.0, 0.0]),
        power: arr("power", [1.0, 1.0, 1.0]),
        saturation: v["saturation"].as_f64().unwrap_or(1.0),
        description: v["description"].as_str().map(str::to_owned),
    })
}

pub(crate) fn verify_parsed_against_sequence(
    label: &str,
    sequence: &Sequence,
    title: &str,
    fps: Rational,
    drop_frame: bool,
    start: i64,
    duration: i64,
    reels: &BTreeMap<String, ParsedReelRecord>,
    clips: &[ParsedClipRecord],
    transitions: &[Transition],
    marks: &[Mark],
) -> R<()> {
    if title != sequence.title {
        return Err(format!("{label} title {title:?} != {:?}", sequence.title));
    }
    if fps != sequence.timebase.fps() || drop_frame != sequence.drop_frame {
        return Err(format!("{label} sequence timebase or drop_frame mismatch"));
    }
    if start != sequence.start || duration != sequence.end - sequence.start {
        return Err(format!("{label} sequence start/duration mismatch"));
    }
    if reels.len() != sequence.reels.len() {
        return Err(format!(
            "{label} reel count {} != {}",
            reels.len(),
            sequence.reels.len()
        ));
    }
    for (name, reel) in &sequence.reels {
        let got = reels
            .get(name)
            .ok_or_else(|| format!("{label} missing reel {name:?}"))?;
        if got.width != reel.width
            || got.height != reel.height
            || got.frame_rate != reel.frame_rate
            || got.source_timebase_fps != reel.source_timebase.fps()
            || got.source_drop_frame != reel.source_drop_frame
            || got.duration != reel.duration
            || got.linked != reel.is_linked()
        {
            return Err(format!("{label} reel {name:?} metadata mismatch"));
        }
        if let Some(want_path) = &reel.path {
            let abs = std::path::absolute(want_path).unwrap_or_else(|_| want_path.clone());
            let got_path = got
                .path
                .as_deref()
                .ok_or_else(|| format!("{label} linked reel {name:?} lost its path"))?;
            if Path::new(got_path) != abs.as_path() {
                return Err(format!("{label} linked reel {name:?} path mismatch"));
            }
        }
    }
    if clips.len() != sequence.cuts.len() {
        return Err(format!(
            "{label} clip count {} != {}",
            clips.len(),
            sequence.cuts.len()
        ));
    }
    let mut matched = vec![false; clips.len()];
    for cut in &sequence.cuts {
        let want_channels = sequence.channel_numbers(cut);
        let pos = clips
            .iter()
            .enumerate()
            .position(|(i, c)| {
                !matched[i]
                    && c.name == cut.name
                    && c.reel == cut.reel
                    && c.video_track == cut.video_track
                    && c.audio_track == cut.audio_track
                    && (cut.audio_track.is_none() || c.channels == want_channels)
                    && c.source_in == cut.source_in
                    && c.source_out == cut.source_out
                    && c.source_in_time == cut.source_in_time
                    && c.source_out_time == cut.source_out_time
                    && c.record_in == cut.record_in
                    && c.record_out == cut.record_out
                    && c.retime == cut.retime
            })
            .ok_or_else(|| format!("{label} cut {:?} did not round-trip faithfully", cut.name))?;
        matched[pos] = true;
    }
    if transitions.len() != sequence.transitions.len() {
        return Err(format!("{label} transition count mismatch"));
    }
    if marks.len() != sequence.marks.len() {
        return Err(format!("{label} marker count mismatch"));
    }
    for (got, want) in marks.iter().zip(sequence.marks.iter()) {
        if got.name != want.name
            || got.chapter != want.chapter
            || got.record_in != want.record_in
            || got.record_out != want.record_out
            || got.comment != want.comment
        {
            return Err(format!("{label} marker {:?} mismatch", want.name));
        }
    }
    Ok(())
}

pub(crate) fn verify_aaf(sequence: &Sequence, bytes: &[u8]) -> R<()> {
    let parsed = parse_aaf(bytes)?;
    verify_parsed_against_sequence(
        "AAF",
        sequence,
        &parsed.title,
        parsed.fps,
        parsed.drop_frame,
        parsed.start,
        parsed.duration,
        &parsed.reels,
        &parsed.clips,
        &parsed.transitions,
        &parsed.marks,
    )
}

pub(crate) fn import_aaf(bytes: &[u8]) -> R<Value> {
    let parsed = parse_aaf(bytes)?;
    canonical_sequence_json(
        &parsed.title,
        Timebase::new(parsed.fps),
        parsed.drop_frame,
        &parsed.reels,
        &parsed.clips,
        &parsed.transitions,
        &parsed.marks,
    )
}

// ===========================================================================
// 2. OMFI 2.1 Bento 1.0d5 Binary Container (`.omf`)
// ===========================================================================

/// Exact Bento `BENTO_STANDARD_LABEL` 8-byte signature (`\xA4CM\xA5Hdr\xD7`).
const BENTO_MAGIC: [u8; 8] = [0xA4, 0x43, 0x4D, 0xA5, 0x48, 0x64, 0x72, 0xD7];

/// Bento 1.0d5 standard predefined Object / Property / Type IDs (Spec Rev 1.0d5, Appendix D).
const CM_STD_TOC: u32 = 1;
const CM_STD_TOC_SEED: u32 = 2;
const CM_STD_TOC_MIN_SEED: u32 = 3;
const CM_STD_TOC_OBJECT: u32 = 4;
const CM_STD_TOC_CONTAINER: u32 = 5;
const CM_STD_TOC_TYPE: u32 = 19;
const CM_STD_7BIT_ASCII: u32 = 21;
const CM_STD_GLOBAL_TYPE_NAME: u32 = 23;
const CM_STD_GLOBAL_PROP_NAME: u32 = 24;
const CM_STD_MIN_GENERAL_ID: u32 = 100;

/// Bento 1.0d5 V2 compressed TOC stream element bytecodes (Spec Rev 1.0d5, Ch. 7 p. 65).
const TOC_NEW_OBJECT: u8 = 1;
const TOC_NEW_PROPERTY: u8 = 2;
const TOC_NEW_TYPE: u8 = 3;
const TOC_EXPLICIT_GEN: u8 = 4;
const TOC_OFFSET4_LEN4: u8 = 5;
const TOC_CONTD_OFFSET4_LEN4: u8 = 6;
const TOC_OFFSET8_LEN4: u8 = 7;
const TOC_CONTD_OFFSET8_LEN4: u8 = 8;
const TOC_IMMEDIATE0: u8 = 9;
const TOC_IMMEDIATE1: u8 = 10;
const TOC_IMMEDIATE4: u8 = 13;
const TOC_CONTD_IMMEDIATE4: u8 = 14;
const TOC_REF_LIST_ID: u8 = 15;
const TOC_END_OF_BUFFER: u8 = 24;
const TOC_OFFSET8_LEN8: u8 = 25;
const TOC_CONTD_OFFSET8_LEN8: u8 = 26;
const TOC_NOP: u8 = 0xFF;

/// Bento TOC block size in 1024-byte units (4 = 4096-byte TOC blocks).
const BENTO_BLOCK_SIZE_UNITS: u16 = 4;
const BENTO_BLOCK_BYTES: usize = (BENTO_BLOCK_SIZE_UNITS as usize) * 1024;

/// Deterministic 12-byte OMFI 2.1 `omfi:UID` (`OMF_MOB_ID`: prefix, major, minor).
fn deterministic_omf_uid(kind: &str, name: &str) -> [u8; 12] {
    let mut h = Sha256::new();
    h.update(b"disc-library:omfi21:uid:");
    h.update(kind.as_bytes());
    h.update(b":");
    h.update(name.as_bytes());
    let digest = h.finalize();
    let mut uid = [0u8; 12];
    uid.copy_from_slice(&digest[0..12]);
    // Ensure non-zero MobID so every Mob has a valid distinct OMFI UID.
    if uid.iter().all(|&b| b == 0) {
        uid[11] = 1;
    }
    uid
}

fn omf_cstr(s: &str) -> Vec<u8> {
    let mut b = Vec::with_capacity(s.len() + 1);
    for &byte in s.as_bytes() {
        if byte != 0 {
            b.push(byte);
        }
    }
    b.push(0);
    b
}

fn omf_rational_be(r: Rational) -> Vec<u8> {
    let num = i32::try_from(r.num()).unwrap_or_else(|_| {
        if r.num() > 0 { i32::MAX } else { i32::MIN }
    });
    let den = i32::try_from(r.den()).unwrap_or(1).max(1);
    let mut b = Vec::with_capacity(8);
    b.extend_from_slice(&num.to_be_bytes());
    b.extend_from_slice(&den.to_be_bytes());
    b
}

fn omf_obj_ref_array_be(ids: &[u32]) -> Vec<u8> {
    let count = u16::try_from(ids.len()).unwrap_or(u16::MAX);
    let mut b = Vec::with_capacity(2 + (count as usize) * 4);
    b.extend_from_slice(&count.to_be_bytes());
    for &id in ids.iter().take(count as usize) {
        b.extend_from_slice(&id.to_be_bytes());
    }
    b
}

/// Pure-Rust Bento 1.0d5 container builder emitting big-endian (`MM`) V2
/// compressed TOC streams, standard Bento predefined IDs, global property/type
/// name tables, and 24-byte `BENTO_STANDARD_LABEL` EOF footers.
struct BentoWriter {
    next_id: u32,
    prop_ids: BTreeMap<String, u32>,
    type_ids: BTreeMap<String, u32>,
    /// Ordered list of `(object_id, Vec<(prop_id, type_id, value_bytes)>)`.
    objects: BTreeMap<u32, Vec<(u32, u32, Vec<u8>)>>,
}

impl BentoWriter {
    fn new() -> Self {
        let mut objects = BTreeMap::new();
        objects.insert(CM_STD_TOC, Vec::new());
        Self {
            next_id: CM_STD_MIN_GENERAL_ID,
            prop_ids: BTreeMap::new(),
            type_ids: BTreeMap::new(),
            objects,
        }
    }

    fn alloc_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn prop_id(&mut self, name: &str) -> u32 {
        if let Some(&id) = self.prop_ids.get(name) {
            return id;
        }
        let id = self.alloc_id();
        self.prop_ids.insert(name.to_owned(), id);
        self.objects.entry(id).or_default().push((
            CM_STD_GLOBAL_PROP_NAME,
            CM_STD_7BIT_ASCII,
            omf_cstr(name),
        ));
        id
    }

    fn type_id(&mut self, name: &str) -> u32 {
        if let Some(&id) = self.type_ids.get(name) {
            return id;
        }
        let id = self.alloc_id();
        self.type_ids.insert(name.to_owned(), id);
        self.objects.entry(id).or_default().push((
            CM_STD_GLOBAL_TYPE_NAME,
            CM_STD_7BIT_ASCII,
            omf_cstr(name),
        ));
        id
    }

    fn new_omf_object(&mut self, class_code: [u8; 4]) -> u32 {
        let id = self.alloc_id();
        self.set_prop(id, "OMFI:OOBJ:ObjClass", "omfi:ClassID", class_code.to_vec());
        id
    }

    fn set_prop(&mut self, obj_id: u32, prop_name: &str, type_name: &str, value: Vec<u8>) {
        let pid = self.prop_id(prop_name);
        let tid = self.type_id(type_name);
        self.objects.entry(obj_id).or_default().push((pid, tid, value));
    }

    fn add_string_attr(&mut self, name: &str, val: &str) -> u32 {
        let id = self.new_omf_object(*b"ATTB");
        self.set_prop(id, "OMFI:ATTB:Kind", "omfi:AttrKind", 2i32.to_be_bytes().to_vec()); // AK_STRING = 2
        self.set_prop(id, "OMFI:ATTB:Name", "omfi:String", omf_cstr(name));
        self.set_prop(id, "OMFI:ATTB:StringAttribute", "omfi:String", omf_cstr(val));
        id
    }

    fn add_int_attr(&mut self, name: &str, val: i32) -> u32 {
        let id = self.new_omf_object(*b"ATTB");
        self.set_prop(id, "OMFI:ATTB:Kind", "omfi:AttrKind", 1i32.to_be_bytes().to_vec()); // AK_INT = 1
        self.set_prop(id, "OMFI:ATTB:Name", "omfi:String", omf_cstr(name));
        self.set_prop(id, "OMFI:ATTB:IntAttribute", "omfi:Int32", val.to_be_bytes().to_vec());
        id
    }

    fn push_toc_chunk(toc: &mut Vec<u8>, chunk: &[u8]) {
        let rem = toc.len() % BENTO_BLOCK_BYTES;
        if rem + chunk.len() + 1 > BENTO_BLOCK_BYTES {
            toc.push(TOC_END_OF_BUFFER);
            let pad = BENTO_BLOCK_BYTES - (toc.len() % BENTO_BLOCK_BYTES);
            if pad < BENTO_BLOCK_BYTES {
                toc.resize(toc.len() + pad, 0);
            }
        }
        toc.extend_from_slice(chunk);
    }

    fn encode_value_entry(data: &mut Vec<u8>, val: &[u8]) -> Vec<u8> {
        let mut entry = Vec::with_capacity(9);
        match val.len() {
            0 => entry.push(TOC_IMMEDIATE0),
            1..=4 => {
                entry.push(TOC_IMMEDIATE0 + (val.len() as u8));
                let mut imm = [0u8; 4];
                imm[..val.len()].copy_from_slice(val);
                entry.extend_from_slice(&imm);
            }
            _ => {
                let offset = data.len() as u32;
                let len = val.len() as u32;
                data.extend_from_slice(val);
                // 4-byte align external payloads for clean container layout.
                while data.len() % 4 != 0 {
                    data.push(0);
                }
                entry.push(TOC_OFFSET4_LEN4);
                entry.extend_from_slice(&offset.to_be_bytes());
                entry.extend_from_slice(&len.to_be_bytes());
            }
        }
        entry
    }

    fn finish(self) -> Vec<u8> {
        let mut data: Vec<u8> = vec![0u8; 16]; // Reserve offset 0..16 so every payload offset > 0.
        let mut toc: Vec<u8> = Vec::new();
        let toc_object_patch_pos: usize;

        // 1. Emit Object 1 (CM_STD_TOC / OMFI HEAD): standard Bento TOC properties first,
        //    followed by all OMFI:HEAD:* properties on Object 1.
        {
            let mut chunk = Vec::with_capacity(24);
            // CM_STD_TOC_SEED = next available object ID
            chunk.push(TOC_NEW_OBJECT);
            chunk.extend_from_slice(&CM_STD_TOC.to_be_bytes());
            chunk.extend_from_slice(&CM_STD_TOC_SEED.to_be_bytes());
            chunk.extend_from_slice(&CM_STD_TOC_TYPE.to_be_bytes());
            chunk.push(TOC_IMMEDIATE4);
            chunk.extend_from_slice(&self.next_id.to_be_bytes());
            Self::push_toc_chunk(&mut toc, &chunk);

            // CM_STD_TOC_MIN_SEED = 100
            chunk.clear();
            chunk.push(TOC_NEW_PROPERTY);
            chunk.extend_from_slice(&CM_STD_TOC_MIN_SEED.to_be_bytes());
            chunk.extend_from_slice(&CM_STD_TOC_TYPE.to_be_bytes());
            chunk.push(TOC_IMMEDIATE4);
            chunk.extend_from_slice(&CM_STD_MIN_GENERAL_ID.to_be_bytes());
            Self::push_toc_chunk(&mut toc, &chunk);

            // CM_STD_TOC_OBJECT = offset+length of the TOC itself (patched below)
            chunk.clear();
            chunk.push(TOC_NEW_PROPERTY);
            chunk.extend_from_slice(&CM_STD_TOC_OBJECT.to_be_bytes());
            chunk.extend_from_slice(&CM_STD_TOC_TYPE.to_be_bytes());
            chunk.push(TOC_OFFSET4_LEN4);
            chunk.extend_from_slice(&0u32.to_be_bytes());
            chunk.extend_from_slice(&0u32.to_be_bytes());
            let before_len = toc.len();
            Self::push_toc_chunk(&mut toc, &chunk);
            // Offset of the 8-byte (toc_offset, toc_size) payload inside `toc`.
            let chunk_start = if toc.len() - before_len > chunk.len() {
                toc.len() - chunk.len()
            } else {
                before_len
            };
            toc_object_patch_pos = chunk_start + 1 + 8 + 1;

            // CM_STD_TOC_CONTAINER = 0
            chunk.clear();
            chunk.push(TOC_NEW_PROPERTY);
            chunk.extend_from_slice(&CM_STD_TOC_CONTAINER.to_be_bytes());
            chunk.extend_from_slice(&CM_STD_TOC_TYPE.to_be_bytes());
            chunk.push(TOC_IMMEDIATE4);
            chunk.extend_from_slice(&0u32.to_be_bytes());
            Self::push_toc_chunk(&mut toc, &chunk);

            if let Some(head_props) = self.objects.get(&CM_STD_TOC) {
                for (pid, tid, val) in head_props {
                    let mut entry = Vec::with_capacity(20);
                    entry.push(TOC_NEW_PROPERTY);
                    entry.extend_from_slice(&pid.to_be_bytes());
                    entry.extend_from_slice(&tid.to_be_bytes());
                    entry.extend_from_slice(&Self::encode_value_entry(&mut data, val));
                    Self::push_toc_chunk(&mut toc, &entry);
                }
            }
        }

        // 2. Emit every remaining Bento object (GlobalPropName, GlobalTypeName, and all OMFI objects).
        for (&obj_id, props) in &self.objects {
            if obj_id == CM_STD_TOC || props.is_empty() {
                continue;
            }
            for (idx, (pid, tid, val)) in props.iter().enumerate() {
                let mut entry = Vec::with_capacity(24);
                if idx == 0 {
                    entry.push(TOC_NEW_OBJECT);
                    entry.extend_from_slice(&obj_id.to_be_bytes());
                    entry.extend_from_slice(&pid.to_be_bytes());
                    entry.extend_from_slice(&tid.to_be_bytes());
                } else {
                    entry.push(TOC_NEW_PROPERTY);
                    entry.extend_from_slice(&pid.to_be_bytes());
                    entry.extend_from_slice(&tid.to_be_bytes());
                }
                entry.extend_from_slice(&Self::encode_value_entry(&mut data, val));
                Self::push_toc_chunk(&mut toc, &entry);
            }
        }

        // Ensure container payload region leaves total file >= 256 bytes for strict Bento readers.
        let min_data = 256usize.saturating_sub(toc.len() + 24);
        if data.len() < min_data {
            data.resize(min_data, 0);
        }
        while data.len() % 4 != 0 {
            data.push(0);
        }

        let toc_offset = data.len() as u32;
        let toc_size = toc.len() as u32;
        toc[toc_object_patch_pos..toc_object_patch_pos + 4]
            .copy_from_slice(&toc_offset.to_be_bytes());
        toc[toc_object_patch_pos + 4..toc_object_patch_pos + 8]
            .copy_from_slice(&toc_size.to_be_bytes());

        data.extend_from_slice(&toc);

        // Append exact 24-byte Bento 1.0d5 `BENTO_STANDARD_LABEL` footer at EOF.
        let mut label = [0u8; 24];
        label[0..8].copy_from_slice(&BENTO_MAGIC);
        label[8..10].copy_from_slice(&0u16.to_be_bytes()); // flags = 0
        label[10..12].copy_from_slice(&BENTO_BLOCK_SIZE_UNITS.to_be_bytes()); // blockSize = 4 (4096 B)
        label[12..14].copy_from_slice(&2u16.to_be_bytes()); // majorVersion = 2 (Bento 1.0d5 V2 TOC)
        label[14..16].copy_from_slice(&0u16.to_be_bytes()); // minorVersion = 0
        label[16..20].copy_from_slice(&toc_offset.to_be_bytes());
        label[20..24].copy_from_slice(&toc_size.to_be_bytes());
        data.extend_from_slice(&label);
        data
    }
}

/// Decoded Bento 1.0d5 container view holding resolved property/type name tables
/// and per-object `(property_name, type_name, value_bytes)` entries.
struct ParsedBentoContainer {
    omf_big_endian: bool,
    objects: BTreeMap<u32, Vec<(String, String, Vec<u8>)>>,
}

impl ParsedBentoContainer {
    fn parse(bytes: &[u8]) -> R<Self> {
        if bytes.len() < 48 {
            return Err("OMF Bento file is too small".to_owned());
        }
        check_import_memory_budget(bytes.len() as u64, 3, "OMF Bento container parse")?;

        let label = &bytes[bytes.len() - 24..];
        if label[0..8] != BENTO_MAGIC {
            return Err("OMF file does not end with a Bento container label".to_owned());
        }
        let major_raw_le = u16::from_le_bytes([label[12], label[13]]);
        let (bento_be, major_version) = match major_raw_le {
            0x0001 | 0x0002 => (false, major_raw_le),
            0x0100 => (true, 1u16),
            0x0200 => (true, 2u16),
            other => {
                return Err(format!("OMF Bento unsupported label major version 0x{other:04X}"));
            }
        };
        let r_u16 = |b: &[u8]| -> u16 {
            if bento_be {
                u16::from_be_bytes([b[0], b[1]])
            } else {
                u16::from_le_bytes([b[0], b[1]])
            }
        };
        let r_u32 = |b: &[u8]| -> u32 {
            if bento_be {
                u32::from_be_bytes([b[0], b[1], b[2], b[3]])
            } else {
                u32::from_le_bytes([b[0], b[1], b[2], b[3]])
            }
        };
        let r_u64 = |b: &[u8]| -> u64 {
            if bento_be {
                u64::from_be_bytes(b[0..8].try_into().unwrap())
            } else {
                u64::from_le_bytes(b[0..8].try_into().unwrap())
            }
        };

        let block_units = r_u16(&label[10..12]);
        let minor_version = r_u16(&label[14..16]);
        if minor_version > 1 {
            return Err(format!("OMF Bento unsupported label minor version {minor_version}"));
        }
        let toc_offset = r_u32(&label[16..20]) as usize;
        let toc_size = r_u32(&label[20..24]) as usize;
        let content_end = bytes.len() - 24;
        if toc_size == 0
            || toc_offset
                .checked_add(toc_size)
                .is_none_or(|e| e > content_end)
        {
            return Err("OMF Bento TOC offset/size is out of bounds".to_owned());
        }
        let toc = &bytes[toc_offset..toc_offset + toc_size];

        // Raw TOC items: (object_id, prop_id, type_id, data_bytes, continued)
        let mut raw_items: Vec<(u32, u32, u32, Vec<u8>, bool)> = Vec::new();
        let mut total_payload_bytes = 0u64;

        if major_version == 1 {
            // Bento 1.0d4 V1 TOC: fixed 24-byte TOC1_ITEM records.
            if toc.len() % 24 != 0 {
                return Err("OMF Bento V1 TOC size is not a multiple of 24 bytes".to_owned());
            }
            for rec in toc.chunks_exact(24) {
                let obj = r_u32(&rec[0..4]);
                let prop = r_u32(&rec[4..8]);
                let dtype = r_u32(&rec[8..12]);
                let len = r_u32(&rec[16..20]) as usize;
                let flags = r_u16(&rec[22..24]);
                let is_imm = (flags & 0x0001) != 0;
                let is_cont = (flags & 0x0002) != 0;
                let payload = if is_imm {
                    if len > 4 {
                        return Err("OMF Bento V1 immediate length > 4".to_owned());
                    }
                    rec[12..12 + len].to_vec()
                } else {
                    let off = r_u32(&rec[12..16]) as usize;
                    if off.checked_add(len).is_none_or(|e| e > content_end) {
                        return Err("OMF Bento V1 value offset/length out of bounds".to_owned());
                    }
                    total_payload_bytes = total_payload_bytes.saturating_add(len as u64);
                    check_import_memory_budget(
                        total_payload_bytes.saturating_add(bytes.len() as u64),
                        2,
                        "OMF Bento value extraction",
                    )?;
                    bytes[off..off + len].to_vec()
                };
                raw_items.push((obj, prop, dtype, payload, is_cont));
            }
        } else {
            // Bento 1.0d5 V2 compressed TOC stream.
            let block_bytes = (usize::from(block_units.max(1))) * 1024;
            let mut pos = 0usize;
            let mut cur_obj = 0u32;
            let mut cur_prop = 0u32;
            let mut cur_type = 0u32;
            while pos < toc.len() {
                let code = toc[pos];
                pos += 1;
                if code == TOC_NOP {
                    continue;
                }
                if code == TOC_END_OF_BUFFER {
                    let next_block = ((pos - 1) / block_bytes + 1) * block_bytes;
                    if next_block >= toc.len() {
                        break;
                    }
                    pos = next_block;
                    continue;
                }
                match code {
                    TOC_NEW_OBJECT => {
                        if pos + 12 > toc.len() {
                            return Err("OMF Bento TOC truncated in eNewObject".to_owned());
                        }
                        cur_obj = r_u32(&toc[pos..pos + 4]);
                        cur_prop = r_u32(&toc[pos + 4..pos + 8]);
                        cur_type = r_u32(&toc[pos + 8..pos + 12]);
                        pos += 12;
                    }
                    TOC_NEW_PROPERTY => {
                        if pos + 8 > toc.len() {
                            return Err("OMF Bento TOC truncated in eNewProperty".to_owned());
                        }
                        cur_prop = r_u32(&toc[pos..pos + 4]);
                        cur_type = r_u32(&toc[pos + 4..pos + 8]);
                        pos += 8;
                    }
                    TOC_NEW_TYPE => {
                        if pos + 4 > toc.len() {
                            return Err("OMF Bento TOC truncated in eNewType".to_owned());
                        }
                        cur_type = r_u32(&toc[pos..pos + 4]);
                        pos += 4;
                    }
                    TOC_EXPLICIT_GEN | TOC_REF_LIST_ID => {
                        if pos + 4 > toc.len() {
                            return Err("OMF Bento TOC truncated in gen/reflist".to_owned());
                        }
                        pos += 4;
                    }
                    TOC_OFFSET4_LEN4 | TOC_CONTD_OFFSET4_LEN4 => {
                        if pos + 8 > toc.len() {
                            return Err("OMF Bento TOC truncated in eOffset4Len4".to_owned());
                        }
                        let off = r_u32(&toc[pos..pos + 4]) as usize;
                        let len = r_u32(&toc[pos + 4..pos + 8]) as usize;
                        pos += 8;
                        // CM_STD_TOC_OBJECT points at the TOC itself; do not duplicate TOC bytes.
                        let payload = if cur_obj == CM_STD_TOC && cur_prop == CM_STD_TOC_OBJECT {
                            Vec::new()
                        } else {
                            if off.checked_add(len).is_none_or(|e| e > content_end) {
                                return Err(format!(
                                    "OMF Bento value for obj {cur_obj} prop {cur_prop} out of bounds"
                                ));
                            }
                            total_payload_bytes = total_payload_bytes.saturating_add(len as u64);
                            check_import_memory_budget(
                                total_payload_bytes.saturating_add(bytes.len() as u64),
                                2,
                                "OMF Bento value extraction",
                            )?;
                            bytes[off..off + len].to_vec()
                        };
                        raw_items.push((
                            cur_obj,
                            cur_prop,
                            cur_type,
                            payload,
                            code == TOC_CONTD_OFFSET4_LEN4,
                        ));
                    }
                    TOC_OFFSET8_LEN4 | TOC_CONTD_OFFSET8_LEN4 => {
                        if pos + 12 > toc.len() {
                            return Err("OMF Bento TOC truncated in eOffset8Len4".to_owned());
                        }
                        let off = usize::try_from(r_u64(&toc[pos..pos + 8]))
                            .map_err(|_| "OMF Bento 64-bit offset overflow")?;
                        let len = r_u32(&toc[pos + 8..pos + 12]) as usize;
                        pos += 12;
                        if off.checked_add(len).is_none_or(|e| e > content_end) {
                            return Err("OMF Bento 8+4 value out of bounds".to_owned());
                        }
                        total_payload_bytes = total_payload_bytes.saturating_add(len as u64);
                        check_import_memory_budget(
                            total_payload_bytes.saturating_add(bytes.len() as u64),
                            2,
                            "OMF Bento value extraction",
                        )?;
                        raw_items.push((
                            cur_obj,
                            cur_prop,
                            cur_type,
                            bytes[off..off + len].to_vec(),
                            code == TOC_CONTD_OFFSET8_LEN4,
                        ));
                    }
                    TOC_OFFSET8_LEN8 | TOC_CONTD_OFFSET8_LEN8 => {
                        if pos + 16 > toc.len() {
                            return Err("OMF Bento TOC truncated in eOffset8Len8".to_owned());
                        }
                        let off = usize::try_from(r_u64(&toc[pos..pos + 8]))
                            .map_err(|_| "OMF Bento 64-bit offset overflow")?;
                        let len = usize::try_from(r_u64(&toc[pos + 8..pos + 16]))
                            .map_err(|_| "OMF Bento 64-bit length overflow")?;
                        pos += 16;
                        if off.checked_add(len).is_none_or(|e| e > content_end) {
                            return Err("OMF Bento 8+8 value out of bounds".to_owned());
                        }
                        total_payload_bytes = total_payload_bytes.saturating_add(len as u64);
                        check_import_memory_budget(
                            total_payload_bytes.saturating_add(bytes.len() as u64),
                            2,
                            "OMF Bento value extraction",
                        )?;
                        raw_items.push((
                            cur_obj,
                            cur_prop,
                            cur_type,
                            bytes[off..off + len].to_vec(),
                            code == TOC_CONTD_OFFSET8_LEN8,
                        ));
                    }
                    TOC_IMMEDIATE0 => {
                        raw_items.push((cur_obj, cur_prop, cur_type, Vec::new(), false));
                    }
                    TOC_IMMEDIATE1..=TOC_IMMEDIATE4 => {
                        if pos + 4 > toc.len() {
                            return Err("OMF Bento TOC truncated in eImmediate".to_owned());
                        }
                        let len = (code - TOC_IMMEDIATE0) as usize;
                        raw_items.push((
                            cur_obj,
                            cur_prop,
                            cur_type,
                            toc[pos..pos + len].to_vec(),
                            false,
                        ));
                        pos += 4;
                    }
                    TOC_CONTD_IMMEDIATE4 => {
                        if pos + 4 > toc.len() {
                            return Err("OMF Bento TOC truncated in eContdImmediate4".to_owned());
                        }
                        raw_items.push((
                            cur_obj,
                            cur_prop,
                            cur_type,
                            toc[pos..pos + 4].to_vec(),
                            true,
                        ));
                        pos += 4;
                    }
                    16..=17 => pos += 4,
                    18..=20 => pos += 8,
                    21..=23 => pos += 12,
                    other => {
                        return Err(format!("OMF Bento TOC unknown element bytecode 0x{other:02X}"));
                    }
                }
            }
        }

        // Coalesce continued segments belonging to the same (obj, prop, dtype).
        let mut merged: Vec<(u32, u32, u32, Vec<u8>)> = Vec::with_capacity(raw_items.len());
        let mut prev_continued = false;
        for (obj, prop, dtype, mut data_chunk, cont) in raw_items {
            if prev_continued {
                if let Some(last) = merged.last_mut() {
                    if last.0 == obj && last.1 == prop && last.2 == dtype {
                        last.3.extend_from_slice(&data_chunk);
                        prev_continued = cont;
                        continue;
                    }
                }
            }
            let _ = &mut data_chunk;
            merged.push((obj, prop, dtype, data_chunk));
            prev_continued = cont;
        }

        // Resolve Bento Global Property Names (prop 24) and Global Type Names (prop 23).
        let mut prop_names: BTreeMap<u32, String> = BTreeMap::new();
        let mut type_names: BTreeMap<u32, String> = BTreeMap::new();
        for &(obj, prop, _dtype, ref val) in &merged {
            let trimmed = val.split(|&b| b == 0).next().unwrap_or(val);
            if prop == CM_STD_GLOBAL_PROP_NAME {
                if let Ok(s) = std::str::from_utf8(trimmed) {
                    prop_names.insert(obj, s.to_owned());
                }
            } else if prop == CM_STD_GLOBAL_TYPE_NAME {
                if let Ok(s) = std::str::from_utf8(trimmed) {
                    type_names.insert(obj, s.to_owned());
                }
            }
        }

        let mut objects: BTreeMap<u32, Vec<(String, String, Vec<u8>)>> = BTreeMap::new();
        for (obj, prop, dtype, val) in merged {
            if prop == CM_STD_GLOBAL_PROP_NAME || prop == CM_STD_GLOBAL_TYPE_NAME {
                continue;
            }
            let Some(pname) = prop_names.get(&prop) else {
                continue;
            };
            let tname = type_names
                .get(&dtype)
                .cloned()
                .unwrap_or_else(|| format!("bento:type:{dtype}"));
            objects
                .entry(obj)
                .or_default()
                .push((pname.clone(), tname, val));
        }

        // Verify OMFI 2.1 HEAD object at CM_STD_TOC (Object ID 1) and detect OMF byte order.
        let head = objects
            .get(&CM_STD_TOC)
            .ok_or("OMF Bento container missing HEAD object at standard TOC ID 1")?;
        let head_class = head
            .iter()
            .find(|(p, _, _)| p == "OMFI:OOBJ:ObjClass")
            .map(|(_, _, v)| v.as_slice());
        if head_class != Some(b"HEAD") {
            return Err("OMF Bento object 1 is not an OMFI HEAD object".to_owned());
        }
        let byte_order = head
            .iter()
            .find(|(p, _, _)| p == "OMFI:HEAD:ByteOrder")
            .map(|(_, _, v)| v.as_slice())
            .ok_or("OMF HEAD missing OMFI:HEAD:ByteOrder")?;
        let omf_big_endian = match byte_order {
            b"MM" => true,
            b"II" => false,
            _ => return Err("OMF HEAD OMFI:HEAD:ByteOrder must be 'MM' or 'II'".to_owned()),
        };

        Ok(Self {
            omf_big_endian,
            objects,
        })
    }

    fn prop(&self, obj_id: u32, name: &str) -> Option<&[u8]> {
        self.objects
            .get(&obj_id)?
            .iter()
            .find(|(p, _, _)| p == name)
            .map(|(_, _, v)| v.as_slice())
    }

    fn class_code(&self, obj_id: u32) -> Option<[u8; 4]> {
        let v = self.prop(obj_id, "OMFI:OOBJ:ObjClass")?;
        v.get(0..4)?.try_into().ok()
    }

    fn read_u16(&self, b: &[u8]) -> Option<u16> {
        let arr: [u8; 2] = b.get(0..2)?.try_into().ok()?;
        Some(if self.omf_big_endian {
            u16::from_be_bytes(arr)
        } else {
            u16::from_le_bytes(arr)
        })
    }

    fn read_u32(&self, b: &[u8]) -> Option<u32> {
        let arr: [u8; 4] = b.get(0..4)?.try_into().ok()?;
        Some(if self.omf_big_endian {
            u32::from_be_bytes(arr)
        } else {
            u32::from_le_bytes(arr)
        })
    }

    fn read_i32(&self, b: &[u8]) -> Option<i32> {
        let arr: [u8; 4] = b.get(0..4)?.try_into().ok()?;
        Some(if self.omf_big_endian {
            i32::from_be_bytes(arr)
        } else {
            i32::from_le_bytes(arr)
        })
    }

    fn str_prop(&self, obj_id: u32, name: &str) -> Option<String> {
        let raw = self.prop(obj_id, name)?;
        let trimmed = raw.split(|&b| b == 0).next().unwrap_or(raw);
        std::str::from_utf8(trimmed).ok().map(str::to_owned)
    }

    fn obj_ref(&self, obj_id: u32, name: &str) -> Option<u32> {
        self.read_u32(self.prop(obj_id, name)?)
    }

    fn obj_ref_array(&self, obj_id: u32, name: &str) -> Vec<u32> {
        let Some(raw) = self.prop(obj_id, name) else {
            return Vec::new();
        };
        if raw.len() < 2 {
            return Vec::new();
        }
        let count = self.read_u16(&raw[0..2]).unwrap_or(0) as usize;
        let mut ids = Vec::with_capacity(count);
        for i in 0..count {
            let off = 2 + i * 4;
            if let Some(id) = raw.get(off..off + 4).and_then(|s| self.read_u32(s)) {
                ids.push(id);
            }
        }
        ids
    }

    fn rational_prop(&self, obj_id: u32, name: &str) -> Option<Rational> {
        let raw = self.prop(obj_id, name)?;
        let num = i64::from(self.read_i32(raw.get(0..4)?)?);
        let den = i64::from(self.read_i32(raw.get(4..8)?)?);
        Rational::checked_new(num, den)
    }

    fn read_attrs(&self, obj_id: u32, prop_name: &str) -> BTreeMap<String, String> {
        let mut map = BTreeMap::new();
        for attb_id in self.obj_ref_array(obj_id, prop_name) {
            if self.class_code(attb_id) != Some(*b"ATTB") {
                continue;
            }
            let Some(k) = self.str_prop(attb_id, "OMFI:ATTB:Name") else {
                continue;
            };
            if let Some(s) = self.str_prop(attb_id, "OMFI:ATTB:StringAttribute") {
                map.insert(k, s);
            } else if let Some(n) = self
                .prop(attb_id, "OMFI:ATTB:IntAttribute")
                .and_then(|b| self.read_i32(b))
            {
                map.insert(k, n.to_string());
            }
        }
        map
    }
}

pub(crate) fn write_omf(sequence: &Sequence) -> R<Vec<u8>> {
    let mut bento = BentoWriter::new();

    // 1. OMFI 2.1 Class Dictionary (`CLSD`) declaring standard class hierarchy.
    let class_defs: [([u8; 4], [u8; 4]); 21] = [
        (*b"HEAD", *b"OOBJ"),
        (*b"CLSD", *b"OOBJ"),
        (*b"DDEF", *b"OOBJ"),
        (*b"MOBJ", *b"OOBJ"),
        (*b"CMOB", *b"MOBJ"),
        (*b"SMOB", *b"MOBJ"),
        (*b"MSLT", *b"OOBJ"),
        (*b"TRKD", *b"OOBJ"),
        (*b"CPNT", *b"OOBJ"),
        (*b"SEG ", *b"CPNT"),
        (*b"SEQU", *b"SEG "),
        (*b"SCLP", *b"SEG "),
        (*b"FILL", *b"SEG "),
        (*b"TRAN", *b"CPNT"),
        (*b"EFFC", *b"SEG "),
        (*b"TCCP", *b"SEG "),
        (*b"MDES", *b"OOBJ"),
        (*b"DIDD", *b"MDES"),
        (*b"LOCR", *b"OOBJ"),
        (*b"FLOC", *b"LOCR"),
        (*b"ATTB", *b"OOBJ"),
    ];
    let mut clsd_ids = Vec::with_capacity(class_defs.len());
    for (cid, parent) in class_defs {
        let id = bento.new_omf_object(*b"CLSD");
        bento.set_prop(id, "OMFI:CLSD:ClassID", "omfi:ClassID", cid.to_vec());
        bento.set_prop(id, "OMFI:CLSD:ParentClass", "omfi:ClassID", parent.to_vec());
        clsd_ids.push(id);
    }

    // 2. OMFI 2.1 DataDefinitions (`DDEF`) for Picture, Sound, Timecode, and Effect.
    let make_ddef = |b: &mut BentoWriter, kind_id: &str, name: &str| -> u32 {
        let id = b.new_omf_object(*b"DDEF");
        b.set_prop(id, "OMFI:DDEF:DataKindID", "omfi:UniqueName", omf_cstr(kind_id));
        b.set_prop(id, "OMFI:DDEF:Name", "omfi:String", omf_cstr(name));
        id
    };
    let ddef_pic = make_ddef(&mut bento, "omfi:data:Picture", "Picture");
    let ddef_snd = make_ddef(&mut bento, "omfi:data:Sound", "Sound");
    let ddef_tc = make_ddef(&mut bento, "omfi:data:Timecode", "Timecode");
    let ddef_fx = make_ddef(&mut bento, "omfi:data:Effect", "Effect");
    let ddef_ids = [ddef_pic, ddef_snd, ddef_tc, ddef_fx];

    // 3. SourceMobs (`SMOB`) + MediaDescriptors (`DIDD`) + FileLocators (`FLOC`) per reel.
    let mut mob_ids: Vec<u32> = Vec::new();
    let mut reel_uids: BTreeMap<String, [u8; 12]> = BTreeMap::new();
    let mut smob_ids: Vec<u32> = Vec::new();

    for (name, reel) in &sequence.reels {
        let uid = deterministic_omf_uid("smob", name);
        reel_uids.insert(name.clone(), uid);
        let path_str = match &reel.path {
            Some(p) => file_url(&std::path::absolute(p).unwrap_or_else(|_| p.clone())),
            None => file_url(&reel_path(reel)),
        };

        // FileLocator (`FLOC`)
        let floc_id = bento.new_omf_object(*b"FLOC");
        bento.set_prop(floc_id, "OMFI:FLOC:PathName", "omfi:String", omf_cstr(&path_str));

        // DigitalImageDescriptor / MediaDescriptor (`DIDD`)
        let didd_id = bento.new_omf_object(*b"DIDD");
        bento.set_prop(didd_id, "OMFI:DIDD:StoredWidth", "omfi:UInt32", reel.width.to_be_bytes().to_vec());
        bento.set_prop(didd_id, "OMFI:DIDD:StoredHeight", "omfi:UInt32", reel.height.to_be_bytes().to_vec());
        bento.set_prop(didd_id, "OMFI:DIDD:SampleRate", "omfi:Rational", omf_rational_be(reel.frame_rate));
        let reel_frames = (reel.duration * reel.frame_rate).round().max(1);
        bento.set_prop(
            didd_id,
            "OMFI:CPNT:Length",
            "omfi:Length32",
            (reel_frames.clamp(0, i64::from(i32::MAX)) as i32).to_be_bytes().to_vec(),
        );
        bento.set_prop(didd_id, "OMFI:MDES:Locator", "omfi:ObjRef", floc_id.to_be_bytes().to_vec());

        // SourceMob Timecode MobSlot (`MSLT` -> `TRKD` + `TCCP`)
        let tc_trkd = bento.new_omf_object(*b"TRKD");
        bento.set_prop(tc_trkd, "OMFI:TRKD:TrackID", "omfi:UInt32", 1u32.to_be_bytes().to_vec());
        bento.set_prop(tc_trkd, "OMFI:TRKD:TrackName", "omfi:String", omf_cstr("TC1"));
        let tc_seg = bento.new_omf_object(*b"TCCP");
        bento.set_prop(tc_seg, "OMFI:CPNT:DataKind", "omfi:ObjRef", ddef_tc.to_be_bytes().to_vec());
        bento.set_prop(
            tc_seg,
            "OMFI:CPNT:Length",
            "omfi:Length32",
            (reel_frames.clamp(0, i64::from(i32::MAX)) as i32).to_be_bytes().to_vec(),
        );
        bento.set_prop(
            tc_seg,
            "OMFI:TCCP:Start",
            "omfi:Position32",
            (reel.start_timecode.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32)
                .to_be_bytes()
                .to_vec(),
        );
        let nominal_fps = reel.source_timebase.nominal_rate().unwrap_or(25) as u16;
        bento.set_prop(tc_seg, "OMFI:TCCP:FPS", "omfi:UInt16", nominal_fps.to_be_bytes().to_vec());
        bento.set_prop(tc_seg, "OMFI:TCCP:Drop", "omfi:Boolean", vec![u8::from(reel.source_drop_frame)]);

        let tc_slot = bento.new_omf_object(*b"MSLT");
        bento.set_prop(
            tc_slot,
            "OMFI:MSLT:EditRate",
            "omfi:Rational",
            omf_rational_be(reel.source_timebase.fps()),
        );
        bento.set_prop(tc_slot, "OMFI:MSLT:TrackDesc", "omfi:ObjRef", tc_trkd.to_be_bytes().to_vec());
        bento.set_prop(tc_slot, "OMFI:MSLT:Segment", "omfi:ObjRef", tc_seg.to_be_bytes().to_vec());

        // UserAttributes (`ATTB`) carrying exact rational geometry and audio tracks
        let audio_json: Vec<Value> = reel
            .audio
            .iter()
            .map(|a| {
                json!({
                    "channels": a.channels,
                    "sample_rate": a.sample_rate,
                    "bit_depth": a.bit_depth,
                })
            })
            .collect();
        let mut smob_attrs = Vec::new();
        smob_attrs.push(bento.add_string_attr("disc:linked", if reel.is_linked() { "1" } else { "0" }));
        smob_attrs.push(bento.add_string_attr("disc:container", &reel.container));
        smob_attrs.push(bento.add_string_attr("disc:frame_rate", &format!("{}", reel.frame_rate)));
        smob_attrs.push(bento.add_string_attr(
            "disc:timecode_rate",
            &format!("{}", reel.source_timebase.fps()),
        ));
        smob_attrs.push(bento.add_string_attr("disc:start_tc", &reel.start_timecode.to_string()));
        smob_attrs.push(bento.add_string_attr("disc:duration", &format!("{}", reel.duration)));
        smob_attrs.push(bento.add_string_attr(
            "disc:audio_tracks",
            &Value::Array(audio_json).to_string(),
        ));

        let smob_id = bento.new_omf_object(*b"SMOB");
        bento.set_prop(smob_id, "OMFI:MOBJ:MobID", "omfi:UID", uid.to_vec());
        bento.set_prop(smob_id, "OMFI:MOBJ:Name", "omfi:String", omf_cstr(name));
        bento.set_prop(
            smob_id,
            "OMFI:MOBJ:Slots",
            "omfi:ObjRefArray",
            omf_obj_ref_array_be(&[tc_slot]),
        );
        bento.set_prop(
            smob_id,
            "OMFI:SMOB:MediaDescription",
            "omfi:ObjRef",
            didd_id.to_be_bytes().to_vec(),
        );
        bento.set_prop(
            smob_id,
            "OMFI:MOBJ:UserAttributes",
            "omfi:ObjRefArray",
            omf_obj_ref_array_be(&smob_attrs),
        );
        smob_ids.push(smob_id);
    }

    // 4. CompositionMob (`CMOB`) with Timecode, Video, and Audio `MSLT` MobSlots.
    let seq_len = (sequence.end - sequence.start).max(0);
    let seq_fps_bytes = omf_rational_be(sequence.timebase.fps());
    let mut cmob_slots: Vec<u32> = Vec::new();
    let mut next_track_id: u32 = 1;

    // 4a. Sequence Timecode MobSlot
    {
        let trkd = bento.new_omf_object(*b"TRKD");
        bento.set_prop(trkd, "OMFI:TRKD:TrackID", "omfi:UInt32", next_track_id.to_be_bytes().to_vec());
        bento.set_prop(trkd, "OMFI:TRKD:TrackName", "omfi:String", omf_cstr("TC1"));
        next_track_id += 1;

        let tccp = bento.new_omf_object(*b"TCCP");
        bento.set_prop(tccp, "OMFI:CPNT:DataKind", "omfi:ObjRef", ddef_tc.to_be_bytes().to_vec());
        bento.set_prop(
            tccp,
            "OMFI:CPNT:Length",
            "omfi:Length32",
            (seq_len.clamp(0, i64::from(i32::MAX)) as i32).to_be_bytes().to_vec(),
        );
        bento.set_prop(
            tccp,
            "OMFI:TCCP:Start",
            "omfi:Position32",
            (sequence.start.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32)
                .to_be_bytes()
                .to_vec(),
        );
        let nominal_fps = sequence.timebase.nominal_rate().unwrap_or(30) as u16;
        bento.set_prop(tccp, "OMFI:TCCP:FPS", "omfi:UInt16", nominal_fps.to_be_bytes().to_vec());
        bento.set_prop(tccp, "OMFI:TCCP:Drop", "omfi:Boolean", vec![u8::from(sequence.drop_frame)]);

        let mslt = bento.new_omf_object(*b"MSLT");
        bento.set_prop(mslt, "OMFI:MSLT:EditRate", "omfi:Rational", seq_fps_bytes.clone());
        bento.set_prop(mslt, "OMFI:MSLT:TrackDesc", "omfi:ObjRef", trkd.to_be_bytes().to_vec());
        bento.set_prop(mslt, "OMFI:MSLT:Segment", "omfi:ObjRef", tccp.to_be_bytes().to_vec());
        cmob_slots.push(mslt);
    }

    // Helper to build a track `MSLT` (`TRKD` + `SEQU` of `FILL`, `SCLP`/`EFFC`, `TRAN`).
    let mut build_track_slot = |bento: &mut BentoWriter, is_video: bool, track_num: u32| {
        let track_kind = if is_video { "video" } else { "audio" };
        let ddef = if is_video { ddef_pic } else { ddef_snd };
        let tname = if is_video {
            format!("V{track_num}")
        } else {
            format!("A{track_num}")
        };
        let trkd = bento.new_omf_object(*b"TRKD");
        bento.set_prop(trkd, "OMFI:TRKD:TrackID", "omfi:UInt32", next_track_id.to_be_bytes().to_vec());
        bento.set_prop(trkd, "OMFI:TRKD:TrackName", "omfi:String", omf_cstr(&tname));
        bento.set_prop(trkd, "OMFI:TRKD:PhysicalTrack", "omfi:UInt32", track_num.to_be_bytes().to_vec());
        bento.set_prop(trkd, "OMFI:TRKD:Origin", "omfi:Position32", 0i32.to_be_bytes().to_vec());
        next_track_id += 1;

        let mut track_cuts: Vec<(usize, &Cut)> = sequence
            .cuts
            .iter()
            .enumerate()
            .filter(|(_, c)| {
                if is_video {
                    c.video_track == Some(track_num)
                } else {
                    c.audio_track == Some(track_num)
                }
            })
            .collect();
        track_cuts.sort_by_key(|(_, c)| c.record_in);

        let mut components: Vec<u32> = Vec::new();
        let mut cursor = sequence.start;

        for (cut_idx, cut) in track_cuts {
            if cut.record_in > cursor {
                let fill = bento.new_omf_object(*b"FILL");
                bento.set_prop(fill, "OMFI:CPNT:DataKind", "omfi:ObjRef", ddef.to_be_bytes().to_vec());
                bento.set_prop(
                    fill,
                    "OMFI:CPNT:Length",
                    "omfi:Length32",
                    ((cut.record_in - cursor).clamp(0, i64::from(i32::MAX)) as i32)
                        .to_be_bytes()
                        .to_vec(),
                );
                components.push(fill);
                cursor = cut.record_in;
            }

            // Emit any OMFI 2.1 `TRAN` transition anchored at this edit point on this track.
            for tr in sequence
                .transitions
                .iter()
                .filter(|t| t.track_kind == track_kind && t.track == track_num && t.record_in == cut.record_in)
            {
                let tran = bento.new_omf_object(*b"TRAN");
                bento.set_prop(tran, "OMFI:CPNT:DataKind", "omfi:ObjRef", ddef.to_be_bytes().to_vec());
                bento.set_prop(
                    tran,
                    "OMFI:CPNT:Length",
                    "omfi:Length32",
                    (tr.duration.clamp(1, i64::from(i32::MAX)) as i32).to_be_bytes().to_vec(),
                );
                let cut_point = match tr.alignment.as_str() {
                    "start" => 0i32,
                    "end" => tr.duration.clamp(0, i64::from(i32::MAX)) as i32,
                    _ => (tr.duration / 2).clamp(0, i64::from(i32::MAX)) as i32,
                };
                bento.set_prop(tran, "OMFI:TRAN:CutPoint", "omfi:Position32", cut_point.to_be_bytes().to_vec());
                let t_attrs = vec![
                    bento.add_string_attr("disc:kind", &tr.kind),
                    bento.add_string_attr("disc:alignment", &tr.alignment),
                    bento.add_string_attr("disc:record_in", &tr.record_in.to_string()),
                ];
                bento.set_prop(
                    tran,
                    "OMFI:CPNT:Attributes",
                    "omfi:ObjRefArray",
                    omf_obj_ref_array_be(&t_attrs),
                );
                components.push(tran);
            }

            let src_uid = reel_uids
                .get(&cut.reel)
                .copied()
                .unwrap_or_else(|| deterministic_omf_uid("smob", &cut.reel));
            let sclp = bento.new_omf_object(*b"SCLP");
            bento.set_prop(sclp, "OMFI:CPNT:DataKind", "omfi:ObjRef", ddef.to_be_bytes().to_vec());
            bento.set_prop(sclp, "OMFI:CPNT:Name", "omfi:String", omf_cstr(&cut.name));
            bento.set_prop(sclp, "OMFI:CPNT:EditRate", "omfi:Rational", seq_fps_bytes.clone());
            bento.set_prop(
                sclp,
                "OMFI:CPNT:Length",
                "omfi:Length32",
                (cut.record_frames().clamp(1, i64::from(i32::MAX)) as i32)
                    .to_be_bytes()
                    .to_vec(),
            );
            bento.set_prop(sclp, "OMFI:SCLP:SourceID", "omfi:UID", src_uid.to_vec());
            bento.set_prop(
                sclp,
                "OMFI:SCLP:SourceTrackID",
                "omfi:UInt32",
                if is_video { 1u32 } else { 2u32 }.to_be_bytes().to_vec(),
            );
            bento.set_prop(
                sclp,
                "OMFI:SCLP:StartTime",
                "omfi:Position32",
                (cut.source_in.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32)
                    .to_be_bytes()
                    .to_vec(),
            );

            let mut clip_attrs = vec![
                bento.add_int_attr("disc:cut_index", cut_idx as i32),
                bento.add_string_attr("disc:source_in", &cut.source_in.to_string()),
                bento.add_string_attr("disc:source_out", &cut.source_out.to_string()),
                bento.add_string_attr("disc:source_in_sec", &format!("{}", cut.source_in_time)),
                bento.add_string_attr("disc:source_out_sec", &format!("{}", cut.source_out_time)),
                bento.add_string_attr("disc:record_in", &cut.record_in.to_string()),
                bento.add_string_attr("disc:record_len", &cut.record_frames().to_string()),
                bento.add_string_attr("disc:conform", &cut.conform),
            ];
            if !is_video {
                let ch = sequence
                    .channel_numbers(cut)
                    .iter()
                    .map(|c| c.to_string())
                    .collect::<Vec<_>>()
                    .join(",");
                clip_attrs.push(bento.add_string_attr("disc:channels", &ch));
            }
            if let Some(retime) = &cut.retime {
                let pts: Vec<Value> = retime
                    .points
                    .iter()
                    .map(|p| {
                        json!({
                            "record_offset": rational_seconds(p.record_offset),
                            "source_time": rational_seconds(p.source_time),
                            "interp": p.interp,
                        })
                    })
                    .collect();
                let obj = json!({
                    "constant_speed": retime.constant_speed.map(|s| format!("{s}")),
                    "frame_sampling": retime.frame_sampling,
                    "preserves_pitch": retime.preserves_pitch,
                    "points": pts,
                });
                clip_attrs.push(bento.add_string_attr("disc:retime", &obj.to_string()));
            }
            if let Some(cdl) = &cut.cdl {
                let obj = json!({
                    "slope": cdl.slope,
                    "offset": cdl.offset,
                    "power": cdl.power,
                    "saturation": cdl.saturation,
                    "description": cdl.description,
                });
                clip_attrs.push(bento.add_string_attr("disc:cdl", &obj.to_string()));
            }
            if let Some(note) = &cut.comment {
                clip_attrs.push(bento.add_string_attr("disc:comment", note));
            }
            bento.set_prop(
                sclp,
                "OMFI:CPNT:Attributes",
                "omfi:ObjRefArray",
                omf_obj_ref_array_be(&clip_attrs),
            );

            let comp_id = if cut.retime.is_some() {
                let effc = bento.new_omf_object(*b"EFFC");
                bento.set_prop(effc, "OMFI:CPNT:DataKind", "omfi:ObjRef", ddef.to_be_bytes().to_vec());
                bento.set_prop(
                    effc,
                    "OMFI:CPNT:Length",
                    "omfi:Length32",
                    (cut.record_frames().clamp(1, i64::from(i32::MAX)) as i32)
                        .to_be_bytes()
                        .to_vec(),
                );
                let fx_id = if is_video {
                    "omfi:effect:VideoSpeedControl"
                } else {
                    "omfi:effect:AudioSpeedControl"
                };
                bento.set_prop(effc, "OMFI:EFFC:EffectID", "omfi:UniqueName", omf_cstr(fx_id));
                bento.set_prop(
                    effc,
                    "OMFI:EFFC:Slots",
                    "omfi:ObjRefArray",
                    omf_obj_ref_array_be(&[sclp]),
                );
                effc
            } else {
                sclp
            };

            components.push(comp_id);
            cursor = cursor.max(cut.record_out);
        }

        if cursor < sequence.end {
            let fill = bento.new_omf_object(*b"FILL");
            bento.set_prop(fill, "OMFI:CPNT:DataKind", "omfi:ObjRef", ddef.to_be_bytes().to_vec());
            bento.set_prop(
                fill,
                "OMFI:CPNT:Length",
                "omfi:Length32",
                ((sequence.end - cursor).clamp(0, i64::from(i32::MAX)) as i32)
                    .to_be_bytes()
                    .to_vec(),
            );
            components.push(fill);
        }

        let sequ = bento.new_omf_object(*b"SEQU");
        bento.set_prop(sequ, "OMFI:CPNT:DataKind", "omfi:ObjRef", ddef.to_be_bytes().to_vec());
        bento.set_prop(
            sequ,
            "OMFI:CPNT:Length",
            "omfi:Length32",
            (seq_len.clamp(0, i64::from(i32::MAX)) as i32).to_be_bytes().to_vec(),
        );
        bento.set_prop(
            sequ,
            "OMFI:SEQU:Components",
            "omfi:ObjRefArray",
            omf_obj_ref_array_be(&components),
        );

        let mslt = bento.new_omf_object(*b"MSLT");
        bento.set_prop(mslt, "OMFI:MSLT:EditRate", "omfi:Rational", seq_fps_bytes.clone());
        bento.set_prop(mslt, "OMFI:MSLT:TrackDesc", "omfi:ObjRef", trkd.to_be_bytes().to_vec());
        bento.set_prop(mslt, "OMFI:MSLT:Segment", "omfi:ObjRef", sequ.to_be_bytes().to_vec());
        cmob_slots.push(mslt);
    };

    for vt in tracks(&sequence.cuts, true) {
        build_track_slot(&mut bento, true, vt);
    }
    for at in tracks(&sequence.cuts, false) {
        build_track_slot(&mut bento, false, at);
    }

    // CMOB UserAttributes: exact sequence timing, markers, and any non-cut-aligned transitions.
    let mut cmob_attrs = vec![
        bento.add_string_attr("disc:fps", &format!("{}", sequence.timebase.fps())),
        bento.add_string_attr("disc:start", &sequence.start.to_string()),
        bento.add_string_attr("disc:duration", &seq_len.to_string()),
        bento.add_string_attr(
            "disc:drop_frame",
            if sequence.drop_frame { "1" } else { "0" },
        ),
    ];
    let markers_json: Vec<Value> = sequence
        .marks
        .iter()
        .map(|m| {
            json!({
                "name": m.name,
                "chapter": m.chapter,
                "record_in": m.record_in,
                "record_out": m.record_out,
                "comment": m.comment,
            })
        })
        .collect();
    if !markers_json.is_empty() {
        cmob_attrs.push(bento.add_string_attr(
            "disc:markers",
            &Value::Array(markers_json).to_string(),
        ));
    }
    let transitions_json: Vec<Value> = sequence
        .transitions
        .iter()
        .map(|t| {
            json!({
                "kind": t.kind,
                "track_kind": t.track_kind,
                "track": t.track,
                "record_in": t.record_in,
                "duration": t.duration,
                "alignment": t.alignment,
            })
        })
        .collect();
    if !transitions_json.is_empty() {
        cmob_attrs.push(bento.add_string_attr(
            "disc:transitions",
            &Value::Array(transitions_json).to_string(),
        ));
    }

    let cmob_id = bento.new_omf_object(*b"CMOB");
    bento.set_prop(
        cmob_id,
        "OMFI:MOBJ:MobID",
        "omfi:UID",
        deterministic_omf_uid("cmob", &sequence.title).to_vec(),
    );
    bento.set_prop(cmob_id, "OMFI:MOBJ:Name", "omfi:String", omf_cstr(&sequence.title));
    bento.set_prop(
        cmob_id,
        "OMFI:MOBJ:Slots",
        "omfi:ObjRefArray",
        omf_obj_ref_array_be(&cmob_slots),
    );
    bento.set_prop(
        cmob_id,
        "OMFI:MOBJ:UserAttributes",
        "omfi:ObjRefArray",
        omf_obj_ref_array_be(&cmob_attrs),
    );

    mob_ids.push(cmob_id);
    mob_ids.extend_from_slice(&smob_ids);

    // 5. Populate OMFI 2.1 `HEAD` properties on standard Bento TOC Object ID 1 (`CM_STD_TOC`).
    bento.set_prop(CM_STD_TOC, "OMFI:OOBJ:ObjClass", "omfi:ClassID", b"HEAD".to_vec());
    bento.set_prop(CM_STD_TOC, "OMFI:HEAD:ByteOrder", "omfi:Int16", b"MM".to_vec());
    bento.set_prop(CM_STD_TOC, "OMFI:HEAD:Version", "omfi:VersionType", vec![2, 1]);
    bento.set_prop(
        CM_STD_TOC,
        "OMFI:HEAD:LastModified",
        "omfi:TimeStamp",
        vec![0, 0, 0, 0, 1],
    );
    bento.set_prop(
        CM_STD_TOC,
        "OMFI:HEAD:ClassDictionary",
        "omfi:ObjRefArray",
        omf_obj_ref_array_be(&clsd_ids),
    );
    bento.set_prop(
        CM_STD_TOC,
        "OMFI:HEAD:DefinitionObjects",
        "omfi:ObjRefArray",
        omf_obj_ref_array_be(&ddef_ids),
    );
    bento.set_prop(
        CM_STD_TOC,
        "OMFI:HEAD:Mobs",
        "omfi:ObjRefArray",
        omf_obj_ref_array_be(&mob_ids),
    );
    bento.set_prop(
        CM_STD_TOC,
        "OMFI:HEAD:PrimaryMobs",
        "omfi:ObjRefArray",
        omf_obj_ref_array_be(&[cmob_id]),
    );

    Ok(bento.finish())
}

fn parse_omf(bytes: &[u8]) -> R<ParsedAaf> {
    let bento = ParsedBentoContainer::parse(bytes)?;

    // Validate OMFI 2.1 HEAD version >= 2.0 and traverse OMFI:HEAD:Mobs.
    let ver = bento
        .prop(CM_STD_TOC, "OMFI:HEAD:Version")
        .ok_or("OMF HEAD missing OMFI:HEAD:Version")?;
    if ver.len() < 2 || ver[0] < 2 {
        return Err("OMF file is not OMFI 2.x".to_owned());
    }
    let mob_ids = bento.obj_ref_array(CM_STD_TOC, "OMFI:HEAD:Mobs");
    if mob_ids.is_empty() {
        return Err("OMF HEAD contains no Mobs in OMFI:HEAD:Mobs".to_owned());
    }

    let mut reels = BTreeMap::new();
    let mut uid_to_reel: BTreeMap<[u8; 12], String> = BTreeMap::new();
    let mut cmob_id: Option<u32> = None;

    for mob_id in mob_ids {
        match bento.class_code(mob_id) {
            Some(c) if &c == b"CMOB" => {
                if cmob_id.is_none() {
                    cmob_id = Some(mob_id);
                }
            }
            Some(c) if &c == b"SMOB" => {
                let name = bento
                    .str_prop(mob_id, "OMFI:MOBJ:Name")
                    .ok_or("OMF SMOB missing OMFI:MOBJ:Name")?;
                if let Some(uid_raw) = bento.prop(mob_id, "OMFI:MOBJ:MobID") {
                    if let Ok(uid) = <[u8; 12]>::try_from(uid_raw.get(0..12).unwrap_or(&[])) {
                        uid_to_reel.insert(uid, name.clone());
                    }
                }
                let attrs = bento.read_attrs(mob_id, "OMFI:MOBJ:UserAttributes");

                let mdes_id = bento.obj_ref(mob_id, "OMFI:SMOB:MediaDescription");
                let width = mdes_id
                    .and_then(|id| bento.prop(id, "OMFI:DIDD:StoredWidth"))
                    .and_then(|b| bento.read_u32(b))
                    .unwrap_or(0);
                let height = mdes_id
                    .and_then(|id| bento.prop(id, "OMFI:DIDD:StoredHeight"))
                    .and_then(|b| bento.read_u32(b))
                    .unwrap_or(0);
                let frame_rate = attrs
                    .get("disc:frame_rate")
                    .and_then(|s| parse_rate(s).ok())
                    .or_else(|| mdes_id.and_then(|id| bento.rational_prop(id, "OMFI:DIDD:SampleRate")))
                    .ok_or("OMF SMOB missing frame rate")?;

                // Read reel Timecode slot (`TCCP`) when present.
                let mut source_tb = frame_rate;
                let mut source_df = false;
                let mut start_tc = 0i64;
                for slot_id in bento.obj_ref_array(mob_id, "OMFI:MOBJ:Slots") {
                    if let Some(seg_id) = bento.obj_ref(slot_id, "OMFI:MSLT:Segment") {
                        if bento.class_code(seg_id) == Some(*b"TCCP") {
                            if let Some(er) = bento.rational_prop(slot_id, "OMFI:MSLT:EditRate") {
                                source_tb = er;
                            }
                            if let Some(s) = bento
                                .prop(seg_id, "OMFI:TCCP:Start")
                                .and_then(|b| bento.read_i32(b))
                            {
                                start_tc = i64::from(s);
                            }
                            if let Some(d) = bento.prop(seg_id, "OMFI:TCCP:Drop").and_then(|b| b.first()) {
                                source_df = *d != 0;
                            }
                        }
                    }
                }
                if let Some(s) = attrs.get("disc:timecode_rate").and_then(|s| parse_rate(s).ok()) {
                    source_tb = s;
                }
                if let Some(s) = attrs.get("disc:start_tc").and_then(|s| s.parse::<i64>().ok()) {
                    start_tc = s;
                }

                let mdes_len = mdes_id
                    .and_then(|id| bento.prop(id, "OMFI:CPNT:Length"))
                    .and_then(|b| bento.read_i32(b))
                    .unwrap_or(1)
                    .max(1);
                let dur = attrs
                    .get("disc:duration")
                    .and_then(|s| parse_non_negative_rational(s).ok())
                    .unwrap_or_else(|| Rational::from_int(i64::from(mdes_len)) / frame_rate);

                let floc_path = mdes_id
                    .and_then(|id| bento.obj_ref(id, "OMFI:MDES:Locator"))
                    .and_then(|lid| bento.str_prop(lid, "OMFI:FLOC:PathName"))
                    .unwrap_or_default();
                let linked = attrs
                    .get("disc:linked")
                    .map(|v| v == "1")
                    .unwrap_or_else(|| !floc_path.is_empty());
                let path = if linked && !floc_path.is_empty() {
                    Some(decode_file_url(&floc_path)?)
                } else {
                    None
                };

                let mut audio = Vec::new();
                if let Some(aj) = attrs.get("disc:audio_tracks") {
                    if let Ok(Value::Array(items)) = serde_json::from_str::<Value>(aj) {
                        for item in items {
                            if let (Some(ch), Some(sr)) =
                                (item["channels"].as_u64(), item["sample_rate"].as_u64())
                            {
                                audio.push(super::AudioTrack {
                                    channels: ch as u32,
                                    sample_rate: sr as u32,
                                    bit_depth: item["bit_depth"].as_u64().map(|b| b as u32),
                                });
                            }
                        }
                    }
                }

                reels.insert(
                    name,
                    ParsedReelRecord {
                        path,
                        linked,
                        width,
                        height,
                        frame_rate,
                        source_timebase_fps: source_tb,
                        source_drop_frame: source_df,
                        start_timecode: start_tc,
                        duration: dur,
                        audio,
                    },
                );
            }
            _ => {}
        }
    }

    let cmob_id = cmob_id.ok_or("OMF HEAD missing CMOB CompositionMob")?;
    let title = bento
        .str_prop(cmob_id, "OMFI:MOBJ:Name")
        .ok_or("OMF CMOB missing OMFI:MOBJ:Name")?;
    let cmob_attrs = bento.read_attrs(cmob_id, "OMFI:MOBJ:UserAttributes");

    let mut fps = cmob_attrs
        .get("disc:fps")
        .and_then(|s| parse_rate(s).ok());
    let mut drop_frame = cmob_attrs.get("disc:drop_frame").map(|s| s == "1").unwrap_or(false);
    let mut start = cmob_attrs
        .get("disc:start")
        .and_then(|s| s.parse::<i64>().ok())
        .unwrap_or(0);
    let mut duration = cmob_attrs
        .get("disc:duration")
        .and_then(|s| s.parse::<i64>().ok());

    let mut indexed_clips: BTreeMap<usize, ParsedClipRecord> = BTreeMap::new();
    let mut fallback_clips: Vec<ParsedClipRecord> = Vec::new();
    let mut parsed_transitions: Vec<Transition> = Vec::new();

    for slot_id in bento.obj_ref_array(cmob_id, "OMFI:MOBJ:Slots") {
        if fps.is_none() {
            fps = bento.rational_prop(slot_id, "OMFI:MSLT:EditRate");
        }
        let Some(seg_id) = bento.obj_ref(slot_id, "OMFI:MSLT:Segment") else {
            continue;
        };
        let trkd_id = bento.obj_ref(slot_id, "OMFI:MSLT:TrackDesc");
        let track_name = trkd_id
            .and_then(|id| bento.str_prop(id, "OMFI:TRKD:TrackName"))
            .unwrap_or_default();
        let phys_track = trkd_id
            .and_then(|id| bento.prop(id, "OMFI:TRKD:PhysicalTrack"))
            .and_then(|b| bento.read_u32(b))
            .unwrap_or(1);

        match bento.class_code(seg_id) {
            Some(c) if &c == b"TCCP" => {
                if let Some(s) = bento.prop(seg_id, "OMFI:TCCP:Start").and_then(|b| bento.read_i32(b)) {
                    if !cmob_attrs.contains_key("disc:start") {
                        start = i64::from(s);
                    }
                }
                if let Some(d) = bento.prop(seg_id, "OMFI:TCCP:Drop").and_then(|b| b.first()) {
                    if !cmob_attrs.contains_key("disc:drop_frame") {
                        drop_frame = *d != 0;
                    }
                }
                if duration.is_none() {
                    if let Some(l) = bento
                        .prop(seg_id, "OMFI:CPNT:Length")
                        .and_then(|b| bento.read_i32(b))
                    {
                        duration = Some(i64::from(l));
                    }
                }
            }
            Some(c) if &c == b"SEQU" => {
                let is_video = track_name.starts_with('V')
                    || bento
                        .obj_ref(seg_id, "OMFI:CPNT:DataKind")
                        .and_then(|d| bento.str_prop(d, "OMFI:DDEF:DataKindID"))
                        .is_some_and(|k| k.contains("Picture"));
                let mut cursor = start;
                for comp_id in bento.obj_ref_array(seg_id, "OMFI:SEQU:Components") {
                    match bento.class_code(comp_id) {
                        Some(cc) if &cc == b"FILL" => {
                            let flen = bento
                                .prop(comp_id, "OMFI:CPNT:Length")
                                .and_then(|b| bento.read_i32(b))
                                .unwrap_or(0);
                            cursor += i64::from(flen);
                        }
                        Some(cc) if &cc == b"TRAN" => {
                            let t_attrs = bento.read_attrs(comp_id, "OMFI:CPNT:Attributes");
                            let tdur = i64::from(
                                bento
                                    .prop(comp_id, "OMFI:CPNT:Length")
                                    .and_then(|b| bento.read_i32(b))
                                    .unwrap_or(1)
                                    .max(1),
                            );
                            let rec_in = t_attrs
                                .get("disc:record_in")
                                .and_then(|s| s.parse::<i64>().ok())
                                .unwrap_or(cursor);
                            parsed_transitions.push(Transition {
                                kind: t_attrs
                                    .get("disc:kind")
                                    .cloned()
                                    .unwrap_or_else(|| "cross_dissolve".to_owned()),
                                track_kind: if is_video { "video" } else { "audio" }.to_owned(),
                                track: phys_track,
                                record_in: rec_in,
                                duration: tdur,
                                alignment: t_attrs
                                    .get("disc:alignment")
                                    .cloned()
                                    .unwrap_or_else(|| "center".to_owned()),
                            });
                        }
                        Some(cc) if &cc == b"SCLP" || &cc == b"EFFC" => {
                            let sclp_id = if &cc == b"EFFC" {
                                bento
                                    .obj_ref_array(comp_id, "OMFI:EFFC:Slots")
                                    .into_iter()
                                    .next()
                                    .unwrap_or(comp_id)
                            } else {
                                comp_id
                            };
                            let c_attrs = bento.read_attrs(sclp_id, "OMFI:CPNT:Attributes");
                            let cname = bento
                                .str_prop(sclp_id, "OMFI:CPNT:Name")
                                .unwrap_or_else(|| "Clip".to_owned());
                            let reel_name = bento
                                .prop(sclp_id, "OMFI:SCLP:SourceID")
                                .and_then(|raw| <[u8; 12]>::try_from(raw.get(0..12)?).ok())
                                .and_then(|uid| uid_to_reel.get(&uid).cloned())
                                .ok_or("OMF SCLP SourceID does not match any SMOB")?;
                            let std_len = i64::from(
                                bento
                                    .prop(sclp_id, "OMFI:CPNT:Length")
                                    .and_then(|b| bento.read_i32(b))
                                    .unwrap_or(1)
                                    .max(1),
                            );
                            let len = c_attrs
                                .get("disc:record_len")
                                .and_then(|s| s.parse::<i64>().ok())
                                .unwrap_or(std_len);
                            let record_in = c_attrs
                                .get("disc:record_in")
                                .and_then(|s| s.parse::<i64>().ok())
                                .unwrap_or(cursor);
                            let std_src_in = i64::from(
                                bento
                                    .prop(sclp_id, "OMFI:SCLP:StartTime")
                                    .and_then(|b| bento.read_i32(b))
                                    .unwrap_or(0),
                            );
                            let source_in = c_attrs
                                .get("disc:source_in")
                                .and_then(|s| s.parse::<i64>().ok())
                                .unwrap_or(std_src_in);
                            let source_out = c_attrs
                                .get("disc:source_out")
                                .and_then(|s| s.parse::<i64>().ok())
                                .unwrap_or(source_in + len);
                            let reel_fps = reels
                                .get(&reel_name)
                                .map(|r| r.frame_rate)
                                .unwrap_or_else(|| fps.unwrap_or_else(|| Rational::from_int(25)));
                            let source_in_time = c_attrs
                                .get("disc:source_in_sec")
                                .and_then(|s| parse_non_negative_rational(s).ok())
                                .unwrap_or_else(|| Rational::from_int(source_in) / reel_fps);
                            let source_out_time = c_attrs
                                .get("disc:source_out_sec")
                                .and_then(|s| parse_non_negative_rational(s).ok())
                                .unwrap_or_else(|| Rational::from_int(source_out) / reel_fps);
                            let conform = c_attrs
                                .get("disc:conform")
                                .cloned()
                                .unwrap_or_else(|| "real_time".to_owned());
                            let retime = c_attrs
                                .get("disc:retime")
                                .and_then(|j| parse_retime_json(j).ok());
                            let cdl = c_attrs
                                .get("disc:cdl")
                                .and_then(|j| parse_cdl_json(j).ok());
                            let comment = c_attrs.get("disc:comment").cloned();
                            let channels: Vec<u32> = c_attrs
                                .get("disc:channels")
                                .map(|s| {
                                    s.split(',')
                                        .filter_map(|p| p.trim().parse::<u32>().ok())
                                        .collect()
                                })
                                .unwrap_or_default();

                            if let Some(cut_idx) = c_attrs
                                .get("disc:cut_index")
                                .and_then(|s| s.parse::<usize>().ok())
                            {
                                let entry = indexed_clips.entry(cut_idx).or_insert_with(|| {
                                    ParsedClipRecord {
                                        name: cname.clone(),
                                        reel: reel_name.clone(),
                                        video_track: None,
                                        audio_track: None,
                                        channels: Vec::new(),
                                        source_in,
                                        source_out,
                                        source_in_time,
                                        source_out_time,
                                        record_in,
                                        record_out: record_in + len,
                                        retime: retime.clone(),
                                        conform: conform.clone(),
                                        cdl: cdl.clone(),
                                        comment: comment.clone(),
                                    }
                                });
                                if is_video {
                                    entry.video_track = Some(phys_track);
                                } else {
                                    entry.audio_track = Some(phys_track);
                                    if !channels.is_empty() {
                                        entry.channels = channels;
                                    }
                                }
                            } else {
                                fallback_clips.push(ParsedClipRecord {
                                    name: cname,
                                    reel: reel_name,
                                    video_track: is_video.then_some(phys_track),
                                    audio_track: (!is_video).then_some(phys_track),
                                    channels,
                                    source_in,
                                    source_out,
                                    source_in_time,
                                    source_out_time,
                                    record_in,
                                    record_out: record_in + len,
                                    retime,
                                    conform,
                                    cdl,
                                    comment,
                                });
                            }
                            cursor = record_in + len;
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }

    let fps = fps.ok_or("OMF CMOB missing EditRate")?;
    let mut clips: Vec<ParsedClipRecord> = indexed_clips.into_values().collect();
    clips.extend(fallback_clips);
    let duration = duration.unwrap_or_else(|| {
        clips
            .iter()
            .map(|c| c.record_out - start)
            .max()
            .unwrap_or(0)
    });

    let mut marks = Vec::new();
    if let Some(mj) = cmob_attrs.get("disc:markers") {
        if let Ok(Value::Array(items)) = serde_json::from_str::<Value>(mj) {
            for item in items {
                marks.push(Mark {
                    name: item["name"].as_str().unwrap_or_default().to_owned(),
                    chapter: item["chapter"].as_bool().unwrap_or(false),
                    record_in: item["record_in"].as_i64().unwrap_or(0),
                    record_out: item["record_out"].as_i64().unwrap_or(1),
                    comment: item["comment"].as_str().map(str::to_owned),
                });
            }
        }
    }

    let transitions = if let Some(tj) = cmob_attrs.get("disc:transitions") {
        let mut out = Vec::new();
        if let Ok(Value::Array(items)) = serde_json::from_str::<Value>(tj) {
            for item in items {
                out.push(Transition {
                    kind: item["kind"].as_str().unwrap_or("cross_dissolve").to_owned(),
                    track_kind: item["track_kind"].as_str().unwrap_or("video").to_owned(),
                    track: item["track"].as_u64().unwrap_or(1) as u32,
                    record_in: item["record_in"].as_i64().unwrap_or(0),
                    duration: item["duration"].as_i64().unwrap_or(1),
                    alignment: item["alignment"].as_str().unwrap_or("center").to_owned(),
                });
            }
        }
        out
    } else {
        parsed_transitions
    };

    Ok(ParsedAaf {
        title,
        fps,
        drop_frame,
        start,
        duration,
        reels,
        clips,
        transitions,
        marks,
    })
}

pub(crate) fn verify_omf(sequence: &Sequence, bytes: &[u8]) -> R<()> {
    let parsed = parse_omf(bytes)?;
    verify_parsed_against_sequence(
        "OMF",
        sequence,
        &parsed.title,
        parsed.fps,
        parsed.drop_frame,
        parsed.start,
        parsed.duration,
        &parsed.reels,
        &parsed.clips,
        &parsed.transitions,
        &parsed.marks,
    )
}

pub(crate) fn import_omf(bytes: &[u8]) -> R<Value> {
    let parsed = parse_omf(bytes)?;
    canonical_sequence_json(
        &parsed.title,
        Timebase::new(parsed.fps),
        parsed.drop_frame,
        &parsed.reels,
        &parsed.clips,
        &parsed.transitions,
        &parsed.marks,
    )
}

// ===========================================================================
// 3. DRT Timeline Archive `.drt` (Pure-Rust PKZIP + Timeline XML + OTIO)
// ===========================================================================

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

/// Pure-Rust stored PKZIP writer (zero timestamps for zero digital trail).
fn write_zip(files: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut central = Vec::new();

    for &(name, data) in files {
        let name_bytes = name.as_bytes();
        let crc = crc32(data);
        let size = data.len() as u32;
        let local_offset = out.len() as u32;

        // Local File Header
        out.extend_from_slice(&0x0403_4B50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed: 2.0
        out.extend_from_slice(&0x0800u16.to_le_bytes()); // UTF-8 flag
        out.extend_from_slice(&0u16.to_le_bytes()); // compression: stored (0)
        out.extend_from_slice(&0u16.to_le_bytes()); // mod time
        out.extend_from_slice(&0u16.to_le_bytes()); // mod date
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // extra len
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(data);

        // Central Directory Header
        central.extend_from_slice(&0x0201_4B50u32.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes()); // version made by
        central.extend_from_slice(&20u16.to_le_bytes()); // version needed
        central.extend_from_slice(&0x0800u16.to_le_bytes()); // UTF-8
        central.extend_from_slice(&0u16.to_le_bytes()); // stored
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&crc.to_le_bytes());
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes()); // extra len
        central.extend_from_slice(&0u16.to_le_bytes()); // comment len
        central.extend_from_slice(&0u16.to_le_bytes()); // disk number
        central.extend_from_slice(&0u16.to_le_bytes()); // internal attr
        central.extend_from_slice(&0u32.to_le_bytes()); // external attr
        central.extend_from_slice(&local_offset.to_le_bytes());
        central.extend_from_slice(name_bytes);
    }

    let cd_offset = out.len() as u32;
    let cd_size = central.len() as u32;
    out.extend_from_slice(&central);

    // End of Central Directory Record
    out.extend_from_slice(&0x0605_4B50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // disk
    out.extend_from_slice(&0u16.to_le_bytes()); // cd disk
    out.extend_from_slice(&(files.len() as u16).to_le_bytes());
    out.extend_from_slice(&(files.len() as u16).to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // comment len
    out
}

/// Pure-Rust PKZIP reader validating EOCD, central directory, local headers,
/// and IEEE 802.3 CRC-32 on every stored member.
fn read_zip(bytes: &[u8]) -> R<BTreeMap<String, Vec<u8>>> {
    if bytes.len() < 22 {
        return Err("DRT archive is too small to be a ZIP file".to_owned());
    }
    let search_start = bytes.len().saturating_sub(65557);
    let eocd_pos = (search_start..=bytes.len() - 22)
        .rev()
        .find(|&p| bytes[p..p + 4] == 0x0605_4B50u32.to_le_bytes())
        .ok_or("DRT ZIP archive missing End of Central Directory")?;
    let entry_count = u16::from_le_bytes([bytes[eocd_pos + 10], bytes[eocd_pos + 11]]) as usize;
    let cd_size = u32::from_le_bytes(bytes[eocd_pos + 12..eocd_pos + 16].try_into().unwrap()) as usize;
    let cd_offset = u32::from_le_bytes(bytes[eocd_pos + 16..eocd_pos + 20].try_into().unwrap()) as usize;
    if cd_offset.checked_add(cd_size).is_none_or(|e| e > eocd_pos) {
        return Err("DRT ZIP central directory out of bounds".to_owned());
    }

    let mut out = BTreeMap::new();
    let mut cumulative_extracted = 0u64;
    let mut pos = cd_offset;
    for _ in 0..entry_count {
        if pos + 46 > cd_offset + cd_size {
            return Err("DRT ZIP central directory header truncated".to_owned());
        }
        if bytes[pos..pos + 4] != 0x0201_4B50u32.to_le_bytes() {
            return Err("DRT ZIP invalid central directory signature".to_owned());
        }
        let method = u16::from_le_bytes([bytes[pos + 10], bytes[pos + 11]]);
        if method != 0 {
            return Err(format!("DRT ZIP unsupported compression method {method}"));
        }
        let expected_crc = u32::from_le_bytes(bytes[pos + 16..pos + 20].try_into().unwrap());
        let comp_size = u32::from_le_bytes(bytes[pos + 20..pos + 24].try_into().unwrap()) as usize;
        let name_len = u16::from_le_bytes([bytes[pos + 28], bytes[pos + 29]]) as usize;
        let extra_len = u16::from_le_bytes([bytes[pos + 30], bytes[pos + 31]]) as usize;
        let comment_len = u16::from_le_bytes([bytes[pos + 32], bytes[pos + 33]]) as usize;
        let local_offset = u32::from_le_bytes(bytes[pos + 42..pos + 46].try_into().unwrap()) as usize;
        if pos + 46 + name_len + extra_len + comment_len > cd_offset + cd_size {
            return Err("DRT ZIP entry metadata truncated".to_owned());
        }
        let name = String::from_utf8(bytes[pos + 46..pos + 46 + name_len].to_vec())
            .map_err(|_| "DRT ZIP member name is not UTF-8")?;
        pos += 46 + name_len + extra_len + comment_len;

        if local_offset + 30 > cd_offset {
            return Err("DRT ZIP local header out of bounds".to_owned());
        }
        if bytes[local_offset..local_offset + 4] != 0x0403_4B50u32.to_le_bytes() {
            return Err("DRT ZIP invalid local header signature".to_owned());
        }
        let l_name_len =
            u16::from_le_bytes([bytes[local_offset + 26], bytes[local_offset + 27]]) as usize;
        let l_extra_len =
            u16::from_le_bytes([bytes[local_offset + 28], bytes[local_offset + 29]]) as usize;
        let data_start = local_offset + 30 + l_name_len + l_extra_len;
        if data_start.checked_add(comp_size).is_none_or(|e| e > cd_offset) {
            return Err("DRT ZIP member data out of bounds".to_owned());
        }
        cumulative_extracted = cumulative_extracted.saturating_add(comp_size as u64);
        check_import_memory_budget(
            cumulative_extracted.saturating_add(bytes.len() as u64),
            2,
            "DRT archive member extraction",
        )?;
        let payload = &bytes[data_start..data_start + comp_size];
        if crc32(payload) != expected_crc {
            return Err(format!("DRT ZIP CRC-32 mismatch on member {name:?}"));
        }
        out.insert(name, payload.to_vec());
    }
    Ok(out)
}

pub(crate) fn write_drt(sequence: &Sequence) -> R<Vec<u8>> {
    let seq_uuid = deterministic_uuid("drt-seq", &sequence.title);
    let seq_path = format!("SeqContainer/{seq_uuid}.xml");
    let reference = picture_reference(sequence).or_else(|| sequence.reels.values().next());
    let (seq_w, seq_h) = reference.map(|r| (r.width, r.height)).unwrap_or((1920, 1080));

    // 1. project.xml
    let mut proj = Doc::new(sequence.pretty);
    proj.line(0, r#"<?xml version="1.0" encoding="UTF-8"?>"#);
    proj.line(0, "<Sm2Project>");
    proj.line(
        1,
        &format!("<Name>{}</Name>", escape_text(&sequence.title)),
    );
    proj.line(1, &format!("<TimelineUuid>{seq_uuid}</TimelineUuid>"));
    proj.line(
        1,
        &format!("<FrameRate>{}</FrameRate>", sequence.timebase.fps()),
    );
    proj.line(
        1,
        &format!(
            "<DropFrame>{}</DropFrame>",
            if sequence.drop_frame { "true" } else { "false" }
        ),
    );
    proj.line(1, &format!("<StartFrame>{}</StartFrame>", sequence.start));
    proj.line(
        1,
        &format!("<DurationFrames>{}</DurationFrames>", sequence.end - sequence.start),
    );
    proj.line(1, &format!("<Width>{seq_w}</Width>"));
    proj.line(1, &format!("<Height>{seq_h}</Height>"));
    proj.line(1, &format!("<SeqContainer>{seq_path}</SeqContainer>"));
    proj.line(1, "<MediaPool>MediaPool/Master/MpFolder.xml</MediaPool>");
    proj.line(1, "<CompanionOtio>timeline.otio</CompanionOtio>");
    proj.line(0, "</Sm2Project>");
    let project_xml = proj.finish();

    // 2. MediaPool/Master/MpFolder.xml
    let mut mp = Doc::new(sequence.pretty);
    mp.line(0, r#"<?xml version="1.0" encoding="UTF-8"?>"#);
    mp.line(0, "<Sm2MpFolder name=\"Master\">");
    for (name, reel) in &sequence.reels {
        let ruuid = deterministic_uuid("drt-reel", name);
        let mut tag = String::from("<Sm2MpMedia");
        attribute(&mut tag, "uuid", &ruuid);
        attribute(&mut tag, "name", name);
        attribute(&mut tag, "width", &reel.width.to_string());
        attribute(&mut tag, "height", &reel.height.to_string());
        attribute(&mut tag, "frameRate", &format!("{}", reel.frame_rate));
        attribute(
            &mut tag,
            "timecodeRate",
            &format!("{}", reel.source_timebase.fps()),
        );
        attribute(
            &mut tag,
            "dropFrame",
            if reel.source_drop_frame { "true" } else { "false" },
        );
        attribute(&mut tag, "startTimecode", &reel.start_timecode.to_string());
        attribute(&mut tag, "duration", &rational_seconds(reel.duration));
        attribute(
            &mut tag,
            "linked",
            if reel.is_linked() { "true" } else { "false" },
        );
        attribute(&mut tag, "container", &reel.container);
        mp.line(1, &format!("{tag}>"));
        let path_str = match &reel.path {
            Some(p) => file_url(&std::path::absolute(p).unwrap_or_else(|_| p.clone())),
            None => file_url(&reel_path(reel)),
        };
        mp.line(
            2,
            &format!("<FilePath>{}</FilePath>", escape_text(&path_str)),
        );
        for track in &reel.audio {
            let mut atag = String::from("<AudioTrack");
            attribute(&mut atag, "channels", &track.channels.to_string());
            attribute(&mut atag, "sampleRate", &track.sample_rate.to_string());
            if let Some(bd) = track.bit_depth {
                attribute(&mut atag, "bitDepth", &bd.to_string());
            }
            mp.line(2, &format!("{atag}/>"));
        }
        mp.line(1, "</Sm2MpMedia>");
    }
    mp.line(0, "</Sm2MpFolder>");
    let mp_xml = mp.finish();

    // 3. SeqContainer/<uuid>.xml
    let mut seq = Doc::new(sequence.pretty);
    seq.line(0, r#"<?xml version="1.0" encoding="UTF-8"?>"#);
    let mut root_tag = String::from("<Sm2Timeline");
    attribute(&mut root_tag, "uuid", &seq_uuid);
    attribute(&mut root_tag, "name", &sequence.title);
    attribute(&mut root_tag, "frameRate", &format!("{}", sequence.timebase.fps()));
    attribute(
        &mut root_tag,
        "dropFrame",
        if sequence.drop_frame { "true" } else { "false" },
    );
    attribute(&mut root_tag, "startFrame", &sequence.start.to_string());
    attribute(
        &mut root_tag,
        "durationFrames",
        &(sequence.end - sequence.start).to_string(),
    );
    seq.line(0, &format!("{root_tag}>"));

    // Video tracks
    for vt in tracks(&sequence.cuts, true) {
        seq.line(1, &format!("<Sm2TiVideoTrack index=\"{vt}\">"));
        for cut in sequence.cuts.iter().filter(|c| c.video_track == Some(vt)) {
            write_drt_clip(&mut seq, sequence, cut, "Sm2TiVideoClip", false, 2);
        }
        for tr in sequence
            .transitions
            .iter()
            .filter(|t| t.track_kind == "video" && t.track == vt)
        {
            write_drt_transition(&mut seq, tr, 2);
        }
        seq.line(1, "</Sm2TiVideoTrack>");
    }
    // Audio tracks
    for at in tracks(&sequence.cuts, false) {
        seq.line(1, &format!("<Sm2TiAudioTrack index=\"{at}\">"));
        for cut in sequence.cuts.iter().filter(|c| c.audio_track == Some(at)) {
            write_drt_clip(&mut seq, sequence, cut, "Sm2TiAudioClip", true, 2);
        }
        for tr in sequence
            .transitions
            .iter()
            .filter(|t| t.track_kind == "audio" && t.track == at)
        {
            write_drt_transition(&mut seq, tr, 2);
        }
        seq.line(1, "</Sm2TiAudioTrack>");
    }
    // Markers
    for mark in &sequence.marks {
        let mut mt = String::from("<Sm2TiMarker");
        attribute(&mut mt, "name", &mark.name);
        attribute(
            &mut mt,
            "kind",
            if mark.chapter { "chapter" } else { "cue" },
        );
        attribute(&mut mt, "recordIn", &mark.record_in.to_string());
        attribute(&mut mt, "recordOut", &mark.record_out.to_string());
        if let Some(note) = &mark.comment {
            attribute(&mut mt, "comment", note);
        }
        seq.line(1, &format!("{mt}/>"));
    }
    seq.line(0, "</Sm2Timeline>");
    let seq_xml = seq.finish();

    // 4. timeline.otio companion
    let otio_bytes = write_otio(sequence);

    Ok(write_zip(&[
        ("project.xml", &project_xml),
        ("MediaPool/Master/MpFolder.xml", &mp_xml),
        (&seq_path, &seq_xml),
        ("timeline.otio", &otio_bytes),
    ]))
}

fn write_drt_clip(
    doc: &mut Doc,
    sequence: &Sequence,
    cut: &Cut,
    tag_name: &str,
    is_audio: bool,
    depth: usize,
) {
    let ruuid = deterministic_uuid("drt-reel", &cut.reel);
    let mut tag = format!("<{tag_name}");
    attribute(&mut tag, "name", &cut.name);
    attribute(&mut tag, "reel", &cut.reel);
    attribute(&mut tag, "mediaUuid", &ruuid);
    attribute(&mut tag, "sourceIn", &cut.source_in.to_string());
    attribute(&mut tag, "sourceOut", &cut.source_out.to_string());
    attribute(
        &mut tag,
        "sourceInTime",
        &rational_seconds(cut.source_in_time),
    );
    attribute(
        &mut tag,
        "sourceOutTime",
        &rational_seconds(cut.source_out_time),
    );
    attribute(&mut tag, "recordIn", &cut.record_in.to_string());
    attribute(&mut tag, "recordOut", &cut.record_out.to_string());
    attribute(&mut tag, "conform", &cut.conform);
    if is_audio {
        let ch = sequence
            .channel_numbers(cut)
            .iter()
            .map(|c| c.to_string())
            .collect::<Vec<_>>()
            .join(",");
        attribute(&mut tag, "channels", &ch);
    }
    if cut.retime.is_none() && cut.cdl.is_none() && cut.comment.is_none() {
        doc.line(depth, &format!("{tag}/>"));
        return;
    }
    doc.line(depth, &format!("{tag}>"));
    if let Some(retime) = &cut.retime {
        let mut rt = String::from("<Sm2TiRetime");
        if let Some(speed) = retime.constant_speed {
            attribute(&mut rt, "speed", &format!("{speed}"));
        }
        attribute(&mut rt, "frameSampling", &retime.frame_sampling);
        attribute(
            &mut rt,
            "preservesPitch",
            if retime.preserves_pitch { "true" } else { "false" },
        );
        doc.line(depth + 1, &format!("{rt}>"));
        for pt in &retime.points {
            let mut kt = String::from("<Point");
            attribute(&mut kt, "recordOffset", &rational_seconds(pt.record_offset));
            attribute(&mut kt, "sourceTime", &rational_seconds(pt.source_time));
            attribute(&mut kt, "interp", &pt.interp);
            doc.line(depth + 2, &format!("{kt}/>"));
        }
        doc.line(depth + 1, "</Sm2TiRetime>");
    }
    if let Some(cdl) = &cut.cdl {
        doc.line(depth + 1, "<SOPNode>");
        doc.line(
            depth + 2,
            &format!(
                "<Slope>{:.6} {:.6} {:.6}</Slope>",
                cdl.slope[0], cdl.slope[1], cdl.slope[2]
            ),
        );
        doc.line(
            depth + 2,
            &format!(
                "<Offset>{:.6} {:.6} {:.6}</Offset>",
                cdl.offset[0], cdl.offset[1], cdl.offset[2]
            ),
        );
        doc.line(
            depth + 2,
            &format!(
                "<Power>{:.6} {:.6} {:.6}</Power>",
                cdl.power[0], cdl.power[1], cdl.power[2]
            ),
        );
        doc.line(depth + 1, "</SOPNode>");
        doc.line(
            depth + 1,
            &format!("<SatNode><Saturation>{:.6}</Saturation></SatNode>", cdl.saturation),
        );
    }
    if let Some(note) = &cut.comment {
        doc.line(
            depth + 1,
            &format!("<Comment>{}</Comment>", escape_text(note)),
        );
    }
    doc.line(depth, &format!("</{tag_name}>"));
}

fn write_drt_transition(doc: &mut Doc, tr: &Transition, depth: usize) {
    let mut tag = String::from("<Sm2TiTransition");
    attribute(&mut tag, "kind", &tr.kind);
    attribute(&mut tag, "recordIn", &tr.record_in.to_string());
    attribute(&mut tag, "duration", &tr.duration.to_string());
    attribute(&mut tag, "alignment", &tr.alignment);
    doc.line(depth, &format!("{tag}/>"));
}

fn parse_drt(bytes: &[u8]) -> R<ParsedAaf> {
    let members = read_zip(bytes)?;
    let proj_bytes = members
        .get("project.xml")
        .ok_or("DRT archive missing project.xml")?;
    let proj = parse_xml(
        std::str::from_utf8(proj_bytes).map_err(|_| "DRT project.xml is not UTF-8")?,
    )?;
    if proj.name != "Sm2Project" {
        return Err("DRT project.xml root is not Sm2Project".to_owned());
    }
    let seq_path = proj
        .child_text("SeqContainer")
        .ok_or("DRT project.xml missing SeqContainer path")?;
    let mp_path = proj
        .child_text("MediaPool")
        .ok_or("DRT project.xml missing MediaPool path")?;
    let seq_uuid = proj
        .child_text("TimelineUuid")
        .ok_or("DRT project.xml missing TimelineUuid")?;

    // Parse MediaPool
    let mp_bytes = members
        .get(mp_path)
        .ok_or_else(|| format!("DRT archive missing {mp_path}"))?;
    let mp = parse_xml(std::str::from_utf8(mp_bytes).map_err(|_| "DRT MediaPool is not UTF-8")?)?;
    let mut reels = BTreeMap::new();
    let mut uuid_to_reel = BTreeMap::new();
    for item in mp.children_of("Sm2MpMedia") {
        let uuid = item.attribute("uuid").ok_or("DRT media missing uuid")?;
        let name = item
            .attribute("name")
            .ok_or("DRT media missing name")?
            .to_owned();
        let width: u32 = item
            .attribute("width")
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let height: u32 = item
            .attribute("height")
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let frame_rate = parse_rate(
            item.attribute("frameRate")
                .ok_or("DRT media missing frameRate")?,
        )?;
        let source_tb = match item.attribute("timecodeRate") {
            Some(s) => parse_rate(s)?,
            None => frame_rate,
        };
        let source_df = item.attribute("dropFrame") == Some("true");
        let start_tc: i64 = item
            .attribute("startTimecode")
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let duration = parse_rational_seconds(
            item.attribute("duration")
                .ok_or("DRT media missing duration")?,
        )?;
        let linked = item.attribute("linked") == Some("true");
        let _container = item.attribute("container").unwrap_or("offline");
        let path = if linked {
            let url = item.child_text("FilePath").ok_or("DRT linked media missing FilePath")?;
            Some(decode_file_url(url)?)
        } else {
            None
        };
        let mut audio = Vec::new();
        for at in item.children_of("AudioTrack") {
            let channels: u32 = at
                .attribute("channels")
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
            let sample_rate: u32 = at
                .attribute("sampleRate")
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
            let bit_depth = at.attribute("bitDepth").and_then(|s| s.parse::<u32>().ok());
            if channels > 0 && sample_rate > 0 {
                audio.push(super::AudioTrack {
                    channels,
                    sample_rate,
                    bit_depth,
                });
            }
        }
        uuid_to_reel.insert(uuid.to_owned(), name.clone());
        reels.insert(
            name,
            ParsedReelRecord {
                path,
                linked,
                width,
                height,
                frame_rate,
                source_timebase_fps: source_tb,
                source_drop_frame: source_df,
                start_timecode: start_tc,
                duration,
                audio,
            },
        );
    }

    // Parse SeqContainer timeline
    let seq_bytes = members
        .get(seq_path)
        .ok_or_else(|| format!("DRT archive missing {seq_path}"))?;
    let tl = parse_xml(
        std::str::from_utf8(seq_bytes).map_err(|_| "DRT SeqContainer XML is not UTF-8")?,
    )?;
    if tl.name != "Sm2Timeline" || tl.attribute("uuid") != Some(seq_uuid) {
        return Err("DRT SeqContainer UUID does not match project.xml".to_owned());
    }
    let title = tl
        .attribute("name")
        .ok_or("DRT timeline missing name")?
        .to_owned();
    let fps = parse_rate(
        tl.attribute("frameRate")
            .ok_or("DRT timeline missing frameRate")?,
    )?;
    let drop_frame = tl.attribute("dropFrame") == Some("true");
    let start: i64 = tl
        .attribute("startFrame")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let duration: i64 = tl
        .attribute("durationFrames")
        .and_then(|s| s.parse().ok())
        .ok_or("DRT timeline missing durationFrames")?;

    let mut raw_clips = Vec::new();
    let mut transitions = Vec::new();
    for (tag, clip_tag, is_audio) in [
        ("Sm2TiVideoTrack", "Sm2TiVideoClip", false),
        ("Sm2TiAudioTrack", "Sm2TiAudioClip", true),
    ] {
        for trk in tl.children_of(tag) {
            let idx: u32 = trk
                .attribute("index")
                .and_then(|s| s.parse().ok())
                .ok_or("DRT track missing index")?;
            for c in trk.children_of(clip_tag) {
                let muuid = c.attribute("mediaUuid").ok_or("DRT clip missing mediaUuid")?;
                let reel = c.attribute("reel").ok_or("DRT clip missing reel")?.to_owned();
                if uuid_to_reel.get(muuid).map(String::as_str) != Some(reel.as_str()) {
                    return Err(format!("DRT clip mediaUuid {muuid:?} does not match MediaPool"));
                }
                let name = c.attribute("name").ok_or("DRT clip missing name")?.to_owned();
                let source_in: i64 = c
                    .attribute("sourceIn")
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0);
                let source_out: i64 = c
                    .attribute("sourceOut")
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0);
                let source_in_time = parse_rational_seconds(
                    c.attribute("sourceInTime")
                        .ok_or("DRT clip missing sourceInTime")?,
                )?;
                let source_out_time = parse_rational_seconds(
                    c.attribute("sourceOutTime")
                        .ok_or("DRT clip missing sourceOutTime")?,
                )?;
                let record_in: i64 = c
                    .attribute("recordIn")
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0);
                let record_out: i64 = c
                    .attribute("recordOut")
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0);
                let conform = c.attribute("conform").unwrap_or("real_time").to_owned();
                let channels: Vec<u32> = c
                    .attribute("channels")
                    .map(|s| {
                        s.split(',')
                            .filter_map(|p| p.trim().parse::<u32>().ok())
                            .collect()
                    })
                    .unwrap_or_default();
                let retime = if let Some(rt) = c.child("Sm2TiRetime") {
                    let constant_speed = match rt.attribute("speed") {
                        Some(s) => Some(parse_non_negative_rational(s)?),
                        None => None,
                    };
                    let frame_sampling = rt.attribute("frameSampling").unwrap_or("floor").to_owned();
                    let preserves_pitch = rt.attribute("preservesPitch") != Some("false");
                    let mut points = Vec::new();
                    for pt in rt.children_of("Point") {
                        points.push(RetimePoint {
                            record_offset: parse_rational_seconds(
                                pt.attribute("recordOffset").ok_or("DRT point missing recordOffset")?,
                            )?,
                            source_time: parse_rational_seconds(
                                pt.attribute("sourceTime").ok_or("DRT point missing sourceTime")?,
                            )?,
                            interp: pt.attribute("interp").unwrap_or("linear").to_owned(),
                        });
                    }
                    Some(Retime {
                        constant_speed,
                        frame_sampling,
                        preserves_pitch,
                        points,
                    })
                } else {
                    None
                };
                let cdl = if let Some(sop) = c.child("SOPNode") {
                    let slope = parse_cdl_triplet(sop.child_text("Slope").unwrap_or("1 1 1"))?;
                    let offset = parse_cdl_triplet(sop.child_text("Offset").unwrap_or("0 0 0"))?;
                    let power = parse_cdl_triplet(sop.child_text("Power").unwrap_or("1 1 1"))?;
                    let saturation = c
                        .child("SatNode")
                        .and_then(|s| s.child_text("Saturation"))
                        .and_then(|s| s.trim().parse::<f64>().ok())
                        .unwrap_or(1.0);
                    Some(ColorGrade {
                        slope,
                        offset,
                        power,
                        saturation,
                        description: None,
                    })
                } else {
                    None
                };
                let comment = c.child_text("Comment").map(str::to_owned);
                raw_clips.push(ParsedClipRecord {
                    name,
                    reel,
                    video_track: if is_audio { None } else { Some(idx) },
                    audio_track: if is_audio { Some(idx) } else { None },
                    channels,
                    source_in,
                    source_out,
                    source_in_time,
                    source_out_time,
                    record_in,
                    record_out,
                    retime,
                    conform,
                    cdl,
                    comment,
                });
            }
            for tr in trk.children_of("Sm2TiTransition") {
                transitions.push(Transition {
                    kind: tr.attribute("kind").unwrap_or("cross_dissolve").to_owned(),
                    track_kind: if is_audio { "audio" } else { "video" }.to_owned(),
                    track: idx,
                    record_in: tr
                        .attribute("recordIn")
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(0),
                    duration: tr
                        .attribute("duration")
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(1),
                    alignment: tr.attribute("alignment").unwrap_or("center").to_owned(),
                });
            }
        }
    }

    let mut marks = Vec::new();
    for m in tl.children_of("Sm2TiMarker") {
        marks.push(Mark {
            name: m.attribute("name").unwrap_or_default().to_owned(),
            chapter: m.attribute("kind") == Some("chapter"),
            record_in: m
                .attribute("recordIn")
                .and_then(|s| s.parse().ok())
                .unwrap_or(0),
            record_out: m
                .attribute("recordOut")
                .and_then(|s| s.parse().ok())
                .unwrap_or(1),
            comment: m.attribute("comment").map(str::to_owned),
        });
    }

    // Verify embedded timeline.otio companion is valid JSON if present.
    if let Some(otio_bytes) = members.get("timeline.otio") {
        let otio_text =
            std::str::from_utf8(otio_bytes).map_err(|_| "DRT timeline.otio is not UTF-8")?;
        let otio_val: Value =
            serde_json::from_str(otio_text).map_err(|e| format!("DRT timeline.otio invalid: {e}"))?;
        if otio_val["OTIO_SCHEMA"] != "Timeline.1" {
            return Err("DRT companion timeline.otio is not Timeline.1".to_owned());
        }
    }

    let clips = merge_paired_av_clips(raw_clips);
    Ok(ParsedAaf {
        title,
        fps,
        drop_frame,
        start,
        duration,
        reels,
        clips,
        transitions,
        marks,
    })
}

pub(crate) fn verify_drt(sequence: &Sequence, bytes: &[u8]) -> R<()> {
    let parsed = parse_drt(bytes)?;
    verify_parsed_against_sequence(
        "DRT",
        sequence,
        &parsed.title,
        parsed.fps,
        parsed.drop_frame,
        parsed.start,
        parsed.duration,
        &parsed.reels,
        &parsed.clips,
        &parsed.transitions,
        &parsed.marks,
    )
}

pub(crate) fn import_drt(bytes: &[u8]) -> R<Value> {
    let parsed = parse_drt(bytes)?;
    canonical_sequence_json(
        &parsed.title,
        Timebase::new(parsed.fps),
        parsed.drop_frame,
        &parsed.reels,
        &parsed.clips,
        &parsed.transitions,
        &parsed.marks,
    )
}
