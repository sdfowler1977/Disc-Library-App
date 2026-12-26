//! End-to-end coverage for the `metadata_tag_editor` operation.
//!
//! Every container family gets a real-byte fixture: WAV LIST/INFO, FLAC
//! STREAMINFO/VORBIS_COMMENT/PADDING, MP3 ID3v2.4 + MPEG sync + ID3v1, the
//! MP4 family (ftyp/free/moov/udta/ilst with a stco chunk offset that must
//! move when moov grows) and Matroska/WebM EBML with SeekHead and Cues whose
//! positions must re-base. The tests also cover the JSON and NFO sidecars,
//! the R5 spoofing rejections with zero output bytes, the CLI surface and the
//! served MCP surface.

use disc_library::metadata_tag_editor::operation;
use serde_json::{json, Value as V};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, UNIX_EPOCH};

// ---------------------------------------------------------------------------
// Scratch space and operation helpers
// ---------------------------------------------------------------------------

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);
static BUDGET_LOCK: std::sync::RwLock<()> = std::sync::RwLock::new(());

fn scratch(label: &str) -> PathBuf {
    let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
    let path = std::env::temp_dir()
        .join("metadata-tag-editor-e2e-scratch")
        .join(format!("{label}-{}-{seq}", std::process::id()));
    fs::create_dir_all(&path).expect("the scratch folder is created");
    path
}

fn op_ok(input: V) -> V {
    let _guard = BUDGET_LOCK.read().unwrap_or_else(|e| e.into_inner());
    operation(&input).unwrap_or_else(|error| panic!("the operation succeeds: {error} for {input}"))
}

fn op_err(input: V) -> String {
    let _guard = BUDGET_LOCK.read().unwrap_or_else(|e| e.into_inner());
    match operation(&input) {
        Ok(value) => panic!("the operation must fail: {value} for {input}"),
        Err(text) => text,
    }
}

fn write_file(path: &Path, bytes: &[u8]) {
    fs::write(path, bytes).unwrap_or_else(|error| panic!("{} is written: {error}", path.display()));
}

fn read_file(path: &Path) -> Vec<u8> {
    fs::read(path).unwrap_or_else(|error| panic!("{} is readable: {error}", path.display()))
}

// ---------------------------------------------------------------------------
// WAV fixture
// ---------------------------------------------------------------------------

fn wav_audio() -> Vec<u8> {
    (0..80).map(|index| (index * 7 % 251) as u8).collect()
}

fn wav_fixture() -> Vec<u8> {
    let mut info = Vec::new();
    info.extend_from_slice(b"INFO");
    info.extend_from_slice(b"INAM");
    info.extend_from_slice(&10u32.to_le_bytes());
    info.extend_from_slice(b"Old Title");
    info.push(0);
    info.extend_from_slice(b"IART");
    info.extend_from_slice(&10u32.to_le_bytes());
    info.extend_from_slice(b"Old Artist");
    let audio = wav_audio();
    let mut out = b"RIFF".to_vec();
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&[1u8, 0, 1, 0]);
    out.extend_from_slice(&8000u32.to_le_bytes());
    out.extend_from_slice(&16000u32.to_le_bytes());
    out.extend_from_slice(&[2u8, 0, 16, 0]);
    out.extend_from_slice(b"LIST");
    out.extend_from_slice(&(info.len() as u32).to_le_bytes());
    out.extend_from_slice(&info);
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(audio.len() as u32).to_le_bytes());
    out.extend_from_slice(&audio);
    let size = out.len() as u32 - 8;
    out[4..8].copy_from_slice(&size.to_le_bytes());
    out
}

fn wav_data_payload(bytes: &[u8]) -> Vec<u8> {
    let mut pos = 12;
    while pos + 8 <= bytes.len() {
        let ty = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        if ty == b"data" {
            return bytes[pos + 8..pos + 8 + size].to_vec();
        }
        pos += 8 + size + (size % 2);
    }
    panic!("the WAV fixture carries a data chunk");
}

// ---------------------------------------------------------------------------
// FLAC fixture
// ---------------------------------------------------------------------------

fn flac_block(ty: u8, last: bool, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + payload.len());
    out.push((last as u8) << 7 | ty);
    let len = payload.len();
    out.extend_from_slice(&[
        ((len >> 16) & 0xFF) as u8,
        ((len >> 8) & 0xFF) as u8,
        (len & 0xFF) as u8,
    ]);
    out.extend_from_slice(payload);
    out
}

fn flac_audio() -> Vec<u8> {
    (0..64).map(|index| (index * 13 % 251) as u8).collect()
}

fn flac_fixture_with(entries: &[(&str, &str)]) -> Vec<u8> {
    let vendor = b"";
    let mut vc = Vec::new();
    vc.extend_from_slice(&(vendor.len() as u32).to_le_bytes());
    vc.extend_from_slice(vendor);
    vc.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for &(name, value) in entries {
        let text = format!("{name}={value}");
        vc.extend_from_slice(&(text.len() as u32).to_le_bytes());
        vc.extend_from_slice(text.as_bytes());
    }
    let audio = flac_audio();
    let mut out = b"fLaC".to_vec();
    out.extend_from_slice(&flac_block(0, false, &vec![0u8; 34]));
    out.extend_from_slice(&flac_block(4, false, &vc));
    out.extend_from_slice(&flac_block(1, true, &[0u8; 8]));
    out.extend_from_slice(&audio);
    out
}

fn flac_fixture() -> Vec<u8> {
    flac_fixture_with(&[
        ("TITLE", "Old Song"),
        ("ARTIST", "Old Artist"),
        ("REPLAYGAIN_TRACK_GAIN", "-3.0 dB"),
    ])
}

fn flac_vc_entries(bytes: &[u8]) -> Vec<(String, String)> {
    assert_eq!(&bytes[0..4], b"fLaC");
    let mut pos = 4;
    loop {
        let header = bytes[pos];
        let last = header & 0x80 != 0;
        let ty = header & 0x7F;
        let size = ((bytes[pos + 1] as usize) << 16)
            | ((bytes[pos + 2] as usize) << 8)
            | bytes[pos + 3] as usize;
        let payload = &bytes[pos + 4..pos + 4 + size];
        if ty == 4 {
            let vendor_len =
                u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]) as usize;
            let mut cursor = 4 + vendor_len;
            let count = u32::from_le_bytes([
                payload[cursor],
                payload[cursor + 1],
                payload[cursor + 2],
                payload[cursor + 3],
            ]) as usize;
            cursor += 4;
            let mut entries = Vec::new();
            for _ in 0..count {
                let len = u32::from_le_bytes([
                    payload[cursor],
                    payload[cursor + 1],
                    payload[cursor + 2],
                    payload[cursor + 3],
                ]) as usize;
                cursor += 4;
                let text = String::from_utf8(payload[cursor..cursor + len].to_vec()).unwrap();
                cursor += len;
                let (name, value) = text.split_once('=').expect("K=V entries");
                entries.push((name.to_owned(), value.to_owned()));
            }
            return entries;
        }
        pos += 4 + size;
        if last {
            break;
        }
    }
    panic!("the FLAC fixture carries a VORBIS_COMMENT block");
}

fn flac_audio_tail(bytes: &[u8]) -> Vec<u8> {
    let mut pos = 4;
    loop {
        let header = bytes[pos];
        let last = header & 0x80 != 0;
        let size = ((bytes[pos + 1] as usize) << 16)
            | ((bytes[pos + 2] as usize) << 8)
            | bytes[pos + 3] as usize;
        pos += 4 + size;
        if last {
            break;
        }
    }
    bytes[pos..].to_vec()
}

// ---------------------------------------------------------------------------
// MP3 fixture
// ---------------------------------------------------------------------------

fn synchsafe(len: usize) -> [u8; 4] {
    [
        ((len >> 21) & 0x7F) as u8,
        ((len >> 14) & 0x7F) as u8,
        ((len >> 7) & 0x7F) as u8,
        (len & 0x7F) as u8,
    ]
}

fn id3_frame(id: &str, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(10 + payload.len());
    out.extend_from_slice(id.as_bytes());
    out.extend_from_slice(&synchsafe(payload.len()));
    out.extend_from_slice(&[0, 0]);
    out.extend_from_slice(payload);
    out
}

fn mp3_audio() -> Vec<u8> {
    // Three MPEG-1 Layer III frames at 128 kbit/s and 44.1 kHz: the header
    // names the bit rate and the sample rate, and every frame is
    // 144 * 128000 / 44100 = 417 bytes long.
    let header = [0xFFu8, 0xFB, 0x90, 0x00];
    let mut audio = Vec::new();
    for frame in 0..3u32 {
        audio.extend_from_slice(&header);
        audio.extend((0..413u32).map(|index| ((index + frame) * 7 % 251) as u8));
    }
    audio
}

fn mp3_fixture() -> Vec<u8> {
    let title_payload: Vec<u8> = {
        let mut payload = vec![3u8];
        payload.extend_from_slice(b"Old Song");
        payload
    };
    let artist_payload: Vec<u8> = {
        let mut payload = vec![3u8];
        payload.extend_from_slice(b"Old Artist");
        payload
    };
    let mut body = Vec::new();
    body.extend_from_slice(&id3_frame("TIT2", &title_payload));
    body.extend_from_slice(&id3_frame("TPE1", &artist_payload));
    body.extend_from_slice(&id3_frame("MCDI", &[0, 1, 2, 3]));
    let mut out = b"ID3".to_vec();
    out.push(4);
    out.push(0);
    out.push(0);
    out.extend_from_slice(&synchsafe(body.len()));
    out.extend_from_slice(&body);
    let audio = mp3_audio();
    out.extend_from_slice(&audio);
    let mut trailer = b"TAG".to_vec();
    trailer.extend_from_slice(&[0u8; 125]);
    out.extend_from_slice(&trailer);
    out
}

fn mp3_frames(bytes: &[u8]) -> Vec<(String, Vec<u8>)> {
    assert_eq!(&bytes[0..3], b"ID3");
    assert_eq!(bytes[5], 0, "the fixture writes unsynchronised-free frames");
    let size = ((bytes[6] as usize & 0x7F) << 21)
        | ((bytes[7] as usize & 0x7F) << 14)
        | ((bytes[8] as usize & 0x7F) << 7)
        | (bytes[9] as usize & 0x7F);
    let mut pos = 10;
    let end = 10 + size;
    let mut frames = Vec::new();
    while pos + 10 <= end {
        let id = String::from_utf8(bytes[pos..pos + 4].to_vec()).unwrap();
        let frame_size = ((bytes[pos + 4] as usize & 0x7F) << 21)
            | ((bytes[pos + 5] as usize & 0x7F) << 14)
            | ((bytes[pos + 6] as usize & 0x7F) << 7)
            | (bytes[pos + 7] as usize & 0x7F);
        let payload = bytes[pos + 10..pos + 10 + frame_size].to_vec();
        frames.push((id, payload));
        pos += 10 + frame_size;
    }
    frames
}

fn mp3_id3v1_trailer(bytes: &[u8]) -> Vec<u8> {
    assert!(bytes.len() >= 128);
    let trailer = &bytes[bytes.len() - 128..];
    assert_eq!(&trailer[0..3], b"TAG");
    trailer.to_vec()
}

// ---------------------------------------------------------------------------
// MP4 fixture
// ---------------------------------------------------------------------------

fn mp4_box(ty: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + payload.len());
    out.extend_from_slice(&((8 + payload.len()) as u32).to_be_bytes());
    out.extend_from_slice(ty);
    out.extend_from_slice(payload);
    out
}

fn mp4_full_box(ty: &[u8; 4], version: u8, flags: u32, payload: &[u8]) -> Vec<u8> {
    let mut body = Vec::with_capacity(4 + payload.len());
    body.push(version);
    body.extend_from_slice(&flags.to_be_bytes()[1..]);
    body.extend_from_slice(payload);
    mp4_box(ty, &body)
}

fn mp4_text_item(ty: &[u8; 4], text: &str) -> Vec<u8> {
    let mut body = vec![0u8; 4];
    body.extend_from_slice(text.as_bytes());
    mp4_box(ty, &mp4_full_box(b"data", 0, 1, &body))
}

fn mp4_trkn_item(track: u16, total: u16) -> Vec<u8> {
    // The track item carries the binary type, the locale, two reserved bytes,
    // the track number, the total and two more reserved bytes, the way the
    // common writers lay it out.
    let mut body = Vec::new();
    body.extend_from_slice(&[0u8; 4]);
    body.extend_from_slice(&[0u8; 2]);
    body.extend_from_slice(&track.to_be_bytes());
    body.extend_from_slice(&total.to_be_bytes());
    body.extend_from_slice(&[0u8; 2]);
    mp4_box(b"trkn", &mp4_full_box(b"data", 0, 0, &body))
}

fn mp4_audio() -> Vec<u8> {
    (0..160).map(|index| (index * 11 % 251) as u8).collect()
}

struct Mp4Box {
    ty: [u8; 4],
    start: usize,
    end: usize,
}

fn mp4_boxes(buf: &[u8], lo: usize, hi: usize) -> Vec<Mp4Box> {
    let mut out = Vec::new();
    let mut pos = lo;
    while pos + 8 <= hi {
        let size =
            u32::from_be_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]) as usize;
        let ty = [buf[pos + 4], buf[pos + 5], buf[pos + 6], buf[pos + 7]];
        assert!(
            size >= 8 && pos + size <= hi,
            "the {} box fits",
            String::from_utf8_lossy(&ty)
        );
        out.push(Mp4Box {
            ty,
            start: pos,
            end: pos + size,
        });
        pos += size;
    }
    assert_eq!(pos, hi, "no trailing bytes");
    out
}

fn mp4_child(buf: &[u8], span: &Mp4Box, ty: &[u8; 4]) -> Option<Mp4Box> {
    mp4_boxes(buf, span.start + 8, span.end)
        .into_iter()
        .find(|child| child.ty == *ty)
}

fn mp4_find(buf: &[u8], lo: usize, hi: usize, ty: [u8; 4]) -> Option<Mp4Box> {
    mp4_boxes(buf, lo, hi)
        .into_iter()
        .find(|child| child.ty == ty)
}

fn stco_entries(buf: &[u8]) -> Vec<u32> {
    let moov = mp4_find(buf, 0, buf.len(), *b"moov").expect("the moov box");
    let mut entries = Vec::new();
    for trak in mp4_boxes(buf, moov.start + 8, moov.end)
        .into_iter()
        .filter(|child| child.ty == *b"trak")
    {
        let mdia = mp4_child(buf, &trak, b"mdia").expect("the mdia box");
        let minf = mp4_child(buf, &mdia, b"minf").expect("the minf box");
        let stbl = mp4_child(buf, &minf, b"stbl").expect("the stbl box");
        let stco = mp4_child(buf, &stbl, b"stco").expect("the stco box");
        let payload = &buf[stco.start + 12..stco.end];
        let count = u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]) as usize;
        for index in 0..count {
            let at = 4 + index * 4;
            entries.push(u32::from_be_bytes([
                payload[at],
                payload[at + 1],
                payload[at + 2],
                payload[at + 3],
            ]));
        }
    }
    entries
}

fn mp4_ilst_items(buf: &[u8]) -> Vec<([u8; 4], Vec<u8>)> {
    let moov = mp4_find(buf, 0, buf.len(), *b"moov").expect("the moov box");
    let udta = mp4_child(buf, &moov, b"udta").expect("the udta box");
    let meta = mp4_child(buf, &udta, b"meta").expect("the meta box");
    // meta is a full box, so its children begin after the 4-byte version/flags.
    let ilst = match mp4_boxes(buf, meta.start + 12, meta.end)
        .into_iter()
        .find(|child| child.ty == *b"ilst")
    {
        Some(ilst) => ilst,
        None => return Vec::new(),
    };
    mp4_boxes(buf, ilst.start + 8, ilst.end)
        .into_iter()
        .map(|item| {
            let data = mp4_child(buf, &item, b"data").expect("the data box");
            let payload = &buf[data.start + 12..data.end];
            (item.ty, payload.to_vec())
        })
        .collect()
}

fn mp4_fixture(major: &[u8; 4]) -> Vec<u8> {
    let ftyp_payload = {
        let mut payload = Vec::new();
        payload.extend_from_slice(major);
        payload.extend_from_slice(&0u32.to_be_bytes());
        payload.extend_from_slice(b"isom");
        payload.extend_from_slice(b"mp41");
        payload
    };
    let ftyp = mp4_box(b"ftyp", &ftyp_payload);
    let free = mp4_box(b"free", &[7u8; 8]);
    let mvhd = mp4_full_box(b"mvhd", 0, 0, &[0u8; 20]);
    let stco = mp4_full_box(
        b"stco",
        0,
        0,
        &[
            0, 0, 0, 2, // two entries, patched once the layout is known
            0, 0, 0, 0, 0, 0, 0, 0,
        ],
    );
    let stbl = mp4_box(b"stbl", &stco);
    let minf = mp4_box(b"minf", &stbl);
    let mdia = mp4_box(b"mdia", &minf);
    let trak = mp4_box(b"trak", &mdia);
    let hdlr = mp4_full_box(
        b"hdlr",
        0,
        0,
        &[0u8, 0, 0, 0]
            .iter()
            .copied()
            .chain(b"mdir".iter().copied())
            .chain([0u8; 12].iter().copied())
            .chain([0u8].iter().copied())
            .collect::<Vec<u8>>(),
    );
    let ilst = mp4_box(b"ilst", &{
        let mut items = Vec::new();
        items.extend_from_slice(&mp4_text_item(b"\xa9nam", "Old Song"));
        items.extend_from_slice(&mp4_trkn_item(3, 12));
        items.extend_from_slice(&mp4_text_item(b"\xa9too", "Test Tool"));
        items.extend_from_slice(&mp4_text_item(b"xtra", "Custom Value"));
        items
    });
    let meta = mp4_full_box(b"meta", 0, 0, &{
        let mut body = Vec::new();
        body.extend_from_slice(&hdlr);
        body.extend_from_slice(&ilst);
        body
    });
    let udta = mp4_box(b"udta", &meta);
    let moov_payload = {
        let mut payload = Vec::new();
        payload.extend_from_slice(&mvhd);
        payload.extend_from_slice(&trak);
        payload.extend_from_slice(&udta);
        payload
    };
    let mut moov = mp4_box(b"moov", &moov_payload);
    // Patch the stco entries: one points into the mdat payload (it must move
    // with moov), the other into the free box before moov (it must not).
    let mdat_payload_offset = ftyp.len() + free.len() + moov.len() + 8;
    let free_mid = ftyp.len() + 4;
    let moov_top = ftyp.len() + free.len();
    let stco_abs = {
        let moov_body = mp4_boxes(&moov, 8, moov.len());
        let trak = moov_body
            .iter()
            .find(|child| child.ty == *b"trak")
            .expect("trak");
        let mdia = mp4_child(&moov, trak, b"mdia").expect("mdia");
        let minf = mp4_child(&moov, &mdia, b"minf").expect("minf");
        let stbl = mp4_child(&moov, &minf, b"stbl").expect("stbl");
        let stco = mp4_child(&moov, &stbl, b"stco").expect("stco");
        moov_top + stco.start + 16
    };
    moov[stco_abs - moov_top..stco_abs - moov_top + 4]
        .copy_from_slice(&(mdat_payload_offset as u32).to_be_bytes());
    moov[stco_abs - moov_top + 4..stco_abs - moov_top + 8]
        .copy_from_slice(&(free_mid as u32).to_be_bytes());
    let mdat = mp4_box(b"mdat", &mp4_audio());
    let mut out = ftyp;
    out.extend_from_slice(&free);
    out.extend_from_slice(&moov);
    out.extend_from_slice(&mdat);
    out
}

// ---------------------------------------------------------------------------
// Matroska / WebM fixture
// ---------------------------------------------------------------------------

const EBML_ID: u32 = 0x1A45_DFA3;
const SEGMENT_ID: u32 = 0x1853_8067;
const DOCTYPE_ID: u32 = 0x4282;
const TAGS_ID: u32 = 0x1254_C367;
const TAG_ID: u32 = 0x7373;
const TARGETS_ID: u32 = 0x63C0;
const TARGET_TYPE_VALUE_ID: u32 = 0x68CA;
const TAG_TRACK_UID_ID: u32 = 0x63C5;
const TAG_EDITION_UID_ID: u32 = 0x63C9;
const TAG_CHAPTER_UID_ID: u32 = 0x63C4;
const TAG_ATTACHMENT_UID_ID: u32 = 0x63C6;
const SIMPLE_TAG_ID: u32 = 0x67C8;
const TAG_NAME_ID: u32 = 0x45A3;
const TAG_STRING_ID: u32 = 0x4487;
const SEEK_HEAD_ID: u32 = 0x114D_9B74;
const SEEK_ID: u32 = 0x4DBB;
const SEEK_POSITION_ID: u32 = 0x53AC;
/// The element a seek names, as a real seek head does.
const SEEK_TARGET_ID: u32 = 0x53AB;
const CUES_ID: u32 = 0x1C53_BB6B;
const CUE_POINT_ID: u32 = 0x00BB;
const CUE_TRACK_POSITIONS_ID: u32 = 0x00B7;
const CUE_CLUSTER_POSITION_ID: u32 = 0x00F1;
const CUE_TIME_ID: u32 = 0xF7;
const CLUSTER_ID: u32 = 0x1F43_B675;

fn test_vint_id(out: &mut Vec<u8>, id: u32) {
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

fn test_vint_size(out: &mut Vec<u8>, len: usize) {
    if len < 0x7F {
        out.push(0x80 | (len as u8));
    } else if len < 0x3FFF {
        out.extend_from_slice(&(0x4000u16 | (len as u16)).to_be_bytes());
    } else if len < 0x1F_FFFF {
        out.extend_from_slice(&(0x20_0000u32 | (len as u32)).to_be_bytes()[1..4]);
    } else if len < 0x0FFF_FFFF {
        out.extend_from_slice(&(0x1000_0000u32 | (len as u32)).to_be_bytes());
    } else {
        out.extend_from_slice(&(0x0100_0000_0000_0000u64 | (len as u64)).to_be_bytes());
    }
}

fn test_ebml(id: u32, body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + body.len());
    test_vint_id(&mut out, id);
    test_vint_size(&mut out, body.len());
    out.extend_from_slice(body);
    out
}

fn test_uint_bytes(value: u64) -> Vec<u8> {
    let bytes = value.to_be_bytes();
    let first = bytes.iter().position(|byte| *byte != 0).unwrap_or(7);
    bytes[first..].to_vec()
}

fn test_ebml_len(first: u8) -> usize {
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

/// The width of a size integer follows the place of its marker bit, and it
/// may reach eight bytes.
fn test_ebml_size_len(first: u8) -> usize {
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

#[derive(Clone)]
struct TestEbml {
    id: u32,
    start: usize,
    data_start: usize,
    data_end: usize,
}

fn test_parse_ebml(b: &[u8], pos: usize, hi: usize) -> TestEbml {
    let id_len = test_ebml_len(b[pos]);
    let mut id = 0u32;
    for index in 0..id_len {
        id = (id << 8) | b[pos + index] as u32;
    }
    let size_pos = pos + id_len;
    let size_len = test_ebml_size_len(b[size_pos]);
    // The first byte of a size holds the marker of its width; the value
    // follows in the bits that are left.
    let mask = (1u64 << (8 - size_len)) - 1;
    let mut size = (b[size_pos] as u64) & mask;
    for index in 1..size_len {
        size = (size << 8) | b[size_pos + index] as u64;
    }
    let data_start = size_pos + size_len;
    let data_end = if size == mask {
        hi
    } else {
        data_start + size as usize
    };
    assert!(data_end <= hi, "the element fits its parent");
    TestEbml {
        id,
        start: pos,
        data_start,
        data_end,
    }
}

fn test_walk_ebml(b: &[u8], lo: usize, hi: usize) -> Vec<TestEbml> {
    let mut out = Vec::new();
    let mut pos = lo;
    while pos < hi {
        let elem = test_parse_ebml(b, pos, hi);
        pos = elem.data_end;
        out.push(elem);
    }
    out
}

fn test_uint(b: &[u8], elem: &TestEbml) -> u64 {
    let mut value = 0;
    for byte in &b[elem.data_start..elem.data_end] {
        value = (value << 8) | *byte as u64;
    }
    value
}

struct MkvProbe {
    segment_data_start: usize,
    tags: Option<TestEbml>,
    /// The place of every child of the segment, counted from the start of
    /// the segment data, with the length it takes.
    children: Vec<(u32, u64, usize)>,
    seek_positions: Vec<u64>,
    cue_positions: Vec<u64>,
    simple_tags: Vec<(String, String)>,
    target_type: Option<u64>,
    cluster_data: Vec<u8>,
}

fn probe_mkv(b: &[u8]) -> MkvProbe {
    let header = test_parse_ebml(b, 0, b.len());
    assert_eq!(header.id, EBML_ID, "the file starts with the EBML header");
    let top = test_walk_ebml(b, header.data_end, b.len());
    let segment = top
        .iter()
        .find(|elem| elem.id == SEGMENT_ID)
        .expect("the Segment")
        .clone();
    let children = test_walk_ebml(b, segment.data_start, segment.data_end);
    let tags = children.iter().find(|elem| elem.id == TAGS_ID).cloned();
    let mut seek_positions = Vec::new();
    let mut cue_positions = Vec::new();
    let mut simple_tags = Vec::new();
    let mut target_type = None;
    let mut cluster_data = Vec::new();
    for child in &children {
        match child.id {
            SEEK_HEAD_ID => {
                for seek in test_walk_ebml(b, child.data_start, child.data_end) {
                    assert_eq!(seek.id, SEEK_ID);
                    for field in test_walk_ebml(b, seek.data_start, seek.data_end) {
                        if field.id == SEEK_POSITION_ID {
                            seek_positions.push(test_uint(b, &field));
                        }
                    }
                }
            }
            CUES_ID => {
                for point in test_walk_ebml(b, child.data_start, child.data_end) {
                    assert_eq!(point.id, CUE_POINT_ID);
                    for field in test_walk_ebml(b, point.data_start, point.data_end) {
                        if field.id == CUE_TRACK_POSITIONS_ID {
                            for sub in test_walk_ebml(b, field.data_start, field.data_end) {
                                if sub.id == CUE_CLUSTER_POSITION_ID {
                                    cue_positions.push(test_uint(b, &sub));
                                }
                            }
                        }
                    }
                }
            }
            TAGS_ID => {
                for tag in test_walk_ebml(b, child.data_start, child.data_end) {
                    assert_eq!(tag.id, TAG_ID, "Matroska Tag must use RFC 9559 ID 0x7373");
                    let fields = test_walk_ebml(b, tag.data_start, tag.data_end);
                    let targets = fields
                        .iter()
                        .find(|field| field.id == TARGETS_ID)
                        .expect("RFC 9559 Matroska Tag must contain a Targets (0x63C0) element");
                    let target_fields = test_walk_ebml(b, targets.data_start, targets.data_end);
                    let is_scoped = target_fields.iter().any(|field| {
                        matches!(
                            field.id,
                            TAG_TRACK_UID_ID
                                | TAG_EDITION_UID_ID
                                | TAG_CHAPTER_UID_ID
                                | TAG_ATTACHMENT_UID_ID
                        ) && test_uint(b, field) != 0
                    });
                    if is_scoped {
                        continue;
                    }
                    for field in &target_fields {
                        if field.id == TARGET_TYPE_VALUE_ID {
                            target_type = Some(test_uint(b, field));
                        }
                    }
                    for field in &fields {
                        if field.id == SIMPLE_TAG_ID {
                            let mut name = None;
                            let mut value = None;
                            for sub in test_walk_ebml(b, field.data_start, field.data_end) {
                                if sub.id == TAG_NAME_ID {
                                    name = Some(
                                        String::from_utf8(
                                            b[sub.data_start..sub.data_end].to_vec(),
                                        )
                                        .unwrap(),
                                    );
                                }
                                if sub.id == TAG_STRING_ID {
                                    value = Some(
                                        String::from_utf8(
                                            b[sub.data_start..sub.data_end].to_vec(),
                                        )
                                        .unwrap(),
                                    );
                                }
                            }
                            if let (Some(name), Some(value)) = (name, value) {
                                simple_tags.push((name, value));
                            }
                        }
                    }
                }
            }
            CLUSTER_ID => cluster_data = b[child.data_start..child.data_end].to_vec(),
            _ => {}
        }
    }
    MkvProbe {
        segment_data_start: segment.data_start,
        tags,
        children: children
            .iter()
            .map(|child| {
                (
                    child.id,
                    (child.start - segment.data_start) as u64,
                    child.data_end - child.start,
                )
            })
            .collect(),
        seek_positions,
        cue_positions,
        simple_tags,
        target_type,
        cluster_data,
    }
}

fn mkv_fixture(doctype: &str, title: &str) -> Vec<u8> {
    let header = test_ebml(EBML_ID, &test_ebml(DOCTYPE_ID, doctype.as_bytes()));
    let simple = |name: &str, value: &str| {
        let mut body = Vec::new();
        body.extend_from_slice(&test_ebml(TAG_NAME_ID, name.as_bytes()));
        body.extend_from_slice(&test_ebml(TAG_STRING_ID, value.as_bytes()));
        test_ebml(SIMPLE_TAG_ID, &body)
    };
    let build_body = |seek_after: u64, cue_after: u64| -> (Vec<u8>, usize) {
        let mut tag_body = Vec::new();
        let targets = test_ebml(
            TARGETS_ID,
            &test_ebml(TARGET_TYPE_VALUE_ID, &test_uint_bytes(2)),
        );
        tag_body.extend_from_slice(&targets);
        tag_body.extend_from_slice(&simple("TITLE", title));
        tag_body.extend_from_slice(&simple("WMFOpacity", "100"));
        let tags = test_ebml(TAGS_ID, &test_ebml(TAG_ID, &tag_body));
        let seek_entry = |target: u32, position: u64| {
            let mut body = Vec::new();
            body.extend_from_slice(&test_ebml(SEEK_TARGET_ID, &target.to_be_bytes()));
            body.extend_from_slice(&test_ebml(SEEK_POSITION_ID, &test_uint_bytes(position)));
            test_ebml(SEEK_ID, &body)
        };
        let mut seek_body = Vec::new();
        seek_body.extend_from_slice(&seek_entry(TAGS_ID, seek_after));
        seek_body.extend_from_slice(&seek_entry(CUES_ID, 3));
        let seek_head = test_ebml(SEEK_HEAD_ID, &seek_body);
        let cue_point = |position: u64| {
            let mut body = Vec::new();
            body.extend_from_slice(&test_ebml(CUE_TIME_ID, &test_uint_bytes(0)));
            body.extend_from_slice(&test_ebml(
                CUE_TRACK_POSITIONS_ID,
                &test_ebml(CUE_CLUSTER_POSITION_ID, &test_uint_bytes(position)),
            ));
            test_ebml(CUE_POINT_ID, &body)
        };
        let mut cues_body = Vec::new();
        cues_body.extend_from_slice(&cue_point(cue_after));
        cues_body.extend_from_slice(&cue_point(7));
        let cues = test_ebml(CUES_ID, &cues_body);
        let cluster = test_ebml(CLUSTER_ID, &[0xAA, 0xBB, 0xCC, 0xDD]);
        let mut body = Vec::new();
        body.extend_from_slice(&seek_head);
        let tags_at = body.len();
        body.extend_from_slice(&tags);
        body.extend_from_slice(&cues);
        body.extend_from_slice(&cluster);
        (body, tags_at)
    };
    // Two passes: locate the Tags element, then embed its position relative
    // to the start of the Segment data as the SeekHead and Cues targets - the
    // coordinate Matroska players and the engine's re-basing use. The position
    // values must not change the body size, which the assertion below proves.
    let (body0, tags_at) = build_body(0, 0);
    let parsed0 = test_walk_ebml(&body0, 0, body0.len());
    let tags_elem = parsed0
        .iter()
        .find(|elem| elem.id == TAGS_ID)
        .expect("the Tags element");
    let tags_len = tags_elem.data_end - tags_elem.start;
    let cue_after = tags_at as u64 + tags_len as u64;
    let (body1, _) = build_body(tags_at as u64, cue_after);
    assert_eq!(
        body1.len(),
        body0.len(),
        "the fixture positions are size-stable"
    );
    let mut out = header;
    let mut segment = Vec::with_capacity(body1.len() + 16);
    test_vint_id(&mut segment, SEGMENT_ID);
    test_vint_size(&mut segment, body1.len());
    segment.extend_from_slice(&body1);
    out.extend_from_slice(&segment);
    out
}

// ---------------------------------------------------------------------------
// Container round trips
// ---------------------------------------------------------------------------

#[test]
fn wav_round_trip_inspect_write_strip() {
    let dir = scratch("wav");
    let source = dir.join("song.wav");
    write_file(&source, &wav_fixture());

    let inspect = op_ok(json!({"action": "inspect", "source": source.display().to_string()}));
    assert_eq!(inspect["operation"], "metadata_tag_editor");
    assert_eq!(inspect["action"], "inspect");
    assert_eq!(inspect["container"], "wav");
    assert_eq!(inspect["source"], source.display().to_string());
    assert_eq!(inspect["tag_count"], 2);
    assert_eq!(inspect["tags"]["title"], "Old Title");
    assert_eq!(inspect["tags"]["artist"], "Old Artist");

    let target = dir.join("song-tagged.wav");
    let written = op_ok(json!({
        "action": "write",
        "source": source.display().to_string(),
        "output": target.display().to_string(),
        "title": "New Title",
        "album": "New Album"
    }));
    assert_eq!(written["action"], "write");
    assert_eq!(written["container"], "wav");
    assert_eq!(written["output"], target.display().to_string());
    assert_eq!(written["applied"]["title"], "New Title");
    assert_eq!(written["applied"]["album"], "New Album");
    assert_eq!(written["removed"], json!([]));
    assert_eq!(
        written["output_bytes"],
        fs::metadata(&target).unwrap().len()
    );
    let source_bytes = fs::metadata(&source).unwrap().len();
    assert!(fs::metadata(&target).unwrap().len() >= source_bytes);

    let reread = op_ok(json!({"action": "inspect", "source": target.display().to_string()}));
    assert_eq!(reread["tags"]["title"], "New Title");
    assert_eq!(reread["tags"]["album"], "New Album");
    assert_eq!(
        reread["tags"]["artist"], "Old Artist",
        "the untouched tag merges"
    );

    let stripped = op_ok(json!({"action": "strip", "source": target.display().to_string()}));
    assert_eq!(stripped["action"], "strip");
    assert_eq!(stripped["removed"], json!(["album", "artist", "title"]));
    assert_eq!(
        stripped["output_bytes"],
        fs::metadata(&target).unwrap().len()
    );

    let bare = op_ok(json!({"action": "inspect", "source": target.display().to_string()}));
    assert_eq!(bare["tag_count"], 0);
    assert_eq!(
        wav_data_payload(&read_file(&target)),
        wav_audio(),
        "the audio bytes survive"
    );
}

#[test]
fn flac_round_trip_keeps_unknown_comment_keys() {
    let dir = scratch("flac");
    let source = dir.join("song.flac");
    write_file(&source, &flac_fixture());

    let inspect = op_ok(json!({"action": "inspect", "source": source.display().to_string()}));
    assert_eq!(inspect["container"], "flac");
    assert_eq!(inspect["tag_count"], 2);
    assert_eq!(inspect["tags"]["title"], "Old Song");
    assert_eq!(inspect["tags"]["artist"], "Old Artist");

    let target = dir.join("song-tagged.flac");
    let written = op_ok(json!({
        "action": "write",
        "source": source.display().to_string(),
        "output": target.display().to_string(),
        "title": "Neu",
        "track": "3",
        "language": "ENG"
    }));
    assert_eq!(written["applied"]["title"], "Neu");
    assert_eq!(written["applied"]["track"], "3");
    assert_eq!(
        written["applied"]["language"], "eng",
        "the language is normalised"
    );

    let entries = flac_vc_entries(&read_file(&target));
    let get = |name: &str| {
        entries
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.clone())
    };
    assert_eq!(get("TITLE").as_deref(), Some("Neu"));
    assert_eq!(get("TRACKNUMBER").as_deref(), Some("3"));
    assert_eq!(get("LANGUAGE").as_deref(), Some("eng"));
    assert_eq!(get("ARTIST").as_deref(), Some("Old Artist"));
    assert_eq!(
        get("REPLAYGAIN_TRACK_GAIN").as_deref(),
        Some("-3.0 dB"),
        "the unknown comment key survives the merge"
    );
    assert_eq!(flac_audio_tail(&read_file(&target)), flac_audio());

    let stripped = op_ok(json!({"action": "strip", "source": target.display().to_string()}));
    assert_eq!(
        stripped["removed"],
        json!(["artist", "language", "title", "track"])
    );
    let bare = op_ok(json!({"action": "inspect", "source": target.display().to_string()}));
    assert_eq!(bare["tag_count"], 0);
    assert_eq!(flac_audio_tail(&read_file(&target)), flac_audio());
}

#[test]
fn flac_write_without_changes_is_byte_identical() {
    let dir = scratch("flac-identity");
    let source = dir.join("song.flac");
    let bytes = flac_fixture();
    write_file(&source, &bytes);
    let target = dir.join("song-copy.flac");
    let written = op_ok(json!({
        "action": "write",
        "source": source.display().to_string(),
        "output": target.display().to_string()
    }));
    assert_eq!(written["output_bytes"], bytes.len());
    assert_eq!(
        read_file(&target),
        bytes,
        "an empty merge re-emits the same bytes"
    );
}

#[test]
fn flac_track_edit_replaces_an_existing_tracknumber_atom() {
    let dir = scratch("flac-track-edit");
    let source = dir.join("song.flac");
    write_file(
        &source,
        &flac_fixture_with(&[("TITLE", "Old Song"), ("TRACKNUMBER", "7")]),
    );

    let inspect = op_ok(json!({"action": "inspect", "source": source.display().to_string()}));
    assert_eq!(
        inspect["tags"]["track"], "7",
        "the existing TRACKNUMBER atom reads back as track"
    );

    let target = dir.join("song-retagged.flac");
    let written = op_ok(json!({
        "action": "write",
        "source": source.display().to_string(),
        "output": target.display().to_string(),
        "track": "3"
    }));
    assert_eq!(written["applied"]["track"], "3");

    let entries = flac_vc_entries(&read_file(&target));
    let track_values: Vec<&str> = entries
        .iter()
        .filter(|(key, _)| key == "TRACKNUMBER")
        .map(|(_, value)| value.as_str())
        .collect();
    assert_eq!(
        track_values.len(),
        1,
        "the edited track replaces the existing TRACKNUMBER instead of stacking a second one"
    );
    assert_eq!(track_values[0], "3");

    let reinspect = op_ok(json!({"action": "inspect", "source": target.display().to_string()}));
    assert_eq!(
        reinspect["tags"]["track"], "3",
        "the fresh value is what reads back"
    );
}

#[test]
fn mp3_round_trip_keeps_trailer_and_unknown_frames() {
    let dir = scratch("mp3");
    let source = dir.join("song.mp3");
    write_file(&source, &mp3_fixture());

    let inspect = op_ok(json!({"action": "inspect", "source": source.display().to_string()}));
    assert_eq!(inspect["container"], "mp3");
    assert_eq!(inspect["tags"]["title"], "Old Song");
    assert_eq!(inspect["tags"]["artist"], "Old Artist");

    let target = dir.join("song-tagged.mp3");
    let written = op_ok(json!({
        "action": "write",
        "source": source.display().to_string(),
        "output": target.display().to_string(),
        "title": "New Song",
        "track": "7",
        "language": "spa"
    }));
    assert_eq!(written["applied"]["title"], "New Song");
    assert_eq!(written["applied"]["track"], "7");
    assert_eq!(written["applied"]["language"], "spa");

    let out = read_file(&target);
    let frames = mp3_frames(&out);
    let payload_of = |id: &str| {
        frames
            .iter()
            .find(|(frame, _)| frame == id)
            .map(|(_, payload)| payload.clone())
    };
    let title = payload_of("TIT2").expect("the title frame is rewritten");
    assert_eq!(title[0], 3, "the text frame is written as UTF-8");
    assert_eq!(&title[1..], b"New Song");
    let artist = payload_of("TPE1").expect("the untouched frame survives");
    assert_eq!(&artist[1..], b"Old Artist");
    let mcdi = payload_of("MCDI").expect("the unknown frame survives");
    assert_eq!(mcdi, vec![0, 1, 2, 3]);
    let trkn = payload_of("TRCK").expect("the track frame is added");
    assert_eq!(&trkn[1..], b"7");
    let language = payload_of("TLAN").expect("the language frame is added");
    assert_eq!(&language[1..], b"spa");
    let v1 = mp3_id3v1_trailer(&out);
    assert!(v1[3..33].starts_with(b"New Song\0"), "ID3v1 title is updated");
    assert!(v1[33..63].starts_with(b"Old Artist\0"), "ID3v1 artist stays synced");
    assert_eq!(v1[125], 0);
    assert_eq!(v1[126], 7, "ID3v1.1 track is updated");
    assert_eq!(v1[127], 0xFF, "ID3v1 genre stays unset");
    let audio = &out[out.len() - 128 - mp3_audio().len()..out.len() - 128];
    assert_eq!(audio, &mp3_audio());

    let reread = op_ok(json!({"action": "inspect", "source": target.display().to_string()}));
    assert_eq!(reread["tags"]["title"], "New Song");
    assert_eq!(reread["tags"]["track"], "7");
    assert_eq!(reread["tags"]["language"], "spa");
    assert_eq!(reread["tags"]["artist"], "Old Artist");

    let comment = op_ok(json!({
        "action": "write",
        "source": target.display().to_string(),
        "comment": "Hello world",
        "language": "spa"
    }));
    assert_eq!(comment["applied"]["comment"], "Hello world");
    let out = read_file(&target);
    let frames = mp3_frames(&out);
    let comm = frames
        .iter()
        .find(|(id, _)| id == "COMM")
        .expect("the comment frame");
    let payload = &comm.1;
    assert_eq!(payload[0], 3, "the comment frame is written as UTF-8");
    assert_eq!(&payload[1..4], b"spa");
    assert_eq!(
        payload[4], 0,
        "the description ends with a single terminator"
    );
    assert_eq!(&payload[5..], b"Hello world");

    let stripped = op_ok(json!({"action": "strip", "source": target.display().to_string()}));
    assert_eq!(
        stripped["output_bytes"],
        mp3_audio().len() as u64,
        "only the audio survives the strip"
    );
    assert_eq!(read_file(&target), mp3_audio());
}

#[test]
fn mp3_track_retains_total() {
    let dir = scratch("mp3-track");
    let source = dir.join("song.mp3");
    write_file(&source, &mp3_fixture());
    let target = dir.join("song-track.mp3");
    op_ok(json!({
        "action": "write",
        "source": source.display().to_string(),
        "output": target.display().to_string(),
        "track": "3/12"
    }));
    let reread = op_ok(json!({"action": "inspect", "source": target.display().to_string()}));
    assert_eq!(reread["tags"]["track"], "3/12");
}

#[test]
fn mp4_round_trip_and_stco_delta_fixup() {
    let dir = scratch("mp4");
    let source = dir.join("movie.mp4");
    let fixture = mp4_fixture(b"isom");
    write_file(&source, &fixture);

    let inspect = op_ok(json!({"action": "inspect", "source": source.display().to_string()}));
    assert_eq!(inspect["container"], "mp4");
    assert_eq!(inspect["tags"]["title"], "Old Song");
    assert_eq!(
        inspect["tags"]["track"], "3/12",
        "the MP4 family reads the track number with the total beside it"
    );

    let before = stco_entries(&fixture);
    assert_eq!(before.len(), 2);
    let mdat_payload_before = {
        let mdat = mp4_find(&fixture, 0, fixture.len(), *b"mdat").expect("mdat");
        mdat.start + 8
    };
    assert_eq!(before[0] as usize, mdat_payload_before);
    assert_eq!(before[1] as usize, 28, "the free-box offset stays put");

    let target = dir.join("movie-tagged.mp4");
    let written = op_ok(json!({
        "action": "write",
        "source": source.display().to_string(),
        "output": target.display().to_string(),
        "title": "New Song Title",
        "copyright": "\u{a9} 2026 The Lane"
    }));
    assert_eq!(written["action"], "write");
    assert_eq!(written["applied"]["title"], "New Song Title");
    assert_eq!(written["applied"]["copyright"], "\u{a9} 2026 The Lane");
    assert_eq!(
        written["output_bytes"],
        fs::metadata(&target).unwrap().len()
    );

    let out = read_file(&target);
    let mdat = mp4_find(&out, 0, out.len(), *b"mdat").expect("mdat");
    let entries = stco_entries(&out);
    assert_eq!(entries.len(), 2);
    assert_eq!(
        entries[0] as usize,
        mdat.start + 8,
        "the stco entry follows the grown moov"
    );
    assert_eq!(entries[1], 28, "the entry before moov is not shifted");
    assert_eq!(
        &out[mdat.start + 8..mdat.end],
        &mp4_audio(),
        "the audio bytes survive"
    );

    let items = mp4_ilst_items(&out);
    assert!(!items.iter().any(|(id, _)| id == b"\xa9too"), "the encoder identity is scrubbed");
    let item_text = |ty: &[u8; 4]| {
        items
            .iter()
            .find(|(atom, _)| atom == ty)
            .map(|(_, payload)| String::from_utf8_lossy(&payload[4..]).into_owned())
    };
    assert_eq!(item_text(b"\xa9nam").as_deref(), Some("New Song Title"));
    assert_eq!(
        item_text(b"xtra").as_deref(),
        Some("Custom Value"),
        "the unknown item survives"
    );
    assert_eq!(item_text(b"cprt").as_deref(), Some("\u{a9} 2026 The Lane"));
    let trkn = items
        .iter()
        .find(|(atom, _)| atom == b"trkn")
        .expect("the trkn item");
    assert_eq!(
        u16::from_be_bytes([trkn.1[6], trkn.1[7]]),
        3,
        "the track number survives"
    );
    assert_eq!(
        u16::from_be_bytes([trkn.1[8], trkn.1[9]]),
        12,
        "the trkn total survives"
    );

    let reread = op_ok(json!({"action": "inspect", "source": target.display().to_string()}));
    assert_eq!(reread["tags"]["title"], "New Song Title");
    assert_eq!(reread["tags"]["track"], "3/12");
    assert_eq!(reread["tags"]["copyright"], "\u{a9} 2026 The Lane");

    // A track write keeps the existing total.
    let track_target = dir.join("movie-track.mp4");
    op_ok(json!({
        "action": "write",
        "source": source.display().to_string(),
        "output": track_target.display().to_string(),
        "track": "9"
    }));
    let items = mp4_ilst_items(&read_file(&track_target));
    let trkn = items
        .iter()
        .find(|(atom, _)| atom == b"trkn")
        .expect("the trkn item");
    assert_eq!(u16::from_be_bytes([trkn.1[6], trkn.1[7]]), 9);
    assert_eq!(u16::from_be_bytes([trkn.1[8], trkn.1[9]]), 12);
}

#[test]
fn mp4_strip_shifts_offsets_down_and_drops_ilst() {
    let dir = scratch("mp4-strip");
    let source = dir.join("movie.mp4");
    let fixture = mp4_fixture(b"isom");
    write_file(&source, &fixture);

    let stripped = op_ok(json!({"action": "strip", "source": source.display().to_string()}));
    assert_eq!(stripped["removed"], json!(["title", "track"]));

    let out = read_file(&source);
    assert!(mp4_ilst_items(&out).is_empty(), "the ilst is gone");
    let mdat = mp4_find(&out, 0, out.len(), *b"mdat").expect("mdat");
    let entries = stco_entries(&out);
    assert_eq!(
        entries[0] as usize,
        mdat.start + 8,
        "the stco entry follows the shrunken moov"
    );
    assert_eq!(entries[1], 28);
    assert_eq!(&out[mdat.start + 8..mdat.end], &mp4_audio());
    let reread = op_ok(json!({"action": "inspect", "source": source.display().to_string()}));
    assert_eq!(reread["tag_count"], 0);
}

#[test]
fn mp4_family_brand_validation() {
    let dir = scratch("mp4-brands");
    let m4a = dir.join("song.m4a");
    write_file(&m4a, &mp4_fixture(b"M4A "));
    let inspect = op_ok(json!({"action": "inspect", "source": m4a.display().to_string()}));
    assert_eq!(inspect["container"], "m4a");

    let mov = dir.join("movie.mov");
    write_file(&mov, &mp4_fixture(b"qt  "));
    let inspect = op_ok(json!({"action": "inspect", "source": mov.display().to_string()}));
    assert_eq!(inspect["container"], "mov");

    // The same isom bytes under a .mov extension are refused.
    let wrong = dir.join("wrong.mov");
    write_file(&wrong, &mp4_fixture(b"isom"));
    let err = op_err(json!({"action": "inspect", "source": wrong.display().to_string()}));
    assert_eq!(
        err,
        format!(
            "The wrong.mov file carries the ftyp brand isom which is not valid for a .mov file"
        )
    );

    // An M4A brand under a .mp4 extension is refused.
    let wrong_mp4 = dir.join("wrong.mp4");
    write_file(&wrong_mp4, &mp4_fixture(b"M4A "));
    let err = op_err(json!({"action": "inspect", "source": wrong_mp4.display().to_string()}));
    assert_eq!(
        err,
        format!("The wrong.mp4 file carries the ftyp brand M4A which is not valid for a .mp4 file")
    );

    // No ftyp at all.
    let bare = dir.join("bare.mp4");
    write_file(&bare, &mp4_box(b"mdat", &[0u8; 4]));
    let err = op_err(json!({"action": "inspect", "source": bare.display().to_string()}));
    assert_eq!(err, "The bare.mp4 file does not start with an ftyp box");

    // ftyp without a moov.
    let no_moov = dir.join("nomov.mp4");
    write_file(&no_moov, &{
        let mut out = mp4_box(b"ftyp", &{
            let mut payload = Vec::new();
            payload.extend_from_slice(b"isom");
            payload.extend_from_slice(&0u32.to_be_bytes());
            payload
        });
        out.extend_from_slice(&mp4_box(b"mdat", &[0u8; 4]));
        out
    });
    let err = op_err(json!({"action": "inspect", "source": no_moov.display().to_string()}));
    assert_eq!(err, "The MP4-family file has no moov box");
}

#[test]
fn mkv_webm_round_trip_rebases_positions() {
    let dir = scratch("mkv");
    let source = dir.join("movie.mkv");
    write_file(&source, &mkv_fixture("matroska", "Old Song"));

    let bytes = read_file(&source);
    let before = probe_mkv(&bytes);
    let tags_span = before.tags.expect("the Tags element");
    let tags_len = tags_span.data_end - tags_span.start;
    let tags_rel = tags_span.start - before.segment_data_start;
    assert_eq!(before.seek_positions, vec![tags_rel as u64, 3]);
    assert_eq!(
        before.cue_positions,
        vec![tags_rel as u64 + tags_len as u64, 7]
    );
    assert_eq!(before.target_type, Some(2));
    assert_eq!(
        before.simple_tags,
        vec![
            ("TITLE".to_owned(), "Old Song".to_owned()),
            ("WMFOpacity".to_owned(), "100".to_owned()),
        ]
    );
    assert_eq!(before.cluster_data, vec![0xAA, 0xBB, 0xCC, 0xDD]);

    let inspect = op_ok(json!({"action": "inspect", "source": source.display().to_string()}));
    assert_eq!(inspect["container"], "mkv");
    assert_eq!(inspect["tags"]["title"], "Old Song");

    let target = dir.join("movie-tagged.mkv");
    let new_title = "A Much Longer New Title";
    let written = op_ok(json!({
        "action": "write",
        "source": source.display().to_string(),
        "output": target.display().to_string(),
        "title": new_title
    }));
    assert_eq!(written["applied"]["title"], new_title);

    let out = read_file(&target);
    let after = probe_mkv(&out);
    let tags_span = after.tags.expect("the Tags element");
    let delta = (tags_span.data_end - tags_span.start) as i64 - tags_len as i64;
    assert!(delta > 0, "the longer title grows the Tags element");
    assert_eq!(after.target_type, Some(2), "the target type survives");
    assert!(
        after
            .simple_tags
            .contains(&("TITLE".to_owned(), new_title.to_owned())),
        "the title is rewritten"
    );
    assert!(
        after
            .simple_tags
            .contains(&("WMFOpacity".to_owned(), "100".to_owned())),
        "the unknown tag survives the merge"
    );
    // A position names the place of an element inside the segment, so the
    // element that grows stays where it stands and only the elements
    // behind it move.
    let after_tags_rel = after
        .children
        .iter()
        .find(|(id, _, _)| *id == TAGS_ID)
        .map(|(_, start, _)| *start)
        .expect("the Tags element");
    assert_eq!(
        after_tags_rel, tags_rel as u64,
        "the Tags element keeps its place"
    );
    assert_eq!(
        after.seek_positions[0], after_tags_rel,
        "the seek position pointing at Tags names the Tags element"
    );
    assert_eq!(
        after.seek_positions[1], 3,
        "the position before Tags stays put"
    );
    let after_cues_rel = after
        .children
        .iter()
        .find(|(id, _, _)| *id == CUES_ID)
        .map(|(_, start, _)| *start)
        .expect("the Cues element");
    assert_eq!(
        after_cues_rel,
        tags_rel as u64 + tags_len as u64 + delta as u64,
        "the Cues element moves with the growth of the Tags element"
    );
    assert_eq!(
        after.cue_positions[0], after_cues_rel,
        "the cue position names the Cues element"
    );
    assert_eq!(after.cue_positions[1], 7);
    assert_eq!(
        after.cluster_data,
        vec![0xAA, 0xBB, 0xCC, 0xDD],
        "the Cluster passes through"
    );

    let reread = op_ok(json!({"action": "inspect", "source": target.display().to_string()}));
    assert_eq!(reread["tags"]["title"], new_title);

    let stripped = op_ok(json!({"action": "strip", "source": target.display().to_string()}));
    assert_eq!(stripped["removed"], json!(["title"]));
    let out = read_file(&target);
    let after = probe_mkv(&out);
    assert!(after.tags.is_none(), "the Tags element is removed");
    // A seek that names an element the file no longer holds goes with it.
    assert_eq!(
        after.seek_positions,
        vec![3],
        "the seek that named the removed Tags element goes with it"
    );
    let after_cues_rel = after
        .children
        .iter()
        .find(|(id, _, _)| *id == CUES_ID)
        .map(|(_, start, _)| *start)
        .expect("the Cues element");
    // The seek head shrinks by the entry that goes with the removed element,
    // so the Cues element moves into the place the Tags element held.
    let head_before = before
        .children
        .iter()
        .find(|(id, _, _)| *id == SEEK_HEAD_ID)
        .map(|(_, _, len)| *len)
        .expect("the seek head");
    let head_after = after
        .children
        .iter()
        .find(|(id, _, _)| *id == SEEK_HEAD_ID)
        .map(|(_, _, len)| *len)
        .expect("the seek head");
    assert_eq!(
        after_cues_rel,
        tags_rel as u64 - (head_before - head_after) as u64,
        "the Cues element moves into the place of the removed Tags element"
    );
    assert_eq!(
        after.cue_positions[0], after_cues_rel,
        "the cue position names the Cues element"
    );
    assert_eq!(after.cue_positions[1], 7);
    assert_eq!(after.cluster_data, vec![0xAA, 0xBB, 0xCC, 0xDD]);
}

#[test]
fn webm_doctype_round_trip_and_spoofing() {
    let dir = scratch("webm");
    let source = dir.join("movie.webm");
    write_file(&source, &mkv_fixture("webm", "Old Song"));
    let inspect = op_ok(json!({"action": "inspect", "source": source.display().to_string()}));
    assert_eq!(inspect["container"], "webm");
    assert_eq!(inspect["tags"]["title"], "Old Song");

    let wrong = dir.join("wrong.webm");
    write_file(&wrong, &mkv_fixture("matroska", "Old Song"));
    let err = op_err(json!({"action": "inspect", "source": wrong.display().to_string()}));
    assert_eq!(
        err,
        format!("The wrong.webm file is a matroska document but carries a .webm extension")
    );

    let wrong = dir.join("wrong.mkv");
    write_file(&wrong, &mkv_fixture("webm", "Old Song"));
    let err = op_err(json!({"action": "inspect", "source": wrong.display().to_string()}));
    assert_eq!(
        err,
        format!("The wrong.mkv file is a webm document but carries a .mkv extension")
    );

    let wrong = dir.join("wrong.mkv");
    write_file(&wrong, &mkv_fixture("dash", "Old Song"));
    let err = op_err(json!({"action": "inspect", "source": wrong.display().to_string()}));
    assert_eq!(
        err,
        format!("The wrong.mkv file is a dash document but carries a .mkv extension")
    );
}

// ---------------------------------------------------------------------------
// Sidecars
// ---------------------------------------------------------------------------

#[test]
fn sidecar_json_export_import_round_trip() {
    let dir = scratch("sidecar-json");
    let source = dir.join("song.wav");
    write_file(&source, &wav_fixture());

    let sidecar = dir.join("song.json");
    let exported = op_ok(json!({
        "action": "export_sidecar",
        "source": source.display().to_string(),
        "sidecar": sidecar.display().to_string()
    }));
    assert_eq!(exported["action"], "export_sidecar");
    assert_eq!(exported["format"], "json");
    assert_eq!(exported["sidecar"], sidecar.display().to_string());
    assert_eq!(exported["tag_count"], 2);
    assert_eq!(exported["tags"]["title"], "Old Title");

    let text = fs::read_to_string(&sidecar).unwrap();
    let parsed: V = serde_json::from_str(&text).unwrap();
    assert_eq!(parsed["format"], "media-metadata-sidecar");
    assert!(
        !text.contains("disc-library"),
        "exported sidecar must carry no branded digital trail: {text}"
    );
    assert_eq!(parsed["tags"]["title"], "Old Title");
    assert_eq!(parsed["tags"]["artist"], "Old Artist");

    // Import into a fresh copy of the source.
    let target = dir.join("song-imported.wav");
    write_file(&target, &wav_fixture());
    let imported = op_ok(json!({
        "action": "import_sidecar",
        "source": target.display().to_string(),
        "sidecar": sidecar.display().to_string()
    }));
    assert_eq!(imported["action"], "import_sidecar");
    assert_eq!(imported["applied"]["title"], "Old Title");
    let reread = op_ok(json!({"action": "inspect", "source": target.display().to_string()}));
    assert_eq!(reread["tags"]["title"], "Old Title");
    assert_eq!(reread["tags"]["artist"], "Old Artist");
}

#[test]
fn sidecar_nfo_export_import_round_trip_with_escaping() {
    let dir = scratch("sidecar-nfo");
    let source = dir.join("song.wav");
    write_file(&source, &wav_fixture());
    let tagged = dir.join("song-tagged.wav");
    op_ok(json!({
        "action": "write",
        "source": source.display().to_string(),
        "output": tagged.display().to_string(),
        "title": "A & B <C> D"
    }));

    let sidecar = dir.join("song.nfo");
    let exported = op_ok(json!({
        "action": "export_sidecar",
        "source": tagged.display().to_string(),
        "sidecar": sidecar.display().to_string(),
        "sidecar_format": "nfo"
    }));
    assert_eq!(exported["format"], "nfo");
    let text = fs::read_to_string(&sidecar).unwrap();
    assert!(text.starts_with("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<album>\n"));
    assert!(
        text.contains("<title>A &amp; B &lt;C&gt; D</title>"),
        "{text}"
    );
    assert!(text.ends_with("</album>\n"));

    let target = dir.join("song-imported.wav");
    write_file(&target, &wav_fixture());
    op_ok(json!({
        "action": "import_sidecar",
        "source": target.display().to_string(),
        "sidecar": sidecar.display().to_string()
    }));
    let reread = op_ok(json!({"action": "inspect", "source": target.display().to_string()}));
    assert_eq!(
        reread["tags"]["title"], "A & B <C> D",
        "the escapes round-trip"
    );
    assert_eq!(reread["tags"]["artist"], "Old Artist");

    // Numeric entities are decoded on import.
    let numeric = dir.join("numeric.nfo");
    fs::write(&numeric, "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<metadata>\n  <title>&#65;&x42;</title>\n</metadata>\n").unwrap();
    let target2 = dir.join("song-numeric.wav");
    write_file(&target2, &wav_fixture());
    op_ok(json!({
        "action": "import_sidecar",
        "source": target2.display().to_string(),
        "sidecar": numeric.display().to_string()
    }));
    let reread = op_ok(json!({"action": "inspect", "source": target2.display().to_string()}));
    assert_eq!(reread["tags"]["title"], "AB");
}

#[test]
fn sidecar_extension_rejections() {
    let dir = scratch("sidecar-ext");
    let source = dir.join("song.wav");
    write_file(&source, &wav_fixture());

    let err = op_err(json!({
        "action": "export_sidecar",
        "source": source.display().to_string(),
        "sidecar": dir.join("song.txt").display().to_string()
    }));
    assert_eq!(
        err,
        "The sidecar extension \"txt\" is not supported; use .json or .nfo"
    );

    let err = op_err(json!({
        "action": "import_sidecar",
        "source": source.display().to_string(),
        "sidecar": dir.join("song.txt").display().to_string()
    }));
    assert_eq!(
        err,
        "The sidecar extension \"txt\" is not supported; use .json or .nfo"
    );

    // A sidecar without an extension follows the sidecar_format option.
    let plain = dir.join("song");
    let exported = op_ok(json!({
        "action": "export_sidecar",
        "source": source.display().to_string(),
        "sidecar": plain.display().to_string()
    }));
    assert_eq!(exported["format"], "json");
    assert!(dir.join("song.json").is_file());

    let plain2 = dir.join("song2");
    let exported = op_ok(json!({
        "action": "export_sidecar",
        "source": source.display().to_string(),
        "sidecar": plain2.display().to_string(),
        "sidecar_format": "nfo"
    }));
    assert_eq!(exported["format"], "nfo");
    assert!(dir.join("song2.nfo").is_file());

    // Importing a sidecar with an unrecognized format marker is rejected.
    let foreign = dir.join("foreign.json");
    fs::write(
        &foreign,
        "{\"format\":\"other\",\"tags\":{\"title\":\"x\"}}",
    )
    .unwrap();
    let err = op_err(json!({
        "action": "import_sidecar",
        "source": source.display().to_string(),
        "sidecar": foreign.display().to_string()
    }));
    assert_eq!(err, "The sidecar is not a recognized metadata sidecar");

    // Unknown fields and unknown tags inside the sidecar.
    let extra = dir.join("extra.json");
    fs::write(
        &extra,
        "{\"format\":\"media-metadata-sidecar\",\"tags\":{\"title\":\"x\"},\"extra\":1}",
    )
    .unwrap();
    let err = op_err(json!({
        "action": "import_sidecar",
        "source": source.display().to_string(),
        "sidecar": extra.display().to_string()
    }));
    assert_eq!(err, "Unknown sidecar field \"extra\"");

    let unknown = dir.join("unknown.json");
    fs::write(
        &unknown,
        "{\"format\":\"media-metadata-sidecar\",\"tags\":{\"bogus\":\"x\"}}",
    )
    .unwrap();
    let err = op_err(json!({
        "action": "import_sidecar",
        "source": source.display().to_string(),
        "sidecar": unknown.display().to_string()
    }));
    assert_eq!(err, "Unknown sidecar tag \"bogus\"");

    // Stray text between NFO elements.
    let stray = dir.join("stray.nfo");
    fs::write(&stray, "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<metadata>\n  <title>x</title>\nstray\n</metadata>\n").unwrap();
    let err = op_err(json!({
        "action": "import_sidecar",
        "source": source.display().to_string(),
        "sidecar": stray.display().to_string()
    }));
    assert_eq!(err, "The sidecar carries stray text between its elements");
}

// ---------------------------------------------------------------------------
// R5 spoofing rejections with zero output bytes
// ---------------------------------------------------------------------------

#[test]
fn spoofing_rejections_write_zero_output_bytes() {
    let dir = scratch("spoofing");
    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("fake.mp4", wav_fixture()),
        ("fake.wav", mp4_fixture(b"isom")),
        ("fake.mp3", flac_fixture()),
        ("fake.flac", mp3_fixture()),
        ("fake.mp4", mp4_fixture(b"qt  ")),
        ("fake.mov", mp4_fixture(b"isom")),
        ("fake.webm", mkv_fixture("matroska", "Old Song")),
        ("fake.mkv", mkv_fixture("webm", "Old Song")),
        ("fake.mp4", b"not a container at all".to_vec()),
    ];
    for (name, bytes) in cases {
        let source = dir.join(name);
        write_file(&source, &bytes);
        let clone = dir.join(format!("{name}.clone"));
        let err = op_err(json!({
            "action": "write",
            "source": source.display().to_string(),
            "output": clone.display().to_string(),
            "title": "Whatever"
        }));
        assert!(!err.is_empty(), "the {name} spoof is refused");
        assert!(!clone.exists(), "the {name} spoof writes no output bytes");
        let err = op_err(json!({"action": "strip", "source": source.display().to_string()}));
        assert!(!err.is_empty(), "the {name} spoof is refused on strip too");
    }

    // A missing file is refused cleanly.
    let err = op_err(json!({
        "action": "inspect",
        "source": dir.join("gone.wav").display().to_string()
    }));
    assert!(err.contains("gone.wav"), "{err}");

    // Unsupported and missing extensions.
    let odd = dir.join("song.xyz");
    write_file(&odd, &wav_fixture());
    let err = op_err(json!({"action": "inspect", "source": odd.display().to_string()}));
    assert_eq!(
        err,
        "The extension \"xyz\" is not a supported metadata container; supported: wav, flac, mp3, mp4, m4a, mov, mkv, webm, opus, ogg (Opus), aif, aiff, aifc, wv"
    );
    let bare = dir.join("song");
    write_file(&bare, &wav_fixture());
    let err = op_err(json!({"action": "inspect", "source": bare.display().to_string()}));
    assert_eq!(
        err,
        "The file song has no extension; supported: wav, flac, mp3, mp4, m4a, mov, mkv, webm, opus, ogg (Opus), aif, aiff, aifc, wv"
    );
}

// ---------------------------------------------------------------------------
// Batch behaviour and input validation
// ---------------------------------------------------------------------------

#[test]
fn batch_sources_wrapper_and_object_entries() {
    let dir = scratch("batch");
    let first = dir.join("first.wav");
    let second = dir.join("second.wav");
    write_file(&first, &wav_fixture());
    write_file(&second, &wav_fixture());

    let inspected = op_ok(json!({
        "action": "inspect",
        "sources": [first.display().to_string(), {"source": second.display().to_string()}]
    }));
    assert_eq!(inspected["operation"], "metadata_tag_editor");
    assert_eq!(inspected["action"], "inspect");
    let results = inspected["results"].as_array().expect("the results array");
    assert_eq!(results.len(), 2);
    assert_eq!(results[0]["source"], first.display().to_string());
    assert_eq!(results[1]["source"], second.display().to_string());
    assert_eq!(results[1]["tag_count"], 2);

    // A batch writes to a folder.
    let folder = dir.join("out");
    fs::create_dir(&folder).unwrap();
    let written = op_ok(json!({
        "action": "write",
        "sources": [first.display().to_string(), second.display().to_string()],
        "output": folder.display().to_string(),
        "title": "Batch Title"
    }));
    let results = written["results"].as_array().expect("the results array");
    assert_eq!(results.len(), 2);
    assert_eq!(
        results[0]["output"],
        folder.join("first.wav").display().to_string()
    );
    assert_eq!(
        results[1]["output"],
        folder.join("second.wav").display().to_string()
    );
    let reread = op_ok(
        json!({"action": "inspect", "source": folder.join("second.wav").display().to_string()}),
    );
    assert_eq!(reread["tags"]["title"], "Batch Title");

    // One failing source names its index.
    let broken = dir.join("broken.mp4");
    write_file(&broken, &wav_fixture());
    let err = op_err(json!({
        "action": "inspect",
        "sources": [first.display().to_string(), broken.display().to_string()]
    }));
    assert!(err.contains("Source 2"), "{err}");
    assert!(err.contains("broken.mp4"), "{err}");

    // Malformed batches.
    let err = op_err(json!({"action": "inspect", "sources": []}));
    assert_eq!(err, "The sources list is empty");
    let err = op_err(json!({"action": "inspect", "sources": "first.wav"}));
    assert_eq!(err, "The sources field must be a list of paths");
    let err = op_err(json!({"action": "inspect", "sources": [42]}));
    assert_eq!(err, "Each entry of sources must be a path");
    let err = op_err(json!({"action": "inspect", "sources": ["  "]}));
    assert_eq!(err, "A sources entry is blank");

    // The sidecar actions take a single source.
    let err = op_err(json!({
        "action": "export_sidecar",
        "sources": [first.display().to_string()],
        "sidecar": dir.join("s.json").display().to_string()
    }));
    assert_eq!(err, "The export_sidecar action takes a single source");
    let err = op_err(json!({
        "action": "import_sidecar",
        "sources": [first.display().to_string()],
        "sidecar": dir.join("s.json").display().to_string()
    }));
    assert_eq!(err, "The import_sidecar action takes a single source");
}

#[test]
fn input_validation_errors() {
    let dir = scratch("validation");
    let media = dir.join("song.wav");
    write_file(&media, &wav_fixture());
    let source = media.display().to_string();

    let err = op_err(json!({"action": "bogus", "source": source}));
    assert_eq!(
        err,
        "Unknown metadata_tag_editor action \"bogus\"; expected inspect, write, strip, export_sidecar or import_sidecar"
    );
    let err = op_err(json!({"action": 5, "source": source}));
    assert_eq!(err, "The action field must be text");
    let err = op_err(json!([]));
    assert_eq!(err, "The metadata_tag_editor input must be an object");
    let err = op_err(json!({"action": "inspect", "source": source, "bogus": 1}));
    assert_eq!(err, "Unknown metadata_tag_editor field \"bogus\"");
    let err = op_err(json!({"action": "inspect"}));
    assert_eq!(err, "Provide a source");
    let err = op_err(json!({"action": "inspect", "source": "  "}));
    assert_eq!(err, "The source path is blank");
    let err = op_err(json!({"action": "inspect", "source": 7}));
    assert_eq!(err, "The source field must be a path");

    let err = op_err(json!({"action": "write", "source": source, "tags": "x"}));
    assert_eq!(err, "The tags field must be an object");
    let err = op_err(json!({"action": "write", "source": source, "tags": {"bogus": "x"}}));
    assert_eq!(err, "Unknown metadata tag \"bogus\"");
    let err = op_err(json!({"action": "write", "source": source, "title": 5.5}));
    assert_eq!(err, "The title tag must be a whole number or text");
    let err = op_err(json!({"action": "write", "source": source, "title": true}));
    assert_eq!(err, "The title tag must be text, a number, or null");
    let err = op_err(json!({"action": "write", "source": source, "track": "abc"}));
    assert_eq!(err, "The track tag \"abc\" must be a whole number");
    let err = op_err(json!({"action": "write", "source": source, "language": "english"}));
    assert_eq!(
        err,
        "The language \"english\" must be three letters (for example eng)"
    );
    let err = op_err(json!({"action": "write", "source": source, "show": "X"}));
    assert_eq!(err, "The wav container does not carry the show tag");
    let err = op_err(json!({"action": "write", "source": source, "sidecar_format": "xml"}));
    assert_eq!(err, "The sidecar_format \"xml\" must be json or nfo");
    let err = op_err(json!({"action": "write", "source": source, "preserve_timestamps": "yes"}));
    assert_eq!(err, "The preserve_timestamps field must be true or false");

    let err = op_err(json!({
        "action": "write",
        "source": source,
        "title": "X",
        "output": dir.join("out.flac").display().to_string()
    }));
    assert_eq!(
        err,
        "The output extension \"flac\" does not match the source container wav"
    );
    let err = op_err(json!({
        "action": "write",
        "source": source,
        "title": "X",
        "output": dir.join("out.xyz").display().to_string()
    }));
    assert_eq!(
        err,
        "The output extension \"xyz\" is not a supported metadata container; supported: wav, flac, mp3, mp4, m4a, mov, mkv, webm, opus, ogg (Opus), aif, aiff, aifc, wv"
    );
    let err = op_err(json!({
        "action": "write",
        "source": source,
        "title": "X",
        "output": dir.join("out").display().to_string()
    }));
    assert_eq!(
        err,
        format!(
            "The output path {} has no container extension",
            dir.join("out").display()
        )
    );
    let err = op_err(json!({
        "action": "write",
        "source": source,
        "title": "X",
        "output": ""
    }));
    assert_eq!(err, "The output path is blank");

    // A numeric tag value is accepted as text.
    let target = dir.join("numeric.wav");
    write_file(&target, &wav_fixture());
    op_ok(json!({
        "action": "write",
        "source": target.display().to_string(),
        "title": 5
    }));
    let reread = op_ok(json!({"action": "inspect", "source": target.display().to_string()}));
    assert_eq!(reread["tags"]["title"], "5");

    // A null value removes the tag.
    op_ok(json!({
        "action": "write",
        "source": target.display().to_string(),
        "title": null
    }));
    let reread = op_ok(json!({"action": "inspect", "source": target.display().to_string()}));
    assert!(reread["tags"].get("title").is_none());
}

#[test]
fn preserve_timestamps_and_auto_export_nfo() {
    let dir = scratch("timestamps");
    let source = dir.join("song.wav");
    write_file(&source, &wav_fixture());
    let old = UNIX_EPOCH + Duration::from_secs(1_577_836_800); // 2020-01-01T00:00:00Z
    let file = fs::OpenOptions::new().write(true).open(&source).unwrap();
    file.set_times(
        std::fs::FileTimes::new()
            .set_accessed(old)
            .set_modified(old),
    )
    .unwrap();

    let target = dir.join("song-stamped.wav");
    op_ok(json!({
        "action": "write",
        "source": source.display().to_string(),
        "output": target.display().to_string(),
        "title": "Stamped"
    }));
    let stamped = fs::metadata(&target).unwrap().modified().unwrap();
    assert_eq!(
        stamped.duration_since(UNIX_EPOCH).unwrap().as_secs(),
        1_577_836_800,
        "the source timestamps are preserved by default"
    );

    let fresh = dir.join("song-fresh.wav");
    op_ok(json!({
        "action": "write",
        "source": source.display().to_string(),
        "output": fresh.display().to_string(),
        "title": "Fresh",
        "preserve_timestamps": false
    }));
    let fresh_time = fs::metadata(&fresh).unwrap().modified().unwrap();
    assert_ne!(
        fresh_time, stamped,
        "an explicit false takes the current time"
    );

    let nfo_target = dir.join("song-nfo.wav");
    let written = op_ok(json!({
        "action": "write",
        "source": source.display().to_string(),
        "output": nfo_target.display().to_string(),
        "title": "Nfo Title",
        "auto_export_nfo": true
    }));
    let nfo = written["nfo"].as_str().expect("the nfo path");
    assert_eq!(nfo, dir.join("song-nfo.nfo").display().to_string());
    let text = fs::read_to_string(dir.join("song-nfo.nfo")).unwrap();
    assert!(text.contains("<title>Nfo Title</title>"), "{text}");
}

// ---------------------------------------------------------------------------
// CLI surface
// ---------------------------------------------------------------------------

fn cli(data: &Path, args: &[&str]) -> (bool, String, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .args(args)
        .env("DISC_LIBRARY_DATA", data)
        .output()
        .expect("the CLI runs");
    (
        output.status.success(),
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

#[test]
fn cli_inspect_write_and_error_paths() {
    let dir = scratch("cli");
    let media = dir.join("song.wav");
    write_file(&media, &wav_fixture());
    let source = media.display().to_string();

    let (ok, stdout, stderr) = cli(
        &dir,
        &[
            "--metadata-tag-editor",
            &json!({"action": "inspect", "source": source}).to_string(),
        ],
    );
    assert!(ok, "{stderr}");
    let value: V = serde_json::from_str(stdout.trim()).expect("the stdout is JSON");
    assert_eq!(value["operation"], "metadata_tag_editor");
    assert_eq!(value["action"], "inspect");
    assert_eq!(value["container"], "wav");
    assert_eq!(value["tag_count"], 2);
    assert_eq!(value["tags"]["title"], "Old Title");

    let target = dir.join("song-tagged.wav");
    let (ok, stdout, stderr) = cli(
        &dir,
        &[
            "--metadata-tag-editor",
            &json!({
                "action": "write",
                "source": source,
                "output": target.display().to_string(),
                "title": "CLI Title"
            })
            .to_string(),
        ],
    );
    assert!(ok, "{stderr}");
    let value: V = serde_json::from_str(stdout.trim()).expect("the stdout is JSON");
    assert_eq!(value["action"], "write");
    assert_eq!(value["applied"]["title"], "CLI Title");
    let (ok, stdout, _) = cli(
        &dir,
        &[
            "--metadata-tag-editor",
            &json!({"action": "inspect", "source": target.display().to_string()}).to_string(),
        ],
    );
    assert!(ok);
    let value: V = serde_json::from_str(stdout.trim()).expect("the stdout is JSON");
    assert_eq!(value["tags"]["title"], "CLI Title");

    // The default action is inspect.
    let (ok, stdout, _) = cli(
        &dir,
        &[
            "--metadata-tag-editor",
            &json!({"source": target.display().to_string()}).to_string(),
        ],
    );
    assert!(ok);
    let value: V = serde_json::from_str(stdout.trim()).expect("the stdout is JSON");
    assert_eq!(value["action"], "inspect");

    // A spoofed file fails with a clear message and a non-zero status.
    let spoof = dir.join("fake.mp4");
    write_file(&spoof, &wav_fixture());
    let (ok, _, stderr) = cli(
        &dir,
        &[
            "--metadata-tag-editor",
            &json!({"action": "inspect", "source": spoof.display().to_string()}).to_string(),
        ],
    );
    assert!(!ok);
    assert!(
        stderr.contains("carries RIFF/WAVE bytes") && stderr.contains(".mp4"),
        "{stderr}"
    );

    // A malformed request fails too.
    let (ok, _, stderr) = cli(
        &dir,
        &[
            "--metadata-tag-editor",
            &json!({"action": "bogus", "source": source}).to_string(),
        ],
    );
    assert!(!ok);
    assert!(
        stderr.contains("Unknown metadata_tag_editor action"),
        "{stderr}"
    );
}

#[test]
fn cli_saved_defaults_flow_through_operation() {
    let dir = scratch("cli-settings");
    let media = dir.join("song.wav");
    write_file(&media, &wav_fixture());
    let source = media.display().to_string();

    let (ok, _, stderr) = cli(&dir, &["--settings-describe"]);
    assert!(ok, "{stderr}");

    // A saved default that carries a request field is refused.
    let (ok, _, stderr) = cli(
        &dir,
        &[
            "--settings-set",
            "metadata_tag_editor={\"action\":\"write\"}",
        ],
    );
    assert!(!ok);
    assert!(
        stderr.contains("Provide action with the operation, not as a saved default"),
        "{stderr}"
    );

    // A valid saved default steers the sidecar format.
    let (ok, _, stderr) = cli(
        &dir,
        &[
            "--settings-set",
            "metadata_tag_editor={\"sidecar_format\":\"nfo\"}",
        ],
    );
    assert!(ok, "{stderr}");
    let (ok, _, stderr) = cli(&dir, &["--settings-describe"]);
    assert!(ok, "{stderr}");

    let sidecar = dir.join("song");
    let (ok, stdout, stderr) = cli(
        &dir,
        &[
            "--metadata-tag-editor",
            &json!({"action": "export_sidecar", "source": source, "sidecar": sidecar.display().to_string()})
                .to_string(),
        ],
    );
    assert!(ok, "{stderr}");
    let value: V = serde_json::from_str(stdout.trim()).expect("the stdout is JSON");
    assert_eq!(value["format"], "nfo", "the saved default applies");
    assert!(dir.join("song.nfo").is_file());

    // An explicit request field outranks the saved default.
    let sidecar = dir.join("song2");
    let (ok, stdout, stderr) = cli(
        &dir,
        &[
            "--metadata-tag-editor",
            &json!({
                "action": "export_sidecar",
                "source": source,
                "sidecar": sidecar.display().to_string(),
                "sidecar_format": "json"
            })
            .to_string(),
        ],
    );
    assert!(ok, "{stderr}");
    let value: V = serde_json::from_str(stdout.trim()).expect("the stdout is JSON");
    assert_eq!(value["format"], "json");
    assert!(dir.join("song2.json").is_file());

    // An invalid saved value is refused at set time.
    let (ok, _, stderr) = cli(
        &dir,
        &[
            "--settings-set",
            "metadata_tag_editor={\"sidecar_format\":\"xml\"}",
        ],
    );
    assert!(!ok);
    assert!(
        stderr.contains("sidecar_format default must be json or nfo"),
        "{stderr}"
    );
}

#[test]
fn cli_saved_tag_defaults_must_be_text() {
    let dir = scratch("defaults");
    let studio = dir.join("studio.json");
    // A first good default so that the store holds something to protect.
    let (ok, _, stderr) = cli(
        &dir,
        &["--settings-set", "metadata_tag_editor={\"title\":\"Kept\"}"],
    );
    assert!(ok, "{stderr}");
    let before = fs::read(&studio).expect("the studio file is written");

    for field in [
        "title",
        "artist",
        "album",
        "date",
        "genre",
        "comment",
        "track",
        "show",
        "season",
        "episode",
        "copyright",
    ] {
        let (ok, _, stderr) = cli(
            &dir,
            &[
                "--settings-set",
                &format!("metadata_tag_editor={{\"{field}\":5}}"),
            ],
        );
        assert!(!ok, "the {field} default is refused");
        assert!(
            stderr.contains(&format!("The {field} default must be text.")),
            "the {field} default names itself: {stderr}"
        );
        assert_eq!(
            fs::read(&studio).expect("the studio file is readable"),
            before,
            "the refused {field} default left the studio file alone"
        );
    }

    // A good default is still accepted afterwards.
    let (ok, _, stderr) = cli(
        &dir,
        &["--settings-set", "metadata_tag_editor={\"title\":\"Kept\"}"],
    );
    assert!(ok, "{stderr}");
}

#[test]
fn cli_library_catalog_digest_must_be_a_flag() {
    let dir = scratch("catalog");
    let root = dir.join("library");
    fs::create_dir_all(&root).expect("the library folder is created");

    // The digest field is a flag, and a text value is refused.
    let (ok, _, stderr) = cli(
        &dir,
        &[
            "--library-catalog",
            &json!({"action": "scan", "root": root.display().to_string(), "digest": "yes"})
                .to_string(),
        ],
    );
    assert!(!ok, "a text digest is refused");
    assert!(
        stderr.contains("The catalog digest field must be true or false."),
        "the refusal names the field: {stderr}"
    );

    // A flag is accepted.
    let (ok, stdout, stderr) = cli(
        &dir,
        &[
            "--library-catalog",
            &json!({"action": "scan", "root": root.display().to_string(), "digest": true})
                .to_string(),
        ],
    );
    assert!(ok, "{stderr}");
    let value: V = serde_json::from_str(stdout.trim()).expect("the stdout is JSON");
    assert_eq!(value["action"], "scan");
    assert_eq!(value["root"], root.display().to_string());
}

// ---------------------------------------------------------------------------
// Served MCP surface
// ---------------------------------------------------------------------------

fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("an ephemeral port");
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    port
}

#[test]
fn served_rpc_serves_metadata_tag_editor() {
    let dir = scratch("rpc");
    let settings =
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n";
    fs::write(dir.join("settings"), settings).unwrap();
    let media = dir.join("song.wav");
    write_file(&media, &wav_fixture());
    let source = media.display().to_string();

    let port = free_port();
    let mut child: Child = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .arg("--serve")
        .arg(port.to_string())
        .env("DISC_LIBRARY_DATA", &dir)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("the served product starts");
    let mut stdout = BufReader::new(child.stdout.take().expect("the server stdout"));
    let mut line = String::new();
    stdout
        .read_line(&mut line)
        .expect("the server prints its address");
    assert!(line.trim().starts_with("http://127.0.0.1:"), "{line}");
    let stderr_drainer = {
        let stderr = child.stderr.take().expect("the server stderr");
        std::thread::spawn(move || {
            let mut stderr = stderr;
            let mut sink = Vec::new();
            let _ = stderr.read_to_end(&mut sink);
        })
    };

    let key = {
        let mut key = String::new();
        for _ in 0..100 {
            if let Ok(text) = fs::read_to_string(dir.join("server.key")) {
                if !text.trim().is_empty() {
                    key = text.trim().to_owned();
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        assert!(!key.is_empty(), "the bearer key appears");
        key
    };

    let post = |body: &V| -> V {
        let mut stream =
            TcpStream::connect(("127.0.0.1", port)).expect("the server accepts the connection");
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .expect("the read timeout is set");
        let payload = body.to_string();
        let head = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            payload.len()
        );
        stream
            .write_all(head.as_bytes())
            .expect("the request head is sent");
        stream
            .write_all(payload.as_bytes())
            .expect("the request body is sent");
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).expect("the response arrives");
        let split = raw
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("the response head ends");
        serde_json::from_slice(&raw[split + 4..]).expect("the response body is JSON")
    };

    // The operation is registered as a tool.
    let list = post(&json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}));
    let tools = list["result"]["tools"].as_array().expect("the tools list");
    assert!(
        tools
            .iter()
            .any(|tool| tool["name"] == "metadata_tag_editor"),
        "the operation is served: {tools:?}"
    );

    // The advertised schema names the fields it accepts and refuses the rest.
    let schema = tools
        .iter()
        .find(|tool| tool["name"] == "metadata_tag_editor")
        .map(|tool| tool["inputSchema"].clone())
        .expect("the tool is advertised");
    assert_eq!(
        schema["additionalProperties"],
        json!(false),
        "the schema refuses unknown fields: {schema:?}"
    );
    let properties = schema["properties"]
        .as_object()
        .expect("the schema names fields");
    assert!(properties.contains_key("input"), "{properties:?}");
    assert!(properties.contains_key("action"), "{properties:?}");
    assert!(properties.contains_key("source"), "{properties:?}");
    assert!(properties.contains_key("output"), "{properties:?}");
    assert!(properties.contains_key("sidecar"), "{properties:?}");
    assert!(properties.contains_key("overwrite"), "{properties:?}");
    let tags = properties
        .get("tags")
        .expect("the schema names the tag object");
    assert_eq!(tags["type"], "object", "{tags:?}");
    assert_eq!(
        tags["additionalProperties"],
        json!(false),
        "the tag object refuses unknown fields: {tags:?}"
    );
    let tag_properties = tags["properties"]
        .as_object()
        .expect("the tag object names fields");
    for tag in [
        "title",
        "artist",
        "album",
        "date",
        "genre",
        "comment",
        "track",
        "show",
        "season",
        "episode",
        "copyright",
        "language",
    ] {
        let field = tag_properties
            .get(tag)
            .unwrap_or_else(|| panic!("the tag object names {tag}: {tag_properties:?}"));
        let kinds = field["type"]
            .as_array()
            .map(|kinds| {
                kinds
                    .iter()
                    .filter_map(|kind| kind.as_str())
                    .collect::<Vec<_>>()
            })
            .unwrap_or_else(|| vec![field["type"].as_str().unwrap_or_default()]);
        assert!(
            kinds.contains(&"string"),
            "the {tag} field is text: {field:?}"
        );
    }

    // Inspect over RPC.
    let call = post(&json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {
            "name": "metadata_tag_editor",
            "arguments": {"input": {"action": "inspect", "source": source}}
        }
    }));
    let result = &call["result"];
    assert_ne!(
        result["isError"],
        json!(true),
        "{}",
        result["content"][0]["text"]
    );
    let content = &result["structuredContent"];
    assert_eq!(content["operation"], "metadata_tag_editor");
    assert_eq!(content["action"], "inspect");
    assert_eq!(content["container"], "wav");
    assert_eq!(content["tag_count"], 2);

    // Write over RPC.
    let target = dir.join("song-tagged.wav");
    let call = post(&json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {
            "name": "metadata_tag_editor",
            "arguments": {"input": {
                "action": "write",
                "source": source,
                "output": target.display().to_string(),
                "title": "RPC Title"
            }}
        }
    }));
    let result = &call["result"];
    assert_ne!(
        result["isError"],
        json!(true),
        "{}",
        result["content"][0]["text"]
    );
    assert_eq!(result["structuredContent"]["action"], "write");
    assert_eq!(result["structuredContent"]["applied"]["title"], "RPC Title");

    // A string input is accepted as well.
    let call = post(&json!({
        "jsonrpc": "2.0",
        "id": 4,
        "method": "tools/call",
        "params": {
            "name": "metadata_tag_editor",
            "arguments": {"input": json!({"action": "inspect", "source": target.display().to_string()}).to_string()}
        }
    }));
    let result = &call["result"];
    assert_ne!(
        result["isError"],
        json!(true),
        "{}",
        result["content"][0]["text"]
    );
    assert_eq!(result["structuredContent"]["tags"]["title"], "RPC Title");

    // Numeric fields and intentional clearing have one wire contract, both
    // directly and under the operation envelope.
    let music = dir.join("numeric.mp3");
    write_file(&music, &mp3_fixture());
    for wrapped in [false, true] {
        let request = json!({"action":"write","source":music,"track":3,"artist":null});
        let arguments = if wrapped { json!({"input":request}) } else { request };
        let reply = post(&json!({
            "jsonrpc":"2.0", "id":10, "method":"tools/call",
            "params":{"name":"metadata_tag_editor","arguments":arguments}
        }));
        assert_eq!(reply["result"]["structuredContent"]["applied"]["track"], "3", "{reply}");
    }
    let conflict = post(&json!({
        "jsonrpc":"2.0", "id":11, "method":"tools/call",
        "params":{"name":"metadata_tag_editor","arguments":{
            "action":"write","source":source,"sources":[music],"title":"Wrong target"
        }}
    }));
    assert!(conflict["error"].is_object() || conflict["result"]["isError"] == true);
    assert_eq!(op_ok(json!({"source":music}))["tags"]["track"], "3");
    let preview = post(&json!({
        "jsonrpc":"2.0","id":12,"method":"tools/call",
        "params":{"name":"metadata_tag_editor","arguments":{
            "action":"write","source":music,"tags":{"track":4},"preview":true
        }}
    }));
    assert_eq!(preview["result"]["structuredContent"]["after"]["track"], "4", "{preview}");
    assert_eq!(op_ok(json!({"source":music}))["tags"]["track"], "3");

    // The error path reports isError.
    let call = post(&json!({
        "jsonrpc": "2.0",
        "id": 5,
        "method": "tools/call",
        "params": {
            "name": "metadata_tag_editor",
            "arguments": {"input": {"action": "bogus"}}
        }
    }));
    let result = &call["result"];
    assert_eq!(result["isError"], json!(true));
    let text = result["content"][0]["text"].as_str().unwrap_or_default();
    assert!(
        text.contains("Unknown metadata_tag_editor action"),
        "{text}"
    );

    let _ = child.kill();
    let _ = child.wait();
    let _ = stderr_drainer.join();
}

#[test]
fn cli_and_rpc_saved_null_language_default_allows_wav_and_mp4_writes() {
    let dir = scratch("null-language-default");
    let settings =
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n";
    fs::write(dir.join("settings"), settings).unwrap();

    let wav_src = dir.join("song.wav");
    let mp4_src = dir.join("clip.mp4");
    let mp3_src = dir.join("track.mp3");
    write_file(&wav_src, &wav_fixture());
    write_file(&mp4_src, &mp4_fixture(b"isom"));
    write_file(&mp3_src, &mp3_fixture());

    // First give the MP3 a language tag so we can confirm saved and explicit removal.
    let (ok, _, stderr) = cli(
        &dir,
        &[
            "--metadata-tag-editor",
            &json!({
                "action": "write",
                "source": mp3_src.display().to_string(),
                "language": "spa"
            })
            .to_string(),
        ],
    );
    assert!(ok, "{stderr}");

    // Persist metadata_tag_editor={"language":null}.
    let (ok, _, stderr) = cli(
        &dir,
        &["--settings-set", "metadata_tag_editor={\"language\":null}"],
    );
    assert!(ok, "{stderr}");

    // Later CLI writes omitting language succeed on WAV and MP4.
    let wav_out = dir.join("song-out.wav");
    let (ok, stdout, stderr) = cli(
        &dir,
        &[
            "--metadata-tag-editor",
            &json!({
                "action": "write",
                "source": wav_src.display().to_string(),
                "output": wav_out.display().to_string(),
                "title": "WAV Title"
            })
            .to_string(),
        ],
    );
    assert!(ok, "WAV write must succeed with saved null language: {stderr}");
    let wav_res: V = serde_json::from_str(stdout.trim()).expect("WAV JSON");
    assert_eq!(wav_res["applied"]["title"], "WAV Title");
    assert_eq!(wav_res["removed"], json!([]));

    let mp4_out = dir.join("clip-out.mp4");
    let (ok, stdout, stderr) = cli(
        &dir,
        &[
            "--metadata-tag-editor",
            &json!({
                "action": "write",
                "source": mp4_src.display().to_string(),
                "output": mp4_out.display().to_string(),
                "title": "MP4 Title"
            })
            .to_string(),
        ],
    );
    assert!(ok, "MP4 write must succeed with saved null language: {stderr}");
    let mp4_res: V = serde_json::from_str(stdout.trim()).expect("MP4 JSON");
    assert_eq!(mp4_res["applied"]["title"], "MP4 Title");
    assert_eq!(mp4_res["removed"], json!([]));

    // Explicit "language": null on WAV and MP4 is still refused truthfully.
    for (src, name) in [(&wav_src, "wav"), (&mp4_src, "mp4")] {
        let (ok, _, stderr) = cli(
            &dir,
            &[
                "--metadata-tag-editor",
                &json!({
                    "action": "write",
                    "source": src.display().to_string(),
                    "title": "Nope",
                    "language": V::Null
                })
                .to_string(),
            ],
        );
        assert!(!ok, "explicit null language on {name} must still fail");
        assert!(
            stderr.contains(&format!("The {name} container does not carry the language tag")),
            "{stderr}"
        );
    }

    // Supported containers still apply the saved null language default on write.
    let mp3_out_saved = dir.join("track-saved-removed.mp3");
    let (ok, stdout, stderr) = cli(
        &dir,
        &[
            "--metadata-tag-editor",
            &json!({
                "action": "write",
                "source": mp3_src.display().to_string(),
                "output": mp3_out_saved.display().to_string(),
                "title": "MP3 Saved Null"
            })
            .to_string(),
        ],
    );
    assert!(ok, "{stderr}");
    let mp3_res: V = serde_json::from_str(stdout.trim()).expect("MP3 JSON");
    assert_eq!(mp3_res["removed"], json!(["language"]));
    let mp3_check = op_ok(json!({"action": "inspect", "source": mp3_out_saved.display().to_string()}));
    assert_eq!(mp3_check["tags"]["language"], V::Null);

    // Explicit language removal on MP3 keeps working.
    let mp3_out_explicit = dir.join("track-explicit-removed.mp3");
    let (ok, stdout, stderr) = cli(
        &dir,
        &[
            "--metadata-tag-editor",
            &json!({
                "action": "write",
                "source": mp3_src.display().to_string(),
                "output": mp3_out_explicit.display().to_string(),
                "language": V::Null
            })
            .to_string(),
        ],
    );
    assert!(ok, "{stderr}");
    let mp3_exp: V = serde_json::from_str(stdout.trim()).expect("MP3 explicit JSON");
    assert_eq!(mp3_exp["removed"], json!(["language"]));

    // MCP write on WAV also succeeds with saved {"language":null}.
    let port = free_port();
    let mut child: Child = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .arg("--serve")
        .arg(port.to_string())
        .env("DISC_LIBRARY_DATA", &dir)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("the served product starts");
    let mut stdout = BufReader::new(child.stdout.take().expect("the server stdout"));
    let mut line = String::new();
    stdout
        .read_line(&mut line)
        .expect("the server prints its address");
    assert!(line.trim().starts_with("http://127.0.0.1:"), "{line}");
    let stderr_drainer = {
        let stderr = child.stderr.take().expect("the server stderr");
        std::thread::spawn(move || {
            let mut stderr = stderr;
            let mut sink = Vec::new();
            let _ = stderr.read_to_end(&mut sink);
        })
    };
    let key = {
        let mut key = String::new();
        for _ in 0..100 {
            if let Ok(text) = fs::read_to_string(dir.join("server.key")) {
                if !text.trim().is_empty() {
                    key = text.trim().to_owned();
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        assert!(!key.is_empty(), "the bearer key appears");
        key
    };
    let mcp_wav_out = dir.join("song-mcp.wav");
    let payload = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "metadata_tag_editor",
            "arguments": {
                "action": "write",
                "source": wav_src.display().to_string(),
                "output": mcp_wav_out.display().to_string(),
                "title": "MCP WAV Title"
            }
        }
    })
    .to_string();
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect");
    stream
        .set_read_timeout(Some(Duration::from_secs(120)))
        .expect("timeout");
    let head = format!(
        "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        payload.len()
    );
    stream.write_all(head.as_bytes()).expect("head");
    stream.write_all(payload.as_bytes()).expect("body");
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).expect("response");
    let split = raw
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .expect("head ends");
    let call: V = serde_json::from_slice(&raw[split + 4..]).expect("JSON");
    let result = &call["result"];
    assert_ne!(
        result["isError"],
        json!(true),
        "MCP WAV write must succeed with saved null language: {}",
        result["content"][0]["text"]
    );
    assert_eq!(result["structuredContent"]["applied"]["title"], "MCP WAV Title");
    assert_eq!(result["structuredContent"]["removed"], json!([]));

    let _ = child.kill();
    let _ = child.wait();
    let _ = stderr_drainer.join();
}

#[test]
fn flac_streaminfo_only_write_strip_and_import_roundtrip() {
    let dir = scratch("flac-streaminfo-only");
    let audio = flac_audio();

    // 1. Valid RFC 9639 STREAMINFO-only FLAC (last-metadata-block flag 0x80 on STREAMINFO).
    let mut minimal = b"fLaC".to_vec();
    minimal.extend_from_slice(&flac_block(0, true, &vec![0u8; 34]));
    minimal.extend_from_slice(&audio);
    let minimal_path = dir.join("minimal.flac");
    write_file(&minimal_path, &minimal);

    let tagged_path = dir.join("minimal-tagged.flac");
    let write_res = op_ok(json!({
        "action": "write",
        "source": minimal_path.display().to_string(),
        "output": tagged_path.display().to_string(),
        "title": "Streaminfo Title",
        "artist": "Streaminfo Artist",
        "language": "eng"
    }));
    assert_eq!(write_res["applied"]["title"], "Streaminfo Title");
    assert_eq!(write_res["applied"]["artist"], "Streaminfo Artist");
    assert_eq!(write_res["applied"]["language"], "eng");

    let tagged_bytes = read_file(&tagged_path);
    assert_eq!(
        tagged_bytes[4], 0x00,
        "STREAMINFO must clear LAST_METADATA_BLOCK when VORBIS_COMMENT is inserted after it"
    );
    let vc_header_pos = 4 + 4 + 34;
    assert_eq!(
        tagged_bytes[vc_header_pos], 0x84,
        "inserted VORBIS_COMMENT must inherit LAST_METADATA_BLOCK (0x80 | 4)"
    );
    let inspected = op_ok(json!({
        "action": "inspect",
        "source": tagged_path.display().to_string()
    }));
    assert_eq!(inspected["tags"]["title"], "Streaminfo Title");
    assert_eq!(inspected["tags"]["artist"], "Streaminfo Artist");
    assert_eq!(inspected["tags"]["language"], "eng");

    // 2. strip -> write round-trip on a no-PADDING FLAC (STREAMINFO + VORBIS_COMMENT only).
    let stripped_path = dir.join("minimal-stripped.flac");
    op_ok(json!({
        "action": "strip",
        "source": tagged_path.display().to_string(),
        "output": stripped_path.display().to_string()
    }));
    let stripped_bytes = read_file(&stripped_path);
    assert_eq!(
        stripped_bytes[4], 0x80,
        "strip restores LAST_METADATA_BLOCK on STREAMINFO when no other metadata blocks remain"
    );

    let retagged_path = dir.join("minimal-retagged.flac");
    op_ok(json!({
        "action": "write",
        "source": stripped_path.display().to_string(),
        "output": retagged_path.display().to_string(),
        "title": "Back After Strip"
    }));
    let retagged = op_ok(json!({
        "action": "inspect",
        "source": retagged_path.display().to_string()
    }));
    assert_eq!(retagged["tags"]["title"], "Back After Strip");

    // 3. import_sidecar into a STREAMINFO-only FLAC also preserves block framing.
    let sidecar_path = dir.join("tags.json");
    op_ok(json!({
        "action": "export_sidecar",
        "source": tagged_path.display().to_string(),
        "sidecar": sidecar_path.display().to_string()
    }));
    let imported_path = dir.join("minimal-imported.flac");
    op_ok(json!({
        "action": "import_sidecar",
        "source": minimal_path.display().to_string(),
        "sidecar": sidecar_path.display().to_string(),
        "output": imported_path.display().to_string()
    }));
    let imported = op_ok(json!({
        "action": "inspect",
        "source": imported_path.display().to_string()
    }));
    assert_eq!(imported["tags"]["title"], "Streaminfo Title");
    assert_eq!(imported["tags"]["artist"], "Streaminfo Artist");
    assert_eq!(imported["tags"]["language"], "eng");
}

#[test]
fn cli_and_rpc_saved_non_null_container_defaults_allow_unsupported_containers() {
    let dir = scratch("non-null-container-defaults");
    let settings =
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n";
    fs::write(dir.join("settings"), settings).unwrap();

    let wav_src = dir.join("song.wav");
    let mp4_src = dir.join("clip.mp4");
    let m4a_src = dir.join("audio.m4a");
    let mov_src = dir.join("movie.mov");
    let mp3_src = dir.join("track.mp3");
    let flac_src = dir.join("lossless.flac");
    write_file(&wav_src, &wav_fixture());
    write_file(&mp4_src, &mp4_fixture(b"isom"));
    write_file(&m4a_src, &mp4_fixture(b"M4A "));
    write_file(&mov_src, &mp4_fixture(b"qt  "));
    write_file(&mp3_src, &mp3_fixture());
    write_file(&flac_src, &flac_fixture());

    // Persist metadata_tag_editor={"language":"eng"}.
    let (ok, _, stderr) = cli(
        &dir,
        &["--settings-set", "metadata_tag_editor={\"language\":\"eng\"}"],
    );
    assert!(ok, "{stderr}");

    // CLI writes omitting language succeed on WAV, MP4, M4A, and MOV — both with
    // explicit tags and with no explicit tags at all.
    for (src, ext) in [
        (&wav_src, "wav"),
        (&mp4_src, "mp4"),
        (&m4a_src, "m4a"),
        (&mov_src, "mov"),
    ] {
        let out = dir.join(format!("eng-default.{ext}"));
        let title = format!("EngDef {ext}");
        let (ok, stdout, stderr) = cli(
            &dir,
            &[
                "--metadata-tag-editor",
                &json!({
                    "action": "write",
                    "source": src.display().to_string(),
                    "output": out.display().to_string(),
                    "title": title
                })
                .to_string(),
            ],
        );
        assert!(
            ok,
            "{ext} write must succeed with saved language=eng: {stderr}"
        );
        let parsed: V = serde_json::from_str(stdout.trim()).expect("JSON");
        assert_eq!(parsed["applied"]["title"], title);
        assert!(
            parsed["applied"].get("language").is_none(),
            "{ext} must not inject unsupported saved language default: {parsed}"
        );
        assert_eq!(parsed["removed"], json!([]));
        let reread = op_ok(json!({"action": "inspect", "source": out.display().to_string()}));
        assert_eq!(reread["tags"]["title"], title);

        // No explicit tags at all also succeeds cleanly.
        let bare_out = dir.join(format!("eng-default-bare.{ext}"));
        let (ok, stdout, stderr) = cli(
            &dir,
            &[
                "--metadata-tag-editor",
                &json!({
                    "action": "write",
                    "source": src.display().to_string(),
                    "output": bare_out.display().to_string()
                })
                .to_string(),
            ],
        );
        assert!(
            ok,
            "{ext} bare write must succeed with saved language=eng: {stderr}"
        );
        let bare_parsed: V = serde_json::from_str(stdout.trim()).expect("bare JSON");
        assert_eq!(bare_parsed["applied"], json!({}));
        assert_eq!(bare_parsed["removed"], json!([]));

        // Explicit language (top-level or under tags) is STILL refused truthfully.
        for req in [
            json!({
                "action": "write",
                "source": src.display().to_string(),
                "title": "Refused",
                "language": "eng"
            }),
            json!({
                "action": "write",
                "source": src.display().to_string(),
                "tags": {"language": "fra"}
            }),
        ] {
            let (ok, _, stderr) = cli(&dir, &["--metadata-tag-editor", &req.to_string()]);
            assert!(!ok, "explicit language on {ext} must still be refused");
            assert!(
                stderr.contains(&format!("The {ext} container does not carry the language tag")),
                "{stderr}"
            );
        }
    }

    // Supported containers (MP3, FLAC) still receive the saved language="eng" default.
    for (src, ext) in [(&mp3_src, "mp3"), (&flac_src, "flac")] {
        let out = dir.join(format!("eng-default.{ext}"));
        let (ok, stdout, stderr) = cli(
            &dir,
            &[
                "--metadata-tag-editor",
                &json!({
                    "action": "write",
                    "source": src.display().to_string(),
                    "output": out.display().to_string(),
                    "title": "With Language"
                })
                .to_string(),
            ],
        );
        assert!(ok, "{ext} write must succeed with saved language=eng: {stderr}");
        let parsed: V = serde_json::from_str(stdout.trim()).expect("JSON");
        assert_eq!(parsed["applied"]["language"], "eng");
        let reread = op_ok(json!({"action": "inspect", "source": out.display().to_string()}));
        assert_eq!(reread["tags"]["language"], "eng");
    }

    // Saved container-specific defaults across show/season/episode/track/language
    // apply only the subset each container supports.
    let (ok, _, stderr) = cli(
        &dir,
        &[
            "--settings-set",
            "metadata_tag_editor={\"language\":\"eng\",\"show\":\"Archive Series\",\"season\":\"2\",\"episode\":\"5\",\"track\":\"3/10\",\"artist\":\"Default Artist\"}",
        ],
    );
    assert!(ok, "{stderr}");

    let wav_multi = dir.join("multi.wav");
    let (ok, stdout, stderr) = cli(
        &dir,
        &[
            "--metadata-tag-editor",
            &json!({
                "action": "write",
                "source": wav_src.display().to_string(),
                "output": wav_multi.display().to_string(),
                "title": "Multi WAV"
            })
            .to_string(),
        ],
    );
    assert!(ok, "WAV multi-default write must succeed: {stderr}");
    let wav_multi_res: V = serde_json::from_str(stdout.trim()).expect("WAV multi JSON");
    assert_eq!(wav_multi_res["applied"]["title"], "Multi WAV");
    assert_eq!(wav_multi_res["applied"]["artist"], "Default Artist");
    for skipped in ["language", "show", "season", "episode", "track"] {
        assert!(
            wav_multi_res["applied"].get(skipped).is_none(),
            "WAV must skip unsupported default {skipped}: {wav_multi_res}"
        );
    }

    let mp4_multi = dir.join("multi.mp4");
    let (ok, stdout, stderr) = cli(
        &dir,
        &[
            "--metadata-tag-editor",
            &json!({
                "action": "write",
                "source": mp4_src.display().to_string(),
                "output": mp4_multi.display().to_string(),
                "title": "Multi MP4"
            })
            .to_string(),
        ],
    );
    assert!(ok, "MP4 multi-default write must succeed: {stderr}");
    let mp4_multi_res: V = serde_json::from_str(stdout.trim()).expect("MP4 multi JSON");
    assert_eq!(mp4_multi_res["applied"]["show"], "Archive Series");
    assert_eq!(mp4_multi_res["applied"]["season"], "2");
    assert_eq!(mp4_multi_res["applied"]["episode"], "5");
    assert_eq!(mp4_multi_res["applied"]["track"], "3/10");
    assert!(
        mp4_multi_res["applied"].get("language").is_none(),
        "MP4 must skip unsupported default language: {mp4_multi_res}"
    );

    // Reset saved defaults to {"language":"eng"} and verify MCP writes on WAV and MP4.
    let (ok, _, stderr) = cli(
        &dir,
        &["--settings-set", "metadata_tag_editor={\"language\":\"eng\"}"],
    );
    assert!(ok, "{stderr}");

    let port = free_port();
    let mut child: Child = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .arg("--serve")
        .arg(port.to_string())
        .env("DISC_LIBRARY_DATA", &dir)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("the served product starts");
    let mut stdout = BufReader::new(child.stdout.take().expect("the server stdout"));
    let mut line = String::new();
    stdout
        .read_line(&mut line)
        .expect("the server prints its address");
    assert!(line.trim().starts_with("http://127.0.0.1:"), "{line}");
    let stderr_drainer = {
        let stderr = child.stderr.take().expect("the server stderr");
        std::thread::spawn(move || {
            let mut stderr = stderr;
            let mut sink = Vec::new();
            let _ = stderr.read_to_end(&mut sink);
        })
    };
    let key = {
        let mut key = String::new();
        for _ in 0..100 {
            if let Ok(text) = fs::read_to_string(dir.join("server.key")) {
                if !text.trim().is_empty() {
                    key = text.trim().to_owned();
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        assert!(!key.is_empty(), "the bearer key appears");
        key
    };
    let post = |body: &V| -> V {
        let payload = body.to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect");
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .expect("timeout");
        let head = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            payload.len()
        );
        stream.write_all(head.as_bytes()).expect("head");
        stream.write_all(payload.as_bytes()).expect("body");
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).expect("response");
        let split = raw
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("head ends");
        serde_json::from_slice(&raw[split + 4..]).expect("JSON")
    };

    for (id, src, ext) in [(1, &wav_src, "wav"), (2, &mp4_src, "mp4")] {
        let out = dir.join(format!("mcp-eng-default.{ext}"));
        let call = post(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": {
                "name": "metadata_tag_editor",
                "arguments": {
                    "action": "write",
                    "source": src.display().to_string(),
                    "output": out.display().to_string(),
                    "title": format!("MCP {ext}")
                }
            }
        }));
        let result = &call["result"];
        assert_ne!(
            result["isError"],
            json!(true),
            "MCP {ext} write must succeed with saved language=eng: {}",
            result["content"][0]["text"]
        );
        assert_eq!(result["structuredContent"]["applied"]["title"], format!("MCP {ext}"));
        assert!(result["structuredContent"]["applied"].get("language").is_none());
    }

    // Explicit language over MCP on WAV is still rejected.
    let call = post(&json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {
            "name": "metadata_tag_editor",
            "arguments": {
                "action": "write",
                "source": wav_src.display().to_string(),
                "language": "eng"
            }
        }
    }));
    let result = &call["result"];
    assert_eq!(result["isError"], json!(true));
    let err_text = result["content"][0]["text"].as_str().unwrap_or_default();
    assert!(
        err_text.contains("The wav container does not carry the language tag"),
        "{err_text}"
    );

    let _ = child.kill();
    let _ = child.wait();
    let _ = stderr_drainer.join();
}

// ---------------------------------------------------------------------------
// Remediation regression coverage (P1 / P2 audit blockers)
// ---------------------------------------------------------------------------

#[test]
fn slash_text_tags_round_trip_across_all_eight_containers() {
    let dir = scratch("slash-tags");
    let fixtures: [(&str, Vec<u8>); 8] = [
        ("track.wav", wav_fixture()),
        ("track.flac", flac_fixture()),
        ("track.mp3", mp3_fixture()),
        ("track.mp4", mp4_fixture(b"isom")),
        ("track.m4a", mp4_fixture(b"M4A ")),
        ("track.mov", mp4_fixture(b"qt  ")),
        ("track.mkv", mkv_fixture("matroska", "Old Song")),
        ("track.webm", mkv_fixture("webm", "Old Song")),
    ];

    for (name, bytes) in fixtures {
        let source = dir.join(name);
        let target = dir.join(format!("out-{name}"));
        write_file(&source, &bytes);
        let written = op_ok(json!({
            "action": "write",
            "source": source.display().to_string(),
            "output": target.display().to_string(),
            "title": "Side A / Side B",
            "artist": "AC/DC",
            "comment": "https://example.com/a / b"
        }));
        assert_eq!(written["applied"]["title"], "Side A / Side B", "{name}");
        assert_eq!(written["applied"]["artist"], "AC/DC", "{name}");
        assert_eq!(
            written["applied"]["comment"],
            "https://example.com/a / b",
            "{name}"
        );
        let reread = op_ok(json!({
            "action": "inspect",
            "source": target.display().to_string()
        }));
        assert_eq!(reread["tags"]["title"], "Side A / Side B", "{name}");
        assert_eq!(reread["tags"]["artist"], "AC/DC", "{name}");
        assert_eq!(
            reread["tags"]["comment"],
            "https://example.com/a / b",
            "{name}"
        );
    }
}

#[test]
fn flac_no_digital_trail_uses_empty_vendor_and_scrubs_forbidden_vendor() {
    let dir = scratch("flac-no-trail");

    // 1. STREAMINFO-only FLAC: newly created VORBIS_COMMENT must carry empty vendor string
    //    and zero forbidden provenance strings anywhere in output bytes.
    let bare = dir.join("bare.flac");
    let mut bare_bytes = b"fLaC".to_vec();
    bare_bytes.extend_from_slice(&flac_block(0, true, &[0u8; 34]));
    bare_bytes.extend_from_slice(&flac_audio());
    write_file(&bare, &bare_bytes);

    let out = dir.join("bare-tagged.flac");
    op_ok(json!({
        "action": "write",
        "source": bare.display().to_string(),
        "output": out.display().to_string(),
        "title": "Clean Track"
    }));
    let written = read_file(&out);
    let lower: Vec<u8> = written.iter().map(u8::to_ascii_lowercase).collect();
    for forbidden in [
        &b"disc-library"[..],
        &b"disclibrary"[..],
        &b"disclib"[..],
        &b"lavf"[..],
        &b"ffmpeg"[..],
    ] {
        assert!(
            !lower.windows(forbidden.len()).any(|w| w == forbidden),
            "written FLAC must never contain forbidden digital trail {:?}",
            String::from_utf8_lossy(forbidden)
        );
    }
    // Verify the VORBIS_COMMENT vendor length is exactly 0.
    // STREAMINFO is 4 + 34 = 38 bytes after "fLaC" -> VORBIS_COMMENT header at offset 42, payload at 46.
    assert_eq!(written[42] & 0x7F, 4);
    let vendor_len = u32::from_le_bytes([written[46], written[47], written[48], written[49]]);
    assert_eq!(vendor_len, 0, "new FLAC VORBIS_COMMENT vendor must be empty");

    // 2. Existing FLAC with forbidden vendor string gets scrubbed on rewrite.
    let tainted = dir.join("tainted.flac");
    let mut vc = Vec::new();
    let bad_vendor = b"disc-library-metadata";
    vc.extend_from_slice(&(bad_vendor.len() as u32).to_le_bytes());
    vc.extend_from_slice(bad_vendor);
    vc.extend_from_slice(&1u32.to_le_bytes());
    let entry = b"TITLE=Old";
    vc.extend_from_slice(&(entry.len() as u32).to_le_bytes());
    vc.extend_from_slice(entry);
    let mut tainted_bytes = b"fLaC".to_vec();
    tainted_bytes.extend_from_slice(&flac_block(0, false, &[0u8; 34]));
    tainted_bytes.extend_from_slice(&flac_block(4, true, &vc));
    tainted_bytes.extend_from_slice(&flac_audio());
    write_file(&tainted, &tainted_bytes);

    let cleaned = dir.join("cleaned.flac");
    op_ok(json!({
        "action": "write",
        "source": tainted.display().to_string(),
        "output": cleaned.display().to_string(),
        "title": "Scrubbed"
    }));
    let cleaned_bytes = read_file(&cleaned);
    assert!(
        !cleaned_bytes
            .windows(b"disc-library".len())
            .any(|w| w == b"disc-library"),
        "forbidden vendor string must be scrubbed on FLAC rewrite"
    );
    let cleaned_vendor_len = u32::from_le_bytes([
        cleaned_bytes[46],
        cleaned_bytes[47],
        cleaned_bytes[48],
        cleaned_bytes[49],
    ]);
    assert_eq!(cleaned_vendor_len, 0);
}

#[test]
fn matroska_rfc9559_targets_wrapper_and_preserves_scoped_track_chapter_tags() {
    let dir = scratch("mkv-rfc9559-scoped");
    let simple = |name: &str, value: &str| {
        let mut body = Vec::new();
        body.extend_from_slice(&test_ebml(TAG_NAME_ID, name.as_bytes()));
        body.extend_from_slice(&test_ebml(TAG_STRING_ID, value.as_bytes()));
        test_ebml(SIMPLE_TAG_ID, &body)
    };

    // Build an MKV with:
    //  1) A global <Tag><Targets><TargetTypeValue>50</TargetTypeValue></Targets><SimpleTag>TITLE=Movie</SimpleTag></Tag>
    //  2) A track-scoped <Tag><Targets><TagTrackUID>1</TagTrackUID></Targets><SimpleTag>DURATION=00:01:00</SimpleTag><SimpleTag>LANGUAGE=jpn</SimpleTag></Tag>
    //  3) A chapter-scoped <Tag><Targets><TagChapterUID>7</TagChapterUID></Targets><SimpleTag>TITLE=Chapter One</SimpleTag></Tag>
    let mut global_tag_body = Vec::new();
    global_tag_body.extend_from_slice(&test_ebml(
        TARGETS_ID,
        &test_ebml(TARGET_TYPE_VALUE_ID, &test_uint_bytes(50)),
    ));
    global_tag_body.extend_from_slice(&simple("TITLE", "Movie"));
    let global_tag = test_ebml(TAG_ID, &global_tag_body);

    let mut track_tag_body = Vec::new();
    track_tag_body.extend_from_slice(&test_ebml(
        TARGETS_ID,
        &test_ebml(TAG_TRACK_UID_ID, &test_uint_bytes(1)),
    ));
    track_tag_body.extend_from_slice(&simple("DURATION", "00:01:00"));
    track_tag_body.extend_from_slice(&simple("LANGUAGE", "jpn"));
    let track_tag = test_ebml(TAG_ID, &track_tag_body);

    let mut chapter_tag_body = Vec::new();
    chapter_tag_body.extend_from_slice(&test_ebml(
        TARGETS_ID,
        &test_ebml(TAG_CHAPTER_UID_ID, &test_uint_bytes(7)),
    ));
    chapter_tag_body.extend_from_slice(&simple("TITLE", "Chapter One"));
    let chapter_tag = test_ebml(TAG_ID, &chapter_tag_body);

    let mut tags_body = Vec::new();
    tags_body.extend_from_slice(&global_tag);
    tags_body.extend_from_slice(&track_tag);
    tags_body.extend_from_slice(&chapter_tag);
    let tags = test_ebml(TAGS_ID, &tags_body);
    let cluster = test_ebml(CLUSTER_ID, &[0x11, 0x22, 0x33, 0x44]);

    let header = test_ebml(EBML_ID, &test_ebml(DOCTYPE_ID, b"matroska"));
    let mut seg_body = Vec::new();
    seg_body.extend_from_slice(&tags);
    seg_body.extend_from_slice(&cluster);
    let mut mkv = header;
    mkv.extend_from_slice(&test_ebml(SEGMENT_ID, &seg_body));

    let source = dir.join("multi-target.mkv");
    write_file(&source, &mkv);

    // 1. Inspect must report ONLY file-level global tags, never track LANGUAGE or chapter TITLE.
    let inspect = op_ok(json!({"action": "inspect", "source": source.display().to_string()}));
    assert_eq!(inspect["tags"]["title"], "Movie");
    assert!(
        inspect["tags"].get("language").is_none(),
        "track-scoped LANGUAGE must not leak into file-level inspect: {inspect}"
    );

    // 2. Write updates global tags while preserving track_tag and chapter_tag verbatim
    //    and emitting valid RFC 9559 <Targets> (0x63C0) wrapping <TargetTypeValue> (0x68CA).
    let tagged = dir.join("multi-target-tagged.mkv");
    op_ok(json!({
        "action": "write",
        "source": source.display().to_string(),
        "output": tagged.display().to_string(),
        "artist": "Jane"
    }));
    let tagged_bytes = read_file(&tagged);
    let probed = probe_mkv(&tagged_bytes);
    assert_eq!(probed.target_type, Some(50));
    assert!(
        tagged_bytes.windows(track_tag.len()).any(|w| w == track_tag.as_slice()),
        "track-scoped <Tag> must survive write byte-for-byte"
    );
    assert!(
        tagged_bytes.windows(chapter_tag.len()).any(|w| w == chapter_tag.as_slice()),
        "chapter-scoped <Tag> must survive write byte-for-byte"
    );

    // 3. Strip removes global tags while keeping scoped track and chapter <Tag> elements intact.
    let stripped = dir.join("multi-target-stripped.mkv");
    op_ok(json!({
        "action": "strip",
        "source": tagged.display().to_string(),
        "output": stripped.display().to_string()
    }));
    let stripped_bytes = read_file(&stripped);
    let after_strip = op_ok(json!({"action": "inspect", "source": stripped.display().to_string()}));
    assert_eq!(after_strip["tag_count"], 0);
    assert!(
        stripped_bytes.windows(track_tag.len()).any(|w| w == track_tag.as_slice()),
        "track-scoped <Tag> must survive strip byte-for-byte"
    );
    assert!(
        stripped_bytes.windows(chapter_tag.len()).any(|w| w == chapter_tag.as_slice()),
        "chapter-scoped <Tag> must survive strip byte-for-byte"
    );

    // 4. Writing tags to a tagless MKV creates valid <Tag><Targets><TargetTypeValue>50</TargetTypeValue></Targets>.
    let tagless_path = dir.join("tagless.mkv");
    let mut tagless = test_ebml(EBML_ID, &test_ebml(DOCTYPE_ID, b"matroska"));
    tagless.extend_from_slice(&test_ebml(SEGMENT_ID, &cluster));
    write_file(&tagless_path, &tagless);
    let added = dir.join("tagless-added.mkv");
    op_ok(json!({
        "action": "write",
        "source": tagless_path.display().to_string(),
        "output": added.display().to_string(),
        "artist": "Jane"
    }));
    let added_bytes = read_file(&added);
    let added_probe = probe_mkv(&added_bytes);
    assert_eq!(added_probe.target_type, Some(50));
    assert!(
        added_bytes.windows(2).any(|w| w == [0x63, 0xC0]),
        "newly created MKV Tag must contain RFC 9559 Targets (0x63C0)"
    );
}

#[test]
fn r16_streaming_under_tight_standard_ceiling_and_yolo_unbounded_mode() {
    use disc_library::memory_budget::{self, BudgetConfig, Ceiling, ResourceMode};

    let _exclusive = BUDGET_LOCK.write().unwrap_or_else(|e| e.into_inner());
    let run_ok = |input: V| -> V {
        operation(&input)
            .unwrap_or_else(|error| panic!("the operation succeeds: {error} for {input}"))
    };
    let run_err = |input: V| -> String {
        match operation(&input) {
            Ok(value) => panic!("the operation must fail: {value} for {input}"),
            Err(text) => text,
        }
    };

    let dir = scratch("r16-streaming");
    let saved = memory_budget::shared_config();
    struct Restore(BudgetConfig);
    impl Drop for Restore {
        fn drop(&mut self) {
            memory_budget::apply_shared_config(self.0);
        }
    }
    let _restore = Restore(saved);

    // Build a 1.5 MiB WAV, and 1.5 MiB MKV (Cluster) —
    // each > 12x larger than the 128 KiB Standard ceiling we configure below!
    let payload_len = 1536 * 1024;
    let payload = vec![0x5Au8; payload_len];

    // Large WAV
    let mut big_wav = Vec::with_capacity(payload_len + 64);
    let fmt = [
        1u8, 0, 1, 0, 0x44, 0xAC, 0, 0, 0x88, 0x58, 1, 0, 2, 0, 16, 0,
    ];
    let body_len = 4 + 8 + fmt.len() + 8 + payload.len();
    big_wav.extend_from_slice(b"RIFF");
    big_wav.extend_from_slice(&(body_len as u32).to_le_bytes());
    big_wav.extend_from_slice(b"WAVE");
    big_wav.extend_from_slice(b"fmt ");
    big_wav.extend_from_slice(&(fmt.len() as u32).to_le_bytes());
    big_wav.extend_from_slice(&fmt);
    big_wav.extend_from_slice(b"data");
    big_wav.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    big_wav.extend_from_slice(&payload);
    let wav_src = dir.join("big.wav");
    write_file(&wav_src, &big_wav);

    // Large MKV (Cluster = 1.5 MiB)
    let big_cluster = test_ebml(CLUSTER_ID, &payload);
    let mut big_mkv = test_ebml(EBML_ID, &test_ebml(DOCTYPE_ID, b"matroska"));
    big_mkv.extend_from_slice(&test_ebml(SEGMENT_ID, &big_cluster));
    let mkv_src = dir.join("big.mkv");
    write_file(&mkv_src, &big_mkv);

    // Configure a strict Standard ceiling of 128 KiB (12x smaller than the 1.5 MiB files).
    memory_budget::apply_shared_config(BudgetConfig {
        mode: ResourceMode::Standard,
        ceiling: Ceiling::Bytes(128 * 1024),
        reserve: None,
    });

    // Both 1.5 MiB files MUST succeed via streaming I/O under the 128 KiB Standard ceiling!
    let wav_out = dir.join("big-tagged.wav");
    run_ok(json!({
        "action": "write",
        "source": wav_src.display().to_string(),
        "output": wav_out.display().to_string(),
        "title": "Streamed Under 128 KiB"
    }));
    assert_eq!(wav_data_payload(&read_file(&wav_out)).len(), payload_len);
    assert_eq!(
        run_ok(json!({"action": "inspect", "source": wav_out.display().to_string()}))["tags"]["title"],
        "Streamed Under 128 KiB"
    );

    let mkv_out = dir.join("big-tagged.mkv");
    run_ok(json!({
        "action": "write",
        "source": mkv_src.display().to_string(),
        "output": mkv_out.display().to_string(),
        "title": "Streamed MKV"
    }));
    let mkv_inspect = run_ok(json!({"action": "inspect", "source": mkv_out.display().to_string()}));
    assert_eq!(mkv_inspect["tags"]["title"], "Streamed MKV");

    // Now test a metadata block larger than a tight 16 KiB Standard ceiling:
    // Standard mode truthfully refuses it, while YOLO mode lifts the ceiling and succeeds!
    let big_comment = "X".repeat(32 * 1024);
    let big_meta_flac = dir.join("big-meta.flac");
    write_file(&big_meta_flac, &flac_fixture_with(&[("COMMENT", &big_comment)]));

    memory_budget::apply_shared_config(BudgetConfig {
        mode: ResourceMode::Standard,
        ceiling: Ceiling::Bytes(16 * 1024),
        reserve: None,
    });
    let err = run_err(json!({
        "action": "inspect",
        "source": big_meta_flac.display().to_string()
    }));
    assert!(
        err.contains("memory budget ceiling"),
        "Standard mode must truthfully refuse metadata exceeding ceiling: {err}"
    );
    let sidecar = dir.join("padded.json");
    let mut padded = String::from(r#"{"format":"media-metadata-sidecar","tags":{"title":"Small"}}"#);
    padded.extend(std::iter::repeat_n(' ', 2 * 1024 * 1024));
    fs::write(&sidecar, padded).unwrap();
    let import = json!({"action":"import_sidecar","source":wav_src,"sidecar":sidecar});
    assert!(run_err(import.clone()).contains("memory budget ceiling"));
    assert_eq!(fs::read(&wav_src).unwrap(), big_wav);
    let oversized = json!({"action":"write","source":wav_src,"title":"Z".repeat(32768)});
    assert!(run_err(oversized).contains("memory budget ceiling"));

    memory_budget::apply_shared_config(BudgetConfig {
        mode: ResourceMode::Yolo,
        ceiling: Ceiling::Bytes(16 * 1024),
        reserve: None,
    });
    let yolo_ok = run_ok(json!({
        "action": "inspect",
        "source": big_meta_flac.display().to_string()
    }));
    assert_eq!(yolo_ok["tags"]["comment"], big_comment);
    assert_eq!(run_ok(import)["applied"]["title"], "Small");
}

#[test]
fn spoofed_mp4_extension_reports_truthful_container_bytes() {
    let dir = scratch("spoof-msgs");
    let cases: [(&str, Vec<u8>, &str); 4] = [
        ("wav-as.mp4", wav_fixture(), "carries RIFF/WAVE bytes"),
        ("flac-as.mp4", flac_fixture(), "carries fLaC bytes"),
        ("mp3-as.mp4", mp3_fixture(), "carries MP3/ID3 audio bytes"),
        (
            "mkv-as.mp4",
            mkv_fixture("matroska", "Old"),
            "is a matroska document",
        ),
    ];
    for (name, bytes, expected_phrase) in cases {
        let path = dir.join(name);
        write_file(&path, &bytes);
        let err = op_err(json!({"action": "inspect", "source": path.display().to_string()}));
        assert!(
            err.contains(expected_phrase) && err.contains(".mp4"),
            "spoofed {name} error must describe actual bytes: {err}"
        );
        assert!(
            !err.contains("does not carry") && !err.contains("does not start"),
            "spoofed {name} error must not be logically inverted: {err}"
        );
    }
}

#[test]
fn mp3_id3v1_inspect_fallback_write_sync_and_strip_reporting() {
    let dir = scratch("mp3-id3v1");
    let source = dir.join("v1only.mp3");
    let mut v1 = [0u8; 128];
    v1[0..3].copy_from_slice(b"TAG");
    v1[3..11].copy_from_slice(b"V1 Title");
    v1[33..42].copy_from_slice(b"V1 Artist");
    v1[63..71].copy_from_slice(b"V1 Album");
    v1[93..97].copy_from_slice(b"1999");
    v1[97..107].copy_from_slice(b"V1 Comment");
    v1[125] = 0;
    v1[126] = 4;
    v1[127] = 17; // Rock

    let mut bytes = mp3_audio();
    bytes.extend_from_slice(&v1);
    write_file(&source, &bytes);

    // Inspect reads ID3v1 fields when ID3v2 is absent.
    let inspect = op_ok(json!({"action": "inspect", "source": source.display().to_string()}));
    assert_eq!(inspect["tag_count"], 7);
    assert_eq!(inspect["tags"]["title"], "V1 Title");
    assert_eq!(inspect["tags"]["artist"], "V1 Artist");
    assert_eq!(inspect["tags"]["album"], "V1 Album");
    assert_eq!(inspect["tags"]["date"], "1999");
    assert_eq!(inspect["tags"]["comment"], "V1 Comment");
    assert_eq!(inspect["tags"]["track"], "4");
    assert_eq!(inspect["tags"]["genre"], "Rock");

    // Write updates title, preserves untouched V1 tags in ID3v2.4, and leaves ZERO stale "V1 Title" bytes.
    let updated = dir.join("v1-updated.mp3");
    op_ok(json!({
        "action": "write",
        "source": source.display().to_string(),
        "output": updated.display().to_string(),
        "title": "Updated Title"
    }));
    let updated_bytes = read_file(&updated);
    assert!(
        !updated_bytes.windows(b"V1 Title".len()).any(|w| w == b"V1 Title"),
        "stale ID3v1 title must not survive write"
    );
    let reread = op_ok(json!({"action": "inspect", "source": updated.display().to_string()}));
    assert_eq!(reread["tags"]["title"], "Updated Title");
    assert_eq!(reread["tags"]["artist"], "V1 Artist");
    assert_eq!(reread["tags"]["track"], "4");
    assert_eq!(reread["tags"]["genre"], "Rock");

    // Removing a tag removes it from both ID3v2 and ID3v1 so verify_written passes.
    let removed_title = dir.join("v1-removed-title.mp3");
    op_ok(json!({
        "action": "write",
        "source": source.display().to_string(),
        "output": removed_title.display().to_string(),
        "title": V::Null
    }));
    let reread2 = op_ok(json!({"action": "inspect", "source": removed_title.display().to_string()}));
    assert!(reread2["tags"].get("title").is_none());
    assert_eq!(reread2["tags"]["artist"], "V1 Artist");

    // Strip on ID3v1-only MP3 removes ID3v1 and reports all 7 tags in `removed`.
    let stripped = dir.join("v1-stripped.mp3");
    let strip_res = op_ok(json!({
        "action": "strip",
        "source": source.display().to_string(),
        "output": stripped.display().to_string()
    }));
    assert_eq!(strip_res["removed"].as_array().unwrap().len(), 7);
    assert_eq!(read_file(&stripped), mp3_audio());
}

#[test]
fn import_sidecar_validates_tag_values_and_supports_legacy_marker() {
    let dir = scratch("import-validate");
    let source = dir.join("song.flac");
    write_file(&source, &flac_fixture());

    // Invalid track in JSON sidecar must be rejected.
    let bad_track = dir.join("bad-track.json");
    fs::write(
        &bad_track,
        "{\"format\":\"media-metadata-sidecar\",\"tags\":{\"track\":\"not-a-number\"}}",
    )
    .unwrap();
    let err = op_err(json!({
        "action": "import_sidecar",
        "source": source.display().to_string(),
        "sidecar": bad_track.display().to_string()
    }));
    assert!(
        err.contains("whole number"),
        "import_sidecar must validate track number: {err}"
    );

    // Invalid language in NFO sidecar must be rejected.
    let bad_lang = dir.join("bad-lang.nfo");
    fs::write(
        &bad_lang,
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<metadata>\n  <language>english</language>\n</metadata>\n",
    )
    .unwrap();
    let err = op_err(json!({
        "action": "import_sidecar",
        "source": source.display().to_string(),
        "sidecar": bad_lang.display().to_string()
    }));
    assert!(
        err.contains("three letters"),
        "import_sidecar must validate language: {err}"
    );

    // Legacy "disc-library-sidecar" marker remains accepted on read for migration compatibility.
    let legacy = dir.join("legacy.json");
    fs::write(
        &legacy,
        "{\"format\":\"disc-library-sidecar\",\"tags\":{\"title\":\"Migrated\",\"language\":\"ENG\"}}",
    )
    .unwrap();
    let migrated_out = dir.join("migrated.flac");
    op_ok(json!({
        "action": "import_sidecar",
        "source": source.display().to_string(),
        "output": migrated_out.display().to_string(),
        "sidecar": legacy.display().to_string()
    }));
    let reread = op_ok(json!({"action": "inspect", "source": migrated_out.display().to_string()}));
    assert_eq!(reread["tags"]["title"], "Migrated");
    assert_eq!(reread["tags"]["language"], "eng");
}

#[test]
fn mov_quicktime_udta_language_codes_multilang_and_utf16_bom() {
    let dir = scratch("mov-qt-udta");
    // Build a QuickTime .mov with direct udta atoms using English (0x15C7),
    // multi-language ASCII records, and UTF-16BE with BOM.
    let mut title_payload = Vec::new();
    title_payload.extend_from_slice(&5u16.to_be_bytes());
    title_payload.extend_from_slice(&0x15C7u16.to_be_bytes());
    title_payload.extend_from_slice(b"Hello");
    title_payload.extend_from_slice(&7u16.to_be_bytes());
    title_payload.extend_from_slice(&0x1A45u16.to_be_bytes());
    title_payload.extend_from_slice(b"Bonjour");

    let mut artist_payload = Vec::new();
    artist_payload.extend_from_slice(&12u16.to_be_bytes());
    artist_payload.extend_from_slice(&0x15C7u16.to_be_bytes());
    artist_payload.extend_from_slice(&[0xFE, 0xFF]);
    for ch in "Alice".encode_utf16() {
        artist_payload.extend_from_slice(&ch.to_be_bytes());
    }

    let mut udta_body = Vec::new();
    udta_body.extend_from_slice(&mp4_box(b"\xa9nam", &title_payload));
    udta_body.extend_from_slice(&mp4_box(b"\xa9ART", &artist_payload));
    let moov = mp4_box(b"moov", &mp4_box(b"udta", &udta_body));
    let mut ftyp_body = Vec::new();
    ftyp_body.extend_from_slice(b"qt  ");
    ftyp_body.extend_from_slice(&0u32.to_be_bytes());
    ftyp_body.extend_from_slice(b"qt  ");
    let mut mov = mp4_box(b"ftyp", &ftyp_body);
    mov.extend_from_slice(&moov);
    mov.extend_from_slice(&mp4_box(b"mdat", &[0u8; 8]));

    let path = dir.join("clip.mov");
    write_file(&path, &mov);
    let inspect = op_ok(json!({"action": "inspect", "source": path.display().to_string()}));
    assert_eq!(inspect["tags"]["title"], "Hello");
    assert_eq!(inspect["tags"]["artist"], "Alice");
}

#[test]
fn mp3_id3v22_layer1_padding_and_apev2_lyrics3_trailers() {
    let dir = scratch("mp3-v22-ape-l1");

    // 1. ID3v2.2 with encoding byte on TT2 & COM + APEv2 trailer + Lyrics3v2 trailer.
    let v22_frame = |id: &[u8; 3], payload: &[u8]| -> Vec<u8> {
        let len = payload.len();
        let mut out = Vec::with_capacity(6 + len);
        out.extend_from_slice(id);
        out.push((len >> 16) as u8);
        out.push((len >> 8) as u8);
        out.push(len as u8);
        out.extend_from_slice(payload);
        out
    };
    let mut v22_body = Vec::new();
    v22_body.extend_from_slice(&v22_frame(b"TT2", b"\x00V22 Title"));
    v22_body.extend_from_slice(&v22_frame(b"COM", b"\x00eng\x00V22 Comment"));
    let mut mp3 = b"ID3".to_vec();
    mp3.push(2);
    mp3.push(0);
    mp3.push(0);
    mp3.extend_from_slice(&synchsafe(v22_body.len()));
    mp3.extend_from_slice(&v22_body);
    mp3.extend_from_slice(&mp3_audio());

    // Append Lyrics3v2 trailer (`LYRICSBEGIN` + `IND00003110` + 6-digit size + `LYRICS200`).
    let lyrics_body = b"LYRICSBEGININD00003110";
    mp3.extend_from_slice(lyrics_body);
    mp3.extend_from_slice(format!("{:06}", lyrics_body.len()).as_bytes());
    mp3.extend_from_slice(b"LYRICS200");

    // Append minimal APEv2 footer (32 bytes, header bit 0, size = 32).
    let mut ape = [0u8; 32];
    ape[0..8].copy_from_slice(b"APETAGEX");
    ape[8..12].copy_from_slice(&2000u32.to_le_bytes());
    ape[12..16].copy_from_slice(&32u32.to_le_bytes());
    mp3.extend_from_slice(&ape);

    let path = dir.join("v22-ape.mp3");
    write_file(&path, &mp3);
    let inspect = op_ok(json!({"action": "inspect", "source": path.display().to_string()}));
    assert_eq!(inspect["tags"]["title"], "V22 Title");
    assert_eq!(inspect["tags"]["comment"], "V22 Comment");

    let out = dir.join("v22-ape-written.mp3");
    op_ok(json!({
        "action": "write",
        "source": path.display().to_string(),
        "output": out.display().to_string(),
        "artist": "New Artist"
    }));
    let reread = op_ok(json!({"action": "inspect", "source": out.display().to_string()}));
    assert_eq!(reread["tags"]["title"], "V22 Title");
    assert_eq!(reread["tags"]["comment"], "V22 Comment");
    assert_eq!(reread["tags"]["artist"], "New Artist");

    // 2. MPEG-1 Layer I padded frame (140 bytes, 4-byte slot padding).
    let mut l1_mp3 = Vec::new();
    let mut frame = vec![0xFF, 0xFE, 0x42, 0x00];
    frame.resize(140, 0xAA);
    l1_mp3.extend_from_slice(&frame);
    l1_mp3.extend_from_slice(&frame);
    let l1_path = dir.join("layer1.mp3");
    write_file(&l1_path, &l1_mp3);
    let l1_inspect = op_ok(json!({"action": "inspect", "source": l1_path.display().to_string()}));
    assert_eq!(l1_inspect["container"], "mp3");
    assert_eq!(l1_inspect["tag_count"], 0);
}

#[test]
fn mp3_id3v22_preserves_pic_artwork_and_unmapped_frames_on_write() {
    let dir = scratch("mp3-v22-pic");
    let v22_frame = |id: &[u8; 3], payload: &[u8]| -> Vec<u8> {
        let len = payload.len();
        let mut out = Vec::with_capacity(6 + len);
        out.extend_from_slice(id);
        out.push((len >> 16) as u8);
        out.push((len >> 8) as u8);
        out.push(len as u8);
        out.extend_from_slice(payload);
        out
    };
    let build_v22 = |frames: &[(&[u8; 3], &[u8])]| -> Vec<u8> {
        let mut body = Vec::new();
        for (id, payload) in frames {
            body.extend_from_slice(&v22_frame(id, payload));
        }
        let mut mp3 = b"ID3".to_vec();
        mp3.push(2);
        mp3.push(0);
        mp3.push(0);
        mp3.extend_from_slice(&synchsafe(body.len()));
        mp3.extend_from_slice(&body);
        mp3.extend_from_slice(&mp3_audio());
        mp3
    };

    // Case 1: Standard ID3v2.2 frames (PIC JPG + PIC PNG + TCM + TPA + TBP + ULT)
    // upgrade cleanly to ID3v2.4 with APIC MIME conversion and zero dropped frames.
    let jpeg_bytes: Vec<u8> = vec![0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, b'J', b'F', b'I', b'F', 0xFF, 0xD9];
    let mut pic_jpg = vec![0x00, b'J', b'P', b'G', 0x03];
    pic_jpg.extend_from_slice(b"Front\0");
    pic_jpg.extend_from_slice(&jpeg_bytes);

    let png_bytes: Vec<u8> = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0xDE, 0xAD, 0xBE, 0xEF];
    let mut pic_png = vec![0x01, b'P', b'N', b'G', 0x04, 0xFF, 0xFE, b'B', 0x00, 0x00, 0x00];
    pic_png.extend_from_slice(&png_bytes);

    let src1 = dir.join("v22-standard.mp3");
    write_file(
        &src1,
        &build_v22(&[
            (b"TT2", b"\x00Old V22 Title"),
            (b"PIC", &pic_jpg),
            (b"PIC", &pic_png),
            (b"TCM", b"\x00J. S. Bach"),
            (b"TPA", b"\x001/2"),
            (b"TBP", b"\x00120"),
            (b"ULT", b"\x00eng\x00La la la"),
        ]),
    );

    let out1 = dir.join("v22-standard-edited.mp3");
    op_ok(json!({
        "action": "write",
        "source": src1.display().to_string(),
        "output": out1.display().to_string(),
        "title": "New V22 Title"
    }));
    let reread1 = op_ok(json!({"action": "inspect", "source": out1.display().to_string()}));
    assert_eq!(reread1["tags"]["title"], "New V22 Title");

    let out1_bytes = read_file(&out1);
    assert_eq!(out1_bytes[3], 4, "standard v2.2 upgrades cleanly to v2.4");
    let frames1 = mp3_frames(&out1_bytes);
    let apics: Vec<&Vec<u8>> = frames1
        .iter()
        .filter(|(id, _)| id == "APIC")
        .map(|(_, p)| p)
        .collect();
    assert_eq!(apics.len(), 2, "both PIC cover art frames must survive as APIC");
    assert_eq!(apics[0][0], 0x00);
    assert_eq!(&apics[0][1..12], b"image/jpeg\0");
    assert_eq!(apics[0][12], 0x03);
    assert_eq!(&apics[0][13..19], b"Front\0");
    assert_eq!(&apics[0][19..], jpeg_bytes.as_slice());

    assert_eq!(apics[1][0], 0x01);
    assert_eq!(&apics[1][1..11], b"image/png\0");
    assert_eq!(apics[1][11], 0x04);
    assert!(apics[1].ends_with(&png_bytes), "PNG artwork bytes survive verbatim");

    let find_frame = |id: &str| {
        frames1
            .iter()
            .find(|(fid, _)| fid == id)
            .map(|(_, p)| p.clone())
    };
    assert_eq!(find_frame("TCOM").as_deref(), Some(&b"\x00J. S. Bach"[..]));
    assert_eq!(find_frame("TPOS").as_deref(), Some(&b"\x001/2"[..]));
    assert_eq!(find_frame("TBPM").as_deref(), Some(&b"\x00120"[..]));
    assert_eq!(find_frame("USLT").as_deref(), Some(&b"\x00eng\x00La la la"[..]));

    // Case 2: Unmappable v2.2 frames (proprietary XYZ + RVA) force lossless v2.2
    // retention so PIC, TCM, XYZ, and RVA all survive verbatim alongside Unicode edits.
    let src2 = dir.join("v22-custom.mp3");
    write_file(
        &src2,
        &build_v22(&[
            (b"TT2", b"\x00Custom V22"),
            (b"PIC", &pic_jpg),
            (b"TCM", b"\x00Composer Name"),
            (b"RVA", &[0x01, 0x02, 0x03, 0x04]),
            (b"XYZ", b"\x00opaque-custom-payload"),
        ]),
    );
    let out2 = dir.join("v22-custom-edited.mp3");
    op_ok(json!({
        "action": "write",
        "source": src2.display().to_string(),
        "output": out2.display().to_string(),
        "title": "V22 T\u{00ee}tle \u{2713}",
        "comment": "Note \u{2713}"
    }));
    let reread2 = op_ok(json!({"action": "inspect", "source": out2.display().to_string()}));
    assert_eq!(reread2["tags"]["title"], "V22 T\u{00ee}tle \u{2713}");
    assert_eq!(reread2["tags"]["comment"], "Note \u{2713}");

    let out2_bytes = read_file(&out2);
    assert_eq!(out2_bytes[3], 2, "unmappable v2.2 frames retain ID3v2.2 container");
    assert!(
        out2_bytes.windows(pic_jpg.len()).any(|w| w == pic_jpg.as_slice()),
        "PIC artwork payload survives verbatim in ID3v2.2 retention mode"
    );
    assert!(
        out2_bytes.windows(b"Composer Name".len()).any(|w| w == b"Composer Name"),
        "TCM survives verbatim in ID3v2.2 retention mode"
    );
    assert!(
        out2_bytes
            .windows(b"opaque-custom-payload".len())
            .any(|w| w == b"opaque-custom-payload"),
        "custom XYZ frame survives verbatim in ID3v2.2 retention mode"
    );
    assert!(
        out2_bytes.windows(7).any(|w| w == b"RVA\x00\x00\x04\x01"),
        "RVA frame survives verbatim in ID3v2.2 retention mode"
    );
}

#[test]
fn mp3_blank_or_null_comm_language_and_non_three_letter_tlan_survive_unrelated_edits() {
    let dir = scratch("mp3-lang-resilience");
    let build_v24 = |frames: &[(&str, &[u8])]| -> Vec<u8> {
        let mut body = Vec::new();
        for (id, payload) in frames {
            body.extend_from_slice(&id3_frame(id, payload));
        }
        let mut out = b"ID3".to_vec();
        out.extend_from_slice(&[4, 0, 0]);
        out.extend_from_slice(&synchsafe(body.len()));
        out.extend_from_slice(&body);
        out.extend_from_slice(&mp3_audio());
        out
    };

    // 1. COMM with null language bytes (\0\0\0).
    let null_comm = dir.join("null-comm.mp3");
    write_file(
        &null_comm,
        &build_v24(&[
            ("TIT2", b"\x03Old Title"),
            ("COMM", b"\x00\x00\x00\x00\x00Legacy null-lang comment"),
        ]),
    );
    let null_out = dir.join("null-comm-edited.mp3");
    op_ok(json!({
        "action": "write",
        "source": null_comm.display().to_string(),
        "output": null_out.display().to_string(),
        "title": "New Title"
    }));
    let reread = op_ok(json!({"action": "inspect", "source": null_out.display().to_string()}));
    assert_eq!(reread["tags"]["title"], "New Title");
    assert_eq!(reread["tags"]["comment"], "Legacy null-lang comment");

    // Editing comment on the null-lang file also succeeds, writing a valid default language.
    let null_comment_out = dir.join("null-comm-recommented.mp3");
    op_ok(json!({
        "action": "write",
        "source": null_comm.display().to_string(),
        "output": null_comment_out.display().to_string(),
        "comment": "Updated comment"
    }));
    let reread_c = op_ok(json!({"action": "inspect", "source": null_comment_out.display().to_string()}));
    assert_eq!(reread_c["tags"]["comment"], "Updated comment");

    // 2. COMM with space language bytes ("   ").
    let space_comm = dir.join("space-comm.mp3");
    write_file(
        &space_comm,
        &build_v24(&[
            ("TIT2", b"\x03Space Title"),
            ("COMM", b"\x00   \x00Space-lang comment"),
        ]),
    );
    let space_out = dir.join("space-comm-edited.mp3");
    op_ok(json!({
        "action": "write",
        "source": space_comm.display().to_string(),
        "output": space_out.display().to_string(),
        "title": "Space Updated"
    }));
    assert_eq!(
        op_ok(json!({"action": "inspect", "source": space_out.display().to_string()}))["tags"]["title"],
        "Space Updated"
    );

    // 3. Non-3-letter TLAN ("en" and "English") does not block unrelated title edit.
    for (fname, raw_tlan) in [("tlan-en.mp3", &b"\x03en"[..]), ("tlan-english.mp3", &b"\x03English"[..])] {
        let src = dir.join(fname);
        write_file(&src, &build_v24(&[("TIT2", b"\x03Orig"), ("TLAN", raw_tlan)]));
        let out = dir.join(format!("edited-{fname}"));
        op_ok(json!({
            "action": "write",
            "source": src.display().to_string(),
            "output": out.display().to_string(),
            "title": "Title OK"
        }));
        let reread = op_ok(json!({"action": "inspect", "source": out.display().to_string()}));
        assert_eq!(reread["tags"]["title"], "Title OK");

        // Explicit invalid language change is still strictly refused.
        let err = op_err(json!({
            "action": "write",
            "source": src.display().to_string(),
            "language": "english"
        }));
        assert!(err.contains("must be three letters"), "{err}");
    }
}

#[test]
fn batch_multicore_inspect_write_strip_deterministic_order_and_collision_detection() {
    let dir = scratch("batch-multicore");
    let in_dir = dir.join("in");
    let out_dir = dir.join("out");
    fs::create_dir_all(&in_dir).unwrap();
    fs::create_dir_all(&out_dir).unwrap();

    // Create 12 distinct multi-container sources with distinct original titles.
    let mut sources = Vec::new();
    for i in 0..12usize {
        let (ext, base): (&str, Vec<u8>) = match i % 4 {
            0 => ("wav", wav_fixture()),
            1 => ("flac", flac_fixture()),
            2 => ("mp3", mp3_fixture()),
            _ => ("mkv", mkv_fixture("matroska", "Old Song")),
        };
        let p = in_dir.join(format!("item-{i:02}.{ext}"));
        write_file(&p, &base);
        op_ok(json!({
            "action": "write",
            "source": p.display().to_string(),
            "title": format!("Initial {i:02}")
        }));
        sources.push(p.display().to_string());
    }

    // 1. Batch inspect preserves exact 0..12 index order.
    let inspected = op_ok(json!({
        "action": "inspect",
        "sources": sources
    }));
    let rows = inspected["results"].as_array().expect("results array");
    assert_eq!(rows.len(), 12);
    for (i, row) in rows.iter().enumerate() {
        assert_eq!(row["source"], sources[i]);
        assert_eq!(row["tags"]["title"], format!("Initial {i:02}"));
    }

    // 2. Batch write to output folder + auto_export_nfo preserves exact 0..12 order.
    let written = op_ok(json!({
        "action": "write",
        "sources": sources,
        "output": out_dir.display().to_string(),
        "artist": "Multicore Artist",
        "auto_export_nfo": true
    }));
    let wrows = written["results"].as_array().expect("write results");
    assert_eq!(wrows.len(), 12);
    let mut out_sources = Vec::new();
    for (i, row) in wrows.iter().enumerate() {
        assert_eq!(row["source"], sources[i]);
        let out_path = PathBuf::from(row["output"].as_str().unwrap());
        assert!(out_path.is_file(), "written output exists: {}", out_path.display());
        let nfo_path = PathBuf::from(row["nfo"].as_str().unwrap());
        assert!(nfo_path.is_file(), "auto NFO exists: {}", nfo_path.display());
        let check = op_ok(json!({"action": "inspect", "source": out_path.display().to_string()}));
        assert_eq!(check["tags"]["title"], format!("Initial {i:02}"));
        assert_eq!(check["tags"]["artist"], "Multicore Artist");
        out_sources.push(out_path.display().to_string());
    }

    // 3. Batch strip across all 12 outputs preserves exact 0..12 order.
    let stripped = op_ok(json!({
        "action": "strip",
        "sources": out_sources
    }));
    let srows = stripped["results"].as_array().expect("strip results");
    assert_eq!(srows.len(), 12);
    for (i, row) in srows.iter().enumerate() {
        assert_eq!(row["source"], out_sources[i]);
        let check = op_ok(json!({"action": "inspect", "source": out_sources[i]}));
        assert_eq!(check["tag_count"], 0);
    }

    // 4. Up-front collision detection prevents concurrent corruption before writing any bytes.
    let col_a = dir.join("col_a");
    let col_b = dir.join("col_b");
    let col_out = dir.join("col_out");
    fs::create_dir_all(&col_a).unwrap();
    fs::create_dir_all(&col_b).unwrap();
    fs::create_dir_all(&col_out).unwrap();
    let dup1 = col_a.join("same.wav");
    let dup2 = col_b.join("same.wav");
    let same_stem_mp3 = col_b.join("same.mp3");
    write_file(&dup1, &wav_fixture());
    write_file(&dup2, &wav_fixture());
    write_file(&same_stem_mp3, &mp3_fixture());

    // Duplicate target path into output directory.
    let err = op_err(json!({
        "action": "write",
        "sources": [dup1.display().to_string(), dup2.display().to_string()],
        "output": col_out.display().to_string(),
        "title": "Collide"
    }));
    assert!(err.contains("same output path"), "{err}");
    assert_eq!(fs::read_dir(&col_out).unwrap().count(), 0, "no output written on collision");

    // Duplicate in-place source.
    let err = op_err(json!({
        "action": "strip",
        "sources": [dup1.display().to_string(), dup1.display().to_string()]
    }));
    assert!(err.contains("same output path"), "{err}");

    // Auto-exported NFO stem collision across different container extensions.
    let err = op_err(json!({
        "action": "write",
        "sources": [dup1.display().to_string(), same_stem_mp3.display().to_string()],
        "output": col_out.display().to_string(),
        "title": "Collide NFO",
        "auto_export_nfo": true
    }));
    assert!(err.contains("same sidecar path"), "{err}");
    assert_eq!(fs::read_dir(&col_out).unwrap().count(), 0, "no output written on NFO collision");
}

#[test]
fn cli_invalid_numeric_tag_defaults_rejected_and_readonly_actions_ignore_tag_fields() {
    let dir = scratch("numeric-defaults-readonly");
    let wav = dir.join("sample.wav");
    write_file(&wav, &wav_fixture());
    let studio = dir.join("studio.json");

    // Seed valid defaults so we can prove failed updates leave studio.json intact.
    let (ok, _, stderr) = cli(
        &dir,
        &[
            "--settings-set",
            "metadata_tag_editor={\"track\":\"3/10\",\"season\":\"2\",\"episode\":\"5\"}",
        ],
    );
    assert!(ok, "valid numeric tag defaults must be accepted: {stderr}");
    let saved_before = fs::read(&studio).expect("studio.json exists");

    for (field, bad) in [
        ("track", "not-a-number"),
        ("track", "1/2/3"),
        ("season", "abc"),
        ("episode", "2/bad"),
    ] {
        let (ok, _, stderr) = cli(
            &dir,
            &[
                "--settings-set",
                &format!("metadata_tag_editor={{\"{field}\":\"{bad}\"}}"),
            ],
        );
        assert!(!ok, "invalid {field}={bad} default must be rejected");
        assert!(
            stderr.contains("whole number"),
            "rejection explains numeric rule for {field}={bad}: {stderr}"
        );
        assert_eq!(
            fs::read(&studio).expect("studio.json readable"),
            saved_before,
            "refused default leaves studio.json untouched"
        );
    }

    // Read-only / non-write actions ignore tag fields (never bricked by parse_changes).
    let inspect = op_ok(json!({
        "action": "inspect",
        "source": wav.display().to_string(),
        "track": "not-a-number"
    }));
    assert_eq!(inspect["tags"]["title"], "Old Title");

    let sidecar = dir.join("out.json");
    let exported = op_ok(json!({
        "action": "export_sidecar",
        "source": wav.display().to_string(),
        "sidecar": sidecar.display().to_string(),
        "track": "not-a-number"
    }));
    assert_eq!(exported["tag_count"], 2);

    let imported_out = dir.join("imported.wav");
    let imported = op_ok(json!({
        "action": "import_sidecar",
        "source": wav.display().to_string(),
        "output": imported_out.display().to_string(),
        "sidecar": sidecar.display().to_string(),
        "track": "not-a-number"
    }));
    assert_eq!(imported["applied"]["title"], "Old Title");

    let stripped_out = dir.join("stripped.wav");
    let stripped = op_ok(json!({
        "action": "strip",
        "source": wav.display().to_string(),
        "output": stripped_out.display().to_string(),
        "track": "not-a-number"
    }));
    assert_eq!(stripped["action"], "strip");

    // Explicit write still strictly rejects invalid numeric tag values.
    let err = op_err(json!({
        "action": "write",
        "source": wav.display().to_string(),
        "track": "not-a-number"
    }));
    assert!(err.contains("whole number"), "{err}");
}

#[test]
fn destination_suffix_must_accept_the_actual_media() {
    let dir = scratch("output-container");
    for (name, destination, bytes) in [
        ("movie.mp4", "bad.mov", mp4_fixture(b"isom")),
        ("song.m4a", "bad.mp4", mp4_fixture(b"M4A ")),
        ("movie.mkv", "bad.webm", mkv_fixture("matroska", "Old")),
        ("clip.webm", "bad.mkv", mkv_fixture("webm", "Old")),
    ] {
        let source = dir.join(name);
        let output = dir.join(destination);
        write_file(&source, &bytes);
        for action in ["strip", "write"] {
            op_err(json!({"action":action, "source":source, "output":output, "title":"Edit"}));
            assert!(!output.exists());
            assert_eq!(fs::read(&source).unwrap(), bytes);
        }
    }
    let valid = dir.join("audio.m4a");
    let result = op_ok(json!({"action":"write","source":dir.join("movie.mp4"),"output":valid,"title":"Valid"}));
    assert_eq!(result["container"], "m4a");
    assert_eq!(op_ok(json!({"source":valid}))["tags"]["title"], "Valid");
}
