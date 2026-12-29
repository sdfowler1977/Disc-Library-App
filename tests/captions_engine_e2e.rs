//! End-to-end tests for the closed captions operation.
//!
//! Every test drives the compiled `disc-library` binary: caption work through
//! the `--captions` command line and the same work over the `--serve` JSON-RPC
//! endpoint, against real SRT, WebVTT, ASS/SSA and TTML files and standards-
//! compliant broadcast MP4 and MPEG-TS media carrying ATSC A/53 GA94, DirecTV,
//! and ANSI/SCTE-20 CEA-608 (Field 1 & Field 2) and CEA-708 multi-service
//! caption data across H.264, HEVC, and MPEG-2 streams with PTS and PTS+DTS
//! PES packets.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

use disc_library::captions_engine;

// ---------------------------------------------------------------------------
// The caption fixtures.
// ---------------------------------------------------------------------------

/// The four languages every fixture carries, so a conversion is only judged
/// finished when every one of them survives.
const LANGUAGES: [&str; 4] = [
    "Hello there, this is the English track.",
    "Bonjour, ceci est la piste française.",
    "Guten Tag, dies ist die deutsche Spur.",
    "こんにちは、これは日本語のトラックです。",
];

/// A line long enough that the layout pass has to break it, measured against
/// the safe area of the picture.
const LONG_LINE: &str = "The quick brown fox jumps over the lazy dog while the engine \
measures the safe area of the picture and wraps every line of the caption text to the \
width the operator chose for this run.";

/// The timings every fixture uses: the first two cues overlap, and the last cue
/// is the long one.
const BLOCKS: [(&str, &str, &str); 5] = [
    ("00:00:01,000", "00:00:04,000", LANGUAGES[0]),
    ("00:00:03,500", "00:00:06,250", LANGUAGES[1]),
    ("00:00:08,000", "00:00:11,000", LANGUAGES[2]),
    ("00:00:14,000", "00:00:17,000", LANGUAGES[3]),
    ("00:00:20,000", "00:00:24,000", LONG_LINE),
];

/// The same timings written in the WebVTT clock, which counts milliseconds.
const VTT_BLOCKS: [(&str, &str, &str); 5] = [
    ("00:00:01.000", "00:00:04.000", LANGUAGES[0]),
    ("00:00:03.500", "00:00:06.250", LANGUAGES[1]),
    ("00:00:08.000", "00:00:11.000", LANGUAGES[2]),
    ("00:00:14.000", "00:00:17.000", LANGUAGES[3]),
    ("00:00:20.000", "00:00:24.000", LONG_LINE),
];

/// The same timings written in the ASS clock, which counts centiseconds.
const ASS_BLOCKS: [(&str, &str, &str); 5] = [
    ("0:00:01.00", "0:00:04.00", LANGUAGES[0]),
    ("0:00:03.50", "0:00:06.25", LANGUAGES[1]),
    ("0:00:08.00", "0:00:11.00", LANGUAGES[2]),
    ("0:00:14.00", "0:00:17.00", LANGUAGES[3]),
    ("0:00:20.00", "0:00:24.00", LONG_LINE),
];

fn srt_fixture() -> String {
    let mut out = String::new();
    for (index, (start, end, text)) in BLOCKS.iter().enumerate() {
        out.push_str(&format!(
            "{}\n{} --> {}\n{}\n\n",
            index + 1,
            start,
            end,
            text
        ));
    }
    out
}

fn vtt_fixture() -> String {
    let mut out = String::new();
    out.push_str("WEBVTT\n\n");
    for (start, end, text) in VTT_BLOCKS {
        out.push_str(&format!("{start} --> {end}\n{text}\n\n"));
    }
    out
}

fn ass_fixture() -> String {
    let mut out = String::new();
    out.push_str("[Script Info]\n");
    out.push_str("Title: Lane captions\n");
    out.push_str("ScriptType: v4.00+\n");
    out.push_str("PlayResX: 1280\n");
    out.push_str("PlayResY: 720\n");
    out.push_str("WrapStyle: 0\n\n");
    out.push_str("[V4+ Styles]\n");
    out.push_str(
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, \
OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, \
Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n",
    );
    out.push_str("Style: Default,Arial,48,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,1,2,20,20,20,1\n");
    out.push_str("Style: French,Georgia,44,&H00FFFF80,&H000000FF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,2,1,2,20,20,20,1\n\n");
    out.push_str("[Events]\n");
    out.push_str(
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n",
    );
    for (index, (start, end, text)) in ASS_BLOCKS.iter().enumerate() {
        let style = if index % 2 == 0 { "Default" } else { "French" };
        out.push_str(&format!(
            "Dialogue: 0,{start},{end},{style},,0,0,0,,{text}\n"
        ));
    }
    out.push_str("Comment: 0,0:00:30.00,0:00:31.00,Default,,0,0,0,,a note the document keeps\n");
    out
}

fn write_caption_fixtures(dir: &Path) -> [PathBuf; 3] {
    let srt = dir.join("captions.srt");
    let vtt = dir.join("captions.vtt");
    let ass = dir.join("captions.ass");
    fs::write(&srt, srt_fixture()).unwrap();
    fs::write(&vtt, vtt_fixture()).unwrap();
    fs::write(&ass, ass_fixture()).unwrap();
    [srt, vtt, ass]
}

// ---------------------------------------------------------------------------
// Re-parse helpers
// ---------------------------------------------------------------------------

fn reparse(path: &Path, format: &str) -> Vec<captions_engine::Cue> {
    let text = fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let cues =
        match format {
            "vtt" => captions_engine::parse_vtt(&text)
                .unwrap_or_else(|e| panic!("{}: {e}", path.display())),
            "ass" => captions_engine::parse_ass(&text)
                .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
                .to_cues(),
            "ttml" => captions_engine::parse_ttml(&text)
                .unwrap_or_else(|e| panic!("{}: {e}", path.display())),
            "scc" => captions_engine::parse_scc(&text)
                .unwrap_or_else(|e| panic!("{}: {e}", path.display())),
            "mcc" => captions_engine::parse_mcc(&text)
                .unwrap_or_else(|e| panic!("{}: {e}", path.display())),
            _ => captions_engine::parse_srt(&text)
                .unwrap_or_else(|e| panic!("{}: {e}", path.display())),
        };
    assert!(
        !cues.is_empty(),
        "{} carries no cue:\n{text}",
        path.display()
    );
    cues
}

fn widest_line(cues: &[captions_engine::Cue]) -> usize {
    cues.iter()
        .flat_map(|cue| cue.text.lines())
        .map(|line| line.chars().count())
        .max()
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Standards-compliant ATSC A/53 GA94, DirecTV, SCTE-20, MP4 & MPEG-TS builders
// ---------------------------------------------------------------------------

fn odd_parity(byte: u8) -> u8 {
    let seven = byte & 0x7F;
    seven | if seven.count_ones() % 2 == 0 { 0x80 } else { 0 }
}

/// Build Field 1 (`cc_type == 0`) or Field 2 (`cc_type == 1`) CEA-608 triplets.
fn cea608_triplets(field: u8, pairs: &[(u8, u8)]) -> Vec<[u8; 3]> {
    let hdr = if field == 2 { 0xFD } else { 0xFC };
    pairs
        .iter()
        .map(|&(a, b)| [hdr, odd_parity(a), odd_parity(b)])
        .collect()
}

/// Pack one or more CEA-708 service blocks into standard DTVCC `cc_type == 3`
/// (packet start) + `cc_type == 2` (continuation) triplets.
fn dtvcc_triplets(service_blocks: &[(u8, &[u8])], seq: u8) -> Vec<[u8; 3]> {
    let mut payload = Vec::new();
    for &(service, body) in service_blocks {
        if service > 6 {
            payload.push((7 << 5) | (body.len() as u8 & 0x1F));
            payload.push(service & 0x3F);
        } else {
            payload.push((service << 5) | (body.len() as u8 & 0x1F));
        }
        payload.extend_from_slice(body);
    }
    // DTVCC total packet length (1 header + payload) must be even (`size_code * 2`).
    if payload.len() % 2 == 0 {
        payload.push(0x00); // Null service block terminator / padding byte
    }
    let total_bytes = 1 + payload.len();
    let size_code = (total_bytes / 2) as u8;
    let pkt_hdr = ((seq & 0x03) << 6) | (size_code & 0x3F);
    let mut out = Vec::new();
    out.push([0xFF, pkt_hdr, payload[0]]);
    for chunk in payload[1..].chunks(2) {
        out.push([0xFE, chunk[0], *chunk.get(1).unwrap_or(&0)]);
    }
    out
}

/// Standard ATSC A/53 Part 4 `cc_data()` bytes for `triplets`.
fn build_cc_data(triplets: &[[u8; 3]]) -> Vec<u8> {
    assert!(triplets.len() <= 31);
    let mut out = Vec::with_capacity(2 + triplets.len() * 3 + 1);
    // process_em_data_flag=1 | process_cc_data_flag=1 | additional_data_flag=0 | cc_count
    out.push(0xC0 | (triplets.len() as u8 & 0x1F));
    out.push(0xFF); // em_data
    for t in triplets {
        out.extend_from_slice(t);
    }
    out.push(0xFF); // marker_bits
    out
}

/// Standard ITU-T T.35 ATSC A/53 GA94 SEI payload (`0xB5 0x00 0x31 "GA94" 0x03 cc_data()`).
fn atsc_ga94_t35_payload(triplets: &[[u8; 3]]) -> Vec<u8> {
    let mut out = vec![0xB5, 0x00, 0x31, b'G', b'A', b'9', b'4', 0x03];
    out.extend_from_slice(&build_cc_data(triplets));
    out
}

/// DirecTV ITU-T T.35 SEI payload (`0xB5 0x00 0x2F 0x03 <len> cc_data()`).
fn directv_t35_payload(triplets: &[[u8; 3]]) -> Vec<u8> {
    let cc = build_cc_data(triplets);
    let mut out = vec![0xB5, 0x00, 0x2F, 0x03, cc.len() as u8];
    out.extend_from_slice(&cc);
    out
}

/// MPEG-2 `user_data_start_code` (`00 00 01 B2 "GA94" 0x03 cc_data()`).
fn mpeg2_ga94_user_data(triplets: &[[u8; 3]]) -> Vec<u8> {
    let mut out = vec![0x00, 0x00, 0x01, 0xB2, b'G', b'A', b'9', b'4', 0x03];
    out.extend_from_slice(&build_cc_data(triplets));
    out
}

/// MPEG-2 `user_data_start_code` (`00 00 01 B2 0x03 ...`) carrying ANSI/SCTE-20
/// bit-packed CEA-608 entries (with LSB-first reversed data bytes).
fn mpeg2_scte20_user_data(entries: &[(u8, u8, u8)]) -> Vec<u8> {
    let mut bits: Vec<u8> = Vec::new();
    let push_bits = |bits: &mut Vec<u8>, value: u32, count: usize| {
        for shift in (0..count).rev() {
            bits.push(((value >> shift) & 1) as u8);
        }
    };
    push_bits(&mut bits, 0x40, 7); // reserved
    push_bits(&mut bits, 1, 1); // vbi_data_flag = 1
    push_bits(&mut bits, entries.len() as u32, 5); // cc_count
    for &(field_number, d1, d2) in entries {
        push_bits(&mut bits, 0, 2); // priority
        push_bits(&mut bits, u32::from(field_number), 2);
        push_bits(&mut bits, 21, 5); // line_offset
        push_bits(&mut bits, u32::from(odd_parity(d1).reverse_bits()), 8);
        push_bits(&mut bits, u32::from(odd_parity(d2).reverse_bits()), 8);
        push_bits(&mut bits, 1, 1); // marker_bit
    }
    while bits.len() % 8 != 0 {
        bits.push(1);
    }
    let mut out = vec![0x00, 0x00, 0x01, 0xB2, 0x03];
    for chunk in bits.chunks_exact(8) {
        let mut byte = 0u8;
        for &b in chunk {
            byte = (byte << 1) | b;
        }
        out.push(byte);
    }
    out
}

fn ebsp_from_rbsp(header: &[u8], rbsp: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(header.len() + rbsp.len() + 8);
    out.extend_from_slice(header);
    let mut zeros = 0u32;
    for &byte in rbsp {
        if zeros >= 2 && byte <= 3 {
            out.push(0x03);
            zeros = 0;
        }
        out.push(byte);
        zeros = if byte == 0 { zeros + 1 } else { 0 };
    }
    out
}

fn build_sei_nal(is_hevc: bool, t35_payload: &[u8]) -> Vec<u8> {
    let mut rbsp = vec![4u8]; // SEI payloadType = 4 (user_data_registered_itu_t_t35)
    let mut remaining = t35_payload.len();
    while remaining >= 255 {
        rbsp.push(0xFF);
        remaining -= 255;
    }
    rbsp.push(remaining as u8);
    rbsp.extend_from_slice(t35_payload);
    rbsp.push(0x80); // RBSP trailing bits
    if is_hevc {
        // HEVC PREFIX_SEI_NUT = 39 -> (39 << 1) = 0x4E, nuh_temporal_id_plus1 = 1 -> 0x01
        ebsp_from_rbsp(&[0x4E, 0x01], &rbsp)
    } else {
        // H.264 NAL_SEI = 6
        ebsp_from_rbsp(&[0x06], &rbsp)
    }
}

fn avcc_sample(nals: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    for nal in nals {
        out.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        out.extend_from_slice(nal);
    }
    out
}

fn annexb_stream(nals: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    for nal in nals {
        out.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
        out.extend_from_slice(nal);
    }
    out
}

fn mp4_box(fourcc: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + payload.len());
    out.extend_from_slice(&((8 + payload.len()) as u32).to_be_bytes());
    out.extend_from_slice(fourcc);
    out.extend_from_slice(payload);
    out
}

/// Write a standards-compliant ISO-BMFF MP4 (`avc1`/`hvc1`, optional `ctts`)
/// carrying `samples` at `timescale` and `sample_delta` ticks per frame.
fn write_minimal_mp4(
    path: &Path,
    is_hevc: bool,
    timescale: u32,
    sample_delta: u32,
    samples: &[Vec<u8>],
    ctts_offsets: Option<&[i32]>,
) {
    let ftyp = mp4_box(b"ftyp", b"isom\x00\x00\x02\x00isommp41");

    let mut mdat_body = Vec::new();
    for s in samples {
        mdat_body.extend_from_slice(s);
    }
    let mdat_header_len = 8u32;
    let first_sample_offset = ftyp.len() as u32 + mdat_header_len;
    let mdat = mp4_box(b"mdat", &mdat_body);

    // mvhd (version 0)
    let total_dur = sample_delta * samples.len() as u32;
    let mut mvhd_body = vec![0u8; 100];
    mvhd_body[12..16].copy_from_slice(&timescale.to_be_bytes());
    mvhd_body[16..20].copy_from_slice(&total_dur.to_be_bytes());
    mvhd_body[20..24].copy_from_slice(&0x0001_0000u32.to_be_bytes()); // rate 1.0
    mvhd_body[24..26].copy_from_slice(&0x0100u16.to_be_bytes()); // volume 1.0
    mvhd_body[96..100].copy_from_slice(&2u32.to_be_bytes()); // next_track_ID
    let mvhd = mp4_box(b"mvhd", &mvhd_body);

    // tkhd (version 0, flags=3)
    let mut tkhd_body = vec![0u8; 84];
    tkhd_body[3] = 3;
    tkhd_body[12..16].copy_from_slice(&1u32.to_be_bytes()); // track_ID
    tkhd_body[20..24].copy_from_slice(&total_dur.to_be_bytes());
    tkhd_body[76..80].copy_from_slice(&(320u32 << 16).to_be_bytes());
    tkhd_body[80..84].copy_from_slice(&(180u32 << 16).to_be_bytes());
    let tkhd = mp4_box(b"tkhd", &tkhd_body);

    // mdhd (version 0)
    let mut mdhd_body = vec![0u8; 24];
    mdhd_body[12..16].copy_from_slice(&timescale.to_be_bytes());
    mdhd_body[16..20].copy_from_slice(&total_dur.to_be_bytes());
    mdhd_body[20..22].copy_from_slice(&0x55C4u16.to_be_bytes()); // "und"
    let mdhd = mp4_box(b"mdhd", &mdhd_body);

    // hdlr ('vide')
    let mut hdlr_body = vec![0u8; 25];
    hdlr_body[8..12].copy_from_slice(b"vide");
    let hdlr = mp4_box(b"hdlr", &hdlr_body);

    // VisualSampleEntry ('avc1' or 'hvc1') + avcC/hvcC with lengthSizeMinusOne=3 (4-byte NAL length)
    let mut entry_body = vec![0u8; 78];
    entry_body[6..8].copy_from_slice(&1u16.to_be_bytes()); // data_reference_index
    entry_body[24..26].copy_from_slice(&320u16.to_be_bytes());
    entry_body[26..28].copy_from_slice(&180u16.to_be_bytes());
    entry_body[28..32].copy_from_slice(&0x0048_0000u32.to_be_bytes());
    entry_body[32..36].copy_from_slice(&0x0048_0000u32.to_be_bytes());
    entry_body[40..42].copy_from_slice(&1u16.to_be_bytes());
    entry_body[74..76].copy_from_slice(&24u16.to_be_bytes());
    entry_body[76..78].copy_from_slice(&0xFFFFu16.to_be_bytes());
    let cfg = if is_hevc {
        let mut hvcc = vec![0u8; 23];
        hvcc[0] = 1;
        hvcc[21] = 0xFF; // lengthSizeMinusOne = 3 -> 4 bytes
        mp4_box(b"hvcC", &hvcc)
    } else {
        let avcc = [1u8, 0x42, 0x00, 0x1E, 0xFF, 0xE0, 0x00]; // lengthSizeMinusOne = 3 -> 4 bytes
        mp4_box(b"avcC", &avcc)
    };
    entry_body.extend_from_slice(&cfg);
    let sample_entry = mp4_box(if is_hevc { b"hvc1" } else { b"avc1" }, &entry_body);
    let mut stsd_body = vec![0u8; 8];
    stsd_body[4..8].copy_from_slice(&1u32.to_be_bytes());
    stsd_body.extend_from_slice(&sample_entry);
    let stsd = mp4_box(b"stsd", &stsd_body);

    // stts
    let mut stts_body = vec![0u8; 16];
    stts_body[4..8].copy_from_slice(&1u32.to_be_bytes());
    stts_body[8..12].copy_from_slice(&(samples.len() as u32).to_be_bytes());
    stts_body[12..16].copy_from_slice(&sample_delta.to_be_bytes());
    let stts = mp4_box(b"stts", &stts_body);

    // stsc (chunk 1 holds all samples)
    let mut stsc_body = vec![0u8; 20];
    stsc_body[4..8].copy_from_slice(&1u32.to_be_bytes());
    stsc_body[8..12].copy_from_slice(&1u32.to_be_bytes());
    stsc_body[12..16].copy_from_slice(&(samples.len() as u32).to_be_bytes());
    stsc_body[16..20].copy_from_slice(&1u32.to_be_bytes());
    let stsc = mp4_box(b"stsc", &stsc_body);

    // stsz
    let mut stsz_body = Vec::with_capacity(12 + samples.len() * 4);
    stsz_body.extend_from_slice(&[0u8; 8]); // version/flags + sample_size=0
    stsz_body.extend_from_slice(&(samples.len() as u32).to_be_bytes());
    for s in samples {
        stsz_body.extend_from_slice(&(s.len() as u32).to_be_bytes());
    }
    let stsz = mp4_box(b"stsz", &stsz_body);

    // stco
    let mut stco_body = vec![0u8; 12];
    stco_body[4..8].copy_from_slice(&1u32.to_be_bytes());
    stco_body[8..12].copy_from_slice(&first_sample_offset.to_be_bytes());
    let stco = mp4_box(b"stco", &stco_body);

    let mut stbl_body = Vec::new();
    stbl_body.extend_from_slice(&stsd);
    stbl_body.extend_from_slice(&stts);
    stbl_body.extend_from_slice(&stsc);
    stbl_body.extend_from_slice(&stsz);
    stbl_body.extend_from_slice(&stco);
    if let Some(offsets) = ctts_offsets {
        let mut ctts_body = Vec::with_capacity(8 + offsets.len() * 8);
        ctts_body.extend_from_slice(&[1, 0, 0, 0]); // version 1 (signed i32 offsets)
        ctts_body.extend_from_slice(&(offsets.len() as u32).to_be_bytes());
        for &off in offsets {
            ctts_body.extend_from_slice(&1u32.to_be_bytes());
            ctts_body.extend_from_slice(&off.to_be_bytes());
        }
        stbl_body.extend_from_slice(&mp4_box(b"ctts", &ctts_body));
    }
    let stbl = mp4_box(b"stbl", &stbl_body);
    let minf = mp4_box(b"minf", &stbl);
    let mut mdia_body = Vec::new();
    mdia_body.extend_from_slice(&mdhd);
    mdia_body.extend_from_slice(&hdlr);
    mdia_body.extend_from_slice(&minf);
    let mdia = mp4_box(b"mdia", &mdia_body);
    let mut trak_body = Vec::new();
    trak_body.extend_from_slice(&tkhd);
    trak_body.extend_from_slice(&mdia);
    let trak = mp4_box(b"trak", &trak_body);
    let mut moov_body = Vec::new();
    moov_body.extend_from_slice(&mvhd);
    moov_body.extend_from_slice(&trak);
    let moov = mp4_box(b"moov", &moov_body);

    let mut file = Vec::with_capacity(ftyp.len() + mdat.len() + moov.len());
    file.extend_from_slice(&ftyp);
    file.extend_from_slice(&mdat);
    file.extend_from_slice(&moov);
    fs::write(path, file).unwrap();
}

/// Encode a 33-bit 90 kHz timestamp into ISO/IEC 13818-1 5-byte PES format.
fn encode_pes_ts(marker_prefix: u8, ms: u64) -> [u8; 5] {
    let ticks = ms * 90;
    [
        (marker_prefix << 4) | (((ticks >> 30) as u8 & 0x07) << 1) | 1,
        (ticks >> 22) as u8,
        (((ticks >> 15) as u8 & 0x7F) << 1) | 1,
        (ticks >> 7) as u8,
        (((ticks as u8) & 0x7F) << 1) | 1,
    ]
}

fn ts_packet(pid: u16, pusi: bool, cc: u8, payload: &[u8]) -> [u8; 188] {
    assert!(payload.len() <= 184);
    let mut pkt = [0xFFu8; 188];
    pkt[0] = 0x47;
    pkt[1] = ((pid >> 8) as u8 & 0x1F) | if pusi { 0x40 } else { 0 };
    pkt[2] = pid as u8;
    if payload.len() == 184 {
        pkt[3] = 0x10 | (cc & 0x0F);
        pkt[4..].copy_from_slice(payload);
    } else {
        pkt[3] = 0x30 | (cc & 0x0F);
        let adapt_len = 183 - payload.len();
        pkt[4] = adapt_len as u8;
        if adapt_len > 0 {
            pkt[5] = 0x00;
        }
        let start = 5 + adapt_len;
        pkt[start..].copy_from_slice(payload);
    }
    pkt
}

/// Write a standards-compliant 188-byte MPEG-TS with PAT, PMT (`stream_type`:
/// `0x02` MPEG-2, `0x1B` H.264, `0x24` HEVC), and video PES packets carrying
/// either PTS-only (`0x80`) or PTS+DTS (`0xC0`).
fn write_mpeg_ts(path: &Path, stream_type: u8, include_dts: bool, frames: &[(u64, Vec<u8>)]) {
    let pmt_pid = 0x0100u16;
    let video_pid = 0x0101u16;

    // PAT: pointer=0, table_id=0, section_length=13, program 1 -> pmt_pid 0x100, CRC
    let pat = [
        0x00, 0x00, 0xB0, 0x0D, 0x00, 0x01, 0xC1, 0x00, 0x00, 0x00, 0x01, 0xE1, 0x00, 0x00, 0x00,
        0x00, 0x00,
    ];
    // PMT: pointer=0, table_id=2, section_length=18, PCR=video_pid, one ES (stream_type, video_pid), CRC
    let pmt = [
        0x00,
        0x02,
        0xB0,
        0x12,
        0x00,
        0x01,
        0xC1,
        0x00,
        0x00,
        0xE1,
        0x01,
        0xF0,
        0x00,
        stream_type,
        0xE1,
        0x01,
        0xF0,
        0x00,
        0x00,
        0x00,
        0x00,
        0x00,
    ];

    let mut out = Vec::new();
    out.extend_from_slice(&ts_packet(0, true, 0, &pat));
    out.extend_from_slice(&ts_packet(pmt_pid, true, 0, &pmt));

    let mut cc = 0u8;
    for (pts_ms, es_payload) in frames {
        let mut pes = vec![0x00, 0x00, 0x01, 0xE0, 0x00, 0x00, 0x80];
        if include_dts {
            pes.push(0xC0); // PTS_DTS_flags = 11 (both PTS and DTS)
            pes.push(10); // PES_header_data_length
            pes.extend_from_slice(&encode_pes_ts(0b0011, *pts_ms));
            pes.extend_from_slice(&encode_pes_ts(0b0001, pts_ms.saturating_sub(40)));
        } else {
            pes.push(0x80); // PTS_DTS_flags = 10 (PTS only)
            pes.push(5);
            pes.extend_from_slice(&encode_pes_ts(0b0010, *pts_ms));
        }
        pes.extend_from_slice(es_payload);
        for (chunk_idx, chunk) in pes.chunks(184).enumerate() {
            out.extend_from_slice(&ts_packet(video_pid, chunk_idx == 0, cc, chunk));
            cc = (cc + 1) & 0x0F;
        }
    }
    fs::write(path, out).unwrap();
}

/// Standard CEA-608 CC1 pop-on "WHAT" byte pairs (Field 1, channel 1).
const CEA608_CC1_WHAT: &[(u8, u8)] = &[
    (0x14, 0x20), // RCL
    (0x14, 0x2E), // ENM
    (0x14, 0x40), // PAC row 14
    (0x57, 0x48), // "WH"
    (0x41, 0x54), // "AT"
    (0x14, 0x2F), // EOC (flip on screen)
];

/// Standard CEA-608 CC2 pop-on "TWO" byte pairs (Field 1, channel 2).
const CEA608_CC2_TWO: &[(u8, u8)] = &[
    (0x1C, 0x20), // RCL ch2
    (0x1C, 0x2E), // ENM ch2
    (0x1C, 0x40), // PAC row 14 ch2
    (0x54, 0x57), // "TW"
    (0x4F, 0x00), // "O"
    (0x1C, 0x2F), // EOC ch2
];

/// Standard CEA-608 CC3 pop-on "THREE" byte pairs (Field 2, channel 1, 0x15 misc).
const CEA608_CC3_THREE: &[(u8, u8)] = &[
    (0x15, 0x20), // RCL F2 ch1
    (0x15, 0x2E), // ENM F2 ch1
    (0x14, 0x40), // PAC row 14 ch1
    (0x54, 0x48), // "TH"
    (0x52, 0x45), // "RE"
    (0x45, 0x00), // "E"
    (0x15, 0x2F), // EOC F2 ch1
];

/// Standard CEA-608 CC4 pop-on "FOUR" byte pairs (Field 2, channel 2, 0x1D misc).
const CEA608_CC4_FOUR: &[(u8, u8)] = &[
    (0x1D, 0x20), // RCL F2 ch2
    (0x1D, 0x2E), // ENM F2 ch2
    (0x1C, 0x40), // PAC row 14 ch2
    (0x46, 0x4F), // "FO"
    (0x55, 0x52), // "UR"
    (0x1D, 0x2F), // EOC F2 ch2
];

/// Standard CEA-708 Service 1 block printing "HI".
const CEA708_SVC1_HI: &[u8] = &[
    0x98, 0x20, 0x00, 0x00, 0x01, 0x13, 0x00, // define window 0
    0x80, // select window 0
    0x89, 0x01, // display window 0
    0x48, 0x49, // "HI"
];

/// Standard CEA-708 Service 2 block printing "HOLA".
const CEA708_SVC2_HOLA: &[u8] = &[
    0x98, 0x20, 0x00, 0x00, 0x01, 0x13, 0x00, // define window 0
    0x80, // select window 0
    0x89, 0x01, // display window 0
    0x48, 0x4F, 0x4C, 0x41, // "HOLA"
];

/// A standards-compliant H.264 MP4 carrying ATSC A/53 GA94 SEI captions:
/// Field 1 CC1 ("WHAT"), Field 1 CC2 ("TWO"), Field 2 CC3 ("THREE"),
/// and CEA-708 Service 1 ("HI") + Service 2 ("HOLA").
fn media_fixture(dir: &Path) -> PathBuf {
    let path = dir.join("captions.mp4");
    let mut triplets_frame0 = Vec::new();
    triplets_frame0.extend(cea608_triplets(1, CEA608_CC1_WHAT));
    triplets_frame0.extend(cea608_triplets(2, CEA608_CC3_THREE));
    triplets_frame0.extend(dtvcc_triplets(
        &[(1, CEA708_SVC1_HI), (2, CEA708_SVC2_HOLA)],
        0,
    ));
    let sei0 = build_sei_nal(false, &atsc_ga94_t35_payload(&triplets_frame0));
    let dummy_idr = vec![0x65, 0x88, 0x80, 0x40];

    let triplets_frame1 = cea608_triplets(1, CEA608_CC2_TWO);
    let sei1 = build_sei_nal(false, &atsc_ga94_t35_payload(&triplets_frame1));

    // Frame 2 closes the captions at 2000 ms so cues have real duration.
    let mut triplets_frame2 = Vec::new();
    triplets_frame2.extend(cea608_triplets(1, &[(0x14, 0x2C), (0x1C, 0x2C)]));
    triplets_frame2.extend(cea608_triplets(2, &[(0x15, 0x2C)]));
    triplets_frame2.extend(dtvcc_triplets(&[(1, &[0x8A, 0x01]), (2, &[0x8A, 0x01])], 1));
    let sei2 = build_sei_nal(false, &atsc_ga94_t35_payload(&triplets_frame2));

    let samples = vec![
        avcc_sample(&[sei0, dummy_idr.clone()]),
        avcc_sample(&[sei1, dummy_idr.clone()]),
        avcc_sample(&[sei2, dummy_idr]),
    ];
    // 1000 ticks/sec, 1000 ticks/sample -> frames at 0 ms, 1000 ms, 2000 ms.
    write_minimal_mp4(&path, false, 1000, 1000, &samples, None);
    path
}

// ---------------------------------------------------------------------------
// The harness (auto-cleaned temporary scratch directory).
// ---------------------------------------------------------------------------

static SCRATCH_COUNTER: AtomicU64 = AtomicU64::new(0);

struct Scratch {
    path: PathBuf,
}

impl Scratch {
    fn new(name: &str) -> Self {
        let unique = SCRATCH_COUNTER.fetch_add(1, Ordering::SeqCst);
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_millis();
        let path = std::env::temp_dir()
            .join("disc-library-captions-e2e")
            .join(format!(
                "captions-{name}-{}-{stamp}-{unique}",
                std::process::id()
            ));
        fs::create_dir_all(&path).unwrap();
        // The tenth saved row turns MCP on, which the served tests need.
        let mut rows = [""; 11];
        rows[9] = "true";
        fs::write(path.join("settings"), rows.join("\n")).unwrap();
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn cli(&self, args: &[&str]) -> Value {
        let output = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .args(args)
            .env("DISC_LIBRARY_DATA", &self.path)
            .env("XDG_DATA_HOME", &self.path)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout).to_string();
        let stderr = String::from_utf8_lossy(&output.stderr).to_string();
        assert!(
            output.status.success(),
            "failed: {:?}\nstdout: {stdout}\nstderr: {stderr}",
            args
        );
        serde_json::from_str(&stdout)
            .unwrap_or_else(|e| panic!("non-JSON output {stdout:?}: {e}\nstderr: {stderr}"))
    }

    fn cli_fail(&self, args: &[&str]) -> String {
        self.cli_fail_in(self.path(), args)
    }

    fn cli_fail_in(&self, cwd: &Path, args: &[&str]) -> String {
        let output = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .current_dir(cwd)
            .args(args)
            .env("DISC_LIBRARY_DATA", &self.path)
            .env("XDG_DATA_HOME", &self.path)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr).to_string();
        assert!(
            !output.status.success(),
            "{args:?} unexpectedly succeeded\n{stderr}"
        );
        stderr
    }

    fn set(&self, key: &str, value: &str) {
        self.cli(&["--settings-set", &format!("{key}={value}")]);
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

struct LiveServer {
    child: Child,
    port: u16,
    key: String,
}

impl LiveServer {
    fn start(dir: &Path) -> Self {
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let mut child = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", dir)
            .env("XDG_DATA_HOME", dir)
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("start --serve");
        let mut line = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut line)
            .expect("read the server banner");
        assert!(line.contains("/mcp"), "unexpected serve banner: {line:?}");
        let key = fs::read_to_string(dir.join("server.key"))
            .expect("the serve key is written")
            .trim()
            .to_owned();
        Self { child, port, key }
    }

    fn rpc(&self, method: &str, params: Value) -> Value {
        let body = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": params
        })
        .to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(60)))
            .unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.port,
            self.key,
            body.len(),
            body
        )
        .unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        let (_, json_body) = response.split_once("\r\n\r\n").expect("the HTTP separator");
        let parsed: Value = serde_json::from_str(json_body)
            .unwrap_or_else(|e| panic!("bad JSON-RPC reply {response}: {e}"));
        match parsed.get("result") {
            Some(result) => result.clone(),
            None => panic!("the server returned no result: {parsed}"),
        }
    }

    fn ok(&self, tool: &str, arguments: Value) -> Value {
        let result = self.rpc("tools/call", json!({"name": tool, "arguments": arguments}));
        assert_ne!(result["isError"], json!(true), "{tool} failed: {result}");
        let content = result
            .get("structuredContent")
            .cloned()
            .unwrap_or(Value::Null);
        assert!(
            !content.is_null(),
            "no structuredContent for {tool}: {result}"
        );
        content
    }

    fn fails(&self, tool: &str, arguments: Value) -> String {
        let result = self.rpc("tools/call", json!({"name": tool, "arguments": arguments}));
        assert_eq!(
            result["isError"],
            json!(true),
            "{tool} unexpectedly succeeded: {result}"
        );
        result["content"][0]["text"]
            .as_str()
            .unwrap_or_default()
            .to_string()
    }

    fn tools(&self) -> Vec<Value> {
        let result = self.rpc("tools/list", json!({}));
        result["tools"]
            .as_array()
            .cloned()
            .unwrap_or_else(|| panic!("the server listed no tools: {result}"))
    }
}

impl Drop for LiveServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

// ---------------------------------------------------------------------------
// The tests.
// ---------------------------------------------------------------------------

#[test]
fn captions_cli_converts_every_format_and_keeps_every_language() {
    let scratch = Scratch::new("captions-convert");
    let [srt, vtt, ass] = write_caption_fixtures(scratch.path());

    for (from, from_path) in [("srt", &srt), ("vtt", &vtt), ("ass", &ass)] {
        for to in ["srt", "vtt", "ass"] {
            if from == to {
                continue;
            }
            let output = scratch.path().join(format!("converted-{from}-{to}.{to}"));
            let result = scratch.cli(&[
                "--captions",
                &json!({
                    "action": "convert",
                    "source": from_path.display().to_string(),
                    "output": output.display().to_string(),
                    "format": to,
                })
                .to_string(),
            ]);
            assert_eq!(result["action"], json!("convert"), "{from} to {to}");
            assert_eq!(result["format"], json!(to), "{from} to {to}");
            assert_eq!(
                result["cues"],
                json!(5),
                "the {from} to {to} conversion lost a cue"
            );
            let cues = reparse(&output, to);
            assert_eq!(
                cues.len(),
                5,
                "the {from} to {to} conversion re-parsed wrongly"
            );
            let written = fs::read_to_string(&output).unwrap();
            for language in LANGUAGES {
                assert!(
                    written.contains(language),
                    "the {from} to {to} conversion lost {language:?}"
                );
            }
            assert!(
                written.contains(LONG_LINE),
                "the {from} to {to} conversion lost the long line"
            );
        }
    }

    // Same-format ASS rewrite keeps header, styles, and Comment records.
    let kept = scratch.path().join("kept.ass");
    let result = scratch.cli(&[
        "--captions",
        &json!({
            "action": "convert",
            "source": ass.display().to_string(),
            "output": kept.display().to_string(),
            "format": "ass",
        })
        .to_string(),
    ]);
    assert_eq!(result["cues"], json!(5));
    let document = fs::read_to_string(&kept).unwrap();
    let rewritten = captions_engine::parse_ass(&document).expect("the rewritten ASS parses");
    assert!(
        rewritten
            .header_sections
            .iter()
            .any(|section| section.name == "Script Info"),
        "the ASS header was dropped:\n{document}"
    );
    assert!(
        rewritten.header_sections.iter().any(|section| section
            .entries
            .iter()
            .any(|(key, value)| key == "PlayResX" && value == " 1280")),
        "the picture resolution was dropped:\n{document}"
    );
    assert!(
        rewritten
            .styles
            .iter()
            .any(|style| style.first().map(String::as_str) == Some("French")),
        "the style record was dropped:\n{document}"
    );
    assert!(
        rewritten.events.iter().any(|event| event.kind == "Comment"
            && event
                .fields
                .last()
                .map(|field| field.contains("a note the document keeps"))
                .unwrap_or(false)),
        "the comment record was dropped:\n{document}"
    );
    assert_eq!(reparse(&kept, "ass").len(), 5);

    // TTML round trip.
    let ttml = scratch.path().join("converted.ttml");
    let result = scratch.cli(&[
        "--captions",
        &json!({
            "action": "convert",
            "source": srt.display().to_string(),
            "output": ttml.display().to_string(),
            "format": "ttml",
        })
        .to_string(),
    ]);
    assert_eq!(result["action"], json!("convert"));
    assert_eq!(result["format"], json!("ttml"));
    assert_eq!(result["cues"], json!(5));
    let xml = fs::read_to_string(&ttml).unwrap();
    assert!(xml.starts_with("<?xml"));
    assert!(xml.contains("<tt"));
    let ttml_cues = reparse(&ttml, "ttml");
    assert_eq!(ttml_cues.len(), 5);
    for language in LANGUAGES {
        assert!(ttml_cues.iter().any(|cue| cue.text.contains(language)));
    }

    let back = scratch.path().join("from-ttml.vtt");
    let result = scratch.cli(&[
        "--captions",
        &json!({
            "action": "convert",
            "source": ttml.display().to_string(),
            "output": back.display().to_string(),
            "format": "vtt",
        })
        .to_string(),
    ]);
    assert_eq!(result["cues"], json!(5));
    assert_eq!(reparse(&back, "vtt").len(), 5);
}

/// P1-1 regression: multi-line SRT -> ASS escapes `\n` as `\N` cleanly and
/// round-trips back to SRT without dropping lines 2+, and ASS -> SRT/VTT
/// unescapes `\N` and strips `{\i1}` override tags instead of leaking them.
#[test]
fn captions_cli_preserves_multiline_ass_and_strips_ass_markup_on_export() {
    let scratch = Scratch::new("captions-ass-multiline");
    let multi_srt = scratch.path().join("multi.srt");
    fs::write(
        &multi_srt,
        "1\n00:00:01,000 --> 00:00:04,000\nLine one\nLine two\n\n",
    )
    .unwrap();

    let ass_out = scratch.path().join("multi.ass");
    scratch.cli(&[
        "--captions",
        &json!({
            "action": "convert",
            "source": multi_srt.display().to_string(),
            "output": ass_out.display().to_string(),
            "format": "ass",
        })
        .to_string(),
    ]);
    let ass_text = fs::read_to_string(&ass_out).unwrap();
    assert!(
        ass_text.contains("Line one\\NLine two"),
        "ASS output must escape line breaks as \\N:\n{ass_text}"
    );
    assert!(
        !ass_text.lines().any(|l| l.trim() == "Line two"),
        "ASS output must never emit an orphan raw second line:\n{ass_text}"
    );

    let srt_back = scratch.path().join("roundtrip.srt");
    scratch.cli(&[
        "--captions",
        &json!({
            "action": "convert",
            "source": ass_out.display().to_string(),
            "output": srt_back.display().to_string(),
            "format": "srt",
        })
        .to_string(),
    ]);
    let roundtrip_cues = reparse(&srt_back, "srt");
    assert_eq!(roundtrip_cues.len(), 1);
    assert_eq!(roundtrip_cues[0].text, "Line one\nLine two");

    // Styled ASS -> SRT and VTT must strip override tags and unescape \N.
    let styled_ass = scratch.path().join("styled.ass");
    fs::write(
        &styled_ass,
        "[Script Info]\nScriptType: v4.00+\n\n[Events]\n\
         Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n\
         Dialogue: 0,0:00:01.00,0:00:04.00,Default,,0,0,0,,Hello {\\i1}world{\\i0}\\NSecond line\n",
    )
    .unwrap();
    for fmt in ["srt", "vtt"] {
        let out = scratch.path().join(format!("styled.{fmt}"));
        scratch.cli(&[
            "--captions",
            &json!({
                "action": "convert",
                "source": styled_ass.display().to_string(),
                "output": out.display().to_string(),
                "format": fmt,
            })
            .to_string(),
        ]);
        let cues = reparse(&out, fmt);
        assert_eq!(cues.len(), 1);
        assert_eq!(cues[0].text, "Hello world\nSecond line", "format={fmt}");
    }
}

/// P1-3 regression: standard WebVTT 2-part `MM:SS.mmm` timestamps and `REGION`
/// blocks parse cleanly through CLI report & convert.
#[test]
fn captions_cli_parses_vtt_two_part_timestamps_and_region_blocks() {
    let scratch = Scratch::new("captions-vtt-spec");
    let vtt = scratch.path().join("spec.vtt");
    fs::write(
        &vtt,
        "WEBVTT\n\n\
         REGION\n\
         id:lower\n\
         width:60%\n\
         lines:2\n\n\
         00:01.000 --> 00:04.000 region:lower\n\
         Two-part WebVTT cue\n\n",
    )
    .unwrap();

    let report = scratch.cli(&[
        "--captions",
        &json!({
            "action": "report",
            "source": vtt.display().to_string(),
        })
        .to_string(),
    ]);
    assert_eq!(report["cues"], json!(1));
    assert_eq!(report["first_start_ms"], json!(1_000));
    assert_eq!(report["last_end_ms"], json!(4_000));

    let srt = scratch.path().join("spec.srt");
    scratch.cli(&[
        "--captions",
        &json!({
            "action": "convert",
            "source": vtt.display().to_string(),
            "output": srt.display().to_string(),
            "format": "srt",
        })
        .to_string(),
    ]);
    let cues = reparse(&srt, "srt");
    assert_eq!(cues.len(), 1);
    assert_eq!(cues[0].text, "Two-part WebVTT cue");
}

#[test]
fn captions_cli_conforms_shifts_and_repairs_overlaps() {
    let scratch = Scratch::new("captions-timing");
    let [srt, _, _] = write_caption_fixtures(scratch.path());

    let conformed = scratch.path().join("conformed.srt");
    let result = scratch.cli(&[
        "--captions",
        &json!({
            "action": "conform",
            "source": srt.display().to_string(),
            "output": conformed.display().to_string(),
            "format": "srt",
            "source_frame_rate": "29.97",
            "target_frame_rate": "25",
        })
        .to_string(),
    ]);
    assert_eq!(result["action"], json!("conform"));
    assert_eq!(result["extra"]["from"]["label"], json!("29.97"));
    assert_eq!(result["extra"]["to"]["label"], json!("25"));
    let text = fs::read_to_string(&conformed).unwrap();
    assert!(text.contains("00:00:01,200 --> 00:00:04,800"), "{text}");
    let conformed_cues = reparse(&conformed, "srt");
    assert_eq!(conformed_cues.len(), 5);
    for cue in &conformed_cues {
        assert_eq!(cue.start_ms % 40, 0);
        assert_eq!(cue.end_ms % 40, 0);
    }

    let shifted = scratch.path().join("shifted.srt");
    let result = scratch.cli(&[
        "--captions",
        &json!({
            "action": "shift",
            "source": srt.display().to_string(),
            "output": shifted.display().to_string(),
            "format": "srt",
            "timing_offset_ms": 250,
        })
        .to_string(),
    ]);
    assert_eq!(result["extra"]["offset_ms"], json!(250));
    let text = fs::read_to_string(&shifted).unwrap();
    assert!(text.contains("00:00:01,250 --> 00:00:04,250"), "{text}");

    let reported = scratch.cli(&[
        "--captions",
        &json!({ "action": "report", "source": srt.display().to_string() }).to_string(),
    ]);
    assert_eq!(reported["cues"], json!(5));
    assert_eq!(reported["overlaps"].as_array().unwrap().len(), 1);

    let trimmed = scratch.path().join("trimmed.srt");
    scratch.cli(&[
        "--captions",
        &json!({
            "action": "fix_overlaps",
            "source": srt.display().to_string(),
            "output": trimmed.display().to_string(),
            "format": "srt",
            "overlap_policy": "trim",
        })
        .to_string(),
    ]);
    let text = fs::read_to_string(&trimmed).unwrap();
    assert!(text.contains("00:00:01,000 --> 00:00:03,500"), "{text}");

    scratch.set("captions.overlap_policy", "merge");
    let merged = scratch.path().join("merged.srt");
    let result = scratch.cli(&[
        "--captions",
        &json!({
            "action": "fix_overlaps",
            "source": srt.display().to_string(),
            "output": merged.display().to_string(),
            "format": "srt",
        })
        .to_string(),
    ]);
    assert_eq!(result["extra"]["policy"], json!("merge"));
    assert_eq!(result["extra"]["resolved_to"], json!(4));
    let cues = reparse(&merged, "srt");
    assert_eq!(cues.len(), 4);
    assert_eq!(cues[0].start_ms, 1_000);
    assert_eq!(cues[0].end_ms, 6_250);
    assert!(cues[0].text.contains(LANGUAGES[1]));
}

/// P1-2 regression: layout splitting distributes duration proportionally across
/// split chunks so `layout` never creates duplicate overlapping timestamps.
#[test]
fn captions_cli_reports_and_lays_out_without_creating_overlaps() {
    let scratch = Scratch::new("captions-layout");
    let single_long = scratch.path().join("single-long.srt");
    fs::write(
        &single_long,
        format!("1\n00:00:01,000 --> 00:00:05,000\n{LONG_LINE}\n\n"),
    )
    .unwrap();

    let split_out = scratch.path().join("split.srt");
    let result = scratch.cli(&[
        "--captions",
        &json!({
            "action": "layout",
            "source": single_long.display().to_string(),
            "output": split_out.display().to_string(),
            "format": "srt",
            "max_chars_per_line": 20,
            "max_lines": 1,
        })
        .to_string(),
    ]);
    assert_eq!(result["action"], json!("layout"));
    let split_cues = reparse(&split_out, "srt");
    assert!(
        split_cues.len() > 3,
        "expected multiple split cues: {split_cues:?}"
    );
    assert_eq!(split_cues.first().unwrap().start_ms, 1_000);
    assert_eq!(split_cues.last().unwrap().end_ms, 5_000);
    for pair in split_cues.windows(2) {
        assert!(
            pair[0].end_ms <= pair[1].start_ms,
            "split cues overlap: {:?} vs {:?}",
            pair[0],
            pair[1]
        );
        assert!(pair[0].end_ms > pair[0].start_ms);
    }
    let split_report = scratch.cli(&[
        "--captions",
        &json!({ "action": "report", "source": split_out.display().to_string() }).to_string(),
    ]);
    assert_eq!(
        split_report["overlaps"].as_array().unwrap().len(),
        0,
        "layout split must produce zero overlaps: {split_report}"
    );

    // Saved settings flow into layout runs.
    let [srt, _, _] = write_caption_fixtures(scratch.path());
    let wide = scratch.path().join("wide.srt");
    let result = scratch.cli(&[
        "--captions",
        &json!({
            "action": "layout",
            "source": srt.display().to_string(),
            "output": wide.display().to_string(),
            "format": "srt",
        })
        .to_string(),
    ]);
    assert_eq!(result["extra"]["columns"], json!(42));
    scratch.set("captions.max_chars_per_line", "20");
    let narrow = scratch.path().join("narrow.srt");
    let result = scratch.cli(&[
        "--captions",
        &json!({
            "action": "layout",
            "source": srt.display().to_string(),
            "output": narrow.display().to_string(),
            "format": "srt",
        })
        .to_string(),
    ]);
    assert_eq!(result["extra"]["columns"], json!(20));
    let narrow_cues = reparse(&narrow, "srt");
    assert!(widest_line(&narrow_cues) <= 20);
}

/// P0-2, P0-3, P0-4 regression: standards-compliant ATSC A/53 GA94, DirecTV,
/// and SCTE-20 CEA-608 (CC1/CC2/CC3/CC4) and multi-service CEA-708 extraction
/// across H.264 MP4, HEVC MP4, B-frame `ctts` MP4, H.264 MPEG-TS (PTS+DTS),
/// HEVC MPEG-TS (PTS+DTS), and MPEG-2 MPEG-TS (GA94 + SCTE-20, PTS+DTS).
#[test]
fn captions_cli_decodes_real_atsc_a53_directv_and_scte20_across_containers_and_codecs() {
    let scratch = Scratch::new("captions-cea-standards");
    let media = media_fixture(scratch.path());

    // 1. H.264 MP4 ATSC A/53 GA94: CC1, CC2, CC3 (Field 2), CC4 (silent), and 708 (SERVICE1 + SERVICE2).
    for (channel, expected_text) in [("cc1", "WHAT"), ("cc2", "TWO"), ("cc3", "THREE")] {
        let out = scratch.path().join(format!("mp4-{channel}.srt"));
        let result = scratch.cli(&[
            "--captions",
            &json!({
                "action": "decode_cea",
                "source": media.display().to_string(),
                "output": out.display().to_string(),
                "format": "srt",
                "cea_channel": channel,
            })
            .to_string(),
        ]);
        assert_eq!(result["action"], json!("decode_cea"));
        assert_eq!(result["extra"]["cea"], json!("608"));
        let cues = reparse(&out, "srt");
        assert_eq!(cues.len(), 1, "channel {channel}");
        assert_eq!(cues[0].text, expected_text, "channel {channel}");
    }

    // CC4 is not carried by media_fixture -> 0 cues.
    let cc4_empty = scratch.path().join("mp4-cc4-empty.srt");
    let result = scratch.cli(&[
        "--captions",
        &json!({
            "action": "decode_cea",
            "source": media.display().to_string(),
            "output": cc4_empty.display().to_string(),
            "format": "srt",
            "cea_channel": "cc4",
        })
        .to_string(),
    ]);
    assert_eq!(result["cues"], json!(0));

    // CEA-708 decodes BOTH Service 1 ("HI") and Service 2 ("HOLA") and preserves SERVICE1/SERVICE2 in VTT & MCC!
    let vtt708 = scratch.path().join("mp4-708.vtt");
    let result = scratch.cli(&[
        "--captions",
        &json!({
            "action": "decode_cea",
            "source": media.display().to_string(),
            "output": vtt708.display().to_string(),
            "format": "vtt",
            "cea_channel": "708",
        })
        .to_string(),
    ]);
    assert_eq!(result["extra"]["cea"], json!("708"));
    let cues708 = reparse(&vtt708, "vtt");
    assert_eq!(
        cues708.len(),
        2,
        "expected SERVICE1 + SERVICE2: {cues708:?}"
    );
    let s1 = cues708
        .iter()
        .find(|c| c.identifier.as_deref() == Some("SERVICE1"))
        .unwrap();
    let s2 = cues708
        .iter()
        .find(|c| c.identifier.as_deref() == Some("SERVICE2"))
        .unwrap();
    assert_eq!(s1.text, "HI");
    assert_eq!(s2.text, "HOLA");

    // 2. H.264 MPEG-TS (stream_type 0x1B) with PES PTS+DTS (0xC0) carrying CC1, CC4 (Field 2), and 708!
    let h264_ts = scratch.path().join("broadcast-h264.ts");
    let mut ts_t0 = Vec::new();
    ts_t0.extend(cea608_triplets(1, CEA608_CC1_WHAT));
    ts_t0.extend(cea608_triplets(2, CEA608_CC4_FOUR));
    ts_t0.extend(dtvcc_triplets(&[(1, CEA708_SVC1_HI)], 0));
    let ts_t1 = cea608_triplets(1, &[(0x14, 0x2C)]);
    let h264_f0 = annexb_stream(&[
        build_sei_nal(false, &atsc_ga94_t35_payload(&ts_t0)),
        vec![0x65, 0x88],
    ]);
    let h264_f1 = annexb_stream(&[
        build_sei_nal(false, &atsc_ga94_t35_payload(&ts_t1)),
        vec![0x41, 0x9A],
    ]);
    write_mpeg_ts(&h264_ts, 0x1B, true, &[(1_000, h264_f0), (3_000, h264_f1)]);

    for (channel, expected) in [("cc1", "WHAT"), ("cc4", "FOUR"), ("708", "HI")] {
        let out = scratch.path().join(format!("h264-ts-{channel}.vtt"));
        let res = scratch.cli(&[
            "--captions",
            &json!({
                "action": "decode_cea",
                "source": h264_ts.display().to_string(),
                "output": out.display().to_string(),
                "format": "vtt",
                "cea_channel": channel,
            })
            .to_string(),
        ]);
        assert_eq!(res["cues"], json!(1), "H.264 TS {channel}: {res}");
        let cues = reparse(&out, "vtt");
        assert_eq!(cues[0].text, expected);
        if channel == "cc4" {
            assert_eq!(cues[0].identifier.as_deref(), Some("CC4"));
        } else if channel == "708" {
            assert_eq!(cues[0].identifier.as_deref(), Some("SERVICE1"));
        }
    }

    // 3. HEVC MPEG-TS (stream_type 0x24) with HEVC PREFIX_SEI_NUT=39 and PES PTS+DTS (0xC0).
    let hevc_ts = scratch.path().join("broadcast-hevc.ts");
    let hevc_sei = build_sei_nal(true, &atsc_ga94_t35_payload(&ts_t0));
    let hevc_idr = vec![0x26, 0x01, 0xAF, 0x00];
    write_mpeg_ts(
        &hevc_ts,
        0x24,
        true,
        &[(1_000, annexb_stream(&[hevc_sei, hevc_idr]))],
    );
    let hevc_out = scratch.path().join("hevc-ts-cc1.srt");
    scratch.cli(&[
        "--captions",
        &json!({
            "action": "decode_cea",
            "source": hevc_ts.display().to_string(),
            "output": hevc_out.display().to_string(),
            "format": "srt",
            "cea_channel": "cc1",
        })
        .to_string(),
    ]);
    assert_eq!(reparse(&hevc_out, "srt")[0].text, "WHAT");

    // 4. MPEG-2 MPEG-TS (stream_type 0x02) with PES PTS+DTS (0xC0) carrying GA94 user_data (00 00 01 B2).
    let mpeg2_ga94_ts = scratch.path().join("broadcast-mpeg2-ga94.ts");
    let mut mpeg2_pic = vec![0x00, 0x00, 0x01, 0x00, 0x00, 0x08, 0x00, 0x00];
    mpeg2_pic.extend_from_slice(&mpeg2_ga94_user_data(&cea608_triplets(1, CEA608_CC1_WHAT)));
    mpeg2_pic.extend_from_slice(&[0x00, 0x00, 0x01, 0x01, 0xFF]);
    write_mpeg_ts(&mpeg2_ga94_ts, 0x02, true, &[(2_000, mpeg2_pic)]);
    let mpeg2_out = scratch.path().join("mpeg2-ga94.srt");
    scratch.cli(&[
        "--captions",
        &json!({
            "action": "decode_cea",
            "source": mpeg2_ga94_ts.display().to_string(),
            "output": mpeg2_out.display().to_string(),
            "format": "srt",
            "cea_channel": "cc1",
        })
        .to_string(),
    ]);
    assert_eq!(reparse(&mpeg2_out, "srt")[0].text, "WHAT");

    // 5. MPEG-2 MPEG-TS carrying ANSI/SCTE-20 user_data (Field 1 CC1 + Field 2 CC3).
    let scte20_ts = scratch.path().join("broadcast-mpeg2-scte20.ts");
    let mut scte_entries: Vec<(u8, u8, u8)> = Vec::new();
    for &(a, b) in CEA608_CC1_WHAT {
        scte_entries.push((1, a, b));
    }
    for &(a, b) in CEA608_CC3_THREE {
        scte_entries.push((2, a, b));
    }
    let mut scte_pic = vec![0x00, 0x00, 0x01, 0x00, 0x00, 0x08, 0x00, 0x00];
    scte_pic.extend_from_slice(&mpeg2_scte20_user_data(&scte_entries));
    scte_pic.extend_from_slice(&[0x00, 0x00, 0x01, 0x01, 0xFF]);
    write_mpeg_ts(&scte20_ts, 0x02, true, &[(1_500, scte_pic)]);
    for (channel, expected) in [("cc1", "WHAT"), ("cc3", "THREE")] {
        let out = scratch.path().join(format!("scte20-{channel}.srt"));
        scratch.cli(&[
            "--captions",
            &json!({
                "action": "decode_cea",
                "source": scte20_ts.display().to_string(),
                "output": out.display().to_string(),
                "format": "srt",
                "cea_channel": channel,
            })
            .to_string(),
        ]);
        assert_eq!(reparse(&out, "srt")[0].text, expected, "SCTE-20 {channel}");
    }

    // 6. DirecTV T.35 (0xB5 0x00 0x2F 0x03) inside HEVC MP4 (`hvc1` + `hvcC`).
    let directv_mp4 = scratch.path().join("directv-hevc.mp4");
    let dtv_sei = build_sei_nal(
        true,
        &directv_t35_payload(&cea608_triplets(1, CEA608_CC1_WHAT)),
    );
    write_minimal_mp4(
        &directv_mp4,
        true,
        1000,
        1000,
        &[avcc_sample(&[dtv_sei, vec![0x26, 0x01, 0xAF]])],
        None,
    );
    let dtv_out = scratch.path().join("directv.srt");
    scratch.cli(&[
        "--captions",
        &json!({
            "action": "decode_cea",
            "source": directv_mp4.display().to_string(),
            "output": dtv_out.display().to_string(),
            "format": "srt",
            "cea_channel": "cc1",
        })
        .to_string(),
    ]);
    assert_eq!(reparse(&dtv_out, "srt")[0].text, "WHAT");

    // 7. B-frame `ctts` presentation-order reordering in MP4:
    //    Sample 0 (DTS=0, CTTS=+2000 -> PTS=2000) carries "AT" + EOC.
    //    Sample 1 (DTS=1000, CTTS=0 -> PTS=1000) carries PAC + "WH".
    //    Only presentation-order sorting produces "WHAT" (decode order would lose "WH").
    let bframe_mp4 = scratch.path().join("bframe-ctts.mp4");
    let part_late = build_sei_nal(
        false,
        &atsc_ga94_t35_payload(&cea608_triplets(1, &[(0x41, 0x54), (0x14, 0x2F)])),
    );
    let part_early = build_sei_nal(
        false,
        &atsc_ga94_t35_payload(&cea608_triplets(
            1,
            &[(0x14, 0x20), (0x14, 0x40), (0x57, 0x48)],
        )),
    );
    write_minimal_mp4(
        &bframe_mp4,
        false,
        1000,
        1000,
        &[
            avcc_sample(&[part_late, vec![0x65, 0x88]]),
            avcc_sample(&[part_early, vec![0x41, 0x9A]]),
        ],
        Some(&[2000, 0]),
    );
    let bframe_out = scratch.path().join("bframe.srt");
    scratch.cli(&[
        "--captions",
        &json!({
            "action": "decode_cea",
            "source": bframe_mp4.display().to_string(),
            "output": bframe_out.display().to_string(),
            "format": "srt",
            "cea_channel": "cc1",
        })
        .to_string(),
    ]);
    assert_eq!(reparse(&bframe_out, "srt")[0].text, "WHAT");
}

/// Decoded CEA-608 and CEA-708 captions embed cleanly into SCC and MCC (with
/// CEA-708 retaining `SERVICE1`/`SERVICE2` instead of downgrading to CC1).
#[test]
fn captions_cli_embeds_decoded_cea_as_scc_and_mcc() {
    let scratch = Scratch::new("captions-embed");
    let media = media_fixture(scratch.path());

    let decoded = scratch.path().join("decoded.srt");
    let result = scratch.cli(&[
        "--captions",
        &json!({
            "action": "decode_cea",
            "source": media.display().to_string(),
            "output": decoded.display().to_string(),
            "format": "srt",
            "cea_channel": "cc1",
        })
        .to_string(),
    ]);
    assert_eq!(result["cues"], json!(1));
    assert_eq!(reparse(&decoded, "srt")[0].text, "WHAT");

    let scc = scratch.path().join("embedded.scc");
    scratch.cli(&[
        "--captions",
        &json!({
            "action": "shift",
            "source": decoded.display().to_string(),
            "output": scc.display().to_string(),
            "format": "scc",
            "timing_offset_ms": 1_000,
        })
        .to_string(),
    ]);
    let scc_cues = reparse(&scc, "scc");
    assert_eq!(scc_cues.len(), 1);
    assert_eq!(scc_cues[0].text, "WHAT");

    let mcc = scratch.path().join("embedded.mcc");
    scratch.cli(&[
        "--captions",
        &json!({
            "action": "shift",
            "source": decoded.display().to_string(),
            "output": mcc.display().to_string(),
            "format": "mcc",
            "timing_offset_ms": 1_000,
        })
        .to_string(),
    ]);
    let mcc_cues = reparse(&mcc, "mcc");
    assert_eq!(mcc_cues.len(), 1);
    assert_eq!(mcc_cues[0].text, "WHAT");

    // CEA-708 decoded to VTT -> shifted to MCC preserves SERVICE1 and SERVICE2!
    let decoded708 = scratch.path().join("decoded708.vtt");
    scratch.cli(&[
        "--captions",
        &json!({
            "action": "decode_cea",
            "source": media.display().to_string(),
            "output": decoded708.display().to_string(),
            "format": "vtt",
            "cea_channel": "708",
        })
        .to_string(),
    ]);
    let mcc708 = scratch.path().join("embedded708.mcc");
    scratch.cli(&[
        "--captions",
        &json!({
            "action": "shift",
            "source": decoded708.display().to_string(),
            "output": mcc708.display().to_string(),
            "format": "mcc",
            "timing_offset_ms": 1_000,
        })
        .to_string(),
    ]);
    let mcc708_cues = reparse(&mcc708, "mcc");
    assert_eq!(mcc708_cues.len(), 2);
    assert!(mcc708_cues
        .iter()
        .any(|c| c.identifier.as_deref() == Some("SERVICE1") && c.text == "HI"));
    assert!(mcc708_cues
        .iter()
        .any(|c| c.identifier.as_deref() == Some("SERVICE2") && c.text == "HOLA"));
}

/// P1-5 regression: output path safety guards refuse existing files (unless
/// overwrite), parent traversal, canonical AND relative `./` source==output,
/// directories, and BOTH dangling and live symlinks EVEN with `overwrite: true`.
#[test]
fn captions_cli_output_safety_guards() {
    let scratch = Scratch::new("captions-safety");
    let [srt, _, _] = write_caption_fixtures(scratch.path());

    let convert = |output: &Path, overwrite: bool| {
        let mut request = json!({
            "action": "convert",
            "source": srt.display().to_string(),
            "output": output.display().to_string(),
            "format": "srt",
        });
        if overwrite {
            request["overwrite"] = json!(true);
        }
        scratch.cli(&["--captions", &request.to_string()])
    };

    let first = scratch.path().join("out.srt");
    let result = convert(&first, false);
    assert_eq!(result["cues"], json!(5));
    fs::write(&first, "stale content\n").unwrap();

    let stderr = scratch.cli_fail(&[
        "--captions",
        &json!({
            "action": "convert",
            "source": srt.display().to_string(),
            "output": first.display().to_string(),
            "format": "srt",
        })
        .to_string(),
    ]);
    assert!(
        stderr.contains("already exists; pass overwrite to replace it"),
        "{stderr}"
    );
    assert_eq!(fs::read_to_string(&first).unwrap(), "stale content\n");

    let result = convert(&first, true);
    assert_eq!(result["cues"], json!(5));
    assert!(fs::read_to_string(&first)
        .unwrap()
        .contains("00:00:01,000 --> 00:00:04,000"));

    // Parent traversal refused.
    let traversal = scratch.path().join("..").join("captions-traversal.srt");
    let stderr = scratch.cli_fail(&[
        "--captions",
        &json!({
            "action": "convert",
            "source": srt.display().to_string(),
            "output": traversal.display().to_string(),
            "format": "srt",
        })
        .to_string(),
    ]);
    assert!(
        stderr.contains("walks above its own directory with .."),
        "{stderr}"
    );

    // Exact source==output refused.
    let stderr = scratch.cli_fail(&[
        "--captions",
        &json!({
            "action": "convert",
            "source": srt.display().to_string(),
            "output": srt.display().to_string(),
            "format": "srt",
        })
        .to_string(),
    ]);
    assert!(stderr.contains("is the source itself"), "{stderr}");

    // Non-canonical relative `./captions.srt` pointing to absolute source refused EVEN WITH overwrite=true!
    let original_srt = fs::read_to_string(&srt).unwrap();
    let stderr = scratch.cli_fail_in(
        scratch.path(),
        &[
            "--captions",
            &json!({
                "action": "convert",
                "source": srt.display().to_string(),
                "output": "./captions.srt",
                "format": "srt",
                "overwrite": true,
            })
            .to_string(),
        ],
    );
    assert!(stderr.contains("is the source itself"), "{stderr}");
    assert_eq!(fs::read_to_string(&srt).unwrap(), original_srt);

    // Directory output refused.
    let directory = scratch.path().join("adir");
    fs::create_dir_all(&directory).unwrap();
    let stderr = scratch.cli_fail(&[
        "--captions",
        &json!({
            "action": "convert",
            "source": srt.display().to_string(),
            "output": directory.display().to_string(),
            "format": "srt",
        })
        .to_string(),
    ]);
    assert!(stderr.contains("is a directory"), "{stderr}");

    // Both dangling and live symlinks are refused even when `overwrite: true`
    // so arbitrary symlink targets are never clobbered.
    #[cfg(unix)]
    {
        let dangling_link = scratch.path().join("dangling.srt");
        let dangling_target = scratch.path().join("elsewhere.srt");
        std::os::unix::fs::symlink(&dangling_target, &dangling_link).unwrap();
        for overwrite in [false, true] {
            let stderr = scratch.cli_fail(&[
                "--captions",
                &json!({
                    "action": "convert",
                    "source": srt.display().to_string(),
                    "output": dangling_link.display().to_string(),
                    "format": "srt",
                    "overwrite": overwrite,
                })
                .to_string(),
            ]);
            assert!(
                stderr.contains("symlink"),
                "overwrite={overwrite}: {stderr}"
            );
            assert!(
                !dangling_target.exists(),
                "overwrite={overwrite} touched dangling target"
            );
        }

        let victim = scratch.path().join("victim.srt");
        fs::write(&victim, "DO NOT TOUCH\n").unwrap();
        let live_link = scratch.path().join("live.srt");
        std::os::unix::fs::symlink(&victim, &live_link).unwrap();
        let stderr = scratch.cli_fail(&[
            "--captions",
            &json!({
                "action": "convert",
                "source": srt.display().to_string(),
                "output": live_link.display().to_string(),
                "format": "srt",
                "overwrite": true,
            })
            .to_string(),
        ]);
        assert!(stderr.contains("symlink"), "{stderr}");
        assert_eq!(fs::read_to_string(&victim).unwrap(), "DO NOT TOUCH\n");
    }
}

/// P2-3 regression: MCP wire schema and wrapped `input` validation enforce the
/// exact same closed field set (both reject `source_path` symmetrically).
#[test]
fn captions_mcp_tool_schema_is_strict_and_rejects_unknown_fields() {
    let scratch = Scratch::new("captions-schema");
    let [srt, _, _] = write_caption_fixtures(scratch.path());
    let server = LiveServer::start(scratch.path());

    let captions = server
        .tools()
        .into_iter()
        .find(|tool| tool["name"] == json!("captions"))
        .expect("the captions tool is served");
    let schema = &captions["inputSchema"];
    assert_eq!(schema["additionalProperties"], json!(false), "{schema}");
    assert_eq!(schema["required"], json!([]), "{schema}");
    let props = &schema["properties"];
    assert_eq!(
        props["action"],
        json!({"type":"string","enum":["report","convert","conform","shift","fix_overlaps","layout","decode_cea"]})
    );
    assert_eq!(props["source"], json!({"type":"string"}));
    assert!(
        props.get("source_path").is_none(),
        "source_path is not part of schema"
    );
    assert_eq!(props["output"], json!({"type":"string"}));
    assert_eq!(
        props["format"],
        json!({"type":"string","enum":["srt","vtt","ass","ttml","scc","mcc"]})
    );
    assert_eq!(props["source_frame_rate"], json!({"type":"string"}));
    assert_eq!(props["target_frame_rate"], json!({"type":"string"}));
    assert_eq!(props["timing_offset_ms"], json!({"type":"integer"}));
    assert_eq!(
        props["overlap_policy"],
        json!({"type":"string","enum":["report","trim","merge","drop"]})
    );
    assert_eq!(
        props["max_chars_per_line"],
        json!({"type":"integer","minimum":0})
    );
    assert_eq!(props["max_lines"], json!({"type":"integer","minimum":0}));
    assert_eq!(
        props["cea_channel"],
        json!({"type":"string","enum":["cc1","cc2","cc3","cc4","708"]})
    );
    assert_eq!(props["overwrite"], json!({"type":"boolean"}));
    assert_eq!(props["input"], json!({"type":["object","string"]}));

    // Unknown field rejected on both top-level and wrapped input.
    let text = server.fails(
        "captions",
        json!({"action":"report","source":srt.display().to_string(),"bogus":true}),
    );
    assert!(text.contains("bogus") || text.contains("Invalid"), "{text}");
    let text = server.fails(
        "captions",
        json!({"input":{"action":"report","source":srt.display().to_string(),"bogus":true}}),
    );
    assert!(text.contains("unknown field"), "{text}");

    // P2-3: `source_path` rejected symmetrically on BOTH top-level and wrapped input.
    let text = server.fails(
        "captions",
        json!({"action":"report","source_path":srt.display().to_string()}),
    );
    assert!(
        text.contains("source_path") || text.contains("Invalid"),
        "{text}"
    );
    let text = server.fails(
        "captions",
        json!({"input":{"action":"report","source_path":srt.display().to_string()}}),
    );
    assert!(
        text.contains("source_path") || text.contains("unknown field"),
        "{text}"
    );

    // Unknown action rejected on both wire and engine.
    let text = server.fails(
        "captions",
        json!({"action":"teleport","source":srt.display().to_string()}),
    );
    assert!(text.contains("action"), "{text}");
    let text = server.fails(
        "captions",
        json!({"input":{"action":"teleport","source":srt.display().to_string()}}),
    );
    assert!(text.contains("Unknown captions action"), "{text}");
}

#[test]
fn captions_serve_rpc_writes_and_follows_changed_settings() {
    let scratch = Scratch::new("captions-serve");
    let [srt, _, _] = write_caption_fixtures(scratch.path());
    let server = LiveServer::start(scratch.path());

    let converted = scratch.path().join("served.vtt");
    let result = server.ok(
        "captions",
        json!({
            "action": "convert",
            "source": srt.display().to_string(),
            "output": converted.display().to_string(),
            "format": "vtt",
        }),
    );
    assert_eq!(result["action"], json!("convert"));
    assert_eq!(result["format"], json!("vtt"));
    assert_eq!(result["cues"], json!(5));
    let served = fs::read_to_string(&converted).unwrap();
    assert!(served.starts_with("WEBVTT"));
    for language in LANGUAGES {
        assert!(served.contains(language));
    }
    assert_eq!(reparse(&converted, "vtt").len(), 5);

    let wide = scratch.path().join("served-wide.srt");
    let request = json!({
        "action": "layout",
        "source": srt.display().to_string(),
        "output": wide.display().to_string(),
        "format": "srt",
    });
    let result = server.ok("captions", request.clone());
    assert_eq!(result["extra"]["columns"], json!(42));

    scratch.set("captions.max_chars_per_line", "20");
    let narrow = scratch.path().join("served-narrow.srt");
    let mut request = request;
    request["output"] = json!(narrow.display().to_string());
    let result = server.ok("captions", request);
    assert_eq!(result["extra"]["columns"], json!(20));
    let narrow_cues = reparse(&narrow, "srt");
    assert!(widest_line(&narrow_cues) <= 20);
}
