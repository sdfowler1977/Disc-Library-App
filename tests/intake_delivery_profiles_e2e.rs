//! The intake and delivery end-to-end proof.
//!
//! The file survey, the legacy survey and the delivery plan are each run
//! three ways: against the library, against the command line, and against the
//! served bridge. Every fixture is built here from the headers the product
//! reads, so the proof reads real bytes rather than a stand-in.

#[path = "../src/media_pipeline/mpeg2.rs"]
pub mod mpeg2;

use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::atomic::{AtomicU32, Ordering},
};

use serde_json::{json, Value};

use disc_library::{delivery_profiles, file_intake, legacy_intake};

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

/// A scratch directory that removes itself when the test ends.
struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        static COUNTER: AtomicU32 = AtomicU32::new(0);
        let stamp = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat/tmp")
            .join(format!("intake-delivery-{tag}-{}-{stamp}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("scratch");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    fn join(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let path = self.join(name);
        fs::write(&path, bytes).unwrap();
        path
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// The product, run against a scratch data folder.
fn process(dir: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.env("DISC_LIBRARY_DATA", dir);
    command
}

/// Run the product and read its answer.
fn cli(dir: &Path, args: &[&str]) -> Value {
    let output = process(dir).args(args).output().unwrap();
    assert!(
        output.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

/// Run the product and read the failure it reports.
fn cli_error(dir: &Path, args: &[&str]) -> String {
    let output = process(dir).args(args).output().unwrap();
    assert!(
        !output.status.success(),
        "{args:?} was expected to fail: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    String::from_utf8_lossy(&output.stderr).into_owned()
}

// ---------------------------------------------------------------------------
// Fixture builders
// ---------------------------------------------------------------------------

/// A box whose declared size matches its payload.
fn box_of(kind: &str, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&((payload.len() + 8) as u32).to_be_bytes());
    out.extend_from_slice(kind.as_bytes());
    out.extend_from_slice(payload);
    out
}

/// An ISO base media file carrying one picture track.
fn build_iso(brand: &[u8; 4]) -> Vec<u8> {
    let mut ftyp = Vec::new();
    ftyp.extend_from_slice(brand);
    ftyp.extend_from_slice(&[0, 0, 2, 0]);
    ftyp.extend_from_slice(b"isomiso2avc1mp41");

    let mut mvhd = Vec::new();
    mvhd.push(0);
    mvhd.extend_from_slice(&[0, 0, 0]);
    mvhd.extend_from_slice(&0u32.to_be_bytes());
    mvhd.extend_from_slice(&0u32.to_be_bytes());
    mvhd.extend_from_slice(&1000u32.to_be_bytes());
    mvhd.extend_from_slice(&2000u32.to_be_bytes());

    let mut tkhd = Vec::new();
    tkhd.push(0);
    tkhd.extend_from_slice(&[0, 0, 0]);
    tkhd.extend_from_slice(&0u32.to_be_bytes());
    tkhd.extend_from_slice(&0u32.to_be_bytes());
    tkhd.extend_from_slice(&1u32.to_be_bytes());
    tkhd.extend_from_slice(&0u32.to_be_bytes());
    tkhd.extend_from_slice(&2000u32.to_be_bytes());
    tkhd.extend_from_slice(&[0u8; 16]);
    tkhd.extend_from_slice(&[0u8; 36]);
    tkhd.extend_from_slice(&(640u32 << 16).to_be_bytes());
    tkhd.extend_from_slice(&(480u32 << 16).to_be_bytes());

    let mut mdhd = Vec::new();
    mdhd.push(0);
    mdhd.extend_from_slice(&[0, 0, 0]);
    mdhd.extend_from_slice(&0u32.to_be_bytes());
    mdhd.extend_from_slice(&0u32.to_be_bytes());
    mdhd.extend_from_slice(&30000u32.to_be_bytes());
    mdhd.extend_from_slice(&60000u32.to_be_bytes());
    mdhd.extend_from_slice(&[0, 0]);

    let mut hdlr = Vec::new();
    hdlr.push(0);
    hdlr.extend_from_slice(&[0, 0, 0]);
    hdlr.extend_from_slice(&0u32.to_be_bytes());
    hdlr.extend_from_slice(b"vide");
    hdlr.extend_from_slice(&[0u8; 12]);

    let mut stsd = Vec::new();
    stsd.push(0);
    stsd.extend_from_slice(&[0, 0, 0]);
    stsd.extend_from_slice(&1u32.to_be_bytes());
    stsd.extend_from_slice(&16u32.to_be_bytes());
    stsd.extend_from_slice(b"avc1");
    stsd.extend_from_slice(&[0u8; 8]);

    let mut stts = Vec::new();
    stts.push(0);
    stts.extend_from_slice(&[0, 0, 0]);
    stts.extend_from_slice(&1u32.to_be_bytes());
    stts.extend_from_slice(&60u32.to_be_bytes());
    stts.extend_from_slice(&1000u32.to_be_bytes());

    let mut stbl = Vec::new();
    stbl.extend_from_slice(&box_of("stsd", &stsd));
    stbl.extend_from_slice(&box_of("stts", &stts));

    let mut minf = Vec::new();
    minf.extend_from_slice(&box_of("stbl", &stbl));

    let mut mdia = Vec::new();
    mdia.extend_from_slice(&box_of("mdhd", &mdhd));
    mdia.extend_from_slice(&box_of("hdlr", &hdlr));
    mdia.extend_from_slice(&box_of("minf", &minf));

    let mut trak = Vec::new();
    trak.extend_from_slice(&box_of("tkhd", &tkhd));
    trak.extend_from_slice(&box_of("mdia", &mdia));

    let mut moov = Vec::new();
    moov.extend_from_slice(&box_of("mvhd", &mvhd));
    moov.extend_from_slice(&box_of("trak", &trak));

    let mut out = Vec::new();
    out.extend_from_slice(&box_of("ftyp", &ftyp));
    out.extend_from_slice(&box_of("moov", &moov));
    out
}

/// An ISO base media file carrying one sound track with the named sample
/// coding.
fn build_iso_sound(brand: &[u8; 4], entry_type: &[u8; 4]) -> Vec<u8> {
    let mut ftyp = Vec::new();
    ftyp.extend_from_slice(brand);
    ftyp.extend_from_slice(&[0, 0, 2, 0]);
    ftyp.extend_from_slice(b"M4A isomiso2");

    let mut mvhd = Vec::new();
    mvhd.push(0);
    mvhd.extend_from_slice(&[0, 0, 0]);
    mvhd.extend_from_slice(&0u32.to_be_bytes());
    mvhd.extend_from_slice(&0u32.to_be_bytes());
    mvhd.extend_from_slice(&1000u32.to_be_bytes());
    mvhd.extend_from_slice(&44100u32.to_be_bytes());

    let mut mdhd = Vec::new();
    mdhd.push(0);
    mdhd.extend_from_slice(&[0, 0, 0]);
    mdhd.extend_from_slice(&0u32.to_be_bytes());
    mdhd.extend_from_slice(&0u32.to_be_bytes());
    mdhd.extend_from_slice(&44100u32.to_be_bytes());
    mdhd.extend_from_slice(&44100u32.to_be_bytes());
    mdhd.extend_from_slice(&[0, 0]);

    let mut hdlr = Vec::new();
    hdlr.push(0);
    hdlr.extend_from_slice(&[0, 0, 0]);
    hdlr.extend_from_slice(&0u32.to_be_bytes());
    hdlr.extend_from_slice(b"soun");
    hdlr.extend_from_slice(&[0u8; 12]);

    // A version zero sound sample entry: the six reserved bytes, the data
    // reference, the version and revision, the vendor, the channel count,
    // the sample size, the compression and packet identifiers and the
    // fixed point sample rate.
    let mut entry = Vec::new();
    entry.extend_from_slice(&(36u32).to_be_bytes());
    entry.extend_from_slice(entry_type);
    entry.extend_from_slice(&[0u8; 6]);
    entry.extend_from_slice(&1u16.to_be_bytes());
    entry.extend_from_slice(&0u16.to_be_bytes());
    entry.extend_from_slice(&0u16.to_be_bytes());
    entry.extend_from_slice(&0u32.to_be_bytes());
    entry.extend_from_slice(&2u16.to_be_bytes());
    entry.extend_from_slice(&16u16.to_be_bytes());
    entry.extend_from_slice(&0u16.to_be_bytes());
    entry.extend_from_slice(&0u16.to_be_bytes());
    entry.extend_from_slice(&(44100u32 << 16).to_be_bytes());

    let mut stsd = Vec::new();
    stsd.push(0);
    stsd.extend_from_slice(&[0, 0, 0]);
    stsd.extend_from_slice(&1u32.to_be_bytes());
    stsd.extend_from_slice(&entry);

    let mut stbl = Vec::new();
    stbl.extend_from_slice(&box_of("stsd", &stsd));

    let mut minf = Vec::new();
    minf.extend_from_slice(&box_of("stbl", &stbl));

    let mut mdia = Vec::new();
    mdia.extend_from_slice(&box_of("mdhd", &mdhd));
    mdia.extend_from_slice(&box_of("hdlr", &hdlr));
    mdia.extend_from_slice(&box_of("minf", &minf));

    let mut trak = Vec::new();
    trak.extend_from_slice(&box_of("mdia", &mdia));

    let mut moov = Vec::new();
    moov.extend_from_slice(&box_of("mvhd", &mvhd));
    moov.extend_from_slice(&box_of("trak", &trak));

    let mut out = Vec::new();
    out.extend_from_slice(&box_of("ftyp", &ftyp));
    out.extend_from_slice(&box_of("moov", &moov));
    out
}

/// An element of the extensible markup language.
fn ebml_element(id: &[u8], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(id);
    let size = payload.len();
    if size < 0x7F {
        out.push(0x80 | size as u8);
    } else if size < 0x3FFF {
        out.push(0x40 | (size >> 8) as u8);
        out.push(size as u8);
    } else {
        out.push(0x20 | (size >> 16) as u8);
        out.push((size >> 8) as u8);
        out.push(size as u8);
    }
    out.extend_from_slice(payload);
    out
}

/// An unsigned element of the extensible markup language.
fn ebml_uint(id: &[u8], value: u64) -> Vec<u8> {
    let bytes = value.to_be_bytes();
    let first = bytes.iter().position(|b| *b != 0).unwrap_or(7);
    ebml_element(id, &bytes[first..])
}

/// A floating point element of the extensible markup language.
fn ebml_float(id: &[u8], value: f64) -> Vec<u8> {
    ebml_element(id, &value.to_be_bytes())
}

/// A Matroska file carrying one picture track and one sound track.
fn build_matroska() -> Vec<u8> {
    let mut header = ebml_element(&[0x1A, 0x45, 0xDF, 0xA3], &[0u8; 8]);
    header.extend_from_slice(&ebml_element(&[0x42, 0x82], b"matroska"));

    let mut video = ebml_uint(&[0xB0], 1280);
    video.extend_from_slice(&ebml_uint(&[0xBA], 720));
    video.extend_from_slice(&ebml_uint(&[0x9A], 2));
    video.extend_from_slice(&ebml_uint(&[0x23, 0xE3, 0x83], 41_666_667));
    let video_entry = ebml_element(&[0xE0], &video);

    let mut sound = ebml_uint(&[0x9F], 2);
    sound.extend_from_slice(&ebml_float(&[0xB5], 48000.0));
    let sound_entry = ebml_element(&[0xE1], &sound);

    let mut track = ebml_uint(&[0xD7], 1);
    track.extend_from_slice(&ebml_uint(&[0x73, 0xC5], 1));
    track.extend_from_slice(&ebml_uint(&[0x83], 1));
    track.extend_from_slice(&ebml_element(&[0x86], b"V_MPEG4/ISO/AVC"));
    track.extend_from_slice(&video_entry);
    let video_track = ebml_element(&[0xAE], &track);

    let mut sound_track = ebml_uint(&[0xD7], 2);
    sound_track.extend_from_slice(&ebml_uint(&[0x73, 0xC5], 2));
    sound_track.extend_from_slice(&ebml_uint(&[0x83], 2));
    sound_track.extend_from_slice(&ebml_element(&[0x86], b"A_AAC"));
    sound_track.extend_from_slice(&sound_entry);
    let audio_track = ebml_element(&[0xAE], &sound_track);

    let mut tracks = Vec::new();
    tracks.extend_from_slice(&video_track);
    tracks.extend_from_slice(&audio_track);
    let tracks = ebml_element(&[0x16, 0x54, 0xAE, 0x6B], &tracks);

    let mut info = ebml_uint(&[0x2A, 0xD7, 0xB1], 1_000_000);
    info.extend_from_slice(&ebml_float(&[0x44, 0x89], 5000.0));
    let info = ebml_element(&[0x15, 0x49, 0xA9, 0x66], &info);

    let mut segment = Vec::new();
    segment.extend_from_slice(&info);
    segment.extend_from_slice(&tracks);
    let segment = ebml_element(&[0x18, 0x53, 0x80, 0x67], &segment);

    let mut out = header;
    out.extend_from_slice(&segment);
    out
}

/// A WebM file carrying one VP9 picture track and one Opus sound track.
fn build_webm() -> Vec<u8> {
    let mut header = ebml_element(&[0x1A, 0x45, 0xDF, 0xA3], &[0u8; 8]);
    header.extend_from_slice(&ebml_element(&[0x42, 0x82], b"webm"));

    let mut video = ebml_uint(&[0xB0], 1920);
    video.extend_from_slice(&ebml_uint(&[0xBA], 1080));
    video.extend_from_slice(&ebml_uint(&[0x9A], 2));
    video.extend_from_slice(&ebml_uint(&[0x23, 0xE3, 0x83], 33_333_333));
    let video_entry = ebml_element(&[0xE0], &video);

    let mut sound = ebml_uint(&[0x9F], 2);
    sound.extend_from_slice(&ebml_float(&[0xB5], 48000.0));
    let sound_entry = ebml_element(&[0xE1], &sound);

    let mut track = ebml_uint(&[0xD7], 1);
    track.extend_from_slice(&ebml_uint(&[0x73, 0xC5], 1));
    track.extend_from_slice(&ebml_uint(&[0x83], 1));
    track.extend_from_slice(&ebml_element(&[0x86], b"V_VP9"));
    track.extend_from_slice(&video_entry);
    let video_track = ebml_element(&[0xAE], &track);

    let mut sound_track = ebml_uint(&[0xD7], 2);
    sound_track.extend_from_slice(&ebml_uint(&[0x73, 0xC5], 2));
    sound_track.extend_from_slice(&ebml_uint(&[0x83], 2));
    sound_track.extend_from_slice(&ebml_element(&[0x86], b"A_OPUS"));
    sound_track.extend_from_slice(&sound_entry);
    let audio_track = ebml_element(&[0xAE], &sound_track);

    let mut tracks = Vec::new();
    tracks.extend_from_slice(&video_track);
    tracks.extend_from_slice(&audio_track);
    let tracks = ebml_element(&[0x16, 0x54, 0xAE, 0x6B], &tracks);

    let mut info = ebml_uint(&[0x2A, 0xD7, 0xB1], 1_000_000);
    info.extend_from_slice(&ebml_float(&[0x44, 0x89], 2000.0));
    let info = ebml_element(&[0x15, 0x49, 0xA9, 0x66], &info);

    let mut segment = Vec::new();
    segment.extend_from_slice(&info);
    segment.extend_from_slice(&tracks);
    let segment = ebml_element(&[0x18, 0x53, 0x80, 0x67], &segment);

    let mut out = header;
    out.extend_from_slice(&segment);
    out
}

/// A chunk of an interleaved file.
fn riff_chunk(kind: &str, body: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(kind.as_bytes());
    out.extend_from_slice(&(body.len() as u32).to_be_bytes());
    out.extend_from_slice(body);
    out
}

/// An interleaved audio video file carrying one picture track.
fn build_avi() -> Vec<u8> {
    let mut avih = Vec::new();
    avih.extend_from_slice(&40_000u32.to_be_bytes());
    avih.extend_from_slice(&1000u32.to_be_bytes());
    avih.extend_from_slice(&0u32.to_be_bytes());
    avih.extend_from_slice(&0u32.to_be_bytes());
    avih.extend_from_slice(&100u32.to_be_bytes());
    avih.extend_from_slice(&0u32.to_be_bytes());
    avih.extend_from_slice(&2u32.to_be_bytes());
    avih.extend_from_slice(&0u32.to_be_bytes());
    avih.extend_from_slice(&320u32.to_be_bytes());
    avih.extend_from_slice(&240u32.to_be_bytes());
    avih.extend_from_slice(&[0u8; 16]);

    let mut strh = Vec::new();
    strh.extend_from_slice(b"vids");
    strh.extend_from_slice(b"MJPG");
    strh.extend_from_slice(&0u32.to_be_bytes());
    strh.extend_from_slice(&0u16.to_be_bytes());
    strh.extend_from_slice(&0u16.to_be_bytes());
    strh.extend_from_slice(&0u32.to_be_bytes());
    strh.extend_from_slice(&1u32.to_be_bytes());
    strh.extend_from_slice(&25u32.to_be_bytes());
    strh.extend_from_slice(&0u32.to_be_bytes());
    strh.extend_from_slice(&100u32.to_be_bytes());
    strh.extend_from_slice(&[0u8; 24]);

    let mut strf = Vec::new();
    strf.extend_from_slice(&40u32.to_be_bytes());
    strf.extend_from_slice(&320i32.to_be_bytes());
    strf.extend_from_slice(&240i32.to_be_bytes());
    strf.extend_from_slice(&1u16.to_be_bytes());
    strf.extend_from_slice(&24u16.to_be_bytes());
    strf.extend_from_slice(b"MJPG");
    strf.extend_from_slice(&[0u8; 16]);

    let mut strl = riff_chunk("strh", &strh);
    strl.extend_from_slice(&riff_chunk("strf", &strf));
    let strl = riff_chunk("LIST", &{
        let mut body = b"strl".to_vec();
        body.extend_from_slice(&strl);
        body
    });
    let mut hdrl = b"hdrl".to_vec();
    hdrl.extend_from_slice(&riff_chunk("avih", &avih));
    hdrl.extend_from_slice(&strl);
    let hdrl = riff_chunk("LIST", &hdrl);

    let mut body = b"AVI ".to_vec();
    body.extend_from_slice(&hdrl);
    let mut out = b"RIFF".to_vec();
    out.extend_from_slice(&(body.len() as u32).to_be_bytes());
    out.extend_from_slice(&body);
    out
}

/// A second generation sequence header stating a picture size.
fn mpeg2_sequence_header(width: u16, height: u16) -> Vec<u8> {
    let mut out = vec![0x00, 0x00, 0x01, 0xB3];
    out.push((width >> 4) as u8);
    out.push((((width & 0x0F) << 4) | (height >> 8)) as u8);
    out.push((height >> 4) as u8);
    out.push((((height & 0x0F) << 4) | 0x01) as u8);
    out.push(0x30);
    out.push(0x00);
    out.push(0x04);
    out.push(0x00);
    out.push(0x01);
    out.push(0x00);
    out
}

/// A pack header of the second generation.
fn program_pack() -> Vec<u8> {
    let mut out = vec![0x00, 0x00, 0x01, 0xBA];
    out.extend_from_slice(&[0x44, 0x00, 0x04, 0x00, 0x04, 0x01, 0x00, 0x00, 0x03, 0xF8]);
    out
}

/// A picture packet of a program stream.
fn program_video_packet(payload: &[u8]) -> Vec<u8> {
    let mut out = vec![0x00, 0x00, 0x01, 0xE0];
    out.extend_from_slice(&((payload.len() + 3) as u16).to_be_bytes());
    out.extend_from_slice(&[0x80, 0x00, 0x00]);
    out.extend_from_slice(payload);
    out
}

/// A program stream carrying one picture header.
fn build_program_stream() -> Vec<u8> {
    let mut out = program_pack();
    let mut payload = mpeg2_sequence_header(720, 576);
    payload.extend_from_slice(&[0x00, 0x00, 0x01, 0x00]);
    payload.extend_from_slice(&[0x08, 0x00, 0x00, 0x00, 0xC0]);
    out.extend_from_slice(&program_video_packet(&payload));
    out
}

/// A transport stream of one packet.
fn build_transport_stream() -> Vec<u8> {
    let mut out = vec![0x47; 376];
    out[1] = 0x01;
    out[189] = 0x47;
    out[190] = 0x01;
    out
}

/// One transport packet with the given payload.
fn ts_packet(pid: u16, payload_start: bool, payload: &[u8]) -> Vec<u8> {
    let mut packet = vec![0xFFu8; 188];
    packet[0] = 0x47;
    packet[1] = ((pid >> 8) & 0x1F) as u8 | if payload_start { 0x40 } else { 0 };
    packet[2] = (pid & 0xFF) as u8;
    packet[3] = 0x10;
    let count = payload.len().min(184);
    packet[4..4 + count].copy_from_slice(&payload[..count]);
    packet
}

/// A broadcast transport file: every packet carries a four byte timestamp
/// ahead of the hundred eighty-eight byte transport packet.
fn build_m2ts() -> Vec<u8> {
    // A program association table naming program one on packet 0x0100.
    let mut program = vec![0x00u8];
    program.extend_from_slice(&[0x00, 0xB0, 0x0D, 0x00, 0x01, 0xC1, 0x00, 0x00]);
    program.extend_from_slice(&[0x00, 0x01, 0xE1, 0x00, 0, 0, 0, 0]);
    // A program map table naming one second generation picture stream on
    // packet 0x0101.
    let mut map = vec![0x00u8];
    map.extend_from_slice(&[0x02, 0xB0, 0x12, 0x00, 0x01, 0xC1, 0x00, 0x00]);
    map.extend_from_slice(&[0xE1, 0x01, 0xF0, 0x00]);
    map.extend_from_slice(&[0x02, 0xE1, 0x01, 0xF0, 0x00]);
    map.extend_from_slice(&[0, 0, 0, 0]);
    // A packet start header followed by a sequence header for 720 by 576.
    let mut picture = vec![0x00u8, 0x00, 0x01, 0xE0, 0x00, 0x00, 0x80, 0x80, 0x05];
    picture.extend_from_slice(&mpeg2_sequence_header(720, 576));

    let mut out = Vec::new();
    for (index, (pid, payload)) in [(0u16, program), (0x0100, map), (0x0101, picture)]
        .into_iter()
        .enumerate()
    {
        out.extend_from_slice(&(index as u32).to_be_bytes());
        out.extend_from_slice(&ts_packet(pid, true, &payload));
    }
    out
}

/// A Flash file carrying one picture tag and one sound tag.
fn build_flv() -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"FLV\x01\x05");
    out.extend_from_slice(&9u32.to_be_bytes());
    out.extend_from_slice(&0u32.to_be_bytes());
    let video = vec![0x17, 0x01, 0x00, 0x02, 0x00, 0x02, 0x00];
    out.push(9);
    out.extend_from_slice(&(video.len() as u32).to_be_bytes()[1..]);
    out.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0]);
    out.extend_from_slice(&video);
    let audio = vec![0xAF, 0x00, 0x12, 0x10];
    out.extend_from_slice(&0u32.to_be_bytes());
    out.push(8);
    out.extend_from_slice(&(audio.len() as u32).to_be_bytes()[1..]);
    out.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0]);
    out.extend_from_slice(&audio);
    out
}

/// An Ogg page holding one identification packet.
fn ogg_page(payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"OggS");
    out.push(0);
    out.push(2);
    out.extend_from_slice(&[0u8; 8]);
    out.extend_from_slice(&[0u8; 4]);
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.push(1);
    out.push(payload.len() as u8);
    out.extend_from_slice(payload);
    out
}

/// An Ogg file carrying a Vorbis identification header at forty-eight
/// kilohertz in two channels.
fn build_ogg() -> Vec<u8> {
    let mut payload = Vec::new();
    payload.push(0x01);
    payload.extend_from_slice(b"vorbis");
    payload.extend_from_slice(&0u32.to_le_bytes());
    payload.push(2);
    payload.extend_from_slice(&48_000u32.to_le_bytes());
    payload.extend_from_slice(&[0u8; 8]);
    payload.extend_from_slice(&0x01B8u32.to_le_bytes());
    payload.push(1);
    payload.push(0xB8);
    payload.push(1);
    payload.extend_from_slice(&[0u8; 13]);
    ogg_page(&payload)
}

/// An Ogg file carrying an Opus identification header at forty-eight
/// kilohertz in two channels.
fn build_ogg_opus() -> Vec<u8> {
    let mut payload = Vec::new();
    payload.extend_from_slice(b"OpusHead");
    payload.push(1);
    payload.push(2);
    payload.extend_from_slice(&312u16.to_le_bytes());
    payload.extend_from_slice(&48_000u32.to_le_bytes());
    payload.extend_from_slice(&0u16.to_le_bytes());
    payload.push(0);
    ogg_page(&payload)
}

/// A sound file carrying one chunk of pulse code modulation samples.
fn build_wave() -> Vec<u8> {
    let samples = 800u16;
    let bytes = (samples * 2) as u32;
    let mut out = Vec::new();
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(bytes + 36).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&8000u32.to_le_bytes());
    out.extend_from_slice(&16000u32.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&bytes.to_le_bytes());
    for index in 0..samples {
        out.extend_from_slice(&((index as i16) * 16).to_le_bytes());
    }
    out
}

/// A sound file carrying a stream information block at forty-four thousand
/// one hundred hertz in two channels with eight thousand samples.
fn build_flac() -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"fLaC");
    out.push(0x80);
    out.extend_from_slice(&[0x00, 0x00, 34]);
    // The minimum and maximum block sizes, then three zero bytes for the
    // minimum and maximum frame sizes.
    out.extend_from_slice(&4096u16.to_be_bytes());
    out.extend_from_slice(&4096u16.to_be_bytes());
    out.extend_from_slice(&[0u8; 6]);
    // The sample rate, the channels and the depth share the next eight
    // bytes with the total sample count.
    out.push(0x0A);
    out.push(0xC4);
    // 44100 = 0xAC44: the low nibble is 4, then two channels (1), then the
    // top bit of the depth (15) is zero.
    out.push(0x42);
    // The low four bits of the depth are fifteen and the high four bits of
    // the total count are zero.
    out.push(0xF0);
    out.extend_from_slice(&8000u32.to_be_bytes());
    // The stream information block closes with a sixteen byte signature.
    out.extend_from_slice(&[0u8; 16]);
    out
}

/// A layer three sound stream of four frames at one hundred twenty-eight
/// kilobits per second, forty-four thousand one hundred hertz in two
/// channels.
fn build_mp3() -> Vec<u8> {
    let mut out = Vec::new();
    for index in 0..4 {
        out.extend_from_slice(&[0xFF, 0xFB, 0x90, 0x00]);
        out.extend_from_slice(&[0u8; 413]);
        let last = out.len() - 414;
        out[last] = index as u8;
    }
    out
}

/// An ADTS sound stream at forty-eight kilohertz in two channels.
fn build_aac() -> Vec<u8> {
    let mut out = Vec::new();
    // Sixteen bytes in one raw data block: the seven byte header and nine
    // bytes of payload, so the frame length field states sixteen.
    let frame = 16u16;
    out.extend_from_slice(&[0xFF, 0xF1]);
    out.push(0x4C);
    out.push(0x80 | ((frame >> 11) as u8 & 0x03));
    out.push(((frame >> 3) & 0xFF) as u8);
    out.push(((frame & 0x07) << 5) as u8 | 0x1F);
    out.push(0xFC);
    out.extend_from_slice(&[0u8; 9]);
    out
}

/// A Windows media header object carrying file properties and one WMV3
/// picture stream and one WMA sound stream.
fn build_asf() -> Vec<u8> {
    const HEADER: [u8; 16] = [
        0x30, 0x26, 0xB2, 0x75, 0x8E, 0x66, 0xCF, 0x11, 0xA6, 0xD9, 0x00, 0xAA, 0x00, 0x62, 0xCE,
        0x6C,
    ];
    const FILE_PROPERTIES: [u8; 16] = [
        0x8C, 0xAB, 0xDC, 0xA1, 0x5B, 0x03, 0x11, 0xCF, 0xA6, 0xB9, 0x00, 0xAA, 0x00, 0x62, 0xCE,
        0x6C,
    ];
    const STREAM_PROPERTIES: [u8; 16] = [
        0x91, 0x07, 0xDC, 0xB7, 0xB7, 0xA9, 0xCF, 0x11, 0x8E, 0xE6, 0x00, 0xC0, 0x0C, 0x20, 0x53,
        0x65,
    ];
    const NO_ERROR_CORRECTION: [u8; 16] = [
        0x00, 0x57, 0xFB, 0x20, 0x55, 0x5B, 0xCF, 0x11, 0xA8, 0xFD, 0x00, 0x80, 0x5F, 0x5C, 0x44,
        0x2B,
    ];
    const MEDIA_VIDEO: [u8; 16] = [
        0xC0, 0xEF, 0x19, 0xBC, 0x4D, 0x5B, 0xCF, 0x11, 0xA8, 0xFD, 0x00, 0x80, 0x5F, 0x5C, 0x44,
        0x2B,
    ];
    const MEDIA_AUDIO: [u8; 16] = [
        0x40, 0x9E, 0x69, 0xF8, 0x4D, 0x5B, 0xCF, 0x11, 0xA8, 0xFD, 0x00, 0x80, 0x5F, 0x5C, 0x44,
        0x2B,
    ];

    let mut properties = Vec::new();
    properties.extend_from_slice(&[0u8; 16]);
    // File size, creation date, data packet count.
    properties.extend_from_slice(&0u64.to_le_bytes());
    properties.extend_from_slice(&0u64.to_le_bytes());
    properties.extend_from_slice(&0u64.to_le_bytes());
    // Ten seconds of playback, then the send duration and the preroll.
    properties.extend_from_slice(&100_000_000u64.to_le_bytes());
    properties.extend_from_slice(&100_000_000u64.to_le_bytes());
    properties.extend_from_slice(&0u64.to_le_bytes());
    properties.extend_from_slice(&2u32.to_le_bytes());
    properties.extend_from_slice(&0u32.to_le_bytes());
    properties.extend_from_slice(&0u32.to_le_bytes());
    properties.extend_from_slice(&0u32.to_le_bytes());
    let mut file_object = Vec::new();
    file_object.extend_from_slice(&FILE_PROPERTIES);
    file_object.extend_from_slice(&(24u64 + properties.len() as u64).to_le_bytes());
    file_object.extend_from_slice(&properties);

    let mut video_type = Vec::new();
    video_type.extend_from_slice(&640u32.to_le_bytes());
    video_type.extend_from_slice(&480u32.to_le_bytes());
    video_type.push(0);
    video_type.extend_from_slice(&40u16.to_le_bytes());
    // A forty byte bitmap information header naming WMV3.
    video_type.extend_from_slice(&40u32.to_le_bytes());
    video_type.extend_from_slice(&640i32.to_le_bytes());
    video_type.extend_from_slice(&480i32.to_le_bytes());
    video_type.extend_from_slice(&1u16.to_le_bytes());
    video_type.extend_from_slice(&24u16.to_le_bytes());
    video_type.extend_from_slice(b"WMV3");
    video_type.extend_from_slice(&[0u8; 16]);
    let mut video_stream = Vec::new();
    video_stream.extend_from_slice(&STREAM_PROPERTIES);
    video_stream.extend_from_slice(&(24u64).to_le_bytes());
    let video_size_placeholder = video_stream.len() - 8;
    video_stream.extend_from_slice(&MEDIA_VIDEO);
    video_stream.extend_from_slice(&NO_ERROR_CORRECTION);
    video_stream.extend_from_slice(&0u64.to_le_bytes());
    video_stream.extend_from_slice(&(video_type.len() as u32).to_le_bytes());
    video_stream.extend_from_slice(&0u32.to_le_bytes());
    video_stream.extend_from_slice(&1u16.to_le_bytes());
    video_stream.extend_from_slice(&0u32.to_le_bytes());
    video_stream.extend_from_slice(&video_type);
    let total = video_stream.len() as u64;
    video_stream[video_size_placeholder..video_size_placeholder + 8]
        .copy_from_slice(&total.to_le_bytes());

    let mut audio_type = Vec::new();
    audio_type.extend_from_slice(&0x0161u16.to_le_bytes());
    audio_type.extend_from_slice(&2u16.to_le_bytes());
    audio_type.extend_from_slice(&48_000u32.to_le_bytes());
    audio_type.extend_from_slice(&16_000u32.to_le_bytes());
    audio_type.extend_from_slice(&1u16.to_le_bytes());
    audio_type.extend_from_slice(&16u16.to_le_bytes());
    audio_type.extend_from_slice(&0u16.to_le_bytes());
    let mut audio_stream = Vec::new();
    audio_stream.extend_from_slice(&STREAM_PROPERTIES);
    audio_stream.extend_from_slice(&(24u64).to_le_bytes());
    let audio_size_placeholder = audio_stream.len() - 8;
    audio_stream.extend_from_slice(&MEDIA_AUDIO);
    audio_stream.extend_from_slice(&NO_ERROR_CORRECTION);
    audio_stream.extend_from_slice(&0u64.to_le_bytes());
    audio_stream.extend_from_slice(&(audio_type.len() as u32).to_le_bytes());
    audio_stream.extend_from_slice(&0u32.to_le_bytes());
    audio_stream.extend_from_slice(&2u16.to_le_bytes());
    audio_stream.extend_from_slice(&0u32.to_le_bytes());
    audio_stream.extend_from_slice(&audio_type);
    let total = audio_stream.len() as u64;
    audio_stream[audio_size_placeholder..audio_size_placeholder + 8]
        .copy_from_slice(&total.to_le_bytes());

    let children = file_object.len() + video_stream.len() + audio_stream.len();
    let mut out = Vec::new();
    out.extend_from_slice(&HEADER);
    out.extend_from_slice(&((30 + children) as u64).to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&[1, 2]);
    out.extend_from_slice(&file_object);
    out.extend_from_slice(&video_stream);
    out.extend_from_slice(&audio_stream);
    out
}

/// A fourth generation picture stream carrying a sequence header.
fn build_h264() -> Vec<u8> {
    let mut out = vec![0x00, 0x00, 0x00, 0x01, 0x67, 0x42, 0x00, 0x1E];
    out.extend_from_slice(&[0xDA, 0x01, 0x40, 0x16, 0xE8, 0x40, 0x00, 0x00, 0x03, 0x00, 0x40, 0x00]);
    out.extend_from_slice(&[0x00, 0x00, 0x03, 0x00, 0x40, 0x00, 0x00, 0x03, 0x00, 0x40]);
    out.extend_from_slice(&[0x00, 0x00, 0x00, 0x01, 0x68, 0xCE, 0x3C, 0x80]);
    out
}

/// A tape stream of whole frames, each a run of picture, sound and subcode
/// blocks.
fn build_dv(frames: u64) -> Vec<u8> {
    let mut out = Vec::new();
    let picture = vec![0x96; 80];
    let sound = vec![0x76; 80];
    for _ in 0..frames {
        for _ in 0..10 {
            for _ in 0..108 {
                out.extend_from_slice(&picture);
            }
            for _ in 0..16 {
                out.extend_from_slice(&sound);
            }
            out.extend_from_slice(&[0x3F; 80]);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// The library
// ---------------------------------------------------------------------------

#[test]
fn the_survey_recognises_every_container_in_the_union() {
    let dir = Scratch::new("union");
    let cases: Vec<(&str, &str, Vec<u8>)> = vec![
        ("clip.mp4", "iso-base-media", build_iso(b"isom")),
        ("clip-pro.mp4", "iso-base-media", build_iso(b"mp42")),
        ("clip.mov", "quicktime", build_iso(b"qt  ")),
        ("clip.mkv", "matroska", build_matroska()),
        ("clip.webm", "matroska", build_webm()),
        ("clip.avi", "avi", build_avi()),
        ("clip.wmv", "asf", build_asf()),
        ("clip.mpg", "program-stream", build_program_stream()),
        ("clip.ts", "transport-stream", build_transport_stream()),
        ("clip.m2ts", "transport-stream", build_m2ts()),
        ("clip.flv", "flv", build_flv()),
        ("clip.ogg", "ogg", build_ogg()),
        ("clip.opus.ogg", "ogg", build_ogg_opus()),
        ("clip.wav", "riff-wave", build_wave()),
        ("clip.flac", "flac", build_flac()),
        ("clip.mp3", "elementary", build_mp3()),
        ("clip.aac", "elementary", build_aac()),
        ("clip.m4a", "iso-base-media", build_iso_sound(b"M4A ", b"alac")),
        ("clip.h264", "elementary", build_h264()),
    ];
    for (name, container, bytes) in cases {
        let path = dir.write(name, &bytes);
        let info = file_intake::probe(&path).unwrap();
        assert_eq!(info.container.name(), container, "{name}");
        assert_eq!(info.size_bytes, bytes.len() as u64, "{name}");
    }
}

#[test]
fn the_survey_names_the_coding_of_every_track_it_finds() {
    let dir = Scratch::new("codecs");
    let picture = dir.write("picture.mp4", &build_iso(b"isom"));
    let info = file_intake::probe(&picture).unwrap();
    let video = info.video.expect("a picture track");
    assert_eq!(video.codec.name(), "h264");
    assert_eq!((video.width, video.height), (640, 480));

    let sound = dir.write("sound.wav", &build_wave());
    let info = file_intake::probe(&sound).unwrap();
    let audio = info.audio.expect("a sound track");
    assert_eq!(audio.codec.name(), "pcm");
    assert_eq!(audio.sample_rate, Some(8000));
    assert_eq!(audio.channels, Some(1));

    let stream = dir.write("stream.mp3", &build_mp3());
    let info = file_intake::probe(&stream).unwrap();
    let audio = info.audio.expect("a sound track");
    assert_eq!(audio.codec.name(), "mp3");
    assert_eq!(audio.sample_rate, Some(44_100));
    assert_eq!(audio.channels, Some(2));

    let flac = dir.write("sound.flac", &build_flac());
    let info = file_intake::probe(&flac).unwrap();
    let audio = info.audio.expect("a sound track");
    assert_eq!(audio.codec.name(), "flac");
    assert_eq!(audio.sample_rate, Some(44_100));
    assert_eq!(audio.channels, Some(2));
    assert_eq!(info.duration_ms, Some(181));

    let aac = dir.write("sound.aac", &build_aac());
    let info = file_intake::probe(&aac).unwrap();
    let audio = info.audio.expect("a sound track");
    assert_eq!(audio.codec.name(), "aac");
    assert_eq!(audio.sample_rate, Some(48_000));
    assert_eq!(audio.channels, Some(2));

    let ogg = dir.write("sound.ogg", &build_ogg());
    let info = file_intake::probe(&ogg).unwrap();
    let audio = info.audio.expect("a sound track");
    assert_eq!(audio.codec.name(), "vorbis");
    assert_eq!(audio.sample_rate, Some(48_000));
    assert_eq!(audio.channels, Some(2));

    let opus = dir.write("sound.opus.ogg", &build_ogg_opus());
    let info = file_intake::probe(&opus).unwrap();
    let audio = info.audio.expect("a sound track");
    assert_eq!(audio.codec.name(), "opus");
    assert_eq!(audio.sample_rate, Some(48_000));
    assert_eq!(audio.channels, Some(2));

    let alac = dir.write("sound.m4a", &build_iso_sound(b"M4A ", b"alac"));
    let info = file_intake::probe(&alac).unwrap();
    let audio = info.audio.expect("a sound track");
    assert_eq!(audio.codec.name(), "alac");
    assert_eq!(audio.sample_rate, Some(44_100));
    assert_eq!(audio.channels, Some(2));

    let webm = dir.write("clip.webm", &build_webm());
    let info = file_intake::probe(&webm).unwrap();
    let video = info.video.expect("a picture track");
    assert_eq!(video.codec.name(), "vp9");
    assert_eq!((video.width, video.height), (1920, 1080));
    let audio = info.audio.expect("a sound track");
    assert_eq!(audio.codec.name(), "opus");

    let wmv = dir.write("clip.wmv", &build_asf());
    let info = file_intake::probe(&wmv).unwrap();
    assert_eq!(info.duration_ms, Some(10_000));
    let video = info.video.expect("a picture track");
    assert_eq!(video.codec.name(), "wmv");
    assert_eq!((video.width, video.height), (640, 480));
    let audio = info.audio.expect("a sound track");
    assert_eq!(audio.codec.name(), "wma");
    assert_eq!(audio.sample_rate, Some(48_000));
    assert_eq!(audio.channels, Some(2));

    let m2ts = dir.write("clip.m2ts", &build_m2ts());
    let info = file_intake::probe(&m2ts).unwrap();
    let video = info.video.expect("a picture track");
    assert_eq!(video.codec.name(), "mpeg-2");
    assert_eq!((video.width, video.height), (720, 576));
}

#[test]
fn the_survey_lists_a_folder_and_keeps_a_fingerprint_stable() {
    let dir = Scratch::new("scan");
    let one = dir.write("one.mkv", &build_matroska());
    let two = dir.write("two.mp4", &build_iso(b"isom"));
    dir.write("notes.txt", b"not media");

    let intake = file_intake::scan(dir.path(), &file_intake::ScanOptions::default()).unwrap();
    assert_eq!(intake.entries.len(), 2, "{intake:?}");
    assert!(intake
        .entries
        .iter()
        .all(|entry| entry.state == file_intake::EntryState::Ready));

    let first = file_intake::fingerprint(&one).unwrap();
    assert_eq!(first, file_intake::fingerprint(&one).unwrap());
    assert_ne!(first, file_intake::fingerprint(&two).unwrap());

    let report = file_intake::report(&intake);
    assert_eq!(report["files"], 2);
    assert_eq!(report["ready"], 2);
    let containers: Vec<&str> = report["entries"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry["container"].as_str().unwrap())
        .collect();
    assert!(containers.contains(&"matroska"), "{report}");
    assert!(containers.contains(&"iso-base-media"), "{report}");
}

#[test]
fn the_legacy_survey_reads_its_own_headers_and_demuxes_the_packets() {
    let dir = Scratch::new("legacy");
    let tape = dir.write("tape.dv", &build_dv(2));

    let survey = legacy_intake::probe(&tape).unwrap();
    assert_eq!(survey.family.name(), "dv");
    assert_eq!(survey.size_bytes, 200_000);
    assert_eq!(survey.frames, Some(2));

    let demux = legacy_intake::demux(&tape).unwrap();
    assert_eq!(demux.packets.len(), 2);
    assert!(demux
        .packets
        .iter()
        .all(|packet| packet.kind == legacy_intake::PacketKind::Video));
    assert_eq!(demux.packets[1].offset, 100_000);
    assert_eq!(demux.packets[1].timestamp_ms, Some(33));

    let report = legacy_intake::report(&survey);
    assert_eq!(report["family"], "dv");
    assert_eq!(report["frames"], 2);
}

#[test]
fn the_delivery_profile_is_chosen_from_the_source_and_plans_a_delivery() {
    let source = delivery_profiles::SourceProfile {
        width: 1920,
        height: 1080,
        pixel_aspect: Some((1, 1)),
        frame_rate: Some((25, 1)),
        duration: Some(120.0),
    };
    let plan = delivery_profiles::PlaybackProfile::LivingRoom1080p
        .select(&source, 2)
        .unwrap();
    assert_eq!(plan.profile.id(), "living-room-1080p");
    assert_eq!(plan.height, 1080);
    assert!(plan.width > plan.height);
    assert_eq!(plan.audio.codec, "aac");
    assert_eq!(plan.audio.channels, 2);

    let estimate = plan.estimate(120.0).unwrap();
    assert!(estimate.total_bytes > 0);
    assert_eq!(
        estimate.video_bytes + estimate.audio_bytes + estimate.overhead_bytes,
        estimate.total_bytes
    );

    // A source the pipeline cannot carry is refused rather than delivered
    // at the wrong size.
    let tiny = delivery_profiles::SourceProfile {
        width: 4,
        height: 4,
        pixel_aspect: Some((1, 1)),
        frame_rate: Some((25, 1)),
        duration: Some(10.0),
    };
    assert!(delivery_profiles::PlaybackProfile::ArchivalMaster
        .select(&tiny, 2)
        .is_err());
}

// ---------------------------------------------------------------------------
// The command line
// ---------------------------------------------------------------------------

#[test]
fn the_command_line_surveys_a_folder_and_probes_a_file() {
    let dir = Scratch::new("cli-survey");
    dir.write("one.mkv", &build_matroska());
    let two = dir.write("two.mp4", &build_iso(b"isom"));

    let survey = cli(
        dir.path(),
        &["--file-intake", "scan", dir.path().to_str().unwrap()],
    );
    assert_eq!(survey["action"], "scan", "{survey}");
    assert_eq!(survey["files"], 2, "{survey}");
    assert_eq!(survey["ready"], 2, "{survey}");

    let probe = cli(
        dir.path(),
        &["--file-intake", "probe", two.to_str().unwrap()],
    );
    assert_eq!(probe["container"], "iso-base-media", "{probe}");
    assert_eq!(probe["video"]["codec"], "h264", "{probe}");
    assert_eq!(probe["video"]["width"], 640, "{probe}");

    let fingerprint = cli(
        dir.path(),
        &["--file-intake", "fingerprint", two.to_str().unwrap()],
    );
    assert_eq!(
        fingerprint["fingerprint"],
        file_intake::fingerprint(&two).unwrap()
    );

    let report_path = dir.join("report.json");
    let report = cli(
        dir.path(),
        &[
            "--file-intake",
            "report",
            dir.path().to_str().unwrap(),
            "--output",
            report_path.to_str().unwrap(),
        ],
    );
    assert_eq!(report["files"], 2, "{report}");
    assert!(report_path.exists());
    let written: Value = serde_json::from_str(&fs::read_to_string(&report_path).unwrap()).unwrap();
    assert_eq!(written["files"], 2, "{written}");

    // The published survey flag still surveys a folder.
    let legacy_flag = cli(dir.path(), &["--intake", dir.path().to_str().unwrap()]);
    assert_eq!(legacy_flag["files"], 2, "{legacy_flag}");
}

#[test]
fn the_command_line_refuses_a_survey_that_names_no_folder() {
    let dir = Scratch::new("cli-refuse");
    let error = cli_error(dir.path(), &["--file-intake", "scan"]);
    assert!(error.contains("Give the file to survey"), "{error}");
}

#[test]
fn the_command_line_demuxes_a_legacy_archive_and_writes_the_stream() {
    let dir = Scratch::new("cli-demux");
    let tape = dir.write("tape.dv", &build_dv(2));
    let out = dir.join("stream.dv");

    let survey = cli(
        dir.path(),
        &["--legacy-intake", "survey", tape.to_str().unwrap()],
    );
    assert_eq!(survey["family"], "dv", "{survey}");
    assert_eq!(survey["frames"], 2, "{survey}");
    assert_eq!(survey["sources"].as_array().unwrap().len(), 1, "{survey}");

    let demux = cli(
        dir.path(),
        &[
            "--legacy-intake",
            "demux",
            tape.to_str().unwrap(),
            "--output",
            out.to_str().unwrap(),
        ],
    );
    assert_eq!(demux["family"], "dv", "{demux}");
    assert_eq!(demux["packets"], 2, "{demux}");
    assert_eq!(demux["bytes"], 200_000, "{demux}");
    assert_eq!(fs::metadata(&out).unwrap().len(), 200_000);

    let report_path = dir.join("legacy-report.json");
    let report = cli(
        dir.path(),
        &[
            "--legacy-intake",
            "report",
            tape.to_str().unwrap(),
            "--output",
            report_path.to_str().unwrap(),
        ],
    );
    assert_eq!(report["action"], "report", "{report}");
    assert_eq!(report["sources"], 1, "{report}");
    let written: Value = serde_json::from_str(&fs::read_to_string(&report_path).unwrap()).unwrap();
    assert_eq!(written["family"], "dv", "{written}");
    assert_eq!(written["frames"], 2, "{written}");
}

#[test]
fn the_command_line_delivers_a_file_through_a_profile() {
    let dir = Scratch::new("cli-deliver");
    let source = dir.join("source.m2v");
    fs::write(
        &source,
        mpeg2::generate_mpeg2_clip(&mpeg2::Mpeg2ClipSpec {
            width: 64,
            height: 32,
            aspect: mpeg2::VideoAspect::Ratio4x3,
            frame_count: 25,
            telecined: false,
            letterboxed: false,
            luma_level: 100,
        }),
    )
    .unwrap();
    let rendered = dir.join("source.mp4");
    let rendered_report = cli(
        dir.path(),
        &[
            "--render-queue",
            &json!({
                "action": "render",
                "source": source,
                "output": rendered,
                "workers": 2,
                "bitrate_kbps": 600,
                "height": 0,
            })
            .to_string(),
        ],
    );
    assert!(
        rendered_report["frames"].as_u64().unwrap_or(0) > 0,
        "{rendered_report}"
    );
    assert!(rendered.exists());

    let list = cli(dir.path(), &["--delivery-profiles", "list"]);
    let profiles = list["profiles"].as_array().expect("the profiles");
    assert_eq!(profiles.len(), delivery_profiles::PlaybackProfile::ALL.len());
    assert!(
        profiles
            .iter()
            .any(|profile| profile["id"] == "archival-master"),
        "{list}"
    );

    let plan = cli(
        dir.path(),
        &[
            "--delivery-profiles",
            "plan",
            rendered.to_str().unwrap(),
            "--profile",
            "archival-master",
        ],
    );
    assert_eq!(plan["profile"], "archival-master", "{plan}");
    assert_eq!(plan["plan"]["profile"], "archival-master", "{plan}");
    assert!(
        plan["plan"]["height"].as_u64().unwrap_or(0) > 0,
        "{plan}"
    );
    assert!(
        plan["plan"]["width"].as_u64().unwrap_or(0) > plan["plan"]["height"]
            .as_u64()
            .unwrap_or(0),
        "{plan}"
    );

    let estimate = cli(
        dir.path(),
        &[
            "--delivery-profiles",
            "estimate",
            rendered.to_str().unwrap(),
            "--profile",
            "archival-master",
        ],
    );
    assert!(
        estimate["estimate"]["total_bytes"].as_u64().unwrap_or(0) > 0,
        "{estimate}"
    );

    let delivered = dir.join("delivered.mp4");
    let delivery = cli(
        dir.path(),
        &[
            "--delivery-profiles",
            "deliver",
            rendered.to_str().unwrap(),
            "--profile",
            "archival-master",
            "--output",
            delivered.to_str().unwrap(),
        ],
    );
    assert_eq!(delivery["profile"], "archival-master", "{delivery}");
    assert!(delivered.exists(), "{delivery}");
    assert!(fs::metadata(&delivered).unwrap().len() > 0);
    assert!(
        delivery["delivery"]["pictures"].as_u64().unwrap_or(0) > 0,
        "{delivery}"
    );
    assert_eq!(delivery["delivery"]["metadata_clean"], true, "{delivery}");
    // The delivered bytes are a real base media file the survey reads back.
    let probed = file_intake::probe(&delivered).unwrap();
    assert_eq!(probed.container.name(), "iso-base-media");
    let picture = probed.video.expect("a delivered picture track");
    assert_eq!(picture.codec.name(), "h264");
    assert_eq!(
        (u64::from(picture.width), u64::from(picture.height)),
        (
            delivery["delivery"]["width"].as_u64().unwrap(),
            delivery["delivery"]["height"].as_u64().unwrap(),
        )
    );

    let space = cli(
        dir.path(),
        &[
            "--delivery-profiles",
            "space_check",
            rendered.to_str().unwrap(),
            "--profile",
            "archival-master",
            "--output",
            delivered.to_str().unwrap(),
        ],
    );
    assert_eq!(space["space"]["fits"], true, "{space}");
    assert_eq!(space["space"]["shortfall_bytes"], 0, "{space}");

    // The settings store carries the profile the plain command line uses.
    let pair = format!(
        "delivery_profiles={}",
        json!({"profile": "portable"}).to_string()
    );
    let saved = cli(dir.path(), &["--settings-set", &pair]);
    assert_eq!(saved["key"], "delivery_profiles", "{saved}");
    let read_back = cli(dir.path(), &["--settings-get", "delivery_profiles"]);
    assert_eq!(read_back["key"], "delivery_profiles", "{read_back}");
    let planned = cli(
        dir.path(),
        &["--delivery-profiles", "plan", rendered.to_str().unwrap()],
    );
    assert_eq!(planned["profile"], "portable", "{planned}");
}

// ---------------------------------------------------------------------------
// The served bridge
// ---------------------------------------------------------------------------

/// A served bridge, killed when the test ends.
struct Bridge(Child);

impl Drop for Bridge {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// Write the settings the bridge reads, with the connections turned on so
/// the server starts.
fn write_settings(dir: &Path) {
    let mut settings = [""; 11];
    settings[9] = "true";
    fs::write(dir.join("settings"), settings.join("\n")).unwrap();
}

/// Start the bridge on a free port and wait for it to announce itself.
fn serve(dir: &Path) -> (Bridge, u16) {
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut server = Bridge(
        process(dir)
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let mut line = String::new();
    BufReader::new(server.0.stdout.take().unwrap())
        .read_line(&mut line)
        .unwrap();
    assert!(line.contains("/mcp"), "{line}");
    (server, port)
}

/// Call one operation over the served bridge and return the full RPC result.
fn call_raw(dir: &Path, port: u16, name: &str, input: Value) -> Value {
    let key = fs::read_to_string(dir.join("harness-v2.key")).unwrap();
    let body = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": name, "arguments": {"input": input.to_string()}},
    })
    .to_string();
    let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
    write!(
        stream,
        "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\n\r\n{body}",
        key.trim(),
        body.len()
    )
    .unwrap();
    let mut response = String::new();
    stream.read_to_string(&mut response).unwrap();
    let reply: Value = serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap();
    reply["result"].clone()
}

/// Call one operation over the served bridge.
fn call(dir: &Path, port: u16, name: &str, input: Value) -> Value {
    let result = call_raw(dir, port, name, input);
    assert_eq!(result["isError"], false, "{result}");
    result["structuredContent"].clone()
}

#[test]
fn the_served_bridge_runs_the_three_operations() {
    let dir = Scratch::new("bridge");
    write_settings(dir.path());
    dir.write("one.mkv", &build_matroska());
    let two = dir.write("two.mp4", &build_iso(b"isom"));
    let tape = dir.write("tape.dv", &build_dv(1));

    let (server, port) = serve(dir.path());

    let survey = call(
        dir.path(),
        port,
        "file_intake",
        json!({"action": "scan", "source": [dir.path().to_str().unwrap()]}),
    );
    assert_eq!(survey["files"], 3, "{survey}");
    assert_eq!(survey["ready"], 3, "{survey}");

    let probe = call(
        dir.path(),
        port,
        "file_intake",
        json!({"action": "probe", "source": [two.to_str().unwrap()]}),
    );
    assert_eq!(probe["container"], "iso-base-media", "{probe}");

    let legacy = call(
        dir.path(),
        port,
        "legacy_intake",
        json!({"action": "survey", "source": [tape.to_str().unwrap()]}),
    );
    assert_eq!(legacy["family"], "dv", "{legacy}");

    let profiles = call(dir.path(), port, "delivery_profiles", json!({"action": "list"}));
    assert!(
        profiles["profiles"]
            .as_array()
            .expect("the profiles")
            .iter()
            .any(|profile| profile["id"] == "archival-master"),
        "{profiles}"
    );

    drop(server);
}

// ---------------------------------------------------------------------------
// The registry and the design widget
// ---------------------------------------------------------------------------

#[test]
fn the_registry_and_the_design_widget_carry_the_three_operations() {
    let registry = disc_library::settings_registry::OPERATIONS;
    for kind in ["file_intake", "legacy_intake", "delivery_profiles"] {
        assert!(
            registry.iter().any(|entry| entry.0 == kind),
            "the registry carries {kind}"
        );
    }

    let widget: Value = serde_json::from_str(
        &fs::read_to_string(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("design/widgets/widget.disc-library.operations.dzv3"),
        )
        .unwrap(),
    )
    .unwrap();
    let controls = widget["controls"].as_object().expect("the controls");
    for (kind, actions) in [
        (
            "file_intake",
            vec!["probe", "scan", "fingerprint", "report"],
        ),
        ("legacy_intake", vec!["survey", "demux", "report"]),
        (
            "delivery_profiles",
            vec!["list", "plan", "estimate", "space_check", "deliver"],
        ),
    ] {
        let control = controls
            .get(kind)
            .unwrap_or_else(|| panic!("the widget carries {kind}"));
        let listed: Vec<&str> = control["actions"]
            .as_array()
            .expect("the actions")
            .iter()
            .map(|action| action.as_str().unwrap())
            .collect();
        assert_eq!(listed, actions, "{kind}");
    }
}

/// Build a real Matroska `.mkv` using an 8-byte EBML VINT (`first == 0x01`) for
/// the Segment size — the standard encoding emitted by libebml/Matroska muxers.
fn build_matroska_vint8(unknown_segment_size: bool) -> Vec<u8> {
    let mut ebml_body = ebml_uint(&[0x42, 0x86], 1);
    ebml_body.extend_from_slice(&ebml_uint(&[0x42, 0xF7], 1));
    ebml_body.extend_from_slice(&ebml_uint(&[0x42, 0xF2], 4));
    ebml_body.extend_from_slice(&ebml_uint(&[0x42, 0xF3], 8));
    ebml_body.extend_from_slice(&ebml_element(&[0x42, 0x82], b"matroska"));
    let ebml_hdr = ebml_element(&[0x1A, 0x45, 0xDF, 0xA3], &ebml_body);

    let mut info_body = ebml_uint(&[0x2A, 0xD7, 0xB1], 1_000_000);
    info_body.extend_from_slice(&ebml_element(&[0x4D, 0x80], b""));
    info_body.extend_from_slice(&ebml_element(&[0x57, 0x41], b""));
    info_body.extend_from_slice(&ebml_float(&[0x44, 0x89], 10_000.0));
    let info_elem = ebml_element(&[0x15, 0x49, 0xA9, 0x66], &info_body);

    let mut video_box = ebml_uint(&[0xB0], 1280);
    video_box.extend_from_slice(&ebml_uint(&[0xBA], 720));
    video_box.extend_from_slice(&ebml_uint(&[0x9A], 2));
    let mut video_track = ebml_uint(&[0xD7], 1);
    video_track.extend_from_slice(&ebml_uint(&[0x73, 0xC5], 1));
    video_track.extend_from_slice(&ebml_uint(&[0x83], 1));
    video_track.extend_from_slice(&ebml_uint(&[0x23, 0xE3, 0x83], 40_000_000));
    video_track.extend_from_slice(&ebml_element(&[0x86], b"V_MPEG4/ISO/AVC"));
    video_track.extend_from_slice(&ebml_element(&[0xE0], &video_box));

    let mut sound_box = ebml_uint(&[0x9F], 2);
    sound_box.extend_from_slice(&ebml_float(&[0xB5], 48_000.0));
    let mut audio_track = ebml_uint(&[0xD7], 2);
    audio_track.extend_from_slice(&ebml_uint(&[0x73, 0xC5], 2));
    audio_track.extend_from_slice(&ebml_uint(&[0x83], 2));
    audio_track.extend_from_slice(&ebml_element(&[0x86], b"A_AAC"));
    audio_track.extend_from_slice(&ebml_element(&[0xE1], &sound_box));

    let mut tracks_body = ebml_element(&[0xAE], &video_track);
    tracks_body.extend_from_slice(&ebml_element(&[0xAE], &audio_track));
    let tracks_elem = ebml_element(&[0x16, 0x54, 0xAE, 0x6B], &tracks_body);

    let mut segment_payload = Vec::new();
    segment_payload.extend_from_slice(&info_elem);
    segment_payload.extend_from_slice(&tracks_elem);

    let mut out = ebml_hdr;
    out.extend_from_slice(&[0x18, 0x53, 0x80, 0x67]);
    if unknown_segment_size {
        out.extend_from_slice(&[0x01, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]);
    } else {
        let mut size_bytes = (segment_payload.len() as u64).to_be_bytes();
        size_bytes[0] = 0x01;
        out.extend_from_slice(&size_bytes);
    }
    out.extend_from_slice(&segment_payload);
    out
}

#[test]
fn eight_byte_ebml_vint_matroska_succeeds_across_intake_report_and_delivery_profiles() {
    let dir = Scratch::new("mkv-vint8-e2e");
    let media_dir = dir.join("media");
    fs::create_dir_all(&media_dir).unwrap();
    let finite_mkv = media_dir.join("clip-vint8.mkv");
    let unknown_mkv = media_dir.join("stream-vint8.mkv");
    fs::write(&finite_mkv, build_matroska_vint8(false)).unwrap();
    fs::write(&unknown_mkv, build_matroska_vint8(true)).unwrap();

    // --intake scans both 8-byte VINT MKVs without panicking.
    let intake = cli(dir.path(), &["--intake", media_dir.to_str().unwrap()]);
    assert_eq!(intake["files"], 2, "{intake}");
    assert_eq!(intake["ready"], 2, "{intake}");

    // --file-intake probe parses full video/audio/duration metadata.
    for mkv in [&finite_mkv, &unknown_mkv] {
        let probe = cli(
            dir.path(),
            &["--file-intake", "probe", mkv.to_str().unwrap()],
        );
        assert_eq!(probe["container"], "matroska", "{probe}");
        assert_eq!(probe["video"]["codec"], "h264", "{probe}");
        assert_eq!(probe["video"]["width"], 1280, "{probe}");
        assert_eq!(probe["video"]["height"], 720, "{probe}");
        assert_eq!(probe["audio"]["codec"], "aac", "{probe}");
        assert_eq!(probe["audio"]["channels"], 2, "{probe}");
        assert_eq!(probe["duration_ms"], 10_000, "{probe}");
    }

    // --file-intake report succeeds and writes valid JSON for both MKVs.
    let report_path = dir.join("vint8-report.json");
    let report = cli(
        dir.path(),
        &[
            "--file-intake",
            "report",
            media_dir.to_str().unwrap(),
            "--output",
            report_path.to_str().unwrap(),
        ],
    );
    assert_eq!(report["files"], 2, "{report}");
    let written: Value = serde_json::from_str(&fs::read_to_string(&report_path).unwrap()).unwrap();
    assert_eq!(written["files"], 2, "{written}");

    // --delivery-profiles plan, estimate, and space_check all succeed on the 8-byte VINT MKVs.
    for mkv in [&finite_mkv, &unknown_mkv] {
        let plan = cli(
            dir.path(),
            &[
                "--delivery-profiles",
                "plan",
                mkv.to_str().unwrap(),
                "--profile",
                "living-room-1080p",
            ],
        );
        assert_eq!(plan["profile"], "living-room-1080p", "{plan}");
        assert_eq!(plan["channels"], 2, "{plan}");
        assert_eq!(plan["plan"]["width"], 1280, "{plan}");
        assert_eq!(plan["plan"]["height"], 720, "{plan}");

        let estimate = cli(
            dir.path(),
            &[
                "--delivery-profiles",
                "estimate",
                mkv.to_str().unwrap(),
                "--profile",
                "living-room-1080p",
            ],
        );
        assert!(
            estimate["estimate"]["total_bytes"].as_u64().unwrap_or(0) > 0,
            "{estimate}"
        );

        let planned_output = dir.join("planned-vint8-output.mp4");
        assert!(!planned_output.exists());
        let space = cli(
            dir.path(),
            &[
                "--delivery-profiles",
                "space_check",
                mkv.to_str().unwrap(),
                "--profile",
                "living-room-1080p",
                "--output",
                planned_output.to_str().unwrap(),
            ],
        );
        assert_eq!(space["space"]["fits"], true, "{space}");
        assert!(
            space["space"]["free_bytes"].as_u64().unwrap_or(0) > 0,
            "{space}"
        );
    }
}

#[test]
fn space_check_succeeds_on_planned_nonexistent_output_paths_and_rejects_invalid_roots() {
    let dir = Scratch::new("space-check-planned");
    let mkv = dir.write("clip.mkv", &build_matroska_vint8(false));

    // Planned non-existent file inside existing directory succeeds.
    let planned_file = dir.join("not-yet-created.mp4");
    assert!(!planned_file.exists());
    let space = cli(
        dir.path(),
        &[
            "--delivery-profiles",
            "space_check",
            mkv.to_str().unwrap(),
            "--profile",
            "archival-master",
            "--output",
            planned_file.to_str().unwrap(),
        ],
    );
    assert_eq!(space["space"]["fits"], true, "{space}");
    assert_eq!(space["space"]["shortfall_bytes"], 0, "{space}");
    assert!(!planned_file.exists(), "space_check must not create the file");

    // Planned non-existent file inside nested non-existent directories succeeds.
    let nested_planned = dir.join("new-season").join("disc-one").join("not-yet-created.mp4");
    assert!(!nested_planned.exists());
    let nested = cli(
        dir.path(),
        &[
            "--delivery-profiles",
            "space_check",
            mkv.to_str().unwrap(),
            "--profile",
            "portable",
            "--output",
            nested_planned.to_str().unwrap(),
        ],
    );
    assert_eq!(nested["space"]["fits"], true, "{nested}");

    // Nonexistent/invalid root path is rejected with rc=1.
    let bad_root = cli_error(
        dir.path(),
        &[
            "--delivery-profiles",
            "space_check",
            mkv.to_str().unwrap(),
            "--profile",
            "portable",
            "--output",
            "/definitely-nonexistent-root-4307295/not-yet-created.mp4",
        ],
    );
    assert!(!bad_root.trim().is_empty(), "expected error message");
}

#[test]
fn strict_cli_and_json_validation_rejects_dangling_flags_unknown_flags_and_wrong_types() {
    let dir = Scratch::new("strict-validation");
    let mkv = dir.write("clip.mkv", &build_matroska_vint8(false));
    let tape = dir.write("tape.dv", &build_dv(1));
    let mkv_str = mkv.to_str().unwrap();
    let dir_str = dir.path().to_str().unwrap();
    let tape_str = tape.to_str().unwrap();

    // 1. Dangling value flags must fail cleanly with rc=1.
    let dangling_cases: Vec<Vec<&str>> = vec![
        vec!["--delivery-profiles", "plan", mkv_str, "--profile"],
        vec!["--delivery-profiles", "space_check", mkv_str, "--output"],
        vec!["--delivery-profiles", "space_check", mkv_str, "--reserve-bytes"],
        vec!["--delivery-profiles", "plan", mkv_str, "--profile", "--output", "/tmp/out.mp4"],
        vec!["--file-intake", "scan", dir_str, "--include"],
        vec!["--file-intake", "scan", dir_str, "--exclude"],
        vec!["--file-intake", "report", dir_str, "--output"],
        vec!["--legacy-intake", "report", tape_str, "--output"],
    ];
    for case in &dangling_cases {
        let err = cli_error(dir.path(), case);
        assert!(
            err.contains("requires a value"),
            "expected dangling flag error for {case:?}, got: {err}"
        );
    }

    // 2. Unknown --* flags and extraneous list args must fail cleanly with rc=1.
    let unknown_flag_cases: Vec<Vec<&str>> = vec![
        vec!["--delivery-profiles", "list", "--bogus-flag"],
        vec!["--delivery-profiles", "--bogus-flag"],
        vec!["--delivery-profiles", "list", "unexpected-arg"],
        vec!["--file-intake", "scan", dir_str, "--bogus-flag"],
        vec!["--file-intake", "scan", dir_str, "--profile", "portable"],
        vec!["--legacy-intake", "survey", tape_str, "--bogus-flag"],
    ];
    for case in &unknown_flag_cases {
        let err = cli_error(dir.path(), case);
        assert!(!err.trim().is_empty(), "expected error for {case:?}");
    }

    // 3. Wrong-typed JSON fields and unknown JSON keys must fail via CLI (rc=1).
    let bad_json_cli: Vec<(&str, Value)> = vec![
        ("--delivery-profiles", json!({"profile": 123})),
        (
            "--delivery-profiles",
            json!({"action": "plan", "source": mkv_str, "profile": 123}),
        ),
        (
            "--delivery-profiles",
            json!({"action": "list", "bogus_key": true}),
        ),
        (
            "--delivery-profiles",
            json!({"action": "space_check", "source": mkv_str, "output": dir.join("out.mp4"), "reserve_bytes": "not-a-number"}),
        ),
        (
            "--file-intake",
            json!({"action": "scan", "source": dir_str, "recursive": "yes"}),
        ),
        (
            "--file-intake",
            json!({"action": "scan", "source": dir_str, "hidden": 1}),
        ),
        (
            "--file-intake",
            json!({"action": "scan", "source": dir_str, "include": "mkv"}),
        ),
        (
            "--file-intake",
            json!({"action": "scan", "source": dir_str, "exclude": [42]}),
        ),
        (
            "--file-intake",
            json!({"action": "scan", "source": dir_str, "unknown_field": true}),
        ),
        (
            "--legacy-intake",
            json!({"action": "survey", "source": tape_str, "unknown_field": 1}),
        ),
    ];
    for (flag, payload) in &bad_json_cli {
        let text = payload.to_string();
        let err = cli_error(dir.path(), &[flag, &text]);
        assert!(
            !err.trim().is_empty(),
            "expected JSON validation error for {flag} {payload}"
        );
    }

    // 4. Persisted settings reject wrong-typed defaults as well.
    let bad_setting_profile = cli_error(
        dir.path(),
        &["--settings-set", r#"delivery_profiles={"profile":123}"#],
    );
    assert!(bad_setting_profile.contains("profile"), "{bad_setting_profile}");
    let bad_setting_recursive = cli_error(
        dir.path(),
        &["--settings-set", r#"file_intake={"recursive":"yes"}"#],
    );
    assert!(bad_setting_recursive.contains("recursive"), "{bad_setting_recursive}");

    // 5. Served MCP bridge returns isError: true on wrong-typed and unknown-key JSON.
    write_settings(dir.path());
    let (server, port) = serve(dir.path());
    for (tool, payload) in [
        ("delivery_profiles", json!({"profile": 123})),
        ("delivery_profiles", json!({"action": "list", "bogus": 1})),
        ("file_intake", json!({"action": "scan", "source": dir_str, "recursive": "yes"})),
        ("file_intake", json!({"action": "scan", "source": dir_str, "hidden": 1})),
        ("file_intake", json!({"action": "scan", "source": dir_str, "unknown_key": 1})),
        ("legacy_intake", json!({"action": "survey", "source": tape_str, "unknown_key": 1})),
    ] {
        let result = call_raw(dir.path(), port, tool, payload.clone());
        assert_eq!(
            result["isError"], true,
            "MCP {tool} with {payload} must set isError=true, got: {result}"
        );
    }
    drop(server);
}

#[test]
fn relocated_binary_without_design_tree_runs_intake_and_delivery_cleanly() {
    let isolated = std::env::temp_dir().join(format!(
        "disc-relocated-intake-delivery-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&isolated);
    let bin_dir = isolated.join("bin");
    let data_dir = isolated.join("data");
    let media_dir = isolated.join("media");
    fs::create_dir_all(&bin_dir).unwrap();
    fs::create_dir_all(&data_dir).unwrap();
    fs::create_dir_all(&media_dir).unwrap();

    // Ensure no design/ directory exists anywhere in the isolated directory.
    assert!(!bin_dir.join("design").exists());
    assert!(!isolated.join("design").exists());

    let src_bin = Path::new(env!("CARGO_BIN_EXE_disc-library"));
    let relocated_bin = bin_dir.join(src_bin.file_name().unwrap());
    fs::copy(src_bin, &relocated_bin).unwrap();

    let mkv = media_dir.join("clip.mkv");
    fs::write(&mkv, build_matroska_vint8(false)).unwrap();
    let planned_output = isolated.join("planned-delivery.mp4");

    let run = |args: &[&str]| -> Value {
        let output = Command::new(&relocated_bin)
            .current_dir(&bin_dir)
            .env("DISC_LIBRARY_DATA", &data_dir)
            .args(args)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "relocated binary failed for {args:?}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice(&output.stdout).unwrap()
    };

    let list = run(&["--delivery-profiles", "list"]);
    assert_eq!(
        list["profiles"].as_array().unwrap().len(),
        delivery_profiles::PlaybackProfile::ALL.len()
    );

    let scan = run(&["--intake", media_dir.to_str().unwrap()]);
    assert_eq!(scan["files"], 1, "{scan}");
    assert_eq!(scan["ready"], 1, "{scan}");

    let space = run(&[
        "--delivery-profiles",
        "space_check",
        mkv.to_str().unwrap(),
        "--profile",
        "living-room-1080p",
        "--output",
        planned_output.to_str().unwrap(),
    ]);
    assert_eq!(space["space"]["fits"], true, "{space}");

    let _ = fs::remove_dir_all(&isolated);
}
