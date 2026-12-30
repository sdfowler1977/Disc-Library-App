//! Compliance tests for the metadata scrub.
//!
//! The playback-only rule: a finished output file describes the work for a
//! player and nothing else. Tool names, encoder versions, the writing and
//! muxing applications, geodata, watermarks, host and user identity, encoder
//! signatures carried in the picture, and creation dates are all provenance,
//! and none of them may survive into a file the pipeline accepts.
//!
//! Two gates enforce the rule, and every test here carries a file through
//! both of them:
//!
//! * `verify_clean_metadata` checks the raw bytes - forbidden strings,
//!   forbidden metadata boxes and elements, and non-zero header timestamps -
//!   whatever the container.
//! * `output_audit::audit_file` reads a finished file back and checks the
//!   structure on top of the byte rule: playable tracks, clean picture
//!   samples, and free text that names the work rather than the machine.
//!
//! The three container families the auditor knows - the MP4 movie file, the
//! Matroska stream file, and the MPEG program stream - are each carried
//! through every provenance class they are able to hold. The producer-side
//! scrub of the picture itself is covered at the sample level, where the
//! encoder signature and the Media Foundation signature are refused and then
//! stripped before they can reach a file.

use std::fs;
use std::path::Path;

// The shipped modules under test, included by path exactly as the product
// builds them. The package has no library target, so an integration test
// reaches the code the way the other tests in this directory do: each file
// is included at the root of the test crate, and the modules reach each
// other through `super::`, exactly as they reach each other in the product.
// The encoder module reads the compute-thread resolution from the settings
// resolver module, so the real resolver is pulled in by path as well; it
// carries no crate:: references of its own.
#[path = "../src/overrides.rs"]
pub mod overrides;
#[path = "../src/media_pipeline/types.rs"]
mod types;
#[path = "../src/media_pipeline/metadata.rs"]
mod metadata;
#[path = "../src/media_pipeline/compute.rs"]
mod compute;
#[path = "../src/media_pipeline/h264_cabac.rs"]
mod h264_cabac;
#[path = "../src/media_pipeline/h264_deblock.rs"]
mod h264_deblock;
#[path = "../src/media_pipeline/h264.rs"]
mod h264;
#[allow(dead_code)]
#[path = "../src/media_pipeline/av1_cdf.rs"]
mod av1_cdf;
#[allow(dead_code)]
#[path = "../src/media_pipeline/av1_dsp.rs"]
mod av1_dsp;
#[allow(dead_code)]
#[path = "../src/media_pipeline/av1.rs"]
mod av1;
// The hardware decoder travels with the analysis module it serves; this
// harness exercises the analysis path, so the dead-code lint is scoped off
// for this compilation of it.
#[allow(dead_code)]
#[path = "../src/media_pipeline/hardware_decode.rs"]
mod hardware_decode;
#[path = "../src/media_pipeline/mp4.rs"]
mod mp4;
#[path = "../src/media_pipeline/mp2.rs"]
mod mp2;
#[path = "../src/media_pipeline/mpeg2.rs"]
mod mpeg2;
#[path = "../src/media_pipeline/ac3.rs"]
mod ac3;
#[path = "../src/media_pipeline/legacy.rs"]
mod legacy;
#[path = "../src/media_pipeline/transport.rs"] mod transport;
#[path = "../src/media_pipeline/source.rs"]
mod source;
#[path = "../src/media_pipeline/dts.rs"]
pub(crate) mod dts;
#[path = "../src/media_pipeline/dts_tables.rs"]
pub(crate) mod dts_tables;
#[path = "../src/media_pipeline/dts_adpcm_tables.rs"]
pub(crate) mod dts_adpcm_tables;
#[path = "../src/media_pipeline/profile.rs"]
mod profile;
#[path = "../src/media_pipeline/containers.rs"]
mod containers;
#[path = "../src/media_pipeline/picture_clock.rs"]
mod picture_clock;
#[path = "../src/media_pipeline/ps.rs"]
mod ps;
#[path = "../src/media_pipeline/analysis.rs"]
mod analysis;

#[path = "../src/output_audit.rs"]
mod output_audit;

// The shipped code reaches its sibling modules through `super::`, which the
// root inclusion above satisfies. The product's own tests and the auditor,
// however, reach them through `crate::media_pipeline::*`. This shim
// re-exports the included modules under that name and carries the scratch
// directory the product's tests call, copied from `src/media_pipeline.rs`,
// which this test does not include.
mod media_pipeline {
    pub(crate) use crate::types;
    pub(crate) use crate::metadata;
    pub(crate) use crate::compute;
    pub(crate) use crate::h264;
    pub(crate) use crate::mp4;
    pub(crate) use crate::mpeg2;
    pub(crate) use crate::ac3;
    pub(crate) use crate::analysis;
    pub(crate) use crate::containers;
    pub(crate) use crate::ps;
    pub(crate) use crate::transport;

    #[cfg(test)]
    pub(crate) fn scratch_dir(prefix: &str, tag: &str) -> std::path::PathBuf {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::SystemTime::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("{prefix}-{stamp}-{tag}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch");
        dir
    }
}

use media_pipeline::ac3::{generate_ac3_stream, Ac3Role};
use media_pipeline::compute::ComputeTopology;
use media_pipeline::h264::{
    strip_non_playback_sei, verify_avcc_sample_clean, H264EncoderConfig, RealH264Encoder,
};
use media_pipeline::metadata::{FORBIDDEN_MP4_BOXES, FORBIDDEN_STRINGS};
use media_pipeline::mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};
use media_pipeline::mp4::{AudioTrackSpec, Mp4Writer};
use media_pipeline::scratch_dir;
use media_pipeline::types::{MarkerKind, MarkerSpan, MediaTags, MemoryPolicy};
use output_audit::{audit_file, AuditReceipt};

// ---------------------------------------------------------------------------
// The two gates, and the assertions a test makes against them
// ---------------------------------------------------------------------------

/// Runs one file through both gates and hands back the byte rule's fault and
/// the audit receipt, for the assertions the test needs to make.
fn through_both_gates(path: &Path) -> (String, AuditReceipt) {
    let bytes = fs::read(path).expect("read the file");
    let fault = metadata::verify_clean_metadata(&bytes)
        .expect_err("the byte rule accepted a file that should be refused");
    let receipt = audit_file(path).expect("audit the file");
    assert!(
        !receipt.clean,
        "the auditor accepted a file that should be refused: {:?}",
        receipt.findings
    );
    (fault, receipt)
}

/// Asserts that one audit finding names `needle`.
fn has_finding(receipt: &AuditReceipt, needle: &str) {
    assert!(
        receipt.findings.iter().any(|f| f.contains(needle)),
        "no finding names {needle}: {:?}",
        receipt.findings
    );
}

// ---------------------------------------------------------------------------
// Box and element builders
// ---------------------------------------------------------------------------

/// Build one ISO base media box.
fn box_of(tag: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(body.len() + 8);
    out.extend_from_slice(&((body.len() + 8) as u32).to_be_bytes());
    out.extend_from_slice(tag);
    out.extend_from_slice(body);
    out
}

/// Every direct child box of a byte range, as a name and a body span.
fn child_bodies(bytes: &[u8], start: usize, end: usize) -> Vec<([u8; 4], usize, usize)> {
    let mut out = Vec::new();
    let mut pos = start;
    while pos + 8 <= end {
        let size32 =
            u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]);
        let here = [bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]];
        let (header_len, box_size) = match size32 {
            1 => {
                if pos + 16 > end {
                    break;
                }
                let wide = u64::from_be_bytes([
                    bytes[pos + 8],
                    bytes[pos + 9],
                    bytes[pos + 10],
                    bytes[pos + 11],
                    bytes[pos + 12],
                    bytes[pos + 13],
                    bytes[pos + 14],
                    bytes[pos + 15],
                ]);
                (16usize, usize::try_from(wide).unwrap_or(usize::MAX))
            }
            0 => (8usize, end - pos),
            n => (8usize, n as usize),
        };
        if box_size < header_len || pos + box_size > end {
            break;
        }
        let body_start = pos + header_len;
        let body_end = pos + box_size;
        if body_start < body_end {
            out.push((here, body_start, body_end));
        }
        pos += box_size;
    }
    out
}

/// The body of the first box with one name inside a byte range.
fn find_first_box(bytes: &[u8], start: usize, end: usize, tag: &[u8; 4]) -> Option<(usize, usize)> {
    child_bodies(bytes, start, end)
        .into_iter()
        .find(|(here, _, _)| *here == *tag)
        .map(|(_, body_start, body_end)| (body_start, body_end))
}

/// The body span of the last box on a path of nested box names.
fn nested_span(bytes: &[u8], path: &[&[u8; 4]]) -> Option<(usize, usize)> {
    let mut range = (0usize, bytes.len());
    for tag in path {
        range = find_first_box(bytes, range.0, range.1, tag)?;
    }
    Some(range)
}

fn read_u32(bytes: &[u8], pos: usize) -> u32 {
    u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
}

fn write_u32(bytes: &mut [u8], pos: usize, value: u32) {
    bytes[pos..pos + 4].copy_from_slice(&value.to_be_bytes());
}

/// Splice one box into the movie header, at the end of the header's contents.
///
/// The media data moves with the header, so the chunk offset table moves too.
fn splice_into_moov(bytes: &[u8], extra: &[u8]) -> Vec<u8> {
    let moov = find_first_box(bytes, 0, bytes.len(), b"moov").expect("movie header");
    let stco = nested_span(
        bytes,
        &[b"moov", b"trak", b"mdia", b"minf", b"stbl", b"stco"],
    )
    .expect("chunk offset table");
    let mut out = bytes.to_vec();
    for (offset, byte) in extra.iter().enumerate() {
        out.insert(moov.1 + offset, *byte);
    }
    let header_size = read_u32(&out, moov.0 - 8) + extra.len() as u32;
    write_u32(&mut out, moov.0 - 8, header_size);
    let offset_value = read_u32(&out, stco.0 + 8) + extra.len() as u32;
    write_u32(&mut out, stco.0 + 8, offset_value);
    out
}

/// Splice one length-prefixed NAL unit ahead of the first picture, and make
/// the sample table and the media box say so.
fn splice_sei_into_mdat(bytes: &[u8], message: &[u8]) -> Vec<u8> {
    let mdat = find_first_box(bytes, 0, bytes.len(), b"mdat").expect("media data");
    let stsz = nested_span(
        bytes,
        &[b"moov", b"trak", b"mdia", b"minf", b"stbl", b"stsz"],
    )
    .expect("sample table");
    let unit = 4 + message.len();
    let mut out = bytes.to_vec();
    let mut inserted: Vec<u8> = Vec::new();
    inserted.extend_from_slice(&(message.len() as u32).to_be_bytes());
    inserted.extend_from_slice(message);
    for (offset, byte) in inserted.iter().enumerate() {
        out.insert(mdat.0 + offset, *byte);
    }
    let media_size = read_u32(&out, mdat.0 - 8) + unit as u32;
    write_u32(&mut out, mdat.0 - 8, media_size);
    let sample_size = read_u32(&out, stsz.0 + 12) + unit as u32;
    write_u32(&mut out, stsz.0 + 12, sample_size);
    out
}

/// Write a non-zero creation time into the header at the end of a path of
/// nested box names, leaving the modification time alone.
fn patch_creation_time(bytes: &[u8], path: &[&[u8; 4]], creation: u32) -> Vec<u8> {
    let header = nested_span(bytes, path).expect("the header box");
    let mut out = bytes.to_vec();
    // The creation time sits at the end of the version and the flags.
    out[header.0 + 4..header.0 + 8].copy_from_slice(&creation.to_be_bytes());
    out
}

/// The byte position of the name inside the handler box of the track whose
/// handler type matches.
fn handler_name_position(bytes: &[u8], handler: &[u8; 4]) -> Option<usize> {
    let moov = find_first_box(bytes, 0, bytes.len(), b"moov")?;
    for (name, body_start, body_end) in child_bodies(bytes, moov.0, moov.1) {
        if name != *b"trak" {
            continue;
        }
        let Some((_, mdia_start, mdia_end)) = child_bodies(bytes, body_start, body_end)
            .into_iter()
            .find(|(child, _, _)| *child == *b"mdia")
        else {
            continue;
        };
        for (hdlr_tag, hdlr_start, hdlr_end) in child_bodies(bytes, mdia_start, mdia_end) {
            if hdlr_tag != *b"hdlr" {
                continue;
            }
            let hdlr = &bytes[hdlr_start..hdlr_end];
            // A handler box carries a version and the flags, a reserved word,
            // the handler type, twelve reserved bytes, and then the name.
            if hdlr.len() > 24 && &hdlr[8..12] == handler {
                return Some(hdlr_start + 24);
            }
        }
    }
    None
}

/// Build one SEI message: the SEI NAL type, the payload type and size, the
/// payload, and the trailing bits. None of the payloads used here hold a
/// zero or a 0x03 byte, so the emulation-prevention escape never fires.
fn build_sei_message(payload_type: u8, payload: &[u8]) -> Vec<u8> {
    let mut nal = Vec::with_capacity(payload.len() + 4);
    nal.push(0x06); // the SEI NAL unit type
    nal.push(payload_type);
    nal.push(payload.len() as u8);
    nal.extend_from_slice(payload);
    nal.push(0x80); // the rbsp trailing bits
    nal
}

/// Build one AVCC sample that carries the given NAL units.
fn build_avcc_sample(nals: &[Vec<u8>]) -> Vec<u8> {
    let mut sample = Vec::new();
    for nal in nals {
        sample.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        sample.extend_from_slice(nal);
    }
    sample
}

/// The identifier of an EBML element, as it appears in a file.
fn ebml_id_bytes(id: u32) -> Vec<u8> {
    let bytes = id.to_be_bytes();
    let length = if id > 0x00FF_FFFF {
        4
    } else if id > 0x00FF_FFFF >> 8 {
        3
    } else if id > 0xFF {
        2
    } else {
        1
    };
    bytes[4 - length..].to_vec()
}

/// The size of an EBML element, as it appears in a file.
fn ebml_size_bytes(size: usize) -> Vec<u8> {
    let mut bytes = Vec::new();
    let mut value = size;
    while value > 0 {
        bytes.push((value & 0xFF) as u8);
        value >>= 8;
    }
    let width = bytes.len();
    let marker = if width == 8 {
        0x01u8
    } else {
        0x80u8 >> (width as u32 - 1)
    };
    let mut out = Vec::with_capacity(width + 1);
    out.push(marker | bytes[0]);
    out.extend_from_slice(&bytes[1..]);
    out
}

fn ebml_element(id: u32, payload: &[u8]) -> Vec<u8> {
    let mut out = ebml_id_bytes(id);
    out.extend_from_slice(&ebml_size_bytes(payload.len()));
    out.extend_from_slice(payload);
    out
}

// ---------------------------------------------------------------------------
// File writers
// ---------------------------------------------------------------------------

/// Write a small clean movie: one picture track, one sound track, one
/// chapter, and a title that names the work.
fn write_clean_mp4(path: &Path) {
    let mut encoder = RealH264Encoder::with_config(H264EncoderConfig::new(64, 32, 25, 400));
    let mut writer = Mp4Writer::create(
        path,
        64,
        32,
        25,
        &MediaTags {
            title: "Dune".into(),
            ..MediaTags::default()
        },
        &[MarkerSpan {
            start_ms: 0,
            end_ms: 1_000,
            kind: MarkerKind::Chapter,
            label: "Opening".into(),
        }],
    )
    .expect("writer");
    writer.set_video_config(encoder.avcc_record());
    let audio =
        writer.add_audio(AudioTrackSpec::aac("Stereo", *b"eng", 48_000, 2, [0x11, 0x90]));
    let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
    for index in 0..4u64 {
        let luma = vec![64u8; 64 * 32];
        let chroma = vec![128u8; 64 * 32 / 4];
        let (sample, _) = encoder.encode_yuv420p(
            &topo,
            &luma,
            &chroma,
            &chroma,
            index * 40_000,
            index == 0,
        );
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .expect("video");
        writer.set_audio_frame_samples(audio, 1024);
        writer
            .write_audio_sample(audio, &[0x21, 0x10, 0x04, 0x60])
            .expect("audio");
    }
    writer.finish().expect("finish");
}

/// Write a Matroska file with one picture track, a length, an optional title,
/// an optional writing application, and any extra Info elements a test needs.
fn write_matroska(
    path: &Path,
    duration_secs: f64,
    title: Option<&str>,
    tool: Option<&str>,
    extras: &[Vec<u8>],
) {
    let mut info = Vec::new();
    info.extend_from_slice(&ebml_element(0x2AD7_B1, &16_000_000u64.to_be_bytes()));
    info.extend_from_slice(&ebml_element(0x4489, &duration_secs.to_be_bytes()));
    if let Some(tool) = tool {
        info.extend_from_slice(&ebml_element(0x5741, tool.as_bytes()));
    }
    if let Some(title) = title {
        info.extend_from_slice(&ebml_element(0x7BA9, title.as_bytes()));
    }
    for extra in extras {
        info.extend_from_slice(extra);
    }
    let mut video = Vec::new();
    video.extend_from_slice(&ebml_element(0xB0, &640u16.to_be_bytes()));
    video.extend_from_slice(&ebml_element(0xBA, &480u16.to_be_bytes()));
    let mut track = Vec::new();
    track.extend_from_slice(&ebml_element(0xD7, &[1]));
    track.extend_from_slice(&ebml_element(0x83, &[1]));
    track.extend_from_slice(&ebml_element(0x86, b"V_MPEG4/ISO/AVC"));
    track.extend_from_slice(&ebml_element(0xE0, &video));
    let tracks = ebml_element(0x1654_AE6B, &ebml_element(0xAE, &track));
    let mut segment = ebml_element(0x1549_A966, &info);
    segment.extend_from_slice(&tracks);
    let mut out = ebml_element(0x1A45_DFA3, &[0x42, 0x86, 0x81, 0x01]);
    out.extend_from_slice(&ebml_element(0x1853_8067, &segment));
    fs::write(path, &out).expect("write");
}

/// A pack header with one clock reference, the way a player reads it.
fn pack_with_clock(clock: [u8; 6]) -> Vec<u8> {
    let mut out = vec![0x00, 0x00, 0x01, 0xBA];
    out.extend_from_slice(&[0x44, 0x00, 0x04, 0x00, 0x04, 0x01, 0x00]);
    out.push(0x30); // the control bits the clock reader wants
    out.push(0x00);
    out.push(0x10); // the marker bit, with no stuffing bytes
    out.extend_from_slice(&clock);
    out
}

/// A packet carrying one elementary stream.
fn packet(code: u8, payload: &[u8]) -> Vec<u8> {
    let mut out = vec![0x00, 0x00, 0x01, code];
    let length = 3 + payload.len();
    out.extend_from_slice(&(length as u16).to_be_bytes());
    out.extend_from_slice(&[0x80, 0x80, 0x00]);
    out.extend_from_slice(payload);
    out
}

/// Write a program stream with one picture track, one sound track, and two
/// clock references.
fn write_program_stream(path: &Path) {
    let clip = generate_mpeg2_clip(&Mpeg2ClipSpec {
        width: 64,
        height: 48,
        frame_count: 3,
        aspect: VideoAspect::Ratio4x3,
        telecined: false,
        letterboxed: false,
        luma_level: 16,
    });
    let sound = generate_ac3_stream(3, Ac3Role::Main);
    let mut out = Vec::new();
    out.extend_from_slice(&pack_with_clock([0, 0, 0, 0, 0, 0]));
    out.extend_from_slice(&packet(0xE0, &clip));
    out.extend_from_slice(&pack_with_clock([0, 0, 0xD2, 0x78, 0, 0]));
    out.extend_from_slice(&packet(0xC0, &sound));
    fs::write(path, &out).expect("write");
}

// ---------------------------------------------------------------------------
// The MP4 movie file
// ---------------------------------------------------------------------------

#[test]
fn a_clean_movie_passes_both_gates() {
    let dir = scratch_dir("metadata-scrub", "mp4-clean");
    let path = dir.join("clean.mp4");
    write_clean_mp4(&path);

    let bytes = fs::read(&path).expect("read");
    metadata::verify_clean_metadata(&bytes).expect("the byte rule accepts a clean movie");
    let receipt = audit_file(&path).expect("audit");
    assert!(receipt.clean, "findings: {:?}", receipt.findings);
    assert_eq!(receipt.container, "mp4");
    assert!(!receipt.digest.is_empty());
}

#[test]
fn a_watermark_label_in_an_mp4_is_refused() {
    let dir = scratch_dir("metadata-scrub", "mp4-watermark");
    let path = dir.join("clean.mp4");
    write_clean_mp4(&path);
    let bytes = fs::read(&path).expect("read");

    // A watermark label rides in the file the way a burn-in label would, in
    // a spare box that carries nothing a player needs.
    let marked = splice_into_moov(&bytes, &box_of(b"free", b"Disc Library"));
    let file = dir.join("marked.mp4");
    fs::write(&file, &marked).expect("write");

    let (fault, receipt) = through_both_gates(&file);
    assert!(fault.contains("Disc Library"), "{fault}");
    has_finding(&receipt, "Disc Library");
}

#[test]
fn geodata_boxes_are_refused_in_an_mp4() {
    let dir = scratch_dir("metadata-scrub", "mp4-geodata");
    let path = dir.join("clean.mp4");
    write_clean_mp4(&path);
    let bytes = fs::read(&path).expect("read");

    // A position on the map, in each of the shapes the rule names.
    for (tag, marker) in [(b"gps ", "gps"), (b"loci", "loci"), (b"\xa9xyz", "xyz")] {
        let located = splice_into_moov(&bytes, &box_of(tag, &[0u8; 4]));
        let file = dir.join("located.mp4");
        fs::write(&file, &located).expect("write");

        let (fault, receipt) = through_both_gates(&file);
        assert!(
            fault.contains("forbidden MP4 metadata box"),
            "{tag:?}: {fault}"
        );
        assert!(fault.contains(marker), "{tag:?}: {fault}");
        has_finding(&receipt, "forbidden MP4 metadata box");
    }
}

#[test]
fn an_encoded_by_box_is_refused_in_an_mp4() {
    let dir = scratch_dir("metadata-scrub", "mp4-encoded-by");
    let path = dir.join("clean.mp4");
    write_clean_mp4(&path);
    let bytes = fs::read(&path).expect("read");

    // The encoded-by box names the machine that made the file.
    let encoded = splice_into_moov(&bytes, &box_of(b"\xa9too", b"a tool"));
    let file = dir.join("encoded.mp4");
    fs::write(&file, &encoded).expect("write");

    let (fault, receipt) = through_both_gates(&file);
    assert!(
        fault.contains("forbidden MP4 metadata box"),
        "{fault}"
    );
    assert!(fault.contains("too"), "{fault}");
    has_finding(&receipt, "forbidden MP4 metadata box");
}

#[test]
fn a_vendor_or_user_box_is_refused_in_an_mp4() {
    let dir = scratch_dir("metadata-scrub", "mp4-vendor");
    let path = dir.join("clean.mp4");
    write_clean_mp4(&path);
    let bytes = fs::read(&path).expect("read");

    // A vendor identifier and a content credential both outlive the work.
    for (tag, marker) in [(b"uuid", "uuid"), (b"c2pa", "c2pa")] {
        let marked = splice_into_moov(&bytes, &box_of(tag, &[0xAB; 16]));
        let file = dir.join("marked.mp4");
        fs::write(&file, &marked).expect("write");

        let (fault, receipt) = through_both_gates(&file);
        assert!(
            fault.contains("forbidden MP4 metadata box"),
            "{tag:?}: {fault}"
        );
        assert!(fault.contains(marker), "{tag:?}: {fault}");
        has_finding(&receipt, "forbidden MP4 metadata box");
    }
}

#[test]
fn an_encoder_signature_sei_is_refused_in_an_mp4() {
    let dir = scratch_dir("metadata-scrub", "mp4-stats-sei");
    let path = dir.join("clean.mp4");
    write_clean_mp4(&path);
    let bytes = fs::read(&path).expect("read");

    // The pipeline's own statistics block, spliced into the picture ahead of
    // the first frame.
    let signature = build_sei_message(5, b"DISCLIB-STATS-01");
    let spliced = splice_sei_into_mdat(&bytes, &signature);
    let file = dir.join("signed.mp4");
    fs::write(&file, &spliced).expect("write");

    let (fault, receipt) = through_both_gates(&file);
    assert!(fault.contains("DISCLIB-STATS-01"), "{fault}");
    has_finding(&receipt, "DISCLIB-STATS-01");
    // The auditor also reads the picture itself: the sample-level check names
    // the message the byte rule cannot see on its own.
    has_finding(&receipt, "supplemental");
}

#[test]
fn an_mf_encoder_sei_is_refused_by_the_auditor_in_an_mp4() {
    let dir = scratch_dir("metadata-scrub", "mp4-mf-sei");
    let path = dir.join("clean.mp4");
    write_clean_mp4(&path);
    let bytes = fs::read(&path).expect("read");

    // A Media Foundation encoder signs its pictures with an unregistered user
    // data message. The payload names no forbidden string, so only the
    // sample-level rule can see it.
    let signature = build_sei_message(5, b"MF-ENCODER-SIGNATURE");
    let spliced = splice_sei_into_mdat(&bytes, &signature);
    let file = dir.join("signed.mp4");
    fs::write(&file, &spliced).expect("write");

    let spliced_bytes = fs::read(&file).expect("read");
    metadata::verify_clean_metadata(&spliced_bytes)
        .expect("the byte rule sees no string in an unregistered message");
    let receipt = audit_file(&file).expect("audit");
    assert!(!receipt.clean, "findings: {:?}", receipt.findings);
    has_finding(&receipt, "supplemental");
}

#[test]
fn a_handler_that_names_a_user_is_refused_in_an_mp4() {
    let dir = scratch_dir("metadata-scrub", "mp4-host-handler");
    let path = dir.join("clean.mp4");
    write_clean_mp4(&path);
    let bytes = fs::read(&path).expect("read");

    // The name a player reads from the sound handler is rewritten in place to
    // a user at a host, in the same six bytes, so no byte of the file moves.
    let pos = handler_name_position(&bytes, b"soun").expect("the sound handler");
    assert_eq!(&bytes[pos..pos + 6], b"Stereo");
    let mut hosted = bytes.clone();
    hosted[pos..pos + 6].copy_from_slice(b"u@host");
    let file = dir.join("hosted.mp4");
    fs::write(&file, &hosted).expect("write");

    let hosted_bytes = fs::read(&file).expect("read");
    metadata::verify_clean_metadata(&hosted_bytes)
        .expect("the byte rule sees no string in a user name");
    let receipt = audit_file(&file).expect("audit");
    assert!(!receipt.clean, "findings: {:?}", receipt.findings);
    has_finding(&receipt, "a track handler names a tool or a host");
    has_finding(&receipt, "u@host");
}

#[test]
fn a_chapter_label_that_names_a_host_is_refused_in_an_mp4() {
    let dir = scratch_dir("metadata-scrub", "mp4-host-label");
    let path = dir.join("tagged.mp4");
    let mut writer = Mp4Writer::create(
        &path,
        64,
        32,
        25,
        &MediaTags::default(),
        &[MarkerSpan {
            start_ms: 0,
            end_ms: 1_000,
            kind: MarkerKind::Chapter,
            label: "/home/shawn/capture".into(),
        }],
    )
    .expect("writer");
    let mut encoder = RealH264Encoder::with_config(H264EncoderConfig::new(64, 32, 25, 400));
    writer.set_video_config(encoder.avcc_record());
    let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let luma = vec![64u8; 64 * 32];
    let chroma = vec![128u8; 64 * 32 / 4];
    let (sample, _) = encoder.encode_yuv420p(&topo, &luma, &chroma, &chroma, 0, true);
    writer
        .write_video_sample(&sample.avcc_sample, sample.keyframe)
        .expect("video");
    writer.finish().expect("finish");

    let tagged = fs::read(&path).expect("read");
    metadata::verify_clean_metadata(&tagged).expect("the byte rule sees no string in a path");
    let receipt = audit_file(&path).expect("audit");
    assert!(!receipt.clean, "findings: {:?}", receipt.findings);
    has_finding(&receipt, "a chapter label names a tool or a host");
    has_finding(&receipt, "/home/shawn/capture");
}

#[test]
fn creation_dates_are_refused_in_an_mp4() {
    let dir = scratch_dir("metadata-scrub", "mp4-dates");
    let path = dir.join("clean.mp4");
    write_clean_mp4(&path);
    let bytes = fs::read(&path).expect("read");

    // A creation time in each of the three headers that carries one: the
    // movie, the first track, and the media of the first track.
    for (header, marker) in [
        (&[b"moov", b"mvhd"][..], "mvhd"),
        (&[b"moov", b"trak", b"tkhd"][..], "tkhd"),
        (&[b"moov", b"trak", b"mdia", b"mdhd"][..], "mdhd"),
    ] {
        let dated = patch_creation_time(&bytes, header, 0x1234_5678);
        let file = dir.join("dated.mp4");
        fs::write(&file, &dated).expect("write");

        let (fault, receipt) = through_both_gates(&file);
        assert!(fault.contains("timestamps"), "{marker}: {fault}");
        assert!(fault.contains(marker), "{marker}: {fault}");
        has_finding(&receipt, marker);
    }
}

#[test]
fn every_forbidden_mp4_box_is_refused() {
    let dir = scratch_dir("metadata-scrub", "mp4-box-sweep");
    let path = dir.join("clean.mp4");
    write_clean_mp4(&path);
    let bytes = fs::read(&path).expect("read");

    let file = dir.join("swept.mp4");
    for tag in FORBIDDEN_MP4_BOXES.iter().copied() {
        let spliced = splice_into_moov(&bytes, &box_of(tag, &[0u8; 4]));
        fs::write(&file, &spliced).expect("write");

        let (fault, receipt) = through_both_gates(&file);
        assert!(
            fault.contains("forbidden MP4 metadata box"),
            "{tag:?}: {fault}"
        );
        has_finding(&receipt, "forbidden MP4 metadata box");
    }
}

// ---------------------------------------------------------------------------
// The Matroska stream file
// ---------------------------------------------------------------------------

#[test]
fn a_clean_stream_passes_both_gates() {
    let dir = scratch_dir("metadata-scrub", "mkv-clean");
    let path = dir.join("clean.mkv");
    write_matroska(&path, 1_000.0, Some("Dune"), None, &[]);

    let bytes = fs::read(&path).expect("read");
    metadata::verify_clean_metadata(&bytes).expect("the byte rule accepts a clean stream");
    let receipt = audit_file(&path).expect("audit");
    assert!(receipt.clean, "findings: {:?}", receipt.findings);
    assert_eq!(receipt.container, "matroska");
}

#[test]
fn a_writing_app_is_refused_in_a_stream() {
    let dir = scratch_dir("metadata-scrub", "mkv-writing-app");
    let path = dir.join("app.mkv");
    write_matroska(&path, 1_000.0, None, Some("studio-tool"), &[]);

    // The element is refused for existing at all, whatever it says: the rule
    // drops the value rather than neutralising it.
    let (fault, receipt) = through_both_gates(&path);
    assert!(
        fault.contains("forbidden Matroska Info element found: WritingApp"),
        "{fault}"
    );
    has_finding(&receipt, "forbidden Matroska Info element found: WritingApp");
}

#[test]
fn a_muxing_app_is_refused_in_a_stream() {
    let dir = scratch_dir("metadata-scrub", "mkv-muxing-app");
    let path = dir.join("muxed.mkv");
    write_matroska(
        &path,
        1_000.0,
        None,
        None,
        &[ebml_element(0x4D80, b"/home/shawn/mux")],
    );

    let (fault, receipt) = through_both_gates(&path);
    assert!(
        fault.contains("forbidden Matroska Info element found: MuxingApp"),
        "{fault}"
    );
    has_finding(&receipt, "forbidden Matroska Info element found: MuxingApp");
    // The muxing application also names the host it ran on.
    has_finding(&receipt, "a text element names a tool or a host");
}

#[test]
fn a_segment_uid_is_refused_in_a_stream() {
    let dir = scratch_dir("metadata-scrub", "mkv-segment-uid");
    let path = dir.join("uid.mkv");
    write_matroska(
        &path,
        1_000.0,
        Some("Dune"),
        None,
        &[ebml_element(0x73A4, &[0x11; 16])],
    );

    let (fault, receipt) = through_both_gates(&path);
    assert!(
        fault.contains("forbidden Matroska Info element found: SegmentUID"),
        "{fault}"
    );
    has_finding(&receipt, "forbidden Matroska Info element found: SegmentUID");
}

#[test]
fn a_date_element_is_refused_in_a_stream() {
    let dir = scratch_dir("metadata-scrub", "mkv-date");
    let path = dir.join("dated.mkv");
    write_matroska(
        &path,
        1_000.0,
        Some("Dune"),
        None,
        &[ebml_element(0x4461, &[0x7A, 0xE7, 0x0C, 0x19, 0, 0, 0, 0])],
    );

    let (fault, receipt) = through_both_gates(&path);
    assert!(
        fault.contains("forbidden Matroska Info element found: DateUTC"),
        "{fault}"
    );
    has_finding(&receipt, "forbidden Matroska Info element found: DateUTC");
}

#[test]
fn a_watermark_label_in_a_stream_is_refused() {
    let dir = scratch_dir("metadata-scrub", "mkv-watermark");
    let path = dir.join("marked.mkv");
    write_matroska(&path, 1_000.0, Some("Disc Library"), None, &[]);

    let (fault, receipt) = through_both_gates(&path);
    assert!(fault.contains("Disc Library"), "{fault}");
    has_finding(&receipt, "Disc Library");
}

#[test]
fn a_stream_title_that_names_a_host_is_refused() {
    let dir = scratch_dir("metadata-scrub", "mkv-host-title");
    let path = dir.join("titled.mkv");
    write_matroska(&path, 1_000.0, Some("/home/shawn/capture"), None, &[]);

    let titled = fs::read(&path).expect("read");
    metadata::verify_clean_metadata(&titled).expect("the byte rule sees no string in a path");
    let receipt = audit_file(&path).expect("audit");
    assert!(!receipt.clean, "findings: {:?}", receipt.findings);
    has_finding(&receipt, "a text element names a tool or a host");
    has_finding(&receipt, "/home/shawn/capture");
}

// ---------------------------------------------------------------------------
// The MPEG program stream
// ---------------------------------------------------------------------------

#[test]
fn a_clean_program_stream_passes_both_gates() {
    let dir = scratch_dir("metadata-scrub", "ps-clean");
    let path = dir.join("feature.mpg");
    write_program_stream(&path);

    let bytes = fs::read(&path).expect("read");
    metadata::verify_clean_metadata(&bytes).expect("the byte rule accepts a clean stream");
    let receipt = audit_file(&path).expect("audit");
    assert!(receipt.clean, "findings: {:?}", receipt.findings);
    assert_eq!(receipt.container, "program-stream");
}

#[test]
fn a_watermark_label_in_a_program_stream_is_refused() {
    let dir = scratch_dir("metadata-scrub", "ps-watermark");
    let path = dir.join("clean.mpg");
    write_program_stream(&path);

    // A program stream carries no metadata box, so the watermark can only
    // ride in the file itself, after the last pack.
    let mut marked = fs::read(&path).expect("read");
    marked.extend_from_slice(b"Disc Library");
    let file = dir.join("marked.mpg");
    fs::write(&file, &marked).expect("write");

    let (fault, receipt) = through_both_gates(&file);
    assert!(fault.contains("Disc Library"), "{fault}");
    has_finding(&receipt, "Disc Library");
}

#[test]
fn an_encoder_name_in_a_program_stream_is_refused() {
    let dir = scratch_dir("metadata-scrub", "ps-encoder");
    let path = dir.join("clean.mpg");
    write_program_stream(&path);

    let mut marked = fs::read(&path).expect("read");
    marked.extend_from_slice(b"x264-core-12");
    let file = dir.join("encoded.mpg");
    fs::write(&file, &marked).expect("write");

    let (fault, receipt) = through_both_gates(&file);
    assert!(fault.contains("x264"), "{fault}");
    has_finding(&receipt, "x264");
}

#[test]
fn a_host_name_in_a_program_stream_is_refused() {
    let dir = scratch_dir("metadata-scrub", "ps-host");
    let path = dir.join("clean.mpg");
    write_program_stream(&path);

    // The host names the machine it ran on. A program stream carries no
    // metadata box, so the byte rule is the only gate here.
    let mut marked = fs::read(&path).expect("read");
    marked.extend_from_slice(b"captured on disc-library-box by shawn");
    let file = dir.join("hosted.mpg");
    fs::write(&file, &marked).expect("write");

    let (fault, receipt) = through_both_gates(&file);
    assert!(fault.contains("disc-library"), "{fault}");
    has_finding(&receipt, "disc-library");
}

// ---------------------------------------------------------------------------
// Every forbidden string, in every container family
// ---------------------------------------------------------------------------

#[test]
fn every_forbidden_string_is_refused_in_every_container() {
    let dir = scratch_dir("metadata-scrub", "string-sweep");

    // One clean file of each family, carried through every needle the rule
    // names.
    let mp4_path = dir.join("clean.mp4");
    write_clean_mp4(&mp4_path);
    let mp4_bytes = fs::read(&mp4_path).expect("read");
    let ps_path = dir.join("clean.mpg");
    write_program_stream(&ps_path);
    let ps_bytes = fs::read(&ps_path).expect("read");

    for needle in FORBIDDEN_STRINGS {
        let needle_str = String::from_utf8_lossy(needle).to_string();

        // The MP4 family: the needle rides in the file after the media.
        let mut marked = mp4_bytes.clone();
        marked.extend_from_slice(needle);
        let mp4_file = dir.join("swept.mp4");
        fs::write(&mp4_file, &marked).expect("write");
        let (fault, receipt) = through_both_gates(&mp4_file);
        assert!(fault.contains(&needle_str), "{needle_str}: {fault}");
        has_finding(&receipt, &needle_str);

        // The Matroska family: the needle rides in the segment name.
        let mkv_file = dir.join("swept.mkv");
        write_matroska(&mkv_file, 1_000.0, Some(&needle_str), None, &[]);
        let (fault, receipt) = through_both_gates(&mkv_file);
        assert!(fault.contains(&needle_str), "{needle_str}: {fault}");
        has_finding(&receipt, &needle_str);

        // The program stream family: the needle rides in the file after the
        // last pack.
        let mut marked = ps_bytes.clone();
        marked.extend_from_slice(needle);
        let ps_file = dir.join("swept.mpg");
        fs::write(&ps_file, &marked).expect("write");
        let (fault, receipt) = through_both_gates(&ps_file);
        assert!(fault.contains(&needle_str), "{needle_str}: {fault}");
        has_finding(&receipt, &needle_str);
    }
}

// ---------------------------------------------------------------------------
// The picture itself: encoder signatures at the sample level
// ---------------------------------------------------------------------------

#[test]
fn an_encoder_signature_sei_never_reaches_a_production_sample() {
    let idr = vec![0x65u8, 0x80];
    let signature = build_sei_message(5, b"DISCLIB-STATS-01");
    let timing = build_sei_message(1, &[0x11, 0x22]);
    let sample = build_avcc_sample(&[idr, signature, timing]);

    let fault = verify_avcc_sample_clean(&sample).expect_err("the signature was accepted");
    assert!(fault.contains("supplemental"), "{fault}");

    let stripped = strip_non_playback_sei(&sample);
    verify_avcc_sample_clean(&stripped).expect("the stripped sample is clean");
    assert!(
        !stripped.windows(15).any(|w| w == b"DISCLIB-STATS-01"),
        "the encoder signature survived"
    );
    assert!(
        stripped.windows(2).any(|w| w == &[0x11u8, 0x22]),
        "the picture timing message was dropped"
    );
}

#[test]
fn an_mf_encoder_signature_sei_is_refused_and_stripped() {
    let idr = vec![0x65u8, 0x80];
    // A Media Foundation encoder signs its pictures with an unregistered
    // message whose payload names no forbidden string, so only the payload
    // type rule can see it.
    let signature = build_sei_message(5, b"MF-ENCODER-SIGNATURE");
    let sample = build_avcc_sample(&[idr, signature]);

    let fault = verify_avcc_sample_clean(&sample).expect_err("the signature was accepted");
    assert!(fault.contains("supplemental"), "{fault}");
    assert!(fault.contains("5"), "{fault}");

    let stripped = strip_non_playback_sei(&sample);
    verify_avcc_sample_clean(&stripped).expect("the stripped sample is clean");
    assert!(
        !stripped.windows(20).any(|w| w == b"MF-ENCODER-SIGNATURE"),
        "the encoder signature survived"
    );
}

// ---------------------------------------------------------------------------
// The producer-side tag scrub
// ---------------------------------------------------------------------------

#[test]
fn playback_tags_drop_host_user_and_service_fields() {
    let tags = MediaTags {
        title: "/home/shawn/Movies/Dune.mp4".into(),
        show: Some("shawn@shawnbox".into()),
        genre: Some("Action".into()),
        source_service: Some("internal-node-7".into()),
        ..MediaTags::default()
    };
    let clean = metadata::playback_tags(&tags);
    assert_eq!(
        clean.title, "",
        "a title that names the host is dropped, not rewritten"
    );
    assert_eq!(clean.show, None, "a user at a host is dropped");
    assert_eq!(clean.genre.as_deref(), Some("Action"));
    assert_eq!(clean.source_service, None, "the service name is provenance");
}
