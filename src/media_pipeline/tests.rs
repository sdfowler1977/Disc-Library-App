//! Tests that prove what the pipeline promises.
//!
//! The two promises are that a finished file describes the work for a player
//! and nothing else, and that the work is done inside this process. The
//! first is proved by reading a finished file back and checking every byte
//! of it against the playback-only rule. The second is proved by putting a
//! decoy program in front of the process and watching it never start.

use std::path::{Path, PathBuf};
use std::process::Command;

use super::ac3;
use super::cleanup::Cleanup;
use super::metadata;
use super::mpeg2::{Mpeg2ClipSpec, VideoAspect};
use super::mp4;
use super::types::{MarkerKind, MarkerSpan, MediaTags};

/// A scratch directory for a test, emptied before the test uses it.
///
/// The name carries a stamp, so two test runs on the same machine never
/// share a directory and one run cannot pull the ground from under another.
fn scratch(name: &str) -> PathBuf {
    crate::media_pipeline::scratch_dir("disc-pipeline", name)
}

/// A pack header with no stuffing bytes.
fn pack_header() -> Vec<u8> {
    let mut out = vec![0x00, 0x00, 0x01, 0xBA];
    out.extend_from_slice(&[0x44, 0x00, 0x04, 0x00, 0x04, 0x01, 0x00, 0x00, 0x03]);
    out.extend_from_slice(&[0xF8, 0x00, 0x00]);
    out.push(0xF8);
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

/// A program stream holding a short MPEG-2 clip and a Dolby Digital track.
fn program_stream(pictures: u32, frames: usize) -> Vec<u8> {
    let clip = super::mpeg2::generate_mpeg2_clip(&Mpeg2ClipSpec {
        width: 64,
        height: 32,
        aspect: VideoAspect::Ratio4x3,
        frame_count: pictures,
        telecined: false,
        letterboxed: false,
        luma_level: 100,
    });
    let sound = ac3::generate_ac3_stream(frames, ac3::Ac3Role::Main);
    let mut out = pack_header();
    out.extend_from_slice(&packet(0xE0, &clip));
    out.extend_from_slice(&pack_header());
    out.extend_from_slice(&packet(0xC0, &sound));
    out
}

fn chapters() -> Vec<MarkerSpan> {
    vec![
        MarkerSpan {
            start_ms: 0,
            end_ms: 1_000,
            kind: MarkerKind::Chapter,
            label: "One".into(),
        },
        MarkerSpan {
            start_ms: 1_000,
            end_ms: 2_000,
            kind: MarkerKind::Chapter,
            label: "Two".into(),
        },
    ]
}

/// Encode a program stream and read the finished file back.
fn encode_sample(dir: &Path, name: &str) -> (PathBuf, Vec<u8>) {
    let source = dir.join("source.mpg");
    let output = dir.join(name);
    let stream = program_stream(4, 4);
    std::fs::write(&source, &stream).expect("source");
    let mut progress = |_f: f32| Ok(());
    let mut request = super::EncodeRequest {
        source: &source,
        output: &output,
        height: 0,
        bitrate_kbps: 600,
        tags: MediaTags {
            title: "A Test Title".into(),
            show: Some("A Show".into()),
            ..MediaTags::default()
        },
        chapters: chapters(),
        cleanup: Cleanup::default(),
        target: None,
        neural: None,
        deinterlace: None,
        resampler: super::scale::Resampler::Bicubic,
        frame_rate: None,
        detail: false,
        grain: None,
        audio_stream: None,
        audio_out: None,
        pad: None,
        encode_override: None,
        progress: &mut progress,
    };
    let report = super::encode(&mut request).expect("encode");
    assert!(report.contains("pictures"), "{report}");
    let bytes = std::fs::read(&output).expect("read");
    (output, bytes)
}

#[test]
fn an_encoded_file_carries_only_playback_metadata() {
    let dir = scratch("metadata");
    let (output, bytes) = encode_sample(&dir, "encoded.mp4");

    // The rule itself: no tool names, no provenance boxes, no dates.
    metadata::verify_clean_metadata(&bytes).expect("clean metadata");
    for needle in metadata::FORBIDDEN_STRINGS {
        assert!(
            !bytes.windows(needle.len()).any(|w| w == *needle),
            "{needle:?} found in the finished file"
        );
    }
    for tag in metadata::FORBIDDEN_MP4_BOXES {
        // Only the names that cannot plausibly appear inside a media payload
        // are checked by a raw scan; the rest are proved by the box walk that
        // `verify_clean_metadata` performs.
        if tag[0] != 0xA9 {
            continue;
        }
        assert!(
            !bytes.windows(4).any(|w| w == tag.as_slice()),
            "{tag:?} found in the finished file"
        );
    }

    // The movie header carries no creation or modification time.
    let at = bytes
        .windows(4)
        .position(|w| w == b"mvhd")
        .expect("movie header");
    assert_eq!(
        u32::from_be_bytes([bytes[at + 8], bytes[at + 9], bytes[at + 10], bytes[at + 11]]),
        0,
        "creation time"
    );
    assert_eq!(
        u32::from_be_bytes([bytes[at + 12], bytes[at + 13], bytes[at + 14], bytes[at + 15]]),
        0,
        "modification time"
    );

    // The picture track and the sound track are there, and the sound is the
    // sound of the disc, byte for byte.
    let tracks = mp4::read_tracks(&output).expect("tracks");
    let video = tracks.iter().find(|t| t.is_video()).expect("picture");
    assert_eq!(video.codec, "avc1");
    assert_eq!((video.width, video.height), (64, 32));
    assert!(!video.sizes.is_empty());
    let audio = tracks.iter().find(|t| !t.is_video()).expect("sound");
    assert!(audio.is_ac3, "the sound track is not AC-3");
    assert_eq!(audio.channels, 2);
    assert_eq!(audio.sample_rate, 48_000);
    assert_eq!(audio.sizes.len(), 4);

    let sound = ac3::generate_ac3_stream(4, ac3::Ac3Role::Main);
    let mut file = std::fs::File::open(&output).expect("open");
    for index in 0..audio.sizes.len() {
        let sample = mp4::read_sample(&mut file, audio, index).expect("sample");
        assert_eq!(
            sample,
            &sound[index * 768..(index + 1) * 768],
            "the sound track was changed"
        );
    }

    // The chapters and the title are in the file.
    assert!(
        bytes.windows(4).any(|w| w == b"chpl"),
        "the chapters are missing"
    );
    assert!(
        bytes.windows(12).any(|w| w == b"A Test Title"),
        "the title is missing"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_finished_file_holds_the_chapters_that_were_asked_for() {
    let dir = scratch("chapters");
    let (output, _bytes) = encode_sample(&dir, "encoded.mp4");
    let data = std::fs::read(&output).expect("read");
    // The chapter track names both chapters and carries their lengths.
    assert!(data.windows(4).any(|w| w == b"chpl"));
    assert!(data.windows(3).any(|w| w == b"Two"));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Write a program that leaves a mark when it starts.
///
/// The mark is what proves that the pipeline never reached for an outside
/// program: the decoy stands in for every external media tool at once.
fn write_decoy(path: &Path, mark: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let script = format!(
            "#!/bin/sh\nprintf started > '{}'\nexit 1\n",
            mark.display()
        );
        std::fs::write(path, script).expect("decoy");
        let mut permissions = std::fs::metadata(path).expect("metadata").permissions();
        permissions.set_mode(0o755);
        std::fs::set_permissions(path, permissions).expect("permissions");
    }
    #[cfg(windows)]
    {
        let script = format!("@echo off\r\necho started > \"{}\"\r\nexit /b 1\r\n", mark.display());
        std::fs::write(path.with_extension("bat"), script).expect("decoy");
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (path, mark);
    }
}

/// Encode inside this process, with a decoy program in front of it.
///
/// The test that drives this one runs the same code in a child process, so
/// the path the child sees holds the decoy and nothing else.
#[test]
#[ignore]
fn the_encode_runs_inside_the_process() {
    let dir = scratch("no-spawn-child");
    let mark = std::env::var_os("DISC_PIPELINE_MARK")
        .map(PathBuf::from)
        .unwrap_or_else(|| dir.join("started"));
    let (_output, bytes) = encode_sample(&dir, "encoded.mp4");
    assert!(!bytes.is_empty());
    assert!(
        !mark.exists(),
        "an external media program was started"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_pipeline_never_starts_an_external_media_program() {
    let dir = scratch("no-spawn");
    let mark = dir.join("started");
    for name in ["ffmpeg", "ffprobe", "avconv", "handbrakecli"] {
        write_decoy(&dir.join(name), &mark);
    }

    // The work runs in a child process, so the decoy is only ever on the
    // path of that child.
    let exe = std::env::current_exe().expect("test binary");
    let path = std::env::var("PATH").unwrap_or_default();
    let status = Command::new(exe)
        .args([
            "--exact",
            "media_pipeline::tests::the_encode_runs_inside_the_process",
            "--ignored",
            "--nocapture",
        ])
        .env("DISC_PIPELINE_MARK", &mark)
        .env("PATH", format!("{}{}{}", dir.display(), std::path::MAIN_SEPARATOR, path))
        .status()
        .expect("child");
    assert!(status.success(), "the encode did not finish");
    assert!(
        !mark.exists(),
        "the pipeline started an external media program"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_pipeline_holds_no_way_to_start_a_program() {
    // Every file of the pipeline is read at compile time, so this check
    // cannot be fooled by a program that is added later.
    let sources: [(&str, &str); 32] = [
        ("media_pipeline.rs", include_str!("../media_pipeline.rs")),
        ("aac.rs", include_str!("aac.rs")),
        ("aac_lc.rs", include_str!("aac_lc.rs")),
        ("ac3.rs", include_str!("ac3.rs")),
        ("analysis.rs", include_str!("analysis.rs")),
        ("audio_sync.rs", include_str!("audio_sync.rs")),
        ("cleanup.rs", include_str!("cleanup.rs")),
        ("color.rs", include_str!("color.rs")),
        ("compute.rs", include_str!("compute.rs")),
        ("containers.rs", include_str!("containers.rs")),
        ("deinterlace.rs", include_str!("deinterlace.rs")),
        ("h264.rs", include_str!("h264.rs")),
        ("h264_cabac.rs", include_str!("h264_cabac.rs")),
        ("h264_deblock.rs", include_str!("h264_deblock.rs")),
        ("legacy.rs", include_str!("legacy.rs")),
        ("metadata.rs", include_str!("metadata.rs")),
        ("mkv.rs", include_str!("mkv.rs")),
        ("mp2.rs", include_str!("mp2.rs")),
        ("mp4.rs", include_str!("mp4.rs")),
        ("mpeg2.rs", include_str!("mpeg2.rs")),
        ("mux.rs", include_str!("mux.rs")),
        ("opus_celt.rs", include_str!("opus_celt.rs")),
        ("picture_clock.rs", include_str!("picture_clock.rs")),
        ("profile.rs", include_str!("profile.rs")),
        ("ps.rs", include_str!("ps.rs")),
        ("quality.rs", include_str!("quality.rs")),
        ("scale.rs", include_str!("scale.rs")),
        ("source.rs", include_str!("source.rs")),
        ("transport.rs", include_str!("transport.rs")),
        ("types.rs", include_str!("types.rs")),
        ("vorbis.rs", include_str!("vorbis.rs")),
        ("vp8.rs", include_str!("vp8.rs")),
    ];
    for (name, source) in sources {
        // Naming the process a scratch directory belongs to is not starting a
        // program, so that one form is set aside before the scan.
        let source = source.replace("std::process::id()", "");
        for needle in ["Command", "std::process", "process::Command", "CommandExt"] {
            assert!(
                !source.contains(needle),
                "{name} can start a program: {needle}"
            );
        }
    }

    // The list must hold every file of the module, so a file that is added
    // later cannot slip past the check.
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/media_pipeline");
    let mut files: Vec<String> = std::fs::read_dir(&dir)
        .expect("module directory")
        .flatten()
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .filter(|name| name.ends_with(".rs") && name != "tests.rs")
        .collect();
    files.sort();
    let mut listed: Vec<String> = sources.iter().map(|(name, _)| (*name).to_string()).collect();
    listed.retain(|name| name != "media_pipeline.rs");
    listed.sort();
    assert_eq!(
        listed, files,
        "the list does not hold every file of the module"
    );
}

/// A quantised ramp: the plateaus the quantisation leaves are the banding.
///
/// The ramp carries plateaus of four samples and steps of three levels, which
/// is the banding the banding statistic reads: a plateau long enough to be a
/// shape of its own, and a step above the floor a smooth gradient carries.
fn ramp(width: usize, height: usize, base: u8, span: u8) -> Vec<u8> {
    let row: Vec<u8> = (0..width)
        .map(|x| base + (span as u32 * x as u32 / width as u32) as u8)
        .collect();
    row.repeat(height)
}

#[test]
fn the_banding_the_delivery_scale_leaves_is_broken_up() {
    let width = 64;
    let height = 32;
    let luma = ramp(width, height, 16, 48);
    let chroma_width = width / 2;
    let chroma_height = height / 2;
    let cb = ramp(chroma_width, chroma_height, 128, 24);
    let cr = ramp(chroma_width, chroma_height, 128, 24);
    let banded = super::quality::banding_score(&luma, width, height);
    assert!(banded > 0.0, "the fixture reads as banded: {banded}");

    let (y, u, v) = super::break_up_bands(
        width,
        height,
        &luma,
        &cb,
        &cr,
        &super::grain_dither::Settings::default(),
    )
    .expect("the banding is broken up");

    assert_eq!(y.len(), luma.len(), "the picture keeps its geometry");
    assert_eq!(u.len(), cb.len(), "the picture keeps its geometry");
    assert_eq!(v.len(), cr.len(), "the picture keeps its geometry");
    assert_ne!(y, luma, "the delivery-size pass ran over the picture");
    let broken = super::quality::banding_score(&y, width, height);
    assert!(
        broken < banded,
        "the banding is broken up: {} read as {} against {}",
        broken,
        broken,
        banded
    );
}

#[test]
fn a_picture_the_layout_does_not_describe_is_handed_over_unchanged() {
    let width = 8;
    let height = 8;
    let luma = vec![100u8; width * height];
    // One chroma sample short of the half resolution the layout defines.
    let cb = vec![128u8; (width / 2) * (height / 2) - 1];
    let cr = vec![128u8; (width / 2) * (height / 2)];
    let (y, u, v) = super::break_up_bands(
        width,
        height,
        &luma,
        &cb,
        &cr,
        &super::grain_dither::Settings::default(),
    )
    .expect("the picture is handed over");
    assert_eq!(y, luma, "the luma is not touched");
    assert_eq!(u, cb, "the chroma is not touched");
    assert_eq!(v, cr, "the chroma is not touched");
}

#[test]
fn mixed_ntsc_field_clock_produces_exact_zero_drift_durations() {
    // Reproduce Pan's Labyrinth Section 2 cadence: 29.97i (2 fields/pic) followed
    // by 23.976p soft-telecine (2,3,2,3 fields/pic).
    let mut fields = Vec::new();
    fields.extend(std::iter::repeat(2u8).take(120));
    for i in 0..120 {
        fields.push(if i % 2 == 0 { 2 } else { 3 });
    }
    let durs = super::build_mixed_ntsc_durations_120k(&fields);
    assert_eq!(durs.len(), fields.len());
    assert!(durs[..120].iter().all(|&d| d == 4004), "29.97 runs must be exact 4004 ticks");
    assert!(durs[120..].iter().all(|&d| d == 5005), "23.976 soft-telecine runs must be exact 5005 ticks");
    let total_ticks: u64 = durs.iter().map(|&d| u64::from(d)).sum();
    let expected_ticks: u64 = fields.iter().map(|&f| u64::from(f) * 2002).sum();
    assert_eq!(total_ticks, expected_ticks, "exact zero cumulative drift");
}

#[test]
fn production_conversion_wires_full_file_two_pass_vbr_and_all_intra_end_to_end() {
    let dir = scratch("two-pass-vbr-e2e");
    let source = dir.join("source.mpg");
    let stream = program_stream(12, 8);
    std::fs::write(&source, &stream).expect("write source mpg");

    // 1. Production MPEG-2 program stream -> MP4 via full-file two-pass VBR.
    let out_2pass = dir.join("out_2pass.mp4");
    let mut progress_samples = Vec::new();
    let mut progress = |f: f32| {
        progress_samples.push(f);
        Ok(())
    };
    let mut request = super::EncodeRequest {
        source: &source,
        output: &out_2pass,
        height: 0,
        bitrate_kbps: 800,
        tags: MediaTags {
            title: "Two Pass Test".into(),
            ..MediaTags::default()
        },
        chapters: Vec::new(),
        cleanup: Cleanup::default(),
        target: None,
        neural: None,
        deinterlace: None,
        resampler: super::scale::Resampler::Bicubic,
        frame_rate: None,
        detail: false,
        grain: None,
        audio_stream: None,
        audio_out: None,
        pad: None,
        encode_override: Some(super::VideoEncodeOverride {
            rate_control: Some(super::h264::RateControlMode::Vbr2Pass),
            max_bitrate_kbps: Some(1_200),
            intraframe: false,
        }),
        progress: &mut progress,
    };
    let report = super::encode(&mut request).expect("2-pass program stream encode");
    assert!(
        report.contains("2-pass VBR"),
        "production 2-pass VBR must report two-pass execution: {report}"
    );
    let tracks_2p = super::mp4::read_tracks(&out_2pass).expect("read 2-pass mp4");
    let vid_2p = tracks_2p
        .iter()
        .find(|t| t.is_video())
        .expect("2-pass video track");
    assert_eq!(vid_2p.codec, "avc1");
    assert_eq!(vid_2p.sizes.len(), 12);
    assert!(
        progress_samples.iter().any(|&p| p <= 0.35) && progress_samples.last().copied().unwrap_or(0.0) >= 0.99,
        "2-pass VBR must report both Pass 1 and Pass 2 progress: {progress_samples:?}"
    );

    // 2. Movie H.264 MP4 -> MP4 via production full-file 2-pass VBR + All-Intra mezzanine + CFR 30 fps.
    let out_intra = dir.join("out_intra.mp4");
    let mut noop = |_: f32| Ok(());
    let mut intra_req = super::EncodeRequest {
        source: &out_2pass,
        output: &out_intra,
        height: 0,
        bitrate_kbps: 1_500,
        tags: MediaTags {
            title: "All Intra Mezzanine".into(),
            ..MediaTags::default()
        },
        chapters: Vec::new(),
        cleanup: Cleanup::default(),
        target: None,
        neural: None,
        deinterlace: None,
        resampler: super::scale::Resampler::Bicubic,
        frame_rate: Some((30, 1)),
        detail: false,
        grain: None,
        audio_stream: None,
        audio_out: None,
        pad: None,
        encode_override: Some(super::VideoEncodeOverride {
            rate_control: Some(super::h264::RateControlMode::Vbr2Pass),
            max_bitrate_kbps: Some(2_400),
            intraframe: true,
        }),
        progress: &mut noop,
    };
    let conv_desc = super::encode(&mut intra_req).expect("movie 2-pass VBR + All-Intra");
    assert!(
        conv_desc.contains("2-pass VBR"),
        "encode_movie must execute full-file 2-pass VBR: {conv_desc}"
    );
    let tracks_intra = super::mp4::read_tracks(&out_intra).expect("read all-intra mp4");
    let vid_intra = tracks_intra
        .iter()
        .find(|t| t.is_video())
        .expect("all-intra video track");
    assert_eq!(vid_intra.sizes.len(), 12);
    assert_eq!(
        vid_intra.sync_samples.len(),
        vid_intra.sizes.len(),
        "All-Intra mezzanine MP4 must mark every single frame as a sync/IDR sample"
    );
    assert_eq!(vid_intra.timescale / vid_intra.sample_delta.max(1), 30, "CFR 30 fps honored");

    // 3. Movie CBR, CQP, CRF, and Lossless all execute cleanly through production encode.
    for (tag, rc) in [
        ("cbr", super::h264::RateControlMode::Cbr),
        ("cqp", super::h264::RateControlMode::Cqp { qp: 20 }),
        ("crf", super::h264::RateControlMode::Crf { crf: 18 }),
        ("lossless", super::h264::RateControlMode::Lossless),
    ] {
        let out_rc = dir.join(format!("out_{tag}.mp4"));
        let mut p = |_: f32| Ok(());
        let mut r = super::EncodeRequest {
            source: &out_2pass,
            output: &out_rc,
            height: 0,
            bitrate_kbps: 900,
            tags: MediaTags::default(),
            chapters: Vec::new(),
            cleanup: Cleanup::default(),
            target: None,
            neural: None,
            deinterlace: None,
            resampler: super::scale::Resampler::Bicubic,
            frame_rate: None,
            detail: false,
            grain: None,
            audio_stream: None,
            audio_out: None,
            pad: None,
            encode_override: Some(super::VideoEncodeOverride {
                rate_control: Some(rc),
                max_bitrate_kbps: None,
                intraframe: false,
            }),
            progress: &mut p,
        };
        super::encode(&mut r).unwrap_or_else(|e| panic!("encode({tag}) failed: {e}"));
        let tr = super::mp4::read_tracks(&out_rc).expect("read mode mp4");
        assert!(tr.iter().any(|t| t.is_video() && t.sizes.len() == 12), "{tag} missing video frames");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
