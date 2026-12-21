//! Editing-interchange atom tests.
//!
//! Every atom the writer produces is carried through a round trip: the
//! bytes are pinned where a player reads them, and the parse reads them
//! back. The refusal classes each atom carries - zero pixel spacings,
//! unknown colour codes, impossible timecode fields, disordered chapters,
//! labels that name the machine - are proved refused. And a finished
//! interchange stream is carried through both gates the product carries:
//! the module's own playback-only verifier, and the product's metadata
//! rule itself, whose forbidden sets the atom writers must match exactly.

#[path = "../src/interchange_atoms.rs"]
mod interchange_atoms;

// The product's own metadata rule, included by path exactly as the sibling
// compliance test includes it: the atom writers must agree with the
// forbidden sets the product enforces, and the atoms must survive the
// product's byte gate. `metadata` reaches `types` through `super::`, the
// way it reaches its siblings in the product.
#[path = "../src/media_pipeline/types.rs"]
mod types;
#[path = "../src/media_pipeline/metadata.rs"]
mod metadata;

use interchange_atoms::{
    format_language_code, pack_iso639_2, parse_chapter_track, parse_chpl, parse_clean_aperture,
    parse_colour_metadata, parse_edl_metadata, parse_field_order, parse_language_code,
    parse_language_tag, parse_markers, parse_mxf_interchange, parse_pixel_aspect_ratio,
    parse_reel_name, parse_timecode_description, parse_track_name, parse_xmp_box,
    parse_xmp_packet, read_mp4_interchange, unpack_iso639_2, validate_chapters,
    verify_playback_only, write_chapter_track, write_chpl, write_clean_aperture,
    write_colour_metadata, write_edl_metadata, write_field_order, write_language_tag,
    write_markers, write_mp4_interchange, write_mxf_interchange, write_pixel_aspect_ratio,
    write_reel_name, write_timecode_description, write_track_name, write_xmp_box,
    write_xmp_packet, Chapter, ChapterTrack, CleanAperture, ColourMatrix, ColourMetadata,
    ColourPrimaries, ColourTransfer, FieldOrder, FrameRate, InterchangeMetadata, Marker,
    PixelAspectRatio, Timecode, TimecodeDescription,
};

/// Build one plain box, as the product's own tests build them.
fn plain_box(tag: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(body.len() + 8);
    out.extend_from_slice(&((body.len() + 8) as u32).to_be_bytes());
    out.extend_from_slice(tag);
    out.extend_from_slice(body);
    out
}

/// Build one full box independently of the writer under test, so the pinned
/// bytes prove the layout rather than repeat the writer.
fn full_box(fourcc: &[u8; 4], version: u8, flags: u32, body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(body.len() + 12);
    out.extend_from_slice(&((body.len() + 12) as u32).to_be_bytes());
    out.extend_from_slice(fourcc);
    out.push(version);
    out.extend_from_slice(&flags.to_be_bytes()[1..]);
    out.extend_from_slice(body);
    out
}

/// A clean interchange stream: every atom the writers produce, one after
/// another, exactly as an interchange file would carry them.
fn clean_stream() -> Vec<u8> {
    let mut stream = Vec::new();
    stream.extend_from_slice(
        &write_pixel_aspect_ratio(&PixelAspectRatio { h_spacing: 4, v_spacing: 3 }).unwrap(),
    );
    stream.extend_from_slice(&write_colour_metadata(&ColourMetadata::bt2020_pq()).unwrap());
    stream.extend_from_slice(
        &write_timecode_description(&TimecodeDescription {
            timecode: Timecode {
                hours: 1,
                minutes: 0,
                seconds: 0,
                frames: 0,
                drop_frame: true,
            },
            rate: FrameRate::Fps2997,
        })
        .unwrap(),
    );
    stream.extend_from_slice(
        &write_chpl(&[
            Chapter { start_ms: 0, label: "Intro".into() },
            Chapter { start_ms: 1500, label: "Title".into() },
        ])
        .unwrap(),
    );
    stream.extend_from_slice(
        &write_chapter_track(&ChapterTrack {
            chapters: vec![
                Chapter { start_ms: 0, label: "Intro".into() },
                Chapter { start_ms: 1500, label: "Title".into() },
            ],
            duration_ms: 10_000,
        })
        .unwrap(),
    );
    stream.extend_from_slice(&write_track_name("Episode One").unwrap());
    stream
}

#[test]
fn the_pixel_aspect_ratio_round_trips() {
    for ratio in [
        PixelAspectRatio { h_spacing: 1, v_spacing: 1 },
        PixelAspectRatio { h_spacing: 4, v_spacing: 3 },
        PixelAspectRatio { h_spacing: 12, v_spacing: 11 },
        PixelAspectRatio { h_spacing: 640, v_spacing: 480 },
    ] {
        let bytes = write_pixel_aspect_ratio(&ratio).unwrap();
        assert_eq!(parse_pixel_aspect_ratio(&bytes).unwrap(), ratio);
    }
    // Pin the layout: the size, the type, the version and flags, and the
    // two spacings, all big endian, exactly as a player reads them.
    let bytes =
        write_pixel_aspect_ratio(&PixelAspectRatio { h_spacing: 4, v_spacing: 3 }).unwrap();
    assert_eq!(
        bytes,
        vec![
            0, 0, 0, 20, b'p', b'a', b's', b'p', 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 3,
        ]
    );
}

#[test]
fn the_pixel_aspect_ratio_refuses_what_carries_no_ratio() {
    assert!(write_pixel_aspect_ratio(&PixelAspectRatio { h_spacing: 0, v_spacing: 4 }).is_err());
    assert!(write_pixel_aspect_ratio(&PixelAspectRatio { h_spacing: 4, v_spacing: 0 }).is_err());
    // A zero spacing in a hand-built box is refused on the way back in.
    let hand_built = full_box(b"pasp", 0, 0, &[0, 0, 0, 0, 0, 0, 0, 4]);
    let err = parse_pixel_aspect_ratio(&hand_built).unwrap_err();
    assert!(err.contains("zero spacing"), "{err}");
    // The wrong type, and a truncated box, are refused.
    assert!(parse_pixel_aspect_ratio(&plain_box(b"xxxx", &[0; 12])).is_err());
    let good =
        write_pixel_aspect_ratio(&PixelAspectRatio { h_spacing: 4, v_spacing: 3 }).unwrap();
    assert!(parse_pixel_aspect_ratio(&good[..8]).is_err());
}

#[test]
fn the_colour_descriptions_round_trip() {
    for colour in [
        ColourMetadata::bt601_ntsc(),
        ColourMetadata::bt601_pal(),
        ColourMetadata::bt709(),
        ColourMetadata::bt2020_sdr(),
        ColourMetadata::bt2020_pq(),
        ColourMetadata::bt2020_hlg(),
    ] {
        let bytes = write_colour_metadata(&colour).unwrap();
        assert_eq!(parse_colour_metadata(&bytes).unwrap(), colour);
    }
    // Pin the layout: the nclx kind, the three codes and the range flag,
    // with the flag riding in the high bit of the last payload byte.
    let bytes = write_colour_metadata(&ColourMetadata::bt709()).unwrap();
    assert_eq!(
        bytes,
        vec![
            0, 0, 0, 23, b'c', b'o', b'l', b'r', 0, 0, 0, 0, b'n', b'c', b'l', b'x', 0, 1, 0, 1,
            0, 1, 0,
        ]
    );
    // The full-range flag rides in the high bit and survives the trip.
    let full = ColourMetadata {
        full_range: true,
        ..ColourMetadata::bt709()
    };
    let bytes = write_colour_metadata(&full).unwrap();
    assert_eq!(parse_colour_metadata(&bytes).unwrap(), full);
    assert_eq!(bytes[bytes.len() - 1], 0x80);
    // The presets the brief names carry the right codes.
    assert_eq!(
        ColourMetadata::bt601_ntsc().primaries,
        ColourPrimaries::Smpte170m
    );
    assert_eq!(ColourMetadata::bt601_ntsc().matrix, ColourMatrix::Smpte170m);
    assert_eq!(ColourMetadata::bt601_pal().primaries, ColourPrimaries::Bt470Bg);
    assert_eq!(
        ColourMetadata::bt2020_pq().transfer,
        ColourTransfer::Smpte2084
    );
    assert_eq!(
        ColourMetadata::bt2020_hlg().transfer,
        ColourTransfer::AribStdB67
    );
    assert_eq!(ColourMetadata::bt2020_sdr().primaries, ColourPrimaries::Bt2020);
    assert_eq!(ColourMetadata::bt2020_sdr().transfer, ColourTransfer::Bt709);
}

#[test]
fn the_colour_codes_and_names_match_the_profiler_tables() {
    let primaries = [
        (ColourPrimaries::Bt709, 1u16, "bt709"),
        (ColourPrimaries::Film, 4, "film"),
        (ColourPrimaries::Bt470Bg, 5, "bt470bg"),
        (ColourPrimaries::Smpte170m, 6, "smpte170m"),
        (ColourPrimaries::Bt2020, 9, "bt2020"),
    ];
    for (variant, code, name) in primaries {
        assert_eq!(variant.code(), code);
        assert_eq!(variant.name(), name);
        assert_eq!(ColourPrimaries::from_code(code).unwrap(), variant);
    }
    assert!(ColourPrimaries::from_code(2).is_err());

    let transfers = [
        (ColourTransfer::Bt709, 1u16, "bt709"),
        (ColourTransfer::Bt470M, 4, "bt470m"),
        (ColourTransfer::Bt470Bg, 5, "bt470bg"),
        (ColourTransfer::Smpte170m, 6, "smpte170m"),
        (ColourTransfer::Smpte240m, 7, "smpte240m"),
        (ColourTransfer::Linear, 8, "linear"),
        (ColourTransfer::Iec61966_2_4, 13, "iec61966-2-4"),
        (ColourTransfer::Smpte2084, 16, "smpte2084"),
        (ColourTransfer::AribStdB67, 18, "arib-std-b67"),
    ];
    for (variant, code, name) in transfers {
        assert_eq!(variant.code(), code);
        assert_eq!(variant.name(), name);
        assert_eq!(ColourTransfer::from_code(code).unwrap(), variant);
    }
    assert!(ColourTransfer::from_code(9).is_err());

    let matrices = [
        (ColourMatrix::Gbr, 0u16, "gbr"),
        (ColourMatrix::Bt709, 1, "bt709"),
        (ColourMatrix::Bt470Bg, 5, "bt470bg"),
        (ColourMatrix::Smpte170m, 6, "smpte170m"),
        (ColourMatrix::Bt2020Nc, 9, "bt2020nc"),
    ];
    for (variant, code, name) in matrices {
        assert_eq!(variant.code(), code);
        assert_eq!(variant.name(), name);
        assert_eq!(ColourMatrix::from_code(code).unwrap(), variant);
    }
    assert!(ColourMatrix::from_code(2).is_err());
}

#[test]
fn the_colour_box_refuses_what_it_cannot_read() {
    // An nclc payload carries no range flag and reads as video range.
    let nclc = full_box(b"colr", 0, 0, &[b'n', b'c', b'l', b'c', 0, 1, 0, 1, 0, 1]);
    assert_eq!(parse_colour_metadata(&nclc).unwrap(), ColourMetadata::bt709());
    // A truncated nclx payload is refused.
    let short = full_box(b"colr", 0, 0, &[b'n', b'c', b'l', b'x', 0, 1, 0, 1, 0, 1]);
    assert!(parse_colour_metadata(&short).is_err());
    // An unsupported colour type is refused.
    let icc = full_box(b"colr", 0, 0, &[b'r', b'I', b'C', b'C', 0, 0, 0, 0, 0, 0, 0, 0]);
    let err = parse_colour_metadata(&icc).unwrap_err();
    assert!(err.contains("rICC"), "{err}");
    // An unknown primaries code is refused.
    let bad = full_box(b"colr", 0, 0, &[b'n', b'c', b'l', b'x', 0, 2, 0, 1, 0, 1, 0]);
    assert!(parse_colour_metadata(&bad).is_err());
}

#[test]
fn every_frame_rate_names_itself_exactly() {
    let rates = [
        (FrameRate::Fps23976, 24000u32, 1001u32, "23.976", 24),
        (FrameRate::Fps24, 24, 1, "24", 24),
        (FrameRate::Fps25, 25, 1, "25", 25),
        (FrameRate::Fps2997, 30000, 1001, "29.97", 30),
        (FrameRate::Fps30, 30, 1, "30", 30),
        (FrameRate::Fps50, 50, 1, "50", 50),
        (FrameRate::Fps5994, 60000, 1001, "59.94", 60),
        (FrameRate::Fps60, 60, 1, "60", 60),
    ];
    for (rate, numerator, denominator, label, fps) in rates {
        assert_eq!(FrameRate::from_rational(numerator, denominator).unwrap(), rate);
        assert_eq!(rate.label(), label);
        assert_eq!(rate.numerator(), numerator);
        assert_eq!(rate.denominator(), denominator);
        assert_eq!(rate.nominal_fps(), fps);
    }
    // Drop-frame timecode only exists for the 29.97/59.94 family.
    assert!(FrameRate::Fps2997.supports_drop_frame());
    assert!(FrameRate::Fps5994.supports_drop_frame());
    assert!(!FrameRate::Fps23976.supports_drop_frame());
    assert!(!FrameRate::Fps24.supports_drop_frame());
    assert!(!FrameRate::Fps25.supports_drop_frame());
    assert!(!FrameRate::Fps30.supports_drop_frame());
    assert!(!FrameRate::Fps50.supports_drop_frame());
    assert!(!FrameRate::Fps60.supports_drop_frame());
    assert_eq!(FrameRate::Fps2997.drops_per_minute().unwrap(), 2);
    assert_eq!(FrameRate::Fps5994.drops_per_minute().unwrap(), 4);
    assert!(FrameRate::Fps23976.drops_per_minute().is_err());
    assert!(FrameRate::Fps24.drops_per_minute().is_err());
    assert!(FrameRate::Fps30.drops_per_minute().is_err());
    // A rate the interchange does not carry is refused.
    assert!(FrameRate::from_rational(24001, 1001).is_err());
    assert!(FrameRate::from_rational(24, 1001).is_err());
}

#[test]
fn the_timecode_hits_the_broadcast_anchors() {
    // Drop-frame at 29.97: the one-hour anchor is 107892 real frames.
    let hour = Timecode {
        hours: 1,
        minutes: 0,
        seconds: 0,
        frames: 0,
        drop_frame: true,
    };
    assert_eq!(hour.to_frames(FrameRate::Fps2997).unwrap(), 107_892);
    assert_eq!(hour.format(), "01:00:00;00");
    // The first frame of minute 1 labels ;02 and stands on frame 1800.
    let first = Timecode {
        hours: 0,
        minutes: 1,
        seconds: 0,
        frames: 2,
        drop_frame: true,
    };
    assert_eq!(first.to_frames(FrameRate::Fps2997).unwrap(), 1_800);
    // The last frame of minute 0 is 1799.
    let last = Timecode {
        hours: 0,
        minutes: 0,
        seconds: 59,
        frames: 29,
        drop_frame: true,
    };
    assert_eq!(last.to_frames(FrameRate::Fps2997).unwrap(), 1_799);
    // The skip inside minute 2: real frame 3598 labels 00:02:00;02.
    let two = Timecode::from_frames(3_598, FrameRate::Fps2997, true).unwrap();
    assert_eq!(two.format(), "00:02:00;02");
    assert_eq!(two.to_frames(FrameRate::Fps2997).unwrap(), 3_598);
    // The tenth minute carries the full count again.
    let ten = Timecode {
        hours: 0,
        minutes: 10,
        seconds: 0,
        frames: 0,
        drop_frame: true,
    };
    assert_eq!(ten.to_frames(FrameRate::Fps2997).unwrap(), 17_982);
    // Drop-frame at 59.94 drops four per minute; its one-hour anchor is
    // 215784 frames.
    let hour60 = Timecode {
        hours: 1,
        minutes: 0,
        seconds: 0,
        frames: 0,
        drop_frame: true,
    };
    assert_eq!(hour60.to_frames(FrameRate::Fps5994).unwrap(), 215_784);
    let four = Timecode {
        hours: 0,
        minutes: 1,
        seconds: 0,
        frames: 4,
        drop_frame: true,
    };
    assert_eq!(four.to_frames(FrameRate::Fps5994).unwrap(), 3_600);
    // Non-drop-frame counts plainly at every rate.
    let ndf = Timecode {
        hours: 1,
        minutes: 2,
        seconds: 3,
        frames: 4,
        drop_frame: false,
    };
    assert_eq!(ndf.to_frames(FrameRate::Fps30).unwrap(), 111_694);
    assert_eq!(ndf.format(), "01:02:03.04");
    assert_eq!(ndf.to_frames(FrameRate::Fps23976).unwrap(), 89_356);
    assert_eq!(ndf.to_frames(FrameRate::Fps24).unwrap(), 89_356);
    assert_eq!(ndf.to_frames(FrameRate::Fps25).unwrap(), 93_079);
    assert_eq!(ndf.to_frames(FrameRate::Fps50).unwrap(), 186_154);
    assert_eq!(ndf.to_frames(FrameRate::Fps5994).unwrap(), 223_384);
    assert_eq!(ndf.to_frames(FrameRate::Fps60).unwrap(), 223_384);
    // And back: every anchor inverts.
    assert_eq!(
        Timecode::from_frames(107_892, FrameRate::Fps2997, true).unwrap(),
        hour
    );
    assert_eq!(
        Timecode::from_frames(1_799, FrameRate::Fps2997, true).unwrap(),
        last
    );
    assert_eq!(
        Timecode::from_frames(1_800, FrameRate::Fps2997, true).unwrap(),
        first
    );
    assert_eq!(
        Timecode::from_frames(215_784, FrameRate::Fps5994, true).unwrap(),
        hour60
    );
    assert_eq!(Timecode::from_frames(111_694, FrameRate::Fps30, false).unwrap(), ndf);
}

#[test]
fn every_frame_of_a_drop_frame_hour_round_trips() {
    // Every real frame of one hour survives the label round trip at
    // 29.97, and every label in the hour maps back to its own frame.
    for frames in 0..107_892i64 {
        let tc = Timecode::from_frames(frames, FrameRate::Fps2997, true).unwrap();
        assert_eq!(tc.to_frames(FrameRate::Fps2997).unwrap(), frames, "frame {frames}");
    }
    // The 59.94 family drops four per minute; spot-check its first minutes.
    for frames in 0..20_000i64 {
        let tc = Timecode::from_frames(frames, FrameRate::Fps5994, true).unwrap();
        assert_eq!(
            tc.to_frames(FrameRate::Fps5994).unwrap(),
            frames,
            "59.94 frame {frames}"
        );
    }
    // The exact rates count plainly: their labels never skip.
    for frames in 0..10_000i64 {
        let tc = Timecode::from_frames(frames, FrameRate::Fps23976, false).unwrap();
        assert_eq!(
            tc.to_frames(FrameRate::Fps23976).unwrap(),
            frames,
            "23.976 frame {frames}"
        );
    }
}

#[test]
fn the_timecode_refuses_what_it_cannot_carry() {
    let mut tc = Timecode::zero(false);
    assert!(tc.validate(FrameRate::Fps25).is_ok());
    tc.frames = 25;
    assert!(tc.validate(FrameRate::Fps25).is_err(), "frame 25 does not exist at 25 fps");
    tc.frames = 23;
    assert!(tc.validate(FrameRate::Fps23976).is_ok());
    tc.minutes = 60;
    assert!(tc.validate(FrameRate::Fps23976).is_err());
    tc.minutes = 0;
    tc.seconds = 60;
    assert!(tc.validate(FrameRate::Fps23976).is_err());
    tc.seconds = 0;
    tc.frames = 59;
    assert!(tc.validate(FrameRate::Fps5994).is_ok());
    // Drop-frame needs the 29.97/59.94 family.
    tc.frames = 0;
    tc.drop_frame = true;
    assert!(tc.validate(FrameRate::Fps2997).is_ok());
    assert!(tc.validate(FrameRate::Fps5994).is_ok());
    assert!(tc.validate(FrameRate::Fps24).is_err());
    assert!(tc.validate(FrameRate::Fps30).is_err());
    assert!(Timecode::from_frames(0, FrameRate::Fps24, true).is_err());
    assert!(Timecode::from_frames(0, FrameRate::Fps30, true).is_err());
    assert!(Timecode::from_frames(-1, FrameRate::Fps30, false).is_err());
    // The hour field cannot wrap: 256 hours at 30 fps is refused.
    assert!(Timecode::from_frames(256 * 3600 * 30, FrameRate::Fps30, false).is_err());
    // A word whose minute field is impossible is refused.
    assert!(Timecode::from_smpte_word(0x003C_0000, false).is_err());
}

#[test]
fn the_timecode_description_round_trips() {
    // Drop-frame: the label, the flag and the exact rate all ride in the
    // box, and the layout is pinned byte for byte.
    let df = TimecodeDescription {
        timecode: Timecode {
            hours: 1,
            minutes: 0,
            seconds: 0,
            frames: 0,
            drop_frame: true,
        },
        rate: FrameRate::Fps2997,
    };
    let bytes = write_timecode_description(&df).unwrap();
    assert_eq!(
        bytes,
        vec![
            0, 0, 0, 32, b't', b'm', b'c', b'd', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0x01, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x75, 0x30, 0x00, 0x00, 0x03, 0xE9,
        ]
    );
    assert_eq!(parse_timecode_description(&bytes).unwrap(), df);
    // Non-drop-frame at an exact rate.
    let ndf = TimecodeDescription {
        timecode: Timecode::zero(false),
        rate: FrameRate::Fps24,
    };
    let bytes = write_timecode_description(&ndf).unwrap();
    assert_eq!(parse_timecode_description(&bytes).unwrap(), ndf);
    // Every rate carries its own description unchanged.
    for rate in [
        FrameRate::Fps23976,
        FrameRate::Fps24,
        FrameRate::Fps25,
        FrameRate::Fps2997,
        FrameRate::Fps30,
        FrameRate::Fps50,
        FrameRate::Fps5994,
        FrameRate::Fps60,
    ] {
        let desc = TimecodeDescription {
            timecode: Timecode::zero(false),
            rate,
        };
        let bytes = write_timecode_description(&desc).unwrap();
        assert_eq!(parse_timecode_description(&bytes).unwrap(), desc, "{}", rate.label());
    }
    // Drop-frame at 23.976: the flag is refused at the writer.
    let bad = TimecodeDescription {
        timecode: Timecode::zero(true),
        rate: FrameRate::Fps23976,
    };
    assert!(write_timecode_description(&bad).is_err());
}

#[test]
fn the_timecode_description_refuses_garbage() {
    // A reserved value that is not zero is refused.
    let reserved = full_box(
        b"tmcd",
        0,
        0,
        &[
            0, 0, 0, 7, 0, 0, 0, 0, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x75, 0x30, 0x00, 0x00,
            0x03, 0xE9,
        ],
    );
    let err = parse_timecode_description(&reserved).unwrap_err();
    assert!(err.contains("reserved value"), "{err}");
    // A reserved flag bit is refused.
    let flags = full_box(
        b"tmcd",
        0,
        0,
        &[
            0, 0, 0, 0, 0, 0, 0, 2, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x75, 0x30, 0x00, 0x00,
            0x03, 0xE9,
        ],
    );
    assert!(parse_timecode_description(&flags).is_err());
    // A rate the interchange does not carry is refused.
    let rate = full_box(
        b"tmcd",
        0,
        0,
        &[
            0, 0, 0, 0, 0, 0, 0, 0, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x5D, 0xC1, 0x00, 0x00,
            0x03, 0xE9,
        ],
    );
    let err = parse_timecode_description(&rate).unwrap_err();
    assert!(err.contains("24001/1001"), "{err}");
    // A frame count the rate cannot carry is refused on the way in.
    let frames = full_box(
        b"tmcd",
        0,
        0,
        &[
            0, 0, 0, 0, 0, 0, 0, 1, 0x00, 0x00, 0x00, 0x1E, 0x00, 0x00, 0x75, 0x30, 0x00, 0x00,
            0x03, 0xE9,
        ],
    );
    assert!(parse_timecode_description(&frames).is_err());
    // Truncated, and the wrong type.
    let good = write_timecode_description(&TimecodeDescription {
        timecode: Timecode::zero(false),
        rate: FrameRate::Fps24,
    })
    .unwrap();
    assert!(parse_timecode_description(&good[..12]).is_err());
    assert!(parse_timecode_description(&plain_box(b"tmcx", &good[12..])).is_err());
}

#[test]
fn the_smpte_word_carries_the_label() {
    let tc = Timecode {
        hours: 12,
        minutes: 34,
        seconds: 56,
        frames: 7,
        drop_frame: true,
    };
    let word = tc.to_smpte_word();
    assert_eq!(word, 0x0C22_3807);
    assert_eq!(Timecode::from_smpte_word(word, true).unwrap(), tc);
    assert_eq!(tc.format(), "12:34:56;07");
    // The zero label is the zero word.
    assert_eq!(Timecode::zero(false).to_smpte_word(), 0);
    assert_eq!(
        Timecode::from_smpte_word(0, false).unwrap(),
        Timecode::zero(false)
    );
}

#[test]
fn the_chapter_index_matches_the_product_writer() {
    let chapters = vec![
        Chapter { start_ms: 0, label: "Intro".into() },
        Chapter { start_ms: 1500, label: "Title".into() },
    ];
    let bytes = write_chpl(&chapters).unwrap();
    // Pin the layout independently: the reserved word, the chapter count,
    // and per chapter a start in hundred-nanosecond units and a
    // length-prefixed label, exactly as the product's MP4 writer emits.
    let mut expected = vec![0, 0, 0, 0];
    expected.push(2);
    expected.extend_from_slice(&0u64.to_be_bytes());
    expected.push(5);
    expected.extend_from_slice(b"Intro");
    expected.extend_from_slice(&15_000_000u64.to_be_bytes());
    expected.push(5);
    expected.extend_from_slice(b"Title");
    assert_eq!(bytes, full_box(b"chpl", 1, 0, &expected));
    assert_eq!(parse_chpl(&bytes).unwrap(), chapters);
    // An empty index round-trips as an empty list.
    let empty = write_chpl(&[]).unwrap();
    assert_eq!(parse_chpl(&empty).unwrap(), Vec::<Chapter>::new());
    // A single chapter round-trips.
    let one = vec![Chapter {
        start_ms: 42_000,
        label: "Finale".into(),
    }];
    let bytes = write_chpl(&one).unwrap();
    assert_eq!(parse_chpl(&bytes).unwrap(), one);
    // The full count the index field carries.
    let many: Vec<Chapter> = (0..255)
        .map(|i| Chapter {
            start_ms: i * 1000,
            label: format!("Chapter {}", i + 1),
        })
        .collect();
    let bytes = write_chpl(&many).unwrap();
    assert_eq!(parse_chpl(&bytes).unwrap(), many);
}

#[test]
fn the_chapter_index_refuses_disorder_and_provenance() {
    // A chapter list must strictly advance.
    assert!(validate_chapters(&[
        Chapter { start_ms: 0, label: "A".into() },
        Chapter { start_ms: 0, label: "B".into() },
    ])
    .is_err());
    assert!(validate_chapters(&[
        Chapter { start_ms: 1000, label: "A".into() },
        Chapter { start_ms: 500, label: "B".into() },
    ])
    .is_err());
    assert!(validate_chapters(&[]).is_ok());
    // A label that names the product, a tool, a user or a host is refused.
    for label in [
        "Disc Library",
        "user@workstation",
        "/home/shawn/clip",
        "ffmpeg output",
        "x264 encode",
    ] {
        let err = write_chpl(&[Chapter {
            start_ms: 0,
            label: label.into(),
        }])
        .unwrap_err();
        assert!(err.contains("tool, host or user"), "{err}");
    }
    // Past the count the index field carries, and past the label length.
    let many: Vec<Chapter> = (0..256)
        .map(|i| Chapter {
            start_ms: i * 1000,
            label: format!("Chapter {}", i + 1),
        })
        .collect();
    assert!(write_chpl(&many).is_err());
    let long = vec![Chapter {
        start_ms: 0,
        label: "x".repeat(256),
    }];
    assert!(write_chpl(&long).is_err());
    // A hand-built index with a truncated label is refused.
    let mut truncated = vec![0, 0, 0, 0];
    truncated.push(1);
    truncated.extend_from_slice(&0u64.to_be_bytes());
    truncated.push(9); // the label claims nine bytes and carries five
    truncated.extend_from_slice(b"Intro");
    assert!(parse_chpl(&full_box(b"chpl", 1, 0, &truncated)).is_err());
    // A reserved value that is not zero is refused.
    let mut reserved = vec![0, 0, 0, 3, 0];
    reserved.extend_from_slice(&0u64.to_be_bytes());
    reserved.push(5);
    reserved.extend_from_slice(b"Intro");
    assert!(parse_chpl(&full_box(b"chpl", 1, 0, &reserved)).is_err());
    // A version the parser does not carry is refused.
    assert!(parse_chpl(&full_box(b"chpl", 2, 0, &[0, 0, 0, 0, 0])).is_err());
}

#[test]
fn the_chapter_track_round_trips() {
    let track = ChapterTrack {
        chapters: vec![
            Chapter { start_ms: 0, label: "Intro".into() },
            Chapter { start_ms: 1500, label: "Title".into() },
        ],
        duration_ms: 10_000,
    };
    let bytes = write_chapter_track(&track).unwrap();
    // Pin the layout independently: the sample count, the track length and
    // per sample a start, a duration and a full-length label, all in
    // hundred-nanosecond units.
    let mut expected = vec![0, 0, 0, 2];
    expected.extend_from_slice(&100_000_000u64.to_be_bytes());
    expected.extend_from_slice(&0u64.to_be_bytes());
    expected.extend_from_slice(&15_000_000u64.to_be_bytes());
    expected.extend_from_slice(&5u32.to_be_bytes());
    expected.extend_from_slice(b"Intro");
    expected.extend_from_slice(&15_000_000u64.to_be_bytes());
    expected.extend_from_slice(&85_000_000u64.to_be_bytes());
    expected.extend_from_slice(&5u32.to_be_bytes());
    expected.extend_from_slice(b"Title");
    assert_eq!(bytes, full_box(b"ctra", 0, 0, &expected));
    assert_eq!(parse_chapter_track(&bytes).unwrap(), track);
    // An empty track round-trips.
    let empty = ChapterTrack {
        chapters: vec![],
        duration_ms: 5000,
    };
    let bytes = write_chapter_track(&empty).unwrap();
    assert_eq!(parse_chapter_track(&bytes).unwrap(), empty);
    // A label past the 255 bytes the chapter index caps at still carries
    // at full length here.
    let long = ChapterTrack {
        chapters: vec![Chapter {
            start_ms: 0,
            label: "x".repeat(300),
        }],
        duration_ms: 1000,
    };
    let bytes = write_chapter_track(&long).unwrap();
    assert_eq!(parse_chapter_track(&bytes).unwrap(), long);
}

#[test]
fn the_chapter_track_refuses_a_track_that_cannot_play() {
    // The last chapter must finish inside the track.
    let track = ChapterTrack {
        chapters: vec![
            Chapter { start_ms: 0, label: "Intro".into() },
            Chapter { start_ms: 1500, label: "Title".into() },
        ],
        duration_ms: 1000,
    };
    let err = write_chapter_track(&track).unwrap_err();
    assert!(err.contains("before its last chapter starts"), "{err}");
    // A track that ends where it starts is refused.
    let zero = ChapterTrack {
        chapters: vec![Chapter {
            start_ms: 0,
            label: "Intro".into(),
        }],
        duration_ms: 0,
    };
    assert!(write_chapter_track(&zero).is_err());
    // A sample with no duration is refused on the way back in.
    {
        let mut body = vec![0, 0, 0, 1];
        body.extend_from_slice(&10_000_000u64.to_be_bytes());
        body.extend_from_slice(&0u64.to_be_bytes());
        body.extend_from_slice(&0u64.to_be_bytes());
        body.extend_from_slice(&5u32.to_be_bytes());
        body.extend_from_slice(b"Intro");
        assert!(parse_chapter_track(&full_box(b"ctra", 0, 0, &body)).is_err());
    }
    // A sample that runs past the end of the track is refused.
    {
        let mut body = vec![0, 0, 0, 1];
        body.extend_from_slice(&10_000_000u64.to_be_bytes());
        body.extend_from_slice(&0u64.to_be_bytes());
        body.extend_from_slice(&20_000_000u64.to_be_bytes());
        body.extend_from_slice(&5u32.to_be_bytes());
        body.extend_from_slice(b"Intro");
        assert!(parse_chapter_track(&full_box(b"ctra", 0, 0, &body)).is_err());
    }
    // Samples that do not advance are refused.
    {
        let mut body = vec![0, 0, 0, 2];
        body.extend_from_slice(&20_000_000u64.to_be_bytes());
        body.extend_from_slice(&0u64.to_be_bytes());
        body.extend_from_slice(&5_000_000u64.to_be_bytes());
        body.extend_from_slice(&5u32.to_be_bytes());
        body.extend_from_slice(b"Intro");
        body.extend_from_slice(&0u64.to_be_bytes());
        body.extend_from_slice(&5_000_000u64.to_be_bytes());
        body.extend_from_slice(&5u32.to_be_bytes());
        body.extend_from_slice(b"Title");
        assert!(parse_chapter_track(&full_box(b"ctra", 0, 0, &body)).is_err());
    }
    // A label that names the machine is refused.
    {
        let mut body = vec![0, 0, 0, 1];
        body.extend_from_slice(&10_000_000u64.to_be_bytes());
        body.extend_from_slice(&0u64.to_be_bytes());
        body.extend_from_slice(&10_000_000u64.to_be_bytes());
        body.extend_from_slice(&11u32.to_be_bytes());
        body.extend_from_slice(b"user@hosting");
        assert!(parse_chapter_track(&full_box(b"ctra", 0, 0, &body)).is_err());
    }
}

#[test]
fn the_track_name_round_trips() {
    let bytes = write_track_name("Episode One").unwrap();
    // Pin the layout independently: the item box wrapping a data box that
    // carries the reserved word and the name in UTF-8, flagged as text -
    // exactly the shape the product's MP4 writer emits.
    let mut data_body = vec![0, 0, 0, 0];
    data_body.extend_from_slice(b"Episode One");
    assert_eq!(
        bytes,
        plain_box(b"\xa9nam", &full_box(b"data", 0, 1, &data_body))
    );
    assert_eq!(parse_track_name(&bytes).unwrap(), "Episode One");
    // The empty name round-trips.
    let bytes = write_track_name("").unwrap();
    assert_eq!(parse_track_name(&bytes).unwrap(), "");
    // A long name carries at full length.
    let long = "x".repeat(300);
    let bytes = write_track_name(&long).unwrap();
    assert_eq!(parse_track_name(&bytes).unwrap(), long);
    // A label that names a tool, a user or a host is refused.
    for name in [
        "shawn@workstation",
        "C:\\Users\\shawn\\clip",
        "Disc Library",
        "x264 encode",
    ] {
        assert!(write_track_name(name).is_err(), "{name}");
    }
    // A hand-built name that slipped past the writer is refused on the
    // way back in.
    let mut dirty_body = vec![0, 0, 0, 0];
    dirty_body.extend_from_slice(b"x264");
    let dirty = plain_box(b"\xa9nam", &full_box(b"data", 0, 1, &dirty_body));
    let err = parse_track_name(&dirty).unwrap_err();
    assert!(err.contains("tool, host or user"), "{err}");
    // A data box that does not carry the text flag is refused.
    let mut plain_body = vec![0, 0, 0, 0];
    plain_body.extend_from_slice(b"Episode One");
    let binary = plain_box(b"\xa9nam", &full_box(b"data", 0, 0, &plain_body));
    let err = parse_track_name(&binary).unwrap_err();
    assert!(err.contains("text flag"), "{err}");
    // The wrong item type, and a truncated item, are refused.
    assert!(
        parse_track_name(&plain_box(
            b"namz",
            &full_box(b"data", 0, 1, &plain_body)
        ))
        .is_err()
    );
    let good = write_track_name("Episode One").unwrap();
    assert!(parse_track_name(&good[..8]).is_err());
}

#[test]
fn the_playback_only_verifier_catches_provenance() {
    verify_playback_only(&clean_stream()).expect("the clean stream carries no provenance");
    // The writing application, the geodata, the user identifier and the
    // comment box are all refused, at the top level and nested.
    for tag in [
        b"\xa9too",
        b"\xa9xyz",
        b"\xa9enc",
        b"\xa9day",
        b"\xa9cmt",
        b"\xa9des",
        b"loci",
        b"gps ",
        b"uuid",
        b"c2pa",
    ] {
        let err = verify_playback_only(&plain_box(tag, b"provenance")).unwrap_err();
        assert!(err.contains("forbidden provenance box"), "{err}");
        let nested = plain_box(b"moov", &plain_box(b"udta", &plain_box(tag, b"provenance")));
        assert!(
            verify_playback_only(&nested).is_err(),
            "{}",
            String::from_utf8_lossy(tag)
        );
    }
    // A tool fingerprint in a name the writers would have refused is
    // caught by the byte scan.
    let mut smuggled_body = vec![0, 0, 0, 0];
    smuggled_body.extend_from_slice(b"x264");
    let smuggled = plain_box(b"\xa9nam", &full_box(b"data", 0, 1, &smuggled_body));
    let err = verify_playback_only(&smuggled).unwrap_err();
    assert!(err.contains("x264"), "{err}");
    let mut lavf_body = vec![0, 0, 0, 0];
    lavf_body.extend_from_slice(b"Lavf");
    let lavf = plain_box(b"\xa9nam", &full_box(b"data", 0, 1, &lavf_body));
    assert!(verify_playback_only(&lavf).is_err());
    // A clean name nested in a movie container still passes.
    let clean = plain_box(
        b"moov",
        &plain_box(b"udta", &write_track_name("Episode One").unwrap()),
    );
    verify_playback_only(&clean).expect("nested clean atoms pass");
    // The forbidden sets match the product's metadata rule exactly.
    assert_eq!(
        interchange_atoms::FORBIDDEN_PROVENANCE_STRINGS,
        metadata::FORBIDDEN_STRINGS
    );
    assert_eq!(
        interchange_atoms::FORBIDDEN_PROVENANCE_BOXES,
        metadata::FORBIDDEN_MP4_BOXES
    );
}

#[test]
fn the_product_metadata_gate_accepts_the_atom_stream() {
    // The atoms survive the product's own byte gate, both bare and inside
    // a movie.
    metadata::verify_clean_metadata(&clean_stream())
        .expect("the atom stream carries no provenance");
    // A movie header with zero creation and modification times.
    let mvhd = vec![0u8; 12];
    let mut moov = plain_box(b"mvhd", &mvhd);
    moov.extend_from_slice(&write_track_name("Episode One").unwrap());
    let mut file = plain_box(b"ftyp", b"isom\x00\x00\x02\x00isomiso2");
    file.extend_from_slice(&plain_box(b"moov", &moov));
    metadata::verify_clean_metadata(&file).expect("a movie of clean atoms passes");
    verify_playback_only(&file).expect("and the atoms pass their own gate");
    // The same movie with a writing-application box fails both gates.
    let mut dirty_moov = plain_box(b"mvhd", &mvhd);
    dirty_moov.extend_from_slice(&plain_box(b"\xa9too", b"the writing application"));
    let mut dirty = plain_box(b"ftyp", b"isom\x00\x00\x02\x00isomiso2");
    dirty.extend_from_slice(&plain_box(b"moov", &dirty_moov));
    let err = metadata::verify_clean_metadata(&dirty).unwrap_err();
    assert!(err.contains("too"), "{err}");
    assert!(verify_playback_only(&dirty).is_err());
}

#[test]
fn field_order_and_clean_aperture_round_trip() {
    for order in [
        FieldOrder { fields: 1, detail: 0 },
        FieldOrder { fields: 2, detail: 9 },
        FieldOrder { fields: 2, detail: 14 },
    ] {
        let bytes = write_field_order(&order).unwrap();
        assert_eq!(parse_field_order(&bytes).unwrap(), order);
    }
    let clap = CleanAperture {
        width: (1920, 1),
        height: (1080, 1),
        horizontal_offset: (0, 1),
        vertical_offset: (0, 1),
    };
    let bytes = write_clean_aperture(&clap).unwrap();
    assert_eq!(parse_clean_aperture(&bytes).unwrap(), clap);
}

#[test]
fn markers_reel_name_and_language_round_trip() {
    let markers = vec![
        Marker {
            start_ms: 0,
            duration_ms: 500,
            name: "Intro Slate".into(),
            note: "Color bars".into(),
            color: "green".into(),
        },
        Marker {
            start_ms: 4_250,
            duration_ms: 0,
            name: "Cue One".into(),
            note: "Sync point".into(),
            color: "blue".into(),
        },
    ];
    let marker_bytes = write_markers(&markers).unwrap();
    assert_eq!(parse_markers(&marker_bytes).unwrap(), markers);

    let reel_bytes = write_reel_name("REEL_001A").unwrap();
    assert_eq!(parse_reel_name(&reel_bytes).unwrap(), "REEL_001A");

    let eng = parse_language_code("en").unwrap();
    assert_eq!(eng, *b"eng");
    assert_eq!(format_language_code(&eng), "eng");
    let packed = pack_iso639_2(&eng);
    assert_eq!(unpack_iso639_2(packed), eng);
    let lang_bytes = write_language_tag(&eng).unwrap();
    assert_eq!(parse_language_tag(&lang_bytes).unwrap(), eng);
}

#[test]
fn xmp_edl_and_mxf_interchange_round_trip_cleanly() {
    let mut meta = InterchangeMetadata {
        pixel_aspect_ratio: Some(PixelAspectRatio { h_spacing: 4, v_spacing: 3 }),
        colour: Some(ColourMetadata::bt709()),
        field_order: Some(FieldOrder { fields: 1, detail: 0 }),
        clean_aperture: Some(CleanAperture {
            width: (1920, 1),
            height: (1080, 1),
            horizontal_offset: (0, 1),
            vertical_offset: (0, 1),
        }),
        timecode: Some(TimecodeDescription {
            timecode: Timecode {
                hours: 1,
                minutes: 2,
                seconds: 3,
                frames: 4,
                drop_frame: true,
            },
            rate: FrameRate::Fps2997,
        }),
        chapters: vec![
            Chapter { start_ms: 0, label: "Opening".into() },
            Chapter { start_ms: 5000, label: "Act One".into() },
        ],
        chapter_duration_ms: Some(15_000),
        track_name: Some("Master Edit".into()),
        reel_name: Some("REEL_A01".into()),
        language: Some(*b"eng"),
        markers: vec![Marker {
            start_ms: 2500,
            duration_ms: 1000,
            name: "Beat".into(),
            note: "Check focus".into(),
            color: "yellow".into(),
        }],
    };
    meta.validate().expect("valid interchange metadata");
    assert!(!meta.is_empty());

    // XMP packet and QuickTime XMP_ box round-trip.
    let xmp = write_xmp_packet(&meta).unwrap();
    let parsed_xmp = parse_xmp_packet(&xmp).unwrap();
    assert_eq!(parsed_xmp.track_name, meta.track_name);
    assert_eq!(parsed_xmp.reel_name, meta.reel_name);
    assert_eq!(parsed_xmp.language, meta.language);
    assert_eq!(parsed_xmp.timecode, meta.timecode);
    assert_eq!(parsed_xmp.markers, meta.markers);
    let xmp_box = write_xmp_box(&meta).unwrap();
    verify_playback_only(&xmp_box).unwrap();
    metadata::verify_clean_metadata(&xmp_box).unwrap();
    assert_eq!(parse_xmp_box(&xmp_box).unwrap().reel_name, meta.reel_name);

    // CMX 3600 EDL round-trip.
    let edl = write_edl_metadata(&meta).unwrap();
    let parsed_edl = parse_edl_metadata(&edl).unwrap();
    assert_eq!(parsed_edl.track_name, meta.track_name);
    assert_eq!(parsed_edl.reel_name, meta.reel_name);
    assert_eq!(parsed_edl.language, meta.language);
    assert_eq!(parsed_edl.timecode, meta.timecode);
    assert_eq!(parsed_edl.markers.len(), 1);

    // SMPTE 377M MXF KLV round-trip.
    let mxf = write_mxf_interchange(&meta).unwrap();
    let parsed_mxf = parse_mxf_interchange(&mxf).unwrap();
    assert_eq!(parsed_mxf.track_name, meta.track_name);
    assert_eq!(parsed_mxf.reel_name, meta.reel_name);
    assert_eq!(parsed_mxf.language, meta.language);
    assert_eq!(parsed_mxf.timecode, meta.timecode);
    assert_eq!(parsed_mxf.markers, meta.markers);

    // merge_missing fills absent fields without overwriting existing ones.
    let mut partial = InterchangeMetadata {
        reel_name: Some("KEEP_ME".into()),
        ..Default::default()
    };
    partial.merge_missing(&meta);
    assert_eq!(partial.reel_name.as_deref(), Some("KEEP_ME"));
    assert_eq!(partial.track_name, meta.track_name);
    assert_eq!(partial.language, meta.language);

    // MP4 container read/write round-trip preserves media bytes and passes both gates.
    let mdat_payload = b"REAL_SAMPLE_PAYLOAD_BYTES_123456";
    let ftyp = plain_box(b"ftyp", b"isom\x00\x00\x02\x00isomiso2");
    let mdat = plain_box(b"mdat", mdat_payload);
    let mdat_data_offset = (ftyp.len() + 8) as u32;
    let mut stco_body = vec![0u8; 4]; // version/flags
    stco_body.extend_from_slice(&1u32.to_be_bytes());
    stco_body.extend_from_slice(&mdat_data_offset.to_be_bytes());
    let stco = plain_box(b"stco", &stco_body);
    let mut avc1_body = vec![0u8; 78];
    avc1_body[24..26].copy_from_slice(&64u16.to_be_bytes());
    avc1_body[26..28].copy_from_slice(&32u16.to_be_bytes());
    let avc1 = plain_box(b"avc1", &avc1_body);
    let mut stsd_body = vec![0u8; 4];
    stsd_body.extend_from_slice(&1u32.to_be_bytes());
    stsd_body.extend_from_slice(&avc1);
    let stsd = plain_box(b"stsd", &stsd_body);
    let mut stbl_body = Vec::new();
    stbl_body.extend_from_slice(&stsd);
    stbl_body.extend_from_slice(&stco);
    let minf = plain_box(b"minf", &plain_box(b"stbl", &stbl_body));
    let mdhd = plain_box(b"mdhd", &vec![0u8; 24]);
    let mut mdia_body = Vec::new();
    mdia_body.extend_from_slice(&mdhd);
    mdia_body.extend_from_slice(&minf);
    let trak = plain_box(b"trak", &plain_box(b"mdia", &mdia_body));
    let mut moov_body = plain_box(b"mvhd", &vec![0u8; 100]);
    moov_body.extend_from_slice(&trak);
    let mut container = Vec::new();
    container.extend_from_slice(&ftyp);
    container.extend_from_slice(&mdat);
    container.extend_from_slice(&plain_box(b"moov", &moov_body));

    meta.chapter_duration_ms = Some(15_000);
    let rewritten = write_mp4_interchange(&container, &meta, true).unwrap();
    verify_playback_only(&rewritten).unwrap();
    metadata::verify_clean_metadata(&rewritten).unwrap();
    let round_tripped = read_mp4_interchange(&rewritten).unwrap();
    assert_eq!(round_tripped.pixel_aspect_ratio, meta.pixel_aspect_ratio);
    assert_eq!(round_tripped.colour, meta.colour);
    assert_eq!(round_tripped.field_order, meta.field_order);
    assert_eq!(round_tripped.clean_aperture, meta.clean_aperture);
    assert_eq!(round_tripped.timecode, meta.timecode);
    assert_eq!(round_tripped.chapters, meta.chapters);
    assert_eq!(round_tripped.track_name, meta.track_name);
    assert_eq!(round_tripped.reel_name, meta.reel_name);
    assert_eq!(round_tripped.language, meta.language);
    assert_eq!(round_tripped.markers, meta.markers);
}
