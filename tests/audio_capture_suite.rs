//! Checks for the multi-stream audio and radio capture suite.
//!
//! The suite is measured end to end: the default ninety-six kilohertz
//! twenty-four bit stereo shape, pulse-code modulation packing at every
//! supported depth, the MD5 digest against its published vectors, and full
//! render and parse round trips through the WAV, FLAC, ALAC-in-MP4, ADTS and
//! ID3v2 containers, including the structural pins on the MP4 box tree, the
//! ALAC cookie and the ADTS header bytes. The silence-split segmenter is
//! measured on voiced and silent runs at its thresholds, the metadata writers
//! are measured on their opt-in contract (a clean capture is byte-identical
//! to tagless output), the wish-list matcher on its scoring and tie-break,
//! the scheduler on its sixteen-stream default and its uncapped growth, and
//! the suite facade on its delegation. The module hygiene checks pin the
//! standard-library-only, no-unsafe-code contract.
//!
//! The module is included by path so it is tested standalone, exactly as it
//! ships, without the product's module tree.

#[path = "../src/audio_capture_suite.rs"]
mod audio_capture_suite;

use audio_capture_suite::{
    md5_digest, mp3_frame_length, pack_samples, parse_adts, parse_flac, parse_id3v2,
    parse_mp3_frame_header, parse_mp4, parse_mp4_tracks, parse_wav, render_adts, render_alac_mp4,
    render_alac_mp4_multi, render_flac, render_id3v2, render_wav, resample_interleaved,
    segment_boundaries, segment_silence, unpack_samples, AlacTrack, Artwork, AudioCaptureSuite,
    CaptureScheduler, CaptureStream, MetadataPolicy, SilenceSegmenter, SongMetadata, StreamFormat,
    WishEntry, WishMatcher, DEFAULT_BIT_DEPTH, DEFAULT_CHANNELS, DEFAULT_SAMPLE_RATE,
};

// ---------------------------------------------------------------------------
// Shared fixtures
// ---------------------------------------------------------------------------

/// A deterministic pseudo-random source in the twenty-four-bit range. Every
/// capture in these checks is built from a fixed seed, so a failure names
/// itself instead of drifting.
fn random_stereo(frames: usize) -> Vec<i32> {
    let mut left_state: u64 = 0x243F6A8885A308D3;
    let mut right_state: u64 = 0xB7E151628AED2A6B;
    let mut out = Vec::with_capacity(frames * 2);
    for _ in 0..frames {
        left_state = left_state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        right_state = right_state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        out.push(((left_state >> 32) as i32) >> 8);
        out.push(((right_state >> 32) as i32) >> 8);
    }
    out
}

/// A deterministic smooth stereo source: a low-passed random walk.
fn smooth_stereo(frames: usize) -> Vec<i32> {
    let mut state: u64 = 0x243F6A8885A308D3;
    let mut left: i64 = 0;
    let mut right: i64 = 0;
    let mut out = Vec::with_capacity(frames * 2);
    for _ in 0..frames {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let raw = ((state >> 33) as i64 % 8_388_608) - 4_194_304;
        left = (left * 3 + raw) / 4;
        right = (right * 3 - raw) / 4;
        out.push(left as i32);
        out.push(right as i32);
    }
    out
}

/// Formats a digest the way the published vectors are written.
fn md5_hex(digest: &[u8; 16]) -> String {
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

/// Finds one box inside a parent payload; the returned span is relative to
/// the parent, so callers re-slice the parent with it.
fn find_box(parent: &[u8], kind: &[u8; 4]) -> Option<(usize, usize)> {
    let mut pos = 0usize;
    while pos + 8 <= parent.len() {
        let size =
            u32::from_be_bytes([parent[pos], parent[pos + 1], parent[pos + 2], parent[pos + 3]])
                as usize;
        if size < 8 || pos + size > parent.len() {
            return None;
        }
        if &parent[pos + 4..pos + 8] == kind {
            return Some((pos + 8, pos + size));
        }
        pos += size;
    }
    None
}

/// Re-slices a parent with a span returned by [`find_box`].
fn sub<'a>(bytes: &'a [u8], span: (usize, usize)) -> &'a [u8] {
    &bytes[span.0..span.1]
}

/// Walks the movie chain down to the sample description box. Every level
/// re-slices its own parent because a span from [`find_box`] is relative to
/// the slice it was searched in, not to the outermost buffer.
fn stsd_payload(bytes: &[u8]) -> &[u8] {
    let moov = find_box(bytes, b"moov").expect("a movie box");
    let moov_body = sub(bytes, moov);
    let trak = find_box(moov_body, b"trak").expect("a track box");
    let trak_body = sub(moov_body, trak);
    let mdia = find_box(trak_body, b"mdia").expect("a media box");
    let mdia_body = sub(trak_body, mdia);
    let minf = find_box(mdia_body, b"minf").expect("a media information box");
    let minf_body = sub(mdia_body, minf);
    let stbl = find_box(minf_body, b"stbl").expect("a sample table box");
    let stbl_body = sub(minf_body, stbl);
    let stsd = find_box(stbl_body, b"stsd").expect("a sample description box");
    sub(stbl_body, stsd)
}

/// Extracts the thirty-six byte ALAC cookie from a rendered MP4.
fn alac_cookie(bytes: &[u8]) -> [u8; 36] {
    let stsd = stsd_payload(bytes);
    // The sample description payload carries a version and an entry count
    // before the single entry box.
    assert!(stsd.len() >= 16, "the sample description is too small");
    let entry = &stsd[8..];
    let entry_size =
        u32::from_be_bytes([entry[0], entry[1], entry[2], entry[3]]) as usize;
    assert_eq!(&entry[4..8], b"alac", "the sample entry is not ALAC");
    assert!(entry.len() >= entry_size, "the sample entry overruns");
    // The entry body carries an eight-byte preamble, sixteen shape bytes and
    // the rate field before the cookie.
    let cookie_at = 8 + 28;
    let mut cookie = [0u8; 36];
    cookie.copy_from_slice(&entry[cookie_at..cookie_at + 36]);
    cookie
}

fn sample_song() -> SongMetadata {
    SongMetadata {
        title: "Night Watch".to_string(),
        artist: "Blue Note Trio".to_string(),
        album: "After Hours".to_string(),
        lyrics: Some("First verse\nSecond verse".to_string()),
        artwork: Some(Artwork {
            mime: "image/png".to_string(),
            width: 320,
            height: 240,
            bytes: vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 7, 8, 9],
        }),
    }
}

// ---------------------------------------------------------------------------
// Capture format
// ---------------------------------------------------------------------------

#[test]
fn the_default_capture_format_is_ninety_six_kilohertz_stereo_twenty_four_bit() {
    assert_eq!(DEFAULT_SAMPLE_RATE, 96_000);
    assert_eq!(DEFAULT_CHANNELS, 2);
    assert_eq!(DEFAULT_BIT_DEPTH, 24);

    let format = StreamFormat::default();
    assert_eq!(format, StreamFormat::new(96_000, 2, 24));
    assert_eq!(format.sample_rate, 96_000);
    assert_eq!(format.channels, 2);
    assert_eq!(format.bit_depth, 24);
    assert_eq!(format.bytes_per_sample(), 3);
    assert_eq!(format.frame_bytes(), 6);
    assert_eq!(format.full_scale(), 8_388_608);
    assert!(format.validate().is_ok());
}

#[test]
fn stream_formats_reject_out_of_range_shapes() {
    // A zero sample rate.
    assert!(StreamFormat::new(0, 2, 24).validate().is_err());
    // No channels.
    assert!(StreamFormat::new(96_000, 0, 24).validate().is_err());
    // More channels than the eight-channel ceiling.
    assert!(StreamFormat::new(96_000, 9, 24).validate().is_err());
    // Eight channels and thirty-two bit depth are inside the range.
    assert!(StreamFormat::new(96_000, 8, 32).validate().is_ok());
    // Depths outside the supported span.
    assert!(StreamFormat::new(96_000, 2, 7).validate().is_err());
    assert!(StreamFormat::new(96_000, 2, 33).validate().is_err());
}

#[test]
#[should_panic(expected = "invalid stream format")]
fn the_renderers_refuse_an_invalid_stream_format() {
    let broken = StreamFormat::new(0, 2, 24);
    render_flac(&broken, &[0; 8], &MetadataPolicy::disabled(), None);
}

// ---------------------------------------------------------------------------
// Pulse-code modulation packing
// ---------------------------------------------------------------------------

#[test]
fn pcm_packing_round_trips_at_every_supported_depth() {
    for depth in [8u8, 16, 24, 32] {
        let samples: Vec<i32> = vec![
            0,
            1,
            -1,
            127,
            -128,
            32_767,
            -32_768,
            8_388_607,
            -8_388_608,
            2_147_483_647,
            -2_147_483_648,
            12_345,
        ];
        let packed = pack_samples(depth, &samples);
        // Eight-bit samples store as unsigned with a one-twenty-eight offset,
        // and every out-of-range value clamps to the depth extremes.
        if depth == 8 {
            assert_eq!(
                packed,
                vec![128, 129, 127, 255, 0, 255, 0, 255, 0, 255, 0, 255]
            );
        }
        let unpacked = unpack_samples(depth, &packed);
        let half = 1i64 << (depth - 1);
        let expected: Vec<i32> = samples
            .iter()
            .map(|&s| (s as i64).clamp(-half, half - 1) as i32)
            .collect();
        assert_eq!(unpacked, expected, "round trip at {depth}-bit depth");
    }
}

#[test]
fn pcm_packing_clamps_out_of_range_samples() {
    // A value beyond the sixteen-bit range clamps to the extremes.
    let packed = pack_samples(16, &[100_000, -100_000]);
    assert_eq!(unpack_samples(16, &packed), vec![32_767, -32_768]);
    // A value beyond the twenty-four-bit range clamps likewise.
    let packed = pack_samples(24, &[20_000_000, -20_000_000]);
    assert_eq!(unpack_samples(24, &packed), vec![8_388_607, -8_388_608]);
}

// ---------------------------------------------------------------------------
// Digest
// ---------------------------------------------------------------------------

#[test]
fn the_md5_implementation_matches_the_known_vectors() {
    let vectors: Vec<(&[u8], &str)> = vec![
        (b"", "d41d8cd98f00b204e9800998ecf8427e"),
        (b"a", "0cc175b9c0f1b6a831c399e269772661"),
        (b"abc", "900150983cd24fb0d6963f7d28e17f72"),
        (b"message digest", "f96b697d7cb7938d525a2f31aaf161d0"),
        (
            b"abcdefghijklmnopqrstuvwxyz",
            "c3fcd3d76192e4007dfb496cca67e13b",
        ),
    ];
    for (input, expected) in vectors {
        assert_eq!(md5_hex(&md5_digest(input)), expected, "digest of {input:?}");
    }
}

// ---------------------------------------------------------------------------
// WAV container
// ---------------------------------------------------------------------------

#[test]
fn the_wav_renderer_writes_a_valid_extensible_wave_header() {
    let format = StreamFormat::default();
    let pcm = vec![0xABu8; 24];
    let wav = render_wav(&format, &pcm);

    // The riff header: identifier, chunk size and wave form.
    assert_eq!(&wav[0..4], b"RIFF");
    assert_eq!(u32::from_le_bytes([wav[4], wav[5], wav[6], wav[7]]), 60 + 24);
    assert_eq!(&wav[8..12], b"WAVE");

    // The format chunk: a forty-byte extensible payload.
    assert_eq!(&wav[12..16], b"fmt ");
    assert_eq!(u32::from_le_bytes([wav[16], wav[17], wav[18], wav[19]]), 40);
    assert_eq!(u16::from_le_bytes([wav[20], wav[21]]), 0xfffe);
    assert_eq!(u16::from_le_bytes([wav[22], wav[23]]), 2); // channels
    assert_eq!(u32::from_le_bytes([wav[24], wav[25], wav[26], wav[27]]), 96_000);
    assert_eq!(
        u32::from_le_bytes([wav[28], wav[29], wav[30], wav[31]]),
        96_000 * 2 * 24 / 8 // average bytes per second
    );
    assert_eq!(u16::from_le_bytes([wav[32], wav[33]]), 6); // block align
    assert_eq!(u16::from_le_bytes([wav[34], wav[35]]), 24); // bits per sample
    assert_eq!(u16::from_le_bytes([wav[36], wav[37]]), 22); // extension size
    assert_eq!(u16::from_le_bytes([wav[38], wav[39]]), 24); // valid bits
    assert_eq!(u32::from_le_bytes([wav[40], wav[41], wav[42], wav[43]]), 3); // stereo mask
    assert_eq!(
        &wav[44..60],
        &[0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38,
          0x9b, 0x71]
    );

    // The data chunk carries the payload unchanged.
    assert_eq!(&wav[60..64], b"data");
    assert_eq!(u32::from_le_bytes([wav[64], wav[65], wav[66], wav[67]]), 24);
    assert_eq!(&wav[68..92], &pcm);
    assert_eq!(wav.len(), 92);
}

#[test]
fn wav_round_trips_ninety_six_kilohertz_stereo_pcm() {
    let samples = random_stereo(1_000);
    let format = StreamFormat::default();
    let wav = render_wav(&format, &pack_samples(format.bit_depth, &samples));
    let parsed = parse_wav(&wav).expect("the rendered wave parses");
    assert_eq!(parsed.format, format);
    assert_eq!(parsed.samples, samples);

    // A sixteen-bit capture round-trips the same way.
    let format16 = StreamFormat::new(96_000, 2, 16);
    let samples16: Vec<i32> = samples.iter().map(|&s| s >> 8).collect();
    let wav16 = render_wav(&format16, &pack_samples(16, &samples16));
    let parsed16 = parse_wav(&wav16).expect("the sixteen-bit wave parses");
    assert_eq!(parsed16.format, format16);
    assert_eq!(parsed16.samples, samples16);
}

#[test]
fn wav_parsing_rejects_files_that_are_not_wave() {
    assert!(parse_wav(&[]).is_err());
    assert!(parse_wav(b"RIFFxxxxWAVEfmt ").is_err());
    assert!(parse_wav(b"XIFF....WAVE").is_err());
}

// ---------------------------------------------------------------------------
// FLAC container
// ---------------------------------------------------------------------------

#[test]
fn flac_round_trips_ninety_six_kilohertz_stereo_audio() {
    let format = StreamFormat::default();

    // Random twenty-four-bit audio exercises the Rice-coded residuals.
    let samples = random_stereo(5_000);
    let stream = render_flac(&format, &samples, &MetadataPolicy::disabled(), None);
    let parsed = parse_flac(&stream).expect("the rendered stream parses");
    assert_eq!(parsed.format, format);
    assert_eq!(parsed.samples, samples);
    assert!(parsed.md5_matches, "the stream checksum verifies");
    assert!(parsed.comments.is_empty());
    assert!(parsed.picture.is_none());

    // Smooth sixteen-bit audio exercises a different depth path.
    let format16 = StreamFormat::new(96_000, 2, 16);
    let samples16: Vec<i32> = smooth_stereo(3_000).iter().map(|&s| s >> 8).collect();
    let stream16 = render_flac(&format16, &samples16, &MetadataPolicy::disabled(), None);
    let parsed16 = parse_flac(&stream16).expect("the sixteen-bit stream parses");
    assert_eq!(parsed16.format, format16);
    assert_eq!(parsed16.samples, samples16);
    assert!(parsed16.md5_matches);

    // A constant block takes the constant subframe path.
    let quiet = vec![0i32; 200];
    let stream_quiet = render_flac(&format, &quiet, &MetadataPolicy::disabled(), None);
    let parsed_quiet = parse_flac(&stream_quiet).expect("the constant stream parses");
    assert_eq!(parsed_quiet.samples, quiet);
    assert!(parsed_quiet.md5_matches);
}

#[test]
fn flac_round_trips_an_uncommon_sample_rate() {
    // A rate outside the standard indicator table travels in the frame
    // header extension.
    let format = StreamFormat::new(12_345, 1, 16);
    let samples: Vec<i32> = (0..400).map(|i| (i as i32) * 37 - 7_400).collect();
    let stream = render_flac(&format, &samples, &MetadataPolicy::disabled(), None);
    let parsed = parse_flac(&stream).expect("the uncommon-rate stream parses");
    assert_eq!(parsed.format, format);
    assert_eq!(parsed.samples, samples);
    assert!(parsed.md5_matches);
}

#[test]
fn flac_parsing_rejects_streams_that_are_not_flac() {
    assert!(parse_flac(&[]).is_err());
    assert!(parse_flac(b"not a flac stream at all").is_err());
}

#[test]
fn flac_metadata_is_written_only_when_the_policy_selects_it() {
    let format = StreamFormat::default();
    let samples = smooth_stereo(1_000);
    let song = sample_song();

    // With the policy enabled the comments and the picture are written.
    let tagged = render_flac(&format, &samples, &MetadataPolicy::enabled(), Some(&song));
    let parsed = parse_flac(&tagged).expect("the tagged stream parses");
    assert_eq!(
        parsed.comments,
        vec![
            ("TITLE".to_string(), "Night Watch".to_string()),
            ("ARTIST".to_string(), "Blue Note Trio".to_string()),
            ("ALBUM".to_string(), "After Hours".to_string()),
            ("LYRICS".to_string(), "First verse\nSecond verse".to_string()),
        ]
    );
    let picture = parsed.picture.expect("the tagged stream carries artwork");
    assert_eq!(picture.mime, "image/png");
    assert_eq!(picture.width, 320);
    assert_eq!(picture.height, 240);
    assert_eq!(picture.bytes, song.artwork.as_ref().unwrap().bytes);
    assert_eq!(parsed.samples, samples);
    assert!(parsed.md5_matches);

    // With the policy disabled the tagged output is byte-identical to the
    // clean output, even when a song is supplied.
    let clean = render_flac(&format, &samples, &MetadataPolicy::disabled(), None);
    let clean_with_song = render_flac(&format, &samples, &MetadataPolicy::disabled(), Some(&song));
    assert_eq!(clean_with_song, clean, "a clean capture carries no metadata");
    let parsed_clean = parse_flac(&clean).expect("the clean stream parses");
    assert!(parsed_clean.comments.is_empty());
    assert!(parsed_clean.picture.is_none());

    // An enabled policy with no song writes nothing either.
    let enabled_without_song = render_flac(&format, &samples, &MetadataPolicy::enabled(), None);
    assert_eq!(enabled_without_song, clean);
}

// ---------------------------------------------------------------------------
// MP4 container with ALAC
// ---------------------------------------------------------------------------

#[test]
fn mp4_alac_round_trips_ninety_six_kilohertz_stereo_audio() {
    let format = StreamFormat::default();

    // One full ALAC frame of random twenty-four-bit stereo.
    let samples = random_stereo(4_096);
    let mp4 = render_alac_mp4(&format, &samples, &MetadataPolicy::disabled(), None);
    let parsed = parse_mp4(&mp4).expect("the rendered movie parses");
    assert_eq!(parsed.format, format);
    assert_eq!(parsed.samples, samples);
    assert!(parsed.comments.is_empty());
    assert!(parsed.picture.is_none());

    // Smooth audio across a frame boundary.
    let multi = smooth_stereo(5_000);
    let mp4_multi = render_alac_mp4(&format, &multi, &MetadataPolicy::disabled(), None);
    let parsed_multi = parse_mp4(&mp4_multi).expect("the multi-frame movie parses");
    assert_eq!(parsed_multi.samples, multi);

    // A sixteen-bit capture round-trips the same way.
    let format16 = StreamFormat::new(96_000, 2, 16);
    let samples16: Vec<i32> = smooth_stereo(2_000).iter().map(|&s| s >> 8).collect();
    let mp4_16 = render_alac_mp4(&format16, &samples16, &MetadataPolicy::disabled(), None);
    let parsed_16 = parse_mp4(&mp4_16).expect("the sixteen-bit movie parses");
    assert_eq!(parsed_16.format, format16);
    assert_eq!(parsed_16.samples, samples16);
}

#[test]
fn the_mp4_file_carries_the_expected_box_tree_and_alac_cookie() {
    let format = StreamFormat::default();
    let samples = random_stereo(4_096);
    let mp4 = render_alac_mp4(&format, &samples, &MetadataPolicy::disabled(), None);

    // The top-level boxes.
    let ftyp = find_box(&mp4, b"ftyp").expect("a file type box");
    let moov = find_box(&mp4, b"moov").expect("a movie box");
    let mdat = find_box(&mp4, b"mdat").expect("a media data box");
    assert_eq!(&mp4[ftyp.0..ftyp.0 + 4], b"mp42");
    assert!(moov.1 <= mdat.0, "the movie box precedes the media data");

    // The movie chain down to the sample table. Every level re-slices its
    // own parent because a span is relative to the slice it was searched in.
    let moov_body = sub(&mp4, moov);
    let trak = find_box(moov_body, b"trak").expect("a track box");
    let trak_body = sub(moov_body, trak);
    let mdia = find_box(trak_body, b"mdia").expect("a media box");
    let mdia_body = sub(trak_body, mdia);
    let minf = find_box(mdia_body, b"minf").expect("a media information box");
    let minf_body = sub(mdia_body, minf);
    let stbl = find_box(minf_body, b"stbl").expect("a sample table box");
    let stbl_body = sub(minf_body, stbl);
    let _stsd = find_box(stbl_body, b"stsd").expect("a sample description box");

    // The media header: the timescale is the sample rate and the duration
    // counts samples.
    let mdhd = find_box(mdia_body, b"mdhd").expect("a media header box");
    let mdhd_payload = sub(mdia_body, mdhd);
    let timescale = u32::from_be_bytes([
        mdhd_payload[12],
        mdhd_payload[13],
        mdhd_payload[14],
        mdhd_payload[15],
    ]);
    let duration = u32::from_be_bytes([
        mdhd_payload[16],
        mdhd_payload[17],
        mdhd_payload[18],
        mdhd_payload[19],
    ]);
    assert_eq!(timescale, 96_000);
    assert_eq!(duration, 4_096);

    // The ALAC cookie inside the sample description entry.
    let cookie = alac_cookie(&mp4);
    assert_eq!(u32::from_be_bytes([cookie[0], cookie[1], cookie[2], cookie[3]]), 36);
    assert_eq!(&cookie[4..8], b"alac");
    assert_eq!(
        u32::from_be_bytes([cookie[12], cookie[13], cookie[14], cookie[15]]),
        4_096 // samples per frame
    );
    assert_eq!(cookie[17], 24); // sample size
    assert_eq!(cookie[18], 40); // history multiplier
    assert_eq!(cookie[19], 10); // initial history
    assert_eq!(cookie[20], 14); // Rice limit
    assert_eq!(cookie[21], 2); // channels
    assert_eq!(
        u32::from_be_bytes([cookie[32], cookie[33], cookie[34], cookie[35]]),
        96_000
    );

    // The chunk offset points at the media data payload.
    let stco = find_box(stbl_body, b"stco").expect("a chunk offset box");
    let stco_payload = sub(stbl_body, stco);
    let chunk_offset =
        u32::from_be_bytes([stco_payload[8], stco_payload[9], stco_payload[10], stco_payload[11]]);
    assert_eq!(chunk_offset as usize, mdat.0);
}

#[test]
fn mp4_parsing_rejects_files_without_a_movie() {
    assert!(parse_mp4(&[]).is_err());
    assert!(parse_mp4(b"not an mp4 file at all!!").is_err());
}

#[test]
fn mp4_metadata_is_written_only_when_the_policy_selects_it() {
    let format = StreamFormat::default();
    let samples = smooth_stereo(1_000);
    let song = sample_song();

    // With the policy enabled the comments and the picture are written, and
    // the audio still decodes: the chunk offset patch accounts for the user
    // data box.
    let tagged = render_alac_mp4(&format, &samples, &MetadataPolicy::enabled(), Some(&song));
    let parsed = parse_mp4(&tagged).expect("the tagged movie parses");
    assert_eq!(parsed.samples, samples);
    assert_eq!(
        parsed.comments,
        vec![
            ("TITLE".to_string(), "Night Watch".to_string()),
            ("ARTIST".to_string(), "Blue Note Trio".to_string()),
            ("ALBUM".to_string(), "After Hours".to_string()),
        ]
    );
    let picture = parsed.picture.expect("the tagged movie carries artwork");
    assert_eq!(picture.mime, "image/png");
    assert_eq!(picture.bytes, song.artwork.as_ref().unwrap().bytes);

    // The user data box hangs inside the track box. Each level re-slices its
    // own parent because a span is relative to the slice it was searched in.
    let moov = find_box(&tagged, b"moov").expect("a movie box");
    let moov_body = sub(&tagged, moov);
    let trak = find_box(moov_body, b"trak").expect("a track box");
    let trak_body = sub(moov_body, trak);
    assert!(
        find_box(trak_body, b"udta").is_some(),
        "the tagged track carries a user data box"
    );

    // With the policy disabled the tagged output is byte-identical to the
    // clean output, even when a song is supplied, and no user data box is
    // written.
    let clean = render_alac_mp4(&format, &samples, &MetadataPolicy::disabled(), None);
    let clean_with_song =
        render_alac_mp4(&format, &samples, &MetadataPolicy::disabled(), Some(&song));
    assert_eq!(clean_with_song, clean, "a clean capture carries no metadata");
    let parsed_clean = parse_mp4(&clean).expect("the clean movie parses");
    assert!(parsed_clean.comments.is_empty());
    assert!(parsed_clean.picture.is_none());
    let clean_moov = find_box(&clean, b"moov").expect("a movie box");
    let clean_moov_body = sub(&clean, clean_moov);
    let clean_trak = find_box(clean_moov_body, b"trak").expect("a track box");
    let clean_trak_body = sub(clean_moov_body, clean_trak);
    assert!(
        find_box(clean_trak_body, b"udta").is_none(),
        "a clean track carries no user data box"
    );

    // An enabled policy with no song writes nothing either.
    let enabled_without_song = render_alac_mp4(&format, &samples, &MetadataPolicy::enabled(), None);
    assert_eq!(enabled_without_song, clean);
}

// ---------------------------------------------------------------------------
// Multi-track MP4
// ---------------------------------------------------------------------------

#[test]
fn a_multi_track_movie_round_trips_every_track() {
    let first_format = StreamFormat::default();
    let second_format = StreamFormat::new(48_000, 1, 16);
    let first_samples = smooth_stereo(1_000);
    let second_samples: Vec<i32> = (0..500).map(|frame| frame as i32 * 7).collect();
    let song = sample_song();

    let mp4 = render_alac_mp4_multi(
        &[
            AlacTrack {
                format: &first_format,
                samples: &first_samples,
                song: Some(&song),
            },
            AlacTrack {
                format: &second_format,
                samples: &second_samples,
                song: None,
            },
        ],
        &MetadataPolicy::enabled(),
    );

    // The top-level boxes hold, and the movie box precedes the media data.
    let ftyp = find_box(&mp4, b"ftyp").expect("a file type box");
    let moov = find_box(&mp4, b"moov").expect("a movie box");
    let mdat = find_box(&mp4, b"mdat").expect("a media data box");
    assert_eq!(&mp4[ftyp.0..ftyp.0 + 4], b"mp42");
    assert!(moov.1 <= mdat.0, "the movie box precedes the media data");

    // The movie carries one track box per entry.
    let moov_body = sub(&mp4, moov);
    let mut trak_count = 0usize;
    let mut pos = 0usize;
    while pos + 8 <= moov_body.len() {
        let size = u32::from_be_bytes([
            moov_body[pos],
            moov_body[pos + 1],
            moov_body[pos + 2],
            moov_body[pos + 3],
        ]) as usize;
        assert!(size >= 8 && pos + size <= moov_body.len(), "the box fits the movie");
        if &moov_body[pos + 4..pos + 8] == b"trak" {
            trak_count += 1;
        }
        pos += size;
    }
    assert_eq!(trak_count, 2, "one track box per entry");

    // Every track decodes back to its own shape and samples. The first
    // carries the metadata; the second stays clean.
    let tracks = parse_mp4_tracks(&mp4).expect("the multi-track movie parses");
    assert_eq!(tracks.len(), 2);
    assert_eq!(tracks[0].format, first_format);
    assert_eq!(tracks[0].samples, first_samples);
    assert_eq!(
        tracks[0].comments,
        vec![
            ("TITLE".to_string(), "Night Watch".to_string()),
            ("ARTIST".to_string(), "Blue Note Trio".to_string()),
            ("ALBUM".to_string(), "After Hours".to_string()),
        ]
    );
    let picture = tracks[0].picture.as_ref().expect("the tagged track carries artwork");
    assert_eq!(picture.mime, "image/png");
    assert_eq!(&picture.bytes, &song.artwork.as_ref().unwrap().bytes);
    assert_eq!(tracks[1].format, second_format);
    assert_eq!(tracks[1].samples, second_samples);
    assert!(tracks[1].comments.is_empty());
    assert!(tracks[1].picture.is_none());
}

#[test]
fn a_single_track_movie_is_byte_identical_to_the_single_track_renderer() {
    let format = StreamFormat::default();
    let samples = random_stereo(2_000);
    let song = sample_song();
    for policy in [MetadataPolicy::disabled(), MetadataPolicy::enabled()] {
        let single = render_alac_mp4(&format, &samples, &policy, Some(&song));
        let multi = render_alac_mp4_multi(
            &[AlacTrack {
                format: &format,
                samples: &samples,
                song: Some(&song),
            }],
            &policy,
        );
        assert_eq!(multi, single, "the multi-track renderer delegates");
    }
}

#[test]
fn the_facade_renders_multi_track_movies() {
    let suite = AudioCaptureSuite::default();
    let format = StreamFormat::default();
    let samples = smooth_stereo(700);
    let mp4 = suite.render_alac_mp4_tracks(&[AlacTrack {
        format: &format,
        samples: &samples,
        song: None,
    }]);
    let parsed = parse_mp4_tracks(&mp4).expect("the facade movie parses");
    assert_eq!(parsed.len(), 1);
    assert_eq!(parsed[0].format, format);
    assert_eq!(parsed[0].samples, samples);
}

// ---------------------------------------------------------------------------
// ADTS framing
// ---------------------------------------------------------------------------

#[test]
fn adts_framing_round_trips_headers_and_payloads() {
    let first: &[u8] = &[0x11, 0x22, 0x33];
    let second: &[u8] = &[0xAA, 0xBB];
    let stream = render_adts(&[first, second], 96_000, 2).expect("the stream renders");

    // One seven-byte header per frame plus the payload: the exact header
    // bytes pin the AAC low-complexity profile, the ninety-six kilohertz
    // frequency index, the stereo layout and the frame lengths.
    assert_eq!(stream.len(), (7 + 3) + (7 + 2));
    assert_eq!(&stream[0..7], &[0xFF, 0xF1, 0x40, 0x80, 0x01, 0x5F, 0xFC]);
    assert_eq!(&stream[7..10], first);
    assert_eq!(
        &stream[10..17],
        &[0xFF, 0xF1, 0x40, 0x80, 0x01, 0x3F, 0xFC]
    );
    assert_eq!(&stream[17..19], second);

    // The stream parses back frame for frame.
    let frames = parse_adts(&stream).expect("the stream parses");
    assert_eq!(frames.len(), 2);
    for (frame, payload) in frames.iter().zip([first, second]) {
        assert_eq!(frame.object_type, 2); // AAC low complexity
        assert_eq!(frame.rate, 96_000);
        assert_eq!(frame.channels, 2);
        assert_eq!(frame.payload, payload);
    }

    // An empty stream parses as no frames.
    assert!(parse_adts(&[]).expect("an empty stream parses").is_empty());
}

#[test]
fn adts_framing_rejects_bad_rates_lengths_and_headers() {
    // A rate outside the frequency table.
    assert!(render_adts(&[&[0x01][..]], 44_101, 2).is_err());
    // A payload that overflows the thirteen-bit length field.
    let huge = vec![0x5Au8; 0x1FFF];
    assert!(render_adts(&[&huge[..]], 96_000, 2).is_err());
    let largest = vec![0x5Au8; 0x1FFF - 7];
    assert!(render_adts(&[&largest[..]], 96_000, 2).is_ok());

    // Garbage and truncation.
    assert!(parse_adts(b"garbage adts data here").is_err());
    let stream = render_adts(&[&[0x01, 0x02, 0x03][..]], 96_000, 2).expect("renders");
    assert!(parse_adts(&stream[..5]).is_err()); // truncated header
    assert!(parse_adts(&stream[..9]).is_err()); // truncated payload

    // A header whose frame length is shorter than its own header.
    let zero_length = [0xFFu8, 0xF1, 0x40, 0x80, 0x00, 0x1F, 0xFC];
    assert!(parse_adts(&zero_length).is_err());
}

// ---------------------------------------------------------------------------
// MP3 frame headers
// ---------------------------------------------------------------------------

#[test]
fn mp3_frame_headers_parse_for_every_supported_version() {
    // MPEG version one, layer three, one hundred twenty-eight kilobits,
    // forty-four point one kilohertz, stereo.
    let header = parse_mp3_frame_header(&[0xFF, 0xFB, 0x90, 0x00]).expect("parses");
    assert_eq!(header.mpeg_version, 1);
    assert_eq!(header.layer, 3);
    assert!(!header.protected);
    assert_eq!(header.bitrate, 128_000);
    assert_eq!(header.sample_rate, 44_100);
    assert!(!header.padded);
    assert_eq!(header.channels, 2);
    assert_eq!(mp3_frame_length(&header).expect("length"), 417);

    // The padding bit adds one byte.
    let padded = parse_mp3_frame_header(&[0xFF, 0xFB, 0x92, 0x00]).expect("parses");
    assert!(padded.padded);
    assert_eq!(mp3_frame_length(&padded).expect("length"), 418);

    // A cleared protection bit means a two-byte checksum follows.
    let protected = parse_mp3_frame_header(&[0xFF, 0xFA, 0x90, 0x00]).expect("parses");
    assert!(protected.protected);

    // MPEG version two, layer three, eighty kilobits, twenty-two point zero
    // five kilohertz.
    let version2 = parse_mp3_frame_header(&[0xFF, 0xF3, 0x90, 0x00]).expect("parses");
    assert_eq!(version2.mpeg_version, 2);
    assert_eq!(version2.bitrate, 80_000);
    assert_eq!(version2.sample_rate, 22_050);
    assert_eq!(mp3_frame_length(&version2).expect("length"), 261);

    // MPEG version twenty-five, layer three, eight kilohertz... ten point
    // one two five kilohertz sampling.
    let version25 = parse_mp3_frame_header(&[0xFF, 0xE3, 0x90, 0x00]).expect("parses");
    assert_eq!(version25.mpeg_version, 25);
    assert_eq!(version25.sample_rate, 11_025);
    assert_eq!(mp3_frame_length(&version25).expect("length"), 522);

    // A mono channel mode.
    let mono = parse_mp3_frame_header(&[0xFF, 0xFB, 0x90, 0xC0]).expect("parses");
    assert_eq!(mono.channels, 1);
}

#[test]
fn mp3_frame_headers_reject_malformed_frames() {
    // Too short for a header.
    assert!(parse_mp3_frame_header(&[0xFF, 0xFB, 0x90]).is_err());
    // No frame sync.
    assert!(parse_mp3_frame_header(&[0x00, 0x00, 0x00, 0x00]).is_err());
    // A reserved version.
    assert!(parse_mp3_frame_header(&[0xFF, 0xEB, 0x90, 0x00]).is_err());
    // A reserved layer.
    assert!(parse_mp3_frame_header(&[0xFF, 0xF9, 0x90, 0x00]).is_err());
    // A reserved sample rate index.
    assert!(parse_mp3_frame_header(&[0xFF, 0xFB, 0x9C, 0x00]).is_err());
    // A free-form bitrate carries no table value, so no frame length.
    let free = parse_mp3_frame_header(&[0xFF, 0xFB, 0x00, 0x00]).expect("parses");
    assert_eq!(free.bitrate, 0);
    assert!(mp3_frame_length(&free).is_err());
}

// ---------------------------------------------------------------------------
// Resampling
// ---------------------------------------------------------------------------

#[test]
fn resampling_preserves_the_source_grid_when_halving_and_doubling() {
    let format = StreamFormat::new(96_000, 2, 24);

    // Halving: every second source frame is kept exactly.
    let frames = 100usize;
    let samples: Vec<i32> = (0..(frames * 2) as i32).collect();
    let halved = resample_interleaved(&samples, &format, 48_000);
    assert_eq!(halved.len(), (frames / 2) * 2);
    for i in 0..frames / 2 {
        assert_eq!(halved[i * 2], samples[i * 4]);
        assert_eq!(halved[i * 2 + 1], samples[i * 4 + 1]);
    }

    // Doubling: every source frame appears on the even output grid and the
    // odd output frames interpolate halfway between neighbours.
    let samples: Vec<i32> = (0..20).map(|i| i * 1_000 - 10_000).collect();
    let doubled = resample_interleaved(&samples, &format, 192_000);
    assert_eq!(doubled.len(), 40);
    for k in 0..10 {
        assert_eq!(doubled[k * 4], samples[k * 2]);
        assert_eq!(doubled[k * 4 + 1], samples[k * 2 + 1]);
        let next = ((k + 1).min(9)) * 2;
        for c in 0..2 {
            let a = samples[k * 2 + c];
            let b = samples[next + c];
            let expected = a + ((b - a) * 8 >> 4);
            assert_eq!(doubled[k * 4 + 2 + c], expected);
        }
    }

    // The same rate is the identity.
    assert_eq!(resample_interleaved(&samples, &format, 96_000), samples);
    // Empty input stays empty.
    assert!(resample_interleaved(&[], &format, 48_000).is_empty());
}

// ---------------------------------------------------------------------------
// Silence-split segmentation
// ---------------------------------------------------------------------------

/// Builds interleaved stereo frames: `loud` voiced frames of one kilohertz,
/// `silent` zero frames, then `loud` more voiced frames.
fn voiced_silent_voiced(loud: usize, silent: usize) -> Vec<i32> {
    let mut out = Vec::new();
    for i in 0..loud + silent + loud {
        let voiced = i < loud || i >= loud + silent;
        out.push(if voiced { 1_000 } else { 0 });
        out.push(if voiced { -1_000 } else { 0 });
    }
    out
}

#[test]
fn silence_segmentation_splits_captures_at_long_silent_runs() {
    let segmenter = SilenceSegmenter::default();
    assert_eq!(segmenter.threshold, 64);
    assert_eq!(segmenter.min_silence_frames, 8);
    assert_eq!(segmenter.min_segment_frames, 1);

    // Two songs separated by ten silent frames split into two segments.
    let samples = voiced_silent_voiced(4, 10);
    let segments = segment_silence(&samples, 2, &segmenter);
    assert_eq!(segments.len(), 2);
    assert_eq!(segments[0], &samples[0..8]);
    assert_eq!(segments[1], &samples[28..36]);

    // A silence run shorter than the minimum forms no cut.
    let short = voiced_silent_voiced(4, 3);
    let segments = segment_silence(&short, 2, &segmenter);
    assert_eq!(segments.len(), 1);
    assert_eq!(segments[0], short);

    // Segments shorter than the minimum are dropped.
    let strict = SilenceSegmenter {
        min_segment_frames: 5,
        ..segmenter
    };
    assert!(segment_silence(&samples, 2, &strict).is_empty());

    // A silent run shorter than the silence minimum forms no cut either.
    let patient = SilenceSegmenter {
        min_silence_frames: 12,
        ..segmenter
    };
    let segments = segment_silence(&samples, 2, &patient);
    assert_eq!(segments.len(), 1);
    assert_eq!(segments[0], samples);

    // An all-silent capture and an empty capture yield nothing.
    let quiet = vec![0i32; 40];
    assert!(segment_silence(&quiet, 2, &segmenter).is_empty());
    assert!(segment_silence(&[], 2, &segmenter).is_empty());

    // A frame with one loud channel is voiced.
    let partial: Vec<i32> = (0..12).flat_map(|_| [1_000, 0]).collect();
    let segments = segment_silence(&partial, 2, &segmenter);
    assert_eq!(segments.len(), 1);
    assert_eq!(segments[0], partial);
}

#[test]
fn the_silence_threshold_is_inclusive() {
    let segmenter = SilenceSegmenter::default();

    // A mono capture whose silent frames sit exactly at the threshold is
    // silent; one sample above it is voiced.
    let mut at_threshold = Vec::new();
    for i in 0..16 {
        let voiced = i < 4 || i >= 12;
        at_threshold.push(if voiced { 500 } else { 64 });
    }
    let segments = segment_silence(&at_threshold, 1, &segmenter);
    assert_eq!(segments.len(), 2, "the threshold value counts as silence");

    let mut above_threshold = at_threshold.clone();
    for value in above_threshold.iter_mut().skip(4).take(8) {
        *value = 65;
    }
    let segments = segment_silence(&above_threshold, 1, &segmenter);
    assert_eq!(segments.len(), 1, "one above the threshold is voiced");
}

#[test]
fn the_segment_boundaries_agree_with_the_segmented_slices() {
    let segmenter = SilenceSegmenter::default();
    let samples = voiced_silent_voiced(4, 10);

    // The boundaries delimit exactly the slices the segmenter returns.
    let boundaries = segment_boundaries(&samples, 2, &segmenter);
    assert_eq!(boundaries, vec![(0, 4), (14, 18)]);
    let segments = segment_silence(&samples, 2, &segmenter);
    assert_eq!(boundaries.len(), segments.len());
    for &(start, end) in &boundaries {
        let segment = segments
            .iter()
            .find(|segment| segment.len() == (end - start) * 2)
            .expect("a segment for every boundary");
        assert!(samples[start * 2..end * 2]
            .iter()
            .zip(segment)
            .all(|(left, right)| left == right));
    }

    // A stricter minimum drops the same fragments on both paths.
    let strict = SilenceSegmenter {
        min_segment_frames: 5,
        ..segmenter
    };
    assert!(segment_boundaries(&samples, 2, &strict).is_empty());
    assert!(segment_silence(&samples, 2, &strict).is_empty());

    // An empty capture yields no boundaries.
    assert!(segment_boundaries(&[], 2, &segmenter).is_empty());
}

// ---------------------------------------------------------------------------
// Metadata policy
// ---------------------------------------------------------------------------

#[test]
fn the_metadata_policy_gates_metadata_selection() {
    // The default policy is off: a clean capture carries no metadata.
    assert_eq!(MetadataPolicy::default(), MetadataPolicy::disabled());
    let song = sample_song();

    assert!(MetadataPolicy::disabled().selected(None).is_none());
    assert!(MetadataPolicy::disabled().selected(Some(&song)).is_none());

    assert!(MetadataPolicy::enabled().selected(None).is_none());
    assert!(MetadataPolicy::enabled().selected(Some(&song)).is_some());
}

// ---------------------------------------------------------------------------
// ID3v2 tags
// ---------------------------------------------------------------------------

#[test]
fn id3v2_round_trips_the_full_song_metadata() {
    let song = sample_song();
    let tag = render_id3v2(&song);

    // The header: identifier, major version three, no revision, no flags and
    // a synchsafe body size.
    assert_eq!(&tag[0..3], b"ID3");
    assert_eq!(tag[3], 3);
    assert_eq!(tag[4], 0);
    assert_eq!(tag[5], 0);
    let size = ((u32::from(tag[6]) & 0x7F) << 21)
        | ((u32::from(tag[7]) & 0x7F) << 14)
        | ((u32::from(tag[8]) & 0x7F) << 7)
        | (u32::from(tag[9]) & 0x7F);
    assert_eq!(size as usize, tag.len() - 10);

    let parsed = parse_id3v2(&tag).expect("the tag parses");
    assert_eq!(parsed.title.as_deref(), Some("Night Watch"));
    assert_eq!(parsed.artist.as_deref(), Some("Blue Note Trio"));
    assert_eq!(parsed.album.as_deref(), Some("After Hours"));
    assert_eq!(parsed.lyrics.as_deref(), Some("First verse\nSecond verse"));
    let artwork = parsed.artwork.expect("the tag carries artwork");
    assert_eq!(artwork.mime, "image/png");
    assert_eq!(artwork.bytes, song.artwork.as_ref().unwrap().bytes);

    // The recognised frame identifiers are all present.
    let ids: Vec<&str> = parsed.frames.iter().map(|f| f.id.as_str()).collect();
    for expected in ["TIT2", "TPE1", "TALB", "USLT", "APIC"] {
        assert!(ids.contains(&expected), "the tag carries {expected}");
    }

    // The lyrics frame layout: encoding byte, language, empty description,
    // text and a terminating null.
    let uslt = parsed
        .frames
        .iter()
        .find(|f| f.id == "USLT")
        .expect("a lyrics frame");
    assert_eq!(uslt.payload[0], 0);
    assert_eq!(&uslt.payload[1..4], b"eng");
    assert_eq!(uslt.payload[4], 0);
    assert_eq!(
        &uslt.payload[5..uslt.payload.len() - 1],
        b"First verse\nSecond verse"
    );
    assert_eq!(uslt.payload[uslt.payload.len() - 1], 0);
}

#[test]
fn id3v2_tags_of_empty_songs_carry_no_frames() {
    let tag = render_id3v2(&SongMetadata::default());
    assert_eq!(tag.len(), 10); // a header and nothing else
    let parsed = parse_id3v2(&tag).expect("the empty tag parses");
    assert!(parsed.frames.is_empty());
    assert!(parsed.title.is_none());
    assert!(parsed.artist.is_none());
    assert!(parsed.album.is_none());
    assert!(parsed.lyrics.is_none());
    assert!(parsed.artwork.is_none());
}

#[test]
fn id3v2_parsing_rejects_malformed_tags() {
    assert!(parse_id3v2(&[]).is_err());
    assert!(parse_id3v2(b"ID3").is_err()); // too short for a header
    assert!(parse_id3v2(b"XXX\x03\x00\x00\x00\x00\x00\x00").is_err()); // wrong magic
    let song = sample_song();
    let tag = render_id3v2(&song);
    assert!(parse_id3v2(&tag[..tag.len() - 5]).is_err()); // overruns the buffer
}

// ---------------------------------------------------------------------------
// Wish-list matcher
// ---------------------------------------------------------------------------

#[test]
fn the_wish_matcher_ranks_captures_by_term_hits() {
    let matcher = WishMatcher::new(vec![
        WishEntry {
            id: "show".to_string(),
            terms: vec!["jazz".to_string()],
        },
        WishEntry {
            id: "club".to_string(),
            terms: vec!["jazz".to_string(), "live".to_string()],
        },
        WishEntry {
            id: "rock".to_string(),
            terms: vec!["rock".to_string()],
        },
    ]);

    // The club entry matches both terms and outranks the show entry.
    let matches = matcher.match_capture("Jazz Live Night", "Blue Note");
    assert_eq!(matches.len(), 2);
    assert_eq!(matches[0].entry_id, "club");
    assert_eq!(matches[0].score, 2);
    assert_eq!(matches[1].entry_id, "show");
    assert_eq!(matches[1].score, 1);

    // A single-term capture.
    let matches = matcher.match_capture("Rock Steady", "Any Artist");
    assert_eq!(matches.len(), 1);
    assert_eq!(matches[0].entry_id, "rock");
    assert_eq!(matches[0].score, 1);

    // A capture with no term in its title or artist matches nothing.
    assert!(matcher.match_capture("Classical Evening", "X").is_empty());

    // Ties break by entry identifier.
    let tied = WishMatcher::new(vec![
        WishEntry {
            id: "b".to_string(),
            terms: vec!["jazz".to_string()],
        },
        WishEntry {
            id: "a".to_string(),
            terms: vec!["jazz".to_string()],
        },
    ]);
    let matches = tied.match_capture("jazz night", "");
    assert_eq!(matches.len(), 2);
    assert_eq!(matches[0].entry_id, "a");
    assert_eq!(matches[1].entry_id, "b");

    // Empty terms never match; an entry of only empty terms never matches.
    let sparse = WishMatcher::new(vec![
        WishEntry {
            id: "sparse".to_string(),
            terms: vec![String::new(), "jazz".to_string()],
        },
        WishEntry {
            id: "empty".to_string(),
            terms: vec![String::new()],
        },
    ]);
    let matches = sparse.match_capture("Jazz Night", "");
    assert_eq!(matches.len(), 1);
    assert_eq!(matches[0].entry_id, "sparse");
    assert_eq!(matches[0].score, 1);

    // Matching ignores case on both sides.
    let upper = WishMatcher::new(vec![WishEntry {
        id: "upper".to_string(),
        terms: vec!["JAZZ".to_string()],
    }]);
    let matches = upper.match_capture("jazz night", "any");
    assert_eq!(matches.len(), 1);
    assert_eq!(matches[0].entry_id, "upper");
}

// ---------------------------------------------------------------------------
// Capture scheduler
// ---------------------------------------------------------------------------

#[test]
fn the_capture_scheduler_defaults_to_sixteen_streams_without_a_cap() {
    assert_eq!(CaptureScheduler::DEFAULT_STREAMS, 16);

    let scheduler = CaptureScheduler::new();
    assert_eq!(CaptureScheduler::default().stream_count(), 16);
    assert_eq!(scheduler.stream_count(), 16);
    let streams = scheduler.streams();
    assert_eq!(streams.len(), 16);
    for (index, stream) in streams.iter().enumerate() {
        assert_eq!(stream.id, format!("stream-{index}"));
        assert_eq!(stream.format, StreamFormat::default());
    }

    // Sixteen ninety-six kilohertz stereo twenty-four-bit streams.
    assert_eq!(scheduler.total_bytes_per_second(), 16 * 96_000 * 2 * 3);

    // The stream count grows without an upper limit.
    let mut scheduler = scheduler;
    for index in 0..184 {
        scheduler.add_stream(CaptureStream {
            id: format!("extra-{index}"),
            format: StreamFormat::new(48_000, 1, 16),
        });
    }
    assert_eq!(scheduler.stream_count(), 200);
    let expected: u64 = 16 * 96_000 * 2 * 3 + 184 * 48_000 * 1 * 2;
    assert_eq!(scheduler.total_bytes_per_second(), expected);

    // Removal reports whether it removed anything.
    assert!(scheduler.remove_stream("stream-3"));
    assert_eq!(scheduler.stream_count(), 199);
    assert!(!scheduler.remove_stream("stream-3"));
    assert!(!scheduler.remove_stream("no such stream"));

    // An explicitly empty scheduler stays empty.
    let empty = CaptureScheduler::with_streams(Vec::new());
    assert_eq!(empty.stream_count(), 0);
    assert_eq!(empty.total_bytes_per_second(), 0);
}

// ---------------------------------------------------------------------------
// Suite facade
// ---------------------------------------------------------------------------

#[test]
fn the_suite_facade_defaults_to_a_clean_sixteen_stream_suite() {
    let suite = AudioCaptureSuite::default();
    assert_eq!(AudioCaptureSuite::new().scheduler.stream_count(), 16);
    assert_eq!(suite.scheduler.stream_count(), 16);
    assert_eq!(suite.segmenter, SilenceSegmenter::default());
    assert_eq!(suite.policy, MetadataPolicy::default());
    assert!(suite.match_wishes("anything", "at all").is_empty());

    // The facade renders and parses through the same pipeline.
    let format = StreamFormat::default();
    let samples = random_stereo(500);
    let wav = suite.render_wav(&format, &samples);
    let parsed = parse_wav(&wav).expect("the facade wave parses");
    assert_eq!(parsed.samples, samples);

    // The facade applies the clean policy even when a song is supplied.
    let song = sample_song();
    let flac_tagged = suite.render_flac(&format, &samples, Some(&song));
    let flac_clean = render_flac(&format, &samples, &MetadataPolicy::disabled(), None);
    assert_eq!(flac_tagged, flac_clean);
    assert!(parse_flac(&flac_tagged).expect("parses").comments.is_empty());

    let mp4_tagged = suite.render_alac_mp4(&format, &samples, Some(&song));
    let mp4_clean = render_alac_mp4(&format, &samples, &MetadataPolicy::disabled(), None);
    assert_eq!(mp4_tagged, mp4_clean);
    assert!(parse_mp4(&mp4_tagged).expect("parses").comments.is_empty());

    // The facade delegates the tag renderer and the segmenter.
    assert_eq!(suite.render_id3v2(&song), render_id3v2(&song));
    let voiced_silent_voiced_samples = voiced_silent_voiced(4, 10);
    assert_eq!(
        suite.segment(&voiced_silent_voiced_samples, 2),
        segment_silence(&voiced_silent_voiced_samples, 2, &SilenceSegmenter::default())
    );
}

// ---------------------------------------------------------------------------
// Module hygiene
// ---------------------------------------------------------------------------

#[test]
fn the_module_holds_no_unsafe_code_and_no_external_dependencies() {
    let source = include_str!("../src/audio_capture_suite.rs");

    // No bare unsafe identifier outside comments and literals.
    let offenders: Vec<String> = source
        .lines()
        .enumerate()
        .filter(|(_, line)| line.contains("unsafe"))
        .filter(|(_, line)| !line.trim_start().starts_with("//"))
        .map(|(number, line)| format!("{}: {}", number + 1, line.trim()))
        .collect();
    assert!(
        offenders.is_empty(),
        "unsafe in product code: {offenders:?}"
    );

    // Every import comes from the standard library or the module itself, and
    // no external crate is linked.
    for line in source.lines() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix("use ") {
            let path = rest
                .split(|c| c == ';' || c == '{' || c == '(' || c == ' ')
                .next()
                .unwrap_or("");
            assert!(
                path.starts_with("std::")
                    || path.starts_with("crate::")
                    || path.starts_with("self::")
                    || path.starts_with("super::"),
                "non-standard import: {line}"
            );
        }
        assert!(
            !trimmed.starts_with("extern crate"),
            "external crate linkage: {line}"
        );
    }
}