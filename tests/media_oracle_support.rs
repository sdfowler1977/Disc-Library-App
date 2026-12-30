//! Smoke tests for the shared in-house media oracle: they prove that the
//! fixture writers, the normalized probe, and the full in-house decode agree
//! with each other without any external media program.

#[path = "support/media_oracle.rs"]
mod media_oracle;

use media_oracle::*;

use disc_library::media_pipeline::aac_lc;
use disc_library::media_pipeline::mkv::MkvTrackSpec;
use disc_library::media_pipeline::types::MediaTags;

fn small_spec() -> PatternSpec {
    PatternSpec::new(160, 120, 8)
}

#[test]
fn sha256_matches_the_known_vectors() {
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
}

#[test]
fn pattern_frames_differ_and_stay_in_range() {
    let spec = small_spec();
    let frames = pattern_frames(&spec);
    assert_eq!(frames.len(), 8);
    assert!(distinct_frame_count(&frames.iter().map(|frame| DecodedPicture {
        width: frame.width,
        height: frame.height,
        y: frame.y.clone(),
        u: frame.u.clone(),
        v: frame.v.clone(),
    }).collect::<Vec<_>>()) >= 6);
    for frame in &frames {
        assert!(frame.y.iter().all(|&value| (16..=235).contains(&value)));
    }
}

#[test]
fn wav_round_trips_through_the_independent_parser() {
    let dir = WorkDir::new("oracle-wav");
    let signal = tone_samples(&[440.0], 48_000, 0.25, 0.5);
    let path = dir.file("tone.wav");
    write_wav(&path, &signal, 48_000, 1);
    let (rate, channels, samples) = read_wav(&path);
    assert_eq!(rate, 48_000);
    assert_eq!(channels, 1);
    assert_eq!(samples.len(), signal.len());
    assert!(correlation(&signal, &samples) > 0.999);
}

#[test]
fn h264_pattern_encodes_and_decodes_accurately() {
    let spec = small_spec();
    let encoded = encode_default_h264(&spec, 20, true, 0);
    assert_eq!(encoded.samples.len(), spec.frames);
    assert!(encoded.keyframes[0]);
    let decoded = decode_h264_samples(&encoded.avcc_record, &encoded.samples);
    assert_eq!(decoded.len(), spec.frames);
    let expected: Vec<Vec<u8>> = pattern_frames(&spec)
        .iter()
        .map(|frame| frame.planes_safe())
        .collect();
    let got: Vec<Vec<u8>> = decoded.iter().map(|picture| picture.planes()).collect();
    let psnr = mean_psnr(&expected, &got);
    assert!(psnr >= 40.0, "pattern round-trip PSNR too low: {psnr:.2} dB");
}

#[test]
fn mp4_fixture_probes_and_decodes_in_house() {
    let dir = WorkDir::new("oracle-mp4");
    let spec = small_spec();
    let video = encode_default_h264(&spec, 20, true, 0);
    let audio_signal = tone_samples(&[440.0], 48_000, 0.4, 0.6);
    let audio = Mp4AudioFixture::aac(&audio_signal, 48_000, 1, 96, "Dialogue", *b"eng");
    let path = dir.file("fixture.mp4");
    write_mp4(&path, &video, &[audio], 25, None, &MediaTags::default(), &[]);

    let probed = probe(&path);
    let video_stream = probed.video().expect("video stream");
    assert_eq!(video_stream.codec, "avc1");
    assert_eq!(video_stream.width, 160);
    assert_eq!(video_stream.height, 120);
    assert_eq!(video_stream.frames, spec.frames);
    let audio_streams = probed.audio();
    assert_eq!(audio_streams.len(), 1);
    assert_eq!(audio_streams[0].codec, "mp4a");
    assert_eq!(audio_streams[0].language.as_deref(), Some("en"));

    let decoded = decode_cleanly(&path);
    assert_eq!(decoded.video.len(), spec.frames);
    assert_eq!(decoded.audio.len(), 1);
    assert!(!decoded.audio[0].is_empty());
    let expected_tone = tone_samples(&[440.0], 48_000, 0.4, 0.6);
    assert!(best_correlation(&decoded.audio[0], &expected_tone, 4096) > 0.8);
}

#[test]
fn mkv_seekable_and_streaming_fixtures_probe_and_decode() {
    let dir = WorkDir::new("oracle-mkv");
    let spec = PatternSpec::new(160, 120, 6);
    let video = encode_default_h264(&spec, 20, true, 0);
    let audio_signal = tone_samples(&[880.0], 48_000, 0.3, 0.6);
    let (aac_frames, asc) = encode_aac(&audio_signal, 48_000, 1, 96);

    let tracks: Vec<MkvTrackSpec> = vec![
        mkv_video_track(1, "V_MPEG4/ISO/AVC", video.avcc_record.clone(), 160, 120, *b"eng", "Video", true, 40_000_000),
        mkv_audio_track(2, "A_AAC", vec![], 48_000, 1, *b"fra", "Audio", false),
    ];
    let mut blocks: Vec<MkvBlockInput> = Vec::new();
    for (idx, sample) in video.samples.iter().enumerate() {
        blocks.push(MkvBlockInput {
            track_number: 1,
            pts_ms: (idx as u64 * 40),
            keyframe: video.keyframes[idx],
            data: sample.clone(),
        });
    }
    for (idx, frame) in aac_frames.iter().enumerate() {
        blocks.push(MkvBlockInput {
            track_number: 2,
            pts_ms: (idx as u64 * 21),
            keyframe: true,
            data: frame.clone(),
        });
    }
    blocks.sort_by_key(|block| block.pts_ms);

    let seekable = dir.file("seekable.mkv");
    write_mkv_seeks(&seekable, "Seekable", &tracks, &blocks, Some(300), None);
    let streaming = dir.file("streaming.mkv");
    write_mkv_streaming(&streaming, "Streaming", &tracks, &blocks, None);

    for (path, name) in [(&seekable, "seekable"), (&streaming, "streaming")] {
        let probed = probe(path);
        let video_stream = probed.video().unwrap_or_else(|| panic!("{name}: video stream"));
        assert_eq!(video_stream.codec, "V_MPEG4/ISO/AVC");
        assert_eq!(video_stream.frames, spec.frames);
        assert_eq!(probed.audio().len(), 1);

        let decoded = decode_cleanly(path);
        assert_eq!(decoded.video.len(), spec.frames, "{name}: video frames");
        assert_eq!(decoded.audio.len(), 1, "{name}: audio tracks");
        assert!(!decoded.audio[0].is_empty(), "{name}: audio samples");
    }

    // The seekable file carries a known Segment size; the streaming file
    // keeps the unknown-size marker.
    let seek_bytes = read_bytes(&seekable);
    let stream_bytes = read_bytes(&streaming);
    assert_eq!(&seek_bytes[0..4], b"\x1a\x45\xdf\xa3", "EBML header");
    assert_eq!(&stream_bytes[0..4], b"\x1a\x45\xdf\xa3", "EBML header");
    let segment_id_at = |bytes: &[u8]| -> Option<usize> {
        bytes.windows(4).position(|window| window == [0x18, 0x53, 0x80, 0x67])
    };
    let seek_segment = segment_id_at(&seek_bytes).expect("Segment element");
    let stream_segment = segment_id_at(&stream_bytes).expect("Segment element");
    // After the four-byte Segment id the size VINT follows: an eight-byte
    // VINT 0x01xxxxxxxxxxxxxx. All-FF data bytes mark an unknown size.
    let segment_vint = |bytes: &[u8], at: usize| -> [u8; 8] {
        let mut vint = [0u8; 8];
        vint.copy_from_slice(&bytes[at + 4..at + 12]);
        vint
    };
    let seek_vint = segment_vint(&seek_bytes, seek_segment);
    let stream_vint = segment_vint(&stream_bytes, stream_segment);
    assert_eq!(seek_vint[0], 0x01, "seekable MKV writes an 8-byte Segment size");
    assert_ne!(
        seek_vint,
        [0x01, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF],
        "seekable MKV Segment size is known"
    );
    assert_eq!(
        &stream_vint[1..],
        &[0xFF; 7],
        "streaming MKV keeps the unknown-size Segment marker"
    );
    let mut segment_size = 0u64;
    for &byte in &seek_vint[1..] {
        segment_size = (segment_size << 8) | u64::from(byte);
    }
    assert!(
        segment_size > 0 && (segment_size as usize) <= seek_bytes.len(),
        "seekable MKV Segment size {segment_size} fits the file"
    );
    let (rate, channels) = aac_lc::validate_aac_lc_config(&asc).expect("validate ASC");
    assert_eq!((rate, channels), (48_000, 1));
}

#[test]
fn ts_mux_probes_and_decodes_in_house() {
    let dir = WorkDir::new("oracle-ts");
    let spec = PatternSpec::new(160, 120, 6);
    let video = encode_default_h264(&spec, 20, true, 0);
    let audio_signal = tone_samples(&[440.0], 48_000, 0.3, 0.6);
    let (aac_frames, _asc) = encode_aac(&audio_signal, 48_000, 1, 96);
    let adts = adts_frames(&aac_frames, 48_000, 1);

    let streams = vec![
        TsStream {
            pid: 0x0100,
            stream_type: 0x1B,
            language: Some(*b"eng"),
            pes: video
                .samples
                .iter()
                .enumerate()
                .map(|(idx, _sample)| TsPes {
                    pts: Some(idx as u64 * 3600),
                    dts: None,
                    data: fixture::annex(&video, idx),
                })
                .collect(),
        },
        TsStream {
            pid: 0x0101,
            stream_type: 0x0F,
            language: Some(*b"fra"),
            pes: adts
                .iter()
                .enumerate()
                .map(|(idx, frame)| TsPes {
                    pts: Some(idx as u64 * 1920),
                    dts: None,
                    data: frame.clone(),
                })
                .collect(),
        },
    ];
    let path = dir.file("fixture.ts");
    write_bytes(&path, &mux_ts(&streams, 0x0100, false));

    let probed = probe(&path);
    assert!(probed.video().is_some(), "TS video stream");
    assert_eq!(probed.video().map(|stream| stream.codec.as_str()), Some("h264"));
    assert_eq!(probed.audio().len(), 1);
    assert_eq!(probed.audio()[0].language.as_deref(), Some("fr"));

    let decoded = decode_cleanly(&path);
    assert_eq!(decoded.video.len(), spec.frames);
    assert_eq!(decoded.audio.len(), 1);
    assert!(best_correlation(&decoded.audio[0], &tone_samples(&[440.0], 48_000, 0.3, 0.6), 4096) > 0.8);
}

#[test]
fn adts_round_trip_matches_the_product_decoder() {
    let signal = tone_samples(&[440.0, 9000.0], 44_100, 0.4, 0.7);
    let (frames, asc) = encode_aac(&signal, 44_100, 1, 96);
    let adts = adts_frames(&frames, 44_100, 1);
    let joined: Vec<u8> = adts.concat();
    let split = split_adts(&joined);
    assert_eq!(split.len(), frames.len());
    let decoded = aac_lc::decode_audio_with_rate(&split, 1, 44_100).expect("decode ADTS");
    assert!(best_correlation(&decoded, &signal, 4096) > 0.8);
    let (rate, channels) = aac_lc::validate_aac_lc_config(&asc).expect("validate ASC");
    assert_eq!((rate, channels), (44_100, 1));
}

#[test]
fn ps_mux_probes_in_house() {
    let dir = WorkDir::new("oracle-ps");
    // MPEG-PS video PES payloads must be MPEG-2 video for the PS reader;
    // encode with the product's MPEG-2 generator instead.
    let clip = disc_library::media_pipeline::mpeg2::generate_mpeg2_clip(
        &disc_library::media_pipeline::mpeg2::Mpeg2ClipSpec {
            width: 160,
            height: 120,
            aspect: disc_library::media_pipeline::mpeg2::VideoAspect::Ratio4x3,
            frame_count: 8,
            telecined: false,
            letterboxed: false,
            luma_level: 128,
        },
    );
    assert!(!clip.is_empty());
    let audio_track = pcm_track(
        tone_samples(&[440.0], 48_000, 0.2, 0.6),
        48_000,
        1,
        "Dialogue",
        *b"eng",
    );
    let mp2 = disc_library::audio_codecs::mpeg_audio::encode_mp2(&audio_track, 128).expect("encode MP2");

    let video_pes: Vec<TsPes> = clip
        .chunks(16_000)
        .enumerate()
        .map(|(idx, chunk)| TsPes {
            pts: Some(idx as u64 * 3600),
            dts: None,
            data: chunk.to_vec(),
        })
        .collect();
    let audio_pes: Vec<TsPes> = mp2
        .chunks(8_000)
        .enumerate()
        .map(|(idx, chunk)| TsPes {
            pts: Some(idx as u64 * 960),
            dts: None,
            data: chunk.to_vec(),
        })
        .collect();
    let path = dir.file("fixture.mpg");
    write_bytes(&path, &mux_ps(&video_pes, &audio_pes));

    let probed = probe(&path);
    assert!(probed.video().is_some(), "PS video stream");
    assert_eq!(probed.video().map(|stream| stream.codec.as_str()), Some("mpeg2video"));
    assert!(probed.audio().iter().any(|stream| stream.codec == "mp2"), "PS MP2 stream");
}

#[test]
fn flac_ogg_and_mp3_fixtures_decode_in_house() {
    let dir = WorkDir::new("oracle-audio");
    let signal = tone_samples(&[440.0], 48_000, 0.3, 0.6);
    let track = pcm_track(signal.clone(), 48_000, 1, "Dialogue", *b"eng");

    let flac = disc_library::audio_codecs::flac::encode_flac(&track).expect("encode FLAC");
    let flac_path = dir.file("track.flac");
    write_bytes(&flac_path, &flac);
    let probed = probe(&flac_path);
    assert_eq!(probed.audio()[0].codec, "flac");
    let decoded = decode_cleanly(&flac_path);
    assert!(correlation(&decoded.audio[0], &signal) > 0.999);

    let ogg = disc_library::audio_codecs::ogg::encode_ogg_vorbis(&[track.clone()], 128).expect("encode Vorbis");
    let ogg_path = dir.file("track.ogg");
    write_bytes(&ogg_path, &ogg);
    let probed = probe(&ogg_path);
    assert_eq!(probed.audio()[0].codec, "ogg");

    let mp3 = disc_library::audio_codecs::mpeg_audio::encode_mp3(&track, 128).expect("encode MP3");
    let mp3_path = dir.file("track.mp3");
    write_bytes(&mp3_path, &mp3);
    let probed = probe(&mp3_path);
    assert_eq!(probed.audio()[0].codec, "mp3");
}

#[test]
fn tone_projection_separates_programs() {
    // The external check projected each single-frequency program onto both
    // source frequencies: the wanted tone must dominate the noise floor and
    // the opposite program tone, which catches swapped, duplicated, or
    // silent decoded soundtracks.
    let tone_440 = tone_samples(&[440.0], 48_000, 0.5, 0.5);
    let tone_880 = tone_samples(&[880.0], 48_000, 0.5, 0.5);
    assert!(tone_is_clear(&tone_440, 48_000, 440.0, &[880.0]));
    assert!(tone_is_clear(&tone_880, 48_000, 880.0, &[440.0]));
    assert!(!tone_is_clear(&tone_440, 48_000, 880.0, &[440.0]));
    assert!(!tone_is_clear(&tone_880, 48_000, 440.0, &[880.0]));
    let silent = vec![0.0f32; 48_000];
    assert!(!tone_is_clear(&silent, 48_000, 440.0, &[880.0]));
}

// A small helper so the pattern frames can be compared as plane blobs.
trait PlanesSafe {
    fn planes_safe(&self) -> Vec<u8>;
}

impl PlanesSafe for PatternFrame {
    fn planes_safe(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.y.len() + self.u.len() + self.v.len());
        out.extend_from_slice(&self.y);
        out.extend_from_slice(&self.u);
        out.extend_from_slice(&self.v);
        out
    }
}
