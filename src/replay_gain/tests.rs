use super::*;
use crate::audio_codecs::{flac, mpeg_audio, PcmTrack};

fn known() -> Tags {
    Tags {
        track_gain_db: Some(-3.25),
        track_peak: Some(1.04),
        album_gain_db: Some(6.5),
        album_peak: Some(1.2),
    }
}

fn frame(id: &[u8], text: &[u8]) -> Vec<u8> {
    let mut r = id.to_vec();
    r.extend((text.len() as u32).to_be_bytes());
    r.extend([0; 2]);
    r.extend(text);
    r
}

fn id3_stream(value: &str) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let track = PcmTrack::new(
        48000,
        1,
        (0..4800).map(|i| (i as f32 * 0.1).sin() * 0.4).collect(),
    );
    let audio = mpeg_audio::encode_mp3(&track, 128).unwrap();
    let mut metadata = frame(b"TIT2", b"\0A title");
    metadata.extend(frame(b"APIC", &[6; 180]));
    metadata.extend(frame(b"TXXX", b"\0replaygain_track_gain_custom\0original"));
    let mut frames = metadata.clone();
    let mut utf16 = vec![1, 255, 254];
    for word in format!("replaygain_track_gain\0\u{feff}{value}\0").encode_utf16() {
        utf16.extend(word.to_le_bytes());
    }
    frames.extend(frame(b"TXXX", &utf16));
    frames.extend([0; 4]);
    let mut stream = b"ID3\x03\0\0\0\0".to_vec();
    stream.extend([(frames.len() >> 7) as u8, (frames.len() & 127) as u8]);
    stream.extend(frames);
    stream.extend_from_slice(&audio);
    (stream, metadata, audio)
}

#[test]
fn existing_utf16_id3_and_opaque_frames_survive_replacement_and_removal() {
    let (data, other, audio) = id3_stream("-12.75 dB");
    assert_eq!(edit(&data, None).unwrap().saved.track_gain_db, Some(-12.75));
    let tagged = edit(&data, Some(known())).unwrap().bytes;
    assert_eq!(tagged[3], 3);
    assert_eq!(edit(&tagged, None).unwrap().saved, known());
    assert_eq!(edit(&tagged, Some(known())).unwrap().bytes, tagged);
    let stripped = edit(&tagged, Some(Tags::default())).unwrap().bytes;
    assert_eq!(edit(&stripped, None).unwrap().saved, Tags::default());
    assert_eq!(&stripped[10..10 + other.len()], other);
    assert!(stripped.ends_with(&audio));
    assert_eq!(
        mpeg_audio::decode_mpeg_audio(&stripped).unwrap(),
        mpeg_audio::decode_mpeg_audio(&data).unwrap()
    );
}

#[test]
fn malformed_gain_can_be_removed_but_is_never_applied() {
    let (data, _, _) = id3_stream("NaN dB");
    assert!(edit(&data, None).is_err());
    let repaired = edit(&data, Some(Tags::default())).unwrap().bytes;
    assert_eq!(edit(&repaired, None).unwrap().saved, Tags::default());
    for invalid in [
        &data[..9],
        &data[..20],
        &data[..data.len() - 10],
        b"fLaC\x80\x00\x00\x22",
        b"RIFF\xFF\xFF\xFF\xFFWAVE",
    ] {
        assert!(edit(invalid, Some(known())).is_err());
    }
}

#[test]
fn flac_without_comments_keeps_stream_info_unknown_blocks_and_audio() {
    let t = PcmTrack::new(44100, 1, vec![0.1; 4410]);
    let (mut raw, packets) = flac::encode_flac_packets(&t).unwrap();
    raw[4] = 0;
    raw.extend(b"\x82\0\0\x0cABCDreserved");
    for (packet, _) in packets {
        raw.extend(packet);
    }
    let tagged = edit(&raw, Some(known())).unwrap().bytes;
    assert_eq!(edit(&tagged, None).unwrap().saved, known());
    assert_eq!(&tagged[..42], &raw[..42]);
    assert_eq!(&tagged[43..58], &raw[43..58]);
    assert!(tagged.ends_with(&raw[58..]));
    assert_eq!(
        flac::decode_flac(&tagged).unwrap(),
        flac::decode_flac(&raw).unwrap()
    );
    let mut invalid = tagged;
    invalid[70..74].fill(255);
    assert!(edit(&invalid, None).is_err());
}

fn ogg_tags_preserve_encoded_audio(bytes: Vec<u8>, expected: Format) {
    let before = crate::audio_codecs::ogg::decode_ogg(&bytes).unwrap();
    let tagged = edit(&bytes, Some(known())).unwrap();
    assert_eq!(tagged.format, expected);
    assert_eq!(edit(&tagged.bytes, None).unwrap().saved, known());
    assert_eq!(
        crate::audio_codecs::ogg::decode_ogg(&tagged.bytes).unwrap(),
        before
    );
    let removed = edit(&tagged.bytes, Some(Tags::default())).unwrap();
    assert_eq!(removed.bytes, bytes);
    assert_eq!(
        crate::audio_codecs::ogg::decode_ogg(&removed.bytes).unwrap(),
        before
    );
}

#[test]
fn ogg_opus_tags_are_written_read_and_removed_without_reencoding_audio() {
    let mut track = PcmTrack::new(48_000, 1, vec![0.125; 12_000]);
    track.name = "Opus title".into();
    ogg_tags_preserve_encoded_audio(
        crate::audio_codecs::opus::encode_ogg_opus(&[track], 96).unwrap(),
        Format::OggOpus,
    );
}

#[test]
fn ogg_flac_tags_are_written_read_and_removed_without_reencoding_audio() {
    let mut track = PcmTrack::new(48_000, 1, vec![0.125; 12_000]);
    track.name = "FLAC title".into();
    ogg_tags_preserve_encoded_audio(
        crate::audio_codecs::ogg::encode_ogg_flac(&[track]).unwrap(),
        Format::OggFlac,
    );
}

#[test]
fn trailing_gain_is_consolidated_without_losing_art_or_legacy_title() {
    let (_, _, audio) = id3_stream("-1.50");
    let mut data = audio.clone();
    let mut items = Vec::new();
    let picture = b"front.jpg\0\xff\xfb\x94\0binary";
    for (key, value, flags) in [
        ("Cover Art (Front)", &picture[..], 2u32),
        ("replaygain_track_gain", &b"-4.50 dB"[..], 0),
    ] {
        items.extend((value.len() as u32).to_le_bytes());
        items.extend(flags.to_le_bytes());
        items.extend(key.as_bytes());
        items.push(0);
        items.extend(value);
    }
    let mut footer = b"APETAGEX".to_vec();
    footer.extend(2000u32.to_le_bytes());
    footer.extend(((items.len() + 32) as u32).to_le_bytes());
    footer.extend(2u32.to_le_bytes());
    footer.extend(0x80000000u32.to_le_bytes());
    footer.extend([0; 8]);
    let mut header = footer.clone();
    header[23] |= 0x20;
    data.extend(header);
    data.extend(items);
    data.extend(footer);
    let mut title = [0; 128];
    title[..8].copy_from_slice(b"TAGTitle");
    data.extend(title);
    assert_eq!(elementary_body(&data).unwrap(), audio);
    assert_eq!(edit(&data, None).unwrap().saved.track_gain_db, Some(-4.5));
    let written = edit(&data, Some(known())).unwrap().bytes;
    assert_eq!(edit(&written, None).unwrap().saved, known());
    let clean = edit(&written, Some(Tags::default())).unwrap().bytes;
    assert!(clean.starts_with(&audio) && clean.ends_with(&title));
    assert!(clean.windows(picture.len()).any(|w| w == picture));
    assert_eq!(edit(&clean, None).unwrap().saved, Tags::default());
}
