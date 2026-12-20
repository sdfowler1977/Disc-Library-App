//! MOV caption fixtures are actual media atoms with sample tables and payloads.

#[path = "../src/caption_tracks.rs"]
mod caption_tracks;

use caption_tracks::{extract_caption_tracks, TrackFormat};
use std::{
    fs,
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};

fn atom(name: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&((body.len() + 8) as u32).to_be_bytes());
    out.extend_from_slice(name);
    out.extend_from_slice(body);
    out
}
fn full(name: &[u8; 4], body: &[u8]) -> Vec<u8> {
    atom(name, &[&[0, 0, 0, 0], body].concat())
}
fn fixture(
    format: &[u8; 4],
    samples: &[Vec<u8>],
    durations: &[u32],
    composition: Option<&[i32]>,
) -> Vec<u8> {
    assert_eq!(samples.len(), durations.len());
    let ftyp = atom(b"ftyp", b"isom0000");
    let mut mdat = Vec::new();
    mdat.extend_from_slice(
        &(8u32 + samples.iter().map(Vec::len).sum::<usize>() as u32).to_be_bytes(),
    );
    mdat.extend_from_slice(b"mdat");
    for sample in samples {
        mdat.extend_from_slice(sample);
    }
    let mut mdhd = vec![0u8; 12];
    mdhd.extend_from_slice(&1000u32.to_be_bytes());
    mdhd.extend_from_slice(&durations.iter().sum::<u32>().to_be_bytes());
    mdhd.extend_from_slice(&[0, 0, 0, 0]);
    let mut stsd_body = 1u32.to_be_bytes().to_vec();
    stsd_body.extend_from_slice(&atom(format, &[0; 8]));
    let stsd = full(b"stsd", &stsd_body);
    let mut stts_body = (durations.len() as u32).to_be_bytes().to_vec();
    for d in durations {
        stts_body.extend_from_slice(&1u32.to_be_bytes());
        stts_body.extend_from_slice(&d.to_be_bytes());
    }
    let stts = full(b"stts", &stts_body);
    let mut stsz_body = vec![0u8; 4];
    stsz_body.extend_from_slice(&(samples.len() as u32).to_be_bytes());
    for sample in samples {
        stsz_body.extend_from_slice(&(sample.len() as u32).to_be_bytes());
    }
    let stsz = full(b"stsz", &stsz_body);
    let mut stsc_body = 1u32.to_be_bytes().to_vec();
    for n in [1u32, samples.len() as u32, 1] {
        stsc_body.extend_from_slice(&n.to_be_bytes());
    }
    let stsc = full(b"stsc", &stsc_body);
    let mut stco_body = 1u32.to_be_bytes().to_vec();
    stco_body.extend_from_slice(&((ftyp.len() + 8) as u32).to_be_bytes());
    let stco = full(b"stco", &stco_body);
    let mut stbl = [stsd, stts, stsz, stsc, stco].concat();
    if let Some(offsets) = composition {
        let mut body = (offsets.len() as u32).to_be_bytes().to_vec();
        for offset in offsets {
            body.extend_from_slice(&1u32.to_be_bytes());
            body.extend_from_slice(&offset.to_be_bytes());
        }
        let mut ctts = full(b"ctts", &body);
        ctts[8] = 1;
        stbl.extend_from_slice(&ctts);
    }
    let minf = atom(b"minf", &atom(b"stbl", &stbl));
    let mdia = atom(b"mdia", &[atom(b"mdhd", &mdhd), minf].concat());
    let moov = atom(b"moov", &atom(b"trak", &mdia));
    [ftyp, mdat, moov].concat()
}

fn prefixed_fixture(prefix: &[u8; 4]) -> Vec<u8> {
    let mut media = fixture(b"tx3g", &[vec![0, 2, b'H', b'i']], &[1000], None);
    let leading = atom(prefix, &[0; 8]);
    let name = media
        .windows(4)
        .position(|bytes| bytes == b"stco")
        .expect("chunk offset atom");
    let at = name + 12;
    let original = u32::from_be_bytes(media[at..at + 4].try_into().expect("offset"));
    media[at..at + 4].copy_from_slice(&(original + leading.len() as u32).to_be_bytes());
    [leading, media].concat()
}

#[test]
fn leading_movie_atoms_keep_caption_track_routing() {
    for name in [b"free", b"skip", b"mdat"] {
        let media = prefixed_fixture(name);
        let samples = extract_caption_tracks(&media).expect("prefixed movie track");
        assert_eq!(samples[0].bytes, b"Hi");
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "prefixed-caption-{stamp}-{}.mov",
            String::from_utf8_lossy(name)
        ));
        fs::write(&path, &media).expect("movie fixture");
        let run = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .args(["--captions", "--extract-text", path.to_str().expect("path")])
            .output()
            .expect("caption CLI");
        assert!(
            run.status.success(),
            "{}",
            String::from_utf8_lossy(&run.stderr)
        );
        assert!(String::from_utf8_lossy(&run.stdout).contains("Hi"));
    }
}

#[cfg(unix)]
#[test]
fn output_hard_links_cannot_overwrite_caption_or_movie_input() {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let base = std::env::temp_dir().join(format!("caption-input-identity-{stamp}"));
    fs::create_dir(&base).expect("fixture directory");
    let source = base.join("source.srt");
    let alias = base.join("source-alias.srt");
    let original = b"1\n00:00:00,000 --> 00:00:01,000\nHi\n";
    fs::write(&source, original).expect("caption input");
    fs::hard_link(&source, &alias).expect("caption hard link");
    let run = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .args([
            "--captions",
            source.to_str().expect("source"),
            "--out",
            alias.to_str().expect("alias"),
        ])
        .output()
        .expect("caption CLI");
    assert!(!run.status.success());
    assert_eq!(fs::read(&source).expect("original captions"), original);

    let media = base.join("movie.mov");
    let media_alias = base.join("movie-alias.mov");
    let original_media = prefixed_fixture(b"free");
    fs::write(&media, &original_media).expect("movie input");
    fs::hard_link(&media, &media_alias).expect("movie hard link");
    let run = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .args([
            "--captions",
            "--extract-text",
            media.to_str().expect("movie"),
            "--out",
            media_alias.to_str().expect("alias"),
        ])
        .output()
        .expect("caption CLI");
    assert!(!run.status.success());
    assert_eq!(fs::read(&media).expect("original movie"), original_media);
}

#[test]
fn mov_text_uses_chunk_map_timing_and_composition() {
    let first = [2u8, 0, b'H', b'i'].to_vec();
    let second = [3u8, 0, b'B', b'y', b'e'].to_vec();
    // Text samples begin with a big-endian 16-bit text length.
    let first = vec![0, 2, first[2], first[3]];
    let second = vec![0, 3, second[2], second[3], second[4]];
    let media = fixture(b"tx3g", &[first, second], &[1000, 500], Some(&[250, -100]));
    let cues = extract_caption_tracks(&media).expect("parse MOV text");
    assert_eq!(cues.len(), 2);
    assert_eq!(cues[0].format, TrackFormat::Text);
    assert_eq!(
        (cues[0].at_ms, cues[0].duration_ms, &cues[0].bytes[..]),
        (250, 1000, b"Hi".as_slice())
    );
    assert_eq!(
        (cues[1].at_ms, cues[1].duration_ms, &cues[1].bytes[..]),
        (900, 500, b"Bye".as_slice())
    );
}

#[test]
fn mov_edit_list_shifts_caption_presentation() {
    let media = fixture(b"tx3g", &[vec![0, 2, b'H', b'i']], &[1000], None);
    let ftyp_len = u32::from_be_bytes(media[..4].try_into().expect("ftyp length")) as usize;
    let mdat_len = u32::from_be_bytes(
        media[ftyp_len..ftyp_len + 4]
            .try_into()
            .expect("mdat length"),
    ) as usize;
    let end = ftyp_len + mdat_len;
    let track_body = &media[end + 16..];
    let mut edit = 2u32.to_be_bytes().to_vec();
    for (duration, media_time) in [(500u32, -1i32), (1000u32, 0i32)] {
        edit.extend_from_slice(&duration.to_be_bytes());
        edit.extend_from_slice(&media_time.to_be_bytes());
        edit.extend_from_slice(&[0, 1, 0, 0]);
    }
    let track = atom(
        b"trak",
        &[atom(b"edts", &full(b"elst", &edit)), track_body.to_vec()].concat(),
    );
    let mut movie_header = vec![0u8; 12];
    movie_header.extend_from_slice(&1000u32.to_be_bytes());
    let moov = atom(b"moov", &[atom(b"mvhd", &movie_header), track].concat());
    let mut edited = media[..end].to_vec();
    edited.extend_from_slice(&moov);
    let samples = extract_caption_tracks(&edited).expect("parse MOV edit list");
    assert_eq!(samples[0].at_ms, 500);
}

#[test]
fn mov_cea608_reads_cdat_pairs() {
    let media = fixture(
        b"c608",
        &[[
            atom(b"cdat", &[0x14, 0x20, b'H', b'i', 0x14, 0x2f]),
            atom(b"cdt2", &[b'B', b'y']),
        ]
        .concat()],
        &[1000],
        None,
    );
    let samples = extract_caption_tracks(&media).expect("parse MOV caption");
    assert_eq!(samples.len(), 4);
    let field_one = samples
        .iter()
        .filter(|sample| sample.field == Some(1))
        .collect::<Vec<_>>();
    let field_two = samples
        .iter()
        .filter(|sample| sample.field == Some(2))
        .collect::<Vec<_>>();
    assert_eq!(field_one.len(), 3);
    assert_eq!(field_one[0].format, TrackFormat::Cea608);
    assert_eq!(field_one[0].bytes, [0x14, 0x20]);
    assert_eq!(field_one[1].at_ms, 333);
    assert_eq!(field_one[2].bytes, [0x14, 0x2f]);
    assert_eq!(field_two.len(), 1);
    assert_eq!(field_two[0].bytes, b"By");
}

#[test]
fn mov_cea708_reads_cdp_service_block() {
    let cdp = [
        0x96, 0x69, 15, 0x40, 0x40, 0, 1, 0x72, 0xe2, 0xff, 2, 0x21, 0xfe, b'X', 0,
    ];
    let media = fixture(b"c708", &[atom(b"ccdp", &cdp)], &[1000], None);
    let samples = extract_caption_tracks(&media).expect("parse MOV digital captions");
    assert_eq!(samples.len(), 1);
    assert_eq!(samples[0].format, TrackFormat::Cea708);
    assert_eq!(samples[0].service, Some(1));
    assert_eq!(samples[0].bytes, [0x21, b'X']);
}

#[test]
fn mov_cea708_assembles_across_cdp_samples_with_timecode() {
    let first = [0x96, 0x69, 12, 0x40, 0x40, 0, 1, 0x72, 0xe1, 0xff, 2, 0x21];
    let second = [
        0x96, 0x69, 17, 0x40, 0x40, 0, 2, 0x71, 0, 0, 0, 0, 0x72, 0xe1, 0xfe, b'X', 0,
    ];
    let media = fixture(
        b"c708",
        &[atom(b"ccdp", &first), atom(b"cdat", &second)],
        &[500, 500],
        None,
    );
    let samples = extract_caption_tracks(&media).expect("assemble CDP packet across samples");
    assert_eq!(samples.len(), 1);
    assert_eq!(samples[0].at_ms, 500);
    assert_eq!(samples[0].service, Some(1));
    assert_eq!(samples[0].bytes, [0x21, b'X']);
}

#[test]
fn malformed_cdp_timecode_and_sample_table_are_rejected() {
    let short_timecode = [0x96, 0x69, 10, 0x40, 0x40, 0, 1, 0x71, 0, 0];
    let media = fixture(b"c708", &[atom(b"ccdp", &short_timecode)], &[1000], None);
    assert!(extract_caption_tracks(&media)
        .unwrap_err()
        .contains("timecode"));

    let mut media = fixture(b"tx3g", &[vec![0, 1, b'X']], &[1000], None);
    let position = media
        .windows(4)
        .position(|part| part == b"stts")
        .expect("timing atom");
    media[position + 8..position + 12].copy_from_slice(&2u32.to_be_bytes());
    assert!(extract_caption_tracks(&media)
        .unwrap_err()
        .contains("sample table"));
}

fn cdp_sample(block: &[u8]) -> Vec<u8> {
    let mut packet = vec![(1u8 << 5) | block.len() as u8];
    packet.extend_from_slice(block);
    if packet.len() % 2 != 0 {
        packet.push(0);
    }
    let count = packet.len() / 2;
    let mut cdp = vec![0x96, 0x69, 0, 0x40, 0x40, 0, 1, 0x72, 0xe0 | count as u8];
    cdp.extend_from_slice(&[0xff, count as u8, packet[0]]);
    for pair in packet[1..].chunks(2) {
        cdp.extend_from_slice(&[0xfe, pair[0], *pair.get(1).unwrap_or(&0)]);
    }
    cdp[2] = cdp.len() as u8;
    atom(b"ccdp", &cdp)
}

#[test]
fn actual_cli_extracts_mov_caption_track() {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let base = std::env::temp_dir().join(format!("caption-track-{stamp}"));
    fs::create_dir(&base).expect("fixture directory");
    let media = base.join("caption.mov");
    let output = base.join("caption.srt");
    fs::write(
        &media,
        fixture(
            b"c608",
            &[
                atom(b"cdat", &[0x14, 0x40, b'H', b'i', 0x14, 0x2f]),
                atom(b"cdat", &[0x14, 0x2c]),
            ],
            &[1000, 1000],
            None,
        ),
    )
    .expect("fixture media");
    let run = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .args([
            "--captions",
            "--extract-608",
            media.to_str().expect("media path"),
            "--out",
            output.to_str().expect("output path"),
        ])
        .output()
        .expect("run actual CLI");
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let text = fs::read_to_string(&output).expect("read output");
    assert!(text.contains("Hi"), "{text}");
}

#[test]
fn actual_cli_extracts_mov_text_and_digital_caption_tracks() {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let base = std::env::temp_dir().join(format!("caption-movie-{stamp}"));
    fs::create_dir(&base).expect("fixture directory");
    let media = base.join("text.mov");
    let output = base.join("text.srt");
    fs::write(
        &media,
        fixture(
            b"tx3g",
            &[vec![0, 5, b'H', b'e', b'l', b'l', b'o']],
            &[1500],
            None,
        ),
    )
    .expect("text media");
    let run = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .args([
            "--captions",
            "--extract-text",
            media.to_str().expect("path"),
            "--out",
            output.to_str().expect("path"),
        ])
        .output()
        .expect("run text extraction");
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert!(fs::read_to_string(&output)
        .expect("text output")
        .contains("Hello"));

    let block = [0x98, 0x20, 0, 0, 1, 0x13, 0, 0x80, 0x89, 1, b'H', b'I'];
    let media = base.join("digital.mov");
    let output = base.join("digital.srt");
    fs::write(
        &media,
        fixture(b"c708", &[cdp_sample(&block)], &[1000], None),
    )
    .expect("digital media");
    let run = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .args([
            "--captions",
            "--extract-708",
            media.to_str().expect("path"),
            "--service",
            "1",
            "--out",
            output.to_str().expect("path"),
        ])
        .output()
        .expect("run digital extraction");
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert!(fs::read_to_string(&output)
        .expect("digital output")
        .contains("HI"));
}
