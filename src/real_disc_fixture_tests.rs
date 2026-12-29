use std::path::{Path, PathBuf};

fn fixture_root(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join(name)
}

fn title_entry(root: &Path, title: usize) -> (u8, u8, usize) {
    let vm = std::fs::read(root.join("VIDEO_TS").join("VIDEO_TS.IFO")).unwrap();
    let t = u32::from_be_bytes([vm[196], vm[197], vm[198], vm[199]]) as usize * 2048;
    let e = t + 8 + 12 * (title - 1);
    let chapters = u16::from_be_bytes([vm[e + 2], vm[e + 3]]) as usize;
    (vm[e + 6], vm[e + 7], chapters)
}

fn pgc_programs(ifo: &[u8], pgc_num: usize) -> usize {
    let pg = u32::from_be_bytes([ifo[204], ifo[205], ifo[206], ifo[207]]) as usize * 2048;
    let srp = pg + 12 + 8 * (pgc_num - 1);
    let c = pg + u32::from_be_bytes([ifo[srp], ifo[srp + 1], ifo[srp + 2], ifo[srp + 3]]) as usize;
    ifo[c + 2] as usize
}

fn title_index(root: &Path, title: u64) -> serde_json::Value {
    crate::playback::title_inventory(root)
        .unwrap()
        .0
        .into_iter()
        .find(|t| t["title"] == title)
        .expect("title indexed")
}

#[test]
fn book_of_life_feature_title_ptts_and_audio_tracks() {
    let root = fixture_root("book_of_life");
    let summary = crate::disc_optical::ifo::read_dvd_structure(&root).unwrap();
    let feature = summary
        .titles
        .iter()
        .find(|t| t.vts_number == 2 && t.vts_title_number == 1)
        .expect("feature title");
    assert_eq!(feature.title_number, 2);
    assert_eq!(feature.chapters, 29);

    let (set, ttn, chapters) = title_entry(&root, 2);
    assert_eq!((set, ttn, chapters), (2, 1, 29));
    let ifo = std::fs::read(root.join("VIDEO_TS").join("VTS_02_0.IFO")).unwrap();
    assert_eq!(pgc_programs(&ifo, ttn as usize), 29);

    let pgc = crate::dvd_reader::parse_vts_pgc(&ifo, set, ttn as usize).unwrap();
    let tracks: Vec<(u8, String, String, u8)> = pgc
        .audio_tracks
        .iter()
        .map(|t| (t.stream_id, t.codec.clone(), t.language.clone(), t.channels))
        .collect();
    assert_eq!(
        tracks,
        vec![
            (0x80, "ac3".to_string(), "en".to_string(), 6),
            (0x81, "ac3".to_string(), "en".to_string(), 6),
            (0x82, "ac3".to_string(), "es".to_string(), 2),
            (0x83, "ac3".to_string(), "fr".to_string(), 2),
        ]
    );
    let listed = crate::dvd_reader::parse_vts_audio_tracks(&ifo).unwrap();
    assert_eq!(
        listed
            .iter()
            .map(|t| (t.stream_id, t.channels))
            .collect::<Vec<_>>(),
        vec![(0x80, 6), (0x81, 6), (0x82, 2), (0x83, 2)]
    );

    let idx = title_index(&root, 2);
    assert_eq!(idx["chapter_count"], 29);
    let streams: Vec<(u64, u64)> = idx["tracks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| {
            (
                0x80 + t["stream"].as_u64().unwrap(),
                t["channels"].as_u64().unwrap(),
            )
        })
        .collect();
    assert_eq!(streams, vec![(0x80, 6), (0x81, 6), (0x82, 2), (0x83, 2)]);
}

#[test]
fn book_of_life_default_audio_selects_stream_0x80() {
    let root = fixture_root("book_of_life");
    let ifo = std::fs::read(root.join("VIDEO_TS").join("VTS_02_0.IFO")).unwrap();
    let picked = crate::dvd_reader::select_default_vts_audio(&ifo, "en")
        .unwrap()
        .expect("default track");
    assert_eq!(picked.substream_id, 0x80);
    assert_eq!(picked.track.language, "en");
    assert_eq!(picked.track.channels, 6);

    let mut idx = title_index(&root, 2);
    crate::playback::prefer_english(&mut idx);
    assert_eq!(idx["audio_id"], 48512);
    assert_eq!(idx["audio_id"].as_u64().unwrap() & 0xff, 0x80);
    assert_eq!(idx["language"], "eng");
}
