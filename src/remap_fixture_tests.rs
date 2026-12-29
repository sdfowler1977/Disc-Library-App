use std::path::{Path, PathBuf};

fn root(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join(name)
}

fn title2(root: &Path) -> serde_json::Value {
    crate::playback::title_inventory(root)
        .unwrap()
        .0
        .into_iter()
        .find(|t| t["title"] == 2)
        .expect("title 2 indexed")
}

/// The remap fixture is the Book of Life IFO set with VTS_02 changed so that
/// logical track 1 is an English stereo main track and PGC 1 maps logical
/// track 0 (English 5.1 main) to 0x81, logical track 1 (English stereo) to
/// 0x80, logical track 2 (Spanish) to 0x83 and logical track 3 (French) to 0x82.
#[test]
fn remapped_pgc_audio_control_resolves_physical_substreams() {
    let remap = root("book_of_life_remap");
    let ifo = std::fs::read(remap.join("VIDEO_TS").join("VTS_02_0.IFO")).unwrap();
    let pgc = crate::dvd_reader::parse_vts_pgc(&ifo, 2, 1).unwrap();
    let tracks: Vec<(usize, String, u8, u8)> = pgc
        .audio_tracks
        .iter()
        .map(|t| (t.index, t.language.clone(), t.channels, t.stream_id))
        .collect();
    assert_eq!(
        tracks,
        vec![
            (0, "en".to_string(), 6, 0x81),
            (1, "en".to_string(), 2, 0x80),
            (2, "es".to_string(), 2, 0x83),
            (3, "fr".to_string(), 2, 0x82),
        ]
    );
    let picked = crate::dvd_reader::select_default_vts_audio(&ifo, "en")
        .unwrap()
        .expect("default track");
    assert_eq!(picked.substream_id, 0x81);
    assert_eq!(picked.track.channels, 6);
}

#[test]
fn remapped_pgc_default_selection_picks_english_51_at_0x81() {
    let mut idx = title2(&root("book_of_life_remap"));
    let streams: Vec<(u64, u64, u64)> = idx["tracks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| {
            (
                0x80 + t["stream"].as_u64().unwrap(),
                t["channels"].as_u64().unwrap(),
                t["lang"].as_u64().unwrap(),
            )
        })
        .collect();
    assert_eq!(
        streams,
        vec![
            (0x81, 6, 25966),
            (0x80, 2, 25966),
            (0x83, 2, 25971),
            (0x82, 2, 26226)
        ]
    );
    crate::playback::prefer_english(&mut idx);
    assert_eq!(idx["audio_id"], 48513);
    assert_eq!(idx["audio_id"].as_u64().unwrap() & 0xff, 0x81);
    assert_eq!(idx["language"], "eng");
}
