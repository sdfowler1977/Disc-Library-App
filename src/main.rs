#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
mod bridge;
mod capture;
mod command;
#[allow(dead_code)] mod disc_optical;
mod dvd_reader;
mod library;
#[allow(dead_code)] mod mp4_mux;
mod series;
#[allow(dead_code)] mod sr_engine;
#[cfg(any(windows,test))]mod detail;
mod disc;
mod reliability;
#[cfg(windows)] mod media;
#[cfg(target_os="linux")] #[path="linux_media.rs"] mod media;
#[cfg(windows)] mod native;
#[cfg(target_os="linux")] #[path="linux_native.rs"] mod native;
mod net;
mod paint;
mod quality;
mod restoration;
mod playback;
#[allow(dead_code)] mod dvd_remote;
mod queen;
mod queue;
mod ui;
fn main() {
    #[cfg(target_os="linux")] unsafe { extern "C"{fn umask(m:u32)->u32;} umask(0o077); }
    let a: Vec<_> = std::env::args().collect();
    if a.get(1).is_some_and(|s| s == "--serve") {
        if let Err(e) = bridge::headless(a.get(2).and_then(|s| s.parse().ok())) {
            eprintln!("{e}");
            std::process::exit(1)
        }
        return;
    }
    if a.get(1).is_some_and(|s| s == "--snapshot") {
        ui::run(
            None,
            a.get(2).map(String::as_str),
            a.get(3).map(String::as_str).unwrap_or(""),
        );
    } else if a.len() == 3 && a[1] == "--skip-disc" {
        ui::run(Some(&a[2]), None, "")
    } else if a.len() > 1 {
        match command::cli(&a) {
            Ok(s) => println!("{s}"),
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1)
            }
        }
    } else {
        ui::run(None, None, "")
    }
}
#[cfg(test)]
mod tests;

#[cfg(test)]
mod real_disc_fixture_tests {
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
            listed.iter().map(|t| (t.stream_id, t.channels)).collect::<Vec<_>>(),
            vec![(0x80, 6), (0x81, 6), (0x82, 2), (0x83, 2)]
        );

        let idx = title_index(&root, 2);
        assert_eq!(idx["chapter_count"], 29);
        let streams: Vec<(u64, u64)> = idx["tracks"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| (0x80 + t["stream"].as_u64().unwrap(), t["channels"].as_u64().unwrap()))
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
}

#[cfg(test)]
mod remap_fixture_tests {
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
            vec![(0x81, 6, 25966), (0x80, 2, 25966), (0x83, 2, 25971), (0x82, 2, 26226)]
        );
        crate::playback::prefer_english(&mut idx);
        assert_eq!(idx["audio_id"], 48513);
        assert_eq!(idx["audio_id"].as_u64().unwrap() & 0xff, 0x81);
        assert_eq!(idx["language"], "eng");
    }
}
