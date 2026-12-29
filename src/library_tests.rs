use super::*;
use crate::library::scan;
use crate::{library::*, series};
use serde_json::{json, Value as V};
fn root() -> Settings {
    assert!(std::env::var_os("DISC_LIBRARY_DATA").is_some());
    let p = home().join(id()).join("Movies");
    fs::create_dir_all(&p).unwrap();
    Settings::load(&p)
}
fn video(s: &Settings, name: &str) -> PathBuf {
    let p = s.movies.join(name);
    fs::write(&p, name).unwrap();
    p
}
#[test]
#[ignore]
fn series_library_flat_sequels_tv_and_undo() {
    let s = root();
    let solo = video(&s, "Cinderella 2.mp4");
    let unrelated = video(&s, "Apollo 13.mp4");
    assert_eq!(on_save(&s.movies, &solo).unwrap(), None);
    let first = video(&s, "Cinderella (1950).mp4");
    let mut j = Job::new(first.clone(), None);
    j.phase = "Saved".into();
    j.saved = first.clone();
    j.persist().unwrap();
    let second = on_save(&s.movies, &solo).unwrap().unwrap();
    assert_eq!(second, s.movies.join("Cinderella/Cinderella 2.mp4"));
    assert_eq!(
        saved_job(&j.local()).unwrap().saved,
        s.movies.join("Cinderella/Cinderella (1950).mp4")
    );
    let third = video(&s, "Cinderella III - A Twist in Time (2007).mkv");
    assert!(on_save(&s.movies, &third).unwrap().unwrap().is_file());
    assert!(unrelated.is_file());
    assert_eq!(undo(&s).unwrap(), 1);
    assert_eq!(undo(&s).unwrap(), 2);
    assert!(solo.is_file() && first.is_file() && third.is_file());
    assert_eq!(saved_job(&j.local()).unwrap().saved, first);
    assert!(!s.movies.join("Cinderella").exists());
    let episode = video(&s, "South Park (1997) - S01E01.mp4");
    let ep2 = video(&s, "South_Park_(1997)_S02E26.mkv");
    let p = scan(&s, None, false).unwrap();
    assert_eq!(apply(&s, &p).unwrap(), 5);
    assert!(s
        .tv
        .join("South Park (1997)/Season 01/South Park (1997) - S01E01.mp4")
        .is_file());
    assert!(s
        .tv
        .join("South Park (1997)/Season 02/South Park (1997) - S02E26.mkv")
        .is_file());
    assert!(scan(&s, None, false).unwrap().changes.is_empty());
    assert_eq!(undo(&s).unwrap(), 5);
    assert!(episode.is_file() && ep2.is_file());
    fs::remove_file(j.local().join("job")).unwrap();
}
#[test]
#[ignore]
fn series_library_collisions_remakes_sidecars_and_changed_files() {
    let s = root();
    for name in [
        "Dumbo (1941).mp4",
        "Dumbo (2019).mp4",
        "Dumbo 2.mp4",
        "Blade2.mp4",
        "Blade.mp4",
        "Blade.srt",
        "Show S01E01.mp4",
        "Show S01E01.mkv",
    ] {
        video(&s, name);
    }
    let p = scan(&s, None, false).unwrap();
    assert_eq!(p.changes.len(), 0);
    assert!(p.issues.len() >= 3);
    video(&s, "Ice Age.mp4");
    video(&s, "Ice Age II.mp4");
    let p = scan(&s, None, false).unwrap();
    assert_eq!(p.changes.len(), 2);
    fs::write(&p.changes[1].from, b"edited file").unwrap();
    assert!(apply(&s, &p).is_err());
    assert!(p.changes[0].from.exists());
    let p = scan(&s, None, false).unwrap();
    apply(&s, &p).unwrap();
    fs::write(&p.changes[1].from, b"replacement").unwrap();
    assert!(undo(&s).is_err());
    assert_eq!(fs::read(&p.changes[1].from).unwrap(), b"replacement");
    assert!(p.changes[1].to.is_file());
}
fn title(i: u64, start: u64, ms: u64) -> V {
    json!({"title":i,"first_sector":start,"set":1,"expected_ms":ms,"sectors":ms,"chapter_count":3,
        "start_ms":[0,ms/3,ms*2/3],"chapter_sectors":[0,ms/3,ms*2/3],"pal":false,"wide":true,
        "tracks":[{"stream":0,"role":3,"lang":25966},{"stream":2,"role":1,"lang":25966}]})
}
#[test]
#[ignore]
fn series_library_26_episodes_play_all_and_reinsert() {
    let s = root();
    let ms = 1320000;
    let mut programs = vec![title(1, 0, ms * 26)];
    programs.extend((0..26).map(|i| title(i + 2, i * ms, ms)));
    programs.push(title(28, ms * 26, 125000));
    programs.push(title(29, 0, ms));
    let mut v = series::plan("SOUTH_PARK_S01D01", &programs, Some(0), false).unwrap();
    assert_eq!(v["confident"], true);
    assert_eq!(v["show"], "South Park");
    let mut job = Job::new(
        s.movies.clone(),
        Some(Drive {
            label: "SOUTH_PARK_S01D01".into(),
            key: "test".into(),
            ..Default::default()
        }),
    );
    v["identity"] = "test".into();
    let out = series::outputs(&v, &s).unwrap();
    assert_eq!(out.len(), 26);
    assert_eq!(out[25]["name"], "South Park - S01E26");
    assert_eq!(out[0]["selection"]["audio_id"], 48514);
    v["outputs"] = json!(out);
    v["tvroot"] = json!(s.tv);
    v["root"] = json!(s.movies);
    fs::create_dir_all(job.local()).unwrap();
    save(&job.batch_file(), &v.to_string()).unwrap();
    let dir = s.make_season("South Park", 1).unwrap();
    let cfg = Config {
        dest: dir.display().to_string(),
        eject: false,
        ..Config::load()
    };
    let (tx, rx) = std::sync::mpsc::channel();
    let source = PathBuf::from(std::env::var_os("DISC_LIBRARY_SAMPLE").unwrap());
    for (i, item) in out.iter().enumerate() {
        let mut child = job.clone();
        child.program = Some((i + 1, 26));
        child.name = item["name"].as_str().unwrap().into();
        child.trigger = "episode";
        child.persist().unwrap();
        save(
            &child.local().join("queen-proof.json"),
            &json!({"name":child.name,"bytes":file_count(&source)}).to_string(),
        )
        .unwrap();
        child.deliver(&tx, &cfg, &source, "test file").unwrap();
        if i == 24 {
            assert!(!batch_complete(&job.local()))
        }
        assert!(program_saved(&child.local(), item).is_some());
    }
    assert!(rx
        .try_iter()
        .all(|m| m.id == job.id && m.active() && m.program.is_none()));
    assert!(batch_complete(&job.local()));
    job.phase = "Saved".into();
    job.saved = dir.join("South Park - S01E01.mp4");
    job.persist().unwrap();
    let next = series::plan("SOUTH_PARK_SEASON_1_DISC_2", &programs, Some(0), false).unwrap();
    assert_eq!(next["first"], "0");
    assert_eq!(prior_episode(&s, &next), Some((27, "South Park".into())));
    let compact = series::plan("SOUTHPARKS01D02", &programs, Some(0), false).unwrap();
    assert_eq!(prior_episode(&s, &compact), Some((27, "South Park".into())));
    assert!(job.completed_here(&s));
    fs::write(dir.join("South Park - S01E14.mp4"), b"tampered").unwrap();
    assert!(!job.completed_here(&s));
    assert!(validate_programs(&job, &out, true).is_err());
    fs::remove_file(job.local().join("job")).unwrap();
}
#[test]
#[ignore]
fn series_library_chapter_clock_and_multiple_movies() {
    let s = root();
    let mut v = series::plan("EXAMPLE_S02", &[title(1, 0, 3960000)], Some(0), false).unwrap();
    assert_eq!(v["confident"], false);
    let episodes = series::outputs(&v, &s).unwrap();
    assert_eq!(episodes.len(), 3);
    assert_eq!(episodes[1]["selection"]["first_sector"], 1320000);
    assert_eq!(episodes[2]["selection"]["expected_ms"], 1320000);
    assert_eq!(episodes[1]["selection"]["start_ms"], json!([0]));
    v["items"][0]["ranges"] = "1-2,2-3".into();
    assert!(series::outputs(&v, &s).is_err());
    let mut m = series::plan(
        "DOUBLE_FEATURE",
        &[
            title(1, 0, 5920000),
            title(2, 5920000, 5700000),
            title(3, 12000000, 180000),
        ],
        Some(0),
        false,
    )
    .unwrap();
    assert_eq!(m["tv"], false);
    assert!(series::outputs(&m, &s).is_err());
    m["items"][0]["name"] = "First film".into();
    m["items"][1]["name"] = "Second film".into();
    let movies = series::outputs(&m, &s).unwrap();
    assert_eq!(movies.len(), 2);
    assert_eq!(movies[1]["dest"], json!(s.movies));
    m["items"][1]["name"] = "../escape".into();
    assert!(series::outputs(&m, &s).is_err());
}
#[test]
#[ignore]
fn series_library_preserves_feature_choices() {
    let root = PathBuf::from(std::env::var_os("DISC_SUPPLEMENT_FIXTURE").unwrap());
    let mut count = 0;
    for (folder, label) in [
        ("blade-30", "BLADE2"),
        ("cirque-27", "WORLDS_AWAY"),
        ("../wide/Italian", "ITALIAN_JOB"),
        ("../wide/Alice", "ALICE"),
    ] {
        let path = root.parent().unwrap().join(folder);
        let (all, unknown) = crate::playback::title_inventory(&path).unwrap();
        assert!(
            series::plan(label, &all, unknown, false).is_none(),
            "{label}"
        );
        count += all.len();
    }
    assert!(count > 10);
}

#[test]
#[ignore]
fn series_library_verified_batch_resume() {
    let s = root();
    let src = PathBuf::from(std::env::var_os("DISC_AUTOMATION_FIXTURE").unwrap());
    let cfg = Config {
        dest: s.movies.display().to_string(),
        auto: true,
        eject: true,
        queen: true,
        remote: false,
        detail: false,
        hw: false,
        height: 1080,
        quality: crate::quality::Quality::parse("maximum", "balanced").unwrap(),
        ..Config::load()
    };
    let d = Drive {
        root: s.movies.parent().unwrap().join("fake"),
        key: "batch-dry-run".into(),
        kind: "DVD".into(),
        label: "EXAMPLE_S01_D01".into(),
    };
    let mut j = Job::new(d.root.clone(), Some(d.clone()));
    j.phase = "Review".into();
    j.persist().unwrap();
    let mut plan = series::plan(
        &d.label,
        &[title(1, 0, 1320000), title(2, 1320000, 1320000)],
        Some(0),
        false,
    )
    .unwrap();
    plan["identity"] = json!(d.key);
    let mut meta = record(&src.join("selection.json")).unwrap();
    for i in 0..2 {
        meta["title"] = json!(i + 1);
        meta["set"] = json!(i + 1);
        plan["items"][i]["source"] = meta.clone();
        plan["items"][i]["chapters"] = json!(1);
    }
    save(&j.batch_file(), &plan.to_string()).unwrap();
    assert!(j
        .review_programs(r#"{"items":[{"title":1},{"title":1}]}"#, &cfg)
        .is_err());
    j.review_programs(
        r#"{"tv":true,"season":1,"first":1,"items":[{"title":1},{"title":2}]}"#,
        &cfg,
    )
    .unwrap();
    plan = record(&j.batch_file()).unwrap();
    let mut queen = record(&src.join("queen.json")).unwrap();
    for i in 0..2 {
        let mut child = j.clone();
        child.program = Some((i + 1, 2));
        let p = child.local().join("play-1");
        fs::create_dir_all(&p).unwrap();
        for f in ["quality.txt", "reader.log", "feature.mpg", "complete"] {
            fs::copy(src.join(f), p.join(f)).unwrap();
        }
        let selected = plan["outputs"][i]["selection"].clone();
        queen["selection"] = selected.clone();
        save(&p.join("selection.json"), &selected.to_string()).unwrap();
        save(&p.join("queen.json"), &queen.to_string()).unwrap();
    }
    let (tx, rx) = std::sync::mpsc::channel();
    j.queen_dvd(&tx, &cfg).unwrap();
    assert_eq!(j.phase, "Saved");
    assert!(j.completed_here(&s));
    let list = j.disc_programs().unwrap();
    let mut server = crate::bridge::State::default();
    let (mp_tx, _mp_rx) = std::sync::mpsc::channel();
    let endpoint = server.configure(
        &Config {
            mcp: true,
            share: false,
            advertise: false,
            ..cfg.clone()
        },
        mp_tx,
    );
    server.update(&[j.clone()]);
    let peer = s.store().join("test.peer");
    fs::create_dir_all(s.store()).unwrap();
    save(&peer, &format!("{endpoint}\n{}", server.key)).unwrap();
    let client = crate::net::Client::load(&peer).unwrap();
    fs::remove_file(peer).unwrap();
    client.rpc("initialize",json!({"protocolVersion":"2025-11-25","clientInfo":{"name":"Disc test","version":"1"},"capabilities":{}})).unwrap();
    let tools = client.rpc("tools/list", json!({})).unwrap();
    assert!(tools["tools"]
        .as_array()
        .unwrap()
        .iter()
        .any(|x| x["name"] == "disc_programs"));
    assert_eq!(
        client
            .call("disc_programs", json!({"job_id":j.id}))
            .unwrap(),
        list
    );
    let output = &list["outputs"][1]["output_id"];
    let download = client
        .call(
            "download_video",
            json!({"job_id":output,"offset":0,"length":64}),
        )
        .unwrap();
    assert_eq!(download["next"], 64);
    let validation = client
        .call("validate_output", json!({"job_id":output}))
        .unwrap();
    assert_eq!(
        validation["sha256"],
        crate::net::digest(&j.program_output(2).unwrap()).unwrap()
    );
    assert!(client
        .call(
            "download_video",
            json!({"job_id":format!("{}-p3",j.id),"offset":0,"length":64})
        )
        .is_err());
    assert_eq!(list["outputs"][1]["output_id"], format!("{}-p2", j.id));
    assert_eq!(
        j.program_output(2).unwrap(),
        s.season("Example", 1).unwrap().join("Example - S01E02.mp4")
    );
    assert!(j.program_output(0).is_err() && j.program_output(3).is_err());
    assert!(!list.to_string().contains("source"));
    assert_eq!(
        fs::read_dir(s.season("Example", 1).unwrap())
            .unwrap()
            .count(),
        2
    );
    let events = rx.try_iter().collect::<Vec<_>>();
    assert_eq!(events.iter().filter(|m| m.phase == "Saved").count(), 1);
    assert_eq!(
        events
            .iter()
            .filter(|m| m.note.contains("Ejecting"))
            .count(),
        1
    );
    let last1 = events
        .iter()
        .rposition(|m| m.note.starts_with("1/2"))
        .unwrap();
    let first2 = events
        .iter()
        .position(|m| m.note.starts_with("2/2"))
        .unwrap();
    assert!(last1 < first2);
    for i in 1..=2 {
        let path = j.local().join("programs").join(i.to_string());
        let proof = record(&path.join("queen-proof.json")).unwrap();
        assert_eq!(proof["frames"], 30);
        let done = saved_job(&path).unwrap();
        assert_eq!(file_count(&done.saved), proof["bytes"].as_u64().unwrap());
    }
    let (tx, rx) = std::sync::mpsc::channel();
    j.queen_dvd(
        &tx,
        &Config {
            eject: false,
            ..cfg
        },
    )
    .unwrap();
    assert_eq!(rx.try_iter().count(), 1);
    fs::remove_file(j.local().join("job")).unwrap();
}

#[test]
#[ignore]
fn series_library_terminal_probe_recovery() {
    let s = root();
    let cfg = Config {
        dest: s.movies.display().to_string(),
        height: 1080,
        quality: crate::quality::Quality::parse("maximum", "balanced").unwrap(),
        ..Config::load()
    };
    let drive = Drive {
        key: "disc".into(),
        kind: "DVD".into(),
        ..Default::default()
    };
    let dir = s.movies.parent().unwrap().join("cache");
    let p = dir.join("play-1");
    let second = dir.join("play-2");
    fs::create_dir_all(&p).unwrap();
    fs::create_dir_all(&second).unwrap();
    let log="dvdread debug: number of titles: 1\ndvdread debug: open VTS 1, for title 1\ndvdread debug: title 1 vts_title 1 pgc 1 pgn 1 start 0 end 2 blocks: 3\nmain debug: `dvdsimple:///D:/#1:1-1:25' successfully opened\ndvdread error: Failed next title, trying another: 1\nmain debug: EOF reached\n-- logger module stopped --";
    let idx = json!({"title":1,"set":1,"chapter_count":25,"first_sector":0,"sectors":3,"pal":false,"auto_feature":true,"identity":"disc"});
    save(&p.join("selection.json"), &idx.to_string()).unwrap();
    save(&p.join("quality.txt"), "maximum balanced 1080").unwrap();
    save(
        &p.join("navigation.log"),
        "DVD read failed. Check the disc and retry.",
    )
    .unwrap();
    fs::write(p.join("feature.mpg"), vec![1; 6144]).unwrap();
    save(&p.join("reader.log"), log).unwrap();
    save(&second.join("repeat.json"), "{}").unwrap();
    assert!(recover_last_probe(&dir, &drive, &cfg).unwrap().is_none());
    save(&second.join("repeat.json"), &idx.to_string()).unwrap();
    save(
        &p.join("reader.log"),
        &format!("dvdread error: read failed\n{log}"),
    )
    .unwrap();
    assert!(recover_last_probe(&dir, &drive, &cfg).is_err());
    save(&p.join("reader.log"), log).unwrap();
    let recovered = recover_last_probe(&dir, &drive, &cfg).unwrap().unwrap();
    assert_eq!(crate::playback::complete_read(&recovered).unwrap(), 6144);
}

#[test]
#[ignore]
fn series_library_movie_pair_queen_and_undo() {
    let s = root();
    let cfg = Config {
        dest: s.movies.display().to_string(),
        auto: true,
        eject: false,
        queen: true,
        remote: false,
        detail: false,
        hw: false,
        height: 1080,
        quality: crate::quality::Quality::parse("maximum", "balanced").unwrap(),
        ..Config::load()
    };
    let root = PathBuf::from(std::env::var_os("DISC_EPISODE_FIXTURE").unwrap());
    let d = Drive {
        root: root.clone(),
        key: "pair".into(),
        kind: "DVD".into(),
        label: "DOUBLE_FEATURE".into(),
    };
    let mut job = Job::new(root.clone(), Some(d.clone()));
    job.phase = "Review".into();
    job.persist().unwrap();
    let (all, _) = crate::playback::title_inventory(&root).unwrap();
    // Use the same review inputs as a long double feature with short test media.
    let mut plan = series::plan(
        &d.label,
        &[title(1, 0, 6000000), title(2, 6000000, 6000000)],
        Some(0),
        true,
    )
    .unwrap();
    plan["identity"] = json!(d.key);
    for i in 0..2 {
        plan["items"][i]["source"] = all[i].clone();
    }
    save(&job.batch_file(), &plan.to_string()).unwrap();
    job.review_programs(r#"{"tv":false,"items":[{"title":1,"name":"Example (1993)","ranges":"1"},{"title":2,"name":"Example II (1998)","ranges":"2"}]}"#,&cfg).unwrap();
    let plan = record(&job.batch_file()).unwrap();
    for i in 0..2 {
        let dir = job.local().join(format!("programs/{}/play-1", i + 1));
        fs::create_dir_all(&dir).unwrap();
        let sel = &plan["outputs"][i]["selection"];
        save(&dir.join("selection.json"), &sel.to_string()).unwrap();
        save(&dir.join("quality.txt"), "maximum balanced 1080").unwrap();
        let n = crate::playback::direct_program(&root, &dir, sel, &d.key).unwrap();
        save(&dir.join("complete"), &n.to_string()).unwrap();
    }
    let (tx, _rx) = std::sync::mpsc::channel();
    job.queen_dvd(&tx, &cfg).unwrap();
    let first = s.movies.join("Example/Example (1993).mp4");
    let second = s.movies.join("Example/Example II (1998).mp4");
    assert_eq!(job.phase, "Saved");
    assert_eq!(job.saved, first);
    assert_eq!(job.program_output(1).unwrap(), first);
    assert_eq!(job.program_output(2).unwrap(), second);
    assert!(batch_complete(&job.local()));
    assert_eq!(undo(&s).unwrap(), 2);
    assert_eq!(
        job.program_output(1).unwrap(),
        s.movies.join(first.file_name().unwrap())
    );
    assert_eq!(
        job.program_output(2).unwrap(),
        s.movies.join(second.file_name().unwrap())
    );
    assert_eq!(
        saved_job(&job.local()).unwrap().saved,
        job.program_output(1).unwrap()
    );
    assert!(batch_complete(&job.local()));
    // Leave the test account's saved-job list empty for the next test.
    fs::remove_file(job.local().join("job")).unwrap();
}

#[test]
fn specials_are_not_ads_or_an_unlabelled_season() {
    let mut movie = title(3, 0, 1528127);
    movie["cell_layout"] = "continuous".into();
    movie["chapter_count"] = 17.into();
    let mut other = title(4, 0, 1375875);
    other["cell_layout"] = "continuous".into();
    other["chapter_count"] = 18.into();
    for t in [&mut movie, &mut other] {
        let k = t["chapter_count"].as_u64().unwrap();
        let marks: Vec<_> = (0..k)
            .map(|i| i * t["expected_ms"].as_u64().unwrap() / k)
            .collect();
        t["start_ms"] = json!(marks);
        t["chapter_sectors"] = json!(marks);
    }
    other["set"] = 4.into();
    let mut trailer = title(2, 0, 275108);
    trailer["set"] = 2.into();
    let all = [trailer, movie.clone(), other];
    let named = series::plan("FROSTY_THE_SNOWMAN", &all, Some(0), false).unwrap();
    assert_eq!(named["confident"], true);
    assert_eq!(named["items"][0]["name"], "Frosty the Snowman (1969)");
    assert_eq!(named["items"][1]["name"], "Frosty Returns (1992)");
    assert_eq!(named["items"][2]["enabled"], false);
    for (label, unknown, manual) in [
        ("ANOTHER_DISC", Some(0), false),
        ("FROSTY_THE_SNOWMAN", None, false),
        ("FROSTY_THE_SNOWMAN", Some(0), true),
    ] {
        assert_eq!(
            series::plan(label, &all, unknown, manual).unwrap()["confident"],
            false
        )
    }
    let solo = series::plan("ANOTHER_FILM", &[movie.clone()], Some(0), false).unwrap();
    assert_eq!(solo["confident"], true);
    assert_eq!(
        series::plan("DVD", &[movie], Some(0), false).unwrap()["confident"],
        false
    );
}
#[test]
#[ignore]
fn saved_dvd_maps_select_without_menu() {
    let root = PathBuf::from(std::env::var_os("DISC_SUPPLEMENT_FIXTURE").unwrap());
    let mut covered = 0;
    for folder in [
        "blade-30",
        "cirque-27",
        "../wide/Italian",
        "../wide/Alice",
        "../wide/Both",
        "frost-32",
    ] {
        let path = root.parent().unwrap().join(folder);
        let (all, unknown) = crate::playback::title_inventory(&path).unwrap();
        let selected = crate::playback::indexed_movie(&all, unknown, "test");
        eprintln!(
            "{} indexed {:?}",
            folder,
            selected.as_ref().map(|v| (&v["title"], &v["wide"]))
        );
        let selected = if folder.ends_with("Alice") {
            // Unresolved 51-minute alternative and a sub-second end marker.
            assert!(selected.is_none());
            assert_eq!(unknown, Some(3076000));
            assert!(crate::series::full_chapter_map(&all[0]));
            let mut invalid = all[0].clone();
            invalid["exit_ms"] = json!(120000);
            assert!(!crate::series::full_chapter_map(&invalid));
            let mut j = Job::new(
                path.clone(),
                Some(crate::disc::Drive {
                    root: path.clone(),
                    key: "test".into(),
                    kind: "DVD".into(),
                    ..Default::default()
                }),
            );
            j.phase = "Saved".into();
            j.persist().unwrap();
            let mut choice = crate::playback::batch_selection(&all[0], 1, 28).unwrap();
            choice["identity"] = "test".into();
            save(&j.local().join("queen-proof.json"),&json!({"queen":{"selection":choice},"bytes":1,"frames":1,"chapters":27,"video_ms":choice["expected_ms"],"audio_hash":format!("SHA256={}","a".repeat(64))}).to_string()).unwrap();
            let known = crate::playback::indexed_movie(&all, unknown, "test").unwrap();
            assert_eq!(known["prior_feature"], true);
            fs::remove_file(j.local().join("job")).unwrap();
            Some(known)
        } else {
            selected
        };
        if folder == "frost-32" {
            let v = series::plan("FROSTY_THE_SNOWMAN", &all, unknown, false).unwrap();
            assert_eq!(v["confident"], true);
            let s = self::root();
            let rows = series::outputs(&v, &s).unwrap();
            assert_eq!(rows.len(), 2);
            assert_eq!(rows[0]["selection"]["title"], 3);
            assert_eq!(rows[1]["selection"]["title"], 4);
            let drive = Drive {
                label: "FROSTY_THE_SNOWMAN".into(),
                key: "fresh".into(),
                kind: "DVD".into(),
                root: path.clone(),
            };
            assert!(!crate::playback::bonus_disc(&drive));
            let mut insert = Job::new(path.clone(), Some(drive.clone()));
            insert.trigger = "auto";
            let cfg = Config {
                queen: true,
                auto: true,
                remote: false,
                detail: false,
                height: 1080,
                dest: s.movies.display().to_string(),
                ..Config::load()
            };
            let (tx, rx) = std::sync::mpsc::channel();
            insert.persist().unwrap(); // Job::spawn records a new job before scanning.
            let fresh = insert.batch_plan(&tx, &cfg, &drive).unwrap().unwrap();
            fs::remove_file(insert.local().join("job")).unwrap();
            assert!(rx.try_iter().all(|x| x.phase == "Scanning"));
            assert_eq!(fresh["approved"], true);
            assert_eq!(fresh["outputs"].as_array().unwrap().len(), 2);
            assert_eq!(fresh["outputs"][0]["selection"]["identity"], "fresh");
            assert_eq!(fresh["outputs"][0]["selection"]["title"], 3);
            assert_eq!(fresh["outputs"][1]["selection"]["title"], 4);
            assert!(selected.is_none());
            continue;
        }
        if folder == "blade-30" {
            assert!(selected.is_none(), "Bonus disc has no movie");
            continue;
        }
        if folder == "cirque-27" {
            assert!(!all.iter().find(|v| v["title"] == 18).unwrap()["commands"].is_null());
            assert!(selected.is_none(), "Command-driven title needs navigation");
            continue;
        }
        if let Some(v) = selected {
            assert_eq!(v["identity"], "test");
            assert_eq!(v["batch"], true);
            if folder.contains("Both") {
                assert_eq!(v["wide"], true);
                assert_eq!(v["title"], 2);
            } else {
                assert_eq!(v["wide"], false);
                assert_eq!(v["title"], 1);
            }
            let mut all = all.clone();
            let src = all.iter_mut().find(|x| x["title"] == v["title"]).unwrap();
            src["chapter_sectors"][1] = 0.into();
            assert!(crate::playback::indexed_movie(&all, unknown, "test").is_none());

            covered += 1;
        }
    }
    assert_eq!(covered, 3);
}
#[test]
fn source_floor_and_hdr_before_enhancement() {
    let s = |w, h| json!({"width":w,"height":h,"hdr":false,"format":"yuv420p"});
    assert!(keep_original(&s(3840, 1608), 2160, false));
    assert!(keep_original(&s(4096, 2160), 1080, true));
    assert!(keep_original(&s(7680, 4320), 1080, true));
    assert!(keep_original(&s(7680, 4320), 2160, false));
    assert!(keep_original(&s(2048, 1080), 1080, true));
    assert!(keep_original(&s(2560, 1080), 1080, false));
    assert!(keep_original(&s(1920, 1080), 1080, true));
    assert!(keep_original(&s(1920, 800), 1080, true));
    // Explicitly asking for 4K on a 1080p SDR progressive Blu-ray allows AI upscaling.
    assert!(!keep_original(&s(1920, 1080), 2160, true));
    assert!(!keep_original(&s(720, 480), 1080, true));
    let mut hdr = s(1280, 720);
    hdr["hdr"] = true.into();
    assert!(keep_original(&hdr, 2160, false));
    let mut hdr_1080 = s(1920, 1080);
    hdr_1080["hdr"] = true.into();
    assert!(keep_original(&hdr_1080, 2160, true));
}
#[test]
#[ignore]
fn uhd_with_queen_enabled() {
    let input = PathBuf::from(std::env::var_os("DISC_UHD").unwrap());
    for name in ["HDR PQ.mp4", "HDR PQ stream.m2ts"] {
        let s = root();
        let cfg = Config {
            dest: s.movies.display().to_string(),
            queen: true,
            detail: false,
            remote: false,
            height: 1080,
            eject: false,
            ..Config::load()
        };
        cfg.validate().unwrap();
        let path = input.join(name);
        let mut job = Job::new(path.clone(), None);
        let (tx, rx) = std::sync::mpsc::channel();
        let scheduler = JobScheduler::new(1).unwrap();
        let permit = scheduler.acquire(&job.stop).unwrap();
        job.run(&tx, &cfg, false, &scheduler, permit).unwrap();
        assert_eq!(job.phase, "Saved");
        assert!(job.note.contains("AI skipped"));
        let prof = source_metadata(&job.saved).unwrap();
        assert_eq!(prof["width"], 3840);
        assert_eq!(prof["height"], 2160);
        assert_eq!(prof["transfer"], "smpte2084");
        assert_eq!(prof["format"], "yuv420p10le");
        assert_eq!(prof["frame_rate"], json!([24, 1]));
        // The saved file must hold the same program as the source. Both are
        // read from the files themselves, so no media program is needed.
        assert!(preserved_tracks(
            &source_metadata(&path).unwrap(),
            &source_metadata(&job.saved).unwrap()
        ));
        assert!(rx.try_iter().all(|event| event.phase != "Selecting"));
        if name.ends_with(".mp4") {
            assert!(fs::read(path).unwrap() == fs::read(&job.saved).unwrap())
        }
        fs::remove_file(job.local().join("job")).unwrap();
    }
}

#[test]
#[ignore]
fn readable_bdmv_folder_keeps_uhd_in_queen_mode() {
    let s = root();
    let drive = s.movies.parent().unwrap().join("UHD SAMPLE");
    fs::create_dir_all(drive.join("BDMV/STREAM")).unwrap();
    fs::create_dir_all(drive.join("BDMV/PLAYLIST")).unwrap();
    fs::write(drive.join("BDMV/index.bdmv"), b"INDX0200").unwrap();
    let mut m = vec![0u8; 100];
    m[0..8].copy_from_slice(b"MPLS0200");
    m[11] = 40;
    m[47] = 1;
    m[51] = 32;
    m[52..61].copy_from_slice(b"00001M2TS");
    m[68..72].copy_from_slice(&90000u32.to_be_bytes());
    fs::write(drive.join("BDMV/PLAYLIST/00001.mpls"), &m).unwrap();
    let input = PathBuf::from(std::env::var_os("DISC_UHD").unwrap()).join("HDR PQ stream.m2ts");
    fs::copy(&input, drive.join("BDMV/STREAM/00001.m2ts")).unwrap();
    assert_eq!(crate::disc::kind(&drive), "Blu-ray");
    assert_eq!(crate::disc::scan(&drive).unwrap()[0].secs, 2);
    let cfg = Config {
        queen: true,
        auto: true,
        eject: false,
        remote: false,
        detail: false,
        height: 1080,
        dest: s.movies.display().to_string(),
        ..Config::load()
    };
    let mut j = Job::new(drive.clone(), None);
    let (tx, rx) = std::sync::mpsc::channel();
    let scheduler = JobScheduler::new(1).unwrap();
    // A two-second fixture deliberately needs approval at the runtime check.
    let permit = scheduler.acquire(&j.stop).unwrap();
    j.run(&tx, &cfg, false, &scheduler, permit).unwrap();
    assert_eq!(j.phase, "Review");
    let permit = scheduler.acquire(&j.stop).unwrap();
    j.run(&tx, &cfg, true, &scheduler, permit).unwrap();
    assert_eq!(j.phase, "Saved");
    assert!(rx.try_iter().any(|x| x.phase == "Reading"));
    assert!(preserved_tracks(
        &source_metadata(&input).unwrap(),
        &source_metadata(&j.saved).unwrap()
    ));
    assert!(j.note.contains("AI skipped"));
    fs::remove_file(j.local().join("job")).unwrap();
}

#[test]
#[ignore]
fn series_library_shared_exit_and_numbering() {
    let s = root();
    let path = PathBuf::from(std::env::var_os("DISC_SHARED_EXIT").unwrap());
    let (all, unknown) = crate::playback::title_inventory(&path).unwrap();
    let cfg = Config {
        dest: s.movies.display().to_string(),
        queen: true,
        height: 1080,
        remote: false,
        detail: false,
        ..Config::load()
    };
    let (tx, _rx) = std::sync::mpsc::channel();
    let plan = |season, disc, old: bool| {
        let d = Drive {
            kind: "DVD".into(),
            label: format!("DEXTER_SEASON_{season}_DISC_{disc}"),
            key: format!("test{season}-{disc}"),
            root: path.clone(),
        };
        let mut j = Job::new(path.clone(), Some(d.clone()));
        j.persist().unwrap();
        if old {
            save(
                &j.batch_file(),
                &json!({"identity":d.key,"tv":true,"tvroot":s.tv,"root":s.movies,"approved":false})
                    .to_string(),
            )
            .unwrap();
        }
        let v = j.batch_plan(&tx, &cfg, &d).unwrap().unwrap();
        assert_eq!(v["approved"], true);
        assert_eq!(v["outputs"].as_array().unwrap().len(), 3);
        (j, v)
    };
    let (mut j, v) = plan(1, 1, true);
    let dir = s.make_season("Dexter", 1).unwrap();
    for (i, expected) in [1179237, 1249865, 1162992].into_iter().enumerate() {
        let o = &v["outputs"][i];
        assert_eq!(o["selection"]["title"], i + 2);
        assert_eq!(o["selection"]["sectors"], expected);
        assert_eq!(o["selection"]["chapter_count"], 7);
        let mut child = j.clone();
        child.program = Some((i + 1, 3));
        child.phase = "Saved".into();
        child.name = o["name"].as_str().unwrap().into();
        child.saved = dir.join(format!("{}.mp4", child.name));
        fs::write(&child.saved, b"sample").unwrap();
        child.persist().unwrap();
        save(
            &child.local().join("queen-proof.json"),
            &json!({"name":child.name,"bytes":6}).to_string(),
        )
        .unwrap();
        if i == 0 {
            j.saved = child.saved
        }
    }
    j.phase = "Saved".into();
    j.persist().unwrap();
    let (next, n) = plan(1, 2, false);
    assert_eq!(n["outputs"][0]["name"], "Dexter - S01E04");
    for season in 2..=8 {
        let (other, n) = plan(season, 1, false);
        assert_eq!(n["outputs"][0]["name"], format!("Dexter - S{season:02}E01"));
        fs::remove_file(other.local().join("job")).unwrap();
    }
    let mut bad = all.clone();
    bad[0]["chapter_sectors"][7] = 0.into();
    assert_ne!(
        series::plan("DEXTER_SEASON_1_DISC_1", &bad, unknown, false).unwrap()["confident"],
        true
    );
    assert_ne!(
        series::plan("DEXTER_SEASON_1_DISC_1", &all, None, false).unwrap()["confident"],
        true
    );
    for job in [next, j] {
        fs::remove_file(job.local().join("job")).unwrap()
    }
}

#[test]
#[ignore]
fn reordered_tv_programs() {
    let path = PathBuf::from(std::env::var_os("DISC_DISC_TWO").unwrap());
    let (all, u) = crate::playback::title_inventory(&path).unwrap();
    for x in &all[..5] {
        eprintln!(
            "{} {} {} {} {} {} {} {}",
            x["title"],
            x["cell_layout"],
            x["expected_ms"],
            x["tracks"],
            x["commands"],
            x["duplicate_cells"],
            x["chapter_count"],
            series::full_chapter_map(x)
        );
    }
    for k in all[3].as_object().unwrap().keys() {
        if all[3][k] != all[4][k] {
            eprintln!("diff {k}");
        }
    }
    let mut v = series::plan("DEXTER_SEASON_1_DISC_2", &all, u, false).unwrap();
    assert_eq!(v["partition"], true);
    assert_eq!(v["confident"], true);
    v["first"] = "4".into();
    let o = series::outputs(&v, &root()).unwrap();
    assert_eq!(o.len(), 3);
    for (i, t) in [2, 3, 4].into_iter().enumerate() {
        assert_eq!(o[i]["selection"]["title"], t);
        assert_eq!(o[i]["episode"], 4 + i);
    }
}

#[test]
#[ignore]
fn shared_exit_adjacent_to_second_program() {
    let path = PathBuf::from(std::env::var_os("DISC_ADJACENT_EXIT").unwrap());
    let (mut all, unknown) = crate::playback::title_inventory(&path).unwrap();
    let mut v = series::plan("DEXTER_SEASON_2_DISC_2", &all, unknown, false).unwrap();
    assert_eq!(v["partition"], true);
    assert_eq!(v["confident"], true);
    assert_eq!(v["first"], "0");
    v["first"] = "4".into();
    let o = series::outputs(&v, &root()).unwrap();
    assert_eq!(o.len(), 3);
    for (i, ms) in [3178075, 3357054, 3214344].into_iter().enumerate() {
        let x = &o[i]["selection"];
        assert_eq!(x["expected_ms"], ms);
        assert_eq!(x["title"], i + 2);
        assert_eq!(x["language"], "eng");
        assert_eq!(o[i]["episode"], i + 4);
    }
    assert_eq!(o[1]["selection"]["exit_sector"], 2573199);
    all[2]["ordered_cells"][8][2] = 99.into();
    assert_ne!(
        series::plan("DEXTER_SEASON_2_DISC_2", &all, unknown, false).unwrap()["confident"],
        true
    );
}
