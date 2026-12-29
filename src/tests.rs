use crate::{bridge, detail::Filter, disc::*, queue::*};
use std::{
    fs,
    io::{Read, Write},
    net::TcpStream,
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc,
    },
    time::Duration,
};
// Declaration audits are independent of the operation being dispatched.
#[test]
fn shipped_widget_declarations() {
    crate::capture_studio_widgets::validate_shipped_declarations().unwrap();
    disc_library::studio_shell::validate_shipped_studio_shell().unwrap();
    disc_library::hdr_replay_widgets::validate_shipped_declarations().unwrap();
    crate::codec_widgets::validate_shipped_codec_declarations().unwrap();
    crate::jpeg2000_widgets::validate_shipped_declaration().unwrap();
    crate::dts_widgets::validate_shipped_declaration().unwrap();
    crate::monitor_picker::validate_shipped_declaration().unwrap();
    crate::restore_widgets::validate_shipped_restore_declarations().unwrap();
    crate::scaling_widgets::validate_shipped_scaling_declarations().unwrap();
}

#[test]
fn names() {
    assert_eq!(guess("HELLO_WORLD_2022_DVD"), "Hello World (2022)");
    assert_eq!(guess("DVD_VIDEO"), "");
    assert_eq!(clean("..\\.."), "");
    assert_eq!(clean("COM1"), "");
    assert_eq!(clean("Film: A/B"), "Film A B");
    assert_eq!(
        lookup("HORRORFEST3_BUTTERFLY_EFFECT_3"),
        "The Butterfly Effect 3 - Revelations (2009)"
    );
}
#[test]
fn generic_dvd_label_gets_a_stable_working_title() {
    let root = std::env::temp_dir().join(format!("disclib-dvd-fallback-{}", id()));
    fs::create_dir_all(&root).unwrap();
    let drive = Drive {
        root: root.clone(),
        label: "DVD_VIDEO".into(),
        key: "ce03d8f9-DVD_VIDEO".into(),
        kind: "DVD".into(),
    };
    assert_eq!(
        drive_title(&root, "DVD_VIDEO", &drive),
        "Untitled DVD ce03d8f9"
    );
    assert_eq!(guess("DVD_VIDEO"), "");
    fs::remove_dir_all(root).unwrap();
}
#[test]
fn details_do_not_touch_color() {
    let mut data = (0..6144).map(|k| (k % 220 + 16) as u8).collect::<Vec<_>>();
    let orig = data.clone();
    Filter::default().process(&mut data, 64, 64).unwrap();
    assert_eq!(&data[4096..], &orig[4096..]);
    assert_ne!(&data[..4096], &orig[..4096]);
    for (i, j) in data.iter().zip(orig) {
        assert!(i.abs_diff(j) <= 6)
    }
}
#[test]
fn split_dvd_cells() {
    let tmp = std::env::temp_dir().join(id());
    let root = tmp.join("VIDEO_TS");
    fs::create_dir_all(&root).unwrap();
    let mut ifo = vec![0u8; 4096];
    ifo[..12].copy_from_slice(b"DVDVIDEO-VTS");
    ifo[207] = 1;
    ifo[2049] = 1;
    ifo[2063] = 16;
    let p = 2064;
    ifo[p + 3] = 1;
    ifo[p + 4] = 1;
    ifo[p + 5] = 0x32;
    ifo[p + 233] = 240;
    ifo[p + 251] = 1;
    ifo[p + 263] = 2;
    fs::write(root.join("VTS_01_0.IFO"), ifo).unwrap();
    fs::write(root.join("VTS_01_0.VOB"), vec![9; 2048]).unwrap();
    fs::write(root.join("VTS_01_1.VOB"), vec![2; 4096]).unwrap();
    fs::write(root.join("VTS_01_2.VOB"), vec![3; 4096]).unwrap();
    let t = scan(&tmp).unwrap();
    assert_eq!(t.len(), 1);
    assert_eq!(t[0].secs, 5520);
    assert!(!review(&t));
    let dest = tmp.join("feature");
    stage(&t[0], &dest, |_, _| Ok(())).unwrap();
    assert_eq!(
        fs::read(dest).unwrap(),
        [vec![2; 2048], vec![3; 2048]].concat()
    );
    fs::remove_dir_all(tmp).unwrap();
}
#[test]
fn dvd_editions_through_direct_scan_and_queen() {
    let tmp = std::env::temp_dir().join(id());
    let root = tmp.join("VIDEO_TS");
    fs::create_dir_all(&root).unwrap();
    let mut vm = vec![0u8; 4096];
    vm[199] = 1;
    vm[2049] = 2;
    for set in 1..=2 {
        let r = 2056 + (set - 1) * 12;
        vm[r + 1] = 1;
        vm[r + 3] = 3;
        vm[r + 6] = set as u8;
        vm[r + 7] = 1;
        let mut a = vec![0u8; 6144];
        a[..12].copy_from_slice(b"DVDVIDEO-VTS");
        a[203] = 1;
        a[207] = 2;
        a[512] = if set == 1 { 0x43 } else { 0x4f };
        a[515] = 1;
        a[518..520].copy_from_slice(b"en");
        a[2049] = 1;
        a[2059] = 12;
        a[4097] = 1;
        a[4111] = 16;
        let p = 4112;
        a[p + 2] = 3;
        a[p + 3] = 3;
        a[p + 4] = 1;
        a[p + 5] = 0x30;
        a[p + 7] = 0xc0;
        a[p + 12] = 128;
        a[p + 231] = 236;
        a[p + 233] = 240;
        for i in 0..3 {
            a[2061 + 4 * i] = 1;
            a[2063 + 4 * i] = 1 + i as u8;
            a[p + 236 + i] = 1 + i as u8;
            let cell = p + 240 + 24 * i;
            a[cell + 5] = 0x30;
            a[cell + 7] = 0xc0;
            a[cell + 11] = i as u8;
            a[cell + 23] = i as u8;
        }
        if set == 1 {
            a[p + 240 + 48 + 23] = 3;
        }
        fs::write(root.join(format!("VTS_{set:02}_0.IFO")), a).unwrap();
        fs::write(
            root.join(format!("VTS_{set:02}_1.VOB")),
            vec![set as u8; 8192],
        )
        .unwrap();
    }
    fs::write(root.join("VIDEO_TS.IFO"), vm).unwrap();
    let list = scan(&tmp).unwrap();
    assert_eq!(list.len(), 2);
    assert!(!review(&list));
    assert!(list[0].label.contains("16:9"));
    assert!(list[1].label.contains("4:3"));
    assert!(list[0].len() < list[1].len());
    stage(&list[0], &tmp.join("movie"), |_, _| Ok(())).unwrap();
    assert_eq!(fs::read(tmp.join("movie")).unwrap(), vec![2; 6144]);
    let picked = crate::playback::preferred(&tmp, 1, 48512).unwrap();
    assert_eq!(picked["title"], 2);
    assert_eq!(picked["set"], 2);
    assert_eq!(picked["sectors"], 3);
    assert_eq!(picked["wide"], true);
    let mut idx=picked.clone();
    idx["identity"]=serde_json::json!("original");
    assert_eq!(idx["chapter_sectors"],serde_json::json!([0,1,2]));
    let rescue=crate::playback::sector_title(&tmp,&idx,"original").unwrap();
    assert_eq!(rescue.parts,list[0].parts);
    assert!(crate::playback::sector_title(&tmp,&idx,"different").is_err());
    let mut wrong = list.clone();
    wrong[1].edition.as_mut().unwrap().chapters[1] += 100000;
    assert!(review(&wrong));
    fs::remove_file(root.join("VTS_02_0.IFO")).unwrap();
    assert_eq!(
        crate::playback::preferred(&tmp, 1, 48512).unwrap()["wide"],
        false
    );
    fs::remove_dir_all(tmp).unwrap();
}
#[test]
fn blu_ray() {
    let tmp = std::env::temp_dir().join(id());
    let root = tmp.join("BDMV");
    fs::create_dir_all(root.join("PLAYLIST")).unwrap();
    fs::create_dir_all(root.join("STREAM")).unwrap();
    let mut pl = vec![0; 100];
    pl[..4].copy_from_slice(b"MPLS");
    pl[11] = 24;
    pl[31] = 1;
    pl[35] = 40;
    pl[36..45].copy_from_slice(b"00014M2TS");
    pl[52..56].copy_from_slice(&(45000u32 * 6000).to_be_bytes());
    fs::write(root.join("PLAYLIST/00000.mpls"), pl).unwrap();
    fs::write(root.join("STREAM/00014.m2ts"), vec![0; 4096]).unwrap();
    let t = scan(&tmp).unwrap();
    assert_eq!(t[0].secs, 6000);
    assert_eq!(t[0].len(), 4096);
    assert!(!review(&t));
    assert!(review(&[t[0].clone(), t[0].clone()]));
    fs::create_dir(tmp.join("AACS")).unwrap();
    assert!(scan(&tmp).is_err());
    fs::remove_dir_all(tmp).unwrap()
}
#[test]
fn gray_is_constant() {
    let mut data = vec![128; 48 * 48 * 3 / 2];
    Filter::default().process(&mut data, 48, 48).unwrap();
    assert!(data.iter().all(|&p| p == 128));
}
#[test]
fn settings_guardrails() {
    let mut c = Config::load();
    c.dest = "".into();
    assert!(c.validate().is_err());
    c.dest = std::env::temp_dir().display().to_string();
    c.watch = c.dest.clone();
    assert!(c.validate().is_err());
}
#[test]
#[ignore = "Needs a dedicated temporary DISC_LIBRARY_DATA"]
fn loopback_mcp() {
    let p = home();
    assert!(std::env::var_os("DISC_LIBRARY_DATA").is_some());
    fs::create_dir_all(&p).unwrap();
    let mut s = bridge::State::default();
    let (tx, _rx) = mpsc::channel();
    let mut cfg = Config::load();
    cfg.dest = p.display().to_string();
    cfg.mcp = true;
    let endpoint = s.configure(&cfg, tx);
    let addr = endpoint
        .strip_prefix("http://")
        .unwrap()
        .strip_suffix("/mcp")
        .unwrap();
    s.update(&[]);
    let request = |key: &str, body: &str| {
        let mut t = TcpStream::connect(addr).unwrap();
        write!(t,"POST /mcp HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {key}\r\nContent-Length: {}\r\n\r\n{body}",body.len()).unwrap();
        let mut r = String::new();
        t.read_to_string(&mut r).unwrap();
        r
    };
    let hello = r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25"}}"#;
    assert!(request("unauthorized", hello).contains("403 Forbidden"));
    assert!(request(&s.key, hello).contains("2025-11-25"));
    assert!(request(
        &s.key,
        r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#
    )
    .contains("202 Accepted"));
    assert!(request(
        &s.key,
        r#"{"jsonrpc":"2.0","method":"tools/list","id":"a"}"#
    )
    .contains("movie_queue"));
    assert!(request(
        &s.key,
        r#"{"jsonrpc":"2.0","method":"tools/call","id":1,"params":{"name":"movie_queue"}}"#
    )
    .contains("Active 0"));
    let report=request(&s.key,r#"{"jsonrpc":"2.0","method":"tools/call","id":7,"params":{"name":"disc_reliability","arguments":{}}}"#);
    assert!(report.contains("eligible_auto")&&report.contains("issues"));
    assert!(!report.contains("never-export-private-destination"));
    let change = r#"{"jsonrpc":"2.0","method":"tools/call","id":3,"params":{"name":"set_configuration","arguments":{"height":2160}}}"#;
    s.update(&[Job {
        phase: "Verifying".into(),
        ..Default::default()
    }]);
    assert!(request(&s.key, change).contains("Settings unlock"));
    assert!(s.changed().is_none());
    s.update(&[]);
    assert!(request(&s.key, change).contains("2160"));
    assert_eq!(s.changed().unwrap().height, 2160);
    let list = r#"{"jsonrpc":"2.0","method":"tools/call","id":4,"params":{"name":"list_jobs","arguments":{}}}"#;
    let mut j = Job::new(p.join("test.mpg"),None);
    j.phase = "Attention".into();
    j.persist().unwrap();
    let mut jobs = vec![j.clone()];
    s.update(&jobs);
    assert!(request(&s.key, list).contains("Attention"));
    j.phase = "Saved".into();
    j.saved = p.join("test.mp4");
    j.persist().unwrap();
    assert!(sync_saved(&mut jobs));
    s.update(&jobs);
    let reply = request(&s.key, list);
    assert!(reply.contains("Saved") && !reply.contains("Attention"));
    assert_eq!(jobs.len(),1);
    assert!(!sync_saved(&mut jobs));
    save(
        &p.join("settings"),
        &Config {
            mcp: false,
            height: 1080,
            ..cfg
        }
        .data(),
    )
    .unwrap();
}
#[test]
#[ignore = "Runs a real 15 second intake timer"]
fn recording_intake() {
    let root = std::env::temp_dir().join(id());
    fs::create_dir(&root).unwrap();
    fs::write(root.join("old.mp4"), vec![0; 5000]).unwrap();
    let active = Arc::new(AtomicBool::new(true));
    let rx = bridge::watch(root.display().to_string(), active.clone());
    std::thread::sleep(Duration::from_millis(500));
    let src = root.join("new.mp4");
    fs::write(&src, vec![0; 5000]).unwrap();
    assert_eq!(rx.recv_timeout(Duration::from_secs(25)).unwrap(), src);
    active.store(false, Ordering::Relaxed);
    fs::remove_dir_all(root).unwrap()
}
#[test]
#[ignore = "Provide a short SDR video via DISC_LIBRARY_SAMPLE"]
fn valid_and_incomplete_handoff() {
    let root = std::env::temp_dir().join(id());
    fs::create_dir(&root).unwrap();
    let mut cfg = Config::load();
    let exchange = root.join("exchange");
    fs::create_dir(&exchange).unwrap();
    cfg.dest = root.display().to_string();
    cfg.height = 1080;
    cfg.watch = String::new();
    cfg.ai = exchange.display().to_string();
    cfg.remote = true;
    let sample = PathBuf::from(std::env::var_os("DISC_LIBRARY_SAMPLE").unwrap());
    for good in [false, true] {
        let mut job = Job::new(sample.clone(), None);
        job.name = format!("Film {good}");
        let (tx, rx) = mpsc::channel();
        job.spawn(tx, cfg.clone(), false);
        let mut end = Job::default();
        for j in rx {
            if j.phase == "Waiting" {
                let dir = exchange.join(&j.remote_id);
                assert!(dir.join("request.json").is_file());
                let r = dir.join("result.mp4");
                if good {
                    fs::copy(&sample, r).unwrap();
                } else {
                    fs::write(r, [0; 8]).unwrap()
                }
                fs::write(dir.join("complete"), []).unwrap()
            }
            end = j;
        }
        assert_eq!(
            end.phase,
            if good { "Saved" } else { "Attention" },
            "{}",
            end.note
        );
        let output = root.join(format!("Film {good}.mp4"));
        assert!(!root.join(format!("Film {good}")).exists());
        assert_eq!(output.is_file(), good);
        if good {
            assert_eq!(end.saved, output);
            assert_eq!(fs::read(&output).unwrap(), fs::read(&sample).unwrap());
        }
    }
    fs::remove_dir_all(root).unwrap()
}

// The control-surface panel runs the commands the widget declaration
// carries, so the panel and the design never drift apart.
#[test]
fn the_control_surface_panel_runs_every_declared_command() {
    let declared = crate::catalog_widgets::midi_control_actions();
    assert!(!declared.is_empty(), "the widget declares its commands");
    for command in declared {
        let request = crate::ui::midi_request_for(
            command,
            "Live",
            "note:36",
            "toggle_recording",
            true,
        )
        .unwrap_or_else(|| panic!("the panel has no request for {command}"));
        let action = request["action"]
            .as_str()
            .unwrap_or_else(|| panic!("the request for {command} names no action"));
        assert!(!action.is_empty(), "{command} names an empty action");
        assert!(
            !crate::ui::midi_command_note(command).is_empty(),
            "{command} prints no line"
        );
    }
    // A command the declaration does not carry runs nothing.
    assert!(crate::ui::midi_request_for(
        "midi_not_declared",
        "Live",
        "note:36",
        "toggle_recording",
        true
    )
    .is_none());
}

// The window's requests reach the operation through the same argument merge
// the served surface uses, so a pad bound in the window is a pad the
// surface sends.
#[test]
fn the_window_request_reaches_the_control_surface_operation() {
    let _env_lock = crate::overrides::test_env_lock();
    let data = crate::overrides::TestDataDir::new("midi-window-request");
    // The host names the port the surface sends from.
    std::fs::write(
        data.path.join("studio.json"),
        r#"{"mode":"basic","overrides":{"midi.input_device":"/dev/snd/midiC0D0"},"profile":{},"proposals":{}}"#,
    )
    .expect("the host settings are written");
    let request = crate::engine_cli::operation_input(
        "midi_control",
        r#"{"action":"bind","profile":"Live","trigger":"note:36","target":"toggle_recording"}"#,
        true,
    )
    .expect("the window request is accepted");
    assert_eq!(request["action"], "bind");
    assert_eq!(request["profile"], "Live");
    assert_eq!(request["trigger"], "note:36");
    assert_eq!(request["target"], "toggle_recording");
    // The host's own settings ride along with the request.
    assert_eq!(request["input_device"], "/dev/snd/midiC0D0");
    // A field the operation does not take is refused.
    let refused = crate::engine_cli::operation_input(
        "midi_control",
        r#"{"action":"bind","profile":"Live","trigger":"note:36","target":"toggle_recording","colour":"red"}"#,
        true,
    );
    assert!(refused.is_err(), "an unknown field is refused");
}

#[test]
fn midi_panel_port_formatting_and_profile_save_preserve_bindings() {
    let _env_lock = crate::overrides::test_env_lock();
    let _data = crate::overrides::TestDataDir::new("midi-panel-regression");
    let inputs = vec![("0".to_owned(), "Pad Controller (0)".to_owned())];
    let outputs = vec![("0".to_owned(), "Synth Output (0)".to_owned())];
    assert_eq!(
        crate::ui::midi_port_label(&inputs, "0"),
        "Pad Controller (0)"
    );
    assert_eq!(
        crate::ui::midi_port_label(&inputs, ""),
        "Pad Controller (0) (auto)"
    );
    assert_eq!(crate::ui::midi_port_label(&[], ""), "None detected");
    let summary = crate::ui::midi_ports_summary(&inputs, &outputs);
    assert!(summary.contains("Pad Controller (0)"), "{summary}");
    assert!(summary.contains("Synth Output (0)"), "{summary}");

    // Exercise GUI profile_save -> bind -> profile_save via the exact request builder
    // and host operation path: existing bindings must be preserved.
    let save_req = crate::ui::midi_request_for("midi_profile_save", "Live", "", "", true)
        .expect("save request");
    let bind_req = crate::ui::midi_request_for(
        "midi_bind",
        "Live",
        "note:36",
        "toggle_recording",
        true,
    )
    .expect("bind request");
    crate::midi_control_operation::operation(&save_req).expect("create profile");
    crate::midi_control_operation::operation(&bind_req).expect("bind trigger");
    let resaved = crate::midi_control_operation::operation(&save_req).expect("resave profile");
    assert_eq!(
        resaved["profile"]["bindings"]
            .as_array()
            .expect("bindings")
            .len(),
        1,
        "GUI profile save must preserve existing bindings: {resaved}"
    );

    // Exercise the GUI catalog request and parser through the host operation path.
    let actions_req =
        crate::ui::midi_request_for("midi_actions", "Live", "", "", true).expect("actions request");
    assert_eq!(actions_req["action"], "actions");
    let catalog = crate::midi_control_operation::operation(&actions_req).expect("actions catalog");
    assert_eq!(
        catalog["actions"],
        disc_library::midi_control::action_catalog()
    );
    assert_eq!(
        catalog["triggers"],
        disc_library::midi_control::trigger_catalog()
    );
    let (actions, triggers) = crate::ui::parse_midi_catalog(&catalog);
    assert_eq!(actions.len(), disc_library::midi_control::MidiAction::catalog().len());
    assert_eq!(triggers.len(), 6);
    assert!(actions.iter().any(|(kind, _)| kind == "toggle_recording"));
    assert!(actions.iter().any(|(kind, _)| kind == "library_report"));
    assert!(actions.iter().any(|(kind, _)| kind == "activate_profile"));
}
