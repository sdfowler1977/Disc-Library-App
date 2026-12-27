use crate::conversion_profiles::{
    self as profiles, Profile as ConversionProfile, Stem as ConversionStem,
};

#[test]
fn conversion_profiles_editor_runs_a_movie_and_all_tabs_fit() {
    let _lock = crate::overrides::test_env_lock();
    let data = crate::overrides::TestDataDir::new("conversion-panel");
    let src = data.path.join("game.m2v");
    use crate::media_pipeline::mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};
    fs::write(
        &src,
        generate_mpeg2_clip(&Mpeg2ClipSpec {
            width: 64,
            height: 48,
            aspect: VideoAspect::Ratio4x3,
            frame_count: 6,
            telecined: false,
            letterboxed: false,
            luma_level: 96,
        }),
    )
    .unwrap();
    let mut app = App::new(start(true));
    app.action("open_converter").unwrap();
    app.action("lib:convert-profile:toggle").unwrap();
    app.action("lib:edit:convert-src").unwrap();
    app.input(src.to_str().unwrap());
    app.action("lib:convert-profile:goal:share").unwrap();
    app.action("lib:convert-profile:tab:1").unwrap();
    app.action("lib:convert-profile:rc:vbr_1pass").unwrap();
    app.action("lib:edit:profile-target").unwrap();
    app.input("5000");
    app.action("lib:edit:profile-buffer").unwrap();
    app.input("8000");
    app.action("lib:convert-profile:multipass:quarter_res").unwrap();
    app.action("lib:convert-profile:tab:2").unwrap();
    app.action("lib:convert-profile:audio_codec:flac").unwrap();
    app.action("lib:convert-profile:audio_depth:16").unwrap();
    app.action("lib:edit:profile-audio-bitrate").unwrap();
    app.input("256");
    app.action("lib:edit:profile-audio-rate").unwrap();
    app.input("96000");
    app.action("lib:edit:profile-stem").unwrap();
    app.input("Voice");
    app.action("lib:edit:profile-channels").unwrap();
    app.input("2,1");
    app.action("lib:convert-profile:add").unwrap();
    app.action("lib:convert-profile:tab:3").unwrap();
    app.action("lib:edit:profile-scene-threshold").unwrap();
    app.input("38");
    app.action("lib:convert-profile:tab:0").unwrap();
    app.action("lib:edit:profile-workers").unwrap();
    app.input("3");
    app.action("lib:edit:profile-name").unwrap();
    app.input("web");
    app.action("lib:convert-profile:save").unwrap();
    app.action("lib:convert-profile:goal:edit").unwrap();
    app.action("lib:convert-profile:next").unwrap();
    let p = app.lib.profiles.resolve().unwrap();
    assert_eq!(
        (p.target_kbps, p.rate_control.as_str()),
        (5000, "vbr_1pass")
    );
    assert_eq!(p.buffer_size_kbps, Some(8000));
    assert_eq!(p.multipass.as_deref(), Some("quarter_res"));
    assert_eq!(p.audio_codec.as_deref(), Some("flac"));
    assert_eq!(p.audio_bit_depth, Some(16));
    assert_eq!(p.audio_bitrate_kbps, Some(256));
    assert_eq!(p.audio_sample_rate, Some(96000));
    assert_eq!(p.scene_threshold, Some(38));
    assert_eq!(p.stems[0].channels, [2, 1]);
    for i in 0..4 {
        app.action(&format!("lib:convert-profile:tab:{i}")).unwrap();
        for (w, h) in [(920, 610), (1200, 750), (1920, 1080)] {
            let mut canvas = Canvas::new(w, h);
            app.draw(&mut canvas);
            if let Some(dir) = std::env::var_os("DISC_PROFILE_PANEL_IMAGES").filter(|_| w == 1200) {
                canvas.save(
                    PathBuf::from(dir)
                        .join(format!("panel-{i}.bmp"))
                        .to_str()
                        .unwrap(),
                );
            }
            assert!(app.hits.iter().any(|hit| hit.action == "lib:convert-run"));
            for (idx, a) in app.hits.iter().enumerate() {
                assert!(
                    a.x >= 0 && a.y >= 0 && canvas.px(a.x + a.w) <= w && canvas.px(a.y + a.h) <= h,
                    "{}",
                    a.action
                );
                for b in &app.hits[idx + 1..] {
                    assert!(
                        a.x + a.w <= b.x
                            || b.x + b.w <= a.x
                            || a.y + a.h <= b.y
                            || b.y + b.h <= a.y,
                        "{} overlaps {}",
                        a.action,
                        b.action
                    );
                }
            }
        }
    }
    app.action("lib:convert-profile:goal:edit").unwrap();
    app.action("lib:edit:profile-label").unwrap();
    app.input("Game start");
    app.action("lib:edit:profile-frame").unwrap();
    app.input("2");
    app.action("lib:convert-profile:mark:cut").unwrap();
    app.action("lib:convert-run").unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    while app.lib.convert_job.is_some() && Instant::now() < deadline {
        app.poll();
        thread::sleep(Duration::from_millis(10));
    }
    assert!(app.lib.note.starts_with("Done"), "{}", app.lib.note);
    assert!(fs::read_to_string(src.with_extension("xml"))
        .unwrap()
        .contains("<name>Game start</name>"));

    // Verify GUI Batch profiles editor also converts an audio-only WAV file end-to-end.
    let wav = data.path.join("voice.wav");
    let pcm: Vec<i32> = (0..4800 * 2)
        .map(|i| ((i as f64 * 0.05).sin() * 10_000.0).round() as i32)
        .collect();
    crate::file_convert::write_wav(&wav, 48_000, 2, 16, &pcm).unwrap();
    app.action("lib:edit:convert-src").unwrap();
    app.input(wav.to_str().unwrap());
    app.action("lib:convert-profile:goal:edit").unwrap();
    app.action("lib:convert-run").unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    while app.lib.convert_job.is_some() && Instant::now() < deadline {
        app.poll();
        thread::sleep(Duration::from_millis(10));
    }
    assert!(
        app.lib.note.starts_with("Done") && app.lib.note.contains("Audio"),
        "expected audio completion status, got: {}",
        app.lib.note
    );
    assert!(wav.with_extension("mov").is_file());
}

#[derive(Default)]
struct ProfilePanel {
    open: bool,
    tab: usize,
    goal: String,
    preset: ConversionProfile,
    fields: std::collections::BTreeMap<String, String>,
    markers: Vec<serde_json::Value>,
}
impl ProfilePanel {
    fn select(&mut self, id: &str) -> R<()> {
        let p = profiles::load(id)?;
        self.goal = id.into();
        for (key, value) in [
            (
                "name",
                if profiles::GOALS.iter().any(|g| g.0 == id) {
                    String::new()
                } else {
                    id.into()
                },
            ),
            ("target", p.target_kbps.to_string()),
            ("max", p.max_kbps.to_string()),
            (
                "buffer",
                p.buffer_size_kbps
                    .map(|v| v.to_string())
                    .unwrap_or_default(),
            ),
            ("qp", p.quantizer.to_string()),
            ("gop", p.keyframe_interval.to_string()),
            (
                "cfr",
                p.cfr.map(|(n, d)| format!("{n}/{d}")).unwrap_or_default(),
            ),
            ("offset", p.audio_offset_ms.to_string()),
            ("drift", p.drift_ppm.to_string()),
            (
                "audio-bitrate",
                p.audio_bitrate_kbps
                    .map(|v| v.to_string())
                    .unwrap_or_default(),
            ),
            (
                "audio-rate",
                p.audio_sample_rate
                    .map(|v| v.to_string())
                    .unwrap_or_default(),
            ),
            (
                "scene-threshold",
                p.scene_threshold
                    .map(|v| v.to_string())
                    .unwrap_or_default(),
            ),
            ("track", "1".into()),
            ("channels", String::new()),
            ("delay", "0".into()),
            ("stem", String::new()),
        ] {
            self.fields.insert(format!("profile-{key}"), value);
        }
        for key in ["reference", "label", "frame", "end", "origin", "workers"] {
            self.fields.entry(format!("profile-{key}")).or_default();
        }
        self.preset = p;
        Ok(())
    }
    fn value(&self, key: &str) -> &str {
        self.fields
            .get(&format!("profile-{key}"))
            .map_or("", |s| s.trim())
    }
    fn number<T: std::str::FromStr>(&self, key: &str) -> R<T> {
        self.value(key)
            .parse()
            .map_err(|_| format!("Enter a valid {key} number"))
    }
    fn opt_number<T: std::str::FromStr>(&self, key: &str) -> R<Option<T>> {
        let raw = self.value(key);
        if raw.is_empty() {
            Ok(None)
        } else {
            raw.parse()
                .map(Some)
                .map_err(|_| format!("Enter a valid {key} number"))
        }
    }
    fn resolve(&self) -> R<ConversionProfile> {
        let mut p = self.preset.clone();
        p.audio_offset_ms = self.number("offset")?;
        p.drift_ppm = self.number("drift")?;
        p.audio_bitrate_kbps = self.opt_number("audio-bitrate")?;
        p.audio_sample_rate = self.opt_number("audio-rate")?;
        p.scene_threshold = self.opt_number("scene-threshold")?;
        if p.codec.starts_with("h264") {
            if !matches!(p.rate_control.as_str(), "cqp" | "crf") {
                p.target_kbps = self.number("target")?;
            }
            p.max_kbps = if p.rate_control == "cbr" {
                p.target_kbps
            } else if p.rate_control == "cqp" {
                p.max_kbps
            } else {
                self.number("max")?
            };
            p.buffer_size_kbps = if p.rate_control == "cqp" {
                None
            } else {
                self.opt_number("buffer")?
            };
            if p.codec != "h264_intra" {
                p.keyframe_interval = self.number("gop")?;
            }
            if matches!(p.rate_control.as_str(), "cqp" | "crf") {
                p.quantizer = self.number("qp")?;
            }
        } else {
            p.buffer_size_kbps = self.opt_number("buffer")?;
        }
        let fps = self.value("cfr");
        p.cfr = if fps.is_empty() {
            None
        } else {
            let (n, d) = fps.split_once('/').unwrap_or((fps, "1"));
            Some((
                n.parse().map_err(|_| "Invalid frame rate")?,
                d.parse().map_err(|_| "Invalid frame denominator")?,
            ))
        };
        p.validate()?;
        Ok(p)
    }
}

impl App {
    fn profile_action(&mut self, key: &str) -> R<()> {
        let editor = &mut self.lib.profiles;
        self.lib.field.clear();
        let mut sync = false;
        match key {
            "toggle" => {
                if editor.goal.is_empty() {
                    let default = self
                        .studio_settings
                        .get_text("conversion_profiles")
                        .ok()
                        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
                        .and_then(|v| v["profile"].as_str().map(str::to_owned));
                    editor
                        .select(default.as_deref().unwrap_or("edit"))
                        .or_else(|_| editor.select("edit"))?;
                }
                editor.open = !editor.open;
                editor.tab = 0;
                sync = true;
            }
            "save" => {
                let p = editor.resolve()?;
                profiles::save(editor.value("name"), &p)?;
                self.lib.note = format!("Saved profile {}", editor.value("name"));
            }
            "load" => {
                let name = editor.value("name").to_owned();
                editor.select(&name)?;
                self.lib.note = format!("Loaded {name}");
                sync = true;
            }
            "next" => {
                let list =
                    profiles::operation(&serde_json::json!({"action":"list"}), |_, _| Ok(()))?;
                let names = list["saved"].as_array().unwrap();
                if names.is_empty() {
                    return Err("No saved profiles yet".into());
                }
                let i = names
                    .iter()
                    .position(|n| n == editor.value("name"))
                    .map_or(0, |i| (i + 1) % names.len());
                editor.select(names[i].as_str().unwrap())?;
                sync = true;
            }
            "check" => {
                editor.resolve()?;
                self.lib.note =
                    "Profile settings are valid. Source channels are checked when you convert."
                        .into();
            }
            "sidecars" => {
                editor.preset.sidecars = !editor.preset.sidecars;
                editor.preset.detect_scenes &= editor.preset.sidecars;
            }
            "scenes" => {
                editor.preset.detect_scenes = !editor.preset.detect_scenes;
                if editor.preset.detect_scenes {
                    editor.preset.sidecars = true;
                }
            }
            "drop" => {
                editor.preset.drop_frame = match editor.preset.drop_frame {
                    None => Some(false),
                    Some(false) => Some(true),
                    Some(true) => None,
                }
            }
            "add" => {
                let channels = if editor.value("channels").is_empty() {
                    vec![]
                } else {
                    editor
                        .value("channels")
                        .split(',')
                        .map(|c| {
                            c.trim()
                                .parse::<usize>()
                                .map_err(|_| "Enter comma-separated channel numbers")
                        })
                        .collect::<Result<Vec<_>, _>>()?
                };
                let mut p = editor.resolve()?;
                p.stems.push(ConversionStem {
                    name: editor.value("stem").into(),
                    track: editor.number("track")?,
                    channels,
                    offset_ms: editor.number("delay")?,
                });
                p.validate()?;
                editor.preset = p;
            }
            "undo-stem" => {
                editor.preset.stems.pop();
            }
            "undo-marker" => {
                editor.markers.pop();
            }
            "export" => return self.start_profile_job(true),
            _ if key.starts_with("goal:") => {
                editor.select(&key[5..])?;
                sync = true;
            }
            _ if key.starts_with("tab:") => {
                editor.tab = key[4..].parse().map_err(|_| "Invalid tab")?
            }
            _ if key.starts_with("codec:") => {
                let codec = &key[6..];
                let p = &mut editor.preset;
                p.codec = codec.into();
                if codec.starts_with("h264") {
                    if p.rate_control == "intra"
                        || (codec == "h264_intra" && p.rate_control == "vbr_2pass")
                    {
                        p.rate_control = "crf".into();
                    }
                } else {
                    p.rate_control = "intra".into();
                    p.container = if codec == "ffv1" { "mkv" } else { "mov" }.into();
                    sync = true;
                }
            }
            _ if key.starts_with("format:") => {
                editor.preset.container = key[7..].into();
                sync = true;
            }
            _ if key.starts_with("rc:") => editor.preset.rate_control = key[3..].into(),
            _ if key.starts_with("multipass:") => {
                let mode = &key["multipass:".len()..];
                editor.preset.multipass = if mode == "auto" {
                    None
                } else {
                    Some(mode.into())
                };
            }
            _ if key.starts_with("audio_codec:") => {
                let codec = &key["audio_codec:".len()..];
                editor.preset.audio_codec = if codec == "auto" {
                    None
                } else {
                    Some(codec.into())
                };
            }
            _ if key.starts_with("audio_depth:") => {
                let depth = &key["audio_depth:".len()..];
                editor.preset.audio_bit_depth = match depth {
                    "auto" => None,
                    "16" => Some(16),
                    "24" => Some(24),
                    _ => return Err("Unsupported audio bit depth".into()),
                };
            }
            _ if key.starts_with("mark:") => {
                let frame: u64 = editor.number("frame")?;
                let label = editor.value("label");
                profiles::check_text(label)?;
                let mut m = serde_json::json!({"kind":&key[5..],"frame":frame,"label":label});
                if !editor.value("end").is_empty() {
                    let end: u64 = editor.number("end")?;
                    if end <= frame {
                        return Err("End frame must follow the marker".into());
                    }
                    m["end_frame"] = serde_json::json!(end);
                }
                editor.markers.push(m);
                editor.preset.sidecars = true;
            }
            _ => return Err("Unknown profile control".into()),
        }
        if sync {
            if self.lib.convert_out.is_empty()
                || self.lib.convert_out == self.lib.convert_suggestion
            {
                self.sync_convert_output();
            } else if editor.open && !std::path::Path::new(self.lib.convert_src.trim()).is_dir() {
                self.lib.convert_out = std::path::Path::new(self.lib.convert_out.trim())
                    .with_extension(&editor.preset.container)
                    .display()
                    .to_string();
            }
        }
        Ok(())
    }

    fn start_profile_job(&mut self, export: bool) -> R<()> {
        if self.lib.convert_job.is_some() {
            return Err("Conversion already running".into());
        }
        let editor = &self.lib.profiles;
        let p = editor.resolve()?;
        let src = self.lib.convert_src.trim();
        let out = self.lib.convert_out.trim();
        if src.is_empty() || out.is_empty() {
            return Err("Choose a source and output".into());
        }
        let mut request = serde_json::json!({"action":if export{"export"}else{"apply"},"source":src,"output":out,
            "overrides":p,"markers":editor.markers});
        if !editor.value("origin").is_empty() {
            request["start_frame"] = serde_json::json!(editor.number::<u64>("origin")?);
        }
        if !export && !editor.value("workers").is_empty() {
            request["workers"] = serde_json::json!(editor.number::<usize>("workers")?);
        }
        if !editor.value("reference").is_empty() {
            request["reference"] = serde_json::json!(editor.value("reference"));
        }
        let (tx, rx) = mpsc::channel();
        self.lib.convert_job = Some(rx);
        self.lib.convert_pct = 0.;
        self.lib.note = "Reading media…".into();
        thread::spawn(move || {
            let res = crate::engine_cli::sync_memory_budget_settings()
                .and_then(|_| {
                    profiles::operation(&request, |f, label| {
                        tx.send(ConvertEvent::Progress(
                            f,
                            format!("{:.0}%  {label}", f * 100.),
                        ))
                        .map_err(|_| "Converter closed".to_owned())
                    })
                })
                .and_then(|r| {
                    if r["failed"].as_u64().is_some_and(|n| n > 0) {
                        Err(format!(
                            "{} converted, {} failed. {}",
                            r["converted"],
                            r["failed"],
                            r["errors"][0]["error"].as_str().unwrap_or_default()
                        ))
                    } else if let Some(count) = r["converted"].as_u64() {
                        Ok(format!("{count} files converted"))
                    } else if r["media_kind"].as_str() == Some("audio") {
                        Ok(format!(
                            "Audio {} Hz · {} ch · {}",
                            r["audio_sample_rate"],
                            r["audio_channels"],
                            r["xml"]
                                .as_str()
                                .or_else(|| r["media"].as_str())
                                .unwrap_or_default()
                        ))
                    } else {
                        Ok(format!(
                            "{} frames · {}",
                            r["frames"],
                            r["xml"]
                                .as_str()
                                .or_else(|| r["media"].as_str())
                                .unwrap_or_default()
                        ))
                    }
                });
            let _ = tx.send(ConvertEvent::Done(res));
        });
        Ok(())
    }
    fn profile_field(
        &mut self,
        c: &mut Canvas,
        x: i32,
        y: i32,
        w: i32,
        key: &str,
        label: &str,
        hint: &str,
    ) {
        c.txt(x, y, w, label, 13, true, CYAN);
        let text = self.lib.profiles.value(key).to_owned();
        self.disc_field(c, x, y + 21, w, &format!("profile-{key}"), &text, hint);
    }
    fn profile_panel(&mut self, c: &mut Canvas, x: i32, t: i32, span: i32, bottom: i32) {
        let p = self.lib.profiles.preset.clone();
        let tab = self.lib.profiles.tab;
        let right = x + span;
        let gap = 8;
        let col = (span - 3 * gap) / 4;
        for (i, title) in [
            "Standard Auto",
            "Professional video",
            "Audio stems",
            "Markers & XML",
        ]
        .iter()
        .enumerate()
        {
            self.tab_btn(
                c,
                x + i as i32 * (col + gap),
                t + 226,
                col,
                34,
                &format!("lib:convert-profile:tab:{i}"),
                title,
                i == tab,
                false,
            );
        }
        let y = t + 275;
        let button = |app: &mut App, c: &mut Canvas, x, y, w, key: &str, label: &str, active| {
            app.btn(
                c,
                x,
                y,
                w,
                32,
                &format!("lib:convert-profile:{key}"),
                label,
                if active { 2 } else { 0 },
            );
        };
        match tab {
            0 => {
                for (i, (id, label)) in profiles::GOALS.iter().enumerate() {
                    button(
                        self,
                        c,
                        x + i as i32 * (col + gap),
                        y,
                        col,
                        &format!("goal:{id}"),
                        label,
                        self.lib.profiles.goal == *id,
                    );
                }
                let detail = if p.sidecars {
                    "Movie, chapters and XML timeline"
                } else {
                    "Movie with source chapters"
                };
                let routing = if p.stems.is_empty() {
                    "all audio tracks".to_owned()
                } else if p.stems.len() == 1 {
                    "1 stem".to_owned()
                } else {
                    format!("{} stems", p.stems.len())
                };
                c.txt(
                    x,
                    y + 42,
                    span,
                    &format!("{detail}  ·  {routing}  ·  {}", p.container.to_uppercase()),
                    15,
                    true,
                    WHITE,
                );
                self.profile_field(
                    c,
                    x,
                    y + 70,
                    span - 355,
                    "name",
                    "Saved profile",
                    "Enter a name to save or load",
                );
                for (i, (id, label)) in [
                    ("next", "Next saved"),
                    ("load", "Load"),
                    ("save", "Save"),
                    ("check", "Validate"),
                ]
                .iter()
                .enumerate()
                {
                    button(
                        self,
                        c,
                        right - 344 + i as i32 * 88,
                        y + 92,
                        80,
                        id,
                        label,
                        false,
                    );
                }
                self.profile_field(
                    c,
                    x,
                    y + 132,
                    220,
                    "workers",
                    "Batch workers",
                    "Auto (runtime / YOLO)",
                );
                c.txt(
                    x + 236,
                    y + 158,
                    span - 236,
                    "Leave blank or 0 for runtime / YOLO parallel dispatch. Existing files are protected.",
                    13,
                    false,
                    SOFT,
                );
            }
            1 => {
                let codecs = [
                    ("h264", "H.264"),
                    ("h264_intra", "AVC Intra"),
                    ("prores_proxy", "ProRes Proxy"),
                    ("prores_lt", "ProRes LT"),
                    ("prores_422", "ProRes 422"),
                    ("prores_hq", "ProRes HQ"),
                    ("dnxhr_hq", "DNxHR HQ"),
                    ("ffv1", "FFV1"),
                ];
                let step = (span + 6) / 8;
                for (i, (id, label)) in codecs.iter().enumerate() {
                    button(
                        self,
                        c,
                        x + i as i32 * step,
                        y,
                        step - 6,
                        &format!("codec:{id}"),
                        label,
                        p.codec == *id,
                    );
                }
                let avc = p.codec.starts_with("h264");
                for (i, fmt) in ["mov", "mkv", "mp4"].iter().enumerate() {
                    if avc || *fmt == "mov" || (*fmt == "mkv" && p.codec == "ffv1") {
                        button(
                            self,
                            c,
                            x + i as i32 * step,
                            y + 38,
                            step - 6,
                            &format!("format:{fmt}"),
                            &fmt.to_uppercase(),
                            p.container == *fmt,
                        );
                    }
                }
                if avc {
                    for (i, (id, label)) in [
                        ("vbr_1pass", "VBR 1-pass"),
                        ("vbr_2pass", "VBR 2-pass"),
                        ("cqp", "CQP"),
                        ("crf", "CRF"),
                        ("cbr", "CBR"),
                    ]
                    .iter()
                    .enumerate()
                    {
                        if *id == "vbr_2pass" && p.codec == "h264_intra" {
                            continue;
                        }
                        button(
                            self,
                            c,
                            x + (3 + i as i32) * step,
                            y + 38,
                            step - 6,
                            &format!("rc:{id}"),
                            label,
                            p.rate_control == *id,
                        );
                    }
                }
                let unit = (span + 8) / 6;
                self.profile_field(c, x, y + 78, unit - 8, "cfr", "CFR · fps", "Source");
                if avc {
                    for (i, (key, label, hint)) in [
                        ("target", "Target kbps", ""),
                        ("max", "Max kbps", ""),
                        ("buffer", "VBV buf kbps", "Auto"),
                        ("qp", "QP / CRF", ""),
                        ("gop", "Key interval", ""),
                    ]
                    .iter()
                    .enumerate()
                    {
                        if (*key == "max" && matches!(p.rate_control.as_str(), "cbr" | "cqp"))
                            || (*key == "target"
                                && matches!(p.rate_control.as_str(), "crf" | "cqp"))
                            || (*key == "buffer" && p.rate_control == "cqp")
                            || (*key == "qp" && !matches!(p.rate_control.as_str(), "cqp" | "crf"))
                            || (*key == "gop" && p.codec == "h264_intra")
                        {
                            continue;
                        }
                        self.profile_field(
                            c,
                            x + (i as i32 + 1) * unit,
                            y + 78,
                            unit - 8,
                            key,
                            label,
                            hint,
                        );
                    }
                } else {
                    self.profile_field(
                        c,
                        x + unit,
                        y + 78,
                        unit - 8,
                        "buffer",
                        "VBV buf kbps",
                        "Auto",
                    );
                }
                let row4_y = y + 140;
                button(
                    self,
                    c,
                    x,
                    row4_y,
                    unit - 8,
                    "drop",
                    match p.drop_frame {
                        None => "Timecode Auto",
                        Some(true) => "Drop frame",
                        Some(false) => "Non-drop",
                    },
                    false,
                );
                let mp_active = p.multipass.as_deref().unwrap_or("auto");
                for (i, (id, label)) in [
                    ("auto", "Multipass Auto"),
                    ("full_res", "Full res"),
                    ("quarter_res", "Quarter res"),
                    ("two_pass", "Two pass"),
                ]
                .iter()
                .enumerate()
                {
                    button(
                        self,
                        c,
                        x + (i as i32 + 1) * unit,
                        row4_y,
                        unit - 8,
                        &format!("multipass:{id}"),
                        label,
                        mp_active.eq_ignore_ascii_case(id),
                    );
                }
                c.txt(
                    x,
                    y + 180,
                    span,
                    "Leave CFR blank for source cadence (e.g. 30000/1001). VBV buffer & multipass apply to H.264.",
                    13,
                    false,
                    SOFT,
                );
            }
            2 => {
                let unit = (span + 8) / 6;
                for (i, (k, label, hint)) in [
                    ("stem", "Stem name", "Voice"),
                    ("track", "Track", "1"),
                    ("channels", "Channels", "All or 2,1"),
                    ("delay", "Delay · ms", "0"),
                ]
                .iter()
                .enumerate()
                {
                    self.profile_field(c, x + i as i32 * unit, y, unit - 8, k, label, hint);
                }
                button(
                    self,
                    c,
                    x + 4 * unit,
                    y + 22,
                    unit - 8,
                    "add",
                    "Add stem",
                    false,
                );
                button(
                    self,
                    c,
                    x + 5 * unit,
                    y + 22,
                    unit - 8,
                    "undo-stem",
                    "Remove last",
                    false,
                );
                let summary = if p.stems.is_empty() {
                    "All tracks and channels · track and channel numbers start at 1".into()
                } else {
                    p.stems
                        .iter()
                        .map(|s| {
                            format!(
                                "{} · track {} · {:?} · {:+} ms",
                                s.name, s.track, s.channels, s.offset_ms
                            )
                        })
                        .collect::<Vec<_>>()
                        .join("   /   ")
                };
                c.txt(x, y + 58, span, &summary, 13, true, WHITE);
                let step = (span + 6) / 8;
                let active_ac = p.audio_codec.as_deref().unwrap_or("auto");
                for (i, (id, label)) in [
                    ("auto", "Audio Auto"),
                    ("aac", "AAC"),
                    ("pcm", "PCM"),
                    ("flac", "FLAC"),
                    ("ac3", "AC-3"),
                ]
                .iter()
                .enumerate()
                {
                    button(
                        self,
                        c,
                        x + i as i32 * step,
                        y + 78,
                        step - 6,
                        &format!("audio_codec:{id}"),
                        label,
                        active_ac.eq_ignore_ascii_case(id),
                    );
                }
                let active_depth = p.audio_bit_depth;
                for (i, (id, label, match_val)) in [
                    ("auto", "Depth Auto", None),
                    ("16", "16-bit", Some(16u16)),
                    ("24", "24-bit", Some(24u16)),
                ]
                .iter()
                .enumerate()
                {
                    button(
                        self,
                        c,
                        x + (5 + i as i32) * step,
                        y + 78,
                        step - 6,
                        &format!("audio_depth:{id}"),
                        label,
                        active_depth == *match_val,
                    );
                }
                self.profile_field(c, x, y + 118, unit - 8, "offset", "Offset · ms", "0");
                self.profile_field(c, x + unit, y + 118, unit - 8, "drift", "Drift · ppm", "0");
                self.profile_field(
                    c,
                    x + 2 * unit,
                    y + 118,
                    unit - 8,
                    "audio-bitrate",
                    "Audio kbps",
                    "Auto",
                );
                self.profile_field(
                    c,
                    x + 3 * unit,
                    y + 118,
                    unit - 8,
                    "audio-rate",
                    "Sample Hz",
                    "Source",
                );
                self.profile_field(
                    c,
                    x + 4 * unit,
                    y + 118,
                    span - 4 * unit,
                    "reference",
                    "Sync ref · optional",
                    "Movie or WAV",
                );
                c.txt(
                    x,
                    y + 178,
                    span,
                    "Positive delay moves audio later. Negative trims the start. Leave kbps/Hz blank for profile defaults.",
                    13,
                    false,
                    SOFT,
                );
            }
            _ => {
                let unit = (span + 8) / 5;
                self.profile_field(c, x, y, unit * 2 - 8, "label", "Marker label", "Opening");
                self.profile_field(c, x + unit * 2, y, unit - 8, "frame", "Frame", "0");
                self.profile_field(
                    c,
                    x + unit * 3,
                    y,
                    unit - 8,
                    "end",
                    "End · optional",
                    "Point",
                );
                self.profile_field(
                    c,
                    x + unit * 4,
                    y,
                    unit - 8,
                    "origin",
                    "Timecode origin",
                    "0",
                );
                for (i, (k, label)) in [
                    ("mark:chapter", "Add chapter"),
                    ("mark:cut", "Add cut"),
                    ("mark:scene", "Add scene"),
                    ("undo-marker", "Remove last"),
                ]
                .iter()
                .enumerate()
                {
                    button(
                        self,
                        c,
                        x + i as i32 * (col + 8),
                        y + 62,
                        col,
                        k,
                        label,
                        false,
                    );
                }
                let m = &self.lib.profiles.markers;
                let last = m
                    .last()
                    .map(|v| {
                        format!(
                            " · {} at frame {}",
                            v["label"].as_str().unwrap_or_default(),
                            v["frame"]
                        )
                    })
                    .unwrap_or_default();
                c.txt(
                    x,
                    y + 102,
                    span,
                    &format!("{} manual markers{last}", m.len()),
                    14,
                    true,
                    WHITE,
                );
                button(
                    self,
                    c,
                    x,
                    y + 146,
                    col,
                    "sidecars",
                    if p.sidecars {
                        "XML + JSON on"
                    } else {
                        "XML + JSON off"
                    },
                    p.sidecars,
                );
                button(
                    self,
                    c,
                    x + col + 8,
                    y + 146,
                    col,
                    "scenes",
                    if p.detect_scenes {
                        "Auto scenes on"
                    } else {
                        "Auto scenes off"
                    },
                    p.detect_scenes,
                );
                self.profile_field(
                    c,
                    x + 2 * (col + 8),
                    y + 124,
                    col,
                    "scene-threshold",
                    "Scene thresh (1–255)",
                    "45",
                );
                button(
                    self,
                    c,
                    right - col,
                    y + 146,
                    col,
                    "export",
                    "Export sidecars only",
                    false,
                );
            }
        }
        let busy = self.lib.convert_job.is_some();
        c.panel(x, bottom - 84, span, 7, 3, FIELD, LINE);
        if self.lib.convert_pct > 0. {
            c.fill_rect(
                x,
                bottom - 84,
                (self.lib.convert_pct * span as f32) as i32,
                7,
                CYAN,
            );
        }
        c.txt(x, bottom - 51, span - 190, &self.lib.note, 14, false, AMBER);
        self.btn(
            c,
            right - 180,
            bottom - 58,
            180,
            38,
            if busy { "" } else { "lib:convert-run" },
            if busy { "Converting…" } else { "Convert now" },
            1,
        );
    }
}
