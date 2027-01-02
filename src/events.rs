/// Return the activated control, or move the focus ring without activating it.
fn keyboard_target(app: &mut App, key: usize, shift: bool) -> Option<usize> {
    match key {
        9 => {
            let len = app.hits.len().max(1);
            app.focus = if shift {
                app.focus.min(len).checked_sub(1).unwrap_or(len - 1)
            } else {
                app.focus.wrapping_add(1) % len
            };
            None
        }
        13 | 32 if app.focus < app.hits.len() => Some(app.focus),
        _ => None,
    }
}

pub fn run(mut skip_disc: Option<&str>, snapshot: Option<&str>, screen: &str) -> R<()> {
    let startup_target = crate::engine_cli::gui_layout_target()?;
    let win = if snapshot.is_some() {
        // Software snapshots render into an in-memory Canvas without mapping a
        // window; on Linux reuse x11::create's existing headless handle (1)
        // instead of opening an X11 connection just to build an unmapped window.
        #[cfg(target_os = "linux")]
        {
            1
        }
        #[cfg(not(target_os = "linux"))]
        {
            start_scaled(
                true,
                startup_target.physical_width,
                startup_target.physical_height,
                startup_target.physical_margin,
            )
        }
    } else {
        start_scaled(
            false,
            startup_target.physical_width,
            startup_target.physical_height,
            startup_target.physical_margin,
        )
    };
    let (mut a, mut c) = if snapshot.is_some() {
        let a = App::try_new_with_options(win, false)?;
        let c = Canvas::new_scaled(
            startup_target.physical_width as i32,
            startup_target.physical_height as i32,
            startup_target.scale,
        );
        (a, c)
    } else {
        let a = App::try_new(win)?;
        let c = a.create_canvas();
        (a, c)
    };
    if let Some(p) = snapshot {
        a.drives = drives();
        if screen == "advanced-main" {
            a.page = Page::Main;
            a.adv_open = true;
        } else if screen == "advanced-connections" {
            a.page = Page::Connections;
            a.adv_open = true;
        } else if screen == "advanced-review" {
            if let Some(j) = a.jobs.first() {
                a.selected = j.id.clone();
                a.title = j.name.clone();
            }
            a.page = Page::Details;
            a.adv_open = true;
        } else if screen == "tooltip-example" {
            a.page = Page::Main;
            a.adv_open = true;
            // Hover over the "Sequential processing" row (4th row on Windows, 5th on Linux).
            let top = (750 - if cfg!(target_os = "linux") { 636 } else { 584 }) / 2;
            let row = if cfg!(target_os = "linux") { 4 } else { 3 };
            a.hover = (300, top + 66 + row * 52 + 60 + 20);
        } else if screen == "tooltip-legacy" {
            a.page = Page::Connections;
            a.adv_open = true;
            // Hover over the "Planner runner" row (first row of the Connections Advanced panel).
            let top = (750 - App::connections_advanced_height()) / 2;
            a.hover = (300, top + 66 + 20);
        } else if screen == "radio" {
            a.open_stream_capture();
            a.radio_action("open")?;
            while a.lib.radio.pending.is_some() {
                a.poll_radio();
                thread::sleep(Duration::from_millis(10));
            }
        } else if screen == "advanced-library" {
            let settings = Shelves::load(std::path::Path::new(&a.cfg.dest));
            a.lib.plan = crate::library::scan(&settings, None, false).unwrap_or_default();
            a.lib.settings = Some(settings);
            a.page = Page::Library;
            a.adv_open = true;
        } else if matches!(screen, "converter" | "converter-audio") {
            a.open_converter_with(None);
            if screen == "converter-audio" {
                a.action("lib:convert-fmt:3")?;
            }
        } else if screen=="library"{
            let settings=Shelves::load(std::path::Path::new(&a.cfg.dest));
            a.lib.plan=crate::library::scan(&settings,None,false).unwrap_or_default();
            a.lib.settings=Some(settings);
            a.page=Page::Library;
        }else if screen=="batch"{
            if let Some(v)=a.jobs.iter().find_map(Job::pending_batch){a.batch_editor(v)}
        }else if screen == "quality" {
            a.page=Page::Quality
        }else if screen == "connections" {
            a.page = Page::Connections
        } else if screen == "settings" || screen.starts_with("settings-") {
            a.page = Page::Settings;
            a.settings_tab = match screen {
                "settings-broadcast" => 1,
                "settings-audio" => 2,
                "settings-nle" => 3,
                "settings-disc" => 4,
                "settings-json" => 5,
                _ => 0,
            };
        } else if screen == "operations" || screen.starts_with("operations-") {
            a.page = Page::Operations;
            if let Some(operation) = screen.strip_prefix("operations-") {
                let kind = match operation {
                    "render" => "render_queue",
                    "autopilot-plan" => "autopilot",
                    _ => operation,
                };
                if let Some(index) = operation_names().iter().position(|name| *name == kind) {
                    let _ = a.operation_action(&format!("op:kind:{kind}"));
                    if operation == "autopilot-plan" {
                        a.operation_action("op:action:plan")?;
                    }
                    a.operation.choices_page = index / 4;
                }
            }
        } else if screen == "capture"
            || matches!(
                screen,
                "capture-professional" | "capture-advanced" | "studio" | "pro-studio" | "studio-edit" | "studio-macros"
            )
        {
            a.page = Page::Capture;
            #[cfg(not(windows))]
            {
                a.cap_sources =
                    crate::capture::sources_from_inventory(&a.cap_displays, &a.cap_windows);
            }
            #[cfg(windows)]
            {
                a.cap_sources = crate::capture::list_sources();
            }
            if screen != "capture" {
                a.edit.extra.capture_mode = "professional".into();
                a.studio_settings.set_mode(crate::settings_registry::Mode::Professional);
                if screen == "studio-edit" {
                    let _ = a.studio_settings.set_user(
                        "pro.layout",
                        crate::settings_registry::SettingValue::Text("edit_color".into()),
                    );
                } else if screen == "studio-macros" {
                    let _ = a.studio_settings.set_user(
                        "pro.layout",
                        crate::settings_registry::SettingValue::Text("macros".into()),
                    );
                }
            }
        } else if let Some(j) = a.jobs.first() {
            a.selected = j.id.clone();
            a.title = j.name.clone();
            if screen == "review" {
                a.page = Page::Details
            }
            if screen == "preview" {
                a.preview();
                a.preview_audio.enabled = false;
                // Films often open on black frames, so keep frames until the preview
                // clock passes 5 s and capture that picture instead of the first frame.
                if let Some(rx) = a.stream.as_ref() {
                    let deadline = Instant::now() + Duration::from_secs(20);
                    while let Some(left) = deadline.checked_duration_since(Instant::now()) {
                        match rx.recv_timeout(left) {
                            Ok(Ok(PreviewPacket::Sound(block))) => a.preview_audio.play(block),
                            Ok(Ok(PreviewPacket::AudioError(e))) => a.preview_audio.error = Some(e),
                            Ok(Ok(PreviewPacket::Picture(buf, size, ms))) => {
                                a.viewport.publish_program(
                                    buf,
                                    crate::preview_viewport::Size::new(size.0, size.1),
                                    ms,
                                );
                                a.ms = ms;
                                if ms >= 5000 {
                                    break;
                                }
                            }
                            _ => break,
                        }
                    }
                }
                if let Some(out) = std::env::var_os("DISC_SNAPSHOT_AUDIO_LOG") {
                    use crate::preview_audio::PreviewAudio;
                    let s = &a.preview_audio;
                    let line = format!(
                        "preview audio: decoded_samples={} peak={} ({:.1} dBFS) recent_peak={} ({:.1} dBFS) frame_ms={}\n",
                        s.samples,
                        s.peak,
                        PreviewAudio::db(s.peak),
                        s.recent_peak,
                        PreviewAudio::db(s.recent_peak),
                        a.ms
                    );
                    let _ = std::fs::write(out, line);
                }
            }
        }
        a.draw(&mut c);
        c.save_snapshot(p, screen);
        return Ok(());
    }
    if let Err(error) = a.offer_recording_recovery() {
        a.status = format!("Recording recovery: {error}");
    }
    disc_os_ffi::fs::install_shutdown_handler();
    let _ = crate::engine_cli::sync_memory_budget_settings();
    crate::output_projector::restore_saved_layouts();
    let _schedule_worker = crate::radio_podcast::ScheduleWorker::start(
        "native_ui",
        crate::radio_podcast::default_schedule_poll_interval(),
    );
    if a.studio_settings
        .get_bool("output.tray_replay_enabled")
        .unwrap_or(true)
    {
        let _ = a
            .tray_replay
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .show_tray();
    }
    let _radio_podcast_scheduler = crate::radio_podcast::SchedulerGuard::start(
        crate::queue::home(),
        crate::radio_podcast::DEFAULT_SCHEDULER_POLL_MS,
    );
    let _radio_recorder_scheduler = crate::radio_recorder::attach_global_scheduler_default();
    {
        let poll_ms = crate::bridge::configured_broadcast_schedule_poll_ms();
        let mode = crate::engine_cli::effective_memory_budget_policy()
            .map(|p| p.mode)
            .unwrap_or(crate::memory_budget::ResourceMode::Standard);
        let _ = crate::broadcast_capture::ensure_schedule_runner(&home(), poll_ms, mode);
    }
    let (tx, rx) = mpsc::sync_channel(1);
    thread::spawn(move || loop {
        if tx.send(drives()).is_err() {
            break;
        }
        thread::sleep(Duration::from_millis(2000))
    });
    let mut initial_scan=true;
    let mut dirty = true;
    let mut down = None;
    let mut down_pt = (-1i32, -1i32);
    let mut msg = Msg::default();
    let mut last = Instant::now();
    #[cfg(target_os = "linux")]
    let mut last_preedit = String::new();
    loop {
        #[cfg(target_os = "linux")]
        if sync_wayland_text_input(win, &a) {
            dirty = true;
        }
        while peek_message(&mut msg) {
            let mut hit = None;
            let ctrl = get_key_state(17) < 0;
            match msg.id {
                0x200 | 0x201 | 0x202 => {
                    let prev = a.at();
                    a.hover = (
                        ((msg.lp as i16) as f32 / c.scale) as i32,
                        (((msg.lp >> 16) as i16) as f32 / c.scale) as i32,
                    );
                    let ix = a.at();
                    if prev != ix {
                        dirty = true
                    }
                    cursor(ix.is_some());
                    if msg.id == 0x200
                        && (a.preview_pointer_drag(&c, a.hover.0, a.hover.1)
                            || a.spectral_pointer_drag(&c, a.hover.0, a.hover.1))
                    {
                        dirty = true;
                    }
                    if msg.id == 0x200 && a.preview_thumbnail_hover(&c, a.hover.0, a.hover.1) {
                        dirty = true;
                    }
                    if msg.id == 0x201 {
                        if a.preview_pointer_press(&c, a.hover.0, a.hover.1)
                            || a.spectral_pointer_press(&c, a.hover.0, a.hover.1)
                        {
                            down = None;
                            dirty = true;
                        } else {
                            down = ix.and_then(|i| a.hits.get(i)).map(|h| h.action.clone());
                            down_pt = a.hover;
                        }
                    }
                    if msg.id == 0x200 && down.as_deref() == Some("op:ab:split") {
                        if let Some(view) = a.operation.ab_view.as_mut() {
                            let ratio = view.comparison.drag_to(a.hover.0, view.viewport.place(&c).rect);
                            a.operation.fields.insert("split_ratio".into(), ratio.to_string());
                            dirty = true;
                        }
                    }
                    if msg.id == 0x202 {
                        if a.preview_pointer_release() || a.spectral_pointer_release() {
                            dirty = true;
                        } else if down.as_deref() == Some("op:ab:split") {
                            if let Some(view) = a.operation.ab_view.as_mut() {
                                let ratio = view.comparison.drag_to(a.hover.0, view.viewport.place(&c).rect);
                                a.operation.fields.insert("split_ratio".into(), ratio.to_string());
                            }
                            dirty = true;
                        } else if down.as_deref() == Some("cap_overlay_preview")
                            && ((a.hover.0 - down_pt.0).abs() >= 4
                                || (a.hover.1 - down_pt.1).abs() >= 4)
                        {
                            if a.drag_cap_overlay_preview(down_pt, a.hover) {
                                dirty = true;
                            }
                        } else if let Some(i) = ix {
                            if down.as_ref() == Some(&a.hits[i].action) {
                                hit = Some(i)
                            }
                        }
                        down = None
                    }
                }
                0x020A => {
                    // Mouse wheel scroll (Windows WM_MOUSEWHEEL & Linux X11 Button4/Button5).
                    let delta = ((msg.wp >> 16) as u16) as i16;
                    let scroll_down = delta < 0;
                    if a.pb_open {
                        if scroll_down {
                            a.pb_scroll = a.pb_scroll.saturating_add(1);
                        } else {
                            a.pb_scroll = a.pb_scroll.saturating_sub(1);
                        }
                        dirty = true;
                    } else if a.hk_open {
                        if scroll_down {
                            a.hk_scroll = a.hk_scroll.saturating_add(1);
                        } else {
                            a.hk_scroll = a.hk_scroll.saturating_sub(1);
                        }
                        dirty = true;
                    } else if a.src_mgr_open {
                        if scroll_down {
                            a.src_mgr_scroll = a.src_mgr_scroll.saturating_add(1);
                        } else {
                            a.src_mgr_scroll = a.src_mgr_scroll.saturating_sub(1);
                        }
                        dirty = true;
                    } else if a.radio_open {
                        if scroll_down {
                            a.radio_scroll = a.radio_scroll.saturating_add(1);
                        } else {
                            a.radio_scroll = a.radio_scroll.saturating_sub(1);
                        }
                        dirty = true;
                    } else if a.page == Page::Settings && a.settings_tab > 0 {
                        if scroll_down {
                            a.settings_page = a.settings_page.saturating_add(1);
                        } else {
                            a.settings_page = a.settings_page.saturating_sub(1);
                        }
                        dirty = true;
                    } else if a.page == Page::Main {
                        if scroll_down {
                            a.offset = a.offset.saturating_add(1);
                        } else {
                            a.offset = a.offset.saturating_sub(1);
                        }
                        dirty = true;
                    } else if a.page == Page::Capture {
                        if a.hover.0 < 380 {
                            if scroll_down {
                                a.pro_scene_page = a.pro_scene_page.saturating_add(1);
                            } else {
                                a.pro_scene_page = a.pro_scene_page.saturating_sub(1);
                            }
                        } else if scroll_down {
                            a.pro_mixer_page = a.pro_mixer_page.saturating_add(1);
                        } else {
                            a.pro_mixer_page = a.pro_mixer_page.saturating_sub(1);
                        }
                        dirty = true;
                    }
                }
                0x0312 => {
                    if let Some(ref ev) = key_event_from_msg(&msg) {
                        if a.dispatch_platform_hotkey_with_focus(ev, window_is_focused(win)) {
                            dirty = true;
                        }
                    }
                }
                0x100 | 0x101 | 0x104 | 0x105 => {
                    let key_event = key_event_from_msg(&msg);
                    let hotkey_consumed = if let Some(ref ev) = key_event {
                        let is_chord = !ev.stroke.modifiers().is_empty()
                            || (ev.stroke.key().starts_with('f') && ev.stroke.key().len() >= 2);
                        if is_chord || !a.is_text_input_focused() {
                            a.dispatch_platform_hotkey_with_focus(ev, window_is_focused(win))
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    if hotkey_consumed {
                        dirty = true;
                    } else if msg.id == 0x100 {
                        dirty = true;
                        let shift = get_key_state(16) < 0;
                        let remote = !ctrl && !shift && a.remote_key(msg.wp, msg.lp & (1 << 30) != 0);
                        if !remote
                            && !a.handle_capture_key(msg.wp, ctrl, shift)
                            && !(!ctrl && a.handle_text_cursor_key(msg.wp))
                        {
                            match msg.wp {
                                27 if a.page == Page::Settings && a.settings_editing.is_some() => {
                                    a.settings_editing = None;
                                    a.all = false;
                                }
                                27 if a.page == Page::Settings && a.accelerator_editing.is_some() => {
                                    a.accelerator_editing = None;
                                    a.all = false;
                                }
                                27 => a.close(),
                                13 if a.page == Page::Settings && a.settings_editing.is_some() => {
                                    if let Err(error) = a.commit_studio_json_edit() { a.status = error; }
                                }
                                13 if a.page == Page::Settings && a.accelerator_editing.is_some() => {
                                    if let Err(error) = a.commit_accelerator_edit() { a.status = error; }
                                }
                                37 if a.preview_view_command("pv:step_back") => {}
                                39 if a.preview_view_command("pv:step_forward") => {}
                                83 if a.preview_view_command("pv:skip_intro") => {}
                                9 | 13 | 32 if msg.wp == 9 || a.focus < a.hits.len() => {
                                    hit = keyboard_target(&mut a, msg.wp, shift);
                                }
                                65 if ctrl => a.all = true,
                                86 if ctrl => a.input(&clip(win, None)),
                                13 if a.page == Page::Details => {
                                    if let Some(i) = a.hits.iter().position(|h| h.action == "retry") {
                                        hit = Some(i)
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
                #[cfg(target_os="linux")]
                0x8001 => {
                    a.handle_wayland_text_commit_msg(win, &msg);
                    dirty = true;
                }
                #[cfg(target_os = "linux")]
                0x8002 => {
                    a.status = "The compositor revoked a background shortcut.".into();
                    dirty = true;
                }
                0x102 if !ctrl => {
                    if let Some(ch) = char::from_u32(msg.wp as u32) {
                        a.input(&ch.to_string());
                        dirty = true
                    }
                }
                15 | 5 => dirty = true,
                _ => {}
            }
            if hit.is_none() {
                translate_message(&msg);
            }
            dispatch_message(&msg);
            if let Some(i) = hit {
                if let Some(k) = a.hits.get(i).map(|h| h.action.clone()) {
                    if let Err(e) = a.action(&k) {
                        a.status = e;
                        if matches!(a.page,Page::Library|Page::Batch) {
                            a.lib.note=a.status.clone()
                        } else if a.page == Page::Operations {
                            a.operation.preview = None;
                            a.operation.last_response = None;
                            a.operation.picture_frame = None;
                            a.operation.job_page = 0;
                            a.operation.result = format!("Error: {}", a.status);
                        } else if !matches!(
                            a.page,
                            Page::Main | Page::Settings | Page::Capture | Page::Restore
                        ) {
                            a.page = Page::Main
                        }
                    }
                    dirty = true
                }
            }
            #[cfg(target_os = "linux")]
            if sync_wayland_text_input(win, &a) {
                dirty = true;
            }
        }
        if disc_os_ffi::fs::shutdown_requested() {
            for j in &a.jobs {
                j.stop.store(true, Ordering::Relaxed);
            }
            break;
        }
        if QUIT.swap(false, Ordering::Relaxed) {
            if !a.jobs.iter().any(|j|j.active() && !j.external)||confirm(win,"Stop jobs started here and close Disc Library? Background workers will continue."){
 for j in &a.jobs{j.stop.store(true,Ordering::Relaxed)}
 let t=Instant::now();while t.elapsed().as_secs()<3&&a.jobs.iter().any(|j|j.active() && !j.external){while let Ok(j)=a.rx.try_recv(){if let Some(i)=a.jobs.iter().position(|v|v.id==j.id){a.jobs[i]=j}}thread::sleep(Duration::from_millis(40))}break}
        }
        if let Ok(d) = rx.try_recv() {
            if d != a.drives {
                for v in &d {
                    if !a.drives.contains(v) && (!v.key.is_empty() || !v.kind.is_empty()) {
                        let reason=if v.key.is_empty() {"unrecognized"}
                            else if skip_disc==Some(v.key.as_str()) {"maintenance_restart"}
                            else if a.jobs.iter().any(|j|j.active() && j.drive.as_ref()==Some(v)) {"already_running"}
                            else if !a.cfg.auto {"auto_off"}
                            else if a.edit!=a.cfg {"pending_settings"} else if a.cfg.validate().is_err() {"invalid_settings"}
                            else {"detected"};
                        crate::reliability::drive(v,reason);
                    }
                }
                for v in &a.drives {
                    if !v.key.is_empty() && !d.contains(v){crate::reliability::drive(v,"removed");}
                }
                if initial_scan && skip_disc.is_none() {
                    for v in &d {
                        if !v.key.is_empty() && a.jobs.iter().any(|j| j.drive.as_ref()==Some(v) && j.recovery_preview().is_some()) {
                            a.seen.insert(v.root.display().to_string()+&v.key);
                            a.status="Recovered copy available. Select Retry to read the DVD again.".into();
                            crate::reliability::drive(v,"review_available");
                        }
                    }
                }
                // A maintenance restart should not submit the loaded DVD again.
                if let Some(key) = skip_disc {
                    if let Some(v) = d.iter().find(|v| !v.key.is_empty() && v.key == key) {
                        a.seen.insert(v.root.display().to_string() + &v.key);
                        a.status = "Disc ready. Select Retry to start the previous job.".into();
                        skip_disc = None;
                    } else if d.iter().any(|v| !v.key.is_empty()) {
                        skip_disc = None;
                    }
                }
                a.seen.retain(|k| {
                    d.iter()
                        .any(|v| *k == v.root.display().to_string() + &v.key)
                });
                a.di = d.iter().position(|v| !v.key.is_empty()).unwrap_or(0);
                if let Some(drive) = d.get(a.di) {
                    if drive.kind=="Unrecognized" {
                        a.status="Disc mounted. No readable DVD or Blu-ray movie structure found.".into();
                    } else if !drive.key.is_empty() && a.cfg.auto && a.edit != a.cfg {
                        a.status="Disc ready. Apply or reset pending changes to start automatically.".into();
                    }
                }
                a.drives = d;
                dirty = true
            }
            initial_scan=false;
        }
        dirty |= a.poll();
        #[cfg(target_os = "linux")]
        if sync_wayland_text_input(win, &a) {
            dirty = true;
        }
        if a.page == Page::Operations && (a.operation.running || a.operation.color_preview_rx.is_some()
            || a.operation.prompter.as_ref().is_some_and(|frame| frame.due()))
        {
            dirty = true;
        }
        #[cfg(target_os = "linux")]
        if wayland::preedit(win) != last_preedit {
            dirty = true;
        }
        if dirty || last.elapsed().as_secs() >= 3 {
            let r = get_client_rect(win);
            if r.r > 16 && r.b > 16 {
                let target = a.layout_target();
                let desired_scale = target.effective_scale_for_client(r.r as u32, r.b as u32);
                if c.w != r.r || c.h != r.b || (c.scale - desired_scale).abs() > 1e-4 {
                    c = Canvas::new_scaled(r.r, r.b, desired_scale);
                }
                a.draw(&mut c);
                #[cfg(target_os = "linux")]
                {
                    let preview = wayland::preedit(win);
                    let preedit_px = if !preview.is_empty() {
                        a.draw_preedit(&mut c, &preview)
                    } else {
                        None
                    };
                    last_preedit = preview;
                    wayland::set_cursor_rectangle(win, preedit_px.or_else(|| a.text_caret_px()));
                }
                c.show(win)
            }
            dirty = false;
            last = Instant::now()
        }
        thread::sleep(Duration::from_millis(if a.stream.is_some() {
            6
        } else {
            16
        }));
    }
    if a.has_active_capture() {
        a.stop_real_capture();
    }
    a.tray_replay
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .hide_tray();
    a.flush_watch();
    crate::broadcast_capture::stop_all_schedule_runners();
    let studio_result = a.mcp.shutdown_studio();
    if crate::output_projector::has_session_activity() {
        crate::output_projector::save_layouts_on_exit();
        crate::output_projector::close_all_native_windows_on_exit();
    }
    crate::dvd_remote_window::close_active_window();
    crate::desktop_audio_loopback::shutdown();
    let audio_result = crate::per_app_audio::shutdown();
    let exit_result = studio_result.and(audio_result);
    disc_os_ffi::compute::finish_process_exit_if_npu_detached(if exit_result.is_ok() { 0 } else { 1 });
    exit_result
}
#[cfg(target_os = "linux")]
fn sync_wayland_text_input(win: H, app: &App) -> bool {
    let focused_field = app.focused_text_field();
    let surrounding = app.focused_surrounding_text();
    wayland::editing(win, focused_field.as_deref(), surrounding)
}

include!("text_cursor.rs");
