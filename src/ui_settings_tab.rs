// The Settings tab: Live Config moved off the main page into its own tab.
// Included inside ui.rs; matches the existing dark-slate PANEL/FIELD/CYAN/AMBER UI style.
impl App {
    fn start_settings_accelerator_probe(&mut self) {
        let requested = crate::accelerator::options().accelerator;
        let status = crate::dazzle_viewport::accelerator_status();
        let pending_compute = status.get("reason").and_then(|v| v.as_str())
            .is_some_and(|reason| reason.contains("probe pending"));
        let pending_dsp = requested == "dsp" && status.get("unsigned").is_none_or(serde_json::Value::is_null);
        if (pending_compute || pending_dsp) && self.accel_probe_started.insert(requested.clone()) {
            std::thread::spawn(move || {
                if requested == "dsp" {
                    let _ = crate::accelerator::probe();
                } else {
                    let _ = crate::accelerator::hardware_selected();
                }
            });
        }
    }
    fn draw_settings_tab(&mut self, c: &mut Canvas, w: i32, h: i32) {
        self.start_settings_accelerator_probe();
        // The receipt of the delivery the window started arrives on its
        // channel; reading it here reports the delivery on the status line
        // and frees the Deliver button for the next one.
        if let Some(rx) = &self.delivery_run {
            let receipt = match rx.try_recv() {
                Ok(receipt) => Some(receipt),
                Err(mpsc::TryRecvError::Empty) => None,
                Err(mpsc::TryRecvError::Disconnected) => Some(Err(
                    "The delivery stopped before reporting a receipt".to_string(),
                )),
            };
            if let Some(receipt) = receipt {
                self.delivery_run = None;
                self.status = match receipt {
                    Ok(value) => format!(
                        "Delivered {} as the {} preset: {} pictures, {} sound tracks.",
                        value["output"].as_str().unwrap_or_default(),
                        value["preset"].as_str().unwrap_or_default(),
                        value["picture"]["frames"].as_u64().unwrap_or(0),
                        value["sound"]["tracks"].as_u64().unwrap_or(0),
                    ),
                    Err(e) => format!("Delivery refused: {e}"),
                };
            }
        }
        let active = self.jobs.iter().filter(|j| j.active()).count();
        let changes = {
            let a = self.cfg.data();
            let b = self.edit.data();
            let left: Vec<_> = a.lines().collect();
            let right: Vec<_> = b.lines().collect();
            left.iter().zip(&right).filter(|(x, y)| x != y).count()
                + left.len().max(right.len()) - left.len().min(right.len())
        };
        let top = 118;
        let bottom = h - 56;
        // Panels stop above the Reset/Export/Apply footer row.
        let ph = bottom - 96 - top;
        let lw = 552;
        let rx = 24 + lw + 48;
        let rw = w - rx - 24;
        // Page header: title, the Professional button for the 18 hidden settings, and the
        // pending-changes badge.
        c.icon(33, top - 30, "controls", CYAN);
        c.txt(57, top - 42, 240, "Settings", 21, true, WHITE);
        self.btn(c, w - 164, top - 44, 140, 28, "operations_page", "Operations", 0);
        self.btn(c, 230, top - 44, 104, 28, "adv:open", "Professional", if self.adv_open { 2 } else { 0 });
        c.text(
            340,
            top - 40,
            240,
            25,
            &if active > 0 {
                "Settings locked".into()
            } else if changes > 0 {
                format!("{changes} changed")
            } else {
                "Settings saved".into()
            },
            14,
            true,
            if active > 0 {
                CYAN
            } else if changes > 0 {
                AMBER
            } else {
                MUTED
            },
            2,
        );
        // Output column: movie folder, resolution and video quality.
        c.panel(24, top, lw, ph, 14, PANEL, LINE);
        let x = 48;
        let sw = lw - 48;
        c.txt(x, top + 14, sw, "Output", 15, true, WHITE);
        c.txt(x, top + 52, sw, design::MOVIE_FOLDER, 15, true, WHITE);
        let hot = self.hit(c, x, top + 83, sw, 46, "dest");
        c.panel(
            x,
            top + 83,
            sw,
            46,
            9,
            FIELD,
            if hot { CYAN } else { 0x30485e },
        );
        c.icon(x + 22, top + 106, "folder", CYAN);
        c.txt(
            x + 45,
            top + 94,
            sw - 75,
            if self.edit.dest.is_empty() {
                "Choose local or network folder"
            } else {
                &self.edit.dest
            },
            14,
            false,
            if self.edit.dest.is_empty() {
                CYAN
            } else {
                WHITE
            },
        );
        c.icon(x + sw - 17, top + 106, "go", SOFT);
        c.txt(x, top + 147, sw, design::RESOLUTION, 15, true, WHITE);
        c.txt(x + 103, top + 147, sw - 103, "Higher resolution stays original", 13, false, SOFT);
        for (i, (s, n)) in [("Source", 0), ("1080p", 1080), ("4K", 2160)]
            .iter()
            .enumerate()
        {
            self.btn(
                c,
                x + i as i32 * 115,
                top + 178,
                108,
                38,
                &format!("size{n}"),
                s,
                if self.edit.height == *n { 2 } else { 0 },
            )
        }
        let q = self.edit.quality;
        let text = if self.edit.remote && self.edit.ai != "@paired" {
            "Video quality     /     Worker controlled".into()
        } else {
            format!(
                "Video quality    /    {}    /    {}",
                crate::quality::RATE_LABELS[q.rate_id],
                crate::quality::TEXTURE_LABELS[q.texture_id]
            )
        };
        self.btn(
            c,
            x,
            top + 232,
            sw,
            34,
            "quality",
            &text,
            if (!self.edit.remote || self.edit.ai == "@paired") && q != Default::default() {
                2
            } else {
                0
            },
        );
        c.txt(x, top + 278, sw, "Picture accelerator", 15, true, WHITE);
        let requested = self.edit.extra.accelerator.clone();
        let choices = crate::dazzle_catalog_widgets::accelerator_choices();
        for (i, value) in choices.iter().enumerate() {
            let label = if value == "auto" { "Auto".into() } else { value.to_uppercase() };
            self.btn(c, x + i as i32 * 94, top + 306, 88, 32,
                &format!("accel:{value}"), &label, if requested == *value { 2 } else { 0 });
        }
        let status = crate::dazzle_viewport::accelerator_status();
        let actual = status.get("selected").and_then(|v| v.as_str()).unwrap_or("unknown");
        let reason = status.get("reason").and_then(|v| v.as_str()).unwrap_or("No probe result");
        c.txt(x, top + 339, sw, &format!("Current engine: {actual}"), 13, true, SOFT);
        if let Some((key, value)) = self.edit.extra.invalid_policy_rows.first() {
            c.txt(x, top + 356, sw, &format!("Invalid saved {key} value {value:?}"), 12, true, AMBER);
        } else {
            c.txt(x, top + 356, sw, reason, 12, false, MUTED);
        }
        let controls = [
            ("Tile size", self.edit.extra.accelerator_tile.to_string(), "tile:less", "tile:more"),
            ("Tile halo", self.edit.extra.accelerator_halo.to_string(), "halo:less", "halo:more"),
            ("Frame budget", format!("{} ms", self.edit.extra.accelerator_budget_ms), "budget:less", "budget:more"),
        ];
        for (index, (label, value, less, more)) in controls.iter().enumerate() {
            let y = top + 375 + index as i32 * 29;
            c.txt(x, y + 5, sw - 225, label, 13, true, WHITE);
            let field = ["tile", "halo", "budget"][index];
            let shown = self.accelerator_editing.as_ref()
                .filter(|(active, _)| *active == field)
                .map(|(_, draft)| draft.clone()).unwrap_or_else(|| value.clone());
            let hot = self.hit(c, x + sw - 222, y, 112, 25, &format!("{field}:edit"));
            let editing = self.accelerator_editing.as_ref().is_some_and(|(key, _)| *key == field);
            c.panel(x + sw - 222, y, 112, 25, 5, if editing && self.all { 0x20516b } else { FIELD }, if hot || editing { CYAN } else { LINE });
            c.txt(x + sw - 216, y + 4, 100, &shown, 13, true, WHITE);
            self.btn(c, x + sw - 102, y, 44, 25, less, "−", 0);
            self.btn(c, x + sw - 50, y, 44, 25, more, "+", 0);
        }
        // Automation and enhancement column.
        c.panel(rx, top, rw, ph, 14, PANEL, LINE);
        let x2 = rx + 24;
        let sw2 = rw - 48;
        c.txt(x2, top + 14, sw2, "Automation", 15, true, WHITE);
        self.toggle(
            c,
            x2,
            top + 48,
            sw2,
            "auto",
            design::AUTO_START_ON_INSERT,
            self.edit.auto,
        );
        self.toggle(
            c,
            x2,
            top + 92,
            sw2,
            "eject",
            if self.edit.queen {
                "Eject after saving"
            } else {
                design::EJECT_AFTER_READING
            },
            self.edit.eject,
        );
        self.toggle(
            c,
            x2,
            top + 136,
            sw2,
            "hw",
            "Prefer hardware encoding",
            self.edit.hw,
        );
        c.txt(x2, top + 196, sw2, "Enhancement", 15, true, WHITE);
        let mode = if self.edit.queen {
            3
        } else if self.edit.remote {
            2
        } else {
            self.edit.detail as usize
        };
        for (i, s) in ["Standard", "Adaptive", "AI worker", "AI DVD"]
            .iter()
            .enumerate()
        {
            self.btn(
                c,
                x2 + i as i32 * 86,
                top + 226,
                80,
                36,
                &format!("mode{i}"),
                s,
                if mode == i { 2 } else { 0 },
            )
        }
        c.txt(
            x2,
            top + 272,
            sw2,
            [
                "Resize without extra sharpening.",
                "Learn a detail filter from the current film.",
                "Uses your selected worker in Connections.",
                "DVD Play  /  configured AI",
            ][mode],
            13,
            false,
            SOFT,
        );
        c.txt(x2, top + 314, sw2, "Grain handling", 14, true, WHITE);
        for (i, (value, label)) in [("off", "Off"), ("remove", "Remove"), ("preserve", "Preserve"), ("synthesize", "Synthesize")].iter().enumerate() {
            self.btn(c, x2 + i as i32 * (sw2 / 4), top + 338, sw2 / 4 - 8, 32,
                &format!("grain:{value}"), label,
                if self.edit.extra.denoise_grain_mode == *value { 2 } else { 0 });
        }
        // The delivery presets: the preset that is chosen, the size of the
        // delivery and the verdict of the compatibility check. The size and
        // the verdict are read from the delivery engine, the same engine the
        // command line and the served session measure a delivery with. The
        // section sits under the grain controls and carries the verdict with
        // the reason it was refused, so the whole section stays inside the
        // panel at the size of the reference window.
        let delivery_top = top + 386;
        if delivery_top + 94 <= bottom - 96 {
            c.txt(x2, delivery_top, sw2, "Delivery", 15, true, WHITE);
            let catalog = crate::delivery_report::catalog();
            for (index, preset) in catalog.presets().iter().enumerate() {
                self.btn(
                    c,
                    x2 + (index % 4) as i32 * 126,
                    delivery_top + 22 + (index / 4) as i32 * 32,
                    122,
                    28,
                    &format!("delivery:{}", preset.id),
                    &preset.label,
                    if self.delivery_preset == preset.id { 2 } else { 0 },
                );
            }
            match crate::delivery_report::delivery_of(
                &catalog,
                &self.delivery_preset,
                self.delivery_duration,
            ) {
                Ok((estimate, compatibility)) => {
                    c.txt(
                        x2,
                        delivery_top + 56,
                        sw2,
                        &format!(
                            "{}  /  {}  /  {} s of program",
                            self.delivery_preset,
                            size_text(estimate.total_bytes),
                            self.delivery_duration
                        ),
                        14,
                        false,
                        WHITE,
                    );
                    let failed = compatibility.checks.iter().find(|check| !check.compatible);
                    let verdict = match failed {
                        Some(check) => {
                            format!("The target does not carry this delivery: {}", check.detail)
                        }
                        None => "The target carries this delivery.".to_string(),
                    };
                    c.txt(
                        x2,
                        delivery_top + 74,
                        sw2 - 140,
                        &verdict,
                        13,
                        false,
                        if compatibility.compatible { GREEN } else { AMBER },
                    );
                    // The button that makes the delivery: the selected movie
                    // is rendered by the same engine the command line and the
                    // served session use, and the finished file is read back
                    // before it is called done. The button is held out while
                    // a delivery is already running.
                    self.btn(
                        c,
                        x2 + sw2 - 132,
                        delivery_top + 66,
                        132,
                        28,
                        if self.delivery_run.is_some() {
                            ""
                        } else {
                            "delivery_execute"
                        },
                        if self.delivery_run.is_some() {
                            "Delivering…"
                        } else {
                            "Deliver"
                        },
                        1,
                    );
                }
                Err(e) => c.txt(x2, delivery_top + 56, sw2, &e, 13, false, AMBER),
            }
        }
        // Footer: revert, export and save the pending settings.
        self.btn(c, 24, bottom - 60, 89, 40, "reset", "Reset", 0);
        self.btn(c, 122, bottom - 60, 92, 40, "export", design::EXPORT, 0);
        self.btn(
            c,
            223,
            bottom - 60,
            139,
            40,
            "apply",
            if active > 0 { "Job running" } else { design::APPLY },
            1,
        );
    }
}

/// A size in bytes, as the window shows it.
fn size_text(value: u64) -> String {
    const UNITS: [&str; 5] = ["bytes", "KB", "MB", "GB", "TB"];
    let mut size = value as f64;
    let mut unit = 0;
    while size >= 1024.0 && unit + 1 < UNITS.len() {
        size /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{value} bytes")
    } else {
        format!("{size:.1} {}", UNITS[unit])
    }
}
