// The Settings tab: Live Config moved off the main page into its own tab.
// Included inside ui.rs; matches the existing dark-slate PANEL/FIELD/CYAN/AMBER UI style.
impl App {
    fn draw_settings_tab(&mut self, c: &mut Canvas, w: i32, h: i32) {
        let active = self.jobs.iter().filter(|j| j.active()).count();
        let changes = {
            let a = self.cfg.data();
            let b = self.edit.data();
            a.lines().zip(b.lines()).filter(|(x, y)| x != y).count()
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
        // The delivery presets: the preset that is chosen, the size of the
        // delivery and the verdict of the compatibility check. The size and
        // the verdict are read from the delivery engine, the same engine the
        // command line and the served session measure a delivery with.
        let delivery_top = top + 310;
        if delivery_top + 150 <= bottom - 96 {
            c.txt(x2, delivery_top, sw2, "Delivery", 15, true, WHITE);
            let catalog = crate::delivery_report::catalog();
            for (index, preset) in catalog.presets().iter().enumerate() {
                self.btn(
                    c,
                    x2 + (index % 4) as i32 * 126,
                    delivery_top + 28 + (index / 4) as i32 * 32,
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
                        delivery_top + 96,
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
                    c.txt(
                        x2,
                        delivery_top + 116,
                        sw2,
                        if compatibility.compatible {
                            "The target carries this delivery."
                        } else {
                            "The target does not carry this delivery."
                        },
                        13,
                        false,
                        if compatibility.compatible { GREEN } else { AMBER },
                    );
                    for (index, check) in compatibility.checks.iter().take(3).enumerate() {
                        c.txt(
                            x2,
                            delivery_top + 136 + index as i32 * 16,
                            sw2,
                            &format!(
                                "{}  {}",
                                if check.compatible { "carries" } else { "does not carry" },
                                check.detail
                            ),
                            12,
                            false,
                            MUTED,
                        );
                    }
                }
                Err(e) => c.txt(x2, delivery_top + 96, sw2, &e, 13, false, AMBER),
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