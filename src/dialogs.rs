impl App {
    /// What the selected capture mode records, in one line.
    fn mode_hint(&self) -> &'static str {
        match self.cap_mode {
            crate::capture::CaptureMode::Window => {
                "Record the selected window or display with system audio."
            }
            crate::capture::CaptureMode::Automatic => {
                "Ready. The engine follows the picture on the focused monitor and stops itself when it ends."
            }
            crate::capture::CaptureMode::Studio => {
                "Ready. The studio composites its scene on the primary display and records the picture."
            }
        }
    }

    fn overlay(&mut self, c: &mut Canvas, w: i32, h: i32) {
        self.hits.clear();
        for p in c.data() {
            *p = (*p >> 2) & 0x3f3f3f
        }
        if matches!(self.page,Page::Library|Page::Batch){self.library_panel(c,w,h);return}
        let width = if self.page == Page::Connections {
            1020
        } else if self.page == Page::Preview {
            696
        } else {
            632
        };
        let ht = if self.page == Page::Connections {
            654
        } else if self.page == Page::Preview {
            if self.playlist_active {
                612
            } else {
                600
            }
        } else if self.page == Page::Capture {
            540
        } else {
            504
        };
        let l = (w - width) / 2;
        let t = (h - ht) / 2;
        let x = l + 28;
        let s = width - 56;
        c.panel(l, t, width, ht, 20, PANEL, 0x3c536a);
        self.btn(c, l + width - 63, t + 18, 36, 34, "close", "@close", 0);
        c.txt(
            x,
            t + 17,
            if self.page == Page::Preview && self.viewing.is_some() { 222 } else { s - 66 },
            match self.page {
                Page::Details => "Movie details",
                Page::Preview if self.playlist_active => "Playlist",
                Page::Preview => "Media preview",
                Page::Quality => "Video quality",
                _ => "Connections",
            },
            23,
            true,
            WHITE,
        );
        c.line(x, t + 68, x + s, t + 68, 1., LINE);
        // Page::Capture is a full-page tab (ui_capture_tab.rs), not a dialog.
        if self.page == Page::Quality {
            use crate::quality::{RATE_LABELS,TEXTURE_LABELS,Quality};
            let q=self.edit.quality;
            if self.edit.remote && self.edit.ai!="@paired"{
                c.txt(x,t+98,s,"The exchange workflow sets its own final bitrate and filters.",16,true,WHITE);
                c.txt(x,t+136,s,"Choose Standard, Adaptive or AI DVD to use local quality controls.",15,false,SOFT);
                self.btn(c,x+s-125,t+436,125,42,"close","Back",1);
                return
            }
            c.txt(x,t+86,s,"Video bitrate",17,true,WHITE);
            let h=self.edit.height;
            for (i,label) in RATE_LABELS.iter().enumerate(){
                let b=Quality{rate_id:i,..q}.kbps(h,self.edit.queen) as f32/1000.;
                let name=if h==0{label.to_string()}else{format!("{label}   {b} Mbps")};
                self.btn(c,x+i as i32*195,t+119,186,40,&format!("rate{i}"),&name,if i==q.rate_id{2}else{0});
            }
            let size=if h==0{"Target depends on the source resolution. Higher rates use more space.".into()}else{
                let gb=(q.kbps(h,self.edit.queen) as f32/1000.+if self.edit.queen{0.65}else{0.22})*0.675;
                format!("About {gb:.1} GB for 90 minutes. File size varies with the film.")
            };
            c.txt(x,t+173,s,&size,15,false,SOFT);
            c.line(x,t+213,x+s,t+213,1.,LINE);
            c.txt(x,t+230,s,"Texture cleanup",17,true,WHITE);
            for (i,label) in TEXTURE_LABELS.iter().enumerate(){
                self.btn(c,x+i as i32*195,t+265,186,40,&format!("texture{i}"),label,if i==q.texture_id{2}else{0});
            }
            let (title,desc)=match q.texture_id{
                1=>("For a mix of soft and blocky areas","Smooths compression edges before scaling and limits sharpening."),
                2=>("For grain, speckles and halos","Reduces flicker and block edges. Turns off added sharpening."),
                _=>("Keep the selected enhancement as usual","Change the bitrate alone without applying extra cleanup.")
            };
            c.panel(x,t+324,s,88,10,FIELD,LINE);
            c.txt(x+16,t+338,s-32,title,16,true,CYAN);
            c.txt(x+16,t+369,s-32,desc,14,false,SOFT);
            self.btn(c,x,t+436,150,42,"quality_reset","Use defaults",0);
            self.btn(c,x+s-158,t+436,158,42,"quality_done","Done",1);
            return
        }
        if matches!(self.page, Page::Connections | Page::Details) {
            self.btn(c, x + s - 226, t + 18, 138, 32, "adv:open", "Professional Mode", if self.adv_open { 2 } else { 0 });
        }
        if self.page == Page::Connections {
            let paired = self.serve_controls.paired();
            let watched = self.edit.watch.clone();
            let path = self.edit.ai.clone();
            let lw = 516;
            c.txt(x, t + 78, lw, "Recording intake", 16, true, WHITE);
            self.btn(
                c,
                x,
                t + 108,
                lw - 92,
                36,
                "watch",
                if self.edit.watch.is_empty() {
                    "Choose a folder for finished recordings"
                } else {
                    watched.as_str()
                },
                2,
            );
            self.btn(c, x + lw - 82, t + 108, 82, 36, "unwatch", "Clear", 0);
            c.line(x, t + 158, x + lw, t + 158, 1., LINE);
            c.txt(x, t + 169, 176, "AI processing", 17, true, WHITE);
            self.btn(c, x + 182, t + 166, 98, 32, "loadpeer", "Pair file", 0);
            self.btn(
                c,
                x + 288,
                t + 166,
                104,
                32,
                if paired { "testpeer" } else { "" },
                "Test link",
                0,
            );
            self.btn(c, x + 400, t + 166, 116, 32, "unai", "Use local", 0);
            let selected = self.edit.ai == "@paired";
            self.btn(
                c,
                x,
                t + 212,
                248,
                36,
                if paired { "usepeer" } else { "" },
                if paired {
                    "Paired MCP worker"
                } else {
                    "No worker paired"
                },
                if selected { 2 } else { 0 },
            );
            self.btn(
                c,
                x + 258,
                t + 212,
                lw - 258,
                36,
                "ai",
                if !selected && !self.edit.ai.is_empty() {
                    path.as_str()
                } else {
                    "Use exchange folder"
                },
                if !selected && !self.edit.ai.is_empty() {
                    2
                } else {
                    0
                },
            );
            let position = self.peer_devices.iter().position(|(id, _)| id == &self.edit.device);
            self.btn(c, x, t + 259, 44, 34, if selected { "peer:previous" } else { "" }, "‹", 0);
            let (id, name) = position.and_then(|index| self.peer_devices.get(index))
                .map(|(id, name)| (id.as_str(), name.as_str()))
                .unwrap_or((self.edit.device.as_str(), "Unavailable on peer"));
            c.txt(x + 52, t + 264, 196, &format!("{id}  {name}"), 13, true, SOFT);
            self.btn(c, x + 254, t + 259, 44, 34, if selected { "peer:next" } else { "" }, "›", 0);
            c.txt(
                x + 308,
                t + 265,
                lw - 308,
                "Real-ESRGAN   /   4× model",
                14,
                false,
                SOFT,
            );
            c.txt(x, t + 300, lw, &self.peer_status, 14, false, CYAN);
            c.line(x, t + 338, x + lw, t + 338, 1., LINE);
            c.txt(x, t + 350, lw, "Server token & pairing", 17, true, WHITE);
            let any_endpoint_active =
                self.cfg.mcp || self.cfg.extra.serve_acp || self.cfg.extra.serve_a2a;
            self.btn(
                c,
                x,
                t + 385,
                160,
                37,
                if any_endpoint_active && !self.mcp.key.is_empty() {
                    "token"
                } else {
                    ""
                },
                "Copy token",
                0,
            );
            self.btn(c, x + 172, t + 385, 150, 37, "browse", "Discover", 0);
            c.txt(x, t + 434, lw, &self.network, 14, true, CYAN);
            c.txt(
                x,
                t + 468,
                lw,
                "Paired clients can read job data, submit media and download results.",
                13,
                false,
                SOFT,
            );
            c.txt(
                x,
                t + 494,
                lw,
                "Keep the token private. Discovery announces addresses only.",
                13,
                false,
                SOFT,
            );
            let bind_text = match self.serve_controls.binding {
                crate::serve_controls::Binding::Loopback => format!(
                    "Bind address: {} (port {})",
                    self.serve_controls.binding.address(),
                    self.serve_controls.port
                ),
                crate::serve_controls::Binding::Overlay(_) => format!(
                    "Bind address: 127.0.0.1, {} (port {})",
                    self.serve_controls.binding.address(),
                    self.serve_controls.port
                ),
                crate::serve_controls::Binding::Lan(_) => format!(
                    "Bind address: 127.0.0.1 (port {}) · LAN {} discovery-only",
                    self.serve_controls.port,
                    self.serve_controls.binding.address()
                ),
            };
            c.txt(x, t + 520, lw, &bind_text, 12, false, MUTED);
            c.line(x + lw + 18, t + 78, x + lw + 18, t + 566, 1., LINE);
            let rx = x + lw + 36;
            let rw = s - lw - 36;
            let serve_area = crate::preview_viewport::Rect::new(rx, t + 78, rw, 480);
            let live_addresses = self.mcp.addresses();
            let binding_options = self.serve_controls.binding_options();
            let regions = self.serve_controls.draw(c, serve_area, &live_addresses);
            for (control, rect) in regions {
                let key = match control {
                    crate::serve_controls::Control::Endpoint(crate::serve_controls::Endpoint::Mcp) => "mcp".to_owned(),
                    crate::serve_controls::Control::Endpoint(crate::serve_controls::Endpoint::Acp) => "acp".to_owned(),
                    crate::serve_controls::Control::Endpoint(crate::serve_controls::Endpoint::A2a) => "a2a".to_owned(),
                    crate::serve_controls::Control::Binding(index) => {
                        if binding_options
                            .get(index)
                            .is_some_and(crate::serve_controls::Binding::bindable)
                        {
                            format!("serve:binding:{index}")
                        } else {
                            String::new()
                        }
                    }
                    crate::serve_controls::Control::Discovery => "announce".to_owned(),
                    crate::serve_controls::Control::PortDown => "serve:port_down".to_owned(),
                    crate::serve_controls::Control::PortUp => "serve:port_up".to_owned(),
                    crate::serve_controls::Control::Scan => "serve:scan".to_owned(),
                };
                self.hit(c, rect.x, rect.y, rect.w, rect.h, &key);
            }
            self.btn(c, x, t + 586, 132, 42, "rekey", "Rotate key", 0);
            self.btn(c, x + s - 232, t + 586, 102, 42, "close", "Back", 0);
            self.btn(c, x + s - 120, t + 586, 120, 42, "apply", "Apply", 1);
            return;
        }
        if self.page == Page::Preview {
            if self.operation.previewing && !self.operation.subtitle_cues.is_empty() {
                let visible = self.operation.subtitle_visible;
                self.btn(c, x + 244, t + 18, 162, 34, "pv:subtitles",
                    if visible { "Hide subtitles" } else { "Show subtitles" }, if visible { 2 } else { 0 });
            }
            if let Some(viewing) = &self.viewing {
                let watched = viewing.playback.item.watched;
                self.btn(c, x + 418, t + 18, 164, 34, "pv:watched",
                    if watched { "Mark unwatched" } else { "Mark watched" }, 0);
            }
            // The chapter previews the player offers along the timeline take a
            // band under the transport row, so the picture gives up that space
            // only while a preview set is loaded.
            let chapters: Vec<usize> = self
                .preview_thumbnails
                .as_ref()
                .map(|strip| {
                    strip
                        .set
                        .entries
                        .iter()
                        .enumerate()
                        .filter(|(_, entry)| {
                            entry.kind == crate::playback_preview_thumbnails::PreviewKind::Chapter
                        })
                        .map(|(index, _)| index)
                        .collect()
                })
                .unwrap_or_default();
            let (chapters_paged, per_page, tiles_x_offset, tiles_w) =
                Self::preview_chapter_page_layout(chapters.len());
            let picture_height = if chapters.is_empty() {
                360
            } else if chapters_paged {
                300
            } else {
                316
            };
            self.preview_view.viewport.area =
                crate::preview_viewport::Rect::new(x, t + 84, 640, picture_height);
            self.preview_view.message = if self.playlist_active && self.playlist_item.is_none() {
                "Playlist finished".into()
            } else if self.prev_error.is_empty() {
                "Opening media…".into()
            } else {
                self.prev_error.clone()
            };
            let target_frame = self.preview_view.transport.position.frame;
            let target_ms = self.preview_view.transport.position.ms as i64;
            let checkerboard = self.preview_checkerboard_alpha();
            let chosen = self
                .preview_frames
                .select_for_display(target_frame, target_ms, Some(checkerboard))
                .or(self.preview_current.as_ref());
            let (before_slice, after_slice) = match chosen {
                Some(entry) => {
                    if !entry.size.is_empty() {
                        self.preview_view.viewport.size = entry.size;
                    }
                    (
                        Some(entry.before.as_slice()),
                        entry.after.as_deref().or(Some(entry.before.as_slice())),
                    )
                }
                None => (None, None),
            };
            let regions = self.preview_view.draw(c, before_slice, after_slice);
            if self.operation.previewing && self.operation.subtitle_visible {
                self.draw_subtitle_overlay(
                    c,
                    self.preview_view.viewport.area,
                    t + 18,
                    target_ms.max(0) as u64,
                );
            } else {
                self.operation.subtitle_pages = 0;
            }
            for (control, rect) in regions {
                let key = match control {
                    crate::preview_viewport::Control::StepBack => "pv:step_back",
                    crate::preview_viewport::Control::StepForward => "pv:step_forward",
                    crate::preview_viewport::Control::Compare => "pv:compare",
                    crate::preview_viewport::Control::Scrub => "pv:scrub",
                    crate::preview_viewport::Control::Split => "pv:split",
                    crate::preview_viewport::Control::MarkA => "pv:mark_a",
                    crate::preview_viewport::Control::MarkB => "pv:mark_b",
                };
                self.hit(c, rect.x, rect.y, rect.w, rect.h, key);
            }
            // The chapter previews under the timeline. Every chapter is
            // reachable without a fixed tile limit: all chapters render inline
            // when they fit across the strip, and paginate cleanly when larger.
            if !chapters.is_empty() {
                let row = crate::preview_viewport::TransportRow::below(
                    self.preview_view.viewport.place(c).rect,
                );
                let gap = 4;
                let strip_w = 640;
                let nav_w = 28;
                let tile_h = 36;
                let strip_y = row.back.y + row.back.h + 6;
                let total_pages = chapters.len().div_ceil(per_page).max(1);
                let current_page = self
                    .preview_thumbnails
                    .as_ref()
                    .map(|strip| strip.chapter_page.min(total_pages - 1))
                    .unwrap_or(0);
                if let Some(strip) = self.preview_thumbnails.as_mut() {
                    strip.chapter_page = current_page;
                }
                let start = current_page * per_page;
                let end = (start + per_page).min(chapters.len());
                let visible = &chapters[start..end];
                if chapters_paged {
                    self.btn(
                        c,
                        x,
                        strip_y,
                        nav_w,
                        tile_h,
                        if current_page > 0 {
                            "pv:preview_chapter_prev"
                        } else {
                            ""
                        },
                        "‹",
                        0,
                    );
                    self.btn(
                        c,
                        x + strip_w - nav_w,
                        strip_y,
                        nav_w,
                        tile_h,
                        if current_page + 1 < total_pages {
                            "pv:preview_chapter_next"
                        } else {
                            ""
                        },
                        "›",
                        0,
                    );
                }
                // Tile width stays between 24 DIP (W3C WCAG 2.2 SC 2.5.8 Target
                // Size Minimum: 24x24 DIP) and 64 DIP (exact 16:9 aspect width
                // for the 36 DIP tile height: 36 * 16 / 9 = 64 DIP, ITU-R
                // BT.709 / SMPTE ST 274).
                const MIN_CHAPTER_TILE_W: i32 = 24;
                const MAX_CHAPTER_TILE_W: i32 = 64;
                let count = visible.len().max(1);
                let tile_w = ((tiles_w - gap * (count as i32 - 1)) / count as i32)
                    .clamp(MIN_CHAPTER_TILE_W, MAX_CHAPTER_TILE_W);
                for (slot, index) in visible.iter().enumerate() {
                    let tile_x = x + tiles_x_offset + slot as i32 * (tile_w + gap);
                    {
                        let Some(image) = self.preview_thumbnail_image(*index) else {
                            continue;
                        };
                        c.panel(tile_x, strip_y, tile_w, tile_h, 4, PANEL, LINE);
                        let placement = crate::preview_viewport::Placement {
                            rect: crate::preview_viewport::Rect::new(
                                tile_x + 1,
                                strip_y + 1,
                                tile_w - 2,
                                tile_h - 2,
                            ),
                            device: crate::preview_viewport::Rect::new(
                                c.px(tile_x + 1),
                                c.px(strip_y + 1),
                                c.px(tile_w - 2),
                                c.px(tile_h - 2),
                            ),
                        };
                        crate::preview_viewport::blit(
                            c,
                            &image.pixels,
                            crate::preview_viewport::Size::new(image.width, image.height),
                            &placement,
                        );
                    }
                    self.hit(
                        c,
                        tile_x,
                        strip_y,
                        tile_w,
                        tile_h,
                        &format!("pv:preview_chapter:{index}"),
                    );
                }
                if chapters_paged {
                    c.txt(
                        x,
                        strip_y + tile_h + 4,
                        strip_w,
                        &format!(
                            "Chapters {}–{} of {}  ·  Page {}/{}",
                            start + 1,
                            end,
                            chapters.len(),
                            current_page + 1,
                            total_pages
                        ),
                        11,
                        false,
                        MUTED,
                    );
                }
            }
            // The preview that stands for the time under the pointer.
            let hovered = self
                .preview_thumbnails
                .as_ref()
                .and_then(|strip| strip.hovered);
            if let Some(index) = hovered {
                let row = crate::preview_viewport::TransportRow::below(
                    self.preview_view.viewport.place(c).rect,
                );
                let label = self
                    .preview_thumbnails
                    .as_ref()
                    .and_then(|strip| strip.set.entries.get(index))
                    .map(|entry| {
                        (
                            crate::contact_sheet::format_timestamp(entry.timestamp_ms),
                            entry.title.clone().unwrap_or_default(),
                        )
                    });
                let hover_x = self.hover.0;
                let viewport = self.preview_view.viewport.area;
                if let (Some(image), Some((stamp, title))) =
                    (self.preview_thumbnail_image(index), label)
                {
                    let iw = image.width;
                    let ih = image.height;
                    // Default thumbnail width (160 DIP, matching
                    // `playback_preview_thumbnails.thumbnail_width`), clamped
                    // only to the preview viewport width.
                    let bubble_w = 160.min(viewport.w.max(3));
                    // Minimum 3 DIP preserves a 1 DIP interior inside the 1 DIP
                    // border on each side; upper bound is the exact vertical
                    // space inside the preview viewport above the transport row.
                    const MIN_BUBBLE_IMAGE_H: i32 = 3;
                    let caption_h = 18;
                    let bubble_margin = 8;
                    let max_image_h = (row.back.y - bubble_margin - viewport.y - caption_h)
                        .max(MIN_BUBBLE_IMAGE_H);
                    let image_h = if iw == 0 {
                        // 16:9 aspect fallback (ITU-R BT.709 / SMPTE ST 274).
                        (bubble_w * 9 / 16).clamp(MIN_BUBBLE_IMAGE_H, max_image_h)
                    } else {
                        ((bubble_w as f64 * ih as f64 / iw as f64).round() as i32)
                            .clamp(MIN_BUBBLE_IMAGE_H, max_image_h)
                    };
                    let bubble_h = image_h + caption_h;
                    let bubble_x = (hover_x - bubble_w / 2)
                        .clamp(viewport.x, viewport.x + viewport.w - bubble_w);
                    let bubble_y = (row.back.y - bubble_h - bubble_margin).max(viewport.y);
                    c.panel(bubble_x, bubble_y, bubble_w, bubble_h, 6, PANEL, LINE);
                    let placement = crate::preview_viewport::Placement {
                        rect: crate::preview_viewport::Rect::new(
                            bubble_x + 1,
                            bubble_y + 1,
                            bubble_w - 2,
                            image_h - 2,
                        ),
                        device: crate::preview_viewport::Rect::new(
                            c.px(bubble_x + 1),
                            c.px(bubble_y + 1),
                            c.px(bubble_w - 2),
                            c.px(image_h - 2),
                        ),
                    };
                    crate::preview_viewport::blit(
                        c,
                        &image.pixels,
                        crate::preview_viewport::Size::new(iw, ih),
                        &placement,
                    );
                    let caption = if title.trim().is_empty() {
                        stamp
                    } else {
                        format!("{stamp}  {title}")
                    };
                    c.txt(
                        bubble_x + 6,
                        bubble_y + image_h,
                        bubble_w - 12,
                        &caption,
                        11,
                        false,
                        SOFT,
                    );
                }
            }
            c.txt(
                x,
                t + 516,
                260,
                &format!(
                    "{:.3} s · Frame {}",
                    self.ms as f64 / 1000.,
                    self.preview_view.transport.position.frame,
                ),
                13,
                false,
                SOFT,
            );
            let stats = self.viewport.stats();
            let placements = self.viewport.placements();
            let display = if placements.is_empty() {
                "No display".to_owned()
            } else {
                placements
                    .iter()
                    .map(|place| {
                        format!(
                            "Display {}  {}x{} @ {}%",
                            place.display + 1,
                            place.rect.width,
                            place.rect.height,
                            place.density
                        )
                    })
                    .collect::<Vec<String>>()
                    .join("   /   ")
            };
            c.txt(
                x,
                t + 538,
                260,
                &format!(
                    "{} frames · {} dropped · {}",
                    stats.published,
                    stats.dropped,
                    self.viewport.tone().label()
                ),
                12,
                false,
                MUTED,
            );
            if self.playlist_active {
                c.txt(x, t + 46, 400, &display, 12, false, MUTED);
            } else {
                c.txt(x, t + 564, 260, &self.preview_audio.label(), 13, false, SOFT);
                c.txt(x + 274, t + 564, 366, &display, 12, false, MUTED);
            }
            self.btn(
                c,
                x + 274,
                t + 516,
                106,
                38,
                if self.stream.is_none() && !self.preview_seek { "" } else { "pause" },
                if self.paused { "Resume" } else { "Pause" },
                0,
            );
            self.btn(c, x + 390, t + 516, 108, 38, "preview", "Replay", 0);
            self.btn(c, x + 510, t + 516, 130, 38, "close", "Back", 1);
            if self.playlist_active {
                c.txt(
                    x,
                    t + 564,
                    s - 268,
                    &self.playlist_status,
                    12,
                    false,
                    if self.playlist_missing.is_empty() {
                        SOFT
                    } else {
                        AMBER
                    },
                );
                if let Some(note) = self.playlist_missing.last() {
                    let detail = note.rsplit(['/', '\\']).next().unwrap_or(note);
                    c.txt(
                        x,
                        t + 582,
                        s - 268,
                        &format!("Skipped {}  ·  {detail}", self.playlist_missing.len()),
                        11,
                        false,
                        AMBER,
                    );
                }
                self.btn(c, x + s - 262, t + 564, 82, 34, "pl:previous", "Prev", 0);
                self.btn(c, x + s - 172, t + 564, 82, 34, "pl:next", "Next", 0);
                self.btn(c, x + s - 82, t + 564, 82, 34, "pl:stop", "Stop", 0);
            }
            return;
        }
        let Some(i) = self.index() else { return };
        let j = self.jobs[i].clone();
        let can = !j.active() && j.phase != "Saved" && j.phase != "Archived";
        c.txt(
            x,
            t + 86,
            s,
            "Movie name and optional year",
            15,
            true,
            WHITE,
        );
        c.panel(x, t + 119, s, 44, 8, FIELD, if can { CYAN } else { LINE });
        if can && self.all {
            c.panel(x + 8, t + 125, s - 16, 32, 5, 0x25495e, 0x25495e)
        }
        c.txt(
            x + 14,
            t + 128,
            s - 28,
            &if self.title.is_empty() {
                "Type a movie name here".into()
            } else if can && !self.all {
                format!("{}│", self.title)
            } else {
                self.title.clone()
            },
            16,
            false,
            if self.title.is_empty() { MUTED } else { WHITE },
        );
        if can {
            let title_text = self.title.clone();
            self.record_text_caret(
                c,
                x,
                t + 119,
                s,
                44,
                x + 14,
                t + 128,
                (s - 28).max(20),
                24,
                &title_text,
                16,
                false,
                false,
            );
        }
        let sel = j.options.get(j.pick);
        c.txt(
            x,
            t + 182,
            s - 110,
            &sel.map(|v| v.summary())
                .unwrap_or_else(|| "Feature information unavailable".into()),
            15,
            true,
            SOFT,
        );
        let canpick = can && j.ready.as_os_str().is_empty();
        self.btn(
            c,
            x + s - 86,
            t + 176,
            38,
            34,
            if canpick && j.pick > 0 { "earlier" } else { "" },
            "@back",
            0,
        );
        self.btn(
            c,
            x + s - 39,
            t + 176,
            38,
            34,
            if canpick && j.pick + 1 < j.options.len() {
                "later"
            } else {
                ""
            },
            "@go",
            0,
        );
        c.line(x, t + 225, x + s, t + 225, 1., LINE);
        c.txt(
            x,
            t + 238,
            s,
            &j.phase,
            17,
            true,
            if j.active() || j.phase == "Saved" || j.phase=="Bonus disc" {
                CYAN
            } else {
                AMBER
            },
        );
        c.txt(x, t + 269, s, &j.note, 15, false, WHITE);
        c.txt(
            x,
            t + 300,
            s,
            &j.playable().display().to_string(),
            14,
            false,
            SOFT,
        );
        let is_duplicate = j.phase == "Duplicate";
        let existing_dup_mp4 = if is_duplicate && !self.cfg.dest.trim().is_empty() {
            crate::queue::find_existing_copy(std::path::Path::new(&self.cfg.dest), &j.name)
                .ok()
                .flatten()
                .filter(|p| {
                    p.is_file()
                        && p.extension()
                            .and_then(|e| e.to_str())
                            .is_some_and(|e| e.eq_ignore_ascii_case("mp4"))
                })
        } else {
            None
        };
        if !j.note.is_empty() {
            self.btn(c, x, t + 341, if is_duplicate { 118 } else { 124 }, 36, "copy", "Copy details", 0)
        }
        if can {
            let ax = if is_duplicate { x + 126 } else { x + 134 };
            let aw = if is_duplicate { 110 } else { 126 };
            self.btn(c, ax, t + 341, aw, 36, "archive", "Archive job", 0);
            self.btn(c, ax + aw + 8, t + 341, if is_duplicate { 92 } else { 108 }, 36, "remove_job", "Remove", 0);
            if is_duplicate && existing_dup_mp4.is_some() {
                self.btn(c, ax + aw + 108, t + 341, 134, 36, "duplicate_resync", "Resync existing", 2);
            }
        } else if !j.active() {
            if !j.id.starts_with("folder:") {
                self.btn(c, x + 132, t + 341, 108, 36, "remove_job", "Remove entry", 0);
            }
            if j.phase == "Saved" && j.saved.is_file() {
                let is_mp4 = j
                    .saved
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("mp4"));
                if j.id.starts_with("folder:") {
                    self.btn(c, x + 132, t + 341, 116, 36, "delete_saved_file", "Delete file", 4);
                    self.btn(c, x + 256, t + 341, 110, 36, "convert_job", "Convert…", 2);
                    if is_mp4 {
                        self.btn(c, x + 374, t + 341, 110, 36, "resync_saved_file", "Resync…", 2);
                    }
                } else {
                    self.btn(c, x + 248, t + 341, 98, 36, "delete_saved_file", "Delete file", 4);
                    self.btn(c, x + 354, t + 341, 98, 36, "convert_job", "Convert…", 2);
                    if is_mp4 {
                        self.btn(c, x + 460, t + 341, 104, 36, "resync_saved_file", "Resync…", 2);
                    }
                }
            }
        }
        if !is_duplicate && self.cfg.queen && j.drive.as_ref().is_some_and(|d|d.kind=="DVD") && (can || Self::can_take_over(&j)){
            self.btn(c,x+398,t+341,158,36,"job_menu","DVD menu",2);
        }
        if is_duplicate {
            self.btn(c, x, t + 383, 164, 36, "duplicate_replace", "Replace original", 4);
            self.btn(c, x + 174, t + 383, 166, 36, "duplicate_side_by_side", "Save side-by-side", 2);
            c.txt(
                x + 350,
                t + 393,
                s - 350,
                "Swaps only after full verify",
                13,
                false,
                MUTED,
            );
        } else if j.phase == "Extras review" || (j.phase == "Saved" && !j.extras.is_empty()) {
            let n = j.extras.len();
            let has_failures = !j.extras_failed.is_empty();
            if n > 0 {
                let label = if has_failures {
                    "Retry extras"
                } else {
                    "Save extras"
                };
                self.btn(c, x, t + 383, 132, 36, "extras_save", label, 2);
            }
            if j.phase == "Extras review" {
                let skip_x = if n > 0 { x + 142 } else { x };
                let text_x = if n > 0 { x + 280 } else { x + 142 };
                self.btn(c, skip_x, t + 383, 122, 36, "extras_skip", "Skip extras", 0);
                let (prompt, color) = if has_failures {
                    (
                        format!(
                            "{n} failed — retry or skip: {}",
                            crate::bonus_extras::format_failed_extras(&j.extras_failed)
                        ),
                        AMBER,
                    )
                } else if n > 0 {
                    (
                        format!("{n} bonus extras found. Save them or skip them."),
                        MUTED,
                    )
                } else {
                    (
                        "No bonus extras are queued to save. Reinsert the disc or skip.".into(),
                        MUTED,
                    )
                };
                c.txt(
                    text_x,
                    t + 393,
                    s - (text_x - x),
                    &prompt,
                    13,
                    false,
                    color,
                );
            } else {
                let (prompt, color) = if has_failures {
                    (
                        format!(
                            "{n} failed — retry: {}",
                            crate::bonus_extras::format_failed_extras(&j.extras_failed)
                        ),
                        AMBER,
                    )
                } else {
                    (
                        format!("{n} bonus extras are ready to save beside the movie."),
                        MUTED,
                    )
                };
                c.txt(
                    x + 142,
                    t + 393,
                    s - 142,
                    &prompt,
                    13,
                    false,
                    color,
                );
            }
        } else if can && j.can_repair() {
            self.btn(c,x,t+383,165,36,"donor","Match DVD folder",2);
            self.btn(c,x+174,t+383,162,36,"scene_search","Copy search link",0);
            c.txt(x+350,t+393,s-350,"Title and estimated chapter",13,false,MUTED);
        } else {c.txt(
            x,
            t + 389,
            s,
            if j.phase=="Bonus disc" {
                "For extras, choose DVD menu before reinserting the bonus DVD."
            } else if can {
                "Type to rename. Use Ctrl+A to replace the complete title."
            } else if j.active() {
                "This job uses the settings saved when it was started."
            } else {
                "Your original source is unchanged."
            },
            14,
            false,
            MUTED,
        );}
        self.btn(
            c,
            x,
            t + 432,
            120,
            44,
            if !j.active() && j.phase!="Saved" && j.recovery_folder().is_dir() {
                "recovery"
            } else if matches!(j.phase.as_str(),"Needs file"|"Bonus disc") {""} else {"preview"},
            if !j.active() && j.phase!="Saved" && j.recovery_folder().is_dir() {"Recovery"} else {"Preview"},
            0,
        );
        if j.active() {
            self.btn(
                c,
                x + 130,
                t + 432,
                116,
                44,
                "pause_job",
                if j.paused.load(Ordering::Relaxed) {
                    "Resume"
                } else {
                    "Pause"
                },
                0,
            );
        }
        if can {
            self.btn(c, x + 130, t + 432, 116, 44, "pair", "Pair file", 0);
        }
        self.btn(c, x + s - 255, t + 432, 97, 44, "close", "Back", 0);
        let (k, label) = if j.active() {
            ("stop", "Stop job")
        } else if j.phase == "Saved" {
            ("show", "Show folder")
        } else if j.phase == "Archived" {
            ("restore", "Restore job")
        } else if j.phase == "Needs file" {
            ("listen", "Set intake")
        } else if j.phase == "Extras review" {
            ("close","Done")
        } else if j.phase=="Bonus disc" {
            ("close","Done")
        } else if j.phase == "Review" {
            ("retry", "Convert")
        } else if j.phase == "Duplicate" && clean(&self.title) == j.name {
            ("duplicate_side_by_side", "Save both")
        } else {
            ("retry", "Retry")
        };
        self.btn(c, x + s - 146, t + 432, 146, 44, k, label, 1)
    }
    fn close(&mut self) {
        if self.page == Page::Preview {
            if self.playlist_active {
                if let Err(e) = self.playlist_action("stop") {
                    self.status = e;
                    self.playlist_end();
                }
            }
            self.flush_watch();
            self.preview_audio = Default::default();
            self.viewing = None;
        }
        self.stream = None;
        self.focus = usize::MAX;
        self.cap_editing.clear();
        if self.src_mgr_open {
            self.src_mgr_open = false;
            self.src_mgr_editing.clear();
            return;
        }
        if self.radio_open {
            self.radio_open = false;
            self.radio_editing.clear();
            return;
        }
        if self.pb_open {
            self.pb_open = false;
            self.pb_editing.clear();
            return;
        }
        if self.hk_open {
            self.hk_open = false;
            self.hk_editing.clear();
            return;
        }
        if self.page == Page::Operations && self.operation.spectral_open {
            self.operation.spectral_open = false;
            return;
        }
        if self.midi_open {
            self.stop_midi_listener();
            self.midi_open = false;
            self.midi_catalog_open = false;
            self.midi_editing.clear();
            return;
        }
        self.page = match self.page {
            Page::Preview if self.operation.previewing => { self.operation.previewing = false; Page::Operations },
            Page::Preview => Page::Details,
            _ => Page::Main,
        }
    }
    /// Build the `monitor_picker::MonitorLayout` from the enumerated displays
    /// using the live DPI framing setting.
    fn cap_picker_layout(&self) -> crate::monitor_picker::MonitorLayout {
        let displays: Vec<crate::monitor_picker::Display> = self
            .cap_displays
            .iter()
            .map(|display| display.picker(self.cap_dpi_framing))
            .collect();
        crate::monitor_picker::MonitorLayout::measure(&displays)
    }
    /// Synchronize `self.cap_picker` (`PickerState`) through `monitor_picker`'s
    /// `select_focus`, `set_assist`, `set_crop`, and `reset_crop`.
    fn sync_cap_picker_state(&mut self) {
        use crate::monitor_picker as picker;
        let layout = self.cap_picker_layout();
        let chosen: Vec<usize> = self
            .cap_picks
            .iter()
            .enumerate()
            .filter(|(_, on)| **on)
            .map(|(index, _)| index)
            .collect();
        let desired_focus = if chosen.len() == 1 && self.cap_win_idx.is_none() {
            picker::Focus::Single(chosen[0])
        } else {
            picker::Focus::Both
        };
        if let Ok(next) = picker::select_focus(&self.cap_picker, &layout, desired_focus) {
            self.cap_picker = next;
        }
        let assist = self.cap_region_mode == crate::capture_select::RegionMode::Ai;
        if let Ok(next) =
            picker::set_assist(&self.cap_picker, assist, self.cap_picker.max_shrink_percent)
        {
            self.cap_picker = next;
        }
        let trimmed = self.cap_region_text.trim();
        if trimmed.is_empty() {
            self.cap_picker = picker::reset_crop(&self.cap_picker);
        } else if let Ok((x, y, w, h)) = crate::capture_select::parse_region(trimmed) {
            let raw = picker::Crop {
                left: x,
                top: y,
                right: x.saturating_add(w as i32),
                bottom: y.saturating_add(h as i32),
            };
            if let Ok(next) = picker::set_crop(&self.cap_picker, &layout, &raw) {
                self.cap_picker = next;
            }
        }
    }
    /// Enumerates the desktop for the monitor picker and carries the persisted
    /// selection into the picker.
    fn refresh_cap_picker(&mut self) {
        self.cap_displays = crate::capture_select::list_displays();
        self.cap_windows = crate::capture_select::list_windows();
        self.load_cap_selection();
    }
    /// Carries the persisted capture selection from unified `studio.json` into
    /// the picker: the picker shows what the product really runs with.
    pub(crate) fn load_cap_selection(&mut self) {
        let stamp = crate::engine_cli::StudioSettingsStamp::current();
        let registry = match crate::capture_select::load_registry() {
            Ok(registry) => registry,
            Err(e) => {
                self.status = e;
                self.cap_picks = vec![false; self.cap_displays.len()];
                self.cap_win_idx = None;
                self.sync_cap_picker_state();
                return;
            }
        };
        self.apply_loaded_studio_settings(registry.clone(), stamp);
        self.refresh_settings_validation();
        let (source, _) =
            crate::capture_select::capture_setting(&registry, crate::capture_select::SOURCE_KEY);
        let (region, _) =
            crate::capture_select::capture_setting(&registry, crate::capture_select::REGION_KEY);
        let (mode, _) = crate::capture_select::capture_setting(
            &registry,
            crate::capture_select::REGION_MODE_KEY,
        );
        let (framing, _) = crate::capture_select::capture_setting(
            &registry,
            crate::capture_select::DPI_FRAMING_KEY,
        );
        let (window_method, _) = crate::capture_select::capture_setting(
            &registry,
            crate::capture_select::WINDOW_METHOD_KEY,
        );
        let (capture_cursor, _) = crate::capture_select::capture_setting(
            &registry,
            crate::capture_select::CAPTURE_CURSOR_KEY,
        );
        self.cap_dpi_framing = framing.as_bool().unwrap_or(true);
        self.cap_region_mode = crate::capture_select::RegionMode::parse(
            mode.as_text().unwrap_or("manual"),
        )
        .unwrap_or(crate::capture_select::RegionMode::Manual);
        self.cap_window_method = disc_os_ffi::capture_devices::WindowCaptureMethod::parse(
            window_method.as_text().unwrap_or("auto"),
        )
        .unwrap_or_default();
        self.cap_capture_cursor = capture_cursor.as_bool().unwrap_or(true);
        self.cap_picks = vec![false; self.cap_displays.len()];
        self.cap_win_idx = None;
        if let Ok(selection) =
            crate::capture_select::SourceSelection::parse(source.as_text().unwrap_or("auto"))
        {
            match selection {
                crate::capture_select::SourceSelection::Monitor(index) => {
                    if let Some(slot) = self.cap_picks.get_mut(index) {
                        *slot = true;
                    }
                }
                crate::capture_select::SourceSelection::Monitors(indices) => {
                    for index in indices {
                        if let Some(slot) = self.cap_picks.get_mut(index) {
                            *slot = true;
                        }
                    }
                }
                crate::capture_select::SourceSelection::DisplayId(id) => {
                    if let Some(index) = self.cap_displays.iter().position(|d| d.matches_id(&id)) {
                        if let Some(slot) = self.cap_picks.get_mut(index) {
                            *slot = true;
                        }
                    }
                }
                crate::capture_select::SourceSelection::DisplayIds(ids) => {
                    for id in ids {
                        if let Some(index) =
                            self.cap_displays.iter().position(|d| d.matches_id(&id))
                        {
                            if let Some(slot) = self.cap_picks.get_mut(index) {
                                *slot = true;
                            }
                        }
                    }
                }
                crate::capture_select::SourceSelection::All => {
                    for slot in self.cap_picks.iter_mut() {
                        *slot = true;
                    }
                }
                crate::capture_select::SourceSelection::Window(id) => {
                    self.cap_win_idx = self.cap_windows.iter().position(|window| window.id == id);
                }
                _ => {}
            }
        }
        self.cap_region_text = region.as_text().unwrap_or("").trim().to_owned();
        self.cap_ai_text.clear();
        self.sync_cap_picker_state();
    }
    /// The picker's selection as the source selection the product carries,
    /// using stable display IDs whenever concrete displays are chosen.
    fn cap_selection(&self) -> crate::capture_select::SourceSelection {
        if let Some(index) = self.cap_win_idx {
            if let Some(window) = self.cap_windows.get(index) {
                return crate::capture_select::SourceSelection::Window(window.id);
            }
        }
        let chosen: Vec<usize> = self
            .cap_picks
            .iter()
            .enumerate()
            .filter(|(_, on)| **on)
            .map(|(index, _)| index)
            .collect();
        match chosen.len() {
            0 => crate::capture_select::SourceSelection::Auto,
            1 => self
                .cap_displays
                .get(chosen[0])
                .map(|d| crate::capture_select::SourceSelection::DisplayId(d.id.clone()))
                .unwrap_or(crate::capture_select::SourceSelection::Monitor(chosen[0])),
            _ => {
                let ids: Vec<String> = chosen
                    .iter()
                    .filter_map(|&idx| self.cap_displays.get(idx).map(|d| d.id.clone()))
                    .collect();
                if ids.len() == chosen.len() {
                    crate::capture_select::SourceSelection::DisplayIds(ids)
                } else {
                    crate::capture_select::SourceSelection::Monitors(chosen)
                }
            }
        }
    }
    /// Validate and persist the picker's selection, region, region mode, and
    /// DPI framing atomically into unified `studio.json`, refusing any
    /// out-of-bounds region or incompatible source/region pair without
    /// mutating `studio.json`.
    fn try_apply_cap_selection(&mut self) -> R<()> {
        let selection = self.cap_selection();
        let region = self.cap_region_text.trim().to_owned();
        if !region.is_empty() {
            crate::capture_select::parse_region(&region)?;
        }
        let stable_selection = selection.resolve_stable(&self.cap_displays, &self.cap_windows)?;
        let source_serialized = stable_selection.serialize();
        let mode_str = self.cap_region_mode.as_str().to_owned();
        let dpi_str = if self.cap_dpi_framing { "true" } else { "false" };
        let method_str = self.cap_window_method.as_str();
        let cursor_str = if self.cap_capture_cursor { "true" } else { "false" };
        let updates: [(&str, &str); 6] = [
            (crate::capture_select::SOURCE_KEY, source_serialized.as_str()),
            (crate::capture_select::REGION_KEY, region.as_str()),
            (crate::capture_select::REGION_MODE_KEY, mode_str.as_str()),
            (crate::capture_select::DPI_FRAMING_KEY, dpi_str),
            (crate::capture_select::WINDOW_METHOD_KEY, method_str),
            (crate::capture_select::CAPTURE_CURSOR_KEY, cursor_str),
        ];
        let updated = crate::capture_select::apply_capture_updates_with_desktop(
            &self.studio_settings,
            &updates,
            crate::settings_registry::Origin::UserOverride,
            &self.cap_displays,
            &self.cap_windows,
        )?;
        crate::capture_select::save_registry(&updated)?;
        self.studio_settings = updated;
        self.refresh_settings_validation();
        self.sync_cap_picker_state();
        // Sync the window capture source list selection (`cap_src:i`).
        let wanted = match &stable_selection {
            crate::capture_select::SourceSelection::Monitor(index) => format!("monitor:{index}"),
            crate::capture_select::SourceSelection::DisplayId(id) => self
                .cap_displays
                .iter()
                .position(|d| d.matches_id(id))
                .map(|index| format!("monitor:{index}"))
                .unwrap_or_default(),
            crate::capture_select::SourceSelection::Window(id) => format!("hwnd:{id}"),
            _ => String::new(),
        };
        if !wanted.is_empty() {
            if let Some(position) = self.cap_sources.iter().position(|src| src.id == wanted) {
                self.cap_idx = position;
            } else if let Some(idx_str) = wanted.strip_prefix("monitor:") {
                let alt = format!("screen:{idx_str}");
                if let Some(position) = self.cap_sources.iter().position(|src| src.id == alt) {
                    self.cap_idx = position;
                }
            }
        }
        // The capture engine opens the focus written to the capture settings.
        let mut rows = crate::overrides::load_capture_rows();
        let focus = stable_selection.to_monitor_focus().serialize();
        match rows.iter_mut().find(|row| row.0 == "cap.basic.focus") {
            Some(row) => row.1 = focus,
            None => rows.push(("cap.basic.focus".to_owned(), focus)),
        }
        crate::overrides::save_capture_rows(&rows)?;
        Ok(())
    }

    /// Carries the picker's selection, region, region mode, and DPI framing
    /// into unified `studio.json`, recording any refusal visibly in `self.status`
    /// while leaving `studio.json` untouched on error.
    fn apply_cap_selection(&mut self) {
        if let Err(e) = self.try_apply_cap_selection() {
            self.status = e;
        }
    }

    /// Virtual-desktop bounding box `(min_x, min_y, width, height)` spanning
    /// every enumerated display and the currently resolved capture scope, used
    /// by the declared crop-overlay preview and pointer drag projection.
    pub(crate) fn cap_overlay_virtual_bounds(&self) -> (i32, i32, i32, i32) {
        let mut min_x = i32::MAX;
        let mut min_y = i32::MAX;
        let mut max_x = i32::MIN;
        let mut max_y = i32::MIN;
        for display in &self.cap_displays {
            let b = display.physical_bounds(self.cap_dpi_framing);
            min_x = min_x.min(b.x);
            min_y = min_y.min(b.y);
            max_x = max_x.max(b.x + b.width as i32);
            max_y = max_y.max(b.y + b.height as i32);
        }
        let sel = self.cap_selection();
        if let Ok(base) = crate::capture_select::resolve_selection(
            &sel,
            &self.cap_displays,
            &self.cap_windows,
            None,
            self.cap_dpi_framing,
        ) {
            min_x = min_x.min(base.scope.x);
            min_y = min_y.min(base.scope.y);
            max_x = max_x.max(base.scope.x + base.scope.width as i32);
            max_y = max_y.max(base.scope.y + base.scope.height as i32);
        }
        if min_x >= max_x || min_y >= max_y {
            return (0, 0, 1920, 1080);
        }
        (min_x, min_y, (max_x - min_x).max(2), (max_y - min_y).max(2))
    }

    /// Aspect-fitted inner projection rectangle `(ox, oy, draw_w, draw_h)`
    /// inside a preview box `(px, py, pw, ph)`.
    pub(crate) fn cap_overlay_projection(
        px: i32,
        py: i32,
        pw: i32,
        ph: i32,
        vw: i32,
        vh: i32,
    ) -> (i32, i32, i32, i32) {
        let ix = px + 4;
        let iy = py + 4;
        let iw = (pw - 8).max(8);
        let ih = (ph - 8).max(8);
        let scale = (iw as f64 / vw.max(2) as f64).min(ih as f64 / vh.max(2) as f64);
        let draw_w = ((vw as f64 * scale).round() as i32).clamp(4, iw);
        let draw_h = ((vh as f64 * scale).round() as i32).clamp(4, ih);
        let ox = ix + (iw - draw_w) / 2;
        let oy = iy + (ih - draw_h) / 2;
        (ox, oy, draw_w, draw_h)
    }

    /// Map a pointer drag across `"cap_overlay_preview"` into an even-pixel
    /// scope-relative crop and persist it through `try_apply_cap_selection`.
    pub(crate) fn drag_cap_overlay_preview(
        &mut self,
        start_pt: (i32, i32),
        end_pt: (i32, i32),
    ) -> bool {
        let Some(hit_idx) = self
            .hits
            .iter()
            .position(|h| h.action == "cap_overlay_preview")
        else {
            return false;
        };
        let hit = &self.hits[hit_idx];
        let (px, py, pw, ph) = (hit.x, hit.y, hit.w, hit.h);
        let (vx, vy, vw, vh) = self.cap_overlay_virtual_bounds();
        let (ox, oy, draw_w, draw_h) = Self::cap_overlay_projection(px, py, pw, ph, vw, vh);
        let sel = self.cap_selection();
        let Ok(base) = crate::capture_select::resolve_selection(
            &sel,
            &self.cap_displays,
            &self.cap_windows,
            None,
            self.cap_dpi_framing,
        ) else {
            return false;
        };
        let map_pt = |(mx, my): (i32, i32)| -> (i32, i32) {
            let tx = ((mx - ox) as f64 / draw_w.max(1) as f64).clamp(0.0, 1.0);
            let ty = ((my - oy) as f64 / draw_h.max(1) as f64).clamp(0.0, 1.0);
            (
                vx + (tx * vw as f64).round() as i32,
                vy + (ty * vh as f64).round() as i32,
            )
        };
        let (ax, ay) = map_pt(start_pt);
        let (bx, by) = map_pt(end_pt);
        let sw = (base.scope.width as i32) & !1;
        let sh = (base.scope.height as i32) & !1;
        if sw < 2 || sh < 2 {
            return false;
        }
        let left = ((ax.min(bx) - base.scope.x).clamp(0, sw - 2)) & !1;
        let top = ((ay.min(by) - base.scope.y).clamp(0, sh - 2)) & !1;
        let right = (((ax.max(bx) - base.scope.x).clamp(left + 2, sw)) + 1) & !1;
        let bottom = (((ay.max(by) - base.scope.y).clamp(top + 2, sh)) + 1) & !1;
        let raw = crate::monitor_picker::Crop {
            left,
            top,
            right: right.min(sw).max(left + 2),
            bottom: bottom.min(sh).max(top + 2),
        };
        let layout = self.cap_picker_layout();
        let placed = match crate::monitor_picker::set_crop(&self.cap_picker, &layout, &raw) {
            Ok(next) => {
                self.cap_picker = next;
                next.crop.unwrap_or(raw)
            }
            Err(_) => {
                self.cap_picker.crop = Some(raw);
                raw
            }
        };
        let prev_text = self.cap_region_text.clone();
        self.cap_region_text = crate::capture_select::format_region(&placed);
        self.cap_editing.clear();
        self.focus = hit_idx;
        match self.try_apply_cap_selection() {
            Ok(()) => {
                self.status = format!("Crop {}.", self.cap_region_text);
            }
            Err(e) => {
                self.cap_region_text = prev_text;
                self.sync_cap_picker_state();
                self.status = e;
            }
        }
        true
    }

    /// Move (`!resize`) or resize (`resize`) the crop overlay rectangle by the
    /// `.dzv3` `keyboard_move_step_px` token on even physical-pixel boundaries.
    fn nudge_cap_overlay_crop(&mut self, wp: usize, resize: bool) {
        let raw_step = self
            .cap_picker_decl
            .node("overlays.disc-library.capture-monitor-picker.crop")
            .and_then(|n| n.number("keyboard_move_step_px"))
            .unwrap_or(2)
            .max(2) as i32;
        let step = (raw_step + 1) & !1;
        let sel = self.cap_selection();
        let Ok(base) = crate::capture_select::resolve_selection(
            &sel,
            &self.cap_displays,
            &self.cap_windows,
            None,
            self.cap_dpi_framing,
        ) else {
            return;
        };
        let sw = (base.scope.width as i32) & !1;
        let sh = (base.scope.height as i32) & !1;
        if sw < 2 || sh < 2 {
            return;
        }
        let (mut x, mut y, mut w, mut h) =
            if let Ok((rx, ry, rw, rh)) = crate::capture_select::parse_region(self.cap_region_text.trim()) {
                (rx, ry, rw as i32, rh as i32)
            } else if let Some(crop) = self.cap_picker.crop {
                (crop.left, crop.top, crop.width() as i32, crop.height() as i32)
            } else {
                (0, 0, sw, sh)
            };
        w = (w & !1).clamp(2, sw);
        h = (h & !1).clamp(2, sh);
        x = (x & !1).clamp(0, (sw - w).max(0));
        y = (y & !1).clamp(0, (sh - h).max(0));
        if resize {
            match wp {
                37 => w = (w - step).max(2),
                39 => w = (w + step).min((sw - x).max(2)),
                38 => h = (h - step).max(2),
                40 => h = (h + step).min((sh - y).max(2)),
                _ => return,
            }
        } else {
            match wp {
                37 => x = (x - step).max(0),
                39 => x = (x + step).min((sw - w).max(0)),
                38 => y = (y - step).max(0),
                40 => y = (y + step).min((sh - h).max(0)),
                _ => return,
            }
        }
        let raw = crate::monitor_picker::Crop {
            left: x,
            top: y,
            right: x + w,
            bottom: y + h,
        };
        let layout = self.cap_picker_layout();
        let placed = match crate::monitor_picker::set_crop(&self.cap_picker, &layout, &raw) {
            Ok(next) => {
                self.cap_picker = next;
                next.crop.unwrap_or(raw)
            }
            Err(_) => {
                self.cap_picker.crop = Some(raw);
                raw
            }
        };
        let prev_text = self.cap_region_text.clone();
        self.cap_region_text = crate::capture_select::format_region(&placed);
        match self.try_apply_cap_selection() {
            Ok(()) => self.status = format!("Crop {}.", self.cap_region_text),
            Err(e) => {
                self.cap_region_text = prev_text;
                self.sync_cap_picker_state();
                self.status = e;
            }
        }
    }

    /// Keyboard operation for the Capture monitor picker: `Enter` applies the
    /// crop when editing the region field or focusing the crop overlay,
    /// `Escape` (on region/overlay) or `Ctrl+R` resets the crop, `Tab` /
    /// `Shift+Tab` walks every focusable control deterministically, `Enter` /
    /// `Space` activates focused buttons while preserving keyboard focus, and
    /// `Arrow` / `Shift+Arrow` moves or resizes the crop overlay on even pixels.
    pub(crate) fn handle_capture_key(&mut self, wp: usize, ctrl: bool, shift: bool) -> bool {
        if self.page != Page::Capture
            || self.pb_open
            || self.hk_open
            || self.midi_open
            || self.adv_open
        {
            return false;
        }
        let focused_action = self.hits.get(self.focus).map(|h| h.action.clone());
        let overlay_focused = focused_action.as_deref() == Some("cap_overlay_preview");
        let editing_region = self.cap_editing == "region";

        if wp == 13 && (editing_region || overlay_focused) {
            if let Err(e) = self.action("cap_crop_apply") {
                self.status = e;
            }
            if overlay_focused {
                if let Some(pos) = self
                    .hits
                    .iter()
                    .position(|h| h.action == "cap_overlay_preview")
                {
                    self.focus = pos;
                }
            } else {
                self.cap_editing = "region".into();
                if let Some(pos) = self.hits.iter().position(|h| h.action == "capedit:region") {
                    self.focus = pos;
                }
            }
            return true;
        }
        if (wp == 27 && (editing_region || overlay_focused)) || (wp == 82 && ctrl) {
            if let Err(e) = self.action("cap_region_clear") {
                self.status = e;
            }
            if let Some(ref wanted) = focused_action {
                if let Some(pos) = self.hits.iter().position(|h| &h.action == wanted) {
                    self.focus = pos;
                }
            }
            return true;
        }
        if overlay_focused && matches!(wp, 37..=40) {
            self.nudge_cap_overlay_crop(wp, shift);
            if let Some(pos) = self
                .hits
                .iter()
                .position(|h| h.action == "cap_overlay_preview")
            {
                self.focus = pos;
            }
            return true;
        }
        if wp == 9 && !self.hits.is_empty() {
            let len = self.hits.len();
            let next = if self.focus >= len {
                if shift { len - 1 } else { 0 }
            } else if shift {
                self.focus.checked_sub(1).unwrap_or(len - 1)
            } else {
                (self.focus + 1) % len
            };
            self.focus = next;
            if let Some(edit_field) = self.hits[next].action.strip_prefix("capedit:") {
                self.cap_editing = edit_field.to_owned();
            } else {
                self.cap_editing.clear();
            }
            return true;
        }
        if matches!(wp, 13 | 32) && self.cap_editing.is_empty() {
            if let Some(action_key) = focused_action {
                if let Err(e) = self.action(&action_key) {
                    self.status = e;
                }
                if self.page == Page::Capture {
                    if let Some(pos) = self.hits.iter().position(|h| h.action == action_key) {
                        self.focus = pos;
                    }
                    if let Some(edit_field) = action_key.strip_prefix("capedit:") {
                        self.cap_editing = edit_field.to_owned();
                    }
                }
                return true;
            }
        }
        false
    }
    /// Compute the scope-relative proposed region for a frame grabbed at
    /// `resolved.grab` inside `resolved.scope`, clamped through
    /// `monitor_picker::crop_overlay`.
    fn propose_crop_for_frame(
        &self,
        resolved: &crate::capture_select::ResolvedCapture,
        frame: &crate::capture_select::GrabbedFrame,
    ) -> R<(crate::monitor_picker::Crop, crate::monitor_picker::DecisionSource)> {
        use crate::monitor_picker as picker;
        let luma = frame.luma();
        let advisor = crate::capture_select::ContentAdvisor::new(&luma, frame.width as usize);
        let detect_state = picker::PickerState {
            crop: None,
            ..self.cap_picker
        };
        let verified =
            picker::apply_crop(&detect_state, &luma, frame.width, frame.height, Some(&advisor))?;
        let offset_x = resolved.grab.x - resolved.scope.x;
        let offset_y = resolved.grab.y - resolved.scope.y;
        let rel_crop = picker::Crop {
            left: offset_x + verified.bounds.left,
            top: offset_y + verified.bounds.top,
            right: offset_x + verified.bounds.right,
            bottom: offset_y + verified.bounds.bottom,
        };
        let layout = self.cap_picker_layout();
        let clamped = picker::crop_overlay(&layout, self.cap_picker.focus, &rel_crop)
            .unwrap_or(rel_crop);
        Ok((clamped, verified.source))
    }
    /// Measures the content region of the chosen source via
    /// `monitor_picker::apply_crop` and stores the scope-relative
    /// advisory proposal so "Use proposed" aligns accurately on multi-monitor
    /// virtual desktops.
    fn detect_cap_region(&mut self) {
        let selection = self.cap_selection();
        let region = if self.cap_region_text.trim().is_empty() {
            None
        } else {
            match crate::capture_select::parse_region(self.cap_region_text.trim()) {
                Ok(region) => Some(region),
                Err(e) => {
                    self.status = e;
                    return;
                }
            }
        };
        let resolved = match crate::capture_select::resolve_selection(
            &selection,
            &self.cap_displays,
            &self.cap_windows,
            region,
            self.cap_dpi_framing,
        ) {
            Ok(resolved) => resolved,
            Err(e) => {
                self.status = e;
                return;
            }
        };
        let frame = match crate::capture_select::grab_frame(&resolved.grab) {
            Ok(frame) => frame,
            Err(e) => {
                self.status = e;
                return;
            }
        };
        match self.propose_crop_for_frame(&resolved, &frame) {
            Ok((proposed, source)) => {
                self.cap_ai_text = crate::capture_select::format_region(&proposed);
                let src_label = match source {
                    crate::monitor_picker::DecisionSource::Deterministic => "deterministic",
                    crate::monitor_picker::DecisionSource::Refined => "refined",
                };
                self.status = format!(
                    "Advisory proposal {} · {} · the measured crop stands on its own",
                    self.cap_ai_text, src_label
                );
            }
            Err(e) => self.status = e,
        }
    }
    fn input(&mut self, s: &str) {
        if self.src_mgr_open {
            let field = match self.src_mgr_editing.as_str() {
                "name" => Some(&mut self.src_mgr_name),
                "target" => Some(&mut self.src_mgr_target),
                _ => None,
            };
            if let Some(field) = field {
                if self.all {
                    field.clear();
                    self.all = false;
                }
                for ch in s.chars() {
                    if ch == '\u{8}' {
                        field.pop();
                    } else if !ch.is_control() {
                        field.push(ch);
                    }
                }
            }
            return;
        }
        if self.radio_open {
            let field = match self.radio_editing.as_str() {
                "query" => Some(&mut self.radio_query),
                "genre" => Some(&mut self.radio_genre_filter),
                "custom_url" => Some(&mut self.radio_custom_url),
                "wish_artist" => Some(&mut self.radio_wish_artist),
                "wish_title" => Some(&mut self.radio_wish_title),
                "sched_url" => Some(&mut self.radio_sched_url),
                "sched_dur" => Some(&mut self.radio_sched_dur),
                "pod_url" => Some(&mut self.radio_pod_url),
                _ => None,
            };
            if let Some(field) = field {
                if self.all {
                    field.clear();
                    self.all = false;
                }
                for ch in s.chars() {
                    if ch == '\u{8}' {
                        field.pop();
                    } else if !ch.is_control() {
                        field.push(ch);
                    }
                }
            }
            return;
        }
        if self.is_cursor_mid_string() && !s.chars().any(|c| matches!(c, '\r' | '\n' | '\u{1b}')) {
            self.input_at_mid_cursor(s);
            return;
        }
        if self.pb_open {
            let field = match self.pb_editing.as_str() {
                "name" => Some(&mut self.pb_name),
                "title" => Some(&mut self.pb_title),
                "base_actions" => Some(&mut self.pb_base_actions_buf),
                "trig_name" => Some(&mut self.pb_trig_name),
                "when" => Some(&mut self.pb_when),
                "action" => Some(&mut self.pb_action),
                _ => None,
            };
            if let Some(field) = field {
                if self.all {
                    field.clear();
                    self.all = false;
                }
                for ch in s.chars() {
                    if ch == '\u{8}' {
                        field.pop();
                    } else if !ch.is_control() {
                        field.push(ch);
                    }
                }
            }
            return;
        }
        if self.hk_open {
            let field = match self.hk_editing.as_str() {
                "stroke" => Some(&mut self.hk_stroke),
                "target" => Some(&mut self.hk_target),
                "macro_name" => Some(&mut self.hk_macro_name),
                "delay" => Some(&mut self.hk_macro_delay),
                "rule_id" => Some(&mut self.hk_rule_id),
                "rule_scene" => Some(&mut self.hk_rule_scene),
                "rule_param" => Some(&mut self.hk_rule_param),
                "rule_priority" => Some(&mut self.hk_rule_priority),
                "rule_hold" => Some(&mut self.hk_rule_hold),
                "rule_release" => Some(&mut self.hk_rule_release),
                _ => None,
            };
            if let Some(field) = field {
                if self.all {
                    field.clear();
                    self.all = false;
                }
                for ch in s.chars() {
                    if ch == '\u{8}' {
                        field.pop();
                    } else if !ch.is_control() {
                        field.push(ch);
                    }
                }
            }
            return;
        }
        if self.midi_open {
            let field = match self.midi_editing.as_str() {
                "trigger" => Some(&mut self.midi_trigger_buf),
                "target" => Some(&mut self.midi_target_buf),
                "profile" => Some(&mut self.midi_profile_buf),
                "learn_timeout" => Some(&mut self.midi_learn_timeout_buf),
                "note_hold" => Some(&mut self.midi_note_hold_buf),
                _ => None,
            };
            if let Some(field) = field {
                if self.all {
                    field.clear();
                    self.all = false;
                }
                for ch in s.chars() {
                    if ch == '\u{8}' {
                        field.pop();
                    } else if !ch.is_control() {
                        field.push(ch);
                    }
                }
            }
            return;
        }
        if self.page == Page::Library && self.lib.formats_view && self.lib.field == "extensions" {
            if self.all {
                self.lib.extensions_draft.clear();
                self.all = false;
            }
            for ch in s.chars() {
                if ch == '\u{8}' {
                    self.lib.extensions_draft.pop();
                } else if !ch.is_control() {
                    self.lib.extensions_draft.push(ch);
                }
            }
            return;
        }
        if self.page == Page::Library && self.lib.convert_view && !self.lib.field.is_empty() {
            let target = match self.lib.field.as_str() {
                "convert-src" => Some(&mut self.lib.convert_src),
                "convert-out" => Some(&mut self.lib.convert_out),
                key if key.starts_with("profile-") => self.lib.profiles.fields.get_mut(key),
                _ => None,
            };
            if let Some(field) = target {
                if self.all {
                    field.clear();
                    self.all = false;
                }
                for ch in s.chars() {
                    if ch == '\u{8}' {
                        field.pop();
                    } else if !ch.is_control() && field.len() < 1024 {
                        field.push(ch);
                    }
                }
                if self.lib.field == "convert-src" {
                    self.sync_convert_output();
                }
            }
            return;
        }
        if self.page == Page::Library && self.lib.stream_view && !self.lib.field.is_empty() {
            let edited_timeout = self.lib.field == "radio-timeout";
            let target = match self.lib.field.as_str() {
                "radio-source" => Some(&mut self.lib.radio.source),
                "radio-query" => Some(&mut self.lib.radio.query),
                "radio-delay" => Some(&mut self.lib.radio.delay),
                "radio-duration" => Some(&mut self.lib.radio.duration),
                "radio-repeat" => Some(&mut self.lib.radio.repeat),
                "radio-timeout" => Some(&mut self.lib.radio.timeout_ms),
                "radio-folder" => Some(&mut self.lib.radio.folder),
                "stream-url" => Some(&mut self.lib.stream_url),
                "stream-title" => Some(&mut self.lib.stream_title),
                "stream-out" => Some(&mut self.lib.stream_out),
                _ => None,
            };
            if let Some(buf) = target {
                if self.all {
                    buf.clear();
                    self.all = false;
                }
                match s {
                    "\u{8}" => {
                        buf.pop();
                    }
                    "\r" => {
                        self.lib.field.clear();
                    }
                    _ => {
                        buf.push_str(s);
                    }
                }
                if edited_timeout {
                    self.lib.radio.timeout_edited = true;
                }
            }
            return;
        }
        if self.page == Page::Library
            && (self.lib.library_view || self.lib.resync_view)
            && !self.lib.field.is_empty()
        {
            self.batch_text(s);
            return;
        }
        if self.page == Page::Operations {
            if self.operation.kind == "ab_compare"
                && (self.operation.editing == "source" || self.operation.dynamic_editing == "second") {
                self.operation.ab_pair = None;
                crate::comparison::clear_preview();
            }
            self.operation.input(s);
            return
        }
        if self.page == Page::Restore {self.restore_input(s);return}
        if self.page==Page::Batch{return self.batch_text(s)}
        if self.page == Page::Settings {
            if let Some((active_key, draft)) = self.settings_editing.as_mut() {
                let is_search = active_key == "@search";
                for ch in s.chars() {
                    if self.all && (ch == '\u{8}' || !ch.is_control()) {
                        draft.clear();
                        self.all = false;
                    }
                    if ch == '\u{8}' {
                        draft.pop();
                    } else if ch == '\r' || ch == '\n' {
                        if let Err(error) = self.commit_studio_json_edit() {
                            self.status = error;
                        }
                        return;
                    } else if !ch.is_control() {
                        draft.push(ch);
                    }
                }
                if is_search {
                    self.settings_search = draft.clone();
                    self.settings_page = 0;
                }
                return;
            }
            if let Some((_, draft)) = self.accelerator_editing.as_mut() {
                for ch in s.chars() {
                    if self.all && (ch == '\u{8}' || !ch.is_control()) {
                        draft.clear();
                        self.all = false;
                    }
                    if ch == '\u{8}' { draft.pop(); }
                    else if ch == '\r' || ch == '\n' {
                        if let Err(error) = self.commit_accelerator_edit() { self.status = error; }
                        return;
                    }
                    else if !ch.is_control() { draft.push(ch); }
                }
            }
            return;
        }
        if self.page == Page::Capture && self.cap_editing == "pad_clip_window" {
            for ch in s.chars() {
                if ch == '\u{8}' {
                    self.pad_clip_window_buf.pop();
                    continue;
                }
                if ch.is_control() {
                    continue;
                }
                if ch.is_ascii_digit() {
                    self.pad_clip_window_buf.push(ch);
                    if let Some(secs) = self
                        .pad_clip_window_buf
                        .parse::<u32>()
                        .ok()
                        .filter(|&v| v > 0)
                    {
                        match self.stream_deck.set_clip_window(secs) {
                            Ok(()) => self.persist_capture_studio_widgets(),
                            Err(e) => self.status = format!("Macro pad error: {e}"),
                        }
                    }
                }
            }
            return;
        }
        // The audio mastering panel's two text controls: the soundtrack path
        // and the target loudness. Both carry typed text; the target parses
        // when its Set button runs.
        if self.page == Page::Capture
            && matches!(self.cap_editing.as_str(), "am_source" | "am_target")
        {
            for ch in s.chars() {
                if ch == '\u{8}' {
                    if self.cap_editing == "am_source" {
                        self.am_source_buf.pop();
                    } else {
                        self.am_target_buf.pop();
                    }
                } else if !ch.is_control() {
                    if self.cap_editing == "am_source" {
                        self.am_source_buf.push(ch);
                    } else {
                        self.am_target_buf.push(ch);
                    }
                }
            }
            return;
        }
        if self.page == Page::Capture && self.cap_editing == "cs_slideshow_goto" {
            for ch in s.chars() {
                if ch == '\u{8}' {
                    self.cs_slideshow_goto_buf.pop();
                    continue;
                }
                if ch == '\r' || ch == '\n' {
                    let _ = self.action("cs_slideshow_goto");
                    continue;
                }
                if ch.is_ascii_digit() && self.cs_slideshow_goto_buf.len() < 8 {
                    self.cs_slideshow_goto_buf.push(ch);
                }
            }
            return;
        }
        if self.page == Page::Capture && !self.has_active_capture() {
            if self.cap_editing == "cs_slideshow_deck" {
                for ch in s.chars() {
                    if ch == '\u{8}' {
                        self.cs_slideshow_deck_buf.pop();
                        continue;
                    }
                    if ch == '\r' || ch == '\n' {
                        let _ = self.action("cs_slideshow_apply");
                        continue;
                    }
                    if ch.is_control() {
                        continue;
                    }
                    self.cs_slideshow_deck_buf.push(ch);
                }
                return;
            }
            if self.cap_editing == "cs_web_page_url" {
                for ch in s.chars() {
                    if ch == '\u{8}' {
                        self.cs_web_page_url_buf.pop();
                        continue;
                    }
                    if ch == '\r' || ch == '\n' {
                        let _ = self.action("cs_web_page_apply");
                        continue;
                    }
                    if ch.is_control() {
                        continue;
                    }
                    self.cs_web_page_url_buf.push(ch);
                }
                return;
            }
            // The Capture Studio's two text controls carry digits with no artificial
            // digit cap and write each parsed value straight through to the widget
            // state, the live capture engine settings, and the persisted store.
            if self.cap_editing == "cs_frame_rate" || self.cap_editing == "cs_bitrate" {
                let is_rate = self.cap_editing == "cs_frame_rate";
                for ch in s.chars() {
                    if ch == '\u{8}' {
                        if is_rate {
                            self.cs_frame_rate_buf.pop();
                        } else {
                            self.cs_bitrate_buf.pop();
                        }
                        continue;
                    }
                    if ch.is_control() {
                        continue;
                    }
                    if is_rate {
                        if ch.is_ascii_digit() {
                            self.cs_frame_rate_buf.push(ch);
                            let rate = self
                                .cs_frame_rate_buf
                                .parse::<u32>()
                                .ok()
                                .filter(|&r| r > 0);
                            if let Some(rate) = rate {
                                match self.capture_studio.set_frame_rate(rate) {
                                    Ok(()) => {
                                        self.edit.extra.capture_fps = rate.to_string();
                                        let _ = self
                                            .mcp
                                            .studio_apply_widget_settings(&self.capture_studio);
                                        self.persist_capture_studio_widgets();
                                    }
                                    Err(e) => self.status = format!("Capture error: {e}"),
                                }
                            }
                        }
                    } else if ch.is_ascii_digit() {
                        self.cs_bitrate_buf.push(ch);
                        let kbps = self
                            .cs_bitrate_buf
                            .parse::<u64>()
                            .ok()
                            .filter(|&k| k > 0);
                        if let Some(kbps) = kbps {
                            match self.capture_studio.set_bitrate_kbps(kbps) {
                                Ok(()) => {
                                    self.edit.extra.capture_video_bitrate_kbps = kbps.to_string();
                                    let _ = self
                                        .mcp
                                        .studio_apply_widget_settings(&self.capture_studio);
                                    self.persist_capture_studio_widgets();
                                }
                                Err(e) => self.status = format!("Capture error: {e}"),
                            }
                        }
                    }
                }
                return;
            }
            if self.cap_editing == "region" {
                for ch in s.chars() {
                    if self.all && (ch == '\u{8}' || !ch.is_control()) {
                        self.cap_region_text.clear();
                        self.all = false;
                    }
                    if ch == '\r' || ch == '\n' {
                        if let Err(e) = self.action("cap_crop_apply") {
                            self.status = e;
                        }
                        self.cap_editing = "region".into();
                        return;
                    } else if ch == '\u{1b}' {
                        if let Err(e) = self.action("cap_region_clear") {
                            self.status = e;
                        }
                        return;
                    } else if ch == '\u{8}' {
                        self.cap_region_text.pop();
                    } else if !ch.is_control() {
                        self.cap_region_text.push(ch);
                    }
                }
                return;
            }
            // Keyboard input routes to the capture title, or to the Advanced capture
            // setting whose field was clicked last (cap_editing).
            let field = match self.cap_editing.as_str() {
                "scene" => &mut self.edit.extra.capture_scene,
                "layers" => &mut self.edit.extra.capture_layers,
                "stream" => &mut self.edit.extra.capture_stream,
                "card" => &mut self.edit.extra.capture_card,
                "bitrate" => &mut self.edit.extra.capture_video_bitrate_kbps,
                "fps" => &mut self.edit.extra.capture_fps,
                "audio_tracks" => &mut self.edit.extra.capture_audio_tracks,
                _ => &mut self.cap_title,
            };
            for ch in s.chars() {
                if self.all && (ch == '\u{8}' || !ch.is_control()) {
                    field.clear();
                    self.all = false;
                }
                if ch == '\u{8}' {
                    field.pop();
                } else if !ch.is_control() {
                    field.push(ch);
                }
            }
            return;
        }
        if self.page != Page::Details
            || !self
                .index()
                .is_some_and(|i| !self.jobs[i].active() && self.jobs[i].phase != "Saved")
        {
            return;
        }
        if self.all {
            self.title.clear();
            self.all = false
        }
        for ch in s.chars() {
            if ch == '\u{8}' {
                self.title.pop();
            } else if !ch.is_control() && self.title.len() < 156 {
                self.title.push(ch)
            }
        }
    }
    fn apply(&mut self) -> R<()> {
        self.commit_accelerator_edit()?;
        self.commit_studio_json_edit()?;
        if self.locked("apply") || self.mcp.busy() {
            return Err("Settings unlock when all jobs finish or stop.".into());
        }
        if self.page == Page::Capture {
            self.try_apply_cap_selection()?;
        }
        let accelerator_only_without_folder = if self.page == Page::Settings && self.edit.dest.is_empty() {
            let mut permitted = self.cfg.clone();
            permitted.extra.accelerator = self.edit.extra.accelerator.clone();
            permitted.extra.accelerator_tile = self.edit.extra.accelerator_tile;
            permitted.extra.accelerator_halo = self.edit.extra.accelerator_halo;
            permitted.extra.accelerator_budget_ms = self.edit.extra.accelerator_budget_ms;
            permitted.extra.denoise_grain_mode = self.edit.extra.denoise_grain_mode.clone();
            permitted.extra.upscale_mode = self.edit.extra.upscale_mode.clone();
            permitted.extra.invalid_policy_rows = self.edit.extra.invalid_policy_rows.clone();
            self.edit == permitted
        } else {
            false
        };
        if !accelerator_only_without_folder && (!self.edit.dest.is_empty() || self.page != Page::Connections) {
            self.edit.validate()?;
        }
        if self.page == Page::Connections {
            self.serve_controls.validate()?;
            self.serve_controls.store(&mut self.edit);
        }
        let accelerator = &self.edit.extra;
        if let Some((key, value)) = accelerator.invalid_policy_rows.first() {
            return Err(format!("Invalid saved {key} value {value:?}. Enter a replacement in Settings."));
        }
        if !(matches!(accelerator.accelerator.as_str(), "auto" | "npu" | "gpu" | "cpu" | "dsp")
            || accelerator.accelerator == self.cfg.extra.accelerator
            || crate::accelerator::cached_devices().iter().any(|device| device["id"] == accelerator.accelerator && device["available"] == true))
            || accelerator.accelerator_tile == 0
            || !accelerator.accelerator_budget_ms.is_finite()
            || accelerator.accelerator_budget_ms <= 0.0 {
            return Err("Choose a valid accelerator and frame budget.".into());
        }
        fs::create_dir_all(home()).msg()?;
        save(&home().join("settings"), &self.edit.data())?;
        let _ = self.studio_settings.set_user(
            "enc.target_height",
            crate::settings_registry::SettingValue::Int(i128::from(self.edit.height)),
        );
        let _ = self.studio_settings.set_user(
            "daemon.mcp",
            crate::settings_registry::SettingValue::Bool(self.edit.mcp),
        );
        let _ = self.studio_settings.set_user(
            "daemon.acp",
            crate::settings_registry::SettingValue::Bool(self.edit.extra.serve_acp),
        );
        let _ = self.studio_settings.set_user(
            "daemon.a2a",
            crate::settings_registry::SettingValue::Bool(self.edit.extra.serve_a2a),
        );
        let _ = self.studio_settings.set_user(
            "daemon.share",
            crate::settings_registry::SettingValue::Bool(self.edit.share),
        );
        let _ = self.studio_settings.set_user(
            "daemon.advertise",
            crate::settings_registry::SettingValue::Bool(self.edit.advertise),
        );
        let effective_port = crate::overrides::resolve_serve_port(&self.edit.extra)
            .value
            .unwrap_or(crate::serve_controls::SERVE_PORT);
        let _ = self.studio_settings.set_user(
            "daemon.serve_port",
            crate::settings_registry::SettingValue::Int(i128::from(effective_port)),
        );
        crate::engine_cli::save_runtime_settings(&self.studio_settings)?;
        crate::accelerator::configure_from_settings(
            &accelerator.accelerator,
            accelerator.accelerator_tile,
            accelerator.accelerator_halo,
            accelerator.accelerator_budget_ms,
        )?;
        self.sync_unified_picture_settings();
        self.refresh_settings_validation();
        self.cfg = self.edit.clone();
        self.connect();
        self.page = Page::Main;
        let any_endpoint = self.cfg.mcp
            || self.cfg.extra.serve_acp
            || self.cfg.extra.serve_a2a
            || self.serve_controls.enabled.iter().any(|on| *on);
        if any_endpoint && !self.network.starts_with("http") {
            self.status = self.network.clone();
            return Ok(());
        }
        self.status = if self.cfg.auto {
            "Settings saved. Auto-start is on."
        } else {
            "Settings saved. Choose Read disc or Add video."
        }
        .into();
        Ok(())
    }
    fn open(&self, p: PathBuf) -> R<()> {
        if !p.is_dir() {
            return Err("Choose a connected movie folder first".into());
        }
        #[cfg(target_os = "linux")]
        {
            let canon = p.canonicalize().msg()?;
            return disc_os_ffi::wayland_pipewire::open_directory_portal(&canon)
                .or_else(|_| disc_os_ffi::fs::shell_open_folder(self.win, &canon));
        }
        #[cfg(windows)]
        disc_os_ffi::fs::shell_open_folder(self.win, &p)
    }
    /// Reload the moved-media ledger into the App state for display. A ledger
    /// that cannot be read shows as empty; the scan reports the real error.
    fn reload_moved_media(&mut self) {
        self.moved_media = match crate::moved_media::RecoveryStore::open(
            &crate::moved_media::RecoveryStore::default_path(),
        ) {
            Ok(store) => store.affected().into_iter().cloned().collect(),
            Err(_) => Vec::new(),
        };
    }
    /// Pick up a finished background scan and keep the ledger fresh while the
    /// recovery panel is open.
    fn moved_media_poll(&mut self) {
        let done = {
            let mut guard = self
                .moved_media_result
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            guard.take()
        };
        if let Some(outcome) = done {
            self.moved_media_message = match outcome {
                Ok(report) => format!(
                    "Recovery scan finished. {} item(s) checked, {} missing, {} relinked, {} skipped.",
                    report["scanned"].as_u64().unwrap_or(0),
                    report["missing"].as_u64().unwrap_or(0),
                    report["linked"].as_u64().unwrap_or(0),
                    report["skipped"].as_u64().unwrap_or(0)
                ),
                Err(error) => format!("Recovery scan failed: {error}"),
            };
            self.reload_moved_media();
        } else if self.moved_media_open {
            self.reload_moved_media();
        }
    }
    /// Run a recovery scan on a background thread so the UI stays responsive.
    /// A scan never blocks the poll loop and one bad item never stops it.
    fn moved_media_start_scan(&mut self) {
        if self
            .moved_media_busy
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }
        self.moved_media_message = "Scanning library folders for moved media…".into();
        let busy = self.moved_media_busy.clone();
        let result = self.moved_media_result.clone();
        let cfg = self.cfg.clone();
        thread::spawn(move || {
            struct BusyGuard(Arc<AtomicBool>);
            impl Drop for BusyGuard {
                fn drop(&mut self) {
                    self.0.store(false, Ordering::Release);
                }
            }
            let _guard = BusyGuard(busy);
            let outcome = crate::moved_media::dispatch(
                &cfg,
                "moved_media_scan",
                &serde_json::json!({}),
            );
            if let Ok(mut guard) = result.lock() {
                *guard = Some(outcome);
            }
        });
    }
    /// Whether the moved-media record `id` tracks a folder (such as a repair
    /// donor folder) rather than a single file.
    fn moved_media_relink_folder(&self, id: &str) -> bool {
        if let Some(record) = self.moved_media.iter().find(|r| r.id == id) {
            return record.expects_folder();
        }
        if let Ok(store) = crate::moved_media::RecoveryStore::open(
            &crate::moved_media::RecoveryStore::default_path(),
        ) {
            if let Some(record) = store.record(id) {
                return record.expects_folder();
            }
        }
        id.ends_with(crate::moved_media::DONOR_SUFFIX)
    }
    /// Run one moved-media action through the engine and report the outcome.
    /// The ledger is reloaded so the panel always shows the stored truth.
    fn moved_media_run(&mut self, key: &str, args: serde_json::Value) -> R<()> {
        let outcome = crate::moved_media::dispatch(&self.cfg, key, &args);
        self.moved_media_message = match &outcome {
            Ok(record) => format!(
                "{} is now {}.",
                record["title"].as_str().unwrap_or("The item"),
                record["state"].as_str().unwrap_or("updated")
            ),
            Err(error) => error.clone(),
        };
        if outcome.is_ok() {
            if let Some(id) = args.get("id").and_then(serde_json::Value::as_str) {
                if let Some(rest) = id.strip_prefix("movie:") {
                    let job_id = rest
                        .strip_suffix(crate::moved_media::DONOR_SUFFIX)
                        .unwrap_or(rest);
                    if let Ok(reloaded) = crate::queue::load_job(job_id) {
                        if let Some(existing) =
                            self.jobs.iter_mut().find(|j| j.id == job_id && !j.active())
                        {
                            existing.source = reloaded.source;
                            existing.ready = reloaded.ready;
                            existing.donor = reloaded.donor;
                            existing.phase = reloaded.phase;
                        }
                    }
                }
            }
        }
        self.reload_moved_media();
        outcome.map(|_| ())
    }
    /// Dispatch one moved-media control from the recovery panel.
    fn moved_media_action(&mut self, rest: &str) -> R<()> {
        match rest {
            "open" => {
                self.reload_moved_media();
                self.moved_media_scroll = 0;
                self.moved_media_open = true;
                Ok(())
            }
            "close" => {
                self.moved_media_open = false;
                Ok(())
            }
            "scan" => {
                self.moved_media_start_scan();
                Ok(())
            }
            "scroll_prev" => {
                self.moved_media_scroll = self.moved_media_scroll.saturating_sub(1);
                Ok(())
            }
            "scroll_next" => {
                self.moved_media_scroll = self.moved_media_scroll.saturating_add(1);
                Ok(())
            }
            other => {
                if other.starts_with("relink:")
                    || other.starts_with("retry:")
                    || other.starts_with("skip:")
                    || other.starts_with("remove:")
                {
                    if self.moved_media_busy.load(Ordering::Acquire) {
                        let msg = "Wait for the recovery scan to finish before updating items.";
                        self.moved_media_message = msg.into();
                        return Err(msg.into());
                    }
                }
                if let Some(id) = other.strip_prefix("relink:") {
                    let folder = self.moved_media_relink_folder(id);
                    let title = if folder {
                        "Choose the replacement repair donor folder"
                    } else {
                        "Choose the replacement source"
                    };
                    let picked = pick(self.win, folder, title);
                    return match picked {
                        Some(path) => self.moved_media_run(
                            "moved_media_relink",
                            serde_json::json!({
                                "id": id,
                                "path": path.display().to_string(),
                                "force": true
                            }),
                        ),
                        None => Ok(()),
                    };
                }
                if let Some(id) = other.strip_prefix("retry:") {
                    return self
                        .moved_media_run("moved_media_retry", serde_json::json!({"id": id}));
                }
                if let Some(id) = other.strip_prefix("skip:") {
                    return self
                        .moved_media_run("moved_media_skip", serde_json::json!({"id": id}));
                }
                if let Some(id) = other.strip_prefix("remove:") {
                    return self.moved_media_run(
                        "moved_media_remove",
                        serde_json::json!({"id": id, "delete_file": false}),
                    );
                }
                Err(format!("Unknown moved-media control {other:?}"))
            }
        }
    }
    /// The moved-media recovery panel: an overlay listing every affected item
    /// with its relink, retry, skip and remove controls. The scan runs on a
    /// background thread; the ledger reload keeps the list honest.
    fn draw_moved_media_panel(&mut self, c: &mut Canvas, w: i32, h: i32) {
        self.hits.clear();
        for p in c.data() {
            *p = mix(*p, 0x050a12, 0.72);
        }
        let sw = (w - 48).clamp(360, 920);
        let sh = (h - 48).clamp(320, 660);
        let l = (w - sw) / 2;
        let t = (h - sh) / 2;
        let x = l + 24;
        let span = sw - 48;
        let right = x + span;
        let bottom = t + sh;
        c.panel(l, t, sw, sh, 18, PANEL, 0x3c536a);
        c.txt(x, t + 18, span - 220, "Moved media recovery", 22, true, WHITE);
        self.btn(c, right - 92, t + 16, 92, 32, "mm:close", "Close", 0);
        let busy = self.moved_media_busy.load(Ordering::Acquire);
        self.btn(
            c,
            right - 200,
            t + 16,
            100,
            32,
            if busy { "" } else { "mm:scan" },
            if busy { "Scanning…" } else { "Scan now" },
            if busy { 3 } else { 1 },
        );
        c.txt(
            x,
            t + 56,
            span,
            "Queued items whose saved source moved, was renamed, or was deleted. Relink a moved copy, retry the search, skip the item, or remove it from the queue.",
            13,
            false,
            SOFT,
        );
        if !self.moved_media_message.is_empty() {
            c.txt(x, t + 86, span, &self.moved_media_message, 13, true, CYAN);
        }
        let list_top = t + 116;
        let list_bottom = bottom - 22;
        let row_h = 62;
        let visible = ((list_bottom - list_top) / row_h).max(1) as usize;
        let count = self.moved_media.len();
        c.txt(x, list_top - 30, 260, &format!("Affected items ({count})"), 14, true, CYAN);
        if count > visible {
            self.btn(
                c,
                right - 64,
                list_top - 32,
                28,
                26,
                if self.moved_media_scroll > 0 {
                    "mm:scroll_prev"
                } else {
                    ""
                },
                "<",
                0,
            );
            self.btn(
                c,
                right - 32,
                list_top - 32,
                28,
                26,
                if self.moved_media_scroll + visible < count {
                    "mm:scroll_next"
                } else {
                    ""
                },
                ">",
                0,
            );
        }
        if self.moved_media.is_empty() {
            c.txt(
                x,
                list_top + 8,
                span,
                "No moved media needs recovery. Press Scan now to check the queue against the library folders.",
                14,
                false,
                MUTED,
            );
            return;
        }
        let text_w = (span - 250).max(120);
        let rows: Vec<crate::moved_media::RecoveryRecord> = self
            .moved_media
            .iter()
            .skip(self.moved_media_scroll)
            .take(visible)
            .cloned()
            .collect();
        for (slot, record) in rows.into_iter().enumerate() {
            let y = list_top + slot as i32 * row_h;
            let (state_label, state_color) = match record.state {
                crate::moved_media::RecoveryState::Missing => ("Missing", RED),
                crate::moved_media::RecoveryState::Skipped => ("Skipped", AMBER),
                crate::moved_media::RecoveryState::Linked => ("Relinked", GREEN),
                _ => ("Tracked", SOFT),
            };
            c.panel(x - 8, y, span + 16, row_h - 6, 6, FIELD, LINE);
            c.dot(x + 8, y + (row_h - 6) / 2, 5, state_color);
            c.txt(x + 24, y + 6, text_w, &record.title, 15, true, WHITE);
            let mut detail = format!("{state_label} · {}", record.source.display());
            if !record.matches.is_empty() {
                detail.push_str(&format!(" · {} candidate copy(ies)", record.matches.len()));
            }
            c.txt(x + 24, y + 28, text_w, &detail, 12, false, state_color);
            let bx = right - 168;
            let relink_action = if busy {
                String::new()
            } else {
                format!("mm:relink:{}", record.id)
            };
            let retry_action = if busy {
                String::new()
            } else {
                format!("mm:retry:{}", record.id)
            };
            let skip_action = if busy {
                String::new()
            } else {
                format!("mm:skip:{}", record.id)
            };
            let remove_action = if busy {
                String::new()
            } else {
                format!("mm:remove:{}", record.id)
            };
            self.btn(
                c,
                bx,
                y + 8,
                80,
                22,
                &relink_action,
                "Relink",
                if busy { 3 } else { 2 },
            );
            self.btn(
                c,
                bx + 84,
                y + 8,
                64,
                22,
                &retry_action,
                "Retry",
                if busy { 3 } else { 0 },
            );
            self.btn(
                c,
                bx,
                y + 32,
                80,
                22,
                &skip_action,
                "Skip",
                if busy { 3 } else { 0 },
            );
            self.btn(
                c,
                bx + 84,
                y + 32,
                64,
                22,
                &remove_action,
                "Remove",
                if busy { 3 } else { 4 },
            );
        }
    }
    fn action(&mut self, key: &str) -> R<()> {
        if key == "reset" {
            self.accelerator_editing = None;
            self.settings_editing = None;
        }
        if key == "operations_page" || key.starts_with("op:") {return self.operation_action(key)}
        if self.page == Page::Operations && self.operation.ab_open {
            self.operation.ab_open = false;
            self.operation.ab_pair = None;
            self.operation.ab_view = None;
            crate::comparison::clear_preview();
        }
        if key == "restore_page" || key.starts_with("restore:") {return self.restore_action(key)}
        if let Some(res) = self.handle_advanced_action(key) {
            return res;
        }
        self.focus = usize::MAX;
        if self.locked(key) {
            return Err("Settings unlock when all jobs finish or stop.".into());
        }
        if let Some(action) = key.strip_prefix("guided:") {
            return self.guided_action(action);
        }
        if let Some(res) = self.handle_settings_studio_json_action(key) {
            return res;
        }
        if let Some(res) = self.handle_pro_studio_action(key) {
            return res;
        }
        if let Some(action)=key.strip_prefix("lib:"){
            if let Err(e)=self.library_action(action){self.lib.note=e.clone();return Err(e)}
            return Ok(())
        }
        if let Some(action) = key.strip_prefix("pb:") {
            return self.playbook_action(action);
        }
        if let Some(action) = key.strip_prefix("hk:") {
            return self.hotkey_action(action);
        }
        if let Some(action) = key.strip_prefix("srcmgr:") {
            return self.source_manager_action(action);
        }
        if let Some(action) = key.strip_prefix("radio:") {
            return self.radio_podcast_action(action);
        }
        if let Some(action) = key.strip_prefix("midi:") {
            return self.midi_action(action);
        }
        if let Some(action) = key.strip_prefix("pl:") {
            return self.playlist_action(action);
        }
        if let Some(action) = key.strip_prefix("mm:") {
            return self.moved_media_action(action);
        }
        let ii = self.index().unwrap_or(0);
        match key {
            "dvd_menu"|"job_menu"=>self.open_dvd_menu(key=="job_menu")?,
            "quality"=>self.page=Page::Quality,
            "quality_reset"=>self.edit.quality=Default::default(),
            "quality_done"=>{self.page=Page::Main;self.status="Press Apply to save the quality settings.".into()},
            "rate0"|"rate1"|"rate2"=>self.edit.quality.rate_id=key[4..].parse().unwrap(),
            "texture0"|"texture1"|"texture2"=>self.edit.quality.texture_id=key[7..].parse().unwrap(),
            "setup" if self.edit.dest.is_empty() => {
                self.action("dest")?;
                if !self.edit.dest.is_empty() {
                    self.apply()?
                }
            }
            "setup" | "apply" => {
                self.apply()?;
                sync_folder_saved(&mut self.jobs, std::path::Path::new(&self.cfg.dest));
                self.mcp.update(&self.jobs);
            }
            "watch" | "ai" | "dest" => {
                if let Some(p) = pick(
                    self.win,
                    true,
                    match key {
                        "watch" => "Select a recording intake folder",
                        "ai" => "Select an AI exchange folder",
                        _ => "Where should new MP4 movies be saved?",
                    },
                ) {
                    let s = p.to_string_lossy().to_string();
                    match key {
                        "watch" => self.edit.watch = s,
                        "ai" => {self.edit.ai = s;self.edit.remote=true;self.edit.detail=false;self.edit.queen=false;},
                        _ => self.edit.dest = s,
                    }
                    self.status = "Press Apply to save these settings.".into()
                }
            }
            "auto" => self.edit.auto = !self.edit.auto,
            "eject" => self.edit.eject = !self.edit.eject,
            "hw" => self.edit.hw = !self.edit.hw,
            "mcp" => {
                self.serve_controls.toggle(crate::serve_controls::Endpoint::Mcp);
                if !self.serve_controls.enabled.iter().any(|on| *on) {
                    self.serve_controls.set_binding(crate::serve_controls::Binding::Loopback);
                    let _ = self.serve_controls.set_discovery(false);
                }
                self.serve_controls.store(&mut self.edit);
            }
            "acp" => {
                self.serve_controls.toggle(crate::serve_controls::Endpoint::Acp);
                if !self.serve_controls.enabled.iter().any(|on| *on) {
                    self.serve_controls.set_binding(crate::serve_controls::Binding::Loopback);
                    let _ = self.serve_controls.set_discovery(false);
                }
                self.serve_controls.store(&mut self.edit);
            }
            "a2a" => {
                self.serve_controls.toggle(crate::serve_controls::Endpoint::A2a);
                if !self.serve_controls.enabled.iter().any(|on| *on) {
                    self.serve_controls.set_binding(crate::serve_controls::Binding::Loopback);
                    let _ = self.serve_controls.set_discovery(false);
                }
                self.serve_controls.store(&mut self.edit);
            }
            "share" => {
                self.edit.share = !self.edit.share;
                if self.edit.share {
                    if !(self.edit.mcp || self.edit.extra.serve_acp || self.edit.extra.serve_a2a) {
                        self.edit.mcp = true;
                    }
                    self.serve_controls.set_binding(crate::serve_controls::Binding::detect());
                } else {
                    self.edit.advertise = false;
                    self.serve_controls.set_binding(crate::serve_controls::Binding::Loopback);
                    let _ = self.serve_controls.set_discovery(false);
                }
                self.serve_controls.enabled = [
                    self.edit.mcp,
                    self.edit.extra.serve_acp,
                    self.edit.extra.serve_a2a,
                ];
                self.serve_controls.store(&mut self.edit);
            }
            "announce" => {
                let next = !self.serve_controls.discovery.advertise;
                if next && self.serve_controls.binding.listen_address().is_none() {
                    if let Some(ip) = crate::serve_controls::Binding::overlay() {
                        self.serve_controls.set_binding(crate::serve_controls::Binding::Overlay(ip));
                    }
                }
                if let Err(err) = self.serve_controls.set_discovery(next) {
                    return Err(err);
                }
                if next && !self.serve_controls.enabled.iter().any(|on| *on) {
                    self.serve_controls.enabled[crate::serve_controls::Endpoint::Mcp as usize] = true;
                }
                self.serve_controls.store(&mut self.edit);
            }
            "serve:port_down" => {
                self.serve_controls.step_port(-1)?;
                self.serve_controls.store(&mut self.edit);
            }
            "serve:port_up" => {
                self.serve_controls.step_port(1)?;
                self.serve_controls.store(&mut self.edit);
            }
            "serve:scan" => {
                let tx = self.notice_tx.clone();
                let mut controls = self.serve_controls.clone();
                self.peer_status = "Scanning local network for serving peers…".into();
                thread::spawn(move || {
                    let result = match controls.scan() {
                        Ok(peers) if peers.is_empty() => {
                            ("No serving peers found on this network.".to_owned(), None)
                        }
                        Ok(peers) => (
                            peers
                                .iter()
                                .map(crate::serve_controls::Peer::url)
                                .collect::<Vec<_>>()
                                .join("   "),
                            None,
                        ),
                        Err(err) => (err, None),
                    };
                    let _ = tx.send(result);
                });
            }
            _ if key.starts_with("serve:binding:") => {
                let index = key["serve:binding:".len()..]
                    .parse::<usize>()
                    .map_err(|_| "Invalid binding selection")?;
                let options = self.serve_controls.binding_options();
                let choice = *options.get(index).ok_or("Binding option is unavailable")?;
                if !choice.bindable() {
                    return Err(
                        "Local network address is discovery-only; bind This machine or Private network."
                            .into(),
                    );
                }
                self.serve_controls.set_binding(choice);
                if choice.listen_address().is_none() {
                    let _ = self.serve_controls.set_discovery(false);
                }
                self.serve_controls.store(&mut self.edit);
            }
 "usepeer"=>{self.edit.ai="@paired".into();self.edit.remote=true;self.edit.detail=false;self.edit.queen=false;if self.edit.height==0{self.edit.height=1080}},
 "loadpeer"=>if let Some(p)=pick(self.win,false,"Choose a private Disc Library .peer file"){
 let cl=crate::net::Client::load(&p)?;fs::create_dir_all(home()).msg()?;
 save(&home().join("worker.peer"),&format!("{}\n{}",cl.addr,cl.key))?;
 self.peer_devices = vec![("cpu".into(), "CPU".into())];
 self.peer_status=format!("Paired with {}. Checking devices.",cl.addr);
 self.action("usepeer")?;
 self.action("testpeer")?
 },
 "testpeer"|"browse"=>{
 let tx=self.notice_tx.clone();let test=key=="testpeer";self.peer_status="Checking services…".into();
 thread::spawn(move|| {
     let result = if test {
         crate::net::Client::load(&home().join("worker.peer")).and_then(|peer| peer.negotiate().map(|info| {
             let mut devices = vec![("cpu".to_owned(), "CPU".to_owned())];
             if let Some(entries) = info["devices"].as_array() {
                 for entry in entries {
                     if entry["available"] == true {
                         if let Some(id) = entry["id"].as_str() {
                             if !devices.iter().any(|(known, _)| known == id) {
                                 devices.push((id.to_owned(), entry["name"].as_str().unwrap_or(id).to_owned()));
                             }
                         }
                     }
                 }
             } else if let Some(entries) = info["optional_devices"].as_array() {
                 for id in entries.iter().filter_map(|item| item.as_str()) {
                     if !devices.iter().any(|(known, _)| known == id) { devices.push((id.to_owned(), id.to_owned())); }
                 }
             }
             (format!("{}   •   {}", peer.addr, info["engines"]), Some(devices))
         }))
     } else {
         crate::net::discover().map(|info| (if info["peers"].as_array().is_some_and(|entries| entries.is_empty()) {
             "No local broadcasts found. Pair directly across Tailscale.".into()
         } else {
             info["peers"].as_array().unwrap().iter().filter_map(|entry| entry["url"].as_str()).collect::<Vec<_>>().join("   ")
         }, None))
     };
     let _ = tx.send(result.unwrap_or_else(|error| (error, if test { Some(vec![("cpu".into(), "CPU".into())]) } else { None })));
 });},
 "peer:previous"|"peer:next"=>{
     if !self.peer_devices.is_empty() {
         let index = self.peer_devices.iter().position(|(id, _)| id == &self.edit.device).unwrap_or(0);
         let next = if key == "peer:previous" { (index + self.peer_devices.len() - 1) % self.peer_devices.len() } else { (index + 1) % self.peer_devices.len() };
         self.edit.device = self.peer_devices[next].0.clone();
     }
 },
 "rekey"=>{if confirm(self.win,"Replace this server's token? All previously paired clients will need the new token."){self.mcp.set_endpoints([false; 3]);self.mcp.rotate_pairing_key(&self.studio_settings)?;self.connect()}},
 "pause_job"=>{let j=&self.jobs[ii];if j.active(){j.control(false,!j.paused.load(Ordering::Relaxed))?;}},
            "unwatch" => self.edit.watch.clear(),
            "unai" => {
 self.edit.queen=false;
 self.edit.detail=false;
                self.edit.ai.clear();
                self.edit.remote = false
            }
            "token" => {
                clip(self.win, Some(&self.mcp.key));
                self.peer_status = "Harness token copied to clipboard.".into()
            }
            "nav_home" => {
                self.cap_editing.clear();
                self.settings_editing = None;
                self.page = Page::Main;
            }
            "destination" => self.open(self.cfg.dest.clone().into())?,
            "settings_page" => {
                self.cap_editing.clear();
                if self.settings_editing.is_none()
                    && self.reload_studio_settings_from_disk().is_ok()
                {
                    self.refresh_settings_validation();
                }
                self.page = Page::Settings;
            }
            "capture_page" => {
                self.cap_editing.clear();
                self.cap_sources = crate::capture::list_sources();
                if self.cap_idx >= self.cap_sources.len() {
                    self.cap_idx = 0;
                }
                self.cap_src_page = 0;
                self.refresh_cap_picker();
                self.refresh_playbooks_state();
                self.refresh_hotkeys_state();
                if !self.has_active_capture() {
                    match crate::engine_cli::load_capture_studio_widgets() {
                        Ok((studio, mut pad)) => {
                            pad.sync_playbooks(&self.mcp.studio_playbooks());
                            self.cs_frame_rate_buf = studio.frame_rate().to_string();
                            self.cs_bitrate_buf = studio.bitrate_kbps().to_string();
                            self.cs_web_page_url_buf = studio.web_page_url().to_owned();
                            self.cs_slideshow_deck_buf = studio.slideshow_deck().to_owned();
                            self.pad_clip_window_buf = pad.clip_window_seconds().to_string();
                            self.capture_studio = studio;
                            self.stream_deck = pad;
                        }
                        Err(e) => {
                            self.status = format!("Widget state error: {e}");
                        }
                    }
                } else {
                    self.stream_deck.sync_playbooks(&self.mcp.studio_playbooks());
                }
                self.reload_audio_mastering_target();
                self.page = Page::Capture;
            }
            "cap_pb_open" => {
                self.refresh_playbooks_state();
                if !self.pb_list.is_empty() && self.pb_doc.is_none() {
                    self.load_playbook_into_editor(self.pb_idx);
                }
                self.pb_open = true;
                self.hk_open = false;
                self.pb_editing.clear();
            }
            "cap_pb_prev" => {
                if !self.pb_list.is_empty() {
                    self.pb_idx = self.pb_idx.checked_sub(1).unwrap_or(self.pb_list.len() - 1);
                }
            }
            "cap_pb_next" => {
                if !self.pb_list.is_empty() {
                    self.pb_idx = (self.pb_idx + 1) % self.pb_list.len();
                }
            }
            "cap_pb_run" => {
                let Some(name) = self.pb_list.get(self.pb_idx).cloned() else {
                    return Err("No playbooks found in the playbooks folder.".into());
                };
                let report = self.mcp.run_studio_playbook(&name)?;
                self.status = format!(
                    "Playbook {} ran {} action(s).",
                    report["playbook"].as_str().unwrap_or(&name),
                    report["actions_run"].as_u64().unwrap_or(0)
                );
            }
            "cap_hk_open" => {
                self.refresh_hotkeys_state();
                self.hk_open = true;
                self.pb_open = false;
                self.src_mgr_open = false;
                self.radio_open = false;
                self.hk_editing.clear();
            }
            "cap_src_mgr_open" => {
                self.src_mgr_open = true;
                self.pb_open = false;
                self.hk_open = false;
                self.radio_open = false;
                self.midi_open = false;
                self.src_mgr_editing.clear();
            }
            "cap_radio_open" => {
                self.refresh_radio_studio_state();
                self.radio_open = true;
                self.pb_open = false;
                self.hk_open = false;
                self.src_mgr_open = false;
                self.midi_open = false;
                self.radio_editing.clear();
            }
            "cap_midi_open" => {
                self.refresh_midi_state();
                self.midi_open = true;
                self.pb_open = false;
                self.hk_open = false;
                self.src_mgr_open = false;
                self.radio_open = false;
                self.midi_editing.clear();
                self.status = "Control surface ready.".into();
            }
            "cap_macro_prev" => {
                if !self.hk_profile.macros.is_empty() {
                    self.hk_macro_idx = self
                        .hk_macro_idx
                        .checked_sub(1)
                        .unwrap_or(self.hk_profile.macros.len() - 1);
                }
            }
            "cap_macro_next" => {
                if !self.hk_profile.macros.is_empty() {
                    self.hk_macro_idx = (self.hk_macro_idx + 1) % self.hk_profile.macros.len();
                }
            }
            "cap_macro_run" => {
                let Some(macro_def) = self.hk_profile.macros.get(self.hk_macro_idx).cloned() else {
                    return Err("No macros loaded in the hotkey profile.".into());
                };
                let path = PathBuf::from(&self.hk_path);
                let result = self.mcp.run_studio_macro(
                    &macro_def.name,
                    path.is_file().then_some(path.as_path()),
                )?;
                self.status = format!(
                    "Macro {} ran {} action(s).",
                    macro_def.name,
                    result["actions_run"].as_u64().unwrap_or(0)
                );
            }
            "capmode:standard" | "capmode:basic" => {
                self.capture_details = false;
                self.edit.extra.capture_mode = "standard".into();
                self.studio_settings.set_mode(crate::settings_registry::Mode::Standard);
                self.capture_studio
                    .set_mode(crate::capture_studio_widgets::ProductMode::Standard);
                self.stream_deck
                    .set_mode(crate::capture_studio_widgets::ProductMode::Standard);
                let _ = crate::engine_cli::save_runtime_settings(&self.studio_settings);
                let _ = self.mcp.studio_set_mode("standard");
                self.refresh_settings_validation();
                self.cap_editing.clear();
                self.status = "Standard Mode active — automated disc intake, full capture tuning, and standard MP4 defaults.".into();
            }
            "capmode:professional" => {
                self.edit.extra.capture_mode = "professional".into();
                self.studio_settings.set_mode(crate::settings_registry::Mode::Professional);
                self.capture_studio
                    .set_mode(crate::capture_studio_widgets::ProductMode::Professional);
                self.stream_deck
                    .set_mode(crate::capture_studio_widgets::ProductMode::Professional);
                let _ = crate::engine_cli::save_runtime_settings(&self.studio_settings);
                let _ = self.mcp.studio_set_mode("professional");
                self.refresh_settings_validation();
                self.cap_editing.clear();
                if self.page == Page::Main {
                    self.cap_sources = crate::capture::list_sources();
                    self.page = Page::Capture;
                }
                self.status = "Professional Mode active — full multi-pane studio workspace (Hybrid MP4 default).".into();
            }
            "capautorec" => {
                let next = !self.studio_settings.get_bool("studio.auto_record_when_streaming").unwrap_or(false);
                self.apply_studio_json_setting("studio.auto_record_when_streaming", if next { "true" } else { "false" })?;
                self.edit.extra.capture_auto_record = next;
            }
            "aifx" => self.edit.extra.ai_assist = !self.edit.extra.ai_assist,
            "cap_camfx" => {
                self.edit.extra.capture_camera_fx = !self.edit.extra.capture_camera_fx;
            }
            "cap_micfx" => self.edit.extra.capture_mic_fx = !self.edit.extra.capture_mic_fx,
            // The recording settings the capture runs with: every choice is a
            // runtime value, carried through uncapped and persisted.
            "caprc:cbr" => self.edit.extra.capture_rate_control = "cbr".into(),
            "caprc:vbr" => self.edit.extra.capture_rate_control = "vbr".into(),
            "caprc:cqp" => self.edit.extra.capture_rate_control = "cqp".into(),
            "caprc:lossless" => self.edit.extra.capture_rate_control = "lossless".into(),
            "capcodec:h264" => self.edit.extra.capture_codec = "h264".into(),
            "capcodec:hevc" => self.edit.extra.capture_codec = "hevc".into(),
            "capcodec:av1" => self.edit.extra.capture_codec = "av1".into(),
            "captiming:cfr" => self.edit.extra.capture_timing = "cfr".into(),
            "captiming:vfr" => self.edit.extra.capture_timing = "vfr".into(),
            "capcontainer:mp4" => {
                // Cycle operational recording containers in Basic Capture (MP4 default -> MKV -> MOV -> TS -> Hybrid MP4)
                // or keep studio_settings + edit.extra.capture_container in sync.
                let cur = self
                    .studio_settings
                    .get_text("output.container")
                    .unwrap_or_else(|_| "mp4".into());
                let ring = ["mp4", "mkv", "mov", "ts", "hybrid_mp4"];
                let pos = ring.iter().position(|c| *c == cur).unwrap_or(0);
                let next = ring[(pos + 1) % ring.len()];
                self.edit.extra.capture_container = next.into();
                self.apply_studio_json_setting("output.container", next)?;
            }
            k if k.starts_with("capcontainer:") => {
                let target = &k["capcontainer:".len()..];
                if let Some(parsed) = crate::container_recording::RecordingContainer::parse(target) {
                    self.edit.extra.capture_container = parsed.key().into();
                    self.apply_studio_json_setting("output.container", parsed.key())?;
                }
            }
            k if k.starts_with("capedit:") => {
                self.cap_editing = k["capedit:".len()..].into();
            }
            _ if key.starts_with("tune") => {
                self.edit.extra.capture_encoder_tune = match key {
                    "tune1" => "speed",
                    "tune2" => "quality",
                    "tune3" => "low_latency",
                    _ => "",
                }
                .into();
            }
            "capture_refresh" => {
                self.cap_sources = crate::capture::list_sources();
                if self.cap_idx >= self.cap_sources.len() {
                    self.cap_idx = 0;
                }
                self.cap_src_page = 0;
                self.refresh_cap_picker();
            }
            // The monitor picker bound to `monitor_picker`: displays, pagination,
            // windows, manual/AI crop, DPI framing and region mode.
            k if k.starts_with("cap_mon:") => {
                let prev_picks = self.cap_picks.clone();
                let prev_win = self.cap_win_idx;
                let index: usize = k["cap_mon:".len()..].parse().unwrap_or(usize::MAX);
                if let Some(slot) = self.cap_picks.get_mut(index) {
                    *slot = !*slot;
                    self.cap_win_idx = None;
                }
                if let Err(e) = self.try_apply_cap_selection() {
                    self.cap_picks = prev_picks;
                    self.cap_win_idx = prev_win;
                    self.sync_cap_picker_state();
                    self.status = e;
                }
            }
            "cap_mon_all" => {
                let prev_picks = self.cap_picks.clone();
                let prev_win = self.cap_win_idx;
                let all_on = !self.cap_picks.is_empty() && self.cap_picks.iter().all(|on| *on);
                for slot in self.cap_picks.iter_mut() {
                    *slot = !all_on;
                }
                self.cap_win_idx = None;
                if let Err(e) = self.try_apply_cap_selection() {
                    self.cap_picks = prev_picks;
                    self.cap_win_idx = prev_win;
                    self.sync_cap_picker_state();
                    self.status = e;
                }
            }
            "cap_overlay_preview" => {
                self.cap_editing.clear();
                if let Some(pos) = self
                    .hits
                    .iter()
                    .position(|h| h.action == "cap_overlay_preview")
                {
                    self.focus = pos;
                }
            }
            "cap_mon_prev" => {
                self.cap_display_page = self.cap_display_page.saturating_sub(1);
            }
            "cap_mon_next" => {
                let per_page = self
                    .cap_picker_decl
                    .node("control.disc-library.capture-monitor-picker.display-list")
                    .and_then(|n| n.number("displays_per_page"))
                    .unwrap_or(3)
                    .max(1) as usize;
                let pages = self.cap_displays.len().div_ceil(per_page).max(1);
                if self.cap_display_page + 1 < pages {
                    self.cap_display_page += 1;
                }
            }
            "cap_src_prev" => {
                self.cap_src_page = self.cap_src_page.saturating_sub(1);
            }
            "cap_src_next" => {
                let per_page = self
                    .cap_picker_decl
                    .node("control.disc-library.capture-monitor-picker.source-list")
                    .and_then(|n| n.number("sources_per_page"))
                    .unwrap_or(4)
                    .max(1) as usize;
                let pages = self.cap_sources.len().div_ceil(per_page).max(1);
                if self.cap_src_page + 1 < pages {
                    self.cap_src_page += 1;
                }
            }
            "cap_win_toggle" => {
                let prev_picks = self.cap_picks.clone();
                let prev_win = self.cap_win_idx;
                if self.cap_win_idx.is_some() {
                    self.cap_win_idx = None;
                } else if !self.cap_windows.is_empty() {
                    self.cap_win_idx = Some(0);
                    for slot in self.cap_picks.iter_mut() {
                        *slot = false;
                    }
                }
                if let Err(e) = self.try_apply_cap_selection() {
                    self.cap_picks = prev_picks;
                    self.cap_win_idx = prev_win;
                    self.sync_cap_picker_state();
                    self.status = e;
                }
            }
            "cap_win_prev" | "cap_win_next" => {
                if !self.cap_windows.is_empty() {
                    let prev_picks = self.cap_picks.clone();
                    let prev_win = self.cap_win_idx;
                    let next = match self.cap_win_idx {
                        None => 0,
                        Some(index) if key == "cap_win_next" => {
                            (index + 1) % self.cap_windows.len()
                        }
                        Some(index) => (index + self.cap_windows.len() - 1)
                            % self.cap_windows.len(),
                    };
                    self.cap_win_idx = Some(next);
                    for slot in self.cap_picks.iter_mut() {
                        *slot = false;
                    }
                    if let Err(e) = self.try_apply_cap_selection() {
                        self.cap_picks = prev_picks;
                        self.cap_win_idx = prev_win;
                        self.sync_cap_picker_state();
                        self.status = e;
                    }
                }
            }
            "cap_region_clear" => {
                self.cap_picker = crate::monitor_picker::reset_crop(&self.cap_picker);
                self.cap_region_text.clear();
                self.cap_editing.clear();
                if self.try_apply_cap_selection().is_ok() {
                    self.status = "Crop reset.".into();
                }
            }
            "cap_crop_apply" => {
                let text = self.cap_region_text.trim().to_owned();
                if text.is_empty() {
                    self.cap_picker = crate::monitor_picker::reset_crop(&self.cap_picker);
                    if let Err(e) = self.try_apply_cap_selection() {
                        self.status = e;
                    } else {
                        self.status = "Crop reset.".into();
                    }
                } else {
                    match crate::capture_select::parse_region(&text) {
                        Ok((x, y, w, h)) => {
                            let sel = self.cap_selection();
                            match crate::capture_select::resolve_selection(
                                &sel,
                                &self.cap_displays,
                                &self.cap_windows,
                                Some((x, y, w, h)),
                                self.cap_dpi_framing,
                            ) {
                                Ok(resolved) => {
                                    let prev_text = self.cap_region_text.clone();
                                    let prev_picker = self.cap_picker;
                                    if let Some(placed) = resolved.crop {
                                        self.cap_region_text =
                                            crate::capture_select::format_region(&placed);
                                        let layout = self.cap_picker_layout();
                                        if let Ok(next) = crate::monitor_picker::set_crop(
                                            &self.cap_picker,
                                            &layout,
                                            &placed,
                                        ) {
                                            self.cap_picker = next;
                                        } else {
                                            self.cap_picker.crop = Some(placed);
                                        }
                                    }
                                    match self.try_apply_cap_selection() {
                                        Ok(()) => self.status = "Crop applied.".into(),
                                        Err(e) => {
                                            self.cap_region_text = prev_text;
                                            self.cap_picker = prev_picker;
                                            self.status = e;
                                        }
                                    }
                                }
                                Err(e) => self.status = e,
                            }
                        }
                        Err(e) => self.status = e,
                    }
                }
            }
            "cap_ai_detect" => self.detect_cap_region(),
            "cap_ai_accept" => {
                if let Ok((x, y, w, h)) =
                    crate::capture_select::parse_region(self.cap_ai_text.trim())
                {
                    let layout = self.cap_picker_layout();
                    let raw = crate::monitor_picker::Crop {
                        left: x,
                        top: y,
                        right: x.saturating_add(w as i32),
                        bottom: y.saturating_add(h as i32),
                    };
                    let placed = match crate::monitor_picker::set_crop(
                        &self.cap_picker,
                        &layout,
                        &raw,
                    ) {
                        Ok(next) => {
                            self.cap_picker = next;
                            next.crop.unwrap_or(raw)
                        }
                        Err(_) => raw,
                    };
                    let prev_text = self.cap_region_text.clone();
                    let prev_mode = self.cap_region_mode;
                    self.cap_region_text = crate::capture_select::format_region(&placed);
                    self.cap_region_mode = crate::capture_select::RegionMode::Ai;
                    match self.try_apply_cap_selection() {
                        Ok(()) => {
                            self.status =
                                "The proposed region stands; edit it to override.".into();
                        }
                        Err(e) => {
                            self.cap_region_text = prev_text;
                            self.cap_region_mode = prev_mode;
                            self.sync_cap_picker_state();
                            self.status = e;
                        }
                    }
                } else {
                    self.status = "Detect the region first.".into();
                }
            }
            "cap_dpi_framing" => {
                let prev = self.cap_dpi_framing;
                self.cap_dpi_framing = !self.cap_dpi_framing;
                if let Err(e) = self.try_apply_cap_selection() {
                    self.cap_dpi_framing = prev;
                    self.sync_cap_picker_state();
                    self.status = e;
                }
            }
            "cap_capture_cursor" => {
                let prev = self.cap_capture_cursor;
                self.cap_capture_cursor = !self.cap_capture_cursor;
                match self.try_apply_cap_selection() {
                    Ok(()) => {
                        self.status = if self.cap_capture_cursor {
                            "Cursor capture on.".into()
                        } else {
                            "Cursor capture off.".into()
                        };
                    }
                    Err(e) => {
                        self.cap_capture_cursor = prev;
                        self.sync_cap_picker_state();
                        self.status = e;
                    }
                }
            }
            "cap_window_method" => {
                let avail = disc_os_ffi::capture_devices::WindowCaptureMethod::available_for_platform();
                let prev = self.cap_window_method;
                let pos = avail.iter().position(|&m| m == prev).unwrap_or(0);
                self.cap_window_method = avail[(pos + 1) % avail.len()];
                match self.try_apply_cap_selection() {
                    Ok(()) => {
                        let (effective, fallback) = self
                            .cap_window_method
                            .resolve_for_target(self.cap_selection().is_window());
                        self.status = match fallback {
                            Some(reason) => format!(
                                "Window capture method: {} (uses {} for display target: {}).",
                                self.cap_window_method.label(),
                                effective.label(),
                                reason
                            ),
                            None => format!(
                                "Window capture method: {}.",
                                self.cap_window_method.label()
                            ),
                        };
                    }
                    Err(e) => {
                        self.cap_window_method = prev;
                        self.sync_cap_picker_state();
                        self.status = e;
                    }
                }
            }
            _ if key.starts_with("cap_window_method:") => {
                let raw = &key["cap_window_method:".len()..];
                match disc_os_ffi::capture_devices::WindowCaptureMethod::parse(raw) {
                    Ok(method) => {
                        let prev = self.cap_window_method;
                        self.cap_window_method = method;
                        match self.try_apply_cap_selection() {
                            Ok(()) => {
                                let (effective, fallback) = self
                                    .cap_window_method
                                    .resolve_for_target(self.cap_selection().is_window());
                                self.status = match fallback {
                                    Some(reason) => format!(
                                        "Window capture method: {} (uses {} for display target: {}).",
                                        self.cap_window_method.label(),
                                        effective.label(),
                                        reason
                                    ),
                                    None => format!(
                                        "Window capture method: {}.",
                                        self.cap_window_method.label()
                                    ),
                                };
                            }
                            Err(e) => {
                                self.cap_window_method = prev;
                                self.sync_cap_picker_state();
                                self.status = e;
                            }
                        }
                    }
                    Err(e) => self.status = e,
                }
            }
            "cap_region_mode:manual" => {
                self.cap_region_mode = crate::capture_select::RegionMode::Manual;
                self.apply_cap_selection();
            }
            "cap_region_mode:ai" => {
                self.cap_region_mode = crate::capture_select::RegionMode::Ai;
                self.apply_cap_selection();
            }
            "cap_assist_toggle" => {
                let prev_mode = self.cap_region_mode;
                let prev_picker = self.cap_picker;
                let next_assist = !self.cap_picker.assist;
                if let Ok(next) = crate::monitor_picker::set_assist(
                    &self.cap_picker,
                    next_assist,
                    self.cap_picker.max_shrink_percent,
                ) {
                    self.cap_picker = next;
                }
                self.cap_region_mode = if next_assist {
                    crate::capture_select::RegionMode::Ai
                } else {
                    crate::capture_select::RegionMode::Manual
                };
                match self.try_apply_cap_selection() {
                    Ok(()) => {
                        self.status = if next_assist {
                            "Assisted crop bounds on.".into()
                        } else {
                            "Assisted crop bounds off.".into()
                        };
                    }
                    Err(e) => {
                        self.cap_region_mode = prev_mode;
                        self.cap_picker = prev_picker;
                        self.sync_cap_picker_state();
                        self.status = e;
                    }
                }
            }
            "cap_assist_share_dec" | "cap_assist_share_inc" => {
                let share_node = self
                    .cap_picker_decl
                    .node("control.disc-library.capture-monitor-picker.assist-share");
                let min_share = share_node
                    .and_then(|n| n.number("minimum"))
                    .unwrap_or(0)
                    .clamp(0, 100) as u32;
                let max_share = share_node
                    .and_then(|n| n.number("maximum"))
                    .unwrap_or(50)
                    .clamp(i64::from(min_share), 100) as u32;
                let current = self.cap_picker.max_shrink_percent.clamp(min_share, max_share);
                let next_share = if key == "cap_assist_share_dec" {
                    current.saturating_sub(5).max(min_share)
                } else {
                    current.saturating_add(5).min(max_share)
                };
                match crate::monitor_picker::set_assist(
                    &self.cap_picker,
                    self.cap_picker.assist,
                    next_share,
                ) {
                    Ok(next) => {
                        self.cap_picker = next;
                        self.status = format!("Maximum adviser share {next_share}%.");
                    }
                    Err(e) => self.status = e,
                }
            }
            "cap_cat:movie" => {
                self.cap_is_tv = false;
            }
            "cap_cat:tv" => {
                self.cap_is_tv = true;
            }
            "cap_mode:window" => {
                self.cap_mode = crate::capture::CaptureMode::Window;
            }
            "cap_mode:automatic" => {
                self.cap_mode = crate::capture::CaptureMode::Automatic;
            }
            "cap_mode:studio" => {
                self.cap_mode = crate::capture::CaptureMode::Studio;
            }
            "capture_pause_toggle" => {
                if self.has_active_capture() {
                    match self.mcp.studio_capture_pause_toggle() {
                        Ok((status, frames)) => {
                            if status.state == crate::recording_pause::PauseState::Paused {
                                self.status = format!(
                                    "Recording paused at {} ({frames} frames captured).",
                                    crate::recording_pause::format_clock(
                                        status.recorded_duration
                                    ),
                                );
                            } else {
                                self.status = format!(
                                    "Recording resumed after {} paused ({} recorded).",
                                    crate::recording_pause::format_clock(status.paused_duration),
                                    crate::recording_pause::format_clock(status.recorded_duration)
                                );
                            }
                        }
                        Err(e) => self.status = format!("Pause error: {e}"),
                    }
                } else if let Ok(controller) = crate::recording_pause::active_controller() {
                    let pause_enabled = crate::engine_cli::runtime_settings()
                        .ok()
                        .and_then(|settings| settings.get_bool("recording.pause_enabled").ok())
                        .unwrap_or(true);
                    match crate::recording_pause::perform_action(
                        &controller,
                        crate::recording_pause::PauseAction::Toggle,
                        pause_enabled,
                    ) {
                        Ok(status) => {
                            if status.state == crate::recording_pause::PauseState::Paused {
                                self.status = format!(
                                    "Recording paused at {}.",
                                    crate::recording_pause::format_clock(
                                        status.recorded_duration
                                    ),
                                );
                            } else {
                                self.status = format!(
                                    "Recording resumed after {} paused ({} recorded).",
                                    crate::recording_pause::format_clock(status.paused_duration),
                                    crate::recording_pause::format_clock(status.recorded_duration)
                                );
                            }
                        }
                        Err(e) => self.status = format!("Pause error: {e}"),
                    }
                } else {
                    self.status = "No recording is active".into();
                }
            }
            "capture_toggle" => {
                self.sync_capture_widget_state();
                if self.has_active_capture() {
                    if self
                        .studio_settings
                        .get_bool("studio.confirm_record_stop")
                        .unwrap_or(false)
                        && !self.pro_confirm_stop_record
                    {
                        self.pro_confirm_stop_record = true;
                        self.status =
                            "Confirm stop recording: click Stop Recording again to finish.".into();
                    } else {
                        self.pro_confirm_stop_record = false;
                        self.stop_real_capture();
                    }
                } else {
                    self.pro_confirm_stop_record = false;
                    if self.is_professional() && self.automation_selected() {
                        if !self.studio_settings.get_bool("capture.auto_grab").unwrap_or(false) {
                            self.try_apply_cap_selection()?;
                        }
                        return self.start_real_engine_capture(
                            crate::screen_capture::engine::EngineMode::Studio, "Studio");
                    }
                    // Validate and persist the picker's selection and region
                    // upfront so an out-of-bounds crop is refused before any
                    // output path or settings store is touched.
                    self.try_apply_cap_selection()?;
                    let out_dir = self.capture_output_dir();
                    fs::create_dir_all(&out_dir).msg()?;
                    let base_name = self.capture_base_name();
                    match self.cap_mode {
                        crate::capture::CaptureMode::Window => {
                            let mut settings = capture_engine_settings();
                            let runtime_reg = crate::engine_cli::runtime_settings()?;
                            self.apply_capture_studio_to_engine_settings(&mut settings)?;
                            crate::screen_capture::settings::promote_extra(&mut settings, &self.edit.extra);
                            crate::screen_capture::settings::apply_studio(&mut settings, &runtime_reg)?;
                            crate::screen_capture::settings::apply_overrides(&mut settings);
                            settings.validate()?;
                            let active_container_str = if self.is_professional() {
                                &settings.studio.container
                            } else {
                                &settings.basic.container
                            };
                            let resolved_container =
                                crate::container_recording::RecordingContainer::parse(active_container_str)
                                    .unwrap_or(if self.is_professional() {
                                        crate::container_recording::RecordingContainer::HybridMp4
                                    } else {
                                        crate::container_recording::RecordingContainer::Mp4
                                    });
                            let effective_codec =
                                settings.basic.effective_video_codec(resolved_container);
                            crate::container_recording::RecordingVideoCodec::parse_for_container(
                                &effective_codec,
                                resolved_container,
                            )?
                            .validate_for_container(resolved_container)?;
                            let ext = resolved_container.extension();
                            let candidate = out_dir.join(format!("{base_name}.{ext}"));
                            let out_file = if candidate.exists() {
                                out_dir.join(format!("{base_name}-{}.{ext}", id()))
                            } else {
                                candidate
                            };
                            let src = self
                                .cap_sources
                                .get(self.cap_idx)
                                .cloned()
                                .unwrap_or(crate::capture::CaptureSource {
                                    id: "monitor:0".into(),
                                    label: "Primary Display".into(),
                                    hwnd: 0,
                                });
                            let video = crate::screen_capture::settings::video_settings(
                                &settings,
                                crate::screen_capture::engine::EngineMode::Standard,
                                0,
                                0,
                                disc_os_ffi::encode_settings::EncodePixelFormat::Nv12,
                            );
                            let audio = crate::screen_capture::settings::audio_tracks(
                                &settings,
                                crate::screen_capture::engine::EngineMode::Standard,
                            );
                            let cfr = !settings.basic.timing.trim().eq_ignore_ascii_case("vfr");
                            self.mcp.studio_start_window_capture(&base_name, || {
                                crate::capture::start_capture_with_container(
                                    &src,
                                    out_file,
                                    video,
                                    audio,
                                    cfr,
                                    resolved_container,
                                    Some(&runtime_reg),
                                )
                            })?;
                            if !self.capture_studio.recording() {
                                let _ = self.capture_studio.start_recording();
                            }
                            crate::capture_studio_widgets::sync_tallies(
                                &self.capture_studio,
                                &mut self.stream_deck,
                            );
                            self.status = format!("Capturing {} [{}]...", src.label, src.id);
                        }
                        mode => {
                            let engine_mode = mode.engine_mode().ok_or("This capture mode has no engine mode")?;
                            self.start_real_engine_capture(engine_mode, mode.label())?;
                        }
                    }
                }
            }
            k if k.starts_with("cap_src:") => {
                if let Ok(idx) = k["cap_src:".len()..].parse::<usize>() {
                    if let Some(src) = self.cap_sources.get(idx).cloned() {
                        let prev_idx = self.cap_idx;
                        let prev_picks = self.cap_picks.clone();
                        let prev_win = self.cap_win_idx;
                        self.cap_idx = idx;
                        for slot in self.cap_picks.iter_mut() {
                            *slot = false;
                        }
                        self.cap_win_idx = None;
                        if let Some(hwnd_str) = src.id.strip_prefix("hwnd:") {
                            if let Ok(win_id) = hwnd_str.parse::<u64>() {
                                self.cap_win_idx =
                                    self.cap_windows.iter().position(|w| w.id == win_id);
                            }
                        } else if let Some(mon_str) = src
                            .id
                            .strip_prefix("monitor:")
                            .or_else(|| src.id.strip_prefix("screen:"))
                        {
                            if let Ok(mon_idx) = mon_str.parse::<usize>() {
                                if let Some(slot) = self.cap_picks.get_mut(mon_idx) {
                                    *slot = true;
                                }
                            } else if let Some(mon_idx) =
                                self.cap_displays.iter().position(|d| d.matches_id(&src.id))
                            {
                                if let Some(slot) = self.cap_picks.get_mut(mon_idx) {
                                    *slot = true;
                                }
                            }
                        }
                        if let Err(e) = self.try_apply_cap_selection() {
                            self.cap_idx = prev_idx;
                            self.cap_picks = prev_picks;
                            self.cap_win_idx = prev_win;
                            self.sync_cap_picker_state();
                            self.status = e;
                        }
                    }
                }
            }
            // The Capture Studio and Macro Pad widgets: every control drives the
            // real engine settings, live capture/stream/replay/playbook paths,
            // and persisted state.
            "cs_mode" | "pad_mode" => {
                let next = match self.capture_studio.mode() {
                    crate::capture_studio_widgets::ProductMode::Standard => {
                        crate::capture_studio_widgets::ProductMode::Professional
                    }
                    crate::capture_studio_widgets::ProductMode::Professional => {
                        crate::capture_studio_widgets::ProductMode::Standard
                    }
                };
                self.capture_studio.set_mode(next);
                self.stream_deck.set_mode(next);
                let _ = self.mcp.studio_apply_widget_settings(&self.capture_studio);
                self.persist_capture_studio_widgets();
                self.status = format!("Capture studio and macro pad switched to {} mode.", next.label());
            }
            "cs_src_prev" => {
                match self.capture_studio.select_previous_source() {
                    Ok(()) => self.sync_selected_widget_source(),
                    Err(e) => self.status = format!("Capture error: {e}"),
                }
            }
            "cs_src_next" => {
                match self.capture_studio.select_next_source() {
                    Ok(()) => self.sync_selected_widget_source(),
                    Err(e) => self.status = format!("Capture error: {e}"),
                }
            }
            "cs_slideshow_apply" => {
                let spec = self.cs_slideshow_deck_buf.trim().to_owned();
                if self.capture_studio.mode()
                    == crate::capture_studio_widgets::ProductMode::Standard
                {
                    self.capture_studio
                        .set_mode(crate::capture_studio_widgets::ProductMode::Professional);
                }
                match self.capture_studio.configure_slideshow(&spec, None) {
                    Ok(_) => {
                        self.cs_slideshow_deck_buf =
                            self.capture_studio.slideshow_deck().to_owned();
                        self.cap_mode = crate::capture::CaptureMode::Studio;
                        self.pro_scene_frame_cache.clear();
                        self.sync_selected_widget_source();
                        self.status =
                            format!("Slideshow deck set: {}", self.cs_slideshow_deck_buf);
                    }
                    Err(e) => self.status = format!("Slideshow error: {e}"),
                }
            }
            "cs_slideshow_prev" | "cs_slideshow_next" | "cs_slideshow_pause" => {
                let deck = self.capture_studio.slideshow_deck().trim().to_owned();
                let step = match key {
                    "cs_slideshow_prev" => "previous",
                    "cs_slideshow_next" => "next",
                    _ => {
                        let paused = crate::screen_capture::studio::slideshow::live_control(&deck)
                            .is_some_and(|ctrl| ctrl.status().paused);
                        if paused { "resume" } else { "pause" }
                    }
                };
                match self.capture_studio.step_slideshow(None, step, None) {
                    Ok(status) => {
                        self.pro_scene_frame_cache.clear();
                        self.status = format!(
                            "Slideshow '{}': slide {}/{}{}",
                            status.deck,
                            status.index + 1,
                            status.slides.max(1),
                            if status.paused { " (paused)" } else { "" }
                        );
                    }
                    Err(e) => self.status = format!("Slideshow step error: {e}"),
                }
            }
            "cs_slideshow_goto" => {
                let raw = self.cs_slideshow_goto_buf.trim().to_owned();
                match raw.parse::<usize>() {
                    Ok(index) => match self.capture_studio.step_slideshow(None, "goto", Some(index)) {
                        Ok(status) => {
                            self.pro_scene_frame_cache.clear();
                            self.status = format!(
                                "Slideshow '{}': goto slide {}/{}{}",
                                status.deck,
                                index + 1,
                                status.slides.max(1),
                                if status.paused { " (paused)" } else { "" }
                            );
                        }
                        Err(e) => self.status = format!("Slideshow goto error: {e}"),
                    },
                    Err(_) => {
                        self.status = "Slideshow goto error: enter a non-negative slide index".into();
                    }
                }
            }
            "cs_slideshow_delete" => {
                let requested = self.cs_slideshow_deck_buf.trim().to_owned();
                let target = if requested.is_empty() {
                    None
                } else {
                    Some(requested.as_str())
                };
                match self.capture_studio.delete_slideshow_deck(target) {
                    Ok(deleted) => {
                        if self.cs_slideshow_deck_buf.trim() == deleted {
                            self.cs_slideshow_deck_buf.clear();
                        }
                        self.pro_scene_frame_cache.clear();
                        self.status = format!("Deleted slideshow deck '{deleted}'");
                    }
                    Err(e) => self.status = format!("Slideshow delete error: {e}"),
                }
            }
            "cs_web_page_apply" => {
                let url = self.cs_web_page_url_buf.trim().to_owned();
                if self.capture_studio.mode()
                    == crate::capture_studio_widgets::ProductMode::Standard
                {
                    self.capture_studio
                        .set_mode(crate::capture_studio_widgets::ProductMode::Professional);
                }
                match self.capture_studio.configure_web_page(&url, None) {
                    Ok(_) => {
                        self.cs_web_page_url_buf = self.capture_studio.web_page_url().to_owned();
                        self.sync_selected_widget_source();
                        self.status = format!("Web page source set: {}", self.cs_web_page_url_buf);
                    }
                    Err(e) => self.status = format!("Web page source error: {e}"),
                }
            }
            "cs_rescan" => {
                self.cap_sources = crate::capture::list_sources();
                let mut discovered: Vec<crate::capture_studio_widgets::SourceEntry> = self
                    .cap_sources
                    .iter()
                    .map(|source| crate::capture_studio_widgets::SourceEntry {
                        kind: crate::capture_studio_widgets::SourceKind::parse(
                            source.id.split(':').next().unwrap_or(""),
                        )
                        .unwrap_or(crate::capture_studio_widgets::SourceKind::Screen),
                        name: source.label.clone(),
                    })
                    .collect();
                if !discovered.iter().any(|s| s.kind == crate::capture_studio_widgets::SourceKind::Color) {
                    discovered.push(crate::capture_studio_widgets::SourceEntry {
                        kind: crate::capture_studio_widgets::SourceKind::Color,
                        name: "Color".into(),
                    });
                }
                if !discovered.iter().any(|s| s.kind == crate::capture_studio_widgets::SourceKind::Slideshow) {
                    discovered.push(crate::capture_studio_widgets::SourceEntry {
                        kind: crate::capture_studio_widgets::SourceKind::Slideshow,
                        name: "Slideshow".into(),
                    });
                }
                if !discovered.iter().any(|s| s.kind == crate::capture_studio_widgets::SourceKind::WebPage) {
                    discovered.push(crate::capture_studio_widgets::SourceEntry {
                        kind: crate::capture_studio_widgets::SourceKind::WebPage,
                        name: "Web Page".into(),
                    });
                }
                match self.capture_studio.rescan_sources(discovered) {
                    Ok(()) => {
                        let count = self.capture_studio.source_count();
                        if count > 0 && self.capture_studio.mode() == crate::capture_studio_widgets::ProductMode::Professional {
                            let _ = self
                                .capture_studio
                                .select_source(self.cap_idx.min(count - 1));
                        }
                        self.sync_selected_widget_source();
                        self.status =
                            "The capture sources were rescanned from the live inputs.".into();
                    }
                    Err(e) => self.status = format!("Rescan failed: {e}"),
                }
            }
            "cs_cfr" => {
                let on = !self.capture_studio.constant_frame_rate();
                match self.capture_studio.set_constant_frame_rate(on) {
                    Ok(()) => {
                        self.edit.extra.capture_timing = if on { "cfr" } else { "vfr" }.into();
                        let _ = self.mcp.studio_apply_widget_settings(&self.capture_studio);
                        self.persist_capture_studio_widgets();
                        self.status = format!(
                            "Constant frame rate is {}.",
                            if on { "on" } else { "off" }
                        );
                    }
                    Err(e) => self.status = format!("Capture error: {e}"),
                }
            }
            "cs_multi" => {
                let on = !self.capture_studio.multi_track_audio();
                match self.capture_studio.set_multi_track_audio(on) {
                    Ok(()) => {
                        self.edit.extra.capture_audio_tracks = if on {
                            "aac:48000:2:16:192;aac:48000:2:16:192"
                        } else {
                            "aac:48000:2:16:192"
                        }
                        .into();
                        let _ = self.mcp.studio_apply_widget_settings(&self.capture_studio);
                        self.persist_capture_studio_widgets();
                        self.status = format!(
                            "Multi-track audio is {}.",
                            if on { "on" } else { "off" }
                        );
                    }
                    Err(e) => self.status = format!("Capture error: {e}"),
                }
            }
            "cs_record" => {
                self.sync_capture_widget_state();
                if self.has_active_capture() {
                    if self
                        .studio_settings
                        .get_bool("studio.confirm_record_stop")
                        .unwrap_or(false)
                        && !self.pro_confirm_stop_record
                    {
                        self.pro_confirm_stop_record = true;
                        self.status =
                            "Confirm stop recording: click Stop Recording again to finish.".into();
                    } else {
                        self.pro_confirm_stop_record = false;
                        self.stop_real_capture();
                    }
                } else {
                    self.pro_confirm_stop_record = false;
                    let has_studio_scene_source = matches!(
                        self.capture_studio.selected_source().kind,
                        crate::capture_studio_widgets::SourceKind::Slideshow
                            | crate::capture_studio_widgets::SourceKind::WebPage
                    );
                    if !self.is_professional() && !self.capture_details && !has_studio_scene_source {
                        return self.guided_action("record");
                    }
                    if let Err(e) = self.start_real_studio_capture() {
                        self.status = format!("Capture error: {e}");
                    }
                }
            }
            "cs_stream" => {
                if self.mcp.studio_streaming() || self.capture_studio.streaming() {
                    self.pro_confirm_stream = false;
                    self.stop_real_stream();
                } else if self
                    .studio_settings
                    .get_bool("studio.confirm_stream_start")
                    .unwrap_or(false)
                    && !self.pro_confirm_stream
                {
                    self.pro_confirm_stream = true;
                    self.status =
                        "Confirm stream start: click Start Streaming again to go live.".into();
                } else {
                    self.pro_confirm_stream = false;
                    self.start_real_stream();
                }
            }
            "cs_clip" => {
                let window = self.stream_deck.clip_window_seconds();
                self.save_real_replay_clip(window);
            }
            k if k.starts_with("cs_codec:") => {
                let name = &k["cs_codec:".len()..];
                match crate::capture_studio_widgets::VideoCodec::parse(name) {
                    Some(codec) => match self.capture_studio.set_codec(codec) {
                        Ok(()) => {
                            self.edit.extra.capture_codec = codec.label().into();
                            let _ = self.mcp.studio_apply_widget_settings(&self.capture_studio);
                            self.persist_capture_studio_widgets();
                            self.status = format!("The capture is encoded with {}.", codec.label());
                        }
                        Err(e) => self.status = format!("Capture error: {e}"),
                    },
                    None => {
                        self.status = format!("The studio encodes with no codec named {name:?}.")
                    }
                }
            }
            k if k.starts_with("cs_transition:") => {
                let name = &k["cs_transition:".len()..];
                match crate::capture_studio_widgets::SceneTransition::parse(name) {
                    Some(transition) => match self.capture_studio.set_transition(transition) {
                        Ok(()) => {
                            let _ = self.studio_settings.set_user(
                                "video.transition_kind",
                                crate::settings_registry::SettingValue::Text(
                                    transition.label().to_owned(),
                                ),
                            );
                            let _ = crate::engine_cli::save_runtime_settings(&self.studio_settings);
                            let _ = self.mcp.studio_apply_widget_settings(&self.capture_studio);
                            self.persist_capture_studio_widgets();
                            self.status = format!("Scenes switch with {}.", transition.label());
                        }
                        Err(e) => self.status = format!("Capture error: {e}"),
                    },
                    None => {
                        self.status =
                            format!("The studio holds no transition named {name:?}.")
                    }
                }
            }
            "pad_page_prev" => {
                self.pad_key_page = self.pad_key_page.saturating_sub(1);
            }
            "pad_page_next" => {
                self.pad_key_page = self.pad_key_page.saturating_add(1);
            }
            "pad_sel_prev" => {
                let count = self.stream_deck.key_count().max(1);
                self.pad_selected_key = (self.pad_selected_key + count - 1) % count;
            }
            "pad_sel_next" => {
                let count = self.stream_deck.key_count().max(1);
                self.pad_selected_key = (self.pad_selected_key + 1) % count;
            }
            "pad_cmd_prev" => {
                let count = crate::capture_studio_widgets::PAD_KEY_COMMANDS.len();
                self.pad_cmd_idx = (self.pad_cmd_idx + count - 1) % count;
            }
            "pad_cmd_next" => {
                let count = crate::capture_studio_widgets::PAD_KEY_COMMANDS.len();
                self.pad_cmd_idx = (self.pad_cmd_idx + 1) % count;
            }
            "pad_assign" => {
                let count = self.stream_deck.key_count();
                if count == 0 {
                    self.status = "Macro pad holds no keys.".into();
                } else {
                    let index = self.pad_selected_key.min(count - 1);
                    let cmds = crate::capture_studio_widgets::PAD_KEY_COMMANDS;
                    let cmd = cmds[self.pad_cmd_idx % cmds.len()];
                    let label = Self::pad_command_label(cmd);
                    match self.stream_deck.assign(index, label, cmd) {
                        Ok(()) => {
                            crate::capture_studio_widgets::sync_tallies(
                                &self.capture_studio,
                                &mut self.stream_deck,
                            );
                            self.persist_capture_studio_widgets();
                            self.status = format!(
                                "Assigned Key {} ({label}) to {cmd}.",
                                index + 1
                            );
                        }
                        Err(e) => self.status = format!("Macro pad error: {e}"),
                    }
                }
            }
            "pad_pb_prev" | "pad_pb_next" => {
                self.stream_deck.sync_playbooks(&self.mcp.studio_playbooks());
                let list: Vec<String> = self.stream_deck.playbooks().to_vec();
                if list.is_empty() {
                    self.status = "No playbooks found in capture-playbooks.".into();
                } else {
                    let current = self
                        .stream_deck
                        .selected_playbook()
                        .and_then(|name| list.iter().position(|entry| entry == name))
                        .unwrap_or(0);
                    let next = if key == "pad_pb_prev" {
                        (current + list.len() - 1) % list.len()
                    } else {
                        (current + 1) % list.len()
                    };
                    let chosen = list[next].clone();
                    match self.stream_deck.select_playbook(&chosen) {
                        Ok(()) => {
                            self.persist_capture_studio_widgets();
                            self.status = format!("Selected playbook: {chosen}.");
                        }
                        Err(e) => self.status = format!("Macro pad error: {e}"),
                    }
                }
            }
            "pad_run_playbook" => {
                self.stream_deck.sync_playbooks(&self.mcp.studio_playbooks());
                match self.stream_deck.run_command("run_playbook", None) {
                    Ok(crate::capture_studio_widgets::PadCommandOutcome::PlaybookRun {
                        receipt,
                    }) => {
                        self.run_real_playbook(&receipt.name);
                    }
                    Ok(_) => {}
                    Err(e) => self.status = format!("Macro pad error: {e}"),
                }
            }
            "pad_clip_less" => {
                let current = self.stream_deck.clip_window_seconds();
                let step = if current <= 10 { 1 } else { 5 };
                let next = current.saturating_sub(step).max(1);
                match self.stream_deck.set_clip_window(next) {
                    Ok(()) => {
                        self.pad_clip_window_buf = next.to_string();
                        self.persist_capture_studio_widgets();
                        self.status = format!("Clip window set to {next} s.");
                    }
                    Err(e) => self.status = format!("Macro pad error: {e}"),
                }
            }
            "pad_clip_more" => {
                let current = self.stream_deck.clip_window_seconds();
                let step = if current < 10 { 1 } else { 5 };
                let next = current.saturating_add(step);
                match self.stream_deck.set_clip_window(next) {
                    Ok(()) => {
                        self.pad_clip_window_buf = next.to_string();
                        self.persist_capture_studio_widgets();
                        self.status = format!("Clip window set to {next} s.");
                    }
                    Err(e) => self.status = format!("Macro pad error: {e}"),
                }
            }
            "pad_instant_clip" => {
                let window = self.stream_deck.clip_window_seconds();
                self.save_real_replay_clip(window);
            }
            "tray_replay_toggle_feed" => {
                self.dispatch_tray_replay_event(disc_os_ffi::tray_win::TrayEvent::Menu(
                    crate::capture_tray_replay::MENU_START_STOP,
                ));
            }
            "tray_replay_save" => {
                self.dispatch_tray_replay_event(disc_os_ffi::tray_win::TrayEvent::Menu(
                    crate::capture_tray_replay::MENU_SAVE_REPLAY,
                ));
            }
            "tray_replay_keep_short" => {
                self.dispatch_tray_replay_event(disc_os_ffi::tray_win::TrayEvent::Menu(
                    crate::capture_tray_replay::MENU_KEEP_SHORT,
                ));
            }
            "tray_replay_keep_medium" => {
                self.dispatch_tray_replay_event(disc_os_ffi::tray_win::TrayEvent::Menu(
                    crate::capture_tray_replay::MENU_KEEP_MEDIUM,
                ));
            }
            "tray_replay_keep_long" => {
                self.dispatch_tray_replay_event(disc_os_ffi::tray_win::TrayEvent::Menu(
                    crate::capture_tray_replay::MENU_KEEP_LONG,
                ));
            }
            "tray_replay_open_window" => {
                self.dispatch_tray_replay_event(disc_os_ffi::tray_win::TrayEvent::Menu(
                    crate::capture_tray_replay::MENU_OPEN_WINDOW,
                ));
            }
            "tray_replay_quit" => {
                self.dispatch_tray_replay_event(disc_os_ffi::tray_win::TrayEvent::Menu(
                    crate::capture_tray_replay::MENU_QUIT,
                ));
            }
            k if k.starts_with("pad_key:") => {
                match k["pad_key:".len()..].parse::<usize>() {
                    Ok(index) => {
                        if index < self.stream_deck.key_count() {
                            self.pad_selected_key = index;
                        }
                        match self.stream_deck.press(index) {
                            Ok(crate::capture_studio_widgets::PadCommandOutcome::CommandForwarded {
                                command,
                            }) => {
                                self.execute_forwarded_pad_command(&command);
                            }
                            Ok(crate::capture_studio_widgets::PadCommandOutcome::ClipSaved {
                                receipt,
                            }) => {
                                self.save_real_replay_clip(receipt.requested_seconds);
                            }
                            Ok(crate::capture_studio_widgets::PadCommandOutcome::PlaybookRun {
                                receipt,
                            }) => {
                                self.run_real_playbook(&receipt.name);
                            }
                            Ok(crate::capture_studio_widgets::PadCommandOutcome::PlaybookSelected {
                                name,
                            }) => {
                                self.persist_capture_studio_widgets();
                                self.status = format!("Selected playbook: {name}.");
                            }
                            Err(e) => {
                                self.status = format!(
                                    "Key {} — {e}. Choose a command and press Assign.",
                                    index + 1
                                );
                            }
                        }
                    }
                    Err(_) => self.status = "The macro pad holds no key at that position.".into(),
                }
                crate::capture_studio_widgets::sync_tallies(
                    &self.capture_studio,
                    &mut self.stream_deck,
                );
            }
            // The audio mastering panel drives the mastering widget through
            // the engine: load a real soundtrack, measure it, master it to the
            // persisted target and save the report and the mastered file.
            "am_load" => {
                let path = self.am_source_buf.trim().to_owned();
                if path.is_empty() {
                    self.status = "Enter the soundtrack file to load.".into();
                } else {
                    let path = std::path::PathBuf::from(&path);
                    match self.audio_mastering.load_media(&path) {
                        Ok(()) => {
                            let frames = self.audio_mastering.soundtrack().frames();
                            self.status = format!("Loaded {frames} frames from {}.", path.display());
                        }
                        Err(e) => self.status = format!("Mastering error: {e}"),
                    }
                }
            }
            "am_format" => {
                let cycle = disc_library::audio_codecs::FORMAT_CYCLE;
                let current = self.audio_mastering.output_format();
                let next_idx = cycle
                    .iter()
                    .position(|&item| item == current)
                    .map(|idx| (idx + 1) % cycle.len())
                    .unwrap_or(0);
                let next = cycle[next_idx];
                match self.audio_mastering.set_output_format(next) {
                    Ok(()) => {
                        self.persist_audio_mastering();
                        self.status = format!("Mastering output format set to {next}.");
                    }
                    Err(e) => self.status = format!("Mastering error: {e}"),
                }
            }
            "am_measure" => match self.audio_mastering.run("measure_loudness", None) {
                Ok(_) => {
                    self.status = self
                        .audio_mastering
                        .status_lines()
                        .first()
                        .cloned()
                        .unwrap_or_default();
                }
                Err(e) => self.status = format!("Mastering error: {e}"),
            },
            "am_master" => match self.audio_mastering.run("apply_mastering", None) {
                Ok(_) => {
                    self.status = self.audio_mastering.result_lines().join(" ");
                }
                Err(e) => self.status = format!("Mastering error: {e}"),
            },
            "am_save" => {
                if self.am_source_buf.trim().is_empty() {
                    self.status = "Enter the soundtrack path before saving the mastered file.".into();
                } else {
                    let source = std::path::Path::new(self.am_source_buf.trim());
                    let stem = source
                        .file_stem()
                        .map(|name| name.to_string_lossy().into_owned())
                        .unwrap_or_else(|| "mastered".to_owned());
                    let ext = if self.audio_mastering.output_format() != "auto" {
                        self.audio_mastering.output_format().to_owned()
                    } else {
                        source
                            .extension()
                            .and_then(|e| e.to_str())
                            .and_then(disc_library::audio_codecs::AudioFormat::from_extension)
                            .map(|fmt| fmt.extension().to_owned())
                            .unwrap_or_else(|| "flac".to_owned())
                    };
                    let mastered = source.with_file_name(format!("{stem}_mastered.{ext}"));
                    match self.audio_mastering.save_mastered(&mastered) {
                        Ok(()) => {
                            self.status = format!("Mastered soundtrack saved to {}.", mastered.display());
                        }
                        Err(e) => self.status = format!("Mastering error: {e}"),
                    }
                }
            }
            "am_export" => match self.audio_mastering.run("export_report", None) {
                Ok(Some(document)) => {
                    let path = home().join("mastering_report.json");
                    if let Err(e) = fs::create_dir_all(home()).and_then(|()| fs::write(&path, &document)) {
                        self.status = format!("Mastering error: {e}");
                    } else {
                        self.status = format!("Mastering report saved to {}.", path.display());
                    }
                }
                Ok(None) => self.status = "The mastering holds no report to export.".into(),
                Err(e) => self.status = format!("Mastering error: {e}"),
            },
            "am_target_set" => match self.am_target_buf.trim().parse::<f64>() {
                Ok(target) if target.is_finite() => {
                    let args = serde_json::json!({"target_loudness": target}).to_string();
                    match self.audio_mastering.run("set_target_loudness", Some(&args)) {
                        Ok(_) => {
                            self.persist_audio_mastering();
                            self.status = format!("Mastering target set to {target} LUFS.");
                        }
                        Err(e) => self.status = format!("Mastering error: {e}"),
                    }
                }
                _ => self.status = "The mastering target must be a number.".into(),
            },
            k if k.starts_with("am_arrangement:") => {
                let name = &k["am_arrangement:".len()..];
                let args = serde_json::json!({"arrangement": name}).to_string();
                match self.audio_mastering.run("select_arrangement", Some(&args)) {
                    Ok(_) => {
                        self.persist_audio_mastering();
                        self.status = format!("Mastering arrangement set to {name}.");
                    }
                    Err(e) => self.status = format!("Mastering error: {e}"),
                }
            }
            k if k.starts_with("am_low_frequency:") => {
                let name = &k["am_low_frequency:".len()..];
                let args = serde_json::json!({"routing": name}).to_string();
                match self.audio_mastering.run("select_low_frequency", Some(&args)) {
                    Ok(_) => {
                        self.persist_audio_mastering();
                        self.status = format!("Low-frequency routing set to {name}.");
                    }
                    Err(e) => self.status = format!("Mastering error: {e}"),
                }
            }
            "disc_log" => {
                let dir=crate::reliability::export()?;
                self.open(dir)?;
                self.status="Disc log updated. Open Disc reliability.txt for trends and attempts.".into();
            }
            "show" => {
                if let Some(p) = self.jobs[ii].saved.parent() {
                    self.open(p.into())?
                }
            }
            "export" => {
                if let Some(p) = pick(self.win, true, "Export settings to this folder") {
                    let target = p.join(format!("Movie-settings-{}.txt", id()));
                    let mut f = fs::File::create_new(target).msg()?;
                    std::io::Write::write_all(&mut f, self.edit.data().as_bytes()).msg()?;
                    self.status = "Exported settings without the connection token.".into()
                }
            }
            "reset" => {
                self.edit = self.cfg.clone();
                self.serve_controls = crate::serve_controls::ServeControls::load(&self.edit);
                self.status = "Reverted pending changes.".into()
            }
            "nextdrive" => self.di = (self.di + 1) % self.drives.len().max(1),
            "disc" => {
                if let Some(d) = self.drive().cloned() {
                    self.seen.insert(d.root.display().to_string() + &d.key);
                    self.add(d.root.clone(), Some(d))
                }
            }
            "open_converter" => {
                self.open_converter_with(None);
            }
            "open_stream_capture" => {
                self.open_stream_capture();
            }
            "convert_job" => {
                if let Some(idx) = self.index() {
                    let path = self.jobs[idx].saved.clone();
                    if path.is_file() {
                        self.open_converter_with(Some(path));
                    } else {
                        return Err("Saved file is no longer on disk.".into());
                    }
                }
            }
            "folder" | "file" => {
                if self.cfg.dest.is_empty() {
                    self.action("setup")?;
                }
                if self.cfg.dest.is_empty() {
                    return Ok(());
                }
                if self.cfg != self.edit {
                    return Err("Apply Settings first".into());
                }
                if let Some(p) = pick(
                    self.win,
                    key == "folder",
                    if key == "folder" {
                        "Select the folder containing VIDEO_TS or BDMV"
                    } else {
                        "Select a playable video"
                    },
                ) {
                    self.add(p, None)
                }
            }
            "pair" => {
                if let Some(p) = pick(self.win, false, "Select a finished recording of this movie")
                {
                    let title = clean(&self.title);
                    if !title.is_empty() {
                        self.jobs[ii].name = title.clone();
                        remember(&self.jobs[ii].label, &title)
                    }
                    self.pair(ii, p)
                }
            }
            "connections" | "listen" => {
                self.serve_controls = crate::serve_controls::ServeControls::load(&self.edit);
                self.page = Page::Connections;
            }
            "close" => self.close(),
            "scene_search"=>{
                let url=self.jobs[ii].scene_search()?;
                clip(self.win,Some(&url));
                self.status="Search link copied. The estimated chapter may differ from the actual scene.".into();
            }
            "donor"=>{
                if !self.jobs[ii].can_repair() || self.cfg!=self.edit{return Err("Apply the original recovery settings first.".into())}
                if let Some(folder)=pick(self.win,true,"Select the matching DVD or VIDEO_TS folder"){
                    self.jobs[ii].donor=Some(folder);
                    let result=self.action("retry");
                    self.jobs[ii].donor=None;
                    result?;
                }
            }
            "recovery" => self.open(self.jobs[ii].recovery_folder())?,
            "preview" => self.preview(),
            "pv:subtitles" => {
                self.operation.subtitle_visible = !self.operation.subtitle_visible;
                self.operation.subtitle_page = None;
            }
            "pv:sub_prev" => {
                if self.operation.subtitle_pages > 1 {
                    let current = self.operation.subtitle_page.unwrap_or(0);
                    self.operation.subtitle_page = Some(current.saturating_sub(1));
                }
            }
            "pv:sub_next" => {
                if self.operation.subtitle_pages > 1 {
                    let current = self.operation.subtitle_page.unwrap_or(0);
                    self.operation.subtitle_page =
                        Some((current + 1).min(self.operation.subtitle_pages - 1));
                }
            }
            "pv:watched" => self.toggle_preview_watched()?,
            "pause" => {
                self.paused = !self.paused;
                if self.paused {
                    self.preview_audio.pause();
                    self.preview_seek = true;
                    self.preview_view.transport.pause();
                    self.flush_watch();
                } else {
                    let transport = &mut self.preview_view.transport;
                    let previous = transport.position;
                    let resumed = transport.play();
                    // When play restarts a loop, seek the decoder to the exact
                    // mark, even if the paused stream still has frames queued.
                    if let Some((start, _, _)) = transport.loop_spec()
                        .filter(|&(_, end, _)| resumed != previous || self.ms.max(0) as u64 >= end)
                    {
                        self.ms = start as i64;
                        self.preview_seek = true;
                    }
                    if self.preview_seek {
                        if let Some(path) = self.preview_source.clone() {
                            self.preview_stream(path, self.ms.max(0) as u64);
                        }
                    }
                }
            }
            "pv:step_back" | "pv:step_forward" | "pv:compare" | "pv:mark_a" | "pv:mark_b" => {
                self.preview_view_command(key);
            }
            "pv:scrub" | "pv:split" => {}
            "pv:preview_chapter_prev" => {
                self.step_preview_chapter_page(-1)?;
            }
            "pv:preview_chapter_next" => {
                self.step_preview_chapter_page(1)?;
            }
            _ if key.starts_with("pv:preview_chapter:") => {
                let index = key["pv:preview_chapter:".len()..]
                    .parse::<usize>()
                    .map_err(|_| "The chapter preview is not a preview of this set".to_owned())?;
                self.seek_preview_chapter(index)?;
            }
            "copy" => {
                let j = &self.jobs[ii];
                clip(
                    self.win,
                    Some(&format!(
                        "{}\n{}\n{}\n{}",
                        j.title(),
                        j.phase,
                        j.note,
                        j.playable().display()
                    )),
                );
                self.status = "Job details copied.".into()
            }
            "clear_finished" => {
                let cleared = clear_finished_jobs(&mut self.jobs, std::path::Path::new(&self.cfg.dest))?;
                self.hide_saved_in_all = true;
                self.seen.clear();
                self.offset = 0;
                self.mcp.update(&self.jobs);
                self.status = if cleared > 0 {
                    format!("Cleared {cleared} completed job(s). Saved tab reflects your movie folder.")
                } else {
                    "Cleared completed items from All. Saved tab reflects your movie folder.".into()
                };
            }
            "remove_job" => {
                let Some(idx) = self.index() else { return Ok(()) };
                let id = self.jobs[idx].id.clone();
                let title = remove_job_entry(&mut self.jobs, &id, false)?;
                sync_folder_saved(&mut self.jobs, std::path::Path::new(&self.cfg.dest));
                self.seen.clear();
                self.mcp.update(&self.jobs);
                self.status = format!("Removed {title} from queue.");
                self.close();
            }
            "delete_saved_file" => {
                let Some(idx) = self.index() else { return Ok(()) };
                let id = self.jobs[idx].id.clone();
                let path_text = self.jobs[idx].saved.display().to_string();
                if confirm(
                    self.win,
                    &format!("Delete this video file from your library folder?\n\n{path_text}"),
                ) {
                    let title = remove_job_entry(&mut self.jobs, &id, true)?;
                    sync_folder_saved(&mut self.jobs, std::path::Path::new(&self.cfg.dest));
                    self.seen.clear();
                    self.mcp.update(&self.jobs);
                    self.status = format!("Deleted {title}.");
                    self.close();
                }
            }
            "archive" | "restore" => {
                let j = &mut self.jobs[ii];
                if !j.active() && j.phase != "Saved" {
                    j.phase = if key == "archive" {
                        "Archived"
                    } else if j.note.starts_with("Encrypted disc") {
                        "Needs file"
                    } else {
                        "Review"
                    }
                    .into();
                    j.persist()?;
                    self.close()
                }
            }
            "stop" => {
                self.jobs[ii].control(true,false)?;
                self.status = "Stopping after the current operation…".into();
                self.close()
            }
            "earlier" => self.jobs[ii].pick = self.jobs[ii].pick.saturating_sub(1),
            "later" => self.jobs[ii].pick += 1,
            "resync_saved_file" => {
                let p = self.jobs[ii].saved.clone();
                if p.is_file() {
                    self.open_audio_resync(Some(p));
                }
            }
            "duplicate_resync" => {
                let title = clean(&self.title);
                let name = if title.is_empty() {
                    self.jobs[ii].name.clone()
                } else {
                    title
                };
                if let Ok(Some(existing)) =
                    crate::queue::find_existing_copy(std::path::Path::new(&self.cfg.dest), &name)
                {
                    if existing.is_file() {
                        self.open_audio_resync(Some(existing));
                    } else {
                        return Err("Existing item is a folder; open Library → Audio Resync and pick the MP4 inside.".into());
                    }
                } else {
                    return Err("Existing movie file was not found in your movie folder.".into());
                }
            }
            "duplicate_replace" | "duplicate_side_by_side" => {
                if self.cfg != self.edit {
                    return Err("Apply your settings before retrying".into());
                }
                let title = clean(&self.title);
                if title.is_empty() {
                    return Err("Enter a valid movie name".into());
                }
                let mode = if key == "duplicate_replace" {
                    crate::queue::DuplicateResolution::ReplaceExisting
                } else {
                    crate::queue::DuplicateResolution::SaveSideBySide
                };
                let j = &mut self.jobs[ii];
                if !j.active() && j.phase != "Saved" {
                    j.name = title;
                    j.duplicate_resolution = mode;
                    j.manual = Arc::new(AtomicBool::new(false));
                    remember(&j.label, &j.name);
                    j.stop = Arc::new(AtomicBool::new(false));
                    j.paused = Arc::new(AtomicBool::new(false));
                    j.phase = "Scanning".into();
                    j.note = if mode == crate::queue::DuplicateResolution::ReplaceExisting {
                        "Ripping verified replacement (original stays safe until verified)".into()
                    } else {
                        "Saving side-by-side copy alongside existing movie".into()
                    };
                    j.trigger = "retry";
                    j.clone().spawn(self.tx.clone(), self.cfg.clone(), true);
                    self.mcp.update(&self.jobs);
                    self.close();
                    self.tab = 0;
                    self.offset = 0;
                }
            }
            "extras_skip" => {
                let j = &mut self.jobs[ii];
                let review = j.phase == "Extras review";
                j.extras.clear();
                j.extras_failed.clear();
                if review {
                    if j.saved.is_file() {
                        j.phase = "Saved".into();
                        j.note = "Remaining bonus extras skipped.".into();
                    } else {
                        j.phase = "Bonus disc".into();
                        j.note = "Bonus extras skipped.".into();
                    }
                }
                let _ = j.persist();
                self.mcp.update(&self.jobs);
            }
            "extras_save" => {
                if self.cfg != self.edit {
                    return Err("Apply your settings before saving extras".into());
                }
                let mut j = self.jobs[ii].clone();
                if j.extras.is_empty() {
                    return Err("No bonus extras are available to save".into());
                }
                let root = j
                    .drive
                    .as_ref()
                    .map(|d| d.root.clone())
                    .unwrap_or_default();
                if root.as_os_str().is_empty() {
                    return Err("The disc that carried these extras is no longer in the drive".into());
                }
                let dest = std::path::PathBuf::from(&self.cfg.dest);
                let prev_phase = j.phase.clone();
                j.phase = "Bonus extras".into();
                j.note = "Saving the bonus extras…".into();
                j.pct = 0.05;
                let tx = self.tx.clone();
                let base = j.clone();
                std::thread::spawn(move || {
                    let mut out = base.clone();
                    let result = (|| -> crate::disc::R<()> {
                        let scan = crate::bonus_extras::Scan {
                            extras: base.extras.clone(),
                            ..Default::default()
                        };
                        let movie = if !base.name.trim().is_empty() {
                            base.name.clone()
                        } else {
                            crate::bonus_extras::movie_name_from_label(&base.label)
                        };
                        let output = if prev_phase == "Saved" && base.saved.is_file() {
                            base.saved.parent().unwrap_or(&dest).to_path_buf()
                        } else {
                            dest.clone()
                        };
                        let scratch =
                            crate::queue::home().join("cache").join(&base.id).join("extras");
                        let options = crate::bonus_extras::ExportOptions {
                            movie,
                            folder: crate::bonus_extras::configured_folder(),
                            name_template: crate::bonus_extras::configured_name_template(),
                            container: "auto".into(),
                            height: 0,
                            replace: false,
                            titles: vec![],
                        };
                        let export = crate::bonus_extras::export_disc(
                            &root,
                            &output,
                            &scratch,
                            &scan,
                            &options,
                            |f, stage| {
                                let mut p = base.clone();
                                p.phase = "Bonus extras".into();
                                p.pct = f;
                                p.note = stage.to_owned();
                                let _ = tx.send(p);
                                Ok(())
                            },
                        );
                        let _ = std::fs::remove_dir_all(&scratch);
                        let report = export?;
                        if report.saved.is_empty() {
                            return Err("No bonus extras were saved".into());
                        }
                        for s in &report.saved {
                            if let Ok(Some(p)) = crate::library::on_save(&output, &s.path) {
                                let _ = p;
                            }
                        }
                        if !base.saved.is_file() {
                            if let Some(first) = report.saved.first() {
                                out.saved = first.path.clone();
                            }
                        }
                        let mut note = format!("{} bonus extras saved", report.saved.len());
                        if report.duplicates_skipped > 0 {
                            note.push_str(&format!(
                                " · {} duplicate skipped",
                                report.duplicates_skipped
                            ));
                        }
                        if !report.failed.is_empty() {
                            out.extras = crate::bonus_extras::retain_failed_extras(
                                &base.extras,
                                &report.failed,
                            );
                            out.extras_failed = report.failed.clone();
                            out.phase = if prev_phase == "Saved" {
                                "Saved"
                            } else {
                                "Extras review"
                            }
                            .into();
                            out.pct = if prev_phase == "Saved" { 1.0 } else { 0.5 };
                            note.push_str(&format!(
                                " · {} failed: {}",
                                report.failed.len(),
                                crate::bonus_extras::format_failed_extras(&report.failed)
                            ));
                        } else {
                            out.extras.clear();
                            out.extras_failed.clear();
                            out.phase = "Saved".into();
                            out.pct = 1.0;
                        }
                        out.note = note;
                        let _ = out.persist();
                        let _ = tx.send(out);
                        Ok(())
                    })();
                    if let Err(e) = result {
                        let mut back = base.clone();
                        back.phase = if prev_phase == "Saved" {
                            "Saved"
                        } else {
                            "Extras review"
                        }
                        .into();
                        if back.extras.len() == 1 {
                            back.extras_failed = vec![crate::bonus_extras::FailedExtra {
                                title: back.extras[0].title,
                                kind: back.extras[0].kind.clone(),
                                error: e.clone(),
                            }];
                        }
                        back.note = e;
                        let _ = back.persist();
                        let _ = tx.send(back);
                    }
                });
                self.jobs[ii] = j;
                self.mcp.update(&self.jobs);
            }
            "retry" => {
                if self.cfg != self.edit {
                    return Err("Apply your settings before retrying".into());
                }
                let title = clean(&self.title);
                if title.is_empty() {
                    return Err("Enter a valid movie name".into());
                }
                let j = &mut self.jobs[ii];
                if !j.active() && j.phase != "Saved" {
                    j.name = title;
                    if j.phase!="Review" {j.manual=Arc::new(AtomicBool::new(false));}
                    remember(&j.label, &j.name);
                    j.stop = Arc::new(AtomicBool::new(false));
                    j.paused = Arc::new(AtomicBool::new(false));
                    j.phase = "Scanning".into();
                    j.trigger="retry";
                    j.clone().spawn(self.tx.clone(), self.cfg.clone(), true);
                    self.mcp.update(&self.jobs);
                    self.close();
                    self.tab = 0;
                    self.offset = 0
                }
            }
            "prev" => self.offset = self.offset.saturating_sub(1),
            "next" => self.offset += 1,
            "mode0" | "mode1" | "mode2" | "mode3" => {
                self.edit.queen = key=="mode3";
                if (self.edit.queen || key=="mode2") && self.edit.height==0 {self.edit.height=1080;}
                self.edit.detail = key == "mode1";
                self.edit.remote = key == "mode2";
                if self.edit.remote && self.edit.ai.is_empty() {
                    self.page = Page::Connections
                }
            }
            _ if key.starts_with("tab") => {
                self.tab = key[3..].parse().unwrap_or(0);
                self.offset = 0
            }
            "size0" if self.edit.queen || self.edit.remote => {
                return Err("Source size requires Standard or Adaptive. Select 1080p or 4K for this mode.".into());
            }
            _ if key.starts_with("size") => self.edit.height = key[4..].parse().unwrap_or(1080),
            _ if key.starts_with("job") => {
                self.selected = key[3..].into();
                if let Some(i) = self.index() {
                    self.title = self.jobs[i].name.clone();
                    self.all = false;
                    if let Some(v)=self.jobs[i].pending_batch().filter(|_|!self.jobs[i].active()&&self.jobs[i].phase!="Saved"){
                        self.batch_editor(v)
                    }else{self.page = Page::Details}
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn pad_command_label(command: &str) -> &'static str {
        match command {
            "start_capture" => "Record",
            "stop_capture" => "Stop rec",
            "start_stream" => "Stream",
            "stop_stream" => "Stop str",
            "save_replay_clip" => "Save clip",
            "run_playbook" => "Playbook",
            "select_playbook" => "Pick book",
            "select_source" => "Source",
            "select_previous_source" => "Prev src",
            "select_next_source" => "Next src",
            "rescan_sources" => "Rescan",
            "select_codec" => "Codec",
            "set_constant_frame_rate" => "CFR",
            "set_multi_track_audio" => "Multi aud",
            "select_transition" => "Transition",
            _ => "Macro",
        }
    }

    fn persist_capture_studio_widgets(&mut self) {
        if let Err(e) =
            crate::engine_cli::save_capture_studio_widgets(&self.capture_studio, &self.stream_deck)
        {
            self.status = format!("Save widget state error: {e}");
        }
    }

    /// Store the mastering target the widget works with, the way the CLI and
    /// the RPC persist it, so every surface reads the same delivery target.
    fn persist_audio_mastering(&mut self) {
        let target = self.audio_mastering.target().target_loudness;
        let arrangement = self.audio_mastering.arrangement_name();
        let routing = self.audio_mastering.low_frequency_name();
        let format = self.audio_mastering.output_format();
        if let Err(e) =
            crate::engine_cli::save_audio_mastering_target(target, arrangement, routing, format)
        {
            self.status = format!("Save mastering target error: {e}");
        }
    }

    /// Re-apply the persisted mastering target when the capture workspace
    /// opens, so changes made through the CLI or the RPC reach the widget.
    fn reload_audio_mastering_target(&mut self) {
        let (target_lufs, arrangement, low_frequency, format) =
            match crate::engine_cli::load_audio_mastering_target() {
                Ok(values) => values,
                Err(e) => {
                    self.status = format!("Mastering target error: {e}");
                    return;
                }
            };
        let _ = self.audio_mastering.run(
            "set_target_loudness",
            Some(&serde_json::json!({"target_loudness": target_lufs}).to_string()),
        );
        let _ = self.audio_mastering.run(
            "select_arrangement",
            Some(&serde_json::json!({"arrangement": arrangement}).to_string()),
        );
        let _ = self.audio_mastering.run(
            "select_low_frequency",
            Some(&serde_json::json!({"routing": low_frequency}).to_string()),
        );
        let _ = self.audio_mastering.set_output_format(&format);
        self.am_target_buf = target_lufs.to_string();
    }

    fn sync_selected_widget_source(&mut self) {
        let src = self.capture_studio.selected_source().clone();
        if let Some(pos) = self.cap_sources.iter().position(|s| s.label == src.name) {
            self.cap_idx = pos;
        }
        let target = match src.kind {
            crate::capture_studio_widgets::SourceKind::WebPage => {
                Some(self.capture_studio.web_page_url()).filter(|s| !s.trim().is_empty())
            }
            crate::capture_studio_widgets::SourceKind::Slideshow => {
                Some(self.capture_studio.slideshow_deck()).filter(|s| !s.trim().is_empty())
            }
            _ => None,
        };
        let _ = self.mcp.studio_select_widget_source_with_target(
            src.kind.label(),
            &src.name,
            target,
        );
        self.pro_scene_frame_cache.clear();
        self.persist_capture_studio_widgets();
        self.status = format!("Capture source: {}.", src.name);
    }

    fn apply_capture_studio_to_engine_settings(
        &self,
        settings: &mut crate::screen_capture::config::EngineSettings,
    ) -> R<()> {
        let widget_explicit = self
            .studio_settings
            .get_with_origin("capture_studio_widgets")
            .is_ok_and(|(_, o)| o != crate::settings_registry::Origin::BuiltInDefault);
        if !widget_explicit {
            return Ok(());
        }
        let fps = self.capture_studio.frame_rate();
        let kbps = u32::try_from(self.capture_studio.bitrate_kbps())
            .map_err(|_| "Bitrate exceeds the encoder field range".to_owned())?;
        let codec = self.capture_studio.codec().label().to_owned();
        let timing = if self.capture_studio.constant_frame_rate() {
            "cfr"
        } else {
            "vfr"
        }
        .to_owned();
        settings.basic.fps = fps;
        settings.studio.fps = fps;
        settings.basic.video_bitrate_kbps = kbps;
        settings.studio.video_bitrate_kbps = kbps;
        let codec_explicit = !self.edit.extra.capture_codec.trim().is_empty()
            || self.capture_studio.codec() != crate::capture_studio_widgets::VideoCodec::Hevc;
        if codec_explicit {
            settings.basic.video_codec = codec.clone();
            settings.basic.video_codec_explicit = true;
            settings.studio.video_codec = codec;
            settings.studio.video_codec_explicit = true;
        }
        settings.basic.timing = timing.clone();
        settings.studio.timing = timing;
        if self.capture_studio.multi_track_audio() {
            let two = vec![
                crate::screen_capture::config::default_audio_track(),
                crate::screen_capture::config::default_audio_track(),
            ];
            settings.basic.audio_tracks = two.clone();
            settings.studio.audio_tracks = two;
        }
        Ok(())
    }

    fn capture_output_dir(&self) -> PathBuf {
        if !self.cfg.dest.is_empty() {
            let lib = crate::library::Settings::load(std::path::Path::new(&self.cfg.dest));
            if self.cap_is_tv {
                lib.tv
            } else {
                lib.movies
            }
        } else {
            home()
        }
    }

    fn capture_base_name(&self) -> String {
        let raw_title = self.cap_title.trim();
        let safe_title = clean(if raw_title.is_empty() {
            "Stream Capture"
        } else {
            raw_title
        });
        if safe_title.is_empty() {
            "Stream Capture".to_string()
        } else {
            safe_title
        }
    }

    fn start_real_engine_capture(
        &mut self,
        engine_mode: crate::screen_capture::engine::EngineMode,
        mode_label: &str,
    ) -> R<()> {
        let out_dir = self.capture_output_dir();
        fs::create_dir_all(&out_dir).msg()?;
        let base_name = self.capture_base_name();
        let rows = crate::overrides::load_capture_rows();
        let mut settings = capture_engine_settings_from(&rows);
        let _ = crate::overrides::save_capture_rows(&rows);
        crate::screen_capture::settings::promote_extra(&mut settings, &self.edit.extra);
        self.apply_capture_studio_to_engine_settings(&mut settings)?;
        crate::screen_capture::settings::apply_studio(
            &mut settings,
            &crate::engine_cli::runtime_settings()?,
        )?;
        crate::screen_capture::settings::apply_overrides(&mut settings);
        settings.validate()?;
        {
            let mut tray = self.tray_replay.lock().unwrap_or_else(|p| p.into_inner());
            if tray.save_directory().is_none() {
                let dir = self.replay_save_dir();
                let _ = fs::create_dir_all(&dir);
                tray.set_save_directory(dir);
            }
        }
        let started = self.mcp.studio_start_engine_capture(
            engine_mode,
            mode_label,
            &settings,
            &out_dir,
            &base_name,
        );
        self.tray_last_feed = self
            .tray_replay
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .feed_state();
        started?;
        if !self.capture_studio.recording() {
            let _ = self.capture_studio.start_recording();
        }
        crate::capture_studio_widgets::sync_tallies(
            &self.capture_studio,
            &mut self.stream_deck,
        );
        self.status = if settings.automation.start {
            "Waiting for playback or sound.".into()
        } else {
            format!("{mode_label} capture starting.")
        };
        Ok(())
    }

    fn start_real_studio_capture(&mut self) -> R<()> {
        if self.has_active_capture() {
            return Err("A capture is already running".into());
        }
        if !self.cap_region_text.trim().is_empty() || !self.cap_displays.is_empty() {
            self.try_apply_cap_selection()?;
        }
        let widget_explicit = self
            .studio_settings
            .get_with_origin("capture_studio_widgets")
            .is_ok_and(|(_, o)| o != crate::settings_registry::Origin::BuiltInDefault);
        if widget_explicit {
            self.mcp.studio_apply_widget_settings(&self.capture_studio)?;
        }
        let src = self.capture_studio.selected_source().clone();
        let target = match src.kind {
            crate::capture_studio_widgets::SourceKind::WebPage => {
                Some(self.capture_studio.web_page_url()).filter(|s| !s.trim().is_empty())
            }
            crate::capture_studio_widgets::SourceKind::Slideshow => {
                Some(self.capture_studio.slideshow_deck()).filter(|s| !s.trim().is_empty())
            }
            _ => None,
        };
        self.mcp.studio_select_widget_source_with_target(
            src.kind.label(),
            &src.name,
            target,
        )?;
        self.start_real_engine_capture(
            crate::screen_capture::engine::EngineMode::Studio,
            "Studio",
        )
    }

    fn stop_real_capture(&mut self) {
        let stopped = self.mcp.studio_capture_stop();
        let _ = self.apply_stopped_capture_outcome(stopped, true);
    }

    fn reconcile_finished_capture(&mut self, expected_id: u64, engine_only: bool) -> bool {
        let stopped = self
            .mcp
            .studio_capture_stop_finished(Some(expected_id), engine_only);
        self.apply_stopped_capture_outcome(stopped, false)
    }

    fn apply_stopped_capture_outcome(
        &mut self,
        stopped: R<Option<crate::screen_capture::engine::CaptureSummary>>,
        report_missing: bool,
    ) -> bool {
        if matches!(stopped, Ok(None)) && !report_missing {
            return false;
        }
        self.tray_last_feed = self
            .tray_replay
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .feed_state();
        if let Ok((packets, bytes)) = self.mcp.replay_stats() {
            self.capture_studio.set_retained(packets, bytes);
            self.stream_deck.set_retained(packets, bytes);
        }
        match stopped {
            Ok(Some(summary)) => {
                if self.capture_studio.recording() {
                    let _ = self.capture_studio.stop_recording();
                }
                crate::capture_studio_widgets::sync_tallies(
                    &self.capture_studio,
                    &mut self.stream_deck,
                );
                let title = {
                    let t = self.cap_title.trim();
                    if t.is_empty() {
                        "Stream Capture".to_string()
                    } else {
                        t.to_string()
                    }
                };
                let warning_note = if summary.warnings.is_empty() {
                    String::new()
                } else {
                    format!("; {}", summary.warnings.join("; "))
                };
                let mut j = Job::new(summary.output.clone(), None);
                j.name = title;
                j.phase = "Saved".into();
                j.pct = 1.0;
                j.saved = summary.output.clone();
                j.note = format!(
                    "Stream capture ({} frames, {:.1}s, {}){}",
                    summary.frames,
                    summary.duration_ms as f64 / 1000.0,
                    summary.backend,
                    warning_note
                );
                let _ = j.persist();
                self.jobs.insert(0, j);
                self.status = format!(
                    "Saved capture {} ({} frames, {:.1}s){}",
                    summary.output.display(),
                    summary.frames,
                    summary.duration_ms as f64 / 1000.0,
                    warning_note
                );
                if self.studio_settings.get_bool("capture.clean_copy").unwrap_or(false) {
                    self.status.push_str("  ·  Checking for ad breaks");
                    let tx = self.tx.clone();
                    let mut saved = self.jobs[0].clone();
                    let output = summary.output.clone();
                    std::thread::spawn(move || {
                        match crate::ad_breaks::capture_copy(&output) {
                            Ok(copy) => {
                                let path = PathBuf::from(copy["output"].as_str().unwrap_or_default());
                                let mut clean = Job::new(path.clone(), None);
                                clean.name = format!("{} (clean copy)", saved.name);
                                clean.phase = "Saved".into();
                                clean.saved = path;
                                clean.pct = 1.0;
                                clean.note = format!(
                                    "Ad breaks removed  ·  {}",
                                    copy["cuts"].as_array().map_or(0, Vec::len)
                                );
                                let _ = clean.persist();
                                let _ = tx.send(clean);
                            }
                            Err(error) => {
                                saved.note.push_str(&format!("  ·  Clean copy failed: {error}"));
                                let _ = saved.persist();
                                let _ = tx.send(saved);
                            }
                        }
                    });
                }
                true
            }
            Err(e) => {
                if self.capture_studio.recording() {
                    let _ = self.capture_studio.stop_recording();
                }
                crate::capture_studio_widgets::sync_tallies(
                    &self.capture_studio,
                    &mut self.stream_deck,
                );
                self.status = self.recording_error(&e);
                true
            }
            Ok(None) => {
                if self.capture_studio.recording() {
                    let _ = self.capture_studio.stop_recording();
                    crate::capture_studio_widgets::sync_tallies(
                        &self.capture_studio,
                        &mut self.stream_deck,
                    );
                    self.status = "No live capture was running.".into();
                }
                false
            }
        }
    }

    fn start_real_stream(&mut self) {
        if let Err(e) = self.mcp.studio_apply_widget_settings(&self.capture_studio) {
            self.status = format!("Stream error: {e}");
            return;
        }
        let src = self.capture_studio.selected_source().clone();
        let target = match src.kind {
            crate::capture_studio_widgets::SourceKind::WebPage => {
                Some(self.capture_studio.web_page_url()).filter(|s| !s.trim().is_empty())
            }
            crate::capture_studio_widgets::SourceKind::Slideshow => {
                Some(self.capture_studio.slideshow_deck()).filter(|s| !s.trim().is_empty())
            }
            _ => None,
        };
        if let Err(e) = self.mcp.studio_select_widget_source_with_target(
            src.kind.label(),
            &src.name,
            target,
        ) {
            self.status = format!("Stream error: {e}");
            return;
        }
        let endpoint = Some(self.edit.extra.capture_stream.trim()).filter(|s| !s.is_empty());
        match self.mcp.studio_stream_start(endpoint) {
            Ok(val) => {
                if !self.capture_studio.streaming() {
                    let _ = self.capture_studio.start_streaming();
                }
                crate::capture_studio_widgets::sync_tallies(
                    &self.capture_studio,
                    &mut self.stream_deck,
                );
                let name = val["name"].as_str().unwrap_or("stream");
                self.status = format!("Streaming ({name}).");
            }
            Err(e) => {
                self.status = format!("Stream error: {e}");
            }
        }
    }

    fn stream_stop_status(receipt: &serde_json::Value) -> String {
        let frames = receipt["frames"].as_u64().unwrap_or(0);
        let mut status = format!("Stream stopped ({frames} frames).");
        for result in [receipt, &receipt["recording_stopped"]] {
            if let Some(warnings) = result["warnings"].as_array() {
                for warning in warnings.iter().filter_map(serde_json::Value::as_str) {
                    status.push(' ');
                    status.push_str(warning);
                }
            }
            if let Some(path) = result["chapters_sidecar"].as_str() {
                status.push_str(&format!(" Chapters saved to {path}."));
            }
        }
        status
    }

    fn stop_real_stream(&mut self) {
        match self.mcp.studio_stream_stop() {
            Ok(val) => {
                if self.capture_studio.streaming() {
                    let _ = self.capture_studio.stop_streaming();
                }
                crate::capture_studio_widgets::sync_tallies(
                    &self.capture_studio,
                    &mut self.stream_deck,
                );
                self.status = Self::stream_stop_status(&val);
            }
            Err(e) => {
                if self.capture_studio.streaming() {
                    let _ = self.capture_studio.stop_streaming();
                }
                crate::capture_studio_widgets::sync_tallies(
                    &self.capture_studio,
                    &mut self.stream_deck,
                );
                self.status = format!("Stream error: {e}");
            }
        }
    }

    fn save_real_replay_clip(&mut self, window_seconds: u32) {
        if window_seconds == 0 {
            self.status = "Replay save failed: clip window must be at least one second.".into();
            return;
        }
        if let Ok((packets, bytes)) = self.mcp.replay_stats() {
            self.capture_studio.set_retained(packets, bytes);
            self.stream_deck.set_retained(packets, bytes);
        }
        match self.mcp.replay_save(u64::from(window_seconds), None) {
            Ok(val) => {
                let saved = val["saved"].as_str().map(str::to_owned);
                let requested_seconds = val["requested_duration_seconds"]
                    .as_u64()
                    .and_then(|s| u32::try_from(s).ok())
                    .unwrap_or(window_seconds);
                let duration_ms = val["duration_ms"].as_u64();
                let packet_count = val["packet_count"].as_u64().unwrap_or(0);
                let byte_count = val["byte_count"].as_u64().unwrap_or(0);
                let retention_grown = val["retention_grown"].as_bool().unwrap_or(false);
                let receipt = crate::capture_studio_widgets::ClipReceipt {
                    requested_seconds,
                    duration_ms,
                    retention_grown,
                    packet_count,
                    byte_count,
                    empty: packet_count == 0,
                    saved_path: saved.clone(),
                };
                self.capture_studio.record_clip(receipt.clone());
                self.stream_deck.record_clip(receipt);
                self.status = match duration_ms {
                    Some(ms) => format!(
                        "Replay clip saved ({}, req {} s, {} packets, {} bytes): {}",
                        crate::capture_studio_widgets::format_clip_duration_ms(ms),
                        requested_seconds,
                        packet_count,
                        byte_count,
                        saved.as_deref().unwrap_or("replay clip")
                    ),
                    None => format!(
                        "Replay clip saved (req {} s, {} packets, {} bytes): {}",
                        requested_seconds,
                        packet_count,
                        byte_count,
                        saved.as_deref().unwrap_or("replay clip")
                    ),
                };
            }
            Err(e) => {
                self.status = format!("Replay save failed: {e}");
            }
        }
    }

    fn run_real_playbook(&mut self, name: &str) {
        match self.mcp.studio_playbook_run(name) {
            Ok(val) => {
                let actions = val["actions_run"].as_u64().unwrap_or(0);
                self.status = format!("Playbook '{name}' ran ({actions} actions).");
            }
            Err(e) => {
                self.status = format!("Playbook error: {e}");
            }
        }
    }

    fn execute_forwarded_pad_command(&mut self, command: &str) {
        match command {
            "start_capture" => {
                if let Err(e) = self.start_real_studio_capture() {
                    self.status = format!("Capture error: {e}");
                }
            }
            "stop_capture" => self.stop_real_capture(),
            "start_stream" => self.start_real_stream(),
            "stop_stream" => self.stop_real_stream(),
            "select_next_source" | "select_source" => {
                let _ = self.action("cs_src_next");
            }
            "select_previous_source" => {
                let _ = self.action("cs_src_prev");
            }
            "rescan_sources" => {
                let _ = self.action("cs_rescan");
            }
            "set_constant_frame_rate" => {
                let _ = self.action("cs_cfr");
            }
            "set_multi_track_audio" => {
                let _ = self.action("cs_multi");
            }
            "select_codec" => {
                let next = match self.capture_studio.codec() {
                    crate::capture_studio_widgets::VideoCodec::H264 => "cs_codec:hevc",
                    crate::capture_studio_widgets::VideoCodec::Hevc => "cs_codec:av1",
                    crate::capture_studio_widgets::VideoCodec::Av1 => "cs_codec:h264",
                };
                let _ = self.action(next);
            }
            "select_transition" => {
                let next = match self.capture_studio.transition() {
                    crate::capture_studio_widgets::SceneTransition::Cut => {
                        "cs_transition:fade"
                    }
                    crate::capture_studio_widgets::SceneTransition::Fade => {
                        "cs_transition:swipe"
                    }
                    crate::capture_studio_widgets::SceneTransition::Swipe => {
                        "cs_transition:luma_wipe"
                    }
                    crate::capture_studio_widgets::SceneTransition::LumaWipe => "cs_transition:slide",
                    crate::capture_studio_widgets::SceneTransition::Slide => "cs_transition:fade_to_color",
                    crate::capture_studio_widgets::SceneTransition::FadeToColor => "cs_transition:stinger",
                    crate::capture_studio_widgets::SceneTransition::Stinger => "cs_transition:cut",
                };
                let _ = self.action(next);
            }
            other => {
                self.status = format!("Unsupported macro command: {other}.");
            }
        }
    }
}

/// The capture engine settings the product runs with.
///
/// The cap.* rows now persist in the unified settings file. When it carries
/// none, the legacy capture-settings file - read-only - is read for
/// migration, so an install that saved its choices before the fold keeps
/// them.
fn capture_engine_settings() -> crate::screen_capture::config::EngineSettings {
    capture_engine_settings_from(&crate::overrides::load_capture_rows())
}

/// Build engine settings from cap.* rows. The parse mirrors the capture
/// engine's own file format: trimmed keys and values, the same truthy
/// words, focus names and encoder names. A configured value passes through
/// unchanged; no artificial ceiling or floor is applied here.
fn capture_engine_settings_from(
    rows: &[(String, String)],
) -> crate::screen_capture::config::EngineSettings {
    use crate::screen_capture::config::{EncoderPreference, EngineSettings, MonitorFocus};
    let mut out = EngineSettings::default();
    for (k, v) in rows {
        let v = v.trim();
        match k.trim() {
            "cap.ai" => out.ai_enabled = capture_row_truthy(v),
            "cap.basic.auto_start" => out.basic.auto_start = capture_row_truthy(v),
            "cap.basic.auto_stop" => out.basic.auto_stop = capture_row_truthy(v),
            "cap.basic.auto_crop" => out.basic.auto_crop = capture_row_truthy(v),
            "cap.basic.inpaint_overlays" => out.basic.inpaint_overlays = capture_row_truthy(v),
            "cap.basic.keep_screen_awake" => out.basic.keep_screen_awake = capture_row_truthy(v),
            "cap.basic.suppress_hotkeys" => out.basic.suppress_hotkeys = capture_row_truthy(v),
            "cap.basic.focus" => out.basic.focus = MonitorFocus::parse(v),
            "cap.basic.fps" => out.basic.fps = v.parse().unwrap_or(out.basic.fps),
            "cap.basic.motion_threshold" => {
                out.basic.motion_threshold = v.parse().unwrap_or(out.basic.motion_threshold)
            }
            "cap.basic.black_luma" => out.basic.black_luma = v.parse().unwrap_or(out.basic.black_luma),
            "cap.basic.min_area" => {
                if let Ok(f) = v.parse::<f32>() {
                    out.basic.min_area_fraction = f;
                }
            }
            "cap.basic.silent_seconds" => {
                out.basic.silent_seconds = v.parse().unwrap_or(out.basic.silent_seconds)
            }
            "cap.basic.max_minutes" => out.basic.max_minutes = v.parse().unwrap_or(out.basic.max_minutes),
            "cap.basic.upscale" => out.basic.upscale_target = v.parse().ok(),
            "cap.adv.fps" => out.studio.fps = v.parse().unwrap_or(out.studio.fps),
            "cap.adv.record" => out.studio.record = capture_row_truthy(v),
            "cap.adv.endpoint" => out.studio.stream_endpoint = v.to_owned(),
            "cap.adv.encoder" => {
                out.studio.encoder = match v.trim() {
                    "software" => EncoderPreference::Software,
                    "hardware" => EncoderPreference::Hardware,
                    _ => EncoderPreference::Auto,
                }
            }
            "cap.adv.video_kbps" => {
                out.studio.video_bitrate_kbps = v.parse().unwrap_or(out.studio.video_bitrate_kbps)
            }
            "cap.adv.audio_kbps" => {
                out.studio.audio_bitrate_kbps = v.parse().unwrap_or(out.studio.audio_bitrate_kbps)
            }
            "cap.adv.output_height" => {
                out.studio.output_height = v.parse().unwrap_or(out.studio.output_height)
            }
            "cap.adv.upscale" => out.studio.upscale_target = v.parse().ok(),
            "cap.adv.camera_effects" => out.studio.camera_effects = capture_row_truthy(v),
            "cap.adv.mic_effects" => out.studio.mic_effects = capture_row_truthy(v),
            "cap.adv.sdi_device" => out.studio.sdi_device = v.to_owned(),
            "cap.adv.sdi_key_device" => out.studio.sdi_key_device = v.to_owned(),
            "cap.adv.sdi_input_format" => out.studio.sdi_input_format = v.to_owned(),
            "cap.adv.sdi_timecode" => out.studio.sdi_timecode = capture_row_truthy(v),
            "cap.adv.sdi_timecode_source" => out.studio.sdi_timecode_source = v.to_owned(),
            "cap.adv.sdi_timecode_drop_frame" => out.studio.sdi_timecode_drop_frame = v.to_owned(),
            "cap.adv.sdi_key_fill" => out.studio.sdi_key_fill = capture_row_truthy(v),
            "cap.adv.sdi_key_fill_mode" => out.studio.sdi_key_fill_mode = v.to_owned(),
            "cap.adv.sdi_audio_channels" => out.studio.sdi_audio_channels = v.to_owned(),
            "cap.adv.sdi_fixture_path" => out.studio.sdi_fixture_path = v.to_owned(),
            "cap.adv.sdi_key_fixture_path" => out.studio.sdi_key_fixture_path = v.to_owned(),
            "cap.adv.sdi_workers" => {
                out.studio.sdi_workers = v.parse().unwrap_or(out.studio.sdi_workers)
            }
            "cap.adv.sdi_yolo" => out.studio.sdi_yolo = capture_row_truthy(v),
            "cap.adv.sdi_key_fill_max_skew_ms" => {
                out.studio.sdi_key_fill_max_skew_ms =
                    v.parse().unwrap_or(out.studio.sdi_key_fill_max_skew_ms)
            }
            "cap.adv.sdi_key_fill_sync_policy" => {
                out.studio.sdi_key_fill_sync_policy = v.to_owned()
            }
            _ => {}
        }
    }
    out
}

/// The truthy words the capture engine's own file format accepts.
fn capture_row_truthy(v: &str) -> bool {
    v == "true" || v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("yes")
}
