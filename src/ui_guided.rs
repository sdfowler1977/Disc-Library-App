// Shared by the Standard capture pane and Professional toolbar.
impl App {
    const AUTOMATION: [(&'static str, &'static str); 6] = [
        ("capture.auto_grab", "Auto grab"),
        ("capture.auto_crop", "Trim bars"),
        ("capture.auto_upscale", "Upscale"),
        ("capture.auto_start", "Auto-start"),
        ("capture.auto_levels", "Level sound"),
        ("capture.auto_calculate", "Auto quality"),
    ];
    fn automation_selected(&self) -> bool {
        Self::AUTOMATION
            .iter()
            .any(|(key, _)| self.studio_settings.get_bool(key).unwrap_or(false))
    }

    fn draw_automation(&mut self, c: &mut Canvas, x: i32, y: i32, w: i32, columns: i32) {
        let width = (w + 6) / columns;
        for (i, (key, label)) in Self::AUTOMATION.into_iter().enumerate() {
            let enabled = self.studio_settings.get_bool(key).unwrap_or(false);
            let col = i as i32 % columns;
            let row = i as i32 / columns;
            self.btn(
                c,
                x + col * width,
                y + row * 32,
                width - 6,
                26,
                &format!("cfg:toggle:{key}"),
                &format!("{label} · {}", if enabled { "On" } else { "Off" }),
                if enabled { 2 } else { 0 },
            );
        }
    }

    fn draw_guided(&mut self, c: &mut Canvas, x: i32, y: i32, w: i32, h: i32) {
        let top = c.dock_pane(x, y, w, h, "STANDARD AUTO", "LOCAL COPY", CYAN);
        let left = x + 12;
        let width = w - 24;
        if self.guided_job.is_some() {
            c.txt(
                left,
                top + 28,
                width,
                "Saving your recording",
                18,
                true,
                WHITE,
            );
            c.txt(
                left,
                top + 60,
                width,
                "Keep the source connected until copying finishes.",
                13,
                false,
                SOFT,
            );
            return;
        }
        if let Some(capture) = self.active_capture() {
            let waiting = capture.frames == 0;
            c.txt(
                left,
                top + 22,
                width,
                if waiting {
                    "Ready when you are"
                } else {
                    "Recording"
                },
                18,
                true,
                WHITE,
            );
            c.txt(
                left,
                top + 56,
                width,
                if waiting {
                    "Start playing or speaking to begin."
                } else {
                    "Stop when you are ready to save."
                },
                13,
                false,
                SOFT,
            );
            self.btn(
                c,
                left,
                top + 104,
                width,
                38,
                "capture_toggle",
                if waiting { "Cancel" } else { "Stop and save" },
                4,
            );
            return;
        }
        let source = self
            .guided_source
            .as_ref()
            .and_then(|p| p.file_name())
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "Find a DVD or tape automatically".into());
        c.txt(left, top + 10, width - 110, &source, 12, false, SOFT);
        self.btn(
            c,
            left + width - 104,
            top + 5,
            104,
            25,
            "guided:source",
            if self.guided_source.is_some() {
                "Find for me"
            } else {
                "Choose file"
            },
            0,
        );
        self.btn(
            c,
            left,
            top + 37,
            width,
            36,
            "guided:digitize",
            "Save a VHS tape or DVD",
            1,
        );
        c.txt(
            left,
            top + 83,
            width,
            "Clearer picture and sound. Your original stays safe.",
            12,
            false,
            SOFT,
        );
        self.btn(
            c,
            left,
            top + 110,
            width,
            36,
            "guided:record",
            "Record a game, podcast or stream",
            2,
        );
        let wait = self
            .studio_settings
            .get_bool("capture.auto_start")
            .unwrap_or(true);
        c.txt(
            left,
            top + 160,
            width - 106,
            if wait {
                "Starts with playback or speech."
            } else {
                "Starts right away."
            },
            12,
            false,
            SOFT,
        );
        self.btn(
            c,
            left + width - 104,
            top + 154,
            104,
            28,
            "guided:details",
            "Manual setup",
            0,
        );
    }

    fn guided_action(&mut self, action: &str) -> R<()> {
        use crate::guided::{Request, Workflow};
        if self.has_active_capture() || self.guided_job.is_some() {
            return Err("A recording is already in progress.".into());
        }
        let workflow = match action {
            "source" => {
                if self.guided_source.take().is_none() {
                    self.guided_source =
                        pick(self.win, false, "Choose a tape recording or DVD title");
                }
                return Ok(());
            }
            "details" => {
                self.capture_details = !self.capture_details;
                return Ok(());
            }
            "digitize" => Workflow::Digitize,
            "record" => Workflow::Record,
            _ => return Err("Unknown recording choice.".into()),
        };
        if matches!(workflow, Workflow::Record)
            && !self
                .studio_settings
                .get_bool("capture.auto_grab")
                .unwrap_or(true)
        {
            self.try_apply_cap_selection()?;
        }
        let request = Request {
            workflow,
            source: matches!(workflow, Workflow::Digitize)
                .then(|| self.guided_source.clone())
                .flatten(),
            directory: Some(self.capture_output_dir()),
        };
        let plan = request.resolve(self.studio_settings.clone())?;
        if plan.live() {
            self.mcp.studio_start_guided_plan(&plan)?;
            if !self.capture_studio.recording() {
                let _ = self.capture_studio.start_recording();
            }
            crate::capture_studio_widgets::sync_tallies(
                &self.capture_studio,
                &mut self.stream_deck,
            );
            self.status = "Preparing your recording.".into();
        } else {
            let (tx, rx) = mpsc::channel();
            self.guided_job = Some(rx);
            self.status = "Saving your recording.".into();
            thread::spawn(move || {
                let _ = tx.send(plan.archive());
            });
        }
        Ok(())
    }

    fn recording_error(&self, error: &str) -> String {
        if !self.is_professional() && !self.capture_details {
            if error.contains("before recording began") {
                return "Cancelled before recording began. No file was saved.".into();
            }
            let lower = error.to_lowercase();
            if [
                "codec",
                "bitrate",
                "compression",
                "encoder",
                "decoder",
                "h.264",
                "hevc",
                "aac",
                "ac-3",
                "mpeg",
            ]
            .iter()
            .any(|term| lower.contains(term))
            {
                return "Could not save this recording. Check that the picture and sound play, then try again.".into();
            }
        }
        format!("Could not save your recording. {error}")
    }

    fn poll_guided(&mut self) -> bool {
        if let Some(cap) = self
            .capture_snapshot()
            .filter(|cap| cap.is_engine && cap.finished)
        {
            #[cfg(test)]
            if let Some(hook) = self.test_before_guided_reconcile_stop.take() {
                hook();
            }
            if self.reconcile_finished_capture(cap.id, true) {
                return true;
            }
        }
        let Some(rx) = &self.guided_job else {
            return false;
        };
        let result = match rx.try_recv() {
            Ok(result) => result,
            Err(mpsc::TryRecvError::Empty) => return false,
            Err(mpsc::TryRecvError::Disconnected) => Err("The recording was interrupted.".into()),
        };
        self.guided_job = None;
        self.status = match result {
            Ok(saved) => {
                let path = PathBuf::from(saved["output"].as_str().unwrap_or_default());
                let mut job = Job::new(path.clone(), None);
                job.phase = "Saved".into();
                job.pct = 1.0;
                job.saved = path.clone();
                // DVD jobs already have a persisted queue receipt.
                if saved["source_kind"] != "dvd" {
                    let _ = job.persist();
                }
                if !self.jobs.iter().any(|j| j.saved == path) {
                    self.jobs.insert(0, job);
                }
                format!("Saved {}", path.display())
            }
            Err(e) => self.recording_error(&e),
        };
        true
    }
}
