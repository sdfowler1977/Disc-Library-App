// Run the source check before selecting any enhancement, including external
// workers and cached renders. Probe a decoded frame, never a filename.
fn frame_profile(log: &str) -> R<Record> {
    let val = |field: &str| {
        log.lines()
            .filter(|l| l.starts_with("[Parsed_showinfo_"))
            .flat_map(str::split_ascii_whitespace)
            .find_map(|v| v.strip_prefix(field).filter(|v| !v.is_empty()))
    };
    let (w, h) = val("s:")
        .and_then(|v| v.split_once('x'))
        .and_then(|(w, h)| Some((w.parse::<u32>().ok()?, h.parse::<u32>().ok()?)))
        .ok_or("Missing decoded source size")?;
    if w == 0 || h == 0 {
        return Err("Invalid decoded dimensions".into());
    }
    let trc = val("color_trc:").unwrap_or("unknown");
    let fmt = val("fmt:").unwrap_or("unknown");
    let hdr = matches!(trc, "smpte2084" | "arib-std-b67")
        || val("color_primaries:") == Some("bt2020")
        || val("color_space:").is_some_and(|s| s.starts_with("bt2020"))
        || log.contains("DOVI configuration record");
    let stream = |tag: &str| {
        log.lines()
            .filter(|l| l.trim_start().starts_with("Stream #0:") && !l.contains("attached pic"))
            .find_map(|l| {
                l.split_once(tag)
                    .and_then(|(_, r)| r.split_ascii_whitespace().next())
            })
            .unwrap_or("")
            .trim_end_matches(',')
    };
    let duration = log
        .lines()
        .find_map(|l| l.trim().strip_prefix("Duration: "))
        .and_then(|s| {
            let mut parts = s.split(',').next()?.split(':');
            let h = parts.next()?.parse::<f64>().ok()?;
            let m = parts.next()?.parse::<f64>().ok()?;
            let sec = parts.next()?.parse::<f64>().ok()?;
            Some(3600. * h + 60. * m + sec)
        })
        .filter(|n| *n > 0. && n.is_finite());
    let pair = |s: Option<&str>| {
        s.and_then(|s| s.split_once('/'))
            .and_then(|(a, b)| Some([a.parse::<u32>().ok()?, b.parse::<u32>().ok()?]))
    };
    let input = log.split("Stream mapping:").next().unwrap_or(log);
    let audio = input
        .lines()
        .filter(|l| l.trim_start().starts_with("Stream #0:") && l.contains("Audio: "))
        .count();
    let subs = input
        .lines()
        .filter(|l| l.trim_start().starts_with("Stream #0:") && l.contains("Subtitle: "))
        .count();
    Ok(
        serde_json::json!({"width":w,"height":h,"video":stream("Video: "),"audio":stream("Audio: "),"audio_tracks":audio,"subtitles":subs,"duration":duration,"hdr":hdr,"transfer":trc,"primaries":val("color_primaries:"),"space":val("color_space:"),"range":val("color_range:"),"format":fmt,"frame_rate":pair(val("frame_rate:").or_else(||log.lines().find_map(|l|l.split_once("frame_rate: ").map(|(_,v)|v.trim())))),"pixel_aspect":pair(val("sar:")),"interlaced":matches!(val("i:"),Some("T"|"B"))}),
    )
}
pub(crate) fn source_metadata(path: &Path) -> R<Record> {
    let ff = program("DISC_FFMPEG")?;
    let probe = crate::restoration::command(&ff)
        .args([
            "-v",
            "info",
            "-hide_banner",
            "-protocol_whitelist",
            "file,pipe",
            "-i",
        ])
        .arg(path)
        .args([
            "-map",
            "0:V:0",
            "-an",
            "-vf",
            "showinfo",
            "-frames:v",
            "1",
            "-f",
            "null",
            "-",
        ])
        .output()
        .msg()?;
    if !probe.status.success() {
        return Err("Unable to decode a source picture. Original preserved.".into());
    }
    frame_profile(&String::from_utf8_lossy(&probe.stderr))
}
fn keep_original(profile: &Record, height: u32, queen: bool) -> bool {
    let w = profile["width"].as_u64().unwrap_or(0);
    let h = profile["height"].as_u64().unwrap_or(0);
    let max = if height == 0 { 2160 } else { height as u64 };
    let fmt = profile["format"].as_str().unwrap_or("");
    profile["hdr"] == true
        || w >= 3840
        || h >= 2160
        || w > max * 16 / 9
        || h > max
        || ["10le", "12le", "14le", "16le", "10be", "12be"]
            .iter()
            .any(|end| fmt.ends_with(end))
        || (queen && profile["interlaced"] != true && (w >= 1920 || h >= 1080))
}
fn preserved_tracks(src: &Record, out: &Record) -> bool {
    [
        "width",
        "height",
        "video",
        "audio",
        "audio_tracks",
        "subtitles",
        "hdr",
        "transfer",
        "primaries",
        "space",
        "range",
        "frame_rate",
        "interlaced",
        "format",
        "pixel_aspect",
    ]
    .iter()
    .all(|k| src[*k] == out[*k])
        && src["duration"]
            .as_f64()
            .zip(out["duration"].as_f64())
            .is_some_and(|(a, b)| (a - b).abs() < 1.5)
}
impl Job {
    fn preserve_source(&mut self, tx: &Sender<Job>, cfg: &Config, dir: &Path) -> R<bool> {
        let Ok(ff) = program("DISC_FFMPEG") else {
            let i = media::probe(&self.ready)?;
            if i.size.0 >= 1920
                || i.size.1 >= 1080
                || cfg.height > 0 && media::target(&i, cfg.height)?.1 < i.size.1
            {
                return Err("Source preservation needs the configured video engine".into());
            }
            return Ok(false);
        };
        self.event(
            tx,
            "Checking",
            0.,
            "Checking source resolution and dynamic range",
        );
        let source = source_metadata(&self.ready)?;
        let original = keep_original(&source, cfg.height, cfg.queen);
        save(
            &dir.join("source-profile.json"),
            &serde_json::json!({"source":source,"preserve":original,"requested_height":cfg.height})
                .to_string(),
        )?;
        if !original {
            return Ok(false);
        }
        let duration = source["duration"]
            .as_f64()
            .ok_or("Unknown source duration. Original preserved.")?;
        if self.expected > 0
            && (duration - self.expected as f64).abs() > 5.0f64.max(duration * 0.02)
        {
            return Err("Source duration differs from the selected program".into());
        }
        if source["audio_tracks"] == 0 {
            return Err("No source audio. Original preserved.".into());
        }
        let label = format!(
            "{} × {}{}  ·  Original video  ·  AI skipped",
            source["width"],
            source["height"],
            if source["hdr"] == true {
                "  HDR / wide color"
            } else {
                ""
            }
        );
        let input = self.ready.clone();
        let direct = input
            .extension()
            .is_some_and(|v| v.eq_ignore_ascii_case("mp4"));
        let local = dir.join(format!("preserve-{}.mp4", id()));
        let result = (|| -> R<()> {
            if !direct {
                reserve(dir, input.metadata().msg()?.len())?;
                self.event(
                    tx,
                    "Converting",
                    0.,
                    "Keeping original video and audio in MP4",
                );
                let mut cmd = crate::restoration::command(&ff);
                let progress = dir.join("remux.txt");
                cmd.arg("-progress")
                    .arg(&progress)
                    .args(["-protocol_whitelist", "file,pipe", "-i"])
                    .arg(&input)
                    .args([
                        "-map",
                        "0:V:0",
                        "-map",
                        "0:a",
                        "-map",
                        "0:s?",
                        "-map_chapters",
                        "0",
                        "-c",
                        "copy",
                        "-movflags",
                        "+faststart",
                    ])
                    .arg(&local);
                crate::quality::run(
                    &mut cmd,
                    &dir.join("remux.log"),
                    &progress,
                    duration as f32,
                    |f| {
                        self.check()?;
                        self.event(
                            tx,
                            "Converting",
                            f,
                            "Copying original tracks without encoding",
                        );
                        Ok(())
                    },
                )
                .map_err(|e| {
                    if self.check().is_err() {
                        e
                    } else {
                        format!("Cannot preserve these tracks in MP4. Original preserved. {e}")
                    }
                })?;
                if !preserved_tracks(&source, &source_metadata(&local)?) {
                    return Err("Track or picture metadata changed. Original preserved.".into());
                }
            }
            let output = if direct { &input } else { &local };
            self.check()?;
            self.event(tx, "Verifying", 0., "Checking original video and audio");
            let progress = dir.join("source-decode.txt");
            let _ = fs::remove_file(&progress);
            let mut cmd = crate::restoration::command(&ff);
            cmd.arg("-progress")
                .arg(&progress)
                .args(["-protocol_whitelist", "file,pipe", "-i"])
                .arg(output)
                .args([
                    "-map",
                    "0:V:0",
                    "-map",
                    "0:a",
                    "-fps_mode",
                    "passthrough",
                    "-f",
                    "null",
                    "-",
                ]);
            crate::quality::run(
                &mut cmd,
                &dir.join("source-decode.log"),
                &progress,
                duration as f32,
                |f| {
                    self.check()?;
                    self.event(tx, "Verifying", f, "Checking original video and audio");
                    Ok(())
                },
            )?;
            let frames = crate::quality::count(&progress)?;
            let elapsed = fs::read_to_string(&progress)
                .msg()?
                .lines()
                .rev()
                .find_map(|l| l.strip_prefix("out_time_us=")?.parse::<u64>().ok())
                .ok_or("Missing end of original video")?;
            if (elapsed as f64 / 1e6 - duration).abs() > 1.5 {
                return Err("Original video duration check failed".into());
            }
            save(&dir.join("preserved.json"),&serde_json::json!({"source":source,"frames":frames,"copy":direct,"bytes":output.metadata().msg()?.len()}).to_string())?;
            self.check()?;
            self.deliver(tx, cfg, output, &label)
        })();
        if !direct {
            let _ = fs::remove_file(local);
        }
        result.map(|_| true)
    }
}
