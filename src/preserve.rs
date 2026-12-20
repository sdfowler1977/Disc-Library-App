// Run the source check before selecting any enhancement, including external
// workers and cached renders. Probe a decoded frame, never a filename.
/// Read what a source holds, from the container and the stream headers.
///
/// The picture size, the codecs, the number of sound tracks and subtitles,
/// the length and the dynamic range are all read from the file itself, so no
/// external program is started and no format is refused by name.
pub(crate) fn source_metadata(path: &Path) -> R<Record> {
    let profile = crate::media_pipeline::profile::profile(path)?;
    let pair = |value: Option<(u32, u32)>| match value {
        Some((a, b)) => serde_json::json!([a, b]),
        None => serde_json::Value::Null,
    };
    Ok(serde_json::json!({
        "width":profile.width,
        "height":profile.height,
        "video":profile.video,
        "audio":profile.audio,
        "audio_tracks":profile.audio_tracks,
        "subtitles":profile.subtitles,
        "duration":profile.duration,
        "hdr":profile.colour.hdr(),
        "transfer":profile.colour.transfer,
        "primaries":profile.colour.primaries,
        "space":profile.colour.space,
        "range":profile.colour.range,
        "format":profile.format,
        "frame_rate":pair(profile.frame_rate),
        "pixel_aspect":pair(profile.pixel_aspect),
        "interlaced":profile.interlaced,
    }))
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
                if source["subtitles"] != 0 {
                    return Err(
                        "Subtitles cannot be carried into MP4 in process. Original preserved."
                            .into(),
                    );
                }
                self.event(
                    tx,
                    "Converting",
                    0.,
                    "Keeping original video and audio in MP4",
                );
                let mut progress = |fraction: f32| -> R<()> {
                    self.check()?;
                    self.event(
                        tx,
                        "Converting",
                        fraction,
                        "Copying original tracks without encoding",
                    );
                    Ok(())
                };
                let mut request = crate::media_pipeline::EncodeRequest {
                    source: &input,
                    output: &local,
                    height: 0,
                    bitrate_kbps: 0,
                    tags: crate::media_pipeline::MediaTags::default(),
                    chapters: Vec::new(),
                    cleanup: Default::default(),
                    deinterlace: None,
                    resampler: crate::media_pipeline::scale::Resampler::Bicubic,
                    frame_rate: None,
                    target: None,
                    detail: false,
                    grain: None,
                    audio_stream: None,
                    audio_out: None,
                    pad: None,
                    neural: None,
                    grade: None,
                    colour: None,
                    progress: &mut progress,
                };
                crate::media_pipeline::remux(&mut request).map_err(|e| {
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
            let frames = crate::media_pipeline::analysis::count_pictures(output)?;
            let elapsed = crate::media_pipeline::profile::profile(output)?
                .duration
                .ok_or("Missing end of original video")?;
            if (elapsed - duration).abs() > 1.5 {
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
