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
        "chroma_subsampling":profile.chroma_subsampling,
        "monochrome":profile.chroma_subsampling.as_deref() == Some("4:0:0"),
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
        || profile["chroma_subsampling"]
            .as_str()
            .is_some_and(|c| c != "4:2:0")
        || (queen && profile["interlaced"] != true && (w >= max * 16 / 9 || h >= max))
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
        "chroma_subsampling",
        "monochrome",
        "pixel_aspect",
    ]
    .iter()
    .all(|k| src[*k] == out[*k])
        && src["duration"]
            .as_f64()
            .zip(out["duration"].as_f64())
            .is_some_and(|(a, b)| (a - b).abs() < 1.5)
}
fn configured_output_container() -> String {
    fs::read_to_string(home().join("studio.json"))
        .ok()
        .and_then(|raw| crate::settings_registry::SettingsRegistry::from_json(&raw).ok())
        .and_then(|r| r.get_text("disc.output_container").ok())
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| matches!(s.as_str(), "auto" | "mp4" | "mkv"))
        .unwrap_or_else(|| "auto".to_owned())
}

fn should_preserve_as_mkv(input: &Path, source: &Record, pref: &str) -> bool {
    if pref == "mkv" {
        return true;
    }
    let is_mkv_src = input
        .extension()
        .is_some_and(|v| v.eq_ignore_ascii_case("mkv"));
    let is_ts_src = input
        .extension()
        .is_some_and(|v| v.eq_ignore_ascii_case("m2ts") || v.eq_ignore_ascii_case("ts"));
    let has_subs = source["subtitles"].as_u64().unwrap_or(0) > 0;
    let non_mp4_audio = matches!(
        source["audio"].as_str().unwrap_or(""),
        "truehd" | "dts" | "eac3" | "pcm_bluray"
    );
    let non_mp4_video = matches!(source["video"].as_str().unwrap_or(""), "hevc" | "vc1");
    let is_hdr = source["hdr"] == true;
    if pref == "mp4" {
        // Honour MP4 when compatible, but never lose Blu-ray TrueHD/DTS/HEVC/PGS tracks.
        return is_mkv_src || non_mp4_audio || non_mp4_video || (is_ts_src && (has_subs || is_hdr));
    }
    // Auto mode: keep MP4 for standard MP4 sources; use lossless MKV for Blu-ray
    // .m2ts, Matroska, PGS subtitles, TrueHD/DTS/LPCM, HEVC/VC-1, or HDR/10-bit.
    is_mkv_src || is_ts_src || has_subs || non_mp4_audio || non_mp4_video || is_hdr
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
        let duration = source["duration"].as_f64();
        if let Some(dur) = duration {
            if self.expected > 0
                && (dur - self.expected as f64).abs() > 5.0f64.max(dur * 0.02)
            {
                return Err("Source duration differs from the selected program".into());
            }
        }
        if source["audio_tracks"] == 0 {
            return Err("No source audio. Original preserved.".into());
        }
        let pref = configured_output_container();
        let use_mkv = should_preserve_as_mkv(&self.ready, &source, &pref);
        let input = self.ready.clone();
        let src_is_mp4 = input
            .extension()
            .is_some_and(|v| v.eq_ignore_ascii_case("mp4"));
        let src_is_mkv = input
            .extension()
            .is_some_and(|v| v.eq_ignore_ascii_case("mkv"));
        let direct = (!use_mkv && src_is_mp4) || (use_mkv && src_is_mkv);
        let container_tag = if use_mkv { "MKV" } else { "MP4" };
        let sub_tag = match source["subtitles"].as_u64().unwrap_or(0) {
            0 => String::new(),
            1 => "  ·  1 subtitle track".into(),
            n => format!("  ·  {n} subtitle tracks"),
        };
        let label = format!(
            "{} × {}{}  ·  Original lossless {container_tag}{sub_tag}  ·  AI skipped",
            source["width"],
            source["height"],
            if source["hdr"] == true {
                "  HDR / wide color"
            } else {
                ""
            }
        );
        let local = dir.join(format!(
            "preserve-{}.{}",
            id(),
            if use_mkv { "mkv" } else { "mp4" }
        ));
        let title_name = self.name.clone();
        let result = (|| -> R<()> {
            if !direct {
                reserve(dir, input.metadata().msg()?.len())?;
                self.event(
                    tx,
                    "Converting",
                    0.,
                    if use_mkv {
                        "Keeping original video, audio, and subtitles in lossless MKV"
                    } else {
                        "Keeping original video and audio in MP4"
                    },
                );
                let bd_chapters: Vec<crate::media_pipeline::types::MarkerSpan> = self
                    .options
                    .get(self.pick)
                    .and_then(|t| t.edition.as_ref())
                    .map(|ed| {
                        ed.chapters
                            .iter()
                            .enumerate()
                            .map(|(i, &ms)| {
                                let end_ms = ed
                                    .chapters
                                    .get(i + 1)
                                    .copied()
                                    .unwrap_or(ed.duration_ms);
                                crate::media_pipeline::types::MarkerSpan {
                                    start_ms: ms,
                                    end_ms,
                                    kind: crate::media_pipeline::types::MarkerKind::Chapter,
                                    label: format!("Chapter {}", i + 1),
                                }
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                let mut progress = |fraction: f32| -> R<()> {
                    self.check()?;
                    self.event(
                        tx,
                        "Converting",
                        fraction,
                        if use_mkv {
                            "Remuxing original tracks & PGS subtitles into lossless MKV"
                        } else {
                            "Copying original tracks without encoding"
                        },
                    );
                    Ok(())
                };
                if use_mkv {
                    let kind = crate::media_pipeline::source::detect(&input)?;
                    let colour = crate::media_pipeline::profile::Colour {
                        transfer: source["transfer"].as_str().map(str::to_owned),
                        primaries: source["primaries"].as_str().map(str::to_owned),
                        space: source["space"].as_str().map(str::to_owned),
                        range: source["range"].as_str().map(str::to_owned),
                    };
                    let width = source["width"].as_u64().unwrap_or(1920) as u32;
                    let height = source["height"].as_u64().unwrap_or(1080) as u32;
                    let fps = source["frame_rate"]
                        .as_array()
                        .and_then(|a| Some((a.first()?.as_u64()? as u32, a.get(1)?.as_u64()? as u32)))
                        .unwrap_or((24000, 1001));
                    let bits = if source["format"].as_str().unwrap_or("").contains("10") {
                        10u8
                    } else if source["format"].as_str().unwrap_or("").contains("12") {
                        12u8
                    } else {
                        8u8
                    };
                    match kind {
                        crate::media_pipeline::source::SourceKind::TransportStream => {
                            crate::media_pipeline::mkv::remux_transport_to_mkv_with_chapters(
                                &input,
                                &local,
                                &title_name,
                                &colour,
                                width,
                                height,
                                fps,
                                bits,
                                &bd_chapters,
                                progress,
                            )?;
                        }
                        crate::media_pipeline::source::SourceKind::Mp4 => {
                            crate::media_pipeline::mkv::remux_mp4_to_mkv(
                                &input,
                                &local,
                                &title_name,
                                &colour,
                                progress,
                            )?;
                        }
                        _ => {
                            return Err("Cannot remux this source container into MKV in process. Original preserved.".into());
                        }
                    }
                } else {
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
                        reframe: None,
                        picture_hook: None,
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
            }
            let output = if direct { &input } else { &local };
            self.check()?;
            self.event(tx, "Verifying", 0., "Checking original video, audio, and subtitles");
            let frames = crate::media_pipeline::analysis::count_pictures(output)?;
            if frames == 0 {
                return Err("Preserved file contains no video frames".into());
            }
            if let (Some(dur), Some(elapsed)) = (
                duration,
                crate::media_pipeline::profile::profile(output)?.duration,
            ) {
                if dur > 0.0 && (elapsed - dur).abs() > 2.5f64.max(dur * 0.02) {
                    return Err("Original video duration check failed".into());
                }
            }
            save(&dir.join("preserved.json"),&serde_json::json!({"source":source,"frames":frames,"copy":direct,"container":container_tag,"bytes":output.metadata().msg()?.len()}).to_string())?;
            self.check()?;
            self.deliver(tx, cfg, output, &label)
        })();
        if !direct {
            let _ = fs::remove_file(local);
        }
        result.map(|_| true)
    }
}
