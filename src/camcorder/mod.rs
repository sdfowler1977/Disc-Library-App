//! Burned-in recording times and title cards. Decode once in presentation
//! order. Only the optical measurements run out of order.
mod glyphs;
mod preprocess;
mod publication;
mod recognition;
mod stamp;
mod timeline;

use super::{json, Value};
use crate::memory_budget::{self, BudgetLease};
use disc_library::video_stabilizer::{FrameReader, SourceStreamInfo};
use recognition::{Line, Region};
use std::fs::File;
use std::io::{Read, Seek};
use std::path::Path;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc,
};
use timeline::{Position, Report, Span, Timeline};

type R<T> = Result<T, String>;
pub(crate) const NAME: &str = "camcorder_timestamp_recognition";

fn check_cancel(cancel: Option<&AtomicBool>) -> R<()> {
    if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
        return Err("Camcorder recognition cancelled".into());
    }
    Ok(())
}

pub(crate) fn validate_regions(value: &Value) -> R<()> {
    recognition::regions(value.as_str().ok_or("Expected a region description")?).map(|_| ())
}

#[derive(Debug)]
struct Options {
    stamps: Vec<Region>,
    titles: Vec<Region>,
    order: String,
    year_start: u32,
    polarity: String,
    threshold: usize,
    contrast: usize,
    height: usize,
    confidence: usize,
    letters: usize,
    step: usize,
    hits: usize,
    gap: usize,
    workers: usize,
    chapters: String,
    write_dates: bool,
    deinterlace: String,
    sharpen: String,
    binarization: String,
}

impl Options {
    fn parse(x: &Value) -> R<Self> {
        let text = |k: &str| x[k].as_str().ok_or_else(|| format!("Missing {k}"));
        let number = |k: &str| {
            x[k].as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| format!("Invalid {k}"))
        };
        let options = Self {
            stamps: recognition::regions(text("timestamp_regions")?)?,
            titles: recognition::regions(text("title_regions")?)?,
            order: text("date_order")?.into(),
            year_start: number("year_start")? as u32,
            polarity: text("polarity")?.into(),
            threshold: number("threshold")?,
            contrast: number("contrast")?,
            height: number("min_height")?,
            confidence: number("min_confidence")?,
            letters: number("min_letters")?,
            step: number("sample_step")?,
            hits: number("min_hits")?,
            gap: number("gap_samples")?,
            workers: match number("workers")? {
                0 => memory_budget::host_cpu_cores(),
                n => n,
            },
            chapters: text("chapter_source")?.into(),
            write_dates: x["write_dates"].as_bool().ok_or("Invalid write_dates")?,
            deinterlace: text("deinterlace")?.into(),
            sharpen: text("sharpen")?.into(),
            binarization: text("binarization")?.into(),
        };
        if options.titles.is_empty() && options.stamps.is_empty() {
            return Err("Enable at least one timestamp or title region".into());
        }
        Ok(options)
    }
}

struct Dv {
    file: File,
    bytes: Vec<u8>,
    remaining: u64,
}

impl FrameReader for Dv {
    fn next_frame(&mut self) -> R<Option<Vec<u8>>> {
        if self.remaining == 0 {
            return Ok(None);
        }
        self.file
            .read_exact(&mut self.bytes)
            .map_err(|e| e.to_string())?;
        let data = crate::tape_media::decode_dv_frame_video(&self.bytes)?;
        self.remaining -= 1;
        Ok(Some(
            data.luma.into_iter().flat_map(|v| [v, v, v]).collect(),
        ))
    }
}

// Round each presentation boundary relative to the first picture, then
// difference. Rounding each duration separately would drift on long tapes.
fn presentation_durations(pts_ns: &mut [i128], last_us: u32) -> R<Vec<u32>> {
    pts_ns.sort_unstable();
    let first = *pts_ns.first().ok_or("No video presentation times")?;
    let mut times = Vec::with_capacity(pts_ns.len());
    let mut previous = 0;
    for &pts in &pts_ns[1..] {
        let current = pts
            .checked_sub(first)
            .and_then(|n| n.checked_add(500))
            .ok_or("Picture clock overflow")?
            / 1000;
        times.push(u32::try_from(current - previous).map_err(|_| "Invalid picture duration")?);
        previous = current;
    }
    times.push(last_us);
    Ok(times)
}

fn video(path: &Path, cancel: Option<&AtomicBool>) -> R<(SourceStreamInfo, Box<dyn FrameReader>)> {
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    let mut header = [0; 320];
    if file.read_exact(&mut header).is_ok() && crate::tape_media::is_iec_dv_frame(&header) {
        let dv = crate::tape_media::probe_iec_dv(&header)?;
        let length = file.metadata().map_err(|e| e.to_string())?.len();
        if length % dv.frame_bytes as u64 != 0 {
            return Err("Truncated DV frame".into());
        }
        file.rewind().map_err(|e| e.to_string())?;
        return Ok((
            SourceStreamInfo {
                width: dv.width as usize,
                height: dv.height as usize,
                fps: dv.fps,
                timescale: dv.fps.0,
                default_duration: dv.fps.1,
                sample_durations: Vec::new(),
                audio_track_count: dv.audio_tracks,
            },
            Box::new(Dv {
                file,
                bytes: vec![0; dv.frame_bytes],
                remaining: length / dv.frame_bytes as u64,
            }),
        ));
    }
    let (mut info, reader) = super::video_stabilizer_media::open_video(path)?;
    // Matroska DefaultDuration is advisory. Use packet PTS for the actual
    // chapter locations, even for variable-rate and reordered sources.
    if header[..4] == [0x1a, 0x45, 0xdf, 0xa3] {
        let mut stream = crate::legacy_footage::matroska_stream::Stream::open(path, false)?;
        let mut pts = Vec::new();
        while let Some(p) = stream.next_video()? {
            check_cancel(cancel)?;
            pts.push(p.pts_ns);
        }
        let scale = 1_000_000;
        let clock = u64::from(info.timescale);
        if clock == 0 {
            return Err("Invalid picture clock".into());
        }
        let last = ((u64::from(info.default_duration) * scale + clock / 2) / clock).max(1);
        info.timescale = scale as u32;
        info.default_duration = u32::try_from(last).map_err(|_| "Invalid picture duration")?;
        info.sample_durations = presentation_durations(&mut pts, info.default_duration)?;
    }
    Ok((info, reader))
}

struct Worker {
    tx: mpsc::SyncSender<(Position, Vec<u8>)>,
    rx: mpsc::Receiver<R<(Position, Vec<Line>)>>,
    _lease: BudgetLease,
}

struct Scan {
    info: SourceStreamInfo,
    frames: usize,
    ticks: u64,
    workers: usize,
    report: Report,
}

fn scan(source: &Path, opts: &Options, cancel: Option<&AtomicBool>) -> R<Scan> {
    check_cancel(cancel)?;
    let (info, mut reader) = video(source, cancel)?;
    let (w, h) = (info.width, info.height);
    let pixels = w
        .checked_mul(h)
        .filter(|&n| n > 0 && n <= usize::MAX / 3)
        .ok_or("Invalid picture size")?;
    if info.timescale == 0 || info.default_duration == 0 {
        return Err("Invalid picture clock".into());
    }
    let (mut frames, mut ticks) = (0usize, 0u64);
    let mut timeline = Timeline::default();
    let mut previous = None;
    let mut receive = |worker: &Worker| -> R<()> {
        let next = worker
            .rx
            .recv()
            .map_err(|_| "Recognition worker stopped")??;
        if let Some((pos, lines)) = previous.replace(next) {
            timeline.push(pos, previous.as_ref().unwrap().0.ticks, lines, opts);
        }
        Ok(())
    };
    let workers = std::thread::scope(|scope| -> R<usize> {
        let mut pool: Vec<Worker> = Vec::new();
        let mut next = 0;
        loop {
            check_cancel(cancel)?;
            let Some(rgb) = reader.next_frame()? else {
                break;
            };
            if rgb.len() != pixels * 3 {
                return Err("Decoded picture size changed".into());
            }
            if frames % opts.step == 0 {
                // Lazily start exactly the requested concurrency, up to the
                // number of samples. Each worker holds one outstanding frame.
                if pool.len() < opts.workers {
                    let bytes = (pixels as u64)
                        .checked_mul(32)
                        .ok_or("Recognition workspace overflow")?;
                    let lease = BudgetLease::reserve("camcorder:pictures", bytes, false)?;
                    let (tx, jobs) = mpsc::sync_channel::<(Position, Vec<u8>)>(1);
                    let (results, rx) = mpsc::channel();
                    std::thread::Builder::new()
                        .spawn_scoped(scope, move || {
                            while let Ok((at, rgb)) = jobs.recv() {
                                let result = recognition::recognize(&rgb, w, h, opts, cancel)
                                    .map(|v| (at, v));
                                if results.send(result).is_err() {
                                    break;
                                }
                            }
                        })
                        .map_err(|e| format!("Cannot start recognition worker: {e}"))?;
                    pool.push(Worker {
                        tx,
                        rx,
                        _lease: lease,
                    });
                    next = pool.len() - 1;
                } else {
                    receive(&pool[next])?;
                }
                pool[next]
                    .tx
                    .send((
                        Position {
                            frame: frames,
                            ticks,
                        },
                        rgb,
                    ))
                    .map_err(|_| "Recognition worker stopped")?;
                next = (next + 1) % pool.len();
            }
            let duration = info
                .sample_durations
                .get(frames)
                .copied()
                .unwrap_or(info.default_duration);
            ticks = ticks
                .checked_add(u64::from(duration))
                .ok_or("Picture clock overflow")?;
            frames += 1;
        }
        for worker in pool[next..].iter().chain(&pool[..next]) {
            check_cancel(cancel)?;
            receive(worker)?;
        }
        Ok(pool.len())
    })?;
    if frames == 0 {
        return Err("The source has no decoded video frames".into());
    }
    if !info.sample_durations.is_empty() && info.sample_durations.len() != frames {
        return Err("The decoded frames do not match the picture clock".into());
    }
    if let Some((pos, lines)) = previous {
        timeline.push(pos, ticks, lines, opts);
    }
    let report = timeline.finish(opts, info.fps);
    Ok(Scan {
        info,
        frames,
        ticks,
        workers,
        report,
    })
}

impl Scan {
    fn ms(&self, ticks: u64) -> u64 {
        let scale = self.info.timescale as u128;
        ((ticks as u128 * 1000 + scale / 2) / scale) as u64
    }

    fn response(&self, x: &Value, opts: &Options) -> Value {
        let r = &self.report;
        let spans = |values: &[Span<String>]| {
            values.iter().map(|s| json!({
            "value":s.value,"frame":s.start.frame,"start_ticks":s.start.ticks,"end_ticks":s.end,
            "start_ms":self.ms(s.start.ticks),"end_ms":self.ms(s.end),"hits":s.hits,
            "confidence":s.confidence()
        })).collect::<Vec<_>>()
        };
        let chapters = r
            .chapters
            .iter()
            .map(|(&ticks, label)| {
                json!({
                    "start_ticks":ticks,"start_ms":self.ms(ticks),"label":label
                })
            })
            .collect::<Vec<_>>();
        let mut metadata = json!({});
        if opts.write_dates && !r.dates.is_empty() {
            metadata["recording_dates"] = json!(r.recording_dates());
            let first = &r.dates[0];
            metadata["recording_date"] = json!(first.value);
            if let Some(time) = r.time_at(first.start.ticks) {
                metadata["recording_time"] = json!(time);
            }
        }
        json!({
            "operation":NAME, "action":x["action"].as_str().unwrap_or("analyze"),
            "width":self.info.width,"height":self.info.height,"frames":self.frames,
            "audio_tracks":self.info.audio_track_count,"timescale":self.info.timescale,
            "duration_ticks":self.ticks,"duration_ms":self.ms(self.ticks),
            "sampled_frames":self.frames.div_ceil(opts.step),
            "workers":opts.workers,"workers_used":self.workers,
            "date_order":r.date_order,"estimated_date_order":r.estimated,
            "dates":spans(&r.dates),"times":spans(&r.clocks),"titles":spans(&r.titles),
            "chapters":chapters, "metadata":metadata
        })
    }
}

pub(crate) fn operation(x: &Value, cancel: Option<&AtomicBool>) -> R<Value> {
    super::sync_memory_budget_settings()?;
    crate::operation_contract::check(NAME, x, false)?;
    let opts = Options::parse(x)?;
    let source = Path::new(x["source"].as_str().ok_or("Choose a source video")?);
    crate::tape_media::validate_regular_source_path(source)?;
    let action = x["action"].as_str().unwrap_or("analyze");
    let output = if action == "analyze" {
        if x.get("output").is_some() || x.get("overwrite").is_some() {
            return Err("Analyze is read-only. Choose an output action to save results.".into());
        }
        None
    } else {
        let path = Path::new(x["output"].as_str().ok_or("Choose an output file")?);
        publication::validate(source, path, x["overwrite"] == true)?;
        Some(path)
    };
    let scan = scan(source, &opts, cancel)?;
    check_cancel(cancel)?;
    let mut response = scan.response(x, &opts);
    if let Some(output) = output {
        publication::save(
            source,
            output,
            &scan,
            &response,
            x["overwrite"] == true,
            cancel,
        )?;
        response["output"] = json!(output);
    }
    Ok(response)
}

#[cfg(test)]
mod benchmark_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camcorder_movie::{lettering, HEIGHT, WIDTH};

    fn options() -> Options {
        let defaults = crate::settings_registry::CAMCORDER_DEFAULTS
            .parse()
            .unwrap();
        Options::parse(&defaults).unwrap()
    }

    fn raster(text: &str, light: bool) -> Vec<u8> {
        let mut pixels = vec![if light { 24 } else { 216 }; WIDTH * HEIGHT];
        lettering(&mut pixels, text, 10, 50, if light { 219 } else { 30 });
        pixels.into_iter().flat_map(|v| [v, v, v]).collect()
    }

    #[test]
    fn fractional_picture_periods_do_not_accumulate_rounding_error() {
        let mut pts = (0..=30_000i128)
            .rev()
            .map(|n| n * 1_001_000_000 / 30 - 50_000_000)
            .collect::<Vec<_>>();
        let durations = presentation_durations(&mut pts, 33_367).unwrap();
        assert_eq!(durations[..30_000].iter().sum::<u32>(), 1_001_000_000);
        assert_eq!(&durations[..3], &[33_367, 33_366, 33_367]);
        assert!(presentation_durations(&mut [i128::MAX, i128::MIN], 1).is_err());
    }

    #[test]
    fn regions_polarity_and_overlap_measure_pixels_once() {
        let mut opts = options();
        opts.stamps = recognition::regions("full;top;0,40,100,25").unwrap();
        for (text, light) in [
            ("JAN. 18 '92", true),
            ("TRIP HOME", false),
            ("03/14/1998 12:30:09", true),
        ] {
            let pixels = raster(text, light);
            let lines = recognition::recognize(&pixels, WIDTH, HEIGHT, &opts, None).unwrap();
            assert_eq!(lines.len(), 1, "{lines:?}");
            assert_eq!(lines[0].text, text);
        }
        opts.stamps = recognition::regions("bottom_right").unwrap();
        opts.titles = recognition::regions("off").unwrap();
        assert!(
            recognition::recognize(&raster("HOLIDAY", true), WIDTH, HEIGHT, &opts, None)
                .unwrap()
                .is_empty()
        );
        for bad in [
            "",
            "off;top",
            "left",
            "100,5,1,1",
            "1,2,3",
            "NaN,0,5,5",
            "0,-1,2,3",
            "0,0,0,1",
        ] {
            assert!(recognition::regions(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn separated_segments_and_narrow_digit_spacing() {
        let opts = options();
        for text in ["00:00:00", "11:11:11", "12:01:28", "03:10:57", "23:59:59"] {
            let mut picture =
                crate::timecode_slate::SlatePicture::try_new(WIDTH as u32, HEIGHT as u32, 8, false)
                    .unwrap();
            picture.timecode(10, 35, 2, text, [255; 3], 1.);
            let pixels = picture
                .rgb
                .iter()
                .map(|v| (v >> 8) as u8)
                .collect::<Vec<_>>();
            let lines = recognition::recognize(&pixels, WIDTH, HEIGHT, &opts, None).unwrap();
            assert_eq!(lines.len(), 1, "{text} {lines:?}");
            assert_eq!(lines[0].text, text);
            assert_eq!(
                stamp::parse(&lines[0].text, "auto", 1970).1.as_deref(),
                Some(text)
            );
        }
    }

    #[test]
    fn touching_proportional_letters_on_a_textured_background() {
        let mut opts = options();
        opts.titles = recognition::regions("full").unwrap();
        for text in ["JAN. 18 '92", "LAKE TRIP", "FEB 29, 2000"] {
            let mut pixels = (0..WIDTH * HEIGHT)
                .flat_map(|i| [(i % 160 + 50) as u8; 3])
                .collect::<Vec<_>>();
            let mut pen = 10;
            for ch in text.chars() {
                let (rows, advance) = disc_library::ui_font::glyph_6x9(ch);
                for y in 0..18 {
                    for x in 0..10 {
                        if rows[y / 2] & (32 >> (x / 2)) != 0 {
                            let pos = 3 * ((y + 50) * WIDTH + pen + x);
                            pixels[pos..pos + 3].copy_from_slice(&[236, 180, 12]);
                        }
                    }
                }
                pen += 2 * advance as usize;
            }
            let lines = recognition::recognize(&pixels, WIDTH, HEIGHT, &opts, None).unwrap();
            assert!(
                lines.iter().any(|line| line.title && line.text == text),
                "{text} {lines:?}"
            );
        }
    }

    #[test]
    fn evidence_resolves_previous_dates_and_survives_a_bad_frame() {
        let opts = options();
        let mut t = Timeline::default();
        for (i, text) in [
            "03/04/1999",
            "03/04/1999",
            "03/05/1999",
            "03/04/1999",
            "14/04/1999",
            "14/04/1999",
            "15/04/1999",
        ]
        .into_iter()
        .enumerate()
        {
            let lines =
                recognition::recognize(&raster(text, true), WIDTH, HEIGHT, &opts, None).unwrap();
            t.push(
                Position {
                    frame: i,
                    ticks: i as u64 * 100,
                },
                i as u64 * 100 + 100,
                lines,
                &opts,
            );
        }
        let r = t.finish(&opts, (30, 1));
        assert_eq!(r.date_order, "dmy");
        assert!(!r.estimated);
        assert_eq!(r.recording_dates(), ["1999-04-03", "1999-04-14"]);
        assert_eq!(r.dates[0].hits, 3);
        assert_eq!(r.chapters[&400], "1999-04-14");
    }

    #[test]
    fn single_frame_and_unstamped_footage_do_not_invent_dates() {
        let opts = options();
        let mut t = Timeline::default();
        for (i, text) in ["", "02/29/1999", "02/29/1999", "5/22/93", ""]
            .into_iter()
            .enumerate()
        {
            let lines =
                recognition::recognize(&raster(text, true), WIDTH, HEIGHT, &opts, None).unwrap();
            t.push(
                Position {
                    frame: i,
                    ticks: i as u64,
                },
                i as u64 + 1,
                lines,
                &opts,
            );
        }
        let r = t.finish(&opts, (25, 1));
        assert!(r.dates.is_empty() && r.clocks.is_empty() && r.chapters.is_empty());
    }

    #[test]
    fn cancelled_publication_preserves_an_existing_movie_and_removes_stage() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("camcorder-cancel");
        let source = data.path.join("source.mp4");
        let output = data.path.join("copy.mp4");
        crate::camcorder_movie::movie(&source);
        std::fs::write(&output, b"previous movie").unwrap();
        let opts = options();
        let scan = scan(&source, &opts, None).unwrap();
        let response = scan.response(&json!({"action":"movie"}), &opts);
        let cancel = AtomicBool::new(true);
        let err =
            publication::save(&source, &output, &scan, &response, true, Some(&cancel)).unwrap_err();
        assert!(err.contains("cancelled"), "{err}");
        assert_eq!(std::fs::read(&output).unwrap(), b"previous movie");
        assert!(!std::fs::read_dir(&data.path).unwrap().any(|f| f
            .unwrap()
            .path()
            .extension()
            .is_some_and(|s| s == "part")));
    }
}
