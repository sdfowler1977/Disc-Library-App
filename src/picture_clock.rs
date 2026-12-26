//! DVD picture/field clock for chapter times.
//!
//! baseline writes chapters.ffmeta on the decoded picture/field clock rather than
//! the NAV presentation clock. It demuxes the title's MPEG-2 video elementary
//! stream, records (pictures, fields) at every GOP header (fields = 2 +
//! repeat_first_field from each picture coding extension), and maps each
//! navigation chapter start to the field time of the nearest GOP. This module
//! reproduces that derivation from measured stream contents only.

use std::io::Read;

/// Measured picture/field timeline of a title's MPEG-2 video stream.
#[derive(Debug, Clone, Default)]
pub struct PictureTimeline {
    pub pictures: u64,
    pub fields: u64,
    /// (pictures, fields) counted before each GOP header, in stream order.
    pub gops: Vec<(u64, u64)>,
}

/// Incremental scanner over an MPEG-2 video elementary stream.
#[derive(Default)]
pub struct EsScanner {
    tail: Vec<u8>,
    timeline: PictureTimeline,
}

fn scan_window(w: &[u8], t: &mut PictureTimeline) {
    if w[0] == 0 && w[1] == 0 && w[2] == 1 {
        let code = w[3];
        if code == 0xB8 {
            t.gops.push((t.pictures, t.fields));
        } else if code == 0xB5 && w[4] >> 4 == 8 {
            t.pictures += 1;
            t.fields += 2 + u64::from((w[7] >> 1) & 1);
        }
    }
}

impl EsScanner {
    pub fn push(&mut self, data: &[u8]) {
        let mut buf = std::mem::take(&mut self.tail);
        buf.extend_from_slice(data);
        let n = buf.len();
        // Keep the last 7 bytes: an 8-byte window may straddle the next chunk.
        let scan_end = n.saturating_sub(7);
        for i in 0..scan_end {
            scan_window(&buf[i..i + 8], &mut self.timeline);
        }
        self.tail = buf[scan_end..].to_vec();
    }

    pub fn finish(mut self) -> PictureTimeline {
        let tail = std::mem::take(&mut self.tail);
        for i in 0..tail.len().saturating_sub(7) {
            scan_window(&tail[i..i + 8], &mut self.timeline);
        }
        self.timeline
    }
}

/// Demux the video elementary stream (PES stream_id 0xE0) from an MPEG program
/// stream and measure its picture/field timeline.
pub fn scan_program_stream<R: Read>(mut reader: R) -> Result<PictureTimeline, String> {
    let mut scanner = EsScanner::default();
    let mut buf = vec![0u8; 4 * 1024 * 1024];
    let mut pending: Vec<u8> = Vec::new();
    loop {
        let n = reader
            .read(&mut buf)
            .map_err(|e| format!("program stream read error: {e}"))?;
        if n == 0 {
            break;
        }
        pending.extend_from_slice(&buf[..n]);
        let consumed = demux_ps(&pending, &mut scanner)?;
        pending.drain(..consumed);
    }
    Ok(scanner.finish())
}

/// Parse complete PS packs/packets at the front of data, feeding video
/// payloads to scanner. Returns the number of bytes consumed.
fn demux_ps(data: &[u8], scanner: &mut EsScanner) -> Result<usize, String> {
    let mut pos = 0usize;
    loop {
        if pos + 4 > data.len() {
            return Ok(pos);
        }
        if data[pos..pos + 3] != [0, 0, 1] {
            return Err(format!("program stream lost sync at byte {pos}"));
        }
        let sid = data[pos + 3];
        if sid == 0xBA {
            if pos + 14 > data.len() {
                return Ok(pos);
            }
            let stuffing = usize::from(data[pos + 13] & 0x07);
            let next = pos + 14 + stuffing;
            if next > data.len() {
                return Ok(pos);
            }
            pos = next;
        } else if sid == 0xB9 {
            pos += 4;
        } else {
            if pos + 6 > data.len() {
                return Ok(pos);
            }
            let len = usize::from(u16::from_be_bytes([data[pos + 4], data[pos + 5]]));
            let end = pos + 6 + len;
            if end > data.len() {
                return Ok(pos);
            }
            if sid == 0xE0 && len >= 3 {
                let body = &data[pos + 6..end];
                if body[0] & 0xC0 == 0x80 {
                    let hlen = usize::from(body[2]);
                    if 3 + hlen <= body.len() {
                        scanner.push(&body[3 + hlen..]);
                    }
                } else {
                    // MPEG-1 style PES header: skip stuffing, STD buffer and PTS/DTS.
                    let mut p = 0usize;
                    while p < body.len() && body[p] == 0xFF {
                        p += 1;
                    }
                    if p < body.len() && body[p] & 0xC0 == 0x40 {
                        p += 2;
                    }
                    if p < body.len() {
                        match body[p] >> 4 {
                            0b0010 => p += 5,
                            0b0011 => p += 10,
                            _ => p += 1,
                        }
                    }
                    if p <= body.len() {
                        scanner.push(&body[p..]);
                    }
                }
            }
            pos = end;
        }
    }
}

fn round_f(v: f64) -> u64 {
    v.round() as u64
}

/// Inputs for mapping navigation chapter starts onto the picture/field clock.
#[derive(Debug, Clone)]
pub struct PictureClockInput<'a> {
    /// Navigation chapter start times (ms), including a trailing terminal marker if the title has one.
    pub nav_start_ms: &'a [u64],
    /// Title duration from the disc index (ms).
    pub expected_ms: u64,
    pub pal: bool,
    pub angle_count: u32,
    /// The title was read through DVD navigation (always true for the IFO/NAV path).
    pub navigation: bool,
    pub opening_ms: u64,
    pub terminal_program: bool,
}

#[derive(Debug, Clone)]
pub struct PictureClockResult {
    /// (start_ms, end_ms) per chapter.
    pub chapters: Vec<(u64, u64)>,
    pub field_ms: u64,
    pub constant_ms: u64,
    pub adjusted: bool,
    pub anchors: usize,
    pub markers_omitted: usize,
}

/// Map navigation chapter starts to the picture/field clock, as baseline does.
pub fn picture_clock_chapters(
    counts: &PictureTimeline,
    input: &PictureClockInput<'_>,
) -> Result<PictureClockResult, String> {
    let pics = counts.pictures;
    let fields = counts.fields;
    if pics == 0 {
        return Err("Missing MPEG-2 picture headers".into());
    }
    if !(pics * 2..=pics * 3).contains(&fields) {
        return Err("Invalid DVD field count".into());
    }
    let pal = input.pal;
    let film = !pal && fields * 4 > pics * 9;
    let unit = if pal {
        40.0
    } else if film {
        1001.0 / 24.0
    } else {
        1001.0 / 30.0
    };
    let duration = round_f(pics as f64 * unit);
    let fieldms = if pal { 20.0 } else { 1001.0 / 60.0 };
    let field_duration = round_f(fields as f64 * fieldms);
    let timeline: Vec<(u64, u64)> = counts
        .gops
        .iter()
        .map(|&(p, f)| {
            (
                round_f(p as f64 * unit * 1000.0),
                round_f(f as f64 * fieldms * 1000.0),
            )
        })
        .collect();
    if timeline.is_empty() {
        return Err("Missing GOPs".into());
    }
    let opening = input.opening_ms;
    let adjust = field_duration.abs_diff(duration) > 100
        || (opening > 0 && field_duration.abs_diff(duration) > 17)
        || timeline.iter().any(|&(x, y)| x.abs_diff(y) > 50_000);
    let expected = input.expected_ms;
    let tol = if !pal && input.angle_count > 1 && input.navigation {
        1200u64.max(expected / 700)
    } else {
        1200
    };
    let multi_angle_ntsc = tol > 1200;

    let chapters = input.nav_start_ms;
    let mut marks: Vec<u64> = Vec::new();
    let mut anchors: Vec<(u64, u64)> = Vec::new();
    for (i, &ms) in chapters.iter().enumerate() {
        let last = i + 1 == chapters.len();
        let active_dur = if adjust { field_duration } else { duration };
        let terminal_mark = last
            && ms != 0
            && ms.abs_diff(field_duration) <= 17
            && ms.abs_diff(active_dur) <= 42
            && expected >= ms
            && expected - ms <= 1100;
        let multi_terminal =
            multi_angle_ntsc && last && ms != 0 && expected >= ms && expected - ms <= 1500;
        if terminal_mark || multi_terminal {
            continue;
        }
        let target = if input.terminal_program && i > 0 {
            let prev = chapters[i - 1];
            let last_anchor = anchors.last().ok_or("Missing prior chapter")?;
            ((last_anchor.1 + 500) / 1000).saturating_add(ms.saturating_sub(prev))
        } else if multi_angle_ntsc && expected > 0 {
            ((u128::from(ms) * u128::from(field_duration)) / u128::from(expected)) as u64
        } else {
            ms
        };
        let mut best = timeline[0];
        let mut best_d = ((best.1 + 500) / 1000).abs_diff(target);
        for &t in &timeline[1..] {
            let d = ((t.1 + 500) / 1000).abs_diff(target);
            if d < best_d {
                best = t;
                best_d = d;
            }
        }
        let (x, y) = best;
        let near = ((if adjust { y } else { x }) + 500) / 1000;
        anchors.push((x, y));
        marks.push(near);
    }
    if marks.first() != Some(&0) {
        return Err("Missing opening".into());
    }
    let out_duration = if adjust { field_duration } else { duration };
    let mut out = Vec::with_capacity(marks.len());
    for (i, &begin) in marks.iter().enumerate() {
        let end = marks.get(i + 1).copied().unwrap_or(out_duration);
        out.push((begin, end));
    }
    Ok(PictureClockResult {
        markers_omitted: chapters.len() - marks.len(),
        chapters: out,
        field_ms: field_duration,
        constant_ms: duration,
        adjusted: adjust,
        anchors: anchors.len() + 1,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ext(rff: bool) -> Vec<u8> {
        let mut v = vec![0, 0, 1, 0xB5, 0x8F, 0xFF, 0x00, 0x00];
        if rff {
            v[7] |= 0x02;
        }
        v
    }

    #[test]
    fn scanner_counts_pictures_fields_and_gops_across_chunk_boundaries() {
        let mut es = Vec::new();
        es.extend_from_slice(&[0, 0, 1, 0xB3, 0, 0, 0, 0]);
        es.extend_from_slice(&[0, 0, 1, 0xB8, 0, 0, 0, 0]);
        es.extend(ext(true));
        es.extend(ext(false));
        es.extend_from_slice(&[0, 0, 1, 0xB8, 0, 0, 0, 0]);
        es.extend(ext(false));
        for split in 1..es.len() {
            let mut s = EsScanner::default();
            s.push(&es[..split]);
            s.push(&es[split..]);
            let t = s.finish();
            assert_eq!(t.pictures, 3, "split {split}");
            assert_eq!(t.fields, 7, "split {split}");
            assert_eq!(t.gops, vec![(0, 0), (2, 5)], "split {split}");
        }
    }

    #[test]
    fn film_clock_maps_navigation_starts_to_gop_field_time() {
        let timeline = PictureTimeline {
            pictures: 4,
            fields: 10,
            gops: vec![(0, 0), (1, 3), (2, 5), (3, 8)],
        };
        let starts = [0u64, 80];
        let r = picture_clock_chapters(
            &timeline,
            &PictureClockInput {
                nav_start_ms: &starts,
                expected_ms: 167,
                pal: false,
                angle_count: 1,
                navigation: true,
                opening_ms: 0,
                terminal_program: false,
            },
        )
        .expect("clock");
        assert_eq!(r.chapters[0].0, 0);
        assert_eq!(r.chapters.len(), 2);
        assert_eq!(r.chapters[1].1, r.field_ms);
    }
}

use std::path::Path;

/// Format chapters as FFMETADATA1, byte-identical to the baseline writer.
pub fn format_ffmetadata(chapters: &[(u64, u64)]) -> String {
    let mut meta = String::from(";FFMETADATA1\n");
    for (i, (begin, end)) in chapters.iter().enumerate() {
        meta += &format!(
            "[CHAPTER]\nTIMEBASE=1/1000\nSTART={begin}\nEND={end}\ntitle=Chapter {:02}\n",
            i + 1
        );
    }
    meta
}

/// Picture-clock chapter step for a finished DVD read in the job folder.
///
/// Reads only files the read stage already wrote: the decrypted title program
/// stream feature.mpg and the navigation index selection.json. Writes
/// chapters.ffmeta on the decoded picture/field clock and records
/// picture-clock-step.json. Returns Err when the step cannot run (for
/// example an episode cut or a missing index), in which case the caller leaves
/// chapter writing to the existing baseline path.
pub fn write_job_picture_clock_chapters(job: &Path) -> Result<(), String> {
    use std::io::BufReader;
    let idx: serde_json::Value = serde_json::from_slice(
        &std::fs::read(job.join("selection.json")).map_err(|e| format!("selection.json: {e}"))?,
    )
    .map_err(|e| format!("selection.json: {e}"))?;
    let idx = crate::playback::played_index(job, &idx)?;
    if idx["batch"] == true && !idx["range_start"].is_null() {
        return Err("episode cut uses the existing chapter path".into());
    }
    let feature = job.join("feature.mpg");
    if !feature.is_file() {
        return Err("feature.mpg missing".into());
    }
    let file = std::fs::File::open(&feature).map_err(|e| format!("feature.mpg: {e}"))?;
    let timeline = scan_program_stream(BufReader::with_capacity(4 * 1024 * 1024, file))?;
    let starts: Vec<u64> = idx["start_ms"]
        .as_array()
        .ok_or("Missing chapters")?
        .iter()
        .map(|v| v.as_u64().ok_or_else(|| "Bad chapter time".to_string()))
        .collect::<Result<_, _>>()?;
    let expected = idx["expected_ms"].as_u64().ok_or("No DVD duration")?;
    let input = PictureClockInput {
        nav_start_ms: &starts,
        expected_ms: expected,
        pal: idx["pal"] == true,
        angle_count: idx["angle_count"].as_u64().unwrap_or(1) as u32,
        navigation: idx["navigation"] == true,
        opening_ms: idx["opening_ms"].as_u64().unwrap_or(0),
        terminal_program: idx["terminal_program"] == true,
    };
    let result = picture_clock_chapters(&timeline, &input)?;
    if !result.adjusted {
        // Without the field-clock correction baseline writes the uniform picture
        // clock; leave that case to the existing path.
        return Err("uniform picture clock uses the existing chapter path".into());
    }
    let meta = format_ffmetadata(&result.chapters);
    std::fs::write(job.join("chapters.ffmeta"), meta.as_bytes())
        .map_err(|e| format!("chapters.ffmeta: {e}"))?;
    let info = serde_json::json!({
        "pictures": timeline.pictures,
        "fields": timeline.fields,
        "gops": timeline.gops.len(),
        "field_ms": result.field_ms,
        "constant_ms": result.constant_ms,
        "chapters": result.chapters.len(),
        "markers_omitted": result.markers_omitted,
        "anchors": result.anchors,
    });
    std::fs::write(job.join("picture-clock-step.json"), info.to_string())
        .map_err(|e| format!("picture-clock-step.json: {e}"))?;
    Ok(())
}
