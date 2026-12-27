//! Legacy XML interchange uses integer edit units even at fractional rates.
//! Sequence timecode has an origin. Marker positions are always relative.
use super::*;
use crate::media_pipeline::types::{MarkerKind, MarkerSpan};
use std::fmt::Write;

/// Infer the edit clock from the modal sample duration. A long first sample
/// (e.g. a held opening frame) must not halve the entire movie's frame rate.
/// Keep the original ticks for every actual placement on that grid.
pub(super) fn source_rate(scale: u32, durations: &[u32]) -> R<(u32, u32)> {
    let mut counts = std::collections::BTreeMap::new();
    for &d in durations {
        *counts.entry(d).or_insert(0usize) += 1;
    }
    let (&delta, _) = counts
        .iter()
        .rev()
        .max_by_key(|(_, count)| **count)
        .ok_or("Missing sample durations")?;
    if delta == 0 || scale == 0 {
        return Err("Missing sample clock".into());
    }
    // Check whether adjacent ticks (+/-1 around modal delta) express a fractional
    // rate like 24000/1001 on a 90 kHz clock ([3754, 3754, 3753, 3754]).
    let has_neighbor = counts
        .keys()
        .any(|&d| d != delta && d.abs_diff(delta) == 1);
    if !has_neighbor {
        return Ok(Clock::new((scale, delta), None)?.fps);
    }
    let mut sum = 0u128;
    let mut count = 0u128;
    for (&d, &n) in &counts {
        if d.abs_diff(delta) <= 1 {
            sum += u128::from(d) * n as u128;
            count += n as u128;
        }
    }
    let num = u128::from(scale) * count;
    let target = num as f64 / sum as f64;
    let int_rate = target.round().max(1.0);
    let ntsc_base = (target * 1.001).round().max(1.0);
    let mut best: Option<(f64, (u32, u32))> = None;
    if int_rate <= f64::from(u32::MAX) {
        let cand = (int_rate as u32, 1u32);
        let err = (f64::from(cand.0) - target).abs();
        if err <= 5e-3 {
            best = Some((err, cand));
        }
    }
    let ntsc_num = ntsc_base * 1000.0;
    if ntsc_num <= f64::from(u32::MAX) {
        let cand = (ntsc_num as u32, 1001u32);
        let err = (f64::from(cand.0) / 1001.0 - target).abs();
        if err <= 5e-3 && best.is_none_or(|(b_err, _)| err < b_err) {
            best = Some((err, cand));
        }
    }
    if let Some((_, rate)) = best {
        return Ok(Clock::new(rate, None)?.fps);
    }
    let (mut a, mut b) = (num, sum);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    let rn = u32::try_from(num / a).unwrap_or(scale);
    let rd = u32::try_from(sum / a).unwrap_or(delta);
    Ok(Clock::new((rn, rd), None)?.fps)
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Clock {
    pub fps: (u32, u32),
    nominal: u32,
    drop: bool,
}
impl Clock {
    pub fn new((n, d): (u32, u32), drop: Option<bool>) -> R<Self> {
        if n == 0 || d == 0 {
            return Err("A positive frame rate is required".into());
        }
        let (mut a, mut b) = (n, d);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        let fps = (n / a, d / a);
        let nominal = ((u64::from(fps.0) + u64::from(fps.1) / 2) / u64::from(fps.1))
            .max(1)
            .min(u64::from(u32::MAX)) as u32;
        // SMPTE drop-frame timecode is defined for 30000*k / 1001 cadences
        // (29.97, 59.94, 119.88, ...), skipping 2*k frame labels per non-10th minute.
        let can_drop = fps.1 == 1001 && fps.0 % 30000 == 0;
        if drop == Some(true) && !can_drop {
            return Err(
                "Drop-frame timecode requires a 30000*k/1001 cadence (e.g. 30000/1001 or 60000/1001)"
                    .into(),
            );
        }
        Ok(Self {
            fps,
            nominal,
            drop: drop.unwrap_or(can_drop),
        })
    }
    pub fn frame(self, ticks: u64, scale: u32) -> R<u64> {
        let divisor = u128::from(scale) * u128::from(self.fps.1);
        if divisor == 0 {
            return Err("Missing timeline clock".into());
        }
        ((u128::from(ticks) * u128::from(self.fps.0) + divisor / 2) / divisor)
            .try_into()
            .map_err(|_| "Frame position overflow".into())
    }
    pub fn ms(self, frame: u64) -> u64 {
        ((u128::from(frame) * 1000 * u128::from(self.fps.1) + u128::from(self.fps.0 / 2))
            / u128::from(self.fps.0)) as u64
    }
    fn tc(self, frame: u64) -> String {
        let rate = u128::from(self.nominal.max(1));
        let skip = if self.drop { rate / 15 } else { 0 };
        let minute = rate * 60 - skip;
        let ten = minute * 10 + skip;
        let count = u128::from(frame) % (ten * 144);
        let label =
            count + 9 * skip * (count / ten) + skip * ((count % ten).saturating_sub(skip) / minute);
        let sep = if self.drop { ';' } else { ':' };
        format!(
            "{:02}:{:02}:{:02}{sep}{:02}",
            label / rate / 3600,
            label / rate / 60 % 60,
            label / rate % 60,
            label % rate
        )
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(super) enum Kind {
    Chapter,
    Cut,
    Scene,
}
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(super) struct Marker {
    pub kind: Kind,
    pub label: String,
    pub frame: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_frame: Option<u64>,
}
pub(super) fn markers(
    src: &Path,
    chapters: &[MarkerSpan],
    clock: Clock,
    explicit: &[Marker],
    frames: u64,
) -> R<Vec<Marker>> {
    let mut markers = explicit.to_vec();
    for m in &markers {
        check_text(&m.label)?;
        if m.frame >= frames
            || m.end_frame
                .is_some_and(|end| end <= m.frame || end > frames)
        {
            return Err(format!(
                "Marker {:?} is outside the {frames}-frame timeline",
                m.label
            ));
        }
    }
    let mut add = |ms: u64, label: &str, kind: Kind| -> R<()> {
        let frame = clock.frame(ms, 1000)?;
        if frame < frames && check_text(label).is_ok() {
            markers.push(Marker {
                kind,
                label: label.into(),
                frame,
                end_frame: None,
            });
        }
        Ok(())
    };
    for ch in chapters {
        add(
            ch.start_ms,
            &ch.label,
            if ch.kind == MarkerKind::AdSkip {
                Kind::Cut
            } else {
                Kind::Chapter
            },
        )?;
    }
    // Studio writes this optional companion when ad/chapter detection is on.
    // An unrelated or unreadable companion cannot invalidate a good recording.
    if let Some(capture) = fs::read(src.with_extension("chapters.json"))
        .ok()
        .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
    {
        if capture["recording"].as_str() == src.file_name().and_then(|s| s.to_str()) {
            for entry in capture["chapters"].as_array().into_iter().flatten() {
                if let (Some(ms), Some(label)) = (entry["pts_ms"].as_u64(), entry["label"].as_str())
                {
                    let kind = match entry["kind"]
                        .as_str()
                        .unwrap_or("")
                        .to_ascii_lowercase()
                        .as_str()
                    {
                        "scene" | "scene_change" => Kind::Scene,
                        "cut" | "ad_start" | "ad_end" | "ad_skip" | "commercial_start"
                        | "program_resume" => Kind::Cut,
                        _ => Kind::Chapter,
                    };
                    add(ms, label, kind)?;
                }
            }
        }
    }
    markers.sort_by_key(|m| m.frame);
    markers.dedup();
    Ok(markers)
}
pub(super) fn chapters(markers: &[Marker], clock: Clock) -> Vec<MarkerSpan> {
    markers
        .iter()
        .filter(|m| m.kind == Kind::Chapter)
        .map(|m| MarkerSpan {
            kind: MarkerKind::Chapter,
            label: m.label.clone(),
            start_ms: clock.ms(m.frame),
            end_ms: clock.ms(m.end_frame.unwrap_or(m.frame)),
        })
        .collect()
}

fn xml(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}
fn file_url(path: &Path) -> R<String> {
    let absolute = std::path::absolute(path).map_err(|e| e.to_string())?;
    let raw = absolute
        .to_str()
        .ok_or("XML requires a Unicode media path")?;
    #[cfg(windows)]
    let raw = raw.trim_start_matches(r"\\?\").replace('\\', "/");
    let mut url = if raw.starts_with("//") {
        "file:".to_owned()
    } else if raw.starts_with('/') {
        "file://localhost".to_owned()
    } else {
        "file://localhost/".to_owned()
    };
    for b in raw.bytes() {
        if b.is_ascii_alphanumeric() || b"/:-._~".contains(&b) {
            url.push(b as char);
        } else {
            write!(url, "%{b:02X}").unwrap();
        }
    }
    Ok(url)
}

#[derive(Serialize)]
pub(super) struct Track {
    pub name: String,
    pub channels: usize,
    pub sample_rate: u32,
    pub source_track: usize,
    pub source_channels: Vec<usize>,
    pub offset_ms: i64,
}
pub(super) struct Sequence {
    pub clock: Clock,
    pub frames: u64,
    pub start: u64,
    pub width: usize,
    pub height: usize,
    pub tracks: Vec<Track>,
    pub markers: Vec<Marker>,
}
impl Sequence {
    pub fn render(&self, media: &Path, receipt: &Value) -> R<(String, String)> {
        let clock = self.clock;
        let frames = self.frames;
        let name = media
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or("Missing media filename")?;
        check_text(name)?;
        let url = file_url(media)?;
        let name = xml(name);
        let display = if clock.drop { "DF" } else { "NDF" };
        let ntsc = if clock.fps.1 == 1001 { "TRUE" } else { "FALSE" };
        let rate = format!(
            "<rate><timebase>{}</timebase><ntsc>{ntsc}</ntsc></rate>",
            clock.nominal
        );
        let tc=format!("<timecode>{rate}<string>{}</string><frame>{}</frame><displayformat>{display}</displayformat></timecode>",clock.tc(self.start),self.start);
        let audio_only = self.width == 0 || self.height == 0;
        let picture=format!("<samplecharacteristics>{rate}<width>{}</width><height>{}</height><fielddominance>none</fielddominance></samplecharacteristics>",self.width,self.height);
        let mut audio = String::new();
        for track in &self.tracks {
            write!(audio,"<audio><samplecharacteristics><samplerate>{}</samplerate></samplecharacteristics><channelcount>{}</channelcount></audio>",track.sample_rate,track.channels).unwrap();
        }
        let mut tracks = String::new();
        let mut index = 0;
        for track in &self.tracks {
            let label = xml(&track.name);
            for _ in 0..track.channels {
                index += 1;
                let file_ref = if audio_only && index == 1 {
                    format!(r#"<file id="media"><name>{name}</name><pathurl>{url}</pathurl>{rate}<duration>{frames}</duration><media>{audio}</media></file>"#)
                } else {
                    r#"<file id="media"/>"#.to_owned()
                };
                write!(tracks,r#"<track><clipitem id="audio-{index}"><name>{label}</name>{rate}<duration>{frames}</duration><start>0</start><end>{frames}</end><in>0</in><out>{frames}</out>{file_ref}<sourcetrack><mediatype>audio</mediatype><trackindex>{index}</trackindex></sourcetrack></clipitem></track>"#).unwrap();
            }
        }
        let mut doc = if audio_only {
            format!(
                r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE xmeml>
<xmeml version="5"><sequence id="sequence"><name>{name}</name><duration>{frames}</duration>{rate}{tc}
<media>"#
            )
        } else {
            format!(
                r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE xmeml>
<xmeml version="5"><sequence id="sequence"><name>{name}</name><duration>{frames}</duration>{rate}{tc}
<media><video><format>{picture}</format><track><clipitem id="video"><name>{name}</name><duration>{frames}</duration>{rate}<start>0</start><end>{frames}</end><in>0</in><out>{frames}</out>
<file id="media"><name>{name}</name><pathurl>{url}</pathurl>{rate}<duration>{frames}</duration><media><video>{picture}</video>{audio}</media></file></clipitem></track></video>"#
            )
        };
        if !tracks.is_empty() {
            write!(doc, "<audio>{tracks}</audio>").unwrap();
        }
        doc.push_str("</media>\n");
        let mut entries = vec![];
        for m in &self.markers {
            let mut entry = json!(m);
            entry["timecode"] = json!(clock.tc(self.start + m.frame));
            entries.push(entry);
            let comment = match m.kind {
                Kind::Chapter => "&lt;CHAPTER&gt;",
                Kind::Cut => "Cut",
                Kind::Scene => "Scene",
            };
            let out = m.end_frame.map_or_else(|| "-1".into(), |f| f.to_string());
            writeln!(doc,"<marker><name>{}</name><comment>{comment}</comment><in>{}</in><out>{out}</out></marker>",xml(&m.label),m.frame).unwrap();
        }
        doc.push_str("</sequence></xmeml>\n");
        let manifest = if audio_only {
            json!({"media":media,"media_kind":"audio","rate":clock.fps,"timebase":clock.nominal,"ntsc":clock.fps.1==1001,
                "display_format":display,"start_frame":self.start,"start_timecode":clock.tc(self.start),
                "duration_frames":frames,"size":Value::Null,"markers":entries,"stems":self.tracks,"delivery":receipt})
        } else {
            json!({"media":media,"rate":clock.fps,"timebase":clock.nominal,"ntsc":clock.fps.1==1001,
                "display_format":display,"start_frame":self.start,"start_timecode":clock.tc(self.start),
                "duration_frames":frames,"size":[self.width,self.height],"markers":entries,"stems":self.tracks,"delivery":receipt})
        };
        Ok((
            doc,
            serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn automatic_cadence_ignores_holds_and_combines_fractional_ticks() {
        assert_eq!(
            source_rate(30000, &[2002, 1001, 1001]).unwrap(),
            (30000, 1001)
        );
        assert_eq!(
            source_rate(90000, &[3754, 3754, 3753, 3754]).unwrap(),
            (24000, 1001)
        );
        assert_eq!(source_rate(90000, &[3000, 3000]).unwrap(), (30, 1));
    }

    #[test]
    fn fractional_clocks_skip_labels_without_skipping_frames() {
        for (n, k) in [(30000, 1), (60000, 2)] {
            let c = Clock::new((n, 1001), None).unwrap();
            assert_eq!(c.tc(1800 * k), format!("00:01:00;{:02}", 2 * k));
            assert_eq!(c.tc(17982 * k), "00:10:00;00");
            assert_eq!(c.tc(107892 * k), "01:00:00;00");
            assert_eq!(c.tc(2589408 * k), "00:00:00;00");
        }
        let c = Clock::new((48000, 2002), None).unwrap();
        assert_eq!(c.fps, (24000, 1001));
        assert_eq!(c.tc(86400), "01:00:00:00");
        assert_eq!(c.frame(3603600, 1000).unwrap(), 86400);
        assert!(Clock::new((24, 1), Some(true)).is_err());
        // High and non-standard positive rational frame rates are accepted without fixed caps.
        let high = Clock::new((240, 1), None).unwrap();
        assert_eq!(high.fps, (240, 1));
        assert_eq!(high.tc(240), "00:00:01:00");
        let custom = Clock::new((25000, 1001), None).unwrap();
        assert_eq!(custom.fps, (25000, 1001));
        let hfr_ntsc = Clock::new((120000, 1001), None).unwrap();
        assert_eq!(hfr_ntsc.fps, (120000, 1001));
        assert!(hfr_ntsc.drop);
    }
}
