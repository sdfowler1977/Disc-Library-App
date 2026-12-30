use super::{
    check_cancel,
    transport::{self, Layout, Program, PERIOD},
    Cue, Result, Service,
};
use crate::{disc_mastering::bdmv_author::mpeg2_crc32, media_pipeline::transport::table_packet};
use std::{
    collections::BTreeMap,
    fs::{self, File, OpenOptions},
    io::{self, BufWriter, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, AtomicU64, Ordering},
};

pub(super) struct Staged {
    path: PathBuf,
    file: Option<BufWriter<File>>,
}

impl Staged {
    pub fn new(output: &Path) -> Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        loop {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = output.with_file_name(format!(".teletext-{}-{id}.part", std::process::id()));
            if path == output {
                continue;
            }
            match OpenOptions::new().create_new(true).write(true).open(&path) {
                Ok(file) => {
                    return Ok(Self {
                        path,
                        file: Some(BufWriter::new(file)),
                    })
                }
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(format!("Cannot stage subtitle output: {e}")),
            }
        }
    }
    pub fn writer(&mut self) -> &mut BufWriter<File> {
        self.file.as_mut().unwrap()
    }
    pub fn publish(mut self, output: &Path, cancel: &AtomicBool) -> Result<u64> {
        let mut file = self.file.take().unwrap();
        file.flush()
            .and_then(|_| file.get_ref().sync_all())
            .map_err(|e| e.to_string())?;
        let size = file.get_ref().metadata().map_err(|e| e.to_string())?.len();
        if size == 0 {
            return Err("Empty subtitle output".into());
        }
        drop(file);
        check_cancel(cancel)?;
        fs::rename(&self.path, output)
            .map_err(|e| format!("Cannot publish {}: {e}", output.display()))?;
        self.path.clear();
        Ok(size)
    }
}
impl Drop for Staged {
    fn drop(&mut self) {
        drop(self.file.take());
        if !self.path.as_os_str().is_empty() {
            let _ = fs::remove_file(&self.path);
        }
    }
}

fn stamp(t: i64, separator: char) -> String {
    let ms = (t as u64 + 45) / 90;
    format!(
        "{:02}:{:02}:{:02}{separator}{:03}",
        ms / 3600000,
        ms / 60000 % 60,
        ms / 1000 % 60,
        ms % 1000
    )
}

fn escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn header(lang: &str) -> String {
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<tt xmlns="http://www.w3.org/ns/ttml" xmlns:ttp="http://www.w3.org/ns/ttml#parameter" xmlns:tts="http://www.w3.org/ns/ttml#styling" xml:lang="{lang}" ttp:timeBase="media" ttp:profile="http://www.w3.org/ns/ttml/profile/imsc1/text">
<head><layout><region xml:id="captions" tts:origin="5% 5%" tts:extent="90% 90%" tts:displayAlign="after"/></layout></head>
<body region="captions"><div tts:textAlign="center">
"#
    )
}
const FOOTER: &str = "</div></body></tt>\n";

fn paragraph(start: i64, end: i64, text: &str) -> String {
    let time = |t: i64| {
        format!(
            "{:02}:{:02}:{:02}.{:06}",
            t / 324000000,
            t / 5400000 % 60,
            t / 90000 % 60,
            (t % 90000 * 100 + 4) / 9
        )
    };
    format!(
        "<p begin=\"{}\" end=\"{}\">{}</p>\n",
        time(start),
        time(end),
        escape(text).replace('\n', "<br/>")
    )
}

fn write(out: &mut impl Write, data: &[u8]) -> Result<()> {
    out.write_all(data)
        .map_err(|e| format!("Subtitle output: {e}"))
}

pub(super) fn sidecar(
    out: &mut impl Write,
    cues: &[Cue],
    lang: &str,
    format: &str,
    cancel: &AtomicBool,
) -> Result<()> {
    match format {
        "vtt" => write(out, b"WEBVTT\n\n")?,
        "ttml" => write(out, header(lang).as_bytes())?,
        _ => (),
    }
    for (i, cue) in cues.iter().enumerate() {
        check_cancel(cancel)?;
        let block = if format == "ttml" {
            paragraph(cue.start, cue.end, &cue.text)
        } else {
            let sep = if format == "srt" { ',' } else { '.' };
            let index = if format == "srt" {
                format!("{}\n", i + 1)
            } else {
                String::new()
            };
            let start = stamp(cue.start, sep);
            let end = stamp(cue.end, sep);
            if start == end {
                return Err(
                    "Subtitle interval is shorter than the output timestamp precision".into(),
                );
            }
            format!("{index}{start} --> {end}\n{}\n\n", escape(&cue.text))
        };
        write(out, block.as_bytes())?;
    }
    if format == "ttml" {
        write(out, FOOTER.as_bytes())?;
    }
    Ok(())
}

// EN 303 560 §5.2.3.3 limits a segment's activation to five seconds.
const ACTIVATION: i64 = 5 * 90000;

pub(super) struct Track<'a> {
    pub service: &'a Service,
    pub program: &'a Program,
    pub target: u16,
    pub origin: i64,
    pub duration: i64,
    pub cues: &'a [Cue],
}

impl Track<'_> {
    fn program_map(&self, mut section: Vec<u8>) -> Result<Vec<u8>> {
        if section.len() < 16 || section[0] != 2 || mpeg2_crc32(&section) != 0 {
            return Err("Cannot add a track to a damaged program map".into());
        }
        if u16::from_be_bytes([section[3], section[4]]) != self.program.number {
            return Ok(section);
        }
        section.truncate(section.len() - 4);
        section[5] = (section[5] & 0xc1) | (section[5].wrapping_add(2) & 0x3e);
        // Private PES, extension descriptor, three-byte language, purpose,
        // unknown TTS suitability, one IMSC text profile, no optional label.
        section.extend_from_slice(&[
            6,
            0xe0 | (self.target >> 8) as u8,
            self.target as u8,
            0xf0,
            10,
            0x7f,
            8,
            0x20,
        ]);
        section.extend_from_slice(self.service.language.as_bytes());
        section.extend_from_slice(&[
            if self.service.hearing_impaired {
                0x48
            } else {
                8
            },
            1,
            1,
            0,
        ]);
        let length = section.len() + 1;
        if length > 1021 {
            return Err("No room for another stream in the program map".into());
        }
        section[1] = (section[1] & 0xf0) | ((length >> 8) as u8);
        section[2] = length as u8;
        section.extend_from_slice(&mpeg2_crc32(&section).to_be_bytes());
        Ok(section)
    }

    fn segment(&self, start: i64, cue: Option<&Cue>) -> Result<Vec<u8>> {
        // Segment-local media time zero maps exactly to the original 90 kHz
        // PTS. No millisecond quantization is applied to the PES clock.
        let document = if let Some(cue) = cue {
            let duration = (cue.end - start).min(ACTIVATION);
            header(&self.service.language) + &paragraph(0, duration, &cue.text) + FOOTER
        } else {
            r#"<tt xml:lang="" xmlns="http://www.w3.org/ns/ttml"/>"#.into()
        };
        let len = u16::try_from(document.len() + 22).map_err(|_| "Subtitle exceeds PES length")?;
        let pts = (self.origin + start).rem_euclid(PERIOD) as u64;
        let mut pes = vec![
            0,
            0,
            1,
            0xbd,
            (len >> 8) as u8,
            len as u8,
            0x84,
            0x80,
            5,
            0x21 | ((pts >> 29) as u8 & 14),
            (pts >> 22) as u8,
            ((pts >> 14) as u8 & 254) | 1,
            (pts >> 7) as u8,
            ((pts << 1) as u8) | 1,
        ];
        pes.extend_from_slice(&[0, 0, 0, 0, 0, 0, 1, 1]);
        pes.extend_from_slice(&(document.len() as u16).to_be_bytes());
        pes.extend_from_slice(document.as_bytes());
        pes.extend_from_slice(&mpeg2_crc32(&pes[14..]).to_be_bytes());
        Ok(pes)
    }

    pub fn embed(
        &self,
        file: &mut File,
        layout: Layout,
        io: usize,
        out: &mut impl Write,
        cancel: &AtomicBool,
    ) -> Result<()> {
        let mut tables = BTreeMap::new();
        let mut map_count = 0;
        let mut text_count = 0;
        let mut mapped = false;
        let mut next = 0;
        let mut index = 0;
        let mut now = 0;
        let mut reference = self.origin;
        let last = self.cues.last().unwrap().start.max(self.duration);
        let mut emit = |through: i64, out: &mut dyn Write| -> Result<()> {
            while next <= through && next <= last {
                check_cancel(cancel)?;
                while self.cues.get(index).is_some_and(|c| c.end <= next) {
                    index += 1;
                }
                let upcoming = self.cues.get(index);
                let active = upcoming.filter(|c| c.start <= next);
                let pes = self.segment(next, active)?;
                packetize(out, self.target, &mut text_count, &pes)?;
                next = match active {
                    Some(_) => self
                        .cues
                        .get(index + 1)
                        .map_or(next + ACTIVATION, |c| c.start.min(next + ACTIVATION)),
                    None => upcoming.map_or(next + ACTIVATION, |c| c.start.min(next + ACTIVATION)),
                };
            }
            Ok(())
        };
        layout.read(file, io, cancel, |pkt| {
            if pkt.pid == self.program.pmt {
                if pkt.damaged {
                    return Err("Cannot rewrite a damaged or scrambled program map".into());
                }
                if pkt.pcr.is_some() {
                    return Err("Program map shares a clock packet".into());
                }
                if !pkt.payload.is_empty() {
                    for section in table_packet(pkt.pid, pkt.start, pkt.payload, &mut tables)? {
                        let mut payload = vec![0];
                        payload.extend(self.program_map(section)?);
                        packetize(out, pkt.pid, &mut map_count, &payload)?;
                        mapped = true;
                    }
                }
                return Ok(());
            }
            // Interleave text with the PES for the corresponding media
            // presentation, ahead of the slower program clock where possible.
            let presentation =
                (pkt.start && !pkt.damaged && self.program.streams.contains(&pkt.pid))
                    .then(|| transport::pes_time(pkt.payload))
                    .flatten();
            if let Some(stamp) =
                presentation.or_else(|| pkt.pcr.filter(|_| pkt.pid == self.program.pcr))
            {
                reference = transport::nearest(stamp, reference);
                now = now.max(reference - self.origin);
            }
            if mapped {
                emit(now, out)?;
            }
            write(out, pkt.bytes)
        })?;
        if !mapped || tables.values().any(|t| !t.is_empty()) {
            return Err("Missing or incomplete output program map".into());
        }
        emit(last, out)
    }
}

fn packetize(out: &mut dyn Write, pid: u16, count: &mut u8, payload: &[u8]) -> Result<()> {
    for (index, part) in payload.chunks(184).enumerate() {
        let mut b = [0xff; 188];
        b[0] = 0x47;
        b[1] = if index == 0 { 0x40 } else { 0 } | (pid >> 8) as u8;
        b[2] = pid as u8;
        b[3] = 0x10 | *count;
        *count = (*count + 1) & 15;
        let fill = 184 - part.len();
        if fill != 0 {
            b[3] |= 0x20;
            b[4] = (fill - 1) as u8;
            if fill > 1 {
                b[5] = 0;
            }
        }
        b[4 + fill..].copy_from_slice(part);
        out.write_all(&b)
            .map_err(|e| format!("Transport output: {e}"))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cancellation_at_publication_preserves_existing_file() {
        let dir = Path::new("bloat/tmp").join(format!("cancel-subtitles-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let output = dir.join("speech.srt");
        fs::write(&output, b"existing").unwrap();
        let mut stage = Staged::new(&output).unwrap();
        write(stage.writer(), b"new subtitles").unwrap();
        assert!(stage.publish(&output, &AtomicBool::new(true)).is_err());
        assert_eq!(fs::read(&output).unwrap(), b"existing");
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
        fs::remove_dir_all(dir).unwrap();
    }
}
