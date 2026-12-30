use super::{
    check_cancel,
    transport::{self, Layout, Program, PERIOD},
    CharSize, Cue, CueLine, Result, Rgba, Service, SpanStyle, TextSpan,
};
use crate::{disc_mastering::bdmv_author::mpeg2_crc32, media_pipeline::transport::table_packet};
use std::{
    collections::{BTreeMap, BTreeSet},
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

fn fmt_pct(num: u32, den: u32) -> String {
    let bp = (num * 10000 + den / 2) / den;
    if bp % 100 == 0 {
        format!("{}%", bp / 100)
    } else if bp % 10 == 0 {
        format!("{}.{}%", bp / 100, (bp / 10) % 10)
    } else {
        format!("{}.{:02}%", bp / 100, bp % 100)
    }
}

fn ttml_time(t: i64) -> String {
    format!(
        "{:02}:{:02}:{:02}.{:06}",
        t / 324000000,
        t / 5400000 % 60,
        t / 90000 % 60,
        (t % 90000 * 100 + 4) / 9
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum TextAlign {
    Left,
    Center,
    Right,
}

impl TextAlign {
    fn as_str(self) -> &'static str {
        match self {
            Self::Left => "left",
            Self::Center => "center",
            Self::Right => "right",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum DisplayAlign {
    Before,
    Center,
    After,
}

impl DisplayAlign {
    fn as_str(self) -> &'static str {
        match self {
            Self::Before => "before",
            Self::Center => "center",
            Self::After => "after",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct StyleKey {
    style: SpanStyle,
    rtl: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct RegionSpec {
    origin_x_num: u32,
    origin_x_den: u32,
    origin_y_num: u32,
    origin_y_den: u32,
    extent_w_num: u32,
    extent_w_den: u32,
    extent_h_num: u32,
    extent_h_den: u32,
    display_align: DisplayAlign,
    text_align: TextAlign,
    background: Option<Rgba>,
}

fn line_align(line: &CueLine) -> TextAlign {
    let left_gap = line.column;
    let right_gap = 40u8.saturating_sub(line.column.saturating_add(line.width).min(40));
    if left_gap.abs_diff(right_gap) <= 2 {
        TextAlign::Center
    } else if left_gap < right_gap {
        TextAlign::Left
    } else {
        TextAlign::Right
    }
}

fn region_for_block(lines: &[CueLine]) -> RegionSpec {
    let top_row = u32::from(lines.first().map_or(22, |l| l.row.clamp(1, 24)));
    let bottom_row = u32::from(
        lines
            .iter()
            .map(|l| l.row.saturating_add(l.height.saturating_sub(1)).clamp(1, 24))
            .max()
            .unwrap_or(22),
    );
    let span_rows = bottom_row.saturating_sub(top_row).saturating_add(1);
    let origin_y_num = top_row - 1;
    let origin_y_den = 24;
    let extent_h_num = span_rows.min(24 - origin_y_num).max(1);
    let extent_h_den = 24;

    let min_col = u32::from(lines.iter().map(|l| l.column.min(39)).min().unwrap_or(0));
    let max_end = u32::from(
        lines
            .iter()
            .map(|l| l.column.saturating_add(l.width).clamp(1, 40))
            .max()
            .unwrap_or(40),
    );
    let left_gap = min_col;
    let right_gap = 40u32.saturating_sub(max_end);
    let (text_align, origin_x_num, origin_x_den, extent_w_num, extent_w_den) =
        if left_gap.abs_diff(right_gap) <= 2 {
            if min_col >= 2 && max_end <= 38 {
                (TextAlign::Center, 5, 100, 90, 100)
            } else {
                (TextAlign::Center, 0, 40, 40, 40)
            }
        } else if left_gap < right_gap {
            (
                TextAlign::Left,
                min_col,
                40,
                40u32.saturating_sub(min_col).max(1),
                40,
            )
        } else {
            (TextAlign::Right, 0, 40, max_end.max(1), 40)
        };

    let display_align = if top_row <= 8 {
        DisplayAlign::Before
    } else if bottom_row >= 17 {
        DisplayAlign::After
    } else {
        DisplayAlign::Center
    };

    let bg = lines.first().map(|l| l.row_background);
    let background = bg.filter(|&c| {
        c != Rgba::BLACK
            && c != Rgba::TRANSPARENT
            && lines.iter().all(|l| l.row_background == c)
    });

    RegionSpec {
        origin_x_num,
        origin_x_den,
        origin_y_num,
        origin_y_den,
        extent_w_num,
        extent_w_den,
        extent_h_num,
        extent_h_den,
        display_align,
        text_align,
        background,
    }
}

fn fallback_lines(cue: &Cue) -> Vec<CueLine> {
    if !cue.lines.is_empty() {
        return cue.lines.clone();
    }
    cue.text
        .lines()
        .enumerate()
        .map(|(i, line)| CueLine {
            row: (20 + i as u8).min(24),
            column: 2,
            width: line.chars().count().clamp(1, 36) as u8,
            height: 1,
            row_background: cue.screen_background,
            rtl: false,
            spans: vec![TextSpan {
                text: line.to_owned(),
                style: SpanStyle::default(),
            }],
        })
        .collect()
}

/// Partition a cue's rows into contiguous, non-overlapping region blocks
/// (capped at 4 simultaneously active regions per ETSI EN 303 560 clause 4.2.2).
fn partition_blocks(lines: &[CueLine]) -> Vec<Vec<CueLine>> {
    let mut blocks: Vec<Vec<CueLine>> = Vec::new();
    for line in lines {
        let can_join = blocks.last().is_some_and(|block| {
            let prev = block.last().unwrap();
            let contiguous = line.row <= prev.row.saturating_add(prev.height);
            let same_align = line_align(prev) == line_align(line);
            let same_bg = prev.row_background == line.row_background;
            let same_dir = prev.rtl == line.rtl;
            contiguous && same_align && same_bg && same_dir
        });
        if can_join {
            blocks.last_mut().unwrap().push(line.clone());
        } else {
            blocks.push(vec![line.clone()]);
        }
    }
    while blocks.len() > 4 {
        let mut best = 0usize;
        let mut best_gap = u8::MAX;
        for i in 0..blocks.len() - 1 {
            let prev = blocks[i].last().unwrap();
            let next = blocks[i + 1].first().unwrap();
            let gap = next.row.saturating_sub(prev.row.saturating_add(prev.height));
            if gap < best_gap {
                best_gap = gap;
                best = i;
            }
        }
        let next = blocks.remove(best + 1);
        blocks[best].extend(next);
    }
    blocks
}

fn render_ttml_document(entries: &[(i64, i64, &Cue)], lang: &str) -> String {
    let mut style_ids: BTreeMap<StyleKey, usize> = BTreeMap::new();
    let mut styles: Vec<StyleKey> = Vec::new();
    let mut region_ids: BTreeMap<RegionSpec, usize> = BTreeMap::new();
    let mut regions: Vec<RegionSpec> = Vec::new();

    let mut register_style = |key: StyleKey| -> usize {
        if let Some(&id) = style_ids.get(&key) {
            id
        } else {
            let id = styles.len();
            styles.push(key);
            style_ids.insert(key, id);
            id
        }
    };
    let mut register_region = |spec: RegionSpec| -> usize {
        if let Some(&id) = region_ids.get(&spec) {
            id
        } else {
            let id = regions.len();
            regions.push(spec);
            region_ids.insert(spec, id);
            id
        }
    };

    let mut paragraphs = String::new();
    for &(start, end, cue) in entries {
        let lines = fallback_lines(cue);
        for block in partition_blocks(&lines) {
            let r_id = register_region(region_for_block(&block));
            let rtl = block.first().is_some_and(|l| l.rtl);
            let mut single_style: Option<SpanStyle> = None;
            let mut uniform = true;
            for line in &block {
                for span in &line.spans {
                    match single_style {
                        None => single_style = Some(span.style),
                        Some(prev) if prev == span.style => (),
                        Some(_) => uniform = false,
                    }
                }
            }

            if uniform {
                if let Some(style) = single_style {
                    let s_id = register_style(StyleKey { style, rtl });
                    paragraphs.push_str(&format!(
                        "<p region=\"r{r_id}\" style=\"s{s_id}\" begin=\"{}\" end=\"{}\">",
                        ttml_time(start),
                        ttml_time(end)
                    ));
                    for (li, line) in block.iter().enumerate() {
                        if li > 0 {
                            paragraphs.push_str("<br/>");
                        }
                        for span in &line.spans {
                            paragraphs.push_str(&escape(&span.text));
                        }
                    }
                    paragraphs.push_str("</p>\n");
                }
            } else {
                let mut p_dir = String::new();
                if rtl {
                    let dir_id = register_style(StyleKey {
                        style: SpanStyle::default(),
                        rtl: true,
                    });
                    p_dir = format!(" style=\"s{dir_id}\"");
                }
                paragraphs.push_str(&format!(
                    "<p region=\"r{r_id}\"{p_dir} begin=\"{}\" end=\"{}\">",
                    ttml_time(start),
                    ttml_time(end)
                ));
                for (li, line) in block.iter().enumerate() {
                    if li > 0 {
                        paragraphs.push_str("<br/>");
                    }
                    for span in &line.spans {
                        let s_id = register_style(StyleKey {
                            style: span.style,
                            rtl: false,
                        });
                        paragraphs.push_str(&format!(
                            "<span style=\"s{s_id}\">{}</span>",
                            escape(&span.text)
                        ));
                    }
                }
                paragraphs.push_str("</p>\n");
            }
        }
    }

    let mut out = format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
<tt xmlns=\"http://www.w3.org/ns/ttml\" xmlns:ttp=\"http://www.w3.org/ns/ttml#parameter\" xmlns:tts=\"http://www.w3.org/ns/ttml#styling\" xml:lang=\"{lang}\" ttp:timeBase=\"media\" ttp:cellResolution=\"40 24\" ttp:profile=\"http://www.w3.org/ns/ttml/profile/imsc1/text\">\n\
<head>\n<styling>\n"
    );
    for (id, key) in styles.iter().enumerate() {
        let s = key.style;
        let family = if s.proportional {
            "proportionalSansSerif"
        } else {
            "monospaceSansSerif"
        };
        let font_size = match s.size {
            CharSize::Normal => "1c 1c",
            CharSize::DoubleHeight => "1c 2c",
            CharSize::DoubleWidth => "2c 1c",
            CharSize::DoubleSize => "2c 2c",
        };
        out.push_str(&format!(
            "<style xml:id=\"s{id}\" tts:color=\"{}\" tts:backgroundColor=\"{}\" tts:fontFamily=\"{family}\" tts:fontSize=\"{font_size}\"",
            s.foreground.to_ttml(),
            s.background.to_ttml(),
        ));
        if s.bold {
            out.push_str(" tts:fontWeight=\"bold\"");
        }
        if s.italic {
            out.push_str(" tts:fontStyle=\"italic\"");
        }
        if s.underline {
            out.push_str(" tts:textDecoration=\"underline\"");
        }
        if key.rtl {
            out.push_str(" tts:direction=\"rtl\"");
        }
        out.push_str("/>\n");
    }
    out.push_str("</styling>\n<layout>\n");
    for (id, r) in regions.iter().enumerate() {
        out.push_str(&format!(
            "<region xml:id=\"r{id}\" tts:origin=\"{} {}\" tts:extent=\"{} {}\" tts:displayAlign=\"{}\" tts:textAlign=\"{}\"",
            fmt_pct(r.origin_x_num, r.origin_x_den),
            fmt_pct(r.origin_y_num, r.origin_y_den),
            fmt_pct(r.extent_w_num, r.extent_w_den),
            fmt_pct(r.extent_h_num, r.extent_h_den),
            r.display_align.as_str(),
            r.text_align.as_str(),
        ));
        if let Some(bg) = r.background {
            out.push_str(&format!(" tts:backgroundColor=\"{}\"", bg.to_ttml()));
        }
        out.push_str("/>\n");
    }
    out.push_str("</layout>\n</head>\n<body><div>\n");
    out.push_str(&paragraphs);
    out.push_str("</div></body></tt>\n");
    out
}

fn vtt_color_class(fg: Rgba, bg: Rgba) -> Option<String> {
    if fg == Rgba::WHITE && bg == Rgba::BLACK {
        return None;
    }
    Some(format!(
        "c{:02x}{:02x}{:02x}{:02x}_{:02x}{:02x}{:02x}{:02x}",
        fg.r, fg.g, fg.b, fg.a, bg.r, bg.g, bg.b, bg.a
    ))
}

fn render_vtt_span(span: &TextSpan) -> String {
    let mut text = escape(&span.text);
    if let Some(class) = vtt_color_class(span.style.foreground, span.style.background) {
        text = format!("<c.{class}>{text}</c>");
    }
    if span.style.underline {
        text = format!("<u>{text}</u>");
    }
    if span.style.italic {
        text = format!("<i>{text}</i>");
    }
    if span.style.bold {
        text = format!("<b>{text}</b>");
    }
    text
}

fn render_srt_span(span: &TextSpan) -> String {
    let mut text = escape(&span.text);
    if span.style.foreground != Rgba::WHITE && span.style.foreground.a > 0 {
        text = format!(
            "<font color=\"{}\">{text}</font>",
            span.style.foreground.to_ttml()
        );
    }
    if span.style.underline {
        text = format!("<u>{text}</u>");
    }
    if span.style.italic {
        text = format!("<i>{text}</i>");
    }
    if span.style.bold {
        text = format!("<b>{text}</b>");
    }
    text
}

fn render_cue_markup(cue: &Cue, format: &str) -> String {
    if cue.lines.is_empty() {
        return escape(&cue.text);
    }
    cue.lines
        .iter()
        .map(|line| {
            line.spans
                .iter()
                .map(|span| {
                    if format == "vtt" {
                        render_vtt_span(span)
                    } else {
                        render_srt_span(span)
                    }
                })
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join("\n")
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
    if format == "ttml" {
        check_cancel(cancel)?;
        let entries: Vec<(i64, i64, &Cue)> = cues.iter().map(|c| (c.start, c.end, c)).collect();
        let document = render_ttml_document(&entries, lang);
        return write(out, document.as_bytes());
    }
    if format == "vtt" {
        write(out, b"WEBVTT\n\n")?;
        let mut color_classes: BTreeSet<(String, Rgba, Rgba)> = BTreeSet::new();
        for cue in cues {
            for line in &cue.lines {
                for span in &line.spans {
                    if let Some(class) =
                        vtt_color_class(span.style.foreground, span.style.background)
                    {
                        color_classes.insert((class, span.style.foreground, span.style.background));
                    }
                }
            }
        }
        if !color_classes.is_empty() {
            let mut css = String::from("STYLE\n");
            for (class, fg, bg) in color_classes {
                css.push_str(&format!(
                    "::cue(.{class}) {{ color: {}; background-color: {}; }}\n",
                    fg.to_ttml(),
                    bg.to_ttml()
                ));
            }
            css.push('\n');
            write(out, css.as_bytes())?;
        }
    }
    for (i, cue) in cues.iter().enumerate() {
        check_cancel(cancel)?;
        let sep = if format == "srt" { ',' } else { '.' };
        let index = if format == "srt" {
            format!("{}\n", i + 1)
        } else {
            String::new()
        };
        let start = stamp(cue.start, sep);
        let end = stamp(cue.end, sep);
        if start == end {
            return Err("Subtitle interval is shorter than the output timestamp precision".into());
        }
        let body = render_cue_markup(cue, format);
        let block = format!("{index}{start} --> {end}\n{body}\n\n");
        write(out, block.as_bytes())?;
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
            render_ttml_document(&[(0, duration, cue)], &self.service.language)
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

    #[test]
    fn ttml_vtt_and_srt_preserve_per_span_styles_positions_rtl_and_region_cap() {
        let styled_cue = Cue {
            start: 90000,
            end: 270000,
            text: "TOP\nSpeaker: Hi\nWIDE\nשלום".into(),
            screen_background: Rgba::BLACK,
            lines: vec![
                CueLine {
                    row: 2,
                    column: 18,
                    width: 3,
                    height: 1,
                    row_background: Rgba::from_rgb4(0, 0, 7),
                    rtl: false,
                    spans: vec![TextSpan {
                        text: "TOP".into(),
                        style: SpanStyle {
                            foreground: Rgba::from_rgb4(15, 15, 0),
                            background: Rgba::from_rgb4(0, 0, 15),
                            size: CharSize::Normal,
                            underline: true,
                            bold: true,
                            italic: false,
                            proportional: true,
                            flash: super::super::FlashMode::Steady,
                        },
                    }],
                },
                CueLine {
                    row: 10,
                    column: 2,
                    width: 11,
                    height: 2,
                    row_background: Rgba::BLACK,
                    rtl: false,
                    spans: vec![
                        TextSpan {
                            text: "Speaker: ".into(),
                            style: SpanStyle {
                                foreground: Rgba::from_rgb4(0, 15, 15),
                                background: Rgba::TRANSPARENT,
                                size: CharSize::DoubleHeight,
                                underline: false,
                                bold: false,
                                italic: true,
                                proportional: false,
                                flash: super::super::FlashMode::Steady,
                            },
                        },
                        TextSpan {
                            text: "Hi".into(),
                            style: SpanStyle {
                                foreground: Rgba::from_rgb4(15, 7, 0),
                                background: Rgba::BLACK,
                                size: CharSize::DoubleSize,
                                underline: false,
                                bold: true,
                                italic: true,
                                proportional: true,
                                flash: super::super::FlashMode::Steady,
                            },
                        },
                    ],
                },
                CueLine {
                    row: 15,
                    column: 30,
                    width: 8,
                    height: 1,
                    row_background: Rgba::BLACK,
                    rtl: false,
                    spans: vec![TextSpan {
                        text: "WIDE".into(),
                        style: SpanStyle {
                            size: CharSize::DoubleWidth,
                            ..SpanStyle::default()
                        },
                    }],
                },
                CueLine {
                    row: 19,
                    column: 18,
                    width: 4,
                    height: 1,
                    row_background: Rgba::BLACK,
                    rtl: true,
                    spans: vec![TextSpan {
                        text: "שלום".into(),
                        style: SpanStyle::default(),
                    }],
                },
                // 5th non-contiguous row near row 19 verifies EN 303 560 §4.2.2 cap of <= 4 active regions.
                CueLine {
                    row: 21,
                    column: 18,
                    width: 4,
                    height: 1,
                    row_background: Rgba::BLACK,
                    rtl: false,
                    spans: vec![TextSpan {
                        text: "LAST".into(),
                        style: SpanStyle::default(),
                    }],
                },
            ],
        };

        let cancel = AtomicBool::new(false);
        let mut ttml_bytes = Vec::new();
        sidecar(&mut ttml_bytes, &[styled_cue.clone()], "eng", "ttml", &cancel).unwrap();
        let ttml = String::from_utf8(ttml_bytes).unwrap();
        assert!(ttml.contains(r##"ttp:cellResolution="40 24""##), "{ttml}");
        assert!(ttml.contains(r##"tts:color="#FFFF00""##), "{ttml}");
        assert!(ttml.contains(r##"tts:backgroundColor="#0000FF""##), "{ttml}");
        assert!(ttml.contains(r##"tts:backgroundColor="transparent""##), "{ttml}");
        assert!(ttml.contains(r##"tts:color="#FF7700""##), "{ttml}");
        assert!(ttml.contains(r##"tts:fontFamily="proportionalSansSerif""##), "{ttml}");
        assert!(ttml.contains(r##"tts:fontFamily="monospaceSansSerif""##), "{ttml}");
        assert!(ttml.contains(r##"tts:fontSize="1c 2c""##), "{ttml}");
        assert!(ttml.contains(r##"tts:fontSize="2c 1c""##), "{ttml}");
        assert!(ttml.contains(r##"tts:fontSize="2c 2c""##), "{ttml}");
        assert!(ttml.contains(r##"tts:fontWeight="bold""##), "{ttml}");
        assert!(ttml.contains(r##"tts:fontStyle="italic""##), "{ttml}");
        assert!(ttml.contains(r##"tts:textDecoration="underline""##), "{ttml}");
        assert!(ttml.contains(r##"tts:direction="rtl""##), "{ttml}");
        assert!(ttml.contains(r##"tts:displayAlign="before""##), "{ttml}");
        assert!(ttml.contains(r##"tts:displayAlign="after""##), "{ttml}");
        assert!(ttml.contains(r##"tts:textAlign="left""##), "{ttml}");
        assert!(ttml.contains(r##"tts:textAlign="right""##), "{ttml}");
        assert!(ttml.contains(r##"tts:backgroundColor="#000077""##), "{ttml}");
        assert!(ttml.contains(r##"<span style="##), "{ttml}");
        assert!(ttml.matches("<region ").count() <= 4, "{ttml}");

        let mut vtt_bytes = Vec::new();
        sidecar(&mut vtt_bytes, &[styled_cue.clone()], "eng", "vtt", &cancel).unwrap();
        let vtt = String::from_utf8(vtt_bytes).unwrap();
        assert!(vtt.contains("STYLE\n"), "{vtt}");
        assert!(vtt.contains("color: #FFFF00; background-color: #0000FF;"), "{vtt}");
        assert!(vtt.contains("<b><u><c.") && vtt.contains("<i><c."), "{vtt}");

        let mut srt_bytes = Vec::new();
        sidecar(&mut srt_bytes, &[styled_cue], "eng", "srt", &cancel).unwrap();
        let srt = String::from_utf8(srt_bytes).unwrap();
        assert!(srt.contains(r##"<b><u><font color="#FFFF00">TOP</font></u></b>"##), "{srt}");
        assert!(srt.contains(r##"<b><i><font color="#FF7700">Hi</font></i></b>"##), "{srt}");
    }
}
