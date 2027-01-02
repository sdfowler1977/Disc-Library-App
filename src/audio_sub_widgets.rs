//! The subtitles and chapters widget and the audio mastering widget and the
//! bindings that carry them: the two declarations, the surfaces that read
//! them and the commands the product dispatches from them.
//!
//! The subtitles and chapters widget binds the chapter measurement of
//! [`crate::scene_chapters`] and the subtitle selection of [`crate::dvd_nav`];
//! the audio mastering widget binds the loudness and mastering chain of
//! [`crate::audio_mastering`]. Both declarations are held here as compiled
//! strings, the way the other widget bindings hold theirs, so the product
//! reads the declaration from the binary and the file on disk is the source
//! of the compiled copy.

use std::sync::OnceLock;

use serde_json::{json, Value};

use crate::audio_mastering::{
    self, DownmixTarget, LowFrequencyRouting, LoudnessReport, MasteringReport, MasteringRequest,
    Soundtrack,
};
use crate::design_widgets::{Declaration, WIDGET, WIDGET_CATALOG};
use crate::disc::R;
use crate::dvd_nav::{DiscNavigation, Navigator, NavStream, NavTitle};
use crate::scene_chapters::{self, AudioReading, ChapterFacts, ChapterSettings, Chapters, Timing};
use crate::scene_qc::Picture;

// ---------------------------------------------------------------------------
// The declarations
// ---------------------------------------------------------------------------

/// The path of the subtitles and chapters widget declaration.
pub const SUBTITLES_CHAPTERS_WIDGET_FILE: &str =
    "src/ui_assets/widgets/widget.disc-library.subtitles-chapters.dzv3";

/// The path of the audio mastering widget declaration.
pub const AUDIO_MASTERING_WIDGET_FILE: &str =
    "src/ui_assets/widgets/widget.disc-library.audio-mastering.dzv3";

/// The subtitles and chapters widget declaration, compiled into the program.
pub const SUBTITLES_CHAPTERS_SOURCE: &str =
    include_str!("ui_assets/widgets/widget.disc-library.subtitles-chapters.dzv3");

/// The audio mastering widget declaration, compiled into the program.
pub const AUDIO_MASTERING_SOURCE: &str =
    include_str!("ui_assets/widgets/widget.disc-library.audio-mastering.dzv3");

/// The identifier of the subtitles and chapters widget.
pub const SUBTITLES_CHAPTERS_ID: &str = "widget.disc-library.subtitles-chapters";

/// The identifier of the audio mastering widget.
pub const AUDIO_MASTERING_ID: &str = "widget.disc-library.audio-mastering";

/// The data contract the subtitles and chapters widget draws.
pub const SUBTITLES_CHAPTERS_DATA_CONTRACT: &str = "disc-library.chapters";

/// The data contract the audio mastering widget draws.
pub const AUDIO_MASTERING_DATA_CONTRACT: &str = "disc-library.loudness";

/// The commands the subtitles and chapters widget declares: the node that
/// carries each command and the command name. Every entry is wired to a
/// handler on [`SubtitlesChaptersSurface`] and back, and the tests pin the
/// list both ways.
pub const SUBTITLES_CHAPTERS_COMMANDS: [(&str, &str); 6] = [
    (
        "widget.disc-library.subtitles-chapters.actions.export_chapters",
        "export_chapters",
    ),
    (
        "widget.disc-library.subtitles-chapters.actions.name_chapters",
        "name_chapters",
    ),
    (
        "widget.disc-library.subtitles-chapters.actions.next_subtitle",
        "next_subtitle",
    ),
    (
        "widget.disc-library.subtitles-chapters.actions.previous_subtitle",
        "previous_subtitle",
    ),
    (
        "widget.disc-library.subtitles-chapters.actions.select_subtitle",
        "select_subtitle",
    ),
    (
        "widget.disc-library.subtitles-chapters.actions.subtitles_off",
        "subtitles_off",
    ),
];

/// The commands the audio mastering widget declares: the node that carries
/// each command and the command name. Every entry is wired to a handler on
/// [`AudioMasteringSurface`] and back, and the tests pin the list both ways.
pub const AUDIO_MASTERING_COMMANDS: [(&str, &str); 9] = [
    (
        "widget.disc-library.audio-mastering.actions.apply_mastering",
        "apply_mastering",
    ),
    (
        "widget.disc-library.audio-mastering.actions.export_report",
        "export_report",
    ),
    (
        "widget.disc-library.audio-mastering.actions.load_media",
        "load_media",
    ),
    (
        "widget.disc-library.audio-mastering.actions.measure_loudness",
        "measure_loudness",
    ),
    (
        "widget.disc-library.audio-mastering.actions.output_format",
        "output_format",
    ),
    (
        "widget.disc-library.audio-mastering.actions.save_mastered",
        "save_mastered",
    ),
    (
        "widget.disc-library.audio-mastering.actions.select_arrangement",
        "select_arrangement",
    ),
    (
        "widget.disc-library.audio-mastering.actions.select_low_frequency",
        "select_low_frequency",
    ),
    (
        "widget.disc-library.audio-mastering.actions.set_target_loudness",
        "set_target_loudness",
    ),
];

/// The subtitles and chapters widget declaration.
///
/// Panics when the declaration cannot be read, which is an authoring error
/// the tests catch rather than a state the running surface can reach.
pub fn subtitles_chapters_declaration() -> &'static Declaration {
    static DECLARATION: OnceLock<Declaration> = OnceLock::new();
    DECLARATION.get_or_init(|| {
        crate::design_widgets::parse_runtime(
            SUBTITLES_CHAPTERS_SOURCE,
            &WIDGET,
            WIDGET_CATALOG,
            "widget",
        )
        .unwrap_or_else(|error| {
            panic!("the subtitles and chapters declaration is unreadable: {error}")
        })
    })
}

/// The audio mastering widget declaration.
///
/// Panics when the declaration cannot be read, which is an authoring error
/// the tests catch rather than a state the running surface can reach.
pub fn audio_mastering_declaration() -> &'static Declaration {
    static DECLARATION: OnceLock<Declaration> = OnceLock::new();
    DECLARATION.get_or_init(|| {
        crate::design_widgets::parse_runtime(
            AUDIO_MASTERING_SOURCE,
            &WIDGET,
            WIDGET_CATALOG,
            "widget",
        )
        .unwrap_or_else(|error| panic!("the audio mastering declaration is unreadable: {error}"))
    })
}

/// Validate both shipped audio/subtitle widget declarations against the widget catalog.
#[allow(dead_code)]
pub fn validate_shipped_declarations() -> R<()> {
    let sub = crate::design_widgets::parse(
        SUBTITLES_CHAPTERS_SOURCE,
        &WIDGET,
        WIDGET_CATALOG,
        "widget",
    )?;
    let _ = declared_commands(&sub);
    let _ = SUBTITLES_CHAPTERS_WIDGET_FILE;
    let _ = SUBTITLES_CHAPTERS_DATA_CONTRACT;
    let _ = SUBTITLES_CHAPTERS_COMMANDS;
    let aud = crate::design_widgets::parse(AUDIO_MASTERING_SOURCE, &WIDGET, WIDGET_CATALOG, "widget")?;
    let _ = declared_commands(&aud);
    let _ = AUDIO_MASTERING_WIDGET_FILE;
    let _ = AUDIO_MASTERING_DATA_CONTRACT;
    let _ = AUDIO_MASTERING_COMMANDS;
    Ok(())
}

/// Render the subtitles-and-chapters widget binding view for a measured media clip.
pub fn subtitles_chapters_widget_view(
    label: &str,
    pictures: &[Picture],
    audio: Option<&AudioReading>,
    timing: &Timing,
    subtitle_streams: Vec<NavStream>,
) -> R<Value> {
    let mut surface = SubtitlesChaptersSurface::new(label, pictures, audio, timing, subtitle_streams)?;
    let geom = surface.geometry()?;
    let chapters = surface
        .chapter_rows()
        .into_iter()
        .map(|row| {
            json!({
                "number": row.number,
                "start": row.start,
                "end": row.end,
                "kind": row.kind,
                "name": row.name,
                "lines": row.lines(),
            })
        })
        .collect::<Vec<_>>();
    let trims = surface
        .trim_rows()
        .into_iter()
        .map(|row| {
            json!({
                "first": row.first,
                "frames": row.frames,
                "reason": row.reason,
                "lines": row.lines(),
            })
        })
        .collect::<Vec<_>>();
    let audio_view = surface.audio_summary();
    let subtitles = surface
        .subtitle_rows()
        .into_iter()
        .map(|row| {
            json!({
                "number": row.number,
                "language": row.language,
                "channels": row.channels,
                "selected": row.selected,
                "lines": row.lines(),
            })
        })
        .collect::<Vec<_>>();
    let exported = surface.run("export_chapters", None).ok().flatten();
    Ok(json!({
        "widget": SUBTITLES_CHAPTERS_ID,
        "contract": SUBTITLES_CHAPTERS_DATA_CONTRACT,
        "commands": declared_commands(surface.declaration()),
        "geometry": {
            "row_height_dip": geom.row_height_dip,
            "gap_dip": geom.gap_dip,
        },
        "status": surface.status_lines(),
        "chapters": chapters,
        "trims": trims,
        "audio": {
            "available": audio_view.available,
            "frames": audio_view.frames,
            "gaps": audio_view.gaps,
            "note": audio_view.note,
            "lines": audio_view.lines(),
        },
        "subtitles": subtitles,
        "exported_chapters": exported,
    }))
}

/// Collect every command a declaration carries, as the node that declares it
/// and the command name, in a stable order.
pub fn declared_commands(declaration: &Declaration) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = declaration
        .nodes
        .iter()
        .filter_map(|node| {
            node.text("command")
                .map(|command| (node.id.clone(), command.to_owned()))
        })
        .collect();
    out.sort();
    out
}

// ---------------------------------------------------------------------------
// The shared view helpers
// ---------------------------------------------------------------------------

/// The panel geometry a widget draws its rows with, read from the
/// declaration's own geometry tokens.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PanelGeometry {
    /// The row height the panel declares, in DIP.
    pub row_height_dip: f32,
    /// The gap the panel declares, in DIP.
    pub gap_dip: f32,
}

/// Read one widget's panel geometry tokens out of its declaration.
fn panel_geometry(declaration: &Declaration, panel_id: &str) -> R<PanelGeometry> {
    Ok(PanelGeometry {
        row_height_dip: declaration.token(&format!("{panel_id}/row_height_dip"))? as f32,
        gap_dip: declaration.token(&format!("{panel_id}/gap_dip"))? as f32,
    })
}

/// Parse the JSON argument object a command carries.
fn parse_args(args: Option<&str>) -> R<Value> {
    let text = args.ok_or_else(|| "The command needs its arguments.".to_owned())?;
    serde_json::from_str(text)
        .map_err(|error| format!("The command arguments are not JSON: {error}"))
}

/// One text field of a command's arguments.
fn string_field(args: &Value, key: &str) -> R<String> {
    args.get(key)
        .and_then(|value| value.as_str())
        .map(str::to_owned)
        .ok_or_else(|| format!("The command arguments must carry {key} as text."))
}

/// One whole number field of a command's arguments.
fn u64_field(args: &Value, key: &str) -> R<u64> {
    args.get(key)
        .and_then(|value| value.as_u64())
        .ok_or_else(|| format!("The command arguments must carry {key} as a whole number."))
}

/// One decimal number field of a command's arguments.
fn f64_field(args: &Value, key: &str) -> R<f64> {
    args.get(key)
        .and_then(|value| value.as_f64())
        .ok_or_else(|| format!("The command arguments must carry {key} as a number."))
}

/// Refuse a number that does not fit the field the engine reads it into.
fn fit(name: &str, value: u64, maximum: u64) -> R<u64> {
    if value > maximum {
        return Err(format!("The command arguments carry a {name} out of range."));
    }
    Ok(value)
}

/// Stamp a span of milliseconds the way the chapter list stamps them.
fn stamp(millis: u64) -> String {
    format!(
        "{:02}:{:02}:{:02}.{:03}",
        millis / 3_600_000,
        (millis / 60_000) % 60,
        (millis / 1_000) % 60,
        millis % 1_000
    )
}

// ---------------------------------------------------------------------------
// The subtitles and chapters binding
// ---------------------------------------------------------------------------

/// One chapter of the measured list, as the chapter list shows it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChapterRow {
    /// The position of the chapter in the list, from one.
    pub number: usize,
    /// The start of the chapter, stamped.
    pub start: String,
    /// The end of the chapter, stamped.
    pub end: String,
    /// The plain name of the boundary kind the chapter opens on.
    pub kind: &'static str,
    /// The name the chapter carries, or the placeholder.
    pub name: String,
}

impl ChapterRow {
    /// The plain lines the chapter list shows for this chapter.
    pub fn lines(&self) -> Vec<String> {
        vec![
            format!("{}. {} to {}", self.number, self.start, self.end),
            format!("Kind: {}.", self.kind),
            format!("Name: {}.", self.name),
        ]
    }
}

/// One trim mark, as the trim list shows it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrimRow {
    /// The first frame the trim covers.
    pub first: u64,
    /// How many frames the trim covers.
    pub frames: u64,
    /// The plain reason the range sits in.
    pub reason: &'static str,
}

impl TrimRow {
    /// The plain lines the trim list shows for this mark.
    pub fn lines(&self) -> Vec<String> {
        vec![format!(
            "First frame {}, {} frames, {}.",
            self.first, self.frames, self.reason
        )]
    }
}

/// The audio summary, as the audio summary panel shows it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioSummaryView {
    /// Whether a decoded audio track was measured.
    pub available: bool,
    /// How many audio frames the measurement holds.
    pub frames: u64,
    /// How many silent runs the measurement counted.
    pub gaps: usize,
    /// The note the measurement carries.
    pub note: String,
}

impl AudioSummaryView {
    /// The plain lines the audio summary panel shows.
    pub fn lines(&self) -> Vec<String> {
        vec![
            format!(
                "Audio available: {}.",
                if self.available { "yes" } else { "no" }
            ),
            format!("Decoded frames: {}.", self.frames),
            format!("Silent runs: {}.", self.gaps),
            format!("Note: {}.", self.note),
        ]
    }
}

/// One subtitle stream, as the subtitle list shows it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SubtitleRow {
    /// The number the stream carries.
    pub number: u8,
    /// The language the stream speaks.
    pub language: String,
    /// How many audio channels the stream carries.
    pub channels: u8,
    /// Whether the stream is the one in force.
    pub selected: bool,
}

impl SubtitleRow {
    /// The plain lines the subtitle list shows for this stream.
    pub fn lines(&self) -> Vec<String> {
        let mut line = format!(
            "Stream {} ({}, {} channels)",
            self.number, self.language, self.channels
        );
        if self.selected {
            line.push_str(" - in force");
        }
        vec![format!("{line}.")]
    }
}

/// The clause the status surface carries for the subtitle selection.
fn subtitle_status(navigator: &Navigator) -> String {
    match navigator.selected_subtitle() {
        Some(stream) => format!("subtitles: stream {} ({})", stream.number, stream.language),
        None => match navigator.subtitle_count() {
            0 => "subtitles: no streams".to_owned(),
            _ => "subtitles: off".to_owned(),
        },
    }
}

/// The subtitles and chapters binding: the measured chapter list, the
/// subtitle selection and the export.
pub struct SubtitlesChaptersSurface {
    declaration: &'static Declaration,
    label: String,
    chapters: Chapters,
    navigator: Navigator,
}

impl SubtitlesChaptersSurface {
    /// A surface built from the measurement and the subtitle stream table.
    ///
    /// The chapter list is built by the chapter measurement of
    /// [`crate::scene_chapters`]; the subtitle streams are handed to the
    /// navigation model of [`crate::dvd_nav`] and its first title is started,
    /// so stream selection runs on the same engine the player does.
    pub fn new(
        label: &str,
        pictures: &[Picture],
        audio: Option<&AudioReading>,
        timing: &Timing,
        subtitle_streams: Vec<NavStream>,
    ) -> R<Self> {
        let chapters = scene_chapters::build(pictures, audio, &ChapterSettings::default(), timing);
        let navigation = DiscNavigation {
            titles: vec![NavTitle {
                title: 1,
                title_set: 1,
                cells: Vec::new(),
                chapter_cells: Vec::new(),
                angles: Vec::new(),
                audio_streams: Vec::new(),
                subtitle_streams,
            }],
            menus: Vec::new(),
            programs: Vec::new(),
        };
        let mut navigator = Navigator::new(navigation);
        navigator.start_title(1)?;
        Ok(Self {
            declaration: subtitles_chapters_declaration(),
            label: label.to_owned(),
            chapters,
            navigator,
        })
    }

    /// The declaration the widget reads.
    pub fn declaration(&self) -> &'static Declaration {
        self.declaration
    }

    /// The chapter list rows, in list order.
    pub fn chapter_rows(&self) -> Vec<ChapterRow> {
        let document = self.chapters.to_value();
        let entries = document
            .get("chapters")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        self.chapters
            .chapters
            .iter()
            .enumerate()
            .map(|(index, chapter)| {
                let entry = entries.get(index);
                let millis = |key: &str| {
                    entry
                        .and_then(|entry| entry.get(key))
                        .and_then(Value::as_u64)
                        .unwrap_or(0)
                };
                ChapterRow {
                    number: index + 1,
                    start: stamp(millis("start_ms")),
                    end: stamp(millis("end_ms")),
                    kind: chapter.kind.name(),
                    name: chapter
                        .title
                        .clone()
                        .unwrap_or_else(|| "Untitled".to_owned()),
                }
            })
            .collect()
    }

    /// The trim rows, in list order.
    pub fn trim_rows(&self) -> Vec<TrimRow> {
        self.chapters
            .trims
            .iter()
            .map(|trim| TrimRow {
                first: u64::from(trim.first),
                frames: u64::from(trim.frames),
                reason: trim.reason.name(),
            })
            .collect()
    }

    /// The audio summary the measurement produced.
    pub fn audio_summary(&self) -> AudioSummaryView {
        AudioSummaryView {
            available: self.chapters.audio.available,
            frames: u64::from(self.chapters.audio.frames),
            gaps: self.chapters.audio.gaps.len(),
            note: self.chapters.audio.note.clone().unwrap_or_default(),
        }
    }

    /// The subtitle rows, with the one in force marked.
    pub fn subtitle_rows(&self) -> Vec<SubtitleRow> {
        let selected = self.navigator.selected_subtitle().map(|stream| stream.number);
        self.navigator
            .current_title()
            .map(|title| {
                title
                    .subtitle_streams
                    .iter()
                    .map(|stream| SubtitleRow {
                        number: stream.number,
                        language: stream.language.clone(),
                        channels: stream.channels,
                        selected: selected == Some(stream.number),
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    /// The plain lines the status surface shows.
    pub fn status_lines(&self) -> Vec<String> {
        let chapters = self.chapters.chapters.len();
        vec![format!(
            "{chapters} chapters marked; {}.",
            subtitle_status(&self.navigator)
        )]
    }

    /// The geometry the panel draws its rows with.
    pub fn geometry(&self) -> R<PanelGeometry> {
        panel_geometry(
            self.declaration,
            &format!("{SUBTITLES_CHAPTERS_ID}.decoration.panel"),
        )
    }

    /// Run one command the declaration names. `select_subtitle` carries the
    /// stream number as a JSON object; the other commands carry no arguments.
    pub fn run(&mut self, command: &str, args: Option<&str>) -> R<Option<String>> {
        match command {
            "name_chapters" => {
                let facts = ChapterFacts::collect(self.label.clone(), self.chapters.clone());
                let proposal = scene_chapters::name_chapters(&facts, None);
                let receipt = proposal.receipt().line().to_owned();
                self.chapters = proposal.proposal;
                Ok(Some(receipt))
            }
            "select_subtitle" => {
                let args = parse_args(args)?;
                let number = u64_field(&args, "number")?;
                let number = fit("subtitle number", number, u64::from(u8::MAX))? as u8;
                self.navigator.select_subtitle(number)?;
                Ok(Some(format!("Subtitle stream {number} is selected.")))
            }
            "next_subtitle" => {
                self.navigator.next_subtitle();
                Ok(Some(format!(
                    "{}.",
                    subtitle_status(&self.navigator)
                )))
            }
            "previous_subtitle" => {
                self.navigator.previous_subtitle();
                Ok(Some(format!(
                    "{}.",
                    subtitle_status(&self.navigator)
                )))
            }
            "subtitles_off" => {
                self.navigator.subtitles_off();
                Ok(Some("Subtitles are off.".to_owned()))
            }
            "export_chapters" => {
                let document = serde_json::to_string(&self.chapters.to_value())
                    .map_err(|error| format!("The chapter list does not serialise: {error}"))?;
                Ok(Some(document))
            }
            other => Err(format!(
                "The command {other:?} is not a subtitles and chapters command."
            )),
        }
    }
}

// ---------------------------------------------------------------------------
// The audio mastering binding
// ---------------------------------------------------------------------------

/// The plain name of a downmix arrangement.
fn arrangement_label(target: DownmixTarget) -> &'static str {
    match target {
        DownmixTarget::Source => "as it is",
        DownmixTarget::Mono => "mono",
        DownmixTarget::Stereo => "stereo",
        DownmixTarget::SurroundFive => "six channels",
        DownmixTarget::SurroundSeven => "eight channels",
    }
}

/// The plain name of a low-frequency routing.
fn low_frequency_label(routing: LowFrequencyRouting) -> &'static str {
    match routing {
        LowFrequencyRouting::Drop => "dropped",
        LowFrequencyRouting::ToSurround => "to the surrounds",
        LowFrequencyRouting::ToFront => "to the fronts",
    }
}

/// The arrangement a command name selects.
fn downmix_target(name: &str) -> R<DownmixTarget> {
    match name {
        "source" => Ok(DownmixTarget::Source),
        "mono" => Ok(DownmixTarget::Mono),
        "stereo" => Ok(DownmixTarget::Stereo),
        "surround_five" => Ok(DownmixTarget::SurroundFive),
        "surround_seven" => Ok(DownmixTarget::SurroundSeven),
        other => Err(format!("The arrangement {other:?} is not a mastering arrangement.")),
    }
}

/// The low-frequency routing a command name selects.
fn low_frequency_routing(name: &str) -> R<LowFrequencyRouting> {
    match name {
        "drop" => Ok(LowFrequencyRouting::Drop),
        "to_surround" => Ok(LowFrequencyRouting::ToSurround),
        "to_front" => Ok(LowFrequencyRouting::ToFront),
        other => Err(format!("The routing {other:?} is not a low-frequency routing.")),
    }
}

/// One loudness report as JSON, the shape the exported report carries.
fn loudness_json(report: &LoudnessReport) -> Value {
    json!({
        "integrated_loudness": report.integrated,
        "loudness_range": report.range,
        "max_true_peak": report.max_true_peak,
        "sample_peak": report.sample_peak,
        "seconds": report.seconds,
    })
}

/// The audio mastering binding: the soundtrack (and optional full multi-track /
/// video program) the widget holds, the target and output format the user has
/// selected and the reports the engine has produced.
pub struct AudioMasteringSurface {
    declaration: &'static Declaration,
    soundtrack: Soundtrack,
    program: Option<crate::audio_io::MediaProgram>,
    output_format: String,
    request: MasteringRequest,
    measurement: Option<LoudnessReport>,
    report: Option<MasteringReport>,
}

impl AudioMasteringSurface {
    /// A surface holding one soundtrack, with the engine's default target.
    pub fn new(sample_rate: u32, channels: Vec<Vec<f32>>) -> Self {
        Self {
            declaration: audio_mastering_declaration(),
            soundtrack: Soundtrack::from_channels(sample_rate, channels),
            program: None,
            output_format: "auto".to_owned(),
            request: MasteringRequest::default(),
            measurement: None,
            report: None,
        }
    }

    /// The declaration the widget reads.
    pub fn declaration(&self) -> &'static Declaration {
        self.declaration
    }

    /// The soundtrack the widget holds.
    pub fn soundtrack(&self) -> &Soundtrack {
        &self.soundtrack
    }

    /// The loudness measurement, when one has been taken.
    pub fn measurement(&self) -> Option<&LoudnessReport> {
        self.measurement.as_ref()
    }

    /// The mastering report, when a mastering has been applied.
    pub fn report(&self) -> Option<&MasteringReport> {
        self.report.as_ref()
    }

    /// The target the next mastering pass follows.
    pub fn target(&self) -> &MasteringRequest {
        &self.request
    }

    /// The arrangement name the request selects, the name the command and
    /// the persisted store carry.
    pub fn arrangement_name(&self) -> &'static str {
        match self.request.target {
            DownmixTarget::Source => "source",
            DownmixTarget::Mono => "mono",
            DownmixTarget::Stereo => "stereo",
            DownmixTarget::SurroundFive => "surround_five",
            DownmixTarget::SurroundSeven => "surround_seven",
        }
    }

    /// The low-frequency routing name the request selects.
    pub fn low_frequency_name(&self) -> &'static str {
        match self.request.low_frequency {
            LowFrequencyRouting::Drop => "drop",
            LowFrequencyRouting::ToSurround => "to_surround",
            LowFrequencyRouting::ToFront => "to_front",
        }
    }

    /// The output format name the widget exports with (`"auto"` infers from
    /// the destination path or source extension).
    pub fn output_format(&self) -> &str {
        &self.output_format
    }

    /// Select the output format name (`"auto"` or any supported audio or media
    /// container format).
    pub fn set_output_format(&mut self, fmt: &str) -> R<()> {
        let trimmed = fmt.trim().to_ascii_lowercase();
        let parsed = disc_library::audio_codecs::AudioFormat::parse_option(&trimmed)?;
        self.output_format = match parsed {
            None => "auto".to_owned(),
            Some(f) => f.extension().to_owned(),
        };
        Ok(())
    }

    /// Load any supported audio or media file and replace the program the
    /// surface holds; the measurement and the report belong to the old program
    /// and are dropped with it.
    pub fn load_media(&mut self, path: &std::path::Path) -> R<()> {
        crate::audio_io::refuse_parent_dir_segments(path, "source")?;
        let program = crate::audio_io::read_media(path)?;
        let primary = program
            .audio
            .first()
            .cloned()
            .ok_or_else(|| format!("{}: no audio track found", path.display()))?;
        self.soundtrack = primary;
        self.program = Some(program);
        self.measurement = None;
        self.report = None;
        Ok(())
    }

    /// Load one soundtrack file (any supported format) and replace the
    /// soundtrack the surface holds.
    pub fn load_wav(&mut self, path: &std::path::Path) -> R<()> {
        self.load_media(path)
    }

    /// Write the mastered soundtrack (and any preserved video and additional
    /// audio tracks) in the format matching `path` and the selected output
    /// format. Without a mastered pass there is nothing to write.
    pub fn save_mastered(&self, path: &std::path::Path) -> R<()> {
        crate::audio_io::refuse_parent_dir_segments(path, "output")?;
        if self.report.is_none() {
            return Err("Run the mastering before saving a file.".to_owned());
        }
        let program = match &self.program {
            Some(prog) => prog.clone(),
            None => crate::audio_io::MediaProgram::audio_only(vec![self.soundtrack.clone()]),
        };
        let bitrate_kbps = crate::engine_cli::configured_audio_bitrate_for_format(
            path,
            Some(&self.output_format),
        )?;
        crate::audio_io::write_media(path, &program, Some(&self.output_format), bitrate_kbps)?;
        Ok(())
    }

    /// Write the mastered soundtrack into `path`.
    pub fn save_mastered_wav(&self, path: &std::path::Path) -> R<()> {
        self.save_mastered(path)
    }

    /// The plain lines the loudness panel shows.
    pub fn measurement_lines(&self) -> Vec<String> {
        match &self.measurement {
            None => vec!["Nothing is measured yet.".to_owned()],
            Some(report) => vec![
                format!("Integrated loudness: {}.", format_loudness(report.integrated)),
                format!("True peak: {} dBTP.", format_number(report.max_true_peak)),
                format!("Loudness range: {} LU.", format_loudness(report.range)),
                format!("Measured over {} seconds.", format_number(report.seconds)),
            ],
        }
    }

    /// The plain lines the target panel shows.
    pub fn target_lines(&self) -> Vec<String> {
        vec![
            format!(
                "Target loudness: {} LUFS.",
                format_number(self.request.target_loudness)
            ),
            format!(
                "Peak ceiling: {} dBTP.",
                format_number(self.request.peak_ceiling)
            ),
            format!(
                "Arrangement: {}.",
                arrangement_label(self.request.target)
            ),
            format!(
                "Low frequency: {}.",
                low_frequency_label(self.request.low_frequency)
            ),
        ]
    }

    /// The plain lines the result panel shows.
    pub fn result_lines(&self) -> Vec<String> {
        match &self.report {
            None => vec!["Nothing is mastered yet.".to_owned()],
            Some(report) => vec![
                format!("Applied gain: {} dB.", format_number(report.gain)),
                format!(
                    "Peak ceiling held: {}.",
                    if report.limited { "yes" } else { "no" }
                ),
                format!(
                    "Finished loudness: {} LUFS.",
                    format_loudness(report.after.integrated)
                ),
            ],
        }
    }

    /// The plain lines the status surface shows.
    pub fn status_lines(&self) -> Vec<String> {
        let mut lines = Vec::new();
        match &self.measurement {
            None => lines.push("Nothing is measured yet.".to_owned()),
            Some(report) => lines.push(format!(
                "Integrated loudness: {} LUFS.",
                format_loudness(report.integrated)
            )),
        }
        lines.push(format!(
            "Target: {} LUFS, {}.",
            format_number(self.request.target_loudness),
            arrangement_label(self.request.target)
        ));
        match &self.report {
            None => lines.push("Nothing is mastered yet.".to_owned()),
            Some(report) => lines.push(format!(
                "Applied gain: {} dB.",
                format_number(report.gain)
            )),
        }
        lines
    }

    /// The geometry the panel draws its rows with.
    pub fn geometry(&self) -> R<PanelGeometry> {
        panel_geometry(
            self.declaration,
            &format!("{AUDIO_MASTERING_ID}.decoration.panel"),
        )
    }

    /// Run one command the declaration names. `select_arrangement` carries
    /// the arrangement, `select_low_frequency` the routing and
    /// `set_target_loudness` the target loudness, each as a JSON object; the
    /// other commands carry no arguments.
    pub fn run(&mut self, command: &str, args: Option<&str>) -> R<Option<String>> {
        match command {
            "measure_loudness" => {
                self.measurement = Some(audio_mastering::measure(&self.soundtrack));
                Ok(None)
            }
            "select_arrangement" => {
                let args = parse_args(args)?;
                let name = string_field(&args, "arrangement")?;
                self.request.target = downmix_target(&name)?;
                Ok(None)
            }
            "select_low_frequency" => {
                let args = parse_args(args)?;
                let name = string_field(&args, "routing")?;
                self.request.low_frequency = low_frequency_routing(&name)?;
                Ok(None)
            }
            "set_target_loudness" => {
                let args = parse_args(args)?;
                let target = f64_field(&args, "target_loudness")?;
                if !target.is_finite() {
                    return Err("target_loudness must be a finite number".into());
                }
                if target > 0.0 {
                    return Err("target_loudness must not be above full scale".into());
                }
                if target < -70.0 {
                    return Err("target_loudness must not be below -70.0 LUFS".into());
                }
                self.request.target_loudness = target;
                Ok(None)
            }
            "apply_mastering" => {
                if let Some(prog) = &mut self.program {
                    let topology = crate::media_pipeline::active_topology(crate::overrides::accelerators_enabled());
                    let req = &self.request;
                    let (results, _receipt) = crate::media_pipeline::compute::parallel_map(
                        &topology,
                        "audio_mastering_widget",
                        &prog.audio,
                        |track| {
                            let (mut finished, report) = audio_mastering::master(track, req)?;
                            finished.language = track.language;
                            finished.name = track.name.clone();
                            Ok::<(Soundtrack, MasteringReport), String>((finished, report))
                        },
                    );
                    let mut mastered_tracks = Vec::with_capacity(results.len());
                    let mut primary_report = None;
                    for (idx, res) in results.into_iter().enumerate() {
                        let (tr, rep) = res?;
                        if idx == 0 {
                            primary_report = Some(rep);
                        }
                        mastered_tracks.push(tr);
                    }
                    let primary = mastered_tracks
                        .first()
                        .cloned()
                        .ok_or_else(|| "No audio track to master.".to_owned())?;
                    prog.audio = mastered_tracks;
                    self.soundtrack = primary;
                    self.report = primary_report;
                } else {
                    let (finished, report) =
                        audio_mastering::master(&self.soundtrack, &self.request)?;
                    self.soundtrack = finished;
                    self.report = Some(report);
                }
                Ok(None)
            }
            "export_report" => {
                let report = self.report.as_ref().ok_or_else(|| {
                    "No mastering has been applied; there is no report to export.".to_owned()
                })?;
                let document = serde_json::to_string(&json!({
                    "kind": "disc-library.mastering_report",
                    "before": loudness_json(&report.before),
                    "after": loudness_json(&report.after),
                    "gain_db": report.gain,
                    "limited": report.limited,
                }))
                .map_err(|error| format!("The report does not serialise: {error}"))?;
                Ok(Some(document))
            }
            "load_media" => {
                let args = parse_args(args)?;
                let path = string_field(&args, "path")?;
                self.load_media(std::path::Path::new(&path))?;
                Ok(None)
            }
            "save_mastered" => {
                let args = parse_args(args)?;
                let path = string_field(&args, "path")?;
                self.save_mastered(std::path::Path::new(&path))?;
                Ok(None)
            }
            "output_format" => {
                let args = parse_args(args)?;
                let format = string_field(&args, "format")?;
                self.set_output_format(&format)?;
                Ok(None)
            }
            other => Err(format!(
                "The command {other:?} is not an audio mastering command."
            )),
        }
    }
}

/// Format a loudness figure, or say it was not measured.
fn format_loudness(value: Option<f64>) -> String {
    match value {
        Some(value) => format!("{value:.1}"),
        None => "not measured".to_owned(),
    }
}

/// Format a plain number with one decimal.
fn format_number(value: f64) -> String {
    format!("{value:.1}")
}

// ---------------------------------------------------------------------------
// The tests
// ---------------------------------------------------------------------------

