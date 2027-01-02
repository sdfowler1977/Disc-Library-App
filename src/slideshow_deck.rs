//! Slideshow deck document model, on-disk store, live operator control
//! registry, and unified operation handler shared across the CLI, served
//! RPC/MCP surface, Capture Studio UI, and live scene source.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::SystemTime;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::scene_transitions::{Color, Direction, TransitionKind};

/// Convenience result alias for slideshow deck operations.
pub type R<T> = Result<T, String>;

/// The dwell time a slide falls back to when neither the slide nor the deck
/// names one.
pub const DEFAULT_DURATION_MS: u64 = 4_000;
/// The transition a slide falls back to.
pub const DEFAULT_TRANSITION: &str = "cross_fade";
/// How long a transition takes when neither the slide nor the deck names a
/// time.
pub const DEFAULT_TRANSITION_MS: u64 = 600;
/// What a deck does when it reaches its end.
pub const DEFAULT_LOOP: &str = "loop";
/// How a slide is fitted into the canvas.
pub const DEFAULT_FIT: &str = "contain";
/// The colour the canvas carries behind a slide.
pub const DEFAULT_BACKGROUND: &str = "#000000";
/// The folder the decks are kept in, under the data folder.
pub const DECKS_FOLDER: &str = "slideshows";
/// The longest a deck name may be.
const MAX_NAME_LEN: usize = 64;

// ---------------------------------------------------------------------------
// The deck
// ---------------------------------------------------------------------------

/// One slide of a deck: the picture, and how it is held.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Slide {
    /// The picture the slide shows.
    pub path: PathBuf,
    /// How long the slide is held, when it names a time of its own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_ms: Option<u64>,
    /// The transition played into the slide, when it names one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transition: Option<String>,
    /// How long the transition into the slide takes, when it names a time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transition_ms: Option<u64>,
}

impl Slide {
    /// A slide that shows the given picture and holds it for the deck's
    /// dwell time.
    pub fn new(path: PathBuf) -> Slide {
        Slide {
            path,
            duration_ms: None,
            transition: None,
            transition_ms: None,
        }
    }
}

/// A named deck of ordered slides.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Deck {
    /// The name the deck is stored under.
    pub name: String,
    /// The slides, in the order they are shown.
    #[serde(default)]
    pub slides: Vec<Slide>,
    /// How long a slide is held when it names no time of its own.
    #[serde(default = "default_duration_ms")]
    pub default_duration_ms: u64,
    /// The transition a slide plays when it names none.
    #[serde(default = "default_transition")]
    pub default_transition: String,
    /// How long a transition takes when neither the slide nor the deck
    /// names a time.
    #[serde(default = "default_transition_ms")]
    pub default_transition_ms: u64,
    /// What the deck does when it reaches its end.
    #[serde(default = "default_loop")]
    pub loop_mode: String,
    /// How a slide is fitted into the canvas.
    #[serde(default = "default_fit")]
    pub fit: String,
    /// The colour the canvas carries behind a slide.
    #[serde(default = "default_background")]
    pub background: String,
}

fn default_duration_ms() -> u64 {
    DEFAULT_DURATION_MS
}

fn default_transition() -> String {
    DEFAULT_TRANSITION.to_owned()
}

fn default_transition_ms() -> u64 {
    DEFAULT_TRANSITION_MS
}

fn default_loop() -> String {
    DEFAULT_LOOP.to_owned()
}

fn default_fit() -> String {
    DEFAULT_FIT.to_owned()
}

fn default_background() -> String {
    DEFAULT_BACKGROUND.to_owned()
}

impl Deck {
    /// A deck with the given name and no slides.
    pub fn new(name: &str) -> Deck {
        Deck {
            name: name.to_owned(),
            slides: Vec::new(),
            default_duration_ms: DEFAULT_DURATION_MS,
            default_transition: DEFAULT_TRANSITION.to_owned(),
            default_transition_ms: DEFAULT_TRANSITION_MS,
            loop_mode: DEFAULT_LOOP.to_owned(),
            fit: DEFAULT_FIT.to_owned(),
            background: DEFAULT_BACKGROUND.to_owned(),
        }
    }

    /// How long the slide at the given index is held.
    pub fn duration_of(&self, index: usize) -> u64 {
        self.slides
            .get(index)
            .and_then(|slide| slide.duration_ms)
            .unwrap_or(self.default_duration_ms)
            .max(1)
    }

    /// The transition played into the slide at the given index, and how long
    /// it takes.
    pub fn transition_of(&self, index: usize, background: [u8; 4]) -> (TransitionKind, u64) {
        let slide = self.slides.get(index);
        let name = slide
            .and_then(|slide| slide.transition.clone())
            .unwrap_or_else(|| self.default_transition.clone());
        let length = slide
            .and_then(|slide| slide.transition_ms)
            .unwrap_or(self.default_transition_ms);
        let kind = parse_transition(&name, background).unwrap_or(TransitionKind::CrossFade);
        (kind, length)
    }

    /// What the deck does when it reaches its end.
    pub fn loop_mode(&self) -> LoopMode {
        LoopMode::parse(&self.loop_mode).unwrap_or(LoopMode::Loop)
    }

    /// How a slide is fitted into the canvas.
    pub fn fit_mode(&self) -> FitMode {
        FitMode::parse(&self.fit).unwrap_or(FitMode::Contain)
    }

    /// The colour the canvas carries behind a slide.
    pub fn background_rgba(&self) -> [u8; 4] {
        parse_colour(&self.background).unwrap_or([0, 0, 0, 255])
    }
}

/// What a deck does when it reaches its end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoopMode {
    /// The deck starts again at its first slide.
    Loop,
    /// The deck holds its last slide.
    Stop,
    /// The deck plays backwards at its end and forwards again at its start.
    PingPong,
}

impl LoopMode {
    /// The name the mode is stored under.
    pub fn name(self) -> &'static str {
        match self {
            LoopMode::Loop => "loop",
            LoopMode::Stop => "stop",
            LoopMode::PingPong => "ping_pong",
        }
    }

    /// The mode a name stands for.
    pub fn parse(name: &str) -> Option<LoopMode> {
        match name
            .trim()
            .to_ascii_lowercase()
            .replace(['-', ' '], "_")
            .as_str()
        {
            "loop" => Some(LoopMode::Loop),
            "stop" | "once" | "hold" => Some(LoopMode::Stop),
            "ping_pong" | "pingpong" | "bounce" => Some(LoopMode::PingPong),
            _ => None,
        }
    }

    /// The names the mode may be written under.
    pub fn names() -> [&'static str; 3] {
        ["loop", "stop", "ping_pong"]
    }
}

/// How a slide is fitted into the canvas.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FitMode {
    /// The whole slide is shown and the backdrop shows at the sides.
    Contain,
    /// The canvas is filled and the parts of the slide that do not fit are
    /// cut off.
    Cover,
    /// The slide is stretched onto the canvas.
    Stretch,
}

impl FitMode {
    /// The name the mode is stored under.
    pub fn name(self) -> &'static str {
        match self {
            FitMode::Contain => "contain",
            FitMode::Cover => "cover",
            FitMode::Stretch => "stretch",
        }
    }

    /// The mode a name stands for.
    pub fn parse(name: &str) -> Option<FitMode> {
        match name.trim().to_ascii_lowercase().as_str() {
            "contain" | "fit" => Some(FitMode::Contain),
            "cover" | "fill" => Some(FitMode::Cover),
            "stretch" => Some(FitMode::Stretch),
            _ => None,
        }
    }

    /// The names the mode may be written under.
    pub fn names() -> [&'static str; 3] {
        ["contain", "cover", "stretch"]
    }
}

/// The transition a slide plays into.
pub fn parse_transition(name: &str, background: [u8; 4]) -> Option<TransitionKind> {
    let text = name.trim().to_ascii_lowercase().replace(['-', ' '], "_");
    Some(match text.as_str() {
        "cut" | "none" => TransitionKind::Cut,
        "cross_fade" | "crossfade" | "fade" => TransitionKind::CrossFade,
        "swipe" | "swipe_left" => TransitionKind::Swipe {
            direction: Direction::Left,
            softness_px: 0,
        },
        "swipe_right" => TransitionKind::Swipe {
            direction: Direction::Right,
            softness_px: 0,
        },
        "swipe_up" => TransitionKind::Swipe {
            direction: Direction::Up,
            softness_px: 0,
        },
        "swipe_down" => TransitionKind::Swipe {
            direction: Direction::Down,
            softness_px: 0,
        },
        "slide" | "slide_left" => TransitionKind::Slide {
            direction: Direction::Left,
        },
        "slide_right" => TransitionKind::Slide {
            direction: Direction::Right,
        },
        "slide_up" => TransitionKind::Slide {
            direction: Direction::Up,
        },
        "slide_down" => TransitionKind::Slide {
            direction: Direction::Down,
        },
        "fade_to_color" | "fade_to_colour" => TransitionKind::FadeToColor {
            color: Color::from_rgba8(background),
        },
        _ => return None,
    })
}

/// The transitions a deck may name.
pub fn transition_names() -> [&'static str; 11] {
    [
        "cut",
        "cross_fade",
        "swipe_left",
        "swipe_right",
        "swipe_up",
        "swipe_down",
        "slide_left",
        "slide_right",
        "slide_up",
        "slide_down",
        "fade_to_color",
    ]
}

/// The colour a name stands for, in the `#rrggbb` and `#rrggbbaa` forms.
pub fn parse_colour(name: &str) -> Option<[u8; 4]> {
    let text = name.trim();
    let hex = text.strip_prefix('#').unwrap_or(text);
    if !hex.chars().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    let byte = |at: usize| u8::from_str_radix(&hex[at..at + 2], 16).ok();
    match hex.len() {
        6 => Some([byte(0)?, byte(2)?, byte(4)?, 255]),
        8 => Some([byte(0)?, byte(2)?, byte(4)?, byte(6)?]),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// The deck store
// ---------------------------------------------------------------------------

/// The folder the decks live in.
pub fn decks_folder() -> PathBuf {
    crate::overrides::data_home().join(DECKS_FOLDER)
}

/// Check that a deck name may be used as a file name, and return it trimmed.
pub fn check_name(name: &str) -> R<String> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return Err("a slideshow deck needs a name".into());
    }
    if trimmed.chars().count() > MAX_NAME_LEN {
        return Err(format!(
            "a slideshow deck name may hold at most {MAX_NAME_LEN} characters"
        ));
    }
    if !trimmed
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.')
    {
        return Err(
            "a slideshow deck name may hold only letters, digits, dots, dashes and underscores"
                .into(),
        );
    }
    if trimmed.starts_with('.') {
        return Err("a slideshow deck name may not start with a dot".into());
    }
    Ok(trimmed.to_owned())
}

/// Resolve whether a `SourceKind::ImageSlideshow` layer id refers to a named
/// slideshow deck (returning `Some(deck_name)`) rather than a direct image
/// path, directory path, or pipe-separated image spec (`None`).
pub fn resolve_deck_spec(spec: &str) -> Option<String> {
    let trimmed = spec.trim();
    if let Some(rest) = trimmed.strip_prefix("deck:") {
        return Some(rest.trim().to_owned());
    }
    if trimmed.is_empty()
        || trimmed.starts_with("image:")
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains('|')
    {
        return None;
    }
    let name = check_name(trimmed).ok()?;
    if deck_path(&name).is_ok_and(|path| path.is_file()) {
        return Some(name);
    }
    if Path::new(&name).exists() {
        return None;
    }
    Some(name)
}

/// The file a deck is kept in.
pub fn deck_path(name: &str) -> R<PathBuf> {
    Ok(decks_folder().join(format!("{}.json", check_name(name)?)))
}

/// The names of the decks on disk, in order.
pub fn list_decks() -> R<Vec<String>> {
    let folder = decks_folder();
    let entries = match fs::read_dir(&folder) {
        Ok(entries) => entries,
        Err(failure) if failure.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(failure) => return Err(format!("{}: {failure}", folder.display())),
    };
    let mut names = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|failure| format!("{}: {failure}", folder.display()))?;
        let path = entry.path();
        if path.extension().and_then(|ext| ext.to_str()) != Some("json") {
            continue;
        }
        if let Some(stem) = path.file_stem().and_then(|stem| stem.to_str()) {
            names.push(stem.to_owned());
        }
    }
    names.sort();
    Ok(names)
}

/// Read a deck off disk.
pub fn load_deck(name: &str) -> R<Deck> {
    let path = deck_path(name)?;
    let text =
        fs::read_to_string(&path).map_err(|failure| format!("{}: {failure}", path.display()))?;
    serde_json::from_str(&text).map_err(|failure| format!("{}: {failure}", path.display()))
}

static NEXT_SAVE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Atomically persist UTF-8 text to `path` via a unique sibling temp file.
fn atomic_save(path: &Path, data: &str) -> R<()> {
    let stamp = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let pid = std::process::id();
    let (tmp, mut file) = (|| -> std::io::Result<(PathBuf, File)> {
        for attempt in 0..1024u32 {
            let seq = NEXT_SAVE_SEQ.fetch_add(1, Ordering::Relaxed);
            let candidate = path.with_extension(format!("{stamp}-{pid}.{seq}.{attempt}.tmp"));
            match File::create_new(&candidate) {
                Ok(file) => return Ok((candidate, file)),
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(err),
            }
        }
        Err(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "exhausted temporary save file attempts",
        ))
    })()
    .map_err(|failure| format!("{}: {failure}", path.display()))?;

    let write_result = file
        .write_all(data.as_bytes())
        .and_then(|()| file.sync_all());
    drop(file);
    if let Err(failure) = write_result {
        let _ = fs::remove_file(&tmp);
        return Err(format!("{}: {failure}", path.display()));
    }
    if let Err(failure) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(format!("{}: {failure}", path.display()));
    }
    Ok(())
}

/// Write a deck to disk.
pub fn save_deck(deck: &Deck) -> R<()> {
    let name = check_name(&deck.name)?;
    let path = deck_path(&name)?;
    let folder = decks_folder();
    fs::create_dir_all(&folder).map_err(|failure| format!("{}: {failure}", folder.display()))?;
    let text =
        serde_json::to_string_pretty(deck).map_err(|failure| format!("the deck: {failure}"))?;
    atomic_save(&path, &text)
}

/// Remove a deck from disk.
pub fn delete_deck(name: &str) -> R<()> {
    let path = deck_path(name)?;
    fs::remove_file(&path).map_err(|failure| format!("{}: {failure}", path.display()))
}

/// Build a deck from the pictures of a folder, in the order their names
/// sort in, so a folder of numbered pictures becomes a deck without any
/// hand work.
pub fn deck_from_folder(name: &str, folder: &Path) -> R<Deck> {
    let name = check_name(name)?;
    let entries =
        fs::read_dir(folder).map_err(|failure| format!("{}: {failure}", folder.display()))?;
    let mut slides = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|failure| format!("{}: {failure}", folder.display()))?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        if !is_picture(&path) {
            continue;
        }
        slides.push(Slide::new(path));
    }
    slides.sort_by(|left, right| natural_order(&left.path, &right.path));
    let mut deck = Deck::new(&name);
    deck.slides = slides;
    Ok(deck)
}

/// Whether a file is a picture the product reads.
pub fn is_picture(path: &Path) -> bool {
    let extension = path
        .extension()
        .and_then(|extension| extension.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    matches!(
        extension.as_str(),
        "png"
            | "jpg"
            | "jpeg"
            | "bmp"
            | "ppm"
            | "pgm"
            | "pbm"
            | "pnm"
            | "pfm"
            | "webp"
            | "gif"
            | "tif"
            | "tiff"
            | "qoi"
            | "tga"
            | "dpx"
            | "pcx"
    )
}

/// Two paths in the order a person reading the folder would put them in:
/// the numbers inside the names count as numbers, so `slide2` comes before
/// `slide10`.
fn natural_order(left: &Path, right: &Path) -> std::cmp::Ordering {
    let left = left
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or_default();
    let right = right
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or_default();
    natural_cmp(left, right)
}

/// Two strings compared with the numbers inside them counted as numbers.
fn natural_cmp(left: &str, right: &str) -> std::cmp::Ordering {
    let mut left_bytes = left.as_bytes().iter().peekable();
    let mut right_bytes = right.as_bytes().iter().peekable();
    loop {
        match (left_bytes.peek().copied(), right_bytes.peek().copied()) {
            (None, None) => return std::cmp::Ordering::Equal,
            (None, Some(_)) => return std::cmp::Ordering::Less,
            (Some(_), None) => return std::cmp::Ordering::Greater,
            (Some(a), Some(b)) => {
                if a.is_ascii_digit() && b.is_ascii_digit() {
                    let left_digits = take_digits(&mut left_bytes);
                    let right_digits = take_digits(&mut right_bytes);
                    let left_value = left_digits.trim_start_matches('0');
                    let right_value = right_digits.trim_start_matches('0');
                    let order = left_value
                        .len()
                        .cmp(&right_value.len())
                        .then_with(|| left_value.cmp(right_value));
                    if order != std::cmp::Ordering::Equal {
                        return order;
                    }
                } else {
                    left_bytes.next();
                    right_bytes.next();
                    let order = a.cmp(&b);
                    if order != std::cmp::Ordering::Equal {
                        return order;
                    }
                }
            }
        }
    }
}

/// The digits at the head of a string, as a string.
fn take_digits(bytes: &mut std::iter::Peekable<std::slice::Iter<'_, u8>>) -> String {
    let mut digits = String::new();
    while let Some(&byte) = bytes.peek().copied() {
        if !byte.is_ascii_digit() {
            break;
        }
        digits.push(char::from(byte));
        bytes.next();
    }
    digits
}

// ---------------------------------------------------------------------------
// The live handle
// ---------------------------------------------------------------------------

/// A step an operator asked a running deck to take.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// Show the next slide.
    Next,
    /// Show the previous slide.
    Previous,
    /// Show the slide at the given index.
    Goto(usize),
    /// Hold the deck where it is.
    Pause,
    /// Let the deck play again.
    Resume,
}

impl Step {
    /// Parse an operator step name and optional slide index.
    pub fn parse(name: &str, index: Option<usize>) -> R<Step> {
        match name
            .trim()
            .to_ascii_lowercase()
            .replace(['-', ' '], "_")
            .as_str()
        {
            "next" | "forward" => Ok(Step::Next),
            "previous" | "prev" | "back" => Ok(Step::Previous),
            "goto" | "jump" | "index" => {
                let target = index.ok_or("slideshow goto requires a slide index")?;
                Ok(Step::Goto(target))
            }
            "pause" | "hold" => Ok(Step::Pause),
            "resume" | "play" => Ok(Step::Resume),
            other => Err(format!(
                "unknown slideshow step '{other}': use next, previous, goto, pause or resume"
            )),
        }
    }

    /// Canonical label for reporting.
    pub fn name(self) -> &'static str {
        match self {
            Step::Next => "next",
            Step::Previous => "previous",
            Step::Goto(_) => "goto",
            Step::Pause => "pause",
            Step::Resume => "resume",
        }
    }
}

/// A slide whose picture could not be read, preserving the failure reason.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BrokenSlide {
    /// Zero-based slide index in the deck.
    pub index: usize,
    /// Picture path that failed to read or decode.
    pub path: String,
    /// The underlying reason the picture could not be read or decoded.
    pub reason: String,
}

/// The live state of a running deck.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Status {
    /// The deck that is playing.
    pub deck: String,
    /// The slide on screen.
    pub index: usize,
    /// How many slides the deck holds.
    pub slides: usize,
    /// How long the slide has been on screen.
    pub elapsed_ms: u64,
    /// How long the slide is held for.
    pub duration_ms: u64,
    /// The deck is held and will not move on.
    pub paused: bool,
    /// The deck reached its end and holds there.
    pub finished: bool,
    /// The slides whose picture could not be read, formatted with each slide's
    /// path and failure reason.
    pub broken: Vec<String>,
    /// Structured broken-slide diagnostics carrying index, path, and reason.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub broken_slides: Vec<BrokenSlide>,
}

/// The handle an operator reaches a running deck through.
#[derive(Clone, Debug)]
pub struct Control {
    /// The deck the handle belongs to.
    deck: String,
    /// The state the handle carries.
    inner: Arc<Mutex<ControlInner>>,
}

/// The state a [`Control`] carries.
#[derive(Debug, Default)]
struct ControlInner {
    /// The steps the operator asked for that the source has not taken.
    steps: Vec<Step>,
    /// The state the source publishes for the operator to read.
    published: Status,
}

impl Control {
    /// A handle for the named deck.
    pub fn new(deck: &str) -> Control {
        Control {
            deck: deck.to_owned(),
            inner: Arc::new(Mutex::new(ControlInner {
                steps: Vec::new(),
                published: Status {
                    deck: deck.to_owned(),
                    index: 0,
                    slides: 0,
                    elapsed_ms: 0,
                    duration_ms: 0,
                    paused: false,
                    finished: false,
                    broken: Vec::new(),
                    broken_slides: Vec::new(),
                },
            })),
        }
    }

    /// The deck the handle belongs to.
    pub fn deck(&self) -> &str {
        &self.deck
    }

    /// Ask the running deck to take a step.
    pub fn step(&self, step: Step) {
        let mut inner = self.lock();
        inner.steps.push(step);
    }

    /// Drain all queued operator steps for consumption by the scene source.
    pub fn drain_steps(&self) -> Vec<Step> {
        let mut inner = self.lock();
        std::mem::take(&mut inner.steps)
    }

    /// Publish updated live state from the scene source.
    pub fn set_status(&self, status: Status) {
        let mut inner = self.lock();
        inner.published = status;
    }

    /// The live state of the running deck.
    pub fn status(&self) -> Status {
        self.lock().published.clone()
    }

    /// The steps the operator asked for, and the state the source publishes.
    fn lock(&self) -> MutexGuard<'_, ControlInner> {
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

/// The handles of the decks that are running, by deck name.
fn controls() -> &'static Mutex<HashMap<String, Control>> {
    static CONTROLS: OnceLock<Mutex<HashMap<String, Control>>> = OnceLock::new();
    CONTROLS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// The handle of the running deck that plays the named deck.
pub fn live_control(deck: &str) -> Option<Control> {
    let controls = controls()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    controls.get(deck).cloned()
}

/// The decks that are running right now.
pub fn live_decks() -> Vec<String> {
    let controls = controls()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut names: Vec<String> = controls.keys().cloned().collect();
    names.sort();
    names
}

/// Publish the handle of a running deck.
pub fn publish(control: &Control) {
    let mut controls = controls()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    controls.insert(control.deck.clone(), control.clone());
}

/// Withdraw the handle of a deck that stopped, only if the live registry still
/// points at this source instance.
pub fn withdraw(control: &Control) {
    let mut controls = controls()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if controls
        .get(&control.deck)
        .is_some_and(|registered| Arc::ptr_eq(&registered.inner, &control.inner))
    {
        controls.remove(&control.deck);
    }
}

// ---------------------------------------------------------------------------
// Unified authoring & live operator operation (CLI / RPC / MCP / GUI)
// ---------------------------------------------------------------------------

/// Parse deck options (dwell, transition, loop, fit, background) onto `deck`,
/// refusing unknown modes or malformed colours honestly.
fn apply_deck_options(deck: &mut Deck, input: &Value) -> R<()> {
    if let Some(ms) = input.get("default_duration_ms").and_then(Value::as_u64) {
        if ms == 0 {
            return Err("default_duration_ms must be greater than zero".into());
        }
        deck.default_duration_ms = ms;
    }
    if let Some(ms) = input.get("default_transition_ms").and_then(Value::as_u64) {
        deck.default_transition_ms = ms;
    }
    if let Some(bg) = input.get("background").and_then(Value::as_str) {
        if parse_colour(bg).is_none() {
            return Err(format!(
                "invalid slideshow background colour '{bg}': use #rrggbb or #rrggbbaa"
            ));
        }
        deck.background = bg.trim().to_owned();
    }
    if let Some(tr) = input.get("default_transition").and_then(Value::as_str) {
        if parse_transition(tr, deck.background_rgba()).is_none() {
            return Err(format!(
                "unknown slideshow transition '{tr}': supported transitions are {}",
                transition_names().join(", ")
            ));
        }
        deck.default_transition = tr.trim().to_owned();
    }
    if let Some(mode) = input.get("loop_mode").and_then(Value::as_str) {
        let parsed = LoopMode::parse(mode).ok_or_else(|| {
            format!(
                "unknown slideshow loop_mode '{mode}': use {}",
                LoopMode::names().join(", ")
            )
        })?;
        deck.loop_mode = parsed.name().to_owned();
    }
    if let Some(fit) = input.get("fit").and_then(Value::as_str) {
        let parsed = FitMode::parse(fit).ok_or_else(|| {
            format!(
                "unknown slideshow fit '{fit}': use {}",
                FitMode::names().join(", ")
            )
        })?;
        deck.fit = parsed.name().to_owned();
    }
    Ok(())
}

/// Parse a JSON slide array (strings or slide objects) into `Vec<Slide>`.
fn parse_slides(value: &Value, background: [u8; 4]) -> R<Vec<Slide>> {
    let items = value
        .as_array()
        .ok_or("slides must be an array of paths or slide objects")?;
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        if let Some(path) = item.as_str() {
            let trimmed = path.trim();
            if trimmed.is_empty() {
                return Err("slide path must not be empty".into());
            }
            out.push(Slide::new(PathBuf::from(trimmed)));
        } else if let Some(obj) = item.as_object() {
            let path = obj
                .get("path")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("slide object requires a non-empty 'path'")?;
            let duration_ms = match obj.get("duration_ms") {
                None | Some(Value::Null) => None,
                Some(v) => {
                    let ms = v
                        .as_u64()
                        .ok_or("slide duration_ms must be a positive integer")?;
                    if ms == 0 {
                        return Err("slide duration_ms must be greater than zero".into());
                    }
                    Some(ms)
                }
            };
            let transition = match obj.get("transition") {
                None | Some(Value::Null) => None,
                Some(v) => {
                    let name = v
                        .as_str()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .ok_or("slide transition must be text")?;
                    if parse_transition(name, background).is_none() {
                        return Err(format!(
                            "unknown slide transition '{name}': supported transitions are {}",
                            transition_names().join(", ")
                        ));
                    }
                    Some(name.to_owned())
                }
            };
            let transition_ms = match obj.get("transition_ms") {
                None | Some(Value::Null) => None,
                Some(v) => Some(
                    v.as_u64()
                        .ok_or("slide transition_ms must be a non-negative integer")?,
                ),
            };
            out.push(Slide {
                path: PathBuf::from(path),
                duration_ms,
                transition,
                transition_ms,
            });
        } else {
            return Err("each slide must be a path string or a slide object".into());
        }
    }
    Ok(out)
}

/// Unified slideshow deck authoring and live operator operation used by the
/// CLI, RPC/MCP bridge, and Capture Studio UI.
pub fn operation(x: &Value) -> R<Value> {
    let action = x
        .get("action")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("status")
        .to_ascii_lowercase();
    let deck_name = || -> R<String> {
        let raw = x
            .get("name")
            .or_else(|| x.get("deck"))
            .and_then(Value::as_str)
            .ok_or("slideshow action requires a deck 'name'")?;
        check_name(raw)
    };
    match action.as_str() {
        "list" => {
            let decks = list_decks()?;
            let live = live_decks();
            Ok(json!({
                "action": "list",
                "folder": decks_folder().display().to_string(),
                "decks": decks,
                "live_decks": live,
            }))
        }
        "get" | "show" => {
            let name = deck_name()?;
            let path = deck_path(&name)?;
            let deck = load_deck(&name)?;
            let live = live_control(&name).map(|ctrl| ctrl.status());
            Ok(json!({
                "action": "get",
                "path": path.display().to_string(),
                "deck": deck,
                "live": live.is_some(),
                "status": live,
            }))
        }
        "save" => {
            let name = deck_name()?;
            let mut deck = load_deck(&name).unwrap_or_else(|_| Deck::new(&name));
            deck.name = name.clone();
            apply_deck_options(&mut deck, x)?;
            if let Some(slides_val) = x.get("slides") {
                deck.slides = parse_slides(slides_val, deck.background_rgba())?;
            }
            save_deck(&deck)?;
            let path = deck_path(&name)?;
            Ok(json!({
                "action": "save",
                "path": path.display().to_string(),
                "slide_count": deck.slides.len(),
                "deck": deck,
            }))
        }
        "from_folder" | "import_folder" => {
            let name = deck_name()?;
            let folder_str = x
                .get("folder")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("slideshow from_folder requires a 'folder' path")?;
            let mut deck = deck_from_folder(&name, Path::new(folder_str))?;
            apply_deck_options(&mut deck, x)?;
            save_deck(&deck)?;
            let path = deck_path(&name)?;
            Ok(json!({
                "action": "from_folder",
                "path": path.display().to_string(),
                "slide_count": deck.slides.len(),
                "deck": deck,
            }))
        }
        "delete" => {
            let name = deck_name()?;
            let path = deck_path(&name)?;
            delete_deck(&name)?;
            Ok(json!({
                "action": "delete",
                "name": name,
                "path": path.display().to_string(),
                "deleted": true,
            }))
        }
        "status" => {
            if x.get("name").or_else(|| x.get("deck")).is_some() {
                let name = deck_name()?;
                let live = live_control(&name).map(|ctrl| ctrl.status());
                let saved = load_deck(&name).ok();
                if live.is_none() && saved.is_none() {
                    return Err(format!(
                        "{}: slideshow deck '{name}' was not found on disk or running live",
                        deck_path(&name)?.display()
                    ));
                }
                Ok(json!({
                    "action": "status",
                    "name": name,
                    "live": live.is_some(),
                    "status": live,
                    "deck": saved,
                }))
            } else {
                Ok(json!({
                    "action": "status",
                    "folder": decks_folder().display().to_string(),
                    "decks": list_decks()?,
                    "live_decks": live_decks(),
                    "transitions": transition_names(),
                    "loop_modes": LoopMode::names(),
                    "fit_modes": FitMode::names(),
                }))
            }
        }
        "step" | "control" | "next" | "previous" | "prev" | "goto" | "pause" | "resume" => {
            let name = deck_name()?;
            let step_name = if matches!(action.as_str(), "step" | "control") {
                x.get("step")
                    .and_then(Value::as_str)
                    .ok_or(
                        "slideshow step requires a 'step' field (next, previous, goto, pause or resume)",
                    )?
            } else {
                action.as_str()
            };
            let index = x.get("index").and_then(Value::as_u64).map(|n| n as usize);
            let step = Step::parse(step_name, index)?;
            let ctrl = live_control(&name)
                .ok_or_else(|| format!("slideshow deck '{name}' is not currently running"))?;
            if let Step::Goto(target) = step {
                let current_status = ctrl.status();
                if current_status.slides > 0 && target >= current_status.slides {
                    return Err(format!(
                        "slide index {target} is out of range for deck '{name}' ({} slides)",
                        current_status.slides
                    ));
                }
            }
            ctrl.step(step);
            Ok(json!({
                "action": action,
                "name": name,
                "step": step.name(),
                "index": index,
                "live": true,
                "status": ctrl.status(),
            }))
        }
        other => Err(format!(
            "unknown slideshow action '{other}': use list, get, save, from_folder, delete, status, step, next, previous, goto, pause or resume"
        )),
    }
}
