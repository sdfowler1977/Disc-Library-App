//! The image slideshow scene source.
//!
//! A slideshow shows ordered still pictures in a live scene. Every slide
//! holds for its own time, the slide that follows plays its own transition,
//! the deck loops, stops or bounces at its ends, and an operator can step
//! through a running deck by hand while it is on air.
//!
//! A deck is a named document kept under the data folder, so the command
//! line, the served RPC surface and the studio all read and write the same
//! deck. The layer names the deck; the deck names the slides.

use std::collections::{HashMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use serde::{Deserialize, Serialize};

use super::super::frame::{Frame, R};
use super::sources::FrameSource;
use crate::scene_transitions::{
    Color, Direction, Picture, SceneChange, Transition, TransitionKind,
};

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
/// How many slide canvases a running deck holds in memory.
const CACHED_CANVASES: usize = 4;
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
        match name.trim().to_ascii_lowercase().replace(['-', ' '], "_").as_str() {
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
    crate::queue::home().join(DECKS_FOLDER)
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

/// Write a deck to disk.
pub fn save_deck(deck: &Deck) -> R<()> {
    let name = check_name(&deck.name)?;
    let path = deck_path(&name)?;
    let folder = decks_folder();
    fs::create_dir_all(&folder).map_err(|failure| format!("{}: {failure}", folder.display()))?;
    let text =
        serde_json::to_string_pretty(deck).map_err(|failure| format!("the deck: {failure}"))?;
    crate::queue::save(&path, &text)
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
    let entries = fs::read_dir(folder)
        .map_err(|failure| format!("{}: {failure}", folder.display()))?;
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
    let mut deck = Deck::new(name);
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
    matches!(extension.as_str(), "png" | "jpg" | "jpeg" | "bmp" | "ppm" | "pnm")
}

/// Two paths in the order a person reading the folder would put them in:
/// the numbers inside the names count as numbers, so `slide2` comes before
/// `slide10`.
fn natural_order(left: &Path, right: &Path) -> std::cmp::Ordering {
    let left = left.file_name().and_then(|name| name.to_str()).unwrap_or_default();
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
                    let order = left_value.len().cmp(&right_value.len()).then_with(|| {
                        left_value.cmp(right_value)
                    });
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
    while let Some(byte) = bytes.peek().copied() {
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

/// The live state of a running deck.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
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
    /// The slides whose picture could not be read.
    pub broken: Vec<String>,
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
    fn new(deck: &str) -> Control {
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

    /// The live state of the running deck.
    pub fn status(&self) -> Status {
        self.lock().published.clone()
    }

    /// The steps the operator asked for, and the state the source publishes.
    fn lock(&self) -> MutexGuard<'_, ControlInner> {
        self.inner.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

/// The handles of the decks that are running, by deck name.
fn controls() -> &'static Mutex<HashMap<String, Control>> {
    static CONTROLS: OnceLock<Mutex<HashMap<String, Control>>> = OnceLock::new();
    CONTROLS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// The handle of the running deck that plays the named deck.
pub fn live_control(deck: &str) -> Option<Control> {
    let controls = controls().lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    controls.get(deck).cloned()
}

/// The decks that are running right now.
pub fn live_decks() -> Vec<String> {
    let controls = controls().lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut names: Vec<String> = controls.keys().cloned().collect();
    names.sort();
    names
}

/// Publish the handle of a running deck.
fn publish(control: &Control) {
    let mut controls = controls().lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    controls.insert(control.deck.clone(), control.clone());
}

/// Withdraw the handle of a deck that stopped.
fn withdraw(deck: &str) {
    let mut controls = controls().lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    controls.remove(deck);
}

// ---------------------------------------------------------------------------
// The source
// ---------------------------------------------------------------------------

/// The clock a source reads its time from.
type Clock = Arc<AtomicU64>;

/// A scene source that shows a deck of still pictures in order.
pub struct SlideshowSource {
    /// The deck the source plays.
    deck: Deck,
    /// The handle the operator reaches the source through.
    control: Control,
    /// The clock the source reads its time from.
    clock: Clock,
    /// The clock reading of the last frame.
    last_ms: u64,
    /// The slide on screen.
    index: usize,
    /// The slide that was on screen before the current one.
    previous: Option<usize>,
    /// How long the current slide has been on screen.
    elapsed_ms: u64,
    /// The way the deck travels: one for forwards, minus one for backwards.
    direction: i32,
    /// The deck is held and will not move on.
    paused: bool,
    /// The deck reached its end and holds there.
    finished: bool,
    /// The width of the canvas the slides are drawn on.
    width: u32,
    /// The height of the canvas the slides are drawn on.
    height: u32,
    /// The slides drawn on the canvas, by slide index.
    canvas: HashMap<usize, Arc<Vec<u8>>>,
    /// The order the canvases were used in, the oldest first.
    order: VecDeque<usize>,
    /// The slides whose picture could not be read.
    broken: Vec<String>,
}

impl SlideshowSource {
    /// A source that plays the given deck on a canvas of the given size.
    pub fn new(deck: Deck, clock: Clock, width: u32, height: u32) -> SlideshowSource {
        let control = Control::new(&deck.name);
        publish(&control);
        SlideshowSource {
            deck,
            control,
            clock,
            last_ms: 0,
            index: 0,
            previous: None,
            elapsed_ms: 0,
            direction: 1,
            paused: false,
            finished: false,
            width: width.max(1),
            height: height.max(1),
            canvas: HashMap::new(),
            order: VecDeque::new(),
            broken: Vec::new(),
        }
    }

    /// The deck the source plays.
    pub fn deck(&self) -> &Deck {
        &self.deck
    }

    /// The handle the operator reaches the source through.
    pub fn control(&self) -> Control {
        self.control.clone()
    }

    /// The live state of the deck.
    pub fn status(&self) -> Status {
        self.control.status()
    }

    /// How the deck travels now: forwards, or backwards in a bouncing deck.
    fn travel(&self) -> i32 {
        match self.deck.loop_mode() {
            LoopMode::PingPong => self.direction,
            _ => 1,
        }
    }

    /// Move the deck one slide along. The answer tells whether the deck
    /// moved; a deck that holds at its end answers false.
    fn move_to(&mut self, step: i32) -> bool {
        let count = self.deck.slides.len();
        if count == 0 {
            return false;
        }
        let mut next = self.index as i32 + step;
        match self.deck.loop_mode() {
            LoopMode::Loop => next = next.rem_euclid(count as i32),
            LoopMode::Stop => {
                if next < 0 || next >= count as i32 {
                    if step > 0 {
                        self.finished = true;
                    }
                    return false;
                }
            }
            LoopMode::PingPong => {
                if next < 0 {
                    next = 0;
                    self.direction = 1;
                } else if next >= count as i32 {
                    next = count as i32 - 1;
                    self.direction = -1;
                }
            }
        }
        let next = next as usize;
        if next != self.index {
            self.previous = Some(self.index);
            self.index = next;
        }
        self.elapsed_ms = 0;
        true
    }

    /// Take the steps the operator asked for.
    fn take_steps(&mut self) {
        let steps = {
            let mut inner = self.control.lock();
            std::mem::take(&mut inner.steps)
        };
        for step in steps {
            match step {
                Step::Next => {
                    self.finished = false;
                    self.move_to(1);
                }
                Step::Previous => {
                    self.finished = false;
                    self.move_to(-1);
                }
                Step::Goto(index) => {
                    if index < self.deck.slides.len() {
                        self.finished = false;
                        self.previous = Some(self.index);
                        self.index = index;
                        self.elapsed_ms = 0;
                    }
                }
                Step::Pause => self.paused = true,
                Step::Resume => {
                    self.paused = false;
                    self.finished = false;
                }
            }
        }
    }

    /// The canvas the slide at the given index is drawn on.
    fn canvas_of(&mut self, index: usize) -> Arc<Vec<u8>> {
        if let Some(cached) = self.canvas.get(&index) {
            self.touch(index);
            return cached.clone();
        }
        let slide = self.deck.slides.get(index).cloned();
        let composed = match slide {
            Some(slide) => match self.compose(&slide) {
                Ok(canvas) => canvas,
                Err(failure) => {
                    // A picture that cannot be read does not stop the show:
                    // the backdrop shows and the fault is reported.
                    let name = slide.path.display().to_string();
                    if !self.broken.contains(&name) {
                        self.broken.push(name);
                    }
                    self.backdrop()
                }
            },
            None => self.backdrop(),
        };
        let composed = Arc::new(composed);
        self.canvas.insert(index, composed.clone());
        self.touch(index);
        while self.canvas.len() > CACHED_CANVASES {
            match self.order.pop_front() {
                Some(oldest) => {
                    self.canvas.remove(&oldest);
                }
                None => break,
            }
        }
        composed
    }

    /// Note that a canvas was used, so the oldest one is dropped first.
    fn touch(&mut self, index: usize) {
        self.order.retain(|held| *held != index);
        self.order.push_back(index);
    }

    /// The backdrop the canvas shows when no slide covers it.
    fn backdrop(&self) -> Vec<u8> {
        let colour = self.deck.background_rgba();
        let pixels = (self.width as usize) * (self.height as usize);
        let mut canvas = Vec::with_capacity(pixels * 4);
        for _ in 0..pixels {
            canvas.extend_from_slice(&[colour[2], colour[1], colour[0], colour[3]]);
        }
        canvas
    }

    /// Draw the slide on the canvas: the picture is fitted onto the canvas
    /// and the backdrop shows at the sides.
    fn compose(&self, slide: &Slide) -> R<Vec<u8>> {
        let picture = crate::image_decode::decode_still_image(&slide.path)?;
        if picture.width == 0 || picture.height == 0 {
            return Err(format!("{}: the picture carries no pixels", slide.path.display()));
        }
        let source = Frame::from_bgra(
            picture.width,
            picture.height,
            0,
            rgba_to_bgra(&picture.rgba),
        )?;
        let (offset_x, offset_y, scaled_w, scaled_h) =
            fit_rect(picture.width, picture.height, self.width, self.height, self.deck.fit_mode());
        let scaled = super::resize_bgra_frame(&source, scaled_w, scaled_h, "lanczos")?;
        let mut canvas = self.backdrop();
        let canvas_w = self.width as usize;
        let canvas_h = self.height as usize;
        for row in 0..scaled_h as usize {
            let y = offset_y + row as i64;
            if y < 0 || y >= canvas_h as i64 {
                continue;
            }
            for column in 0..scaled_w as usize {
                let x = offset_x + column as i64;
                if x < 0 || x >= canvas_w as i64 {
                    continue;
                }
                let from = (row * scaled_w as usize + column) * 4;
                let to = (y as usize * canvas_w + x as usize) * 4;
                if from + 4 <= scaled.bgra.len() && to + 4 <= canvas.len() {
                    canvas[to..to + 4].copy_from_slice(&scaled.bgra[from..from + 4]);
                }
            }
        }
        Ok(canvas)
    }

    /// Publish the live state of the deck.
    fn publish_status(&self) {
        let status = Status {
            deck: self.deck.name.clone(),
            index: self.index,
            slides: self.deck.slides.len(),
            elapsed_ms: self.elapsed_ms,
            duration_ms: self.deck.duration_of(self.index),
            paused: self.paused,
            finished: self.finished,
            broken: self.broken.clone(),
        };
        let mut inner = self.control.lock();
        inner.published = status;
    }
}

impl Drop for SlideshowSource {
    fn drop(&mut self) {
        withdraw(&self.deck.name);
    }
}

impl FrameSource for SlideshowSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        let pts = self.clock.load(Ordering::Relaxed);
        let elapsed = pts.saturating_sub(self.last_ms);
        self.last_ms = pts;

        // A hand takes precedence over the clock.
        self.take_steps();

        if !self.paused && !self.finished {
            self.elapsed_ms = self.elapsed_ms.saturating_add(elapsed);
        }
        // The deck moves on when the slide has held for its time.
        while !self.finished && self.elapsed_ms >= self.deck.duration_of(self.index) {
            let held = self.elapsed_ms - self.deck.duration_of(self.index);
            if !self.move_to(self.travel()) {
                break;
            }
            self.elapsed_ms = held;
        }

        let background = self.deck.background_rgba();
        let (kind, length) = self.deck.transition_of(self.index, background);
        let current = self.canvas_of(self.index);
        let picture = match self.previous {
            Some(previous) if previous != self.index && length > 0 && self.elapsed_ms < length => {
                let before = self.canvas_of(previous);
                let from = Picture::from_rgba8(
                    self.width,
                    self.height,
                    &bgra_to_rgba(&before),
                )?;
                let to = Picture::from_rgba8(self.width, self.height, &bgra_to_rgba(&current))?;
                let change = SceneChange::new(from, to, Transition::new(kind, length))?;
                change.render(self.elapsed_ms).to_rgba8()
            }
            _ => current.as_ref().clone(),
        };
        let bgra = rgba_to_bgra(&picture);
        let frame = Frame::from_bgra(self.width, self.height, pts, bgra)?;
        self.publish_status();
        Ok(Some(frame))
    }
}

/// Where a picture lands on the canvas: the offset of its top-left corner,
/// and the size it is drawn at.
fn fit_rect(
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    mode: FitMode,
) -> (i64, i64, u32, u32) {
    match mode {
        FitMode::Stretch => (0, 0, dst_w, dst_h),
        FitMode::Contain => {
            let scale = (dst_w as f64 / src_w as f64).min(dst_h as f64 / src_h as f64);
            let w = ((src_w as f64 * scale).round() as u32).clamp(1, dst_w);
            let h = ((src_h as f64 * scale).round() as u32).clamp(1, dst_h);
            (
                ((dst_w - w) / 2) as i64,
                ((dst_h - h) / 2) as i64,
                w,
                h,
            )
        }
        FitMode::Cover => {
            let scale = (dst_w as f64 / src_w as f64).max(dst_h as f64 / src_h as f64);
            let w = ((src_w as f64 * scale).round() as u32).max(dst_w);
            let h = ((src_h as f64 * scale).round() as u32).max(dst_h);
            (-((w - dst_w) / 2) as i64, -((h - dst_h) / 2) as i64, w, h)
        }
    }
}

/// The pixels of a picture in the order the capture frames carry them.
fn rgba_to_bgra(rgba: &[u8]) -> Vec<u8> {
    let mut out = rgba.to_vec();
    for pixel in out.chunks_exact_mut(4) {
        pixel.swap(0, 2);
    }
    out
}

/// The pixels of a capture frame in the order the transition engine reads.
fn bgra_to_rgba(bgra: &[u8]) -> Vec<u8> {
    rgba_to_bgra(bgra)
}
