//! Pure-Rust DVD navigation: a VM plus menu, chapter, angle and stream state
//! machine that replaces the legacy external menu players. The navigator reads
//! the disc's VIDEO_TS structure in process (no external runtime), executes
//! the DVD VM commands carried by menus and program chains, and tracks menu
//! highlight and selection, multi-angle cell switching, chapter jumps, audio
//! and subtitle stream switching, and resume state in safe Rust.

use std::{collections::BTreeMap, fs, io::Write, path::Path};

use serde_json::json;

use crate::{disc::R, disc_optical::ifo, dvd_reader};

/// One 8-byte DVD-Video VM command: an opcode followed by seven operands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VmCommand {
    pub opcode: u8,
    pub operands: [u8; 7],
}

impl VmCommand {
    /// Decodes one raw 8-byte VM command.
    pub fn from_bytes(raw: &[u8; 8]) -> Self {
        let mut operands = [0u8; 7];
        operands.copy_from_slice(&raw[1..]);
        Self {
            opcode: raw[0],
            operands,
        }
    }

    /// Encodes this VM command as raw 8 bytes.
    pub fn to_bytes(&self) -> [u8; 8] {
        let mut out = [0u8; 8];
        out[0] = self.opcode;
        out[1..].copy_from_slice(&self.operands);
        out
    }
}

/// DVD-Video VM opcodes implemented by this navigator. Unlisted opcodes are
/// treated as NOP, matching the spec's tolerance for unimplemented commands.
pub const OP_NOP: u8 = 0x00;
/// Jump to a cell number in the current title (operand 0 is 1-based).
pub const OP_LINK_CN: u8 = 0x01;
/// Jump to a title (operand 0 is the title number).
pub const OP_JUMP_TITLE: u8 = 0x02;
/// Jump to a menu (operand 0 is the title number, operand 1 the menu number).
pub const OP_JUMP_MENU: u8 = 0x03;
/// Jump to a title and part of title (operand 0 the title number, operand 1
/// the part of title; both 1-based, a part of title of 0 means the first).
pub const OP_JUMP_TITLE_PTT: u8 = 0x04;
/// Call a program by index and return to the command after the call.
pub const OP_CALL_SS: u8 = 0x06;
/// Tail-call a program by index: no return frame is pushed.
pub const OP_LINK_SS: u8 = 0x07;
/// Call a program by index; same call-and-return semantics as OP_CALL_SS.
pub const OP_CALL_SL: u8 = 0x08;
/// Set a general purpose register (operand 0 the register, operand 1 the value).
pub const OP_SET_GPRM: u8 = 0x10;

/// Number of general purpose registers.
pub const GPRM_COUNT: usize = 16;

/// Total VM commands one execution may run before it is declared a runaway
/// loop.
pub const VM_STEP_BUDGET: usize = 65_536;

/// One DVD cell: the physical span and playback duration of a video fragment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NavCell {
    pub vob_id: u16,
    pub cell_id: u8,
    pub first_sector: u32,
    pub last_sector: u32,
    pub duration_ms: u64,
}

/// One selectable audio or subtitle stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NavStream {
    pub number: u8,
    pub language: String,
    pub channels: u8,
}

/// One camera angle: the ordered cell path that angle follows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NavAngle {
    pub angle: u8,
    pub cells: Vec<usize>,
}

/// One menu button: the VM commands it runs when activated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NavButton {
    pub commands: Vec<VmCommand>,
}

/// One menu. Title 0 is the video manager menu; other titles are title menus.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NavMenu {
    pub title: u8,
    pub number: u8,
    pub buttons: Vec<NavButton>,
}

/// One program chain's command table, keyed by the title it belongs to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NavProgram {
    pub title: u8,
    pub commands: Vec<VmCommand>,
}

/// One title's navigation model: cells, chapters, angles and streams.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NavTitle {
    pub title: u8,
    pub title_set: u8,
    pub cells: Vec<NavCell>,
    /// 0-based index of the first cell of each chapter; empty means one cell
    /// per chapter.
    pub chapter_cells: Vec<usize>,
    pub angles: Vec<NavAngle>,
    pub audio_streams: Vec<NavStream>,
    pub subtitle_streams: Vec<NavStream>,
}

impl NavTitle {
    /// Number of chapters (parts of title).
    pub fn chapter_count(&self) -> usize {
        if self.chapter_cells.is_empty() {
            self.cells.len()
        } else {
            self.chapter_cells.len()
        }
    }

    /// 0-based index of the first cell of a chapter.
    pub fn chapter_start(&self, chapter: usize) -> Option<usize> {
        if self.chapter_cells.is_empty() {
            if chapter < self.cells.len() {
                Some(chapter)
            } else {
                None
            }
        } else {
            self.chapter_cells
                .get(chapter)
                .copied()
                .filter(|&cell| cell < self.cells.len())
        }
    }

    /// Exclusive end of a chapter: the first cell of the next chapter, or the
    /// end of the title.
    pub fn chapter_end(&self, chapter: usize) -> Option<usize> {
        let start = self.chapter_start(chapter)?;
        let end = if self.chapter_cells.is_empty() {
            start + 1
        } else {
            self.chapter_cells
                .get(chapter + 1)
                .copied()
                .unwrap_or(self.cells.len())
        };
        Some(end.max(start))
    }
}

/// The complete navigation model of a disc.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DiscNavigation {
    pub titles: Vec<NavTitle>,
    pub menus: Vec<NavMenu>,
    pub programs: Vec<NavProgram>,
}

/// Where playback currently is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Position {
    /// Title number, 1-based.
    pub title: usize,
    /// 0-based chapter within the title.
    pub chapter: usize,
    /// 0-based cell index within the title.
    pub cell: usize,
    /// Milliseconds elapsed inside the current chapter.
    pub elapsed_ms: u64,
    /// 1-based angle number.
    pub angle: u8,
}

/// A savable resume point: the title, chapter and offset inside it, plus the
/// selected angle and streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResumeState {
    /// 0-based title index.
    pub title: usize,
    /// 0-based chapter.
    pub chapter: usize,
    /// Milliseconds elapsed inside the chapter.
    pub elapsed_ms: u64,
    /// 0-based angle index.
    pub angle: usize,
    /// 0-based audio stream number.
    pub audio: usize,
    /// Selected subtitle stream number; None means subtitles are off.
    pub subtitle: Option<u8>,
}

/// The DVD navigation state machine.
pub struct Navigator {
    disc: DiscNavigation,
    /// Title index, or usize::MAX until a title is loaded.
    title: usize,
    cell: usize,
    cell_elapsed_ms: u64,
    angle: usize,
    audio: usize,
    subtitle: Option<u8>,
    menu: Option<(u8, u8)>,
    highlighted: Option<usize>,
    gprm: [u8; GPRM_COUNT],
}

impl Navigator {
    /// Builds a navigator over a navigation model. Every title is given at
    /// least one angle so navigation stays total.
    pub fn new(disc: DiscNavigation) -> Self {
        let mut disc = disc;
        for title in &mut disc.titles {
            if title.angles.is_empty() {
                title.angles.push(NavAngle {
                    angle: 1,
                    cells: (0..title.cells.len()).collect(),
                });
            }
        }
        Self {
            disc,
            // No title is loaded until one is started, mirroring a player
            // that powers on at the video manager menu.
            title: usize::MAX,
            cell: 0,
            cell_elapsed_ms: 0,
            angle: 0,
            audio: 0,
            subtitle: None,
            menu: None,
            highlighted: None,
            gprm: [0; GPRM_COUNT],
        }
    }

    /// Opens a disc: reads VIDEO_TS and builds the navigation model in
    /// process.
    pub fn open(root: &Path) -> R<Navigator> {
        Ok(Navigator::new(build_navigation(root)?))
    }

    /// The current title, if any.
    pub fn current_title(&self) -> Option<&NavTitle> {
        self.disc.titles.get(self.title)
    }

    /// Where playback currently is.
    pub fn position(&self) -> Option<Position> {
        let title = self.current_title()?;
        Some(Position {
            title: title.title as usize,
            chapter: self.chapter(),
            cell: self.cell,
            elapsed_ms: self.chapter_elapsed(),
            angle: self.active_angle().map(|a| a.angle).unwrap_or(0),
        })
    }

    /// The 0-based chapter of the current cell.
    pub fn chapter(&self) -> usize {
        let starts = self.chapter_starts();
        if starts.is_empty() {
            return 0;
        }
        starts
            .partition_point(|&start| start <= self.cell)
            .saturating_sub(1)
    }

    fn chapter_starts(&self) -> Vec<usize> {
        match self.current_title() {
            None => Vec::new(),
            Some(title) if title.chapter_cells.is_empty() => {
                (0..title.cells.len()).collect()
            }
            Some(title) => title.chapter_cells.clone(),
        }
    }

    /// The half-open cell range of a chapter in the title's cell list.
    fn chapter_range(&self, chapter: usize) -> (usize, usize) {
        let Some(title) = self.current_title() else {
            return (0, 0);
        };
        let starts = self.chapter_starts();
        if starts.is_empty() {
            return (0, 0);
        }
        let index = chapter.min(starts.len() - 1);
        let start = starts[index].min(title.cells.len());
        let end = starts
            .get(index + 1)
            .copied()
            .unwrap_or(title.cells.len())
            .max(start);
        (start, end)
    }

    /// The active angle.
    pub fn active_angle(&self) -> Option<&NavAngle> {
        self.current_title()?.angles.get(self.angle)
    }

    /// Number of camera angles; 0 until a title is loaded.
    pub fn angle_count(&self) -> usize {
        self.current_title()
            .map(|title| title.angles.len().max(1))
            .unwrap_or(0)
    }

    /// The active angle's cell path in playback order. When the current cell
    /// is not on the path (a hand-built model can do that), the full cell
    /// list is returned so navigation stays total.
    fn active_path(&self) -> Vec<usize> {
        match self.current_title() {
            None => Vec::new(),
            Some(title) => match title.angles.get(self.angle) {
                Some(angle)
                    if !angle.cells.is_empty() && angle.cells.contains(&self.cell) =>
                {
                    angle.cells.clone()
                }
                _ => (0..title.cells.len()).collect(),
            },
        }
    }

    /// Milliseconds elapsed inside the current chapter, measured along the
    /// active angle's path.
    pub fn chapter_elapsed(&self) -> u64 {
        let Some(title) = self.current_title() else {
            return 0;
        };
        let (start, end) = self.chapter_range(self.chapter());
        let mut sum = 0u64;
        for &cell in &self.active_path() {
            if cell < start {
                continue;
            }
            if cell >= end || cell >= self.cell {
                break;
            }
            sum += title.cells[cell].duration_ms;
        }
        sum + self.cell_elapsed_ms
    }

    /// Opens a menu by title and menu number; title 0 is the video manager.
    pub fn open_menu(&mut self, title: u8, number: u8) -> R<()> {
        if !self
            .disc
            .menus
            .iter()
            .any(|menu| menu.title == title && menu.number == number)
        {
            return Err(format!("Unknown DVD menu {title}/{number}"));
        }
        self.menu = Some((title, number));
        self.highlighted = None;
        Ok(())
    }

    /// Closes the open menu, if any.
    pub fn close_menu(&mut self) {
        self.menu = None;
        self.highlighted = None;
    }

    /// The open menu, if any.
    pub fn open_menu_ref(&self) -> Option<&NavMenu> {
        let (title, number) = self.menu?;
        self.disc
            .menus
            .iter()
            .find(|menu| menu.title == title && menu.number == number)
    }

    /// Number of buttons on the open menu.
    pub fn button_count(&self) -> usize {
        self.open_menu_ref()
            .map(|menu| menu.buttons.len())
            .unwrap_or(0)
    }

    /// The highlighted button, if any.
    pub fn highlighted_button(&self) -> Option<usize> {
        self.highlighted
    }

    /// Moves the highlight by `delta` buttons, wrapping at both ends. With no
    /// highlight yet, moving forward lands on the first button and moving
    /// backward on the last.
    pub fn move_highlight(&mut self, delta: isize) {
        let count = self.button_count();
        if count == 0 {
            return;
        }
        let next = match self.highlighted {
            None => {
                if delta >= 0 {
                    0
                } else {
                    count - 1
                }
            }
            Some(here) => {
                let step = delta.rem_euclid(count as isize) as usize;
                (here + step) % count
            }
        };
        self.highlighted = Some(next);
    }

    /// Highlights a specific button.
    pub fn highlight_button(&mut self, index: usize) -> R<()> {
        if index >= self.button_count() {
            return Err(format!("Unknown DVD menu button {index}"));
        }
        self.highlighted = Some(index);
        Ok(())
    }

    /// Runs the highlighted button's VM commands.
    pub fn activate_highlighted(&mut self) -> R<()> {
        let index = self.highlighted.ok_or("No highlighted DVD menu button")?;
        let commands = self
            .open_menu_ref()
            .and_then(|menu| menu.buttons.get(index))
            .map(|button| button.commands.clone())
            .ok_or("Unknown DVD menu button")?;
        self.execute(&commands)
    }

    /// Starts a title by number: the first chapter, the first angle, the first
    /// audio stream, subtitles off and no menu open.
    pub fn start_title(&mut self, title_number: u8) -> R<()> {
        let index = self
            .disc
            .titles
            .iter()
            .position(|title| title.title == title_number)
            .ok_or_else(|| format!("Unknown DVD title {title_number}"))?;
        self.load_title(index);
        Ok(())
    }

    /// Alias of start_title: selects a title and starts it from the first
    /// chapter.
    pub fn select_title(&mut self, title_number: u8) -> R<()> {
        self.start_title(title_number)
    }

    fn load_title(&mut self, index: usize) {
        self.title = index;
        self.angle = 0;
        self.audio = 0;
        self.subtitle = None;
        self.menu = None;
        self.highlighted = None;
        self.cell_elapsed_ms = 0;
        let start = self
            .current_title()
            .and_then(|title| title.chapter_start(0))
            .unwrap_or(0);
        self.cell = self
            .current_title()
            .map(|title| first_path_cell_from(title, 0, start))
            .unwrap_or(0);
    }

    /// Jumps to a chapter (0-based), clamped to the title's chapter range.
    pub fn jump_to_chapter(&mut self, chapter: usize) -> R<()> {
        let Some(title) = self.current_title() else {
            return Err("No DVD title loaded".into());
        };
        let count = title.chapter_count();
        let chapter = chapter.min(count.saturating_sub(1));
        let start = title.chapter_start(chapter).unwrap_or(0);
        let landed = first_path_cell_from(title, self.angle, start);
        self.cell = landed;
        self.cell_elapsed_ms = 0;
        Ok(())
    }

    /// Jumps to the next chapter; stays on the last chapter at the end.
    pub fn next_chapter(&mut self) -> R<()> {
        let count = self
            .current_title()
            .map(|title| title.chapter_count())
            .unwrap_or(0);
        let next = (self.chapter() + 1).min(count.saturating_sub(1));
        self.jump_to_chapter(next)
    }

    /// Jumps to the previous chapter; stays on the first chapter at the start.
    pub fn previous_chapter(&mut self) -> R<()> {
        let previous = self.chapter().saturating_sub(1);
        self.jump_to_chapter(previous)
    }

    /// Switches to an angle (1-based), keeping the current position's index
    /// inside the angle's cell path. Angle blocks align slots, so the same
    /// slot on the new path is the faithful counterpart.
    pub fn select_angle(&mut self, angle: u8) -> R<()> {
        let Some(title) = self.current_title() else {
            return Err("No DVD title loaded".into());
        };
        let count = title.angles.len().max(1);
        let index = usize::from(angle)
            .checked_sub(1)
            .filter(|&i| i < count)
            .ok_or_else(|| format!("Unknown DVD angle {angle}"))?;
        if index == self.angle {
            return Ok(());
        }
        let target = {
            let slot = title
                .angles
                .get(self.angle)
                .and_then(|angle| angle.cells.iter().position(|&cell| cell == self.cell))
                .unwrap_or(0);
            match title.angles.get(index) {
                Some(angle) if !angle.cells.is_empty() => {
                    Some(angle.cells[slot.min(angle.cells.len() - 1)])
                }
                _ => None,
            }
        };
        self.angle = index;
        self.cell_elapsed_ms = 0;
        if let Some(cell) = target {
            self.cell = cell;
        }
        Ok(())
    }

    /// Cycles to the next angle, wrapping. A single-angle title is a no-op.
    pub fn next_angle(&mut self) -> R<()> {
        let count = self.angle_count();
        if count <= 1 {
            return Ok(());
        }
        self.select_angle(((self.angle + 1) % count + 1) as u8)
    }

    /// Cycles to the previous angle, wrapping. A single-angle title is a
    /// no-op.
    pub fn previous_angle(&mut self) -> R<()> {
        let count = self.angle_count();
        if count <= 1 {
            return Ok(());
        }
        self.select_angle(((self.angle + count - 1) % count + 1) as u8)
    }

    /// Number of selectable audio streams.
    pub fn audio_count(&self) -> usize {
        self.current_title()
            .map(|title| title.audio_streams.len())
            .unwrap_or(0)
    }

    /// The selected audio stream.
    pub fn selected_audio(&self) -> Option<&NavStream> {
        self.current_title()?.audio_streams.get(self.audio)
    }

    /// Selects an audio stream by number. A title without streams keeps its
    /// selection untouched.
    pub fn select_audio(&mut self, number: u8) -> R<()> {
        let Some(title) = self.current_title() else {
            return Err("No DVD title loaded".into());
        };
        if title.audio_streams.is_empty() {
            return Ok(());
        }
        let index = title
            .audio_streams
            .iter()
            .position(|stream| stream.number == number)
            .ok_or_else(|| format!("Unknown DVD audio stream {number}"))?;
        self.audio = index;
        Ok(())
    }

    /// Selects the next audio stream, wrapping.
    pub fn next_audio(&mut self) {
        let count = self.audio_count();
        if count > 0 {
            self.audio = (self.audio + 1) % count;
        }
    }

    /// Selects the previous audio stream, wrapping.
    pub fn previous_audio(&mut self) {
        let count = self.audio_count();
        if count > 0 {
            self.audio = (self.audio + count - 1) % count;
        }
    }

    /// Number of selectable subtitle streams.
    pub fn subtitle_count(&self) -> usize {
        self.current_title()
            .map(|title| title.subtitle_streams.len())
            .unwrap_or(0)
    }

    /// The selected subtitle stream, if any.
    pub fn selected_subtitle(&self) -> Option<&NavStream> {
        let number = self.subtitle?;
        self.current_title()?
            .subtitle_streams
            .iter()
            .find(|stream| stream.number == number)
    }

    /// Selects a subtitle stream by number. An empty stream table accepts any
    /// number: the IFO reader does not expose subtitle streams, so the table
    /// stays empty on real discs and the number is passed through.
    pub fn select_subtitle(&mut self, number: u8) -> R<()> {
        let Some(title) = self.current_title() else {
            return Err("No DVD title loaded".into());
        };
        if !title.subtitle_streams.is_empty()
            && !title.subtitle_streams.iter().any(|stream| stream.number == number)
        {
            return Err(format!("Unknown DVD subtitle stream {number}"));
        }
        self.subtitle = Some(number);
        Ok(())
    }

    /// Turns subtitles off.
    pub fn subtitles_off(&mut self) {
        self.subtitle = None;
    }

    /// Steps to the next subtitle stream, wrapping. From off, steps forward
    /// to the first stream.
    pub fn next_subtitle(&mut self) {
        let count = self.subtitle_count();
        if count == 0 {
            return;
        }
        let streams = self
            .current_title()
            .map(|title| title.subtitle_streams.clone())
            .unwrap_or_default();
        let next = match self.subtitle {
            None => 0,
            Some(number) => {
                streams
                    .iter()
                    .position(|stream| stream.number == number)
                    .unwrap_or(0)
                    + 1
            }
        } % count;
        if let Some(stream) = streams.get(next) {
            self.subtitle = Some(stream.number);
        }
    }

    /// Steps to the previous subtitle stream, wrapping. From off, steps
    /// backward to the last stream.
    pub fn previous_subtitle(&mut self) {
        let count = self.subtitle_count();
        if count == 0 {
            return;
        }
        let streams = self
            .current_title()
            .map(|title| title.subtitle_streams.clone())
            .unwrap_or_default();
        let next = match self.subtitle {
            None => count - 1,
            Some(number) => {
                let index = streams
                    .iter()
                    .position(|stream| stream.number == number)
                    .unwrap_or(0);
                (index + count - 1) % count
            }
        };
        if let Some(stream) = streams.get(next) {
            self.subtitle = Some(stream.number);
        }
    }

    /// Advances playback by `millis` along the active angle's cell path. Time
    /// that runs past the end of the title clamps on its last cell.
    pub fn advance(&mut self, millis: u64) {
        let Some(title) = self.current_title() else {
            return;
        };
        if title.cells.is_empty() {
            return;
        }
        let cells = title.cells.clone();
        let path = self.active_path();
        let mut index = match path.iter().position(|&cell| cell == self.cell) {
            Some(index) => index,
            None => {
                self.cell = path[0];
                self.cell_elapsed_ms = 0;
                0
            }
        };
        let mut remaining = millis;
        while remaining > 0 {
            let duration = cells[path[index]].duration_ms;
            let room = duration.saturating_sub(self.cell_elapsed_ms);
            if remaining <= room {
                self.cell_elapsed_ms += remaining;
                return;
            }
            remaining -= room;
            self.cell_elapsed_ms = 0;
            if index + 1 < path.len() {
                index += 1;
                self.cell = path[index];
            } else {
                self.cell = *path.last().unwrap_or(&self.cell);
                self.cell_elapsed_ms = cells[self.cell].duration_ms;
                return;
            }
        }
    }

    /// Captures the current playback position as a resume state.
    pub fn resume_state(&self) -> Option<ResumeState> {
        self.current_title()?;
        Some(ResumeState {
            title: self.title,
            chapter: self.chapter(),
            elapsed_ms: self.chapter_elapsed(),
            angle: self.angle,
            audio: self.audio,
            subtitle: self.subtitle,
        })
    }

    /// Restores a resume state. The chapter and offset clamp to the title's
    /// range, and the offset lands at the earliest equivalent position along
    /// the active angle's path, so a state captured by resume_state always
    /// round-trips.
    pub fn restore_resume(&mut self, state: ResumeState) -> R<()> {
        let Some(title) = self.disc.titles.get(state.title) else {
            return Err(format!("Unknown DVD title index {}", state.title));
        };
        let angle_count = title.angles.len().max(1);
        let angle = state.angle.min(angle_count - 1);
        let audio = state.audio.min(title.audio_streams.len().saturating_sub(1));
        if let Some(number) = state.subtitle {
            if !title.subtitle_streams.is_empty()
                && !title.subtitle_streams.iter().any(|stream| stream.number == number)
            {
                return Err(format!("Unknown DVD subtitle stream {number}"));
            }
        }
        self.title = state.title;
        self.angle = angle;
        self.audio = audio;
        self.subtitle = state.subtitle;
        self.menu = None;
        self.highlighted = None;

        let chapter = state.chapter.min(title.chapter_count().saturating_sub(1));
        let (start, end) = self.chapter_range(chapter);
        let mut chapter_ms = 0u64;
        let mut landed: Option<(usize, u64)> = None;
        let mut last: Option<(usize, u64)> = None;
        for &cell in &self.active_path() {
            if cell < start {
                continue;
            }
            if cell >= end {
                break;
            }
            let duration = title.cells[cell].duration_ms;
            last = Some((cell, duration));
            let remaining = state.elapsed_ms.saturating_sub(chapter_ms);
            if remaining < duration {
                landed = Some((cell, remaining));
                break;
            }
            chapter_ms += duration;
        }
        let (cell, elapsed) = match landed {
            Some(pair) => pair,
            // The offset reached the end of the chapter: clamp on its last
            // path cell.
            None => last.unwrap_or((start.min(end), 0)),
        };
        self.cell = cell;
        self.cell_elapsed_ms = elapsed;
        Ok(())
    }

    /// Reads a general purpose register.
    pub fn gprm(&self, index: usize) -> R<u8> {
        self.gprm
            .get(index)
            .copied()
            .ok_or_else(|| format!("Invalid GPRM index {index}"))
    }

    /// Runs a VM command table. Calls splice the titled program's commands
    /// onto a call stack and return to the command after the call when the
    /// called program ends; a jump command ends execution and takes over
    /// navigation, discarding any pending calls. Unknown opcodes are treated
    /// as NOP. Execution stops with an error when it exceeds the step budget.
    pub fn execute(&mut self, commands: &[VmCommand]) -> R<()> {
        let mut stack: Vec<(Vec<VmCommand>, usize)> = Vec::new();
        let mut table: Vec<VmCommand> = commands.to_vec();
        let mut ip = 0usize;
        let mut steps = 0usize;
        loop {
            if ip >= table.len() {
                match stack.pop() {
                    Some((caller, next)) => {
                        table = caller;
                        ip = next;
                    }
                    None => return Ok(()),
                }
                continue;
            }
            steps += 1;
            if steps > VM_STEP_BUDGET {
                return Err("DVD VM step budget exceeded".into());
            }
            let command = table[ip];
            ip += 1;
            match command.opcode {
                OP_NOP => {}
                OP_SET_GPRM => {
                    let register = usize::from(command.operands[0]);
                    if register >= GPRM_COUNT {
                        return Err(format!(
                            "Invalid GPRM index {}",
                            command.operands[0]
                        ));
                    }
                    self.gprm[register] = command.operands[1];
                }
                OP_LINK_CN => {
                    self.link_to_cell(command.operands[0])?;
                    return Ok(());
                }
                OP_JUMP_TITLE => {
                    self.start_title(command.operands[0])?;
                    return Ok(());
                }
                OP_JUMP_MENU => {
                    self.open_menu(command.operands[0], command.operands[1])?;
                    return Ok(());
                }
                OP_JUMP_TITLE_PTT => {
                    self.jump_title_ptt(command.operands[0], command.operands[1])?;
                    return Ok(());
                }
                OP_CALL_SS | OP_CALL_SL => {
                    let called = self
                        .call_table(command.operands[0])?;
                    stack.push((table, ip));
                    table = called;
                    ip = 0;
                }
                OP_LINK_SS => {
                    table = self.call_table(command.operands[0])?;
                    ip = 0;
                }
                _ => {}
            }
        }
    }

    /// The command table of the program at `index`.
    fn call_table(&self, index: u8) -> R<Vec<VmCommand>> {
        self.disc
            .programs
            .get(usize::from(index))
            .map(|program| program.commands.clone())
            .ok_or_else(|| format!("Unknown DVD program {}", index))
    }

    /// Jumps to a 1-based cell number in the current title, clamped to the
    /// title's cell range and snapped to the active angle's path.
    fn link_to_cell(&mut self, cell: u8) -> R<()> {
        let Some(title) = self.current_title() else {
            return Err("No DVD title loaded".into());
        };
        if title.cells.is_empty() {
            return Ok(());
        }
        let index = usize::from(cell).saturating_sub(1).min(title.cells.len() - 1);
        let path = self.active_path();
        let landed = path
            .iter()
            .find(|&&cell| cell >= index)
            .copied()
            .unwrap_or_else(|| path[path.len() - 1]);
        self.cell = landed;
        self.cell_elapsed_ms = 0;
        Ok(())
    }

    /// Jumps to a title and part of title by number; the part of title is
    /// 1-based, and 0 means the first chapter.
    fn jump_title_ptt(&mut self, number: u8, ptt: u8) -> R<()> {
        self.start_title(number)?;
        self.jump_to_chapter(usize::from(ptt).saturating_sub(1))
    }

    /// A JSON description of the disc model and the current navigation state,
    /// for headless inspection.
    pub fn summary(&self) -> serde_json::Value {
        json!({
            "titles": self.disc.titles.iter().map(|title| json!({
                "title": title.title,
                "title_set": title.title_set,
                "chapters": title.chapter_count(),
                "angles": title.angles.len().max(1),
                "cells": title.cells.len(),
                "audio_tracks": title.audio_streams.len(),
                "subtitle_tracks": title.subtitle_streams.len(),
            })).collect::<Vec<_>>(),
            "menus": self.disc.menus.iter().map(|menu| json!({
                "title": menu.title,
                "number": menu.number,
                "buttons": menu.buttons.len(),
            })).collect::<Vec<_>>(),
            "programs": self.disc.programs.len(),
            "menu_open": self.menu.is_some(),
            "highlighted_button": self.highlighted,
            "position": self.position().map(|position| json!({
                "title": position.title,
                "chapter": position.chapter,
                "cell": position.cell,
                "elapsed_ms": position.elapsed_ms,
                "angle": position.angle,
            })),
            "audio": self.audio,
            "subtitle": self.subtitle,
            "gprm": self.gprm.iter().copied().collect::<Vec<_>>(),
        })
    }
}

/// The first cell of an angle's path at or after `from`, or the path's last
/// cell when none qualifies.
fn first_path_cell_from(title: &NavTitle, angle: usize, from: usize) -> usize {
    if let Some(angle) = title.angles.get(angle) {
        if !angle.cells.is_empty() {
            if let Some(&cell) = angle.cells.iter().find(|&&cell| cell >= from) {
                return cell;
            }
            return *angle.cells.last().unwrap_or(&from);
        }
    }
    from.min(title.cells.len().saturating_sub(1))
}

/// Builds the navigation model from a disc's VIDEO_TS directory, in process.
fn build_navigation(root: &Path) -> R<DiscNavigation> {
    let summary = ifo::read_dvd_structure(root)?;
    let video_ts = if root.join("VIDEO_TS").is_dir() {
        root.join("VIDEO_TS")
    } else {
        root.to_path_buf()
    };
    let mut vts_cache: BTreeMap<u8, Vec<u8>> = BTreeMap::new();
    let mut titles = Vec::with_capacity(summary.titles.len());
    let mut programs = Vec::with_capacity(summary.titles.len());

    for entry in &summary.titles {
        let vts_bytes = vts_cache
            .entry(entry.vts_number)
            .or_insert_with(|| {
                let path = video_ts.join(format!("VTS_{:02}_0.IFO", entry.vts_number));
                fs::read(&path).unwrap_or_default()
            })
            .clone();
        let pgc_number = usize::from(entry.vts_title_number.max(1));
        let pgc = dvd_reader::parse_vts_pgc(&vts_bytes, entry.vts_number, pgc_number)
            .map_err(|e| format!("title {}: {e}", entry.title_number))?;
        let cells = pgc
            .cells
            .iter()
            .map(|cell| NavCell {
                vob_id: cell.vob_id,
                cell_id: cell.cell_id,
                first_sector: cell.first_sector,
                last_sector: cell.last_sector,
                duration_ms: cell.duration_ms,
            })
            .collect::<Vec<_>>();
        let chapter_cells = if !pgc.program_cells.is_empty() {
            pgc.program_cells
                .iter()
                .map(|&cell| cell.saturating_sub(1))
                .collect::<Vec<_>>()
        } else {
            // No program map: spread the declared chapter count evenly over
            // the cells so the title still reports its real chapter count.
            let chapters = usize::from(entry.chapters).max(1);
            if cells.len() >= chapters {
                (0..chapters)
                    .map(|index| index * cells.len() / chapters)
                    .collect()
            } else {
                Vec::new()
            }
        };
        let audio_streams = pgc
            .audio_tracks
            .iter()
            .map(|track| NavStream {
                number: track.index as u8,
                language: track.language.clone(),
                channels: track.channels,
            })
            .collect::<Vec<_>>();
        // Explicit interleaved cells can occupy different sector ranges.
        let parsed = title_set::VtsIfo::parse(&vts_bytes).ok();
        let angles = match parsed.as_ref().and_then(|v| v.pgcs().get(pgc_number - 1)) {
            Some(chain) if chain.cell_count() == cells.len() && !chain.angle_blocks().is_empty() => {
                let count = chain.angle_blocks().iter().map(|b| b.cells.len()).max().unwrap();
                (1..=count).map(|n| Ok(NavAngle {
                    angle: u8::try_from(n).map_err(|_| "Invalid angle count")?,
                    cells: chain.cells_for_angle(n)?,
                })).collect::<R<Vec<_>>>()?
            }
            _ => detect_angles(&cells, entry.angles),
        };
        let commands = pgc_command_table(&vts_bytes, pgc_number)?;
        titles.push(NavTitle {
            title: entry.title_number as u8,
            title_set: entry.vts_number,
            cells,
            chapter_cells,
            angles,
            audio_streams,
            // The IFO reader does not expose subtitle streams.
            subtitle_streams: Vec::new(),
        });
        programs.push(NavProgram {
            title: entry.title_number as u8,
            commands,
        });
    }

    let mut menus = Vec::new();
    if !summary.menu_vm_commands.is_empty() {
        menus.push(NavMenu {
            title: 0,
            number: 1,
            buttons: vec![NavButton {
                commands: summary
                    .menu_vm_commands
                    .iter()
                    .map(|raw| VmCommand::from_bytes(raw))
                    .collect(),
            }],
        });
    }

    Ok(DiscNavigation {
        titles,
        menus,
        programs,
    })
}

/// Reads a PGC's command table (its pre-commands) from VTS IFO bytes. The
/// command table layout mirrors the one read_dvd_structure parses for the
/// video manager menu.
fn pgc_command_table(ifo: &[u8], pgc_number: usize) -> R<Vec<VmCommand>> {
    const SECTOR: usize = 2048;
    let be16 = |off: usize| -> R<u16> {
        if off + 2 > ifo.len() {
            return Err("Unexpected EOF in IFO".into());
        }
        Ok(u16::from_be_bytes([ifo[off], ifo[off + 1]]))
    };
    let be32 = |off: usize| -> R<u32> {
        if off + 4 > ifo.len() {
            return Err("Unexpected EOF in IFO".into());
        }
        Ok(u32::from_be_bytes([ifo[off], ifo[off + 1], ifo[off + 2], ifo[off + 3]]))
    };
    let pgci = be32(0xCC)? as usize;
    let pgci_off = pgci * SECTOR;
    if pgci_off + 8 + pgc_number * 8 > ifo.len() {
        return Err("VTS PGC table out of bounds".into());
    }
    let entry = pgci_off + 8 + (pgc_number - 1) * 8;
    let pgc_rel = be32(entry + 4)? as usize;
    let pgc_off = pgci_off + pgc_rel;
    if pgc_off + 0xE6 > ifo.len() {
        return Err("PGC table out of bounds".into());
    }
    let cmd_off = be16(pgc_off + 0xE4)? as usize;
    if cmd_off == 0 || pgc_off + cmd_off + 8 > ifo.len() {
        return Ok(Vec::new());
    }
    let count = be16(pgc_off + cmd_off)? as usize;
    let mut commands = Vec::with_capacity(count);
    for index in 0..count {
        let at = pgc_off + cmd_off + 8 + index * 8;
        if at + 8 > ifo.len() {
            break;
        }
        let mut raw = [0u8; 8];
        raw.copy_from_slice(&ifo[at..at + 8]);
        commands.push(VmCommand::from_bytes(&raw));
    }
    Ok(commands)
}

/// Detects camera angles geometrically. The IFO builder in this repository
/// writes cell flag byte 0 for every cell, so the flag bytes playback.rs
/// validates against are not available here; a block is instead a run of
/// consecutive cells sharing one playback duration, the geometric counterpart
/// of the equal-time check playback.rs performs on flagged blocks. Consecutive
/// slots with one duration merge into a single run and are split back into
/// blocks of the declared angle count. Cells outside a full block follow every
/// angle, and when no usable block exists every angle follows the full cell
/// list.
fn detect_angles(cells: &[NavCell], declared: u8) -> Vec<NavAngle> {
    let total = cells.len();
    let count = usize::from(declared).max(1);
    if total == 0 || count == 1 {
        return vec![NavAngle {
            angle: 1,
            cells: (0..total).collect(),
        }];
    }
    let mut blocks: Vec<Vec<usize>> = Vec::new();
    let mut start = 0;
    while start < total {
        let mut end = start + 1;
        while end < total && cells[end].duration_ms == cells[start].duration_ms {
            end += 1;
        }
        let mut offset = start;
        while offset + count <= end {
            blocks.push((offset..offset + count).collect());
            offset += count;
        }
        start = end;
    }
    let mut slot = vec![usize::MAX; total];
    for block in &blocks {
        for (position, &cell) in block.iter().enumerate() {
            slot[cell] = position;
        }
    }
    let mut paths = vec![Vec::new(); count];
    for cell in 0..total {
        if slot[cell] == usize::MAX {
            for path in &mut paths {
                path.push(cell);
            }
        } else {
            paths[slot[cell]].push(cell);
        }
    }
    if paths.iter().any(|path| path.is_empty()) {
        return (0..count)
            .map(|angle| NavAngle {
                angle: (angle + 1) as u8,
                cells: (0..total).collect(),
            })
            .collect();
    }
    paths
        .into_iter()
        .enumerate()
        .map(|(angle, cells)| NavAngle {
            angle: (angle + 1) as u8,
            cells,
        })
        .collect()
}

use disc_library::title_set;
pub mod subpicture;
mod menu_picture;

/// Render a disc menu and return its pixels for the UI alongside the PNG receipt.
pub fn menu_preview(input: &serde_json::Value) -> R<(serde_json::Value, usize, usize, Vec<u8>)> {
    menu_picture::menu_preview(input)
}

/// Decode the final displayed menu subpicture and write a transparent PNG.
pub fn subpicture_png(packet: &Path, palette: &Path, output: &Path) -> R<String> {
    let colors = title_set::Clut::from_bytes(&fs::read(palette).map_err(|e| e.to_string())?)?;
    let pictures = title_set::parse_spu(&fs::read(packet).map_err(|e| e.to_string())?)?;
    let picture = pictures.last().ok_or("subpicture has no display frame")?;
    let pixels = picture.paint_rgba(&colors)?;
    let png = encode_rgba_png(picture.width, picture.height, &pixels)?;
    if let Some(parent) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let mut file = fs::OpenOptions::new().write(true).create_new(true).open(output).map_err(|e| e.to_string())?;
    file.write_all(&png).map_err(|e| e.to_string())?;
    file.flush().map_err(|e| e.to_string())?;
    Ok(output.to_string_lossy().into_owned())
}

/// Headless DVD navigation and menu-picture operation.
pub fn operation(input: &serde_json::Value) -> R<serde_json::Value> {
    let required = |key: &str| input.get(key).and_then(serde_json::Value::as_str)
        .ok_or_else(|| format!("dvd_nav requires {key}"));
    if input.get("action").and_then(serde_json::Value::as_str) == Some("subpicture_png") || (input.get("action").is_none() && input.get("packet").is_some()) {
        let path = subpicture_png(Path::new(required("packet")?), Path::new(required("palette")?), Path::new(required("output")?))?;
        return Ok(json!({"path": path}));
    }
    if input.get("action").and_then(serde_json::Value::as_str) == Some("menu_picture") {
        return menu_picture::render(input);
    }
    if input.get("action").and_then(serde_json::Value::as_str) == Some("play") {
        return play_operation(input);
    }
    let mut nav = Navigator::open(Path::new(required("source")?))?;
    if let Some(title) = input.get("title") {
        let number = title.as_u64().and_then(|n| u8::try_from(n).ok()).ok_or("invalid DVD title")?;
        nav.start_title(number)?;
    }
    if let Some(chapter) = input.get("chapter") {
        let chapter = chapter.as_u64().and_then(|n| usize::try_from(n).ok()).ok_or("invalid DVD chapter")?;
        nav.jump_to_chapter(chapter)?;
    }
    if let Some(angle) = input.get("angle") {
        let angle = angle.as_u64().and_then(|n| u8::try_from(n).ok()).ok_or("invalid DVD angle")?;
        nav.select_angle(angle)?;
    }
    if let Some(audio) = input.get("audio") {
        let audio = audio.as_u64().and_then(|n| u8::try_from(n).ok()).ok_or("invalid DVD audio stream")?;
        nav.select_audio(audio)?;
    }
    if let Some(subtitle) = input.get("subtitle") {
        if subtitle.is_null() { nav.subtitles_off(); }
        else {
            let subtitle = subtitle.as_u64().and_then(|n| u8::try_from(n).ok()).ok_or("invalid DVD subtitle stream")?;
            nav.select_subtitle(subtitle)?;
        }
    }
    if let Some(action) = input.get("action").and_then(serde_json::Value::as_str) {
        match action {
            "next_chapter" => nav.next_chapter()?,
            "previous_chapter" => nav.previous_chapter()?,
            "next_angle" => nav.next_angle()?,
            "previous_angle" => nav.previous_angle()?,
            "next_audio" => nav.next_audio(),
            "previous_audio" => nav.previous_audio(),
            "next_subtitle" => nav.next_subtitle(),
            "previous_subtitle" => nav.previous_subtitle(),
            "subtitles_off" => nav.subtitles_off(),
            "advance" => {
                let millis = input.get("millis").and_then(serde_json::Value::as_u64).ok_or("advance requires millis")?;
                nav.advance(millis);
            }
            "open_menu" => {
                let title = input.get("menu_title").and_then(serde_json::Value::as_u64)
                    .and_then(|n| u8::try_from(n).ok()).ok_or("open_menu requires menu_title")?;
                let number = input.get("menu_number").and_then(serde_json::Value::as_u64)
                    .and_then(|n| u8::try_from(n).ok()).ok_or("open_menu requires menu_number")?;
                nav.open_menu(title, number)?;
                if let Some(button) = input.get("button").and_then(serde_json::Value::as_u64) {
                    nav.highlight_button(usize::try_from(button).map_err(|_| "invalid menu button")?)?;
                }
            }
            _ => return Err(format!("unknown DVD navigation action {action}")),
        }
    }
    Ok(nav.summary())
}

fn play_operation(input: &serde_json::Value) -> R<serde_json::Value> {
    let source = input.get("source").and_then(serde_json::Value::as_str).ok_or("play requires source")?;
    let output = input.get("output").and_then(serde_json::Value::as_str).ok_or("play requires output")?;
    let output = Path::new(output);
    if !output.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("mp4")) { return Err("DVD playback output must be MP4".into()); }
    let title_number = input.get("title").and_then(serde_json::Value::as_u64).and_then(|n| u8::try_from(n).ok()).ok_or("play requires DVD title")?;
    let root = Path::new(source);
    let mut navigator = Navigator::open(root)?;
    navigator.start_title(title_number)?;
    let title = navigator.current_title().ok_or("DVD title is unavailable")?.clone();
    let pgc_number = ifo::read_dvd_structure(root)?.titles.iter()
        .find(|item| item.title_number == u16::from(title_number))
        .map(|item| usize::from(item.vts_title_number.max(1)))
        .ok_or("DVD title map is unavailable")?;
    let chapter = input.get("chapter").and_then(serde_json::Value::as_u64);
    if chapter.is_some_and(|n| n >= title.chapter_count() as u64) { return Err("DVD chapter is unavailable".into()); }
    let angle = input.get("angle").and_then(serde_json::Value::as_u64).unwrap_or(1);
    let angle_path = title.angles.iter().find(|a| u64::from(a.angle) == angle).ok_or("DVD angle is unavailable")?.cells.clone();
    let subtitle = input.get("subtitle").filter(|v| !v.is_null()).map(|v| v.as_u64().and_then(|n| u8::try_from(n).ok()).filter(|n| *n < 32).ok_or("Invalid DVD subtitle stream")).transpose()?;
    let audio = input.get("audio").filter(|v| !v.is_null()).map(|v| v.as_u64().and_then(|n| u8::try_from(n).ok()).filter(|n| *n < 8).ok_or("Invalid DVD audio stream")).transpose()?;
    let video_ts = if root.join("VIDEO_TS").is_dir() { root.join("VIDEO_TS") } else { root.to_path_buf() };
    let ifo_path = video_ts.join(format!("VTS_{:02}_0.IFO", title.title_set));
    let ifo = fs::read(&ifo_path).map_err(|e| format!("Read {}: {e}", ifo_path.display()))?;
    let pgc = dvd_reader::parse_vts_pgc(&ifo, title.title_set, pgc_number)?;
    let palette = if subtitle.is_some() { Some(subpicture::program_palette(&ifo, pgc_number)?) } else { None };
    let selected_audio = if let Some(number) = audio {
        if pgc.audio_tracks.is_empty() { Some(0x80 + number) }
        else { Some(pgc.audio_tracks.iter().find(|track| track.index == usize::from(number) && track.codec == "ac3")
            .ok_or("Selected DVD AC-3 track is unavailable")?.stream_id) }
    } else { None };
    if let Some(parent) = output.parent().filter(|parent| !parent.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let scratch = crate::unified_pipeline::Intermediate::new(output)?;
    let movie = scratch.path("mpg");
    let options = dvd_reader::ExtractOptions {
        start_chapter: chapter.map(|n| n as usize + 1),
        end_chapter: chapter.map(|n| n as usize + 1),
        angle_cells: Some(angle_path),
        keep_all_audio: audio.is_none(),
        selected_audio_substream: selected_audio,
        selected_subpicture_substream: subtitle.map(|n| 0x20 + n),
        ..Default::default()
    };
    dvd_reader::extract_vts_title(root, title.title_set, &pgc, &movie, &options, |_, _| Ok(()))?;
    let mut clip = crate::footage::read(&movie)?;
    for soundtrack in &mut clip.audio {
        let stream_id = soundtrack.name.strip_prefix("Sound ")
            .and_then(|number| number.parse::<u8>().ok())
            .and_then(|number| (1..=8).contains(&number).then_some(0x80 + number - 1));
        let Some(track) = stream_id.and_then(|id| pgc.audio_tracks.iter().find(|track| track.stream_id == id)) else { continue; };
        let (language, label) = match track.language.as_str() {
            "en" => (*b"eng", "English"), "es" => (*b"spa", "Spanish"),
            "fr" => (*b"fra", "French"), "de" => (*b"deu", "German"),
            "it" => (*b"ita", "Italian"), "ja" => (*b"jpn", "Japanese"),
            "pt" => (*b"por", "Portuguese"), "zh" => (*b"zho", "Chinese"),
            _ => (*b"und", "Audio"),
        };
        soundtrack.language = language;
        soundtrack.name = format!("{label} track");
    }
    if audio.is_none() {
        clip.audio.sort_by_key(|track| track.language != *b"eng");
    }
    let mut cue_count = 0;
    if let (Some(stream), Some(palette)) = (subtitle, palette) {
        let bytes = fs::read(&movie).map_err(|e| e.to_string())?;
        let origin = subpicture::first_video_pts(&bytes).ok_or("DVD video has no presentation clock")?;
        let cues = subpicture::extract_subpictures(&bytes, 0x20 + stream, &palette, origin)?;
        cue_count = cues.len();
        subpicture::composite_subpictures(&mut clip, &cues)?;
    }
    crate::footage::write(output, &clip, 8_000)?;
    Ok(json!({"output": output, "subtitle_cues": cue_count, "subtitle": subtitle}))
}

fn png_crc(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &byte in bytes {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xEDB8_8320u32 & (0u32.wrapping_sub(crc & 1)));
        }
    }
    !crc
}

fn png_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) -> R<()> {
    let len = u32::try_from(data.len()).map_err(|_| "PNG chunk exceeds format length")?;
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let start = out.len() - data.len() - 4;
    out.extend_from_slice(&png_crc(&out[start..]).to_be_bytes());
    Ok(())
}

fn encode_rgba_png(width: u32, height: u32, pixels: &[u8]) -> R<Vec<u8>> {
    if width == 0 || height == 0 {
        return Err("subpicture image has zero size".into());
    }
    let stride = usize::try_from(width).map_err(|_| "image width overflow")?
        .checked_mul(4).ok_or("image stride overflow")?;
    let expected = stride.checked_mul(usize::try_from(height).map_err(|_| "image height overflow")?)
        .ok_or("image size overflow")?;
    if pixels.len() != expected { return Err("RGBA image size mismatch".into()); }
    let mut raw = Vec::with_capacity(expected.checked_add(height as usize).ok_or("PNG data size overflow")?);
    for row in pixels.chunks_exact(stride) {
        raw.push(0); // PNG filter: None.
        raw.extend_from_slice(row);
    }
    // Zlib with stored DEFLATE blocks keeps the encoder self-contained and lossless.
    let mut zlib = Vec::with_capacity(raw.len().checked_add(raw.len() / 65_535 * 5 + 16).ok_or("PNG compressed size overflow")?);
    zlib.extend_from_slice(&[0x78, 0x01]);
    let mut offset = 0;
    while offset < raw.len() {
        let count = (raw.len() - offset).min(65_535);
        zlib.push(if offset + count == raw.len() { 1 } else { 0 });
        let len = count as u16;
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&(!len).to_le_bytes());
        zlib.extend_from_slice(&raw[offset..offset + count]);
        offset += count;
    }
    let (mut a, mut b) = (1u32, 0u32);
    for &byte in &raw {
        a = (a + u32::from(byte)) % 65_521;
        b = (b + a) % 65_521;
    }
    zlib.extend_from_slice(&((b << 16) | a).to_be_bytes());
    let mut png = Vec::new();
    png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let mut header = [0u8; 13];
    header[..4].copy_from_slice(&width.to_be_bytes());
    header[4..8].copy_from_slice(&height.to_be_bytes());
    header[8] = 8; // Eight bits per channel.
    header[9] = 6; // RGBA.
    png_chunk(&mut png, b"IHDR", &header)?;
    png_chunk(&mut png, b"IDAT", &zlib)?;
    png_chunk(&mut png, b"IEND", &[])?;
    Ok(png)
}


