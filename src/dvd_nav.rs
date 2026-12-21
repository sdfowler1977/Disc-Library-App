//! Pure-Rust DVD navigation: a VM plus menu, chapter, angle and stream state
//! machine that replaces the legacy external menu players. The navigator reads
//! the disc's VIDEO_TS structure in process (no external runtime), executes
//! the DVD VM commands carried by menus and program chains, and tracks menu
//! highlight and selection, multi-angle cell switching, chapter jumps, audio
//! and subtitle stream switching, and resume state in safe Rust.

use std::{collections::BTreeMap, fs, io::Write, path::Path};

use serde_json::json;

use crate::{disc::R, disc_optical::ifo, dvd_reader};
pub use disc_library::title_set::{
    cell_role, parse_spu, AngleBlock, CellRole, Chapter as TitleChapter, Clut, SpuSubPicture,
    VtsIfo,
};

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

/// One title's navigation model: cells, chapters, angles, seamless-branching
/// chapter map, color lookup table, and streams.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NavTitle {
    pub title: u8,
    pub title_set: u8,
    pub cells: Vec<NavCell>,
    /// 0-based index of the first cell of each chapter; empty means one cell
    /// per chapter.
    pub chapter_cells: Vec<usize>,
    pub angles: Vec<NavAngle>,
    /// Explicit interleaved multi-angle cell blocks parsed from VTS_PGC.
    pub angle_blocks: Vec<AngleBlock>,
    /// Seamless-branching cell indices parsed from VTS_PGC.
    pub branch_cells: Vec<usize>,
    /// Seamless-branching chapter map parsed from VTS_PGC (program map + frame spans).
    pub chapter_map: Vec<TitleChapter>,
    /// Sixteen-entry YCbCr color lookup table for subpicture/menu rendering.
    pub clut: Option<Clut>,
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

    /// Interleaved multi-angle blocks for the current title.
    pub fn angle_blocks(&self) -> &[AngleBlock] {
        self.current_title()
            .map(|title| title.angle_blocks.as_slice())
            .unwrap_or(&[])
    }

    /// Seamless-branching cell indices for the current title.
    pub fn branch_cells(&self) -> &[usize] {
        self.current_title()
            .map(|title| title.branch_cells.as_slice())
            .unwrap_or(&[])
    }

    /// Seamless-branching chapter map for the current title.
    pub fn chapter_map(&self) -> &[TitleChapter] {
        self.current_title()
            .map(|title| title.chapter_map.as_slice())
            .unwrap_or(&[])
    }

    /// Sixteen-entry YCbCr color lookup table for the current title, if present.
    pub fn title_clut(&self) -> Option<&Clut> {
        self.current_title()?.clut.as_ref()
    }

    /// Decodes a raw DVD subpicture unit (SPU) packet (highlight, alpha,
    /// colormap, and two-field RLE bitmap) through the unified decoder.
    pub fn decode_spu(&self, packet: &[u8]) -> R<Vec<SpuSubPicture>> {
        parse_spu(packet)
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
        let current_chapter_end = self
            .current_title()
            .and_then(|t| t.chapter_end(self.chapter()));
        json!({
            "titles": self.disc.titles.iter().map(|title| json!({
                "title": title.title,
                "title_set": title.title_set,
                "chapters": title.chapter_count(),
                "angles": title.angles.len().max(1),
                "angle_blocks": title.angle_blocks.iter().map(|b| json!({
                    "start_cell": b.start_cell,
                    "cells": b.cells,
                })).collect::<Vec<_>>(),
                "branch_cells": title.branch_cells,
                "chapter_map": title.chapter_map.iter().map(|ch| json!({
                    "number": ch.number,
                    "start_cell": ch.start_cell,
                    "start_sector": ch.start_sector,
                    "start_frame": ch.start_frame,
                    "frame_count": ch.frame_count,
                })).collect::<Vec<_>>(),
                "has_clut": title.clut.is_some(),
                "cells": title.cells.len(),
                "audio_tracks": title.audio_streams.len(),
                "subtitle_tracks": title.subtitle_streams.len(),
                "subtitle_streams": title.subtitle_streams.iter().map(|s| json!({
                    "number": s.number,
                    "language": s.language,
                })).collect::<Vec<_>>(),
            })).collect::<Vec<_>>(),
            "menus": self.disc.menus.iter().map(|menu| json!({
                "title": menu.title,
                "number": menu.number,
                "buttons": menu.buttons.len(),
            })).collect::<Vec<_>>(),
            "programs": self.disc.programs.len(),
            "menu_open": self.menu.is_some(),
            "highlighted_button": self.highlighted_button(),
            "angle_blocks": self.angle_blocks().iter().map(|b| json!({
                "start_cell": b.start_cell,
                "cells": b.cells,
            })).collect::<Vec<_>>(),
            "branch_cells": self.branch_cells(),
            "chapter_map": self.chapter_map().iter().map(|ch| json!({
                "number": ch.number,
                "start_cell": ch.start_cell,
                "start_sector": ch.start_sector,
                "start_frame": ch.start_frame,
                "frame_count": ch.frame_count,
            })).collect::<Vec<_>>(),
            "has_clut": self.title_clut().is_some(),
            "chapter_end_cell": current_chapter_end,
            "position": self.position().map(|position| json!({
                "title": position.title,
                "chapter": position.chapter,
                "cell": position.cell,
                "elapsed_ms": position.elapsed_ms,
                "angle": position.angle,
            })),
            "audio": self.audio,
            "selected_audio": self.selected_audio().map(|s| json!({
                "number": s.number,
                "language": s.language,
                "channels": s.channels,
            })),
            "subtitle": self.subtitle,
            "selected_subtitle": self.selected_subtitle().map(|s| json!({
                "number": s.number,
                "language": s.language,
            })),
            "resume": self.resume_state().map(|r| json!({
                "title": r.title,
                "chapter": r.chapter,
                "elapsed_ms": r.elapsed_ms,
                "angle": r.angle,
                "audio": r.audio,
                "subtitle": r.subtitle,
            })),
            "gprm": (0..GPRM_COUNT)
                .map(|idx| self.gprm(idx).unwrap_or(0))
                .collect::<Vec<_>>(),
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
        // Parse full VTS_PGC structure (angle blocks, seamless-branching cells,
        // chapter maps, CLUT, and subtitle stream table) through unified title_set.
        let parsed = VtsIfo::parse(&vts_bytes).ok();
        let chain = parsed.as_ref().and_then(|v| v.pgcs().get(pgc_number - 1));
        let angle_blocks = chain.map(|c| c.angle_blocks()).unwrap_or_default();
        let branch_cells = chain.map(|c| c.branch_cells()).unwrap_or_default();
        let chapter_map = chain
            .and_then(|c| c.chapters().ok())
            .unwrap_or_default();
        let chapter_cells = if !pgc.program_cells.is_empty() {
            pgc.program_cells
                .iter()
                .map(|&cell| cell.saturating_sub(1))
                .collect::<Vec<_>>()
        } else if !chapter_map.is_empty() {
            chapter_map.iter().map(|ch| ch.start_cell).collect()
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
        let angles = match chain {
            Some(chain) if chain.cell_count() == cells.len() && !angle_blocks.is_empty() => {
                let count = angle_blocks.iter().map(|b| b.cells.len()).max().unwrap();
                (1..=count)
                    .map(|n| {
                        Ok(NavAngle {
                            angle: u8::try_from(n).map_err(|_| "Invalid angle count")?,
                            cells: chain.cells_for_angle(n)?,
                        })
                    })
                    .collect::<R<Vec<_>>>()?
            }
            _ => detect_angles(&cells, entry.angles),
        };
        let clut = subpicture::program_palette(&vts_bytes, pgc_number).ok();
        let subtitle_streams = vts_subtitle_streams(&vts_bytes);
        let commands = pgc_command_table(&vts_bytes, pgc_number)?;
        titles.push(NavTitle {
            title: entry.title_number as u8,
            title_set: entry.vts_number,
            cells,
            chapter_cells,
            angles,
            angle_blocks,
            branch_cells,
            chapter_map,
            clut,
            audio_streams,
            subtitle_streams,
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

/// Reads the VTS_SUBP_NUM + VTS_SUBP_ATTR table (offset 0x254) from a VTS IFO.
fn vts_subtitle_streams(ifo: &[u8]) -> Vec<NavStream> {
    if ifo.len() < 0x256 {
        return Vec::new();
    }
    let count = usize::from(u16::from_be_bytes([ifo[0x254], ifo[0x255]])).min(32);
    let mut streams = Vec::with_capacity(count);
    for index in 0..count {
        let base = 0x256 + index * 6;
        if base + 6 > ifo.len() {
            break;
        }
        let code = &ifo[base + 2..base + 4];
        let language = if code.iter().all(|b| b.is_ascii_alphabetic()) {
            String::from_utf8_lossy(code).to_ascii_lowercase()
        } else {
            "und".to_string()
        };
        streams.push(NavStream {
            number: index as u8,
            language,
            channels: 0,
        });
    }
    streams
}

/// Validates a raw 24-byte-per-cell DVD cell playback table and returns the
/// 1-based cell indices along angle 1's feature path. Multi-angle blocks use
/// `title_set::cell_role` so playback verification shares one classifier with
/// the unified DVD navigator.
pub fn feature_angle_path(a: &[u8], table: usize, count: usize, angles: usize) -> R<Vec<usize>> {
    if !(1..=9).contains(&angles) {
        return Err("Invalid DVD angle count".into());
    }
    let slice = |offset: usize, len: usize| -> R<&[u8]> {
        let end = offset.checked_add(len).ok_or("IFO cell offset overflow")?;
        a.get(offset..end)
            .ok_or_else(|| "Truncated IFO cell table".into())
    };
    let mut path = Vec::new();
    let mut i = 0;
    while i < count {
        let pos = table
            .checked_add(24 * i)
            .ok_or("IFO cell offset overflow")?;
        path.push(i + 1);
        let condition = slice(pos, 1)?[0];
        match cell_role(condition) {
            CellRole::Normal => i += 1,
            CellRole::AngleFirst if angles > 1 && i + angles <= count => {
                let first_duration = slice(pos + 4, 4)?;
                for offset in 0..angles {
                    let cell = pos + 24 * offset;
                    let expected = if offset == 0 {
                        CellRole::AngleFirst
                    } else if offset + 1 == angles {
                        CellRole::AngleLast
                    } else {
                        CellRole::AngleMiddle
                    };
                    let role = cell_role(slice(cell, 1)?[0]);
                    let duration = slice(cell + 4, 4)?;
                    let cmd = slice(cell + 3, 1)?[0];
                    if role != expected || duration != first_duration || cmd != 0 {
                        return Err("Inconsistent DVD angle block".into());
                    }
                }
                i += angles;
            }
            _ => return Err("Unsupported DVD branch".into()),
        }
    }
    if angles > 1 && path.len() == count {
        return Err("Missing DVD angle block".into());
    }
    Ok(path)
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn cell(duration_ms: u64) -> NavCell {
        NavCell {
            vob_id: 1,
            cell_id: 1,
            first_sector: 0,
            last_sector: 0,
            duration_ms,
        }
    }

    fn stream(number: u8, language: &str) -> NavStream {
        NavStream {
            number,
            language: language.to_string(),
            channels: 2,
        }
    }

    fn cmd(opcode: u8, a: u8, b: u8) -> VmCommand {
        VmCommand {
            opcode,
            operands: [a, b, 0, 0, 0, 0, 0],
        }
    }

    fn title_with(
        cells: Vec<NavCell>,
        chapters: Vec<usize>,
        angles: u8,
        audio: Vec<NavStream>,
        subtitles: Vec<NavStream>,
    ) -> NavTitle {
        let angles = detect_angles(&cells, angles);
        NavTitle {
            title: 1,
            title_set: 1,
            cells,
            chapter_cells: chapters,
            angles,
            angle_blocks: Vec::new(),
            branch_cells: Vec::new(),
            chapter_map: Vec::new(),
            clut: None,
            audio_streams: audio,
            subtitle_streams: subtitles,
        }
    }

    /// A two-angle, two-chapter disc used across the state tests: each angle
    /// covers cells 0 and 2 (angle one) or 1 and 3 (angle two), and the two
    /// chapters split the cell list at index two.
    fn two_angle_navigator() -> Navigator {
        let cells = vec![cell(5_000), cell(5_000), cell(7_000), cell(7_000)];
        let title = title_with(
            cells,
            vec![0, 2],
            2,
            vec![stream(0, "en"), stream(1, "fr")],
            vec![],
        );
        Navigator::new(DiscNavigation {
            titles: vec![title],
            menus: vec![],
            programs: vec![],
        })
    }

    #[test]
    fn vm_commands_round_trip_through_bytes() {
        let raw = [OP_SET_GPRM, 3, 9, 0, 0, 0, 0, 0];
        let command = VmCommand::from_bytes(&raw);
        assert_eq!(command.opcode, OP_SET_GPRM);
        assert_eq!(command.operands[0], 3);
        assert_eq!(command.operands[1], 9);
        assert_eq!(command.to_bytes(), raw);
    }

    #[test]
    fn detects_a_single_angle_title() {
        let cells = vec![cell(1_000), cell(2_000)];
        let angles = detect_angles(&cells, 1);
        assert_eq!(angles.len(), 1);
        assert_eq!(angles[0].angle, 1);
        assert_eq!(angles[0].cells, vec![0, 1]);
        // A declared count of zero still yields one angle.
        assert_eq!(detect_angles(&cells, 0)[0].cells, vec![0, 1]);
    }

    #[test]
    fn detects_angle_blocks_from_equal_spans() {
        // Two slots of a two-angle title: each slot's cells share one span
        // even though the angles live in different video objects.
        let mut a = cell(5_000);
        a.vob_id = 1;
        a.first_sector = 100;
        let mut b = cell(5_000);
        b.vob_id = 2;
        b.first_sector = 900;
        let mut c = cell(7_000);
        c.vob_id = 1;
        c.first_sector = 300;
        let mut d = cell(7_000);
        d.vob_id = 2;
        d.first_sector = 1_100;
        let angles = detect_angles(&[a, b, c, d], 2);
        assert_eq!(angles.len(), 2);
        assert_eq!(angles[0].cells, vec![0, 2]);
        assert_eq!(angles[1].cells, vec![1, 3]);
    }

    #[test]
    fn splits_a_merged_run_by_the_declared_angle_count() {
        // Every slot shares one duration: the single run splits into blocks.
        let cells = vec![cell(5_000); 4];
        let angles = detect_angles(&cells, 2);
        assert_eq!(angles[0].cells, vec![0, 2]);
        assert_eq!(angles[1].cells, vec![1, 3]);
        let angles = detect_angles(&cells, 4);
        assert_eq!(angles[0].cells, vec![0]);
        assert_eq!(angles[3].cells, vec![3]);
    }

    #[test]
    fn falls_back_to_the_full_cell_list_without_blocks() {
        let cells = vec![cell(1_000), cell(2_000), cell(3_000)];
        let angles = detect_angles(&cells, 3);
        assert_eq!(angles.len(), 3);
        for angle in &angles {
            assert_eq!(angle.cells, vec![0, 1, 2]);
        }
    }

    #[test]
    fn trailing_cells_outside_a_block_follow_every_angle() {
        // Three same-duration cells with two angles: one block plus a trailer.
        let cells = vec![cell(5_000); 3];
        let angles = detect_angles(&cells, 2);
        assert_eq!(angles[0].cells, vec![0, 2]);
        assert_eq!(angles[1].cells, vec![1, 2]);
    }

    #[test]
    fn detects_angles_of_an_empty_title() {
        let angles = detect_angles(&[], 2);
        assert_eq!(angles.len(), 1);
        assert!(angles[0].cells.is_empty());
    }

    #[test]
    fn chapter_helpers_use_the_program_map() {
        let title = title_with(vec![cell(1_000); 4], vec![0, 2], 1, vec![], vec![]);
        assert_eq!(title.chapter_count(), 2);
        assert_eq!(title.chapter_start(0), Some(0));
        assert_eq!(title.chapter_start(1), Some(2));
        assert_eq!(title.chapter_start(2), None);
        assert_eq!(title.chapter_end(0), Some(2));
        assert_eq!(title.chapter_end(1), Some(4));
    }

    #[test]
    fn chapter_helpers_fall_back_to_one_cell_per_chapter() {
        let title = title_with(vec![cell(1_000); 3], vec![], 1, vec![], vec![]);
        assert_eq!(title.chapter_count(), 3);
        assert_eq!(title.chapter_start(2), Some(2));
        assert_eq!(title.chapter_end(1), Some(2));
        assert_eq!(title.chapter_start(3), None);
    }

    #[test]
    fn position_tracks_the_loaded_title() {
        let mut nav = two_angle_navigator();
        assert!(nav.position().is_none());
        assert!(nav.current_title().is_none());
        nav.start_title(1).unwrap();
        let position = nav.position().unwrap();
        assert_eq!(position.title, 1);
        assert_eq!(position.chapter, 0);
        assert_eq!(position.cell, 0);
        assert_eq!(position.elapsed_ms, 0);
        assert_eq!(position.angle, 1);
        assert_eq!(nav.chapter(), 0);
    }

    #[test]
    fn starting_an_unknown_title_is_an_error() {
        let mut nav = two_angle_navigator();
        nav.start_title(9).unwrap_err();
        nav.select_title(1).unwrap();
        assert_eq!(nav.position().unwrap().title, 1);
    }

    #[test]
    fn navigation_without_a_title_is_total() {
        let mut nav = two_angle_navigator();
        assert_eq!(nav.chapter(), 0);
        assert_eq!(nav.angle_count(), 0);
        assert_eq!(nav.audio_count(), 0);
        assert_eq!(nav.subtitle_count(), 0);
        assert_eq!(nav.button_count(), 0);
        nav.advance(1_000);
        nav.jump_to_chapter(0).unwrap_err();
        nav.next_chapter().unwrap_err();
        nav.previous_chapter().unwrap_err();
        nav.select_angle(1).unwrap_err();
        nav.next_angle().unwrap();
        nav.previous_angle().unwrap();
        nav.select_audio(0).unwrap_err();
        nav.select_subtitle(0).unwrap_err();
        nav.next_audio();
        nav.previous_audio();
        nav.next_subtitle();
        nav.previous_subtitle();
        assert!(nav.position().is_none());
        assert!(nav.resume_state().is_none());
        let mut empty = Navigator::new(DiscNavigation::default());
        empty
            .restore_resume(ResumeState {
                title: 0,
                chapter: 0,
                elapsed_ms: 0,
                angle: 0,
                audio: 0,
                subtitle: None,
            })
            .unwrap_err();
    }

    #[test]
    fn menus_open_close_and_highlight() {
        let menu = NavMenu {
            title: 0,
            number: 1,
            buttons: vec![
                NavButton {
                    commands: vec![cmd(OP_JUMP_TITLE, 1, 0)],
                },
                NavButton {
                    commands: vec![cmd(OP_JUMP_TITLE, 1, 0)],
                },
            ],
        };
        let mut nav = Navigator::new(DiscNavigation {
            titles: vec![title_with(vec![cell(1_000)], vec![], 1, vec![], vec![])],
            menus: vec![menu],
            programs: vec![],
        });
        assert_eq!(nav.button_count(), 0);
        assert!(nav.highlighted_button().is_none());
        nav.open_menu(0, 1).unwrap();
        assert_eq!(nav.button_count(), 2);
        // Forward from no highlight lands on the first button.
        nav.move_highlight(1);
        assert_eq!(nav.highlighted_button(), Some(0));
        // Wrapping both ways.
        nav.move_highlight(-1);
        assert_eq!(nav.highlighted_button(), Some(1));
        nav.move_highlight(-1);
        assert_eq!(nav.highlighted_button(), Some(0));
        nav.move_highlight(5);
        assert_eq!(nav.highlighted_button(), Some(1));
        nav.highlight_button(0).unwrap();
        assert_eq!(nav.highlighted_button(), Some(0));
        nav.highlight_button(2).unwrap_err();
        nav.open_menu(9, 9).unwrap_err();
        nav.close_menu();
        assert!(nav.open_menu_ref().is_none());
        assert_eq!(nav.button_count(), 0);
        assert!(nav.highlighted_button().is_none());
    }

    #[test]
    fn activating_a_button_starts_the_jumped_title() {
        // A video manager menu whose single button jumps to title one,
        // chapter two.
        let menu = NavMenu {
            title: 0,
            number: 1,
            buttons: vec![NavButton {
                commands: vec![cmd(OP_JUMP_TITLE_PTT, 1, 2)],
            }],
        };
        let mut nav = Navigator::new(DiscNavigation {
            titles: vec![title_with(
                vec![cell(1_000); 4],
                vec![0, 2],
                1,
                vec![],
                vec![],
            )],
            menus: vec![menu],
            programs: vec![],
        });
        nav.open_menu(0, 1).unwrap();
        nav.highlight_button(0).unwrap();
        nav.activate_highlighted().unwrap();
        // The jump loaded title one at chapter two and closed the menu.
        let position = nav.position().unwrap();
        assert_eq!(position.title, 1);
        assert_eq!(position.chapter, 1);
        assert_eq!(position.cell, 2);
        assert!(nav.open_menu_ref().is_none());
        // Activating with nothing highlighted is an error.
        nav.open_menu(0, 1).unwrap();
        nav.activate_highlighted().unwrap_err();
    }

    #[test]
    fn a_call_returns_to_the_command_after_it() {
        let mut nav = two_angle_navigator();
        nav.disc.programs.push(NavProgram {
            title: 1,
            commands: vec![cmd(OP_SET_GPRM, 4, 7)],
        });
        let button = vec![cmd(OP_CALL_SS, 0, 0), cmd(OP_SET_GPRM, 5, 1)];
        nav.execute(&button).unwrap();
        // The called program ran and execution returned to the caller.
        assert_eq!(nav.gprm(4).unwrap(), 7);
        assert_eq!(nav.gprm(5).unwrap(), 1);
    }

    #[test]
    fn a_call_sl_behaves_like_call_ss() {
        let mut nav = two_angle_navigator();
        nav.disc.programs.push(NavProgram {
            title: 1,
            commands: vec![cmd(OP_SET_GPRM, 4, 8)],
        });
        let button = vec![cmd(OP_CALL_SL, 0, 0), cmd(OP_SET_GPRM, 5, 2)];
        nav.execute(&button).unwrap();
        assert_eq!(nav.gprm(4).unwrap(), 8);
        assert_eq!(nav.gprm(5).unwrap(), 2);
    }

    #[test]
    fn a_tail_call_replaces_the_table_without_returning() {
        let mut nav = two_angle_navigator();
        nav.disc.programs.push(NavProgram {
            title: 1,
            commands: vec![cmd(OP_SET_GPRM, 4, 7)],
        });
        let button = vec![cmd(OP_LINK_SS, 0, 0), cmd(OP_SET_GPRM, 5, 1)];
        nav.execute(&button).unwrap();
        assert_eq!(nav.gprm(4).unwrap(), 7);
        // The tail call replaced the table: the trailing command never ran.
        assert_eq!(nav.gprm(5).unwrap(), 0);
    }

    #[test]
    fn a_jump_discards_pending_calls() {
        let mut nav = two_angle_navigator();
        let mut second = title_with(vec![cell(1_000); 2], vec![], 1, vec![], vec![]);
        second.title = 2;
        nav.disc.titles.push(second);
        nav.disc.programs.push(NavProgram {
            title: 1,
            commands: vec![cmd(OP_JUMP_TITLE, 2, 0)],
        });
        let button = vec![cmd(OP_CALL_SS, 0, 0), cmd(OP_SET_GPRM, 5, 1)];
        nav.execute(&button).unwrap();
        // The jump inside the called program took over and the pending call
        // frame was discarded: the trailing command never ran.
        assert_eq!(nav.position().unwrap().title, 2);
        assert_eq!(nav.gprm(5).unwrap(), 0);
    }

    #[test]
    fn a_link_cn_jumps_within_the_active_path() {
        let mut nav = two_angle_navigator();
        nav.start_title(1).unwrap();
        nav.execute(&[cmd(OP_LINK_CN, 3, 0)]).unwrap();
        // Cell 3 (1-based) is on the full cell list; the active angle's path
        // holds cells 0 and 2, so the jump snaps to cell 2.
        assert_eq!(nav.position().unwrap().cell, 2);
        nav.execute(&[cmd(OP_LINK_CN, 1, 0)]).unwrap();
        assert_eq!(nav.position().unwrap().cell, 0);
    }

    #[test]
    fn unknown_opcodes_are_nops() {
        let mut nav = two_angle_navigator();
        nav.execute(&[cmd(0x7F, 1, 2), cmd(OP_SET_GPRM, 2, 5)]).unwrap();
        assert_eq!(nav.gprm(2).unwrap(), 5);
    }

    #[test]
    fn the_step_budget_stops_runaway_loops() {
        // A program that calls itself never ends.
        let mut nav = two_angle_navigator();
        nav.disc.programs.push(NavProgram {
            title: 1,
            commands: vec![cmd(OP_CALL_SS, 0, 0)],
        });
        let error = nav.execute(&[cmd(OP_CALL_SS, 0, 0)]).unwrap_err();
        assert!(error.contains("step budget"), "{error}");
    }

    #[test]
    fn invalid_operands_are_errors() {
        let mut nav = two_angle_navigator();
        nav.disc.programs.push(NavProgram {
            title: 1,
            commands: vec![cmd(OP_SET_GPRM, 0, 0)],
        });
        nav.execute(&[cmd(OP_CALL_SS, 9, 0)]).unwrap_err();
        nav.execute(&[cmd(OP_JUMP_TITLE, 9, 0)]).unwrap_err();
        nav.execute(&[cmd(OP_JUMP_MENU, 9, 9)]).unwrap_err();
        nav.execute(&[cmd(OP_SET_GPRM, 16, 0)]).unwrap_err();
        nav.execute(&[cmd(OP_SET_GPRM, 15, 3)]).unwrap();
        assert_eq!(nav.gprm(15).unwrap(), 3);
    }

    #[test]
    fn gprm_registers_are_bounded() {
        let nav = two_angle_navigator();
        assert_eq!(nav.gprm(0).unwrap(), 0);
        assert!(nav.gprm(GPRM_COUNT).is_err());
    }

    #[test]
    fn chapter_jumps_clamp_at_both_ends() {
        let mut nav = two_angle_navigator();
        nav.start_title(1).unwrap();
        nav.jump_to_chapter(1).unwrap();
        assert_eq!(nav.chapter(), 1);
        assert_eq!(nav.position().unwrap().cell, 2);
        // Past the last chapter clamps.
        nav.jump_to_chapter(9).unwrap();
        assert_eq!(nav.chapter(), 1);
        nav.next_chapter().unwrap();
        assert_eq!(nav.chapter(), 1);
        nav.previous_chapter().unwrap();
        assert_eq!(nav.chapter(), 0);
        assert_eq!(nav.position().unwrap().cell, 0);
        // Previous past the first chapter clamps.
        nav.previous_chapter().unwrap();
        assert_eq!(nav.chapter(), 0);
    }

    #[test]
    fn switching_angles_keeps_the_slot_index() {
        let mut nav = two_angle_navigator();
        nav.start_title(1).unwrap();
        assert_eq!(nav.angle_count(), 2);
        assert_eq!(nav.active_angle().unwrap().angle, 1);
        // Slot zero: cell zero becomes the same slot on the other path.
        nav.select_angle(2).unwrap();
        assert_eq!(nav.active_angle().unwrap().angle, 2);
        assert_eq!(nav.position().unwrap().cell, 1);
        // Advance to slot one, then switch back.
        nav.advance(5_000);
        nav.advance(1);
        assert_eq!(nav.position().unwrap().cell, 3);
        nav.select_angle(1).unwrap();
        assert_eq!(nav.position().unwrap().cell, 2);
        // Out of range errors.
        nav.select_angle(3).unwrap_err();
        nav.select_angle(0).unwrap_err();
    }

    #[test]
    fn angle_cycling_wraps_and_single_angles_are_stable() {
        let mut nav = two_angle_navigator();
        nav.start_title(1).unwrap();
        nav.next_angle().unwrap();
        assert_eq!(nav.active_angle().unwrap().angle, 2);
        nav.next_angle().unwrap();
        assert_eq!(nav.active_angle().unwrap().angle, 1);
        nav.previous_angle().unwrap();
        assert_eq!(nav.active_angle().unwrap().angle, 2);
        // A single-angle disc: cycling is a no-op and angle one is accepted.
        let mut single = Navigator::new(DiscNavigation {
            titles: vec![title_with(vec![cell(1_000); 2], vec![], 1, vec![], vec![])],
            menus: vec![],
            programs: vec![],
        });
        single.start_title(1).unwrap();
        assert_eq!(single.angle_count(), 1);
        single.next_angle().unwrap();
        assert_eq!(single.active_angle().unwrap().angle, 1);
        single.select_angle(1).unwrap();
        single.select_angle(2).unwrap_err();
    }

    #[test]
    fn audio_streams_switch_by_number_and_wrap() {
        let mut nav = two_angle_navigator();
        nav.start_title(1).unwrap();
        assert_eq!(nav.audio_count(), 2);
        assert_eq!(nav.selected_audio().unwrap().language, "en");
        nav.select_audio(1).unwrap();
        assert_eq!(nav.selected_audio().unwrap().language, "fr");
        nav.select_audio(9).unwrap_err();
        nav.next_audio();
        assert_eq!(nav.selected_audio().unwrap().language, "en");
        nav.previous_audio();
        assert_eq!(nav.selected_audio().unwrap().language, "fr");
        // A title without streams keeps its selection untouched.
        let mut bare = Navigator::new(DiscNavigation {
            titles: vec![title_with(vec![cell(1_000)], vec![], 1, vec![], vec![])],
            menus: vec![],
            programs: vec![],
        });
        bare.start_title(1).unwrap();
        assert_eq!(bare.audio_count(), 0);
        bare.next_audio();
        bare.previous_audio();
        assert!(bare.selected_audio().is_none());
    }

    #[test]
    fn subtitle_streams_switch_and_turn_off() {
        let mut nav = Navigator::new(DiscNavigation {
            titles: vec![title_with(
                vec![cell(1_000); 2],
                vec![],
                1,
                vec![],
                vec![stream(0, "en"), stream(1, "es")],
            )],
            menus: vec![],
            programs: vec![],
        });
        nav.start_title(1).unwrap();
        assert!(nav.selected_subtitle().is_none());
        nav.select_subtitle(1).unwrap();
        assert_eq!(nav.selected_subtitle().unwrap().language, "es");
        nav.select_subtitle(9).unwrap_err();
        nav.next_subtitle();
        // Wraps from stream one back to stream zero.
        assert_eq!(nav.selected_subtitle().unwrap().number, 0);
        nav.previous_subtitle();
        assert_eq!(nav.selected_subtitle().unwrap().number, 1);
        nav.subtitles_off();
        assert!(nav.selected_subtitle().is_none());
        // From off, stepping forward starts at the first stream.
        nav.next_subtitle();
        assert_eq!(nav.selected_subtitle().unwrap().number, 0);
    }

    #[test]
    fn subtitles_pass_through_an_empty_stream_table() {
        // The IFO reader exposes no subtitle streams, so the table stays
        // empty and any number is accepted.
        let mut nav = two_angle_navigator();
        nav.start_title(1).unwrap();
        assert_eq!(nav.subtitle_count(), 0);
        nav.select_subtitle(7).unwrap();
        assert_eq!(nav.subtitle, Some(7));
        nav.next_subtitle();
        assert_eq!(nav.subtitle, Some(7));
    }

    #[test]
    fn advance_walks_cells_and_clamps_at_the_title_end() {
        let mut nav = two_angle_navigator();
        nav.start_title(1).unwrap();
        // Within one cell.
        nav.advance(3_000);
        assert_eq!(nav.position().unwrap().cell, 0);
        assert_eq!(nav.chapter_elapsed(), 3_000);
        // Crossing the cell boundary moves along the angle's path.
        nav.advance(2_001);
        let position = nav.position().unwrap();
        assert_eq!(position.cell, 2);
        assert_eq!(position.chapter, 1);
        assert_eq!(position.elapsed_ms, 1);
        // Running past the end clamps on the last cell of the path.
        nav.advance(60_000);
        let position = nav.position().unwrap();
        assert_eq!(position.cell, 2);
        assert_eq!(position.elapsed_ms, 7_000);
        // Advancing again stays clamped.
        nav.advance(1_000);
        assert_eq!(nav.position().unwrap().elapsed_ms, 7_000);
    }

    #[test]
    fn resume_states_round_trip() {
        let mut nav = two_angle_navigator();
        nav.start_title(1).unwrap();
        nav.advance(1_500);
        let state = nav.resume_state().unwrap();
        assert_eq!(state.chapter, 0);
        assert_eq!(state.elapsed_ms, 1_500);
        nav.restore_resume(state).unwrap();
        assert_eq!(nav.resume_state().unwrap(), state);

        // Across a chapter boundary too.
        nav.advance(10_000);
        let state = nav.resume_state().unwrap();
        assert_eq!(state.chapter, 1);
        nav.restore_resume(state).unwrap();
        assert_eq!(nav.resume_state().unwrap(), state);

        // And at the title end.
        nav.advance(60_000);
        let state = nav.resume_state().unwrap();
        nav.restore_resume(state).unwrap();
        assert_eq!(nav.resume_state().unwrap(), state);
    }

    #[test]
    fn resume_restoration_clamps_out_of_range_states() {
        let mut nav = two_angle_navigator();
        nav.start_title(1).unwrap();
        // Unknown title index.
        nav.restore_resume(ResumeState {
            title: 7,
            chapter: 0,
            elapsed_ms: 0,
            angle: 0,
            audio: 0,
            subtitle: None,
        })
        .unwrap_err();
        // Chapter, angle, audio and offset clamp to the title's range.
        nav.restore_resume(ResumeState {
            title: 0,
            chapter: 9,
            elapsed_ms: 999_999,
            angle: 9,
            audio: 9,
            subtitle: None,
        })
        .unwrap();
        let position = nav.position().unwrap();
        assert_eq!(position.chapter, 1);
        assert_eq!(position.elapsed_ms, 7_000);
        assert_eq!(nav.angle, 1);
        assert_eq!(nav.audio, 1);
    }

    #[test]
    fn summary_describes_the_model_and_state() {
        let mut nav = two_angle_navigator();
        nav.start_title(1).unwrap();
        let summary = nav.summary();
        assert_eq!(summary["titles"][0]["title"], 1);
        assert_eq!(summary["titles"][0]["chapters"], 2);
        assert_eq!(summary["titles"][0]["angles"], 2);
        assert_eq!(summary["titles"][0]["cells"], 4);
        assert_eq!(summary["titles"][0]["audio_tracks"], 2);
        assert_eq!(summary["menus"].as_array().unwrap().len(), 0);
        assert_eq!(summary["programs"], 0);
        assert_eq!(summary["position"]["title"], 1);
        assert_eq!(summary["menu_open"], false);
    }

    #[test]
    fn opens_a_built_disc_end_to_end() {
        use crate::disc_optical::ifo::{
            AspectRatio, AudioCoding, AudioRole, AudioTrack, CellSpec, PgcSpec, VtsSpec,
            build_vmg_ifo, build_vts_ifo,
        };
        let dir =
            std::env::temp_dir().join(format!("disc-dvd-nav-{}-e2e", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let video_ts = dir.join("VIDEO_TS");
        fs::create_dir_all(&video_ts).unwrap();

        let cell = |vob: u16, first: u32, secs: u16| CellSpec {
            vob_id: vob,
            cell_id: 1,
            first_sector: first,
            last_sector: first + 19_999,
            duration_secs: secs,
        };
        // Slot-major two-angle layout: cells 0 and 1 share one span, cells 2
        // and 3 share another, so the two angles split by slot.
        let vts = VtsSpec {
            vts_number: 1,
            aspect: AspectRatio::Ratio16x9,
            angles: 2,
            audio_tracks: vec![
                AudioTrack {
                    index: 0,
                    coding: AudioCoding::Ac3,
                    channels: 2,
                    language: "en".to_string(),
                    role: AudioRole::Normal,
                },
                AudioTrack {
                    index: 1,
                    coding: AudioCoding::Ac3,
                    channels: 2,
                    language: "fr".to_string(),
                    role: AudioRole::Normal,
                },
            ],
            pgcs: vec![PgcSpec {
                chapters: 2,
                cells: vec![
                    cell(1, 100_000, 5),
                    cell(2, 200_000, 5),
                    cell(1, 150_000, 7),
                    cell(2, 250_000, 7),
                ],
                vm_commands: vec![[OP_SET_GPRM, 1, 42, 0, 0, 0, 0, 0]],
            }],
        };
        let menu = [OP_JUMP_TITLE_PTT, 1, 1, 0, 0, 0, 0, 0];
        fs::write(
            video_ts.join("VIDEO_TS.IFO"),
            build_vmg_ifo(std::slice::from_ref(&vts), &[menu]),
        )
        .unwrap();
        fs::write(video_ts.join("VTS_01_0.IFO"), build_vts_ifo(&vts)).unwrap();

        let mut nav = Navigator::open(&dir).unwrap();
        assert_eq!(nav.disc.titles.len(), 1);
        let title = &nav.disc.titles[0];
        assert_eq!(title.title, 1);
        assert_eq!(title.title_set, 1);
        assert_eq!(title.cells.len(), 4);
        // The declared chapter count spreads evenly over the cells.
        assert_eq!(title.chapter_count(), 2);
        // Slot-major angle blocks split the cells between the two angles.
        assert_eq!(title.angles.len(), 2);
        assert_eq!(title.angles[0].cells, vec![0, 2]);
        assert_eq!(title.angles[1].cells, vec![1, 3]);
        assert_eq!(title.audio_streams.len(), 2);
        assert_eq!(title.audio_streams[0].language, "en");
        assert_eq!(title.audio_streams[1].language, "fr");
        assert!(title.subtitle_streams.is_empty());
        // The video manager menu carries the built menu command.
        assert_eq!(nav.disc.menus.len(), 1);
        assert_eq!(nav.disc.menus[0].title, 0);
        assert_eq!(nav.disc.menus[0].buttons.len(), 1);
        assert_eq!(
            nav.disc.menus[0].buttons[0].commands,
            vec![VmCommand::from_bytes(&menu)]
        );
        // The title program carries the PGC command table.
        assert_eq!(nav.disc.programs.len(), 1);
        assert_eq!(
            nav.disc.programs[0].commands,
            vec![VmCommand::from_bytes(&[OP_SET_GPRM, 1, 42, 0, 0, 0, 0, 0])]
        );

        // The menu button starts the title.
        nav.open_menu(0, 1).unwrap();
        nav.highlight_button(0).unwrap();
        nav.activate_highlighted().unwrap();
        assert_eq!(nav.position().unwrap().title, 1);
        assert_eq!(nav.position().unwrap().cell, 0);

        // The program's command runs through the VM.
        let commands = nav.disc.programs[0].commands.clone();
        nav.execute(&commands).unwrap();
        assert_eq!(nav.gprm(1).unwrap(), 42);

        // Angle switching and resume behave as in the hand-built tests.
        nav.select_angle(2).unwrap();
        assert_eq!(nav.position().unwrap().cell, 1);
        nav.advance(5_000);
        let state = nav.resume_state().unwrap();
        nav.restore_resume(state).unwrap();
        assert_eq!(nav.resume_state().unwrap(), state);

        let summary = nav.summary();
        assert_eq!(summary["titles"][0]["chapters"], 2);
        assert_eq!(summary["menus"][0]["buttons"], 1);
        assert_eq!(summary["programs"], 1);

        // Keeping the fixture lets the CLI arm be exercised against it.
        if std::env::var_os("DVD_NAV_KEEP_FIXTURE").is_none() {
            let _ = fs::remove_dir_all(&dir);
        }
    }
}
pub mod subpicture;
mod menu_picture;

/// Render a disc menu and return its pixels for the UI alongside the PNG receipt.
pub fn menu_preview(input: &serde_json::Value) -> R<(serde_json::Value, usize, usize, Vec<u8>)> {
    menu_picture::menu_preview(input)
}

/// Decode the final displayed menu subpicture and write a transparent PNG.
pub fn subpicture_png(packet: &Path, palette: &Path, output: &Path) -> R<String> {
    let colors = Clut::from_bytes(&fs::read(palette).map_err(|e| e.to_string())?)?;
    let pictures = parse_spu(&fs::read(packet).map_err(|e| e.to_string())?)?;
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

fn ifo_inspect_operation(input: &serde_json::Value) -> R<serde_json::Value> {
    let source = input
        .get("source")
        .and_then(serde_json::Value::as_str)
        .ok_or("ifo_inspect requires source")?;
    let bytes = fs::read(source).map_err(|e| format!("Read {source}: {e}"))?;
    let vts = VtsIfo::parse(&bytes)?;
    let subtitle_streams = vts_subtitle_streams(&bytes);
    let requested_angle = input
        .get("angle")
        .and_then(serde_json::Value::as_u64)
        .map(|n| usize::try_from(n).map_err(|_| "invalid DVD angle".to_string()))
        .transpose()?;
    let requested_pgc = input
        .get("pgc")
        .and_then(serde_json::Value::as_u64)
        .map(|n| usize::try_from(n).map_err(|_| "invalid DVD pgc".to_string()))
        .transpose()?;
    if let Some(idx) = requested_pgc {
        let _ = vts.pgc(idx)?;
    }

    let mut pgcs = Vec::with_capacity(vts.pgc_count());
    for (pgc_index, pgc) in vts.pgcs().iter().enumerate() {
        let angle_blocks = pgc.angle_blocks();
        let branch_cells = pgc.branch_cells();
        let playback_path = pgc.playback_path().ok();
        let max_angles = angle_blocks
            .iter()
            .map(|b| b.cells.len())
            .max()
            .unwrap_or(1);
        let mut angles = Vec::with_capacity(max_angles);
        for angle in 1..=max_angles {
            if let Ok(cells) = pgc.cells_for_angle(angle) {
                angles.push(json!({"angle": angle, "cells": cells}));
            }
        }
        let selected_angle_cells = match requested_angle {
            Some(angle) if requested_pgc.is_none_or(|p| p == pgc_index) => {
                Some(pgc.cells_for_angle(angle)?)
            }
            _ => None,
        };
        let chapters = pgc.chapters().ok().map(|list| {
            list.into_iter()
                .map(|ch| {
                    json!({
                        "number": ch.number,
                        "start_cell": ch.start_cell,
                        "start_sector": ch.start_sector,
                        "start_frame": ch.start_frame,
                        "frame_count": ch.frame_count,
                    })
                })
                .collect::<Vec<_>>()
        });
        let has_clut = subpicture::program_palette(&bytes, pgc_index + 1).is_ok();
        let cells = pgc
            .cells()
            .iter()
            .map(|cell| {
                let role = match cell.role {
                    CellRole::Normal => "normal",
                    CellRole::AngleFirst => "angle_first",
                    CellRole::AngleMiddle => "angle_middle",
                    CellRole::AngleLast => "angle_last",
                    CellRole::Branch => "branch",
                };
                json!({
                    "index": cell.index,
                    "role": role,
                    "duration_frames": cell.duration_frames,
                    "frame_rate": cell.frame_rate,
                    "first_sector": cell.first_sector,
                    "last_sector": cell.last_sector,
                })
            })
            .collect::<Vec<_>>();
        pgcs.push(json!({
            "index": pgc_index,
            "program_count": pgc.program_count(),
            "cell_count": pgc.cell_count(),
            "program_map": pgc.program_map(),
            "angle_blocks": angle_blocks.iter().map(|b| json!({
                "start_cell": b.start_cell,
                "cells": b.cells,
            })).collect::<Vec<_>>(),
            "branch_cells": branch_cells,
            "angles": angles,
            "selected_angle_cells": selected_angle_cells,
            "playback_path": playback_path,
            "chapters": chapters,
            "has_clut": has_clut,
            "cells": cells,
        }));
    }

    Ok(json!({
        "source": source,
        "pgc_count": vts.pgc_count(),
        "subtitle_streams": subtitle_streams.iter().map(|s| json!({
            "number": s.number,
            "language": s.language,
        })).collect::<Vec<_>>(),
        "pgcs": pgcs,
    }))
}

fn decode_spu_operation(input: &serde_json::Value) -> R<serde_json::Value> {
    let packet_path = input
        .get("packet")
        .or_else(|| input.get("source"))
        .and_then(serde_json::Value::as_str)
        .ok_or("decode_spu requires packet")?;
    let packet_bytes = fs::read(packet_path).map_err(|e| format!("Read {packet_path}: {e}"))?;
    let pictures = parse_spu(&packet_bytes)?;
    let clut = if let Some(palette_path) = input.get("palette").and_then(serde_json::Value::as_str) {
        let bytes = fs::read(palette_path).map_err(|e| format!("Read {palette_path}: {e}"))?;
        Some(Clut::from_bytes(&bytes)?)
    } else if let Some(ifo_path) = input.get("ifo").and_then(serde_json::Value::as_str) {
        let bytes = fs::read(ifo_path).map_err(|e| format!("Read {ifo_path}: {e}"))?;
        let pgc = input
            .get("pgc")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(1) as usize;
        Some(subpicture::program_palette(&bytes, pgc)?)
    } else {
        None
    };

    let mut rendered = Vec::with_capacity(pictures.len());
    let mut last_rgba: Option<(u32, u32, Vec<u8>)> = None;
    for pic in &pictures {
        let mut entry = json!({
            "start_ms": pic.start_ms,
            "end_ms": pic.end_ms,
            "highlighted": pic.highlighted,
            "x": pic.x,
            "y": pic.y,
            "width": pic.width,
            "height": pic.height,
            "is_8bit": pic.is_8bit,
            "colormap": pic.colormap,
            "alpha": pic.alpha,
            "bitmap_bytes": pic.bitmap.len(),
        });
        if let Some(table) = clut.as_ref() {
            let rgba = pic.paint_rgba(table)?;
            let opaque_pixels = rgba.chunks_exact(4).filter(|px| px[3] > 0).count();
            entry["painted_rgba_bytes"] = json!(rgba.len());
            entry["opaque_pixels"] = json!(opaque_pixels);
            last_rgba = Some((pic.width, pic.height, rgba));
        }
        rendered.push(entry);
    }

    let mut written_output: Option<String> = None;
    if let Some(output_str) = input.get("output").and_then(serde_json::Value::as_str) {
        let (width, height, pixels) = last_rgba
            .ok_or("decode_spu with output requires palette or ifo and at least one frame")?;
        let png = encode_rgba_png(width, height, &pixels)?;
        let output = Path::new(output_str);
        if let Some(parent) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        fs::write(output, &png).map_err(|e| e.to_string())?;
        written_output = Some(output.to_string_lossy().into_owned());
    }

    Ok(json!({
        "packet": packet_path,
        "count": pictures.len(),
        "has_palette": clut.is_some(),
        "output": written_output,
        "subpictures": rendered,
    }))
}

/// Headless DVD navigation and menu-picture operation.
pub fn operation(input: &serde_json::Value) -> R<serde_json::Value> {
    let required = |key: &str| input.get(key).and_then(serde_json::Value::as_str)
        .ok_or_else(|| format!("dvd_nav requires {key}"));
    let action = input.get("action").and_then(serde_json::Value::as_str);
    if action == Some("subpicture_png") || (action.is_none() && input.get("packet").is_some()) {
        let path = subpicture_png(Path::new(required("packet")?), Path::new(required("palette")?), Path::new(required("output")?))?;
        return Ok(json!({"path": path}));
    }
    if action == Some("decode_spu") {
        return decode_spu_operation(input);
    }
    if action == Some("ifo_inspect") {
        return ifo_inspect_operation(input);
    }
    if action == Some("menu_picture") {
        return menu_picture::render(input);
    }
    if action == Some("play") {
        return play_operation(input);
    }
    let mut nav = Navigator::open(Path::new(required("source")?))?;
    if let Some(title) = input.get("title") {
        let number = title.as_u64().and_then(|n| u8::try_from(n).ok()).ok_or("invalid DVD title")?;
        nav.select_title(number)?;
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
    if let Some(action) = action {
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
            "close_menu" => nav.close_menu(),
            "move_highlight" => {
                if let (Some(t), Some(n)) = (
                    input.get("menu_title").and_then(serde_json::Value::as_u64).and_then(|v| u8::try_from(v).ok()),
                    input.get("menu_number").and_then(serde_json::Value::as_u64).and_then(|v| u8::try_from(v).ok()),
                ) {
                    nav.open_menu(t, n)?;
                }
                if let Some(button) = input.get("button").and_then(serde_json::Value::as_u64) {
                    nav.highlight_button(usize::try_from(button).map_err(|_| "invalid menu button")?)?;
                }
                let delta = input.get("delta").and_then(serde_json::Value::as_i64).unwrap_or(1) as isize;
                nav.move_highlight(delta);
            }
            "activate_highlighted" => {
                if let (Some(t), Some(n)) = (
                    input.get("menu_title").and_then(serde_json::Value::as_u64).and_then(|v| u8::try_from(v).ok()),
                    input.get("menu_number").and_then(serde_json::Value::as_u64).and_then(|v| u8::try_from(v).ok()),
                ) {
                    nav.open_menu(t, n)?;
                }
                if let Some(button) = input.get("button").and_then(serde_json::Value::as_u64) {
                    nav.highlight_button(usize::try_from(button).map_err(|_| "invalid menu button")?)?;
                }
                nav.activate_highlighted()?;
            }
            "restore_resume" => {
                let r = input.get("resume").and_then(serde_json::Value::as_object).ok_or("restore_resume requires resume object")?;
                let state = ResumeState {
                    title: r.get("title").and_then(serde_json::Value::as_u64).ok_or("resume requires title")? as usize,
                    chapter: r.get("chapter").and_then(serde_json::Value::as_u64).unwrap_or(0) as usize,
                    elapsed_ms: r.get("elapsed_ms").and_then(serde_json::Value::as_u64).unwrap_or(0),
                    angle: r.get("angle").and_then(serde_json::Value::as_u64).unwrap_or(0) as usize,
                    audio: r.get("audio").and_then(serde_json::Value::as_u64).unwrap_or(0) as usize,
                    subtitle: r.get("subtitle").and_then(serde_json::Value::as_u64).and_then(|v| u8::try_from(v).ok()),
                };
                nav.restore_resume(state)?;
            }
            "execute_vm" => {
                let raw_list = input.get("commands").and_then(serde_json::Value::as_array).ok_or("execute_vm requires commands array")?;
                let mut cmds = Vec::with_capacity(raw_list.len());
                for item in raw_list {
                    let bytes = item.as_array().ok_or("VM command must be an 8-byte array")?;
                    if bytes.len() != 8 {
                        return Err("VM command must contain exactly 8 bytes".into());
                    }
                    let mut raw = [0u8; 8];
                    for (slot, val) in raw.iter_mut().zip(bytes.iter()) {
                        *slot = val.as_u64().and_then(|n| u8::try_from(n).ok()).ok_or("VM command byte out of range")?;
                    }
                    let cmd = VmCommand::from_bytes(&raw);
                    let _ = cmd.to_bytes();
                    cmds.push(cmd);
                }
                nav.execute(&cmds)?;
            }
            "select_title" => {}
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

#[cfg(test)]
mod image_tests {
    use super::*;

    #[test]
    fn png_contains_rgba_pixels_and_valid_checksums() {
        let pixels = [12, 34, 56, 0, 200, 150, 100, 255];
        let png = encode_rgba_png(2, 1, &pixels).unwrap();
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        let mut at = 8;
        for kind in [b"IHDR", b"IDAT", b"IEND"] {
            let len = u32::from_be_bytes(png[at..at + 4].try_into().unwrap()) as usize;
            let end = at + 8 + len;
            assert_eq!(&png[at + 4..at + 8], kind);
            assert_eq!(png_crc(&png[at + 4..end]), u32::from_be_bytes(png[end..end + 4].try_into().unwrap()));
            if kind == b"IDAT" {
                assert_eq!(&png[at + 8..at + 10], &[0x78, 0x01]);
                assert_eq!(&png[at + 15..at + 24], &[0, 12, 34, 56, 0, 200, 150, 100, 255]);
            }
            at = end + 4;
        }
        assert_eq!(at, png.len());
    }

    #[test]
    fn rendered_subpicture_uses_palette_and_opacity() {
        let mut entries = [[0u8; 3]; 16];
        entries[14] = [255, 128, 128];
        let picture = SpuSubPicture {
            start_ms: 0, end_ms: 0, highlighted: true,
            x: 0, y: 0, width: 2, height: 1,
            bitmap: vec![1, 3], is_8bit: false,
            colormap: [2, 4, 1, 14], alpha: [3, 0, 0, 15],
        };
        assert_eq!(picture.paint_rgba(&Clut::new(entries)).unwrap(),
            [0, 0, 0, 0, 255, 255, 255, 255]);
    }
}

#[cfg(test)]
mod disc_playback_tests {
    use super::*;
    use crate::disc_optical::ifo::{build_vmg_ifo, build_vts_ifo, AspectRatio, CellSpec, PgcSpec, VtsSpec};
    use crate::media_pipeline::mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};

    fn sector(id: u8, payload: &[u8]) -> [u8; 2048] {
        let mut out = [0xff; 2048];
        out[..14].copy_from_slice(&[0, 0, 1, 0xba, 0x44, 0, 4, 0, 4, 1, 0x89, 0xc3, 0xf8, 0]);
        out[14..18].copy_from_slice(&[0, 0, 1, id]);
        let size = payload.len() + 8;
        out[18..20].copy_from_slice(&(size as u16).to_be_bytes());
        out[20..28].copy_from_slice(&[0x80, 0x80, 5, 0x21, 0, 1, 0, 1]);
        out[28..28 + payload.len()].copy_from_slice(payload);
        let at = 20 + size;
        out[at..at + 4].copy_from_slice(&[0, 0, 1, 0xbe]);
        out[at + 4..at + 6].copy_from_slice(&((2048 - at - 6) as u16).to_be_bytes());
        out
    }

    #[test]
    fn play_disc_with_subtitles_off_and_selected() {
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::current_dir().unwrap().join(format!("bloat/tmp/dvd-playback-{stamp}"));
        let video_ts = root.join("VIDEO_TS");
        fs::create_dir_all(&video_ts).unwrap();
        let video = generate_mpeg2_clip(&Mpeg2ClipSpec { width: 64, height: 48, frame_count: 2,
            aspect: VideoAspect::Ratio4x3, telecined: false, letterboxed: false, luma_level: 60 });
        let mut sectors = Vec::new();
        for chunk in video.chunks(1900) { sectors.extend_from_slice(&sector(0xe0, chunk)); }
        let mut spu = vec![0, 0, 0, 4, 0, 0, 0, 0, 1, 3, 0xe1, 0x42, 4, 0xf0, 3,
            5, 0, 0, 3, 0, 0, 1, 6, 0, 28, 0, 31, 0xff, 0x90, 0, 0x30, 0x90, 0, 0x30];
        let size = spu.len() as u16;
        spu[..2].copy_from_slice(&size.to_be_bytes());
        let mut private = vec![0x20];
        private.extend(spu);
        sectors.extend_from_slice(&sector(0xbd, &private));
        let sector_count = (sectors.len() / 2048) as u32;
        let spec = VtsSpec { vts_number: 1, aspect: AspectRatio::Ratio4x3, angles: 1,
            audio_tracks: vec![], pgcs: vec![PgcSpec { chapters: 1,
                cells: vec![CellSpec { vob_id: 1, cell_id: 1, first_sector: 0,
                    last_sector: sector_count - 1, duration_secs: 1 }], vm_commands: vec![] }] };
        fs::write(video_ts.join("VIDEO_TS.IFO"), build_vmg_ifo(std::slice::from_ref(&spec), &[])).unwrap();
        fs::write(video_ts.join("VTS_01_0.IFO"), build_vts_ifo(&spec)).unwrap();
        fs::write(video_ts.join("VTS_01_1.VOB"), sectors).unwrap();
        let plain = root.join("plain.mp4");
        let result = crate::engine_cli::operation("dvd_nav", &json!({"action": "play", "source": root, "output": plain, "title": 1}).to_string()).unwrap();
        assert_eq!(result["subtitle_cues"], 0);
        assert!(plain.is_file());
        let subtitled = root.join("subtitled.mp4");
        let result = crate::engine_cli::gui_operation("dvd_nav", &json!({"action": "play", "source": root, "output": subtitled, "title": 1, "subtitle": 0}).to_string()).unwrap();
        assert_eq!(result["subtitle_cues"], 1);
        assert!(subtitled.is_file());
        assert_ne!(fs::read(plain).unwrap(), fs::read(subtitled).unwrap());
    }
}
