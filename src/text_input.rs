//! Pure-Rust text-input session state machine and buffer-to-surface rectangle
//! conversion for compositor input methods (`zwp_text_input_v3`).
//!
//! Tracks the focused window and focused field identity, clears stale preedit
//! and pending commits on field transitions, emits the ordered protocol
//! operations (`disable`/`commit`/`enable`/`set_surrounding_text`/
//! `set_cursor_rectangle`/`commit`), and maps canvas buffer pixel rectangles
//! into surface-local coordinates.

use std::borrow::Cow;
use std::collections::VecDeque;

/// Maximum UTF-8 byte length permitted by `zwp_text_input_v3.set_surrounding_text`.
pub const MAX_SURROUNDING_TEXT_BYTES: usize = 4000;

/// UTF-8 surrounding text payload for `zwp_text_input_v3.set_surrounding_text`.
///
/// `cursor` and `anchor` are byte offsets into `text` guaranteed to lie on
/// valid UTF-8 character boundaries within `0..=text.len()`. When there is no
/// active selection, `anchor == cursor`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SurroundingText {
    pub text: String,
    pub cursor: i32,
    pub anchor: i32,
}

impl SurroundingText {
    pub fn empty() -> Self {
        Self::default()
    }

    /// Construct a protocol-valid surrounding text payload from UTF-8 text and
    /// byte `cursor`/`anchor` offsets.
    ///
    /// - Interior NUL bytes are replaced with ASCII spaces (preserving UTF-8
    ///   byte offsets 1-for-1).
    /// - Inputs longer than [`MAX_SURROUNDING_TEXT_BYTES`] (4000 bytes) are
    ///   windowed around the cursor/selection on valid UTF-8 character
    ///   boundaries with `cursor` and `anchor` rebased into the window.
    pub fn from_utf8(text: &str, cursor: usize, anchor: usize) -> Self {
        let sanitized: Cow<'_, str> = if text.as_bytes().contains(&0) {
            Cow::Owned(text.replace('\0', " "))
        } else {
            Cow::Borrowed(text)
        };
        let s = sanitized.as_ref();
        let cursor = clamp_cursor_to_char_boundary(s, cursor);
        let anchor = clamp_cursor_to_char_boundary(s, anchor);

        if s.len() <= MAX_SURROUNDING_TEXT_BYTES {
            return Self {
                text: s.to_owned(),
                cursor: cursor as i32,
                anchor: anchor as i32,
            };
        }

        let lo = cursor.min(anchor);
        let hi = cursor.max(anchor);
        let (raw_start, raw_end) = if hi - lo <= MAX_SURROUNDING_TEXT_BYTES {
            let spare = MAX_SURROUNDING_TEXT_BYTES - (hi - lo);
            let half = spare / 2;
            let mut start = lo.saturating_sub(half);
            let mut end = (start + MAX_SURROUNDING_TEXT_BYTES).min(s.len());
            start = end.saturating_sub(MAX_SURROUNDING_TEXT_BYTES);
            if start > lo {
                start = lo;
                end = (start + MAX_SURROUNDING_TEXT_BYTES).min(s.len());
            } else if end < hi {
                end = hi;
                start = end.saturating_sub(MAX_SURROUNDING_TEXT_BYTES);
            }
            (start, end)
        } else {
            let half = MAX_SURROUNDING_TEXT_BYTES / 2;
            let mut start = cursor.saturating_sub(half);
            let end = (start + MAX_SURROUNDING_TEXT_BYTES).min(s.len());
            start = end.saturating_sub(MAX_SURROUNDING_TEXT_BYTES);
            (start, end)
        };

        let mut start = raw_start;
        while start < s.len() && !s.is_char_boundary(start) {
            start += 1;
        }
        let mut end = raw_end
            .min(start.saturating_add(MAX_SURROUNDING_TEXT_BYTES))
            .min(s.len());
        while end > start && !s.is_char_boundary(end) {
            end -= 1;
        }
        let window = &s[start..end];
        let rel_cursor = clamp_cursor_to_char_boundary(window, cursor.saturating_sub(start));
        let rel_anchor = clamp_cursor_to_char_boundary(window, anchor.saturating_sub(start));
        Self {
            text: window.to_owned(),
            cursor: rel_cursor as i32,
            anchor: rel_anchor as i32,
        }
    }
}

/// Wire operations emitted for a `zwp_text_input_v3` proxy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TextInputOp {
    Enable,
    Disable,
    SetSurroundingText(SurroundingText),
    SetCursorRectangle([i32; 4]),
    Commit,
}

/// Side effects produced by a state transition on [`TextInputState`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TextInputSync {
    pub ops: Vec<TextInputOp>,
    pub reset_compose: bool,
    pub clear_window_events: Option<isize>,
    pub preedit_changed: bool,
}

#[derive(Default)]
struct TextInputEdit {
    text: String,
    preview: String,
    range: (i32, i32),
    before: u32,
    after: u32,
}

/// Per-seat text-input session tracker.
#[derive(Default)]
pub struct TextInputState {
    pub focus: isize,
    pub wanted: isize,
    pub wanted_field: Option<String>,
    pub active_field: Option<String>,
    pub enabled: bool,
    pub cursor_rect: Option<[i32; 4]>,
    pub sent_cursor_rect: Option<[i32; 4]>,
    pub surrounding_text: Option<SurroundingText>,
    pub sent_surrounding_text: Option<SurroundingText>,
    batch: TextInputEdit,
    pub commits: VecDeque<(isize, String)>,
    pub preedit: String,
}

/// Clamp a byte index into `text` onto a valid UTF-8 character boundary at or
/// before `cursor`.
pub fn clamp_cursor_to_char_boundary(text: &str, cursor: usize) -> usize {
    let mut pos = cursor.min(text.len());
    while pos > 0 && !text.is_char_boundary(pos) {
        pos -= 1;
    }
    pos
}

/// Compute the UTF-8 byte range `(start, end)` to delete around `cursor` for a
/// `zwp_text_input_v3.delete_surrounding_text(before_length, after_length)`
/// batch.
///
/// Backward (`before_length`) and forward (`after_length`) byte lengths are
/// evaluated independently from `cursor` and clamped to the available bytes
/// before/after `cursor`. Each side is applied only when its endpoint lands on
/// a valid UTF-8 character boundary so multi-byte scalar values are never
/// split.
pub fn surrounding_delete_range(
    text: &str,
    cursor: usize,
    before_length: usize,
    after_length: usize,
) -> (usize, usize) {
    let cursor = clamp_cursor_to_char_boundary(text, cursor);
    let start = if before_length == 0 {
        cursor
    } else {
        let candidate = cursor.saturating_sub(before_length);
        if text.is_char_boundary(candidate) {
            candidate
        } else {
            cursor
        }
    };
    let end = if after_length == 0 {
        cursor
    } else {
        let candidate = cursor.saturating_add(after_length).min(text.len());
        if text.is_char_boundary(candidate) {
            candidate
        } else {
            cursor
        }
    };
    (start, end)
}

/// Apply `zwp_text_input_v3` surrounding deletion (`before_length` bytes before
/// `cursor` and `after_length` bytes after `cursor` on valid UTF-8 boundaries)
/// before inserting `commit` at the resulting cursor position.
///
/// Returns `(updated_text, new_cursor_byte)`.
pub fn apply_surrounding_text_edit(
    text: &str,
    cursor: usize,
    before_length: usize,
    after_length: usize,
    commit: &str,
) -> (String, usize) {
    let (start, end) = surrounding_delete_range(text, cursor, before_length, after_length);
    let mut updated = String::with_capacity(
        start
            .saturating_add(commit.len())
            .saturating_add(text.len().saturating_sub(end)),
    );
    updated.push_str(&text[..start]);
    updated.push_str(commit);
    let new_cursor = updated.len();
    updated.push_str(&text[end..]);
    (updated, new_cursor)
}

/// Convert a caret or composition rectangle from buffer pixels into
/// surface-local coordinates, clamped inside the live surface bounds.
pub fn buffer_rect_to_surface(
    rect: [i32; 4],
    buf_size: (u32, u32),
    surf_size: (u32, u32),
) -> Option<[i32; 4]> {
    let bw = buf_size.0 as i64;
    let bh = buf_size.1 as i64;
    let sw = surf_size.0 as i64;
    let sh = surf_size.1 as i64;
    if bw <= 0 || bh <= 0 || sw <= 0 || sh <= 0 {
        return None;
    }
    let x0 = rect[0].clamp(0, buf_size.0 as i32) as i64;
    let y0 = rect[1].clamp(0, buf_size.1 as i32) as i64;
    let x1 = rect[0]
        .saturating_add(rect[2].max(1))
        .clamp(x0 as i32, buf_size.0 as i32) as i64;
    let y1 = rect[1]
        .saturating_add(rect[3].max(1))
        .clamp(y0 as i32, buf_size.1 as i32) as i64;
    let sx0 = ((x0 * sw + bw / 2) / bw).clamp(0, sw - 1);
    let sy0 = ((y0 * sh + bh / 2) / bh).clamp(0, sh - 1);
    let sx1 = ((x1 * sw + bw / 2) / bw).clamp(sx0 + 1, sw);
    let sy1 = ((y1 * sh + bh / 2) / bh).clamp(sy0 + 1, sh);
    Some([
        sx0 as i32,
        sy0 as i32,
        (sx1 - sx0).max(1) as i32,
        (sy1 - sy0).max(1) as i32,
    ])
}

impl TextInputState {
    /// Update the application's focused text field and surrounding text for
    /// `hwnd`.
    ///
    /// Moving focus between two fields in the same window clears any stale
    /// preedit and pending commits, resets compose state, disables and commits
    /// the previous text-input session, and immediately re-enables and commits
    /// a fresh session carrying the new field's surrounding text and
    /// cursor/anchor positions. Staying on the same field emits
    /// `set_surrounding_text` + `commit` whenever text, cursor, or selection
    /// anchor changes.
    pub fn set_editing(
        &mut self,
        hwnd: isize,
        field: Option<&str>,
        surrounding: Option<SurroundingText>,
    ) -> TextInputSync {
        let next_wanted = if field.is_some() { hwnd } else { 0 };
        let next_field = field.map(str::to_owned);
        let next_surrounding = if next_field.is_some() {
            surrounding
        } else {
            None
        };
        if self.wanted != next_wanted || self.wanted_field != next_field {
            self.wanted = next_wanted;
            self.wanted_field = next_field;
            // Discard the previous field's caret until the new field draws.
            self.cursor_rect = None;
        }
        self.surrounding_text = next_surrounding;
        self.sync()
    }

    /// Update the focused field's surrounding text and UTF-8 byte
    /// cursor/anchor positions and emit `set_surrounding_text` + `commit`
    /// whenever they change.
    pub fn set_surrounding_text(
        &mut self,
        hwnd: isize,
        surrounding: Option<SurroundingText>,
    ) -> TextInputSync {
        if self.wanted != hwnd || self.wanted_field.is_none() {
            return TextInputSync::default();
        }
        self.surrounding_text = surrounding;
        self.sync()
    }

    /// Update the active caret/preedit rectangle in surface-local coordinates
    /// and send `set_cursor_rectangle` + `commit` whenever it changes.
    pub fn set_cursor_rect(
        &mut self,
        hwnd: isize,
        rect: Option<[i32; 4]>,
    ) -> TextInputSync {
        if self.wanted != hwnd || self.wanted_field.is_none() {
            return TextInputSync::default();
        }
        self.cursor_rect = rect;
        self.sync()
    }

    /// Handle compositor `zwp_text_input_v3.enter` for `hwnd`.
    pub fn enter(&mut self, hwnd: isize) -> TextInputSync {
        if self.focus != hwnd {
            self.focus = hwnd;
        }
        self.sync()
    }

    /// Handle compositor `zwp_text_input_v3.leave`.
    pub fn leave(&mut self) -> TextInputSync {
        let preedit_changed = !self.preedit.is_empty();
        self.focus = 0;
        self.enabled = false;
        self.active_field = None;
        self.sent_cursor_rect = None;
        self.sent_surrounding_text = None;
        self.batch = TextInputEdit::default();
        self.preedit.clear();
        TextInputSync {
            ops: Vec::new(),
            reset_compose: true,
            clear_window_events: None,
            preedit_changed,
        }
    }

    /// Tear down text input state when `hwnd` is destroyed.
    pub fn destroy_window(&mut self, hwnd: isize) -> TextInputSync {
        let mut out = TextInputSync::default();
        if self.wanted == hwnd {
            self.wanted = 0;
            self.wanted_field = None;
            self.cursor_rect = None;
            self.surrounding_text = None;
        }
        if self.focus == hwnd {
            out = self.sync();
            self.focus = 0;
        }
        self.commits.retain(|(h, _)| *h != hwnd);
        out
    }

    pub fn set_preview(&mut self, text: String, start: i32, end: i32) {
        self.batch.preview = text;
        self.batch.range = (start, end);
    }

    pub fn set_commit(&mut self, text: String) {
        self.batch.text = text;
    }

    pub fn set_delete(&mut self, before: u32, after: u32) {
        self.batch.before = before;
        self.batch.after = after;
    }

    /// Commit an atomic `zwp_text_input_v3.done` batch. Returns
    /// `Some((hwnd, delete_before, delete_after))` when the session is active.
    pub fn done(&mut self) -> Option<(isize, u32, u32)> {
        let edit = std::mem::take(&mut self.batch);
        if !self.enabled {
            return None;
        }
        let mut preview = edit.preview;
        let (a, b) = edit.range;
        if !preview.is_empty()
            && a >= 0
            && b >= 0
            && preview.is_char_boundary(a as usize)
            && preview.is_char_boundary(b as usize)
        {
            if a != b {
                preview.insert(a.max(b) as usize, ']');
                preview.insert(a.min(b) as usize, '[');
            } else {
                preview.insert(a as usize, '|');
            }
        }
        self.preedit = preview;
        let hwnd = self.focus;
        self.commits.push_back((hwnd, edit.text));
        Some((hwnd, edit.before, edit.after))
    }

    pub fn take_commit(&mut self, hwnd: isize) -> Option<String> {
        let i = self.commits.iter().position(|(h, _)| *h == hwnd)?;
        self.commits.remove(i).map(|(_, text)| text)
    }

    pub fn preedit_for(&self, hwnd: isize) -> String {
        if self.enabled && self.focus == hwnd {
            self.preedit.clone()
        } else {
            String::new()
        }
    }

    pub fn sync(&mut self) -> TextInputSync {
        let mut out = TextInputSync::default();
        let should_enable =
            self.focus != 0 && self.focus == self.wanted && self.wanted_field.is_some();
        let target_field = if should_enable {
            self.wanted_field.as_deref()
        } else {
            None
        };
        let field_changed = self.active_field.as_deref() != target_field;

        if !self.enabled && !should_enable {
            self.active_field = None;
            self.sent_cursor_rect = None;
            self.sent_surrounding_text = None;
            return out;
        }

        if self.enabled && !should_enable {
            let prev_hwnd = self.focus;
            out.preedit_changed = !self.preedit.is_empty();
            out.reset_compose = true;
            if prev_hwnd != 0 {
                self.commits.retain(|(h, _)| *h != prev_hwnd);
                out.clear_window_events = Some(prev_hwnd);
            }
            self.enabled = false;
            self.active_field = None;
            self.sent_cursor_rect = None;
            self.sent_surrounding_text = None;
            self.preedit.clear();
            self.batch = TextInputEdit::default();
            out.ops.push(TextInputOp::Disable);
            out.ops.push(TextInputOp::Commit);
            return out;
        }

        if !self.enabled && should_enable {
            out.preedit_changed = !self.preedit.is_empty();
            self.enabled = true;
            self.active_field = self.wanted_field.clone();
            self.preedit.clear();
            self.batch = TextInputEdit::default();
            self.sent_cursor_rect = None;
            self.sent_surrounding_text = None;
            out.ops.push(TextInputOp::Enable);
            if let Some(surrounding) = self.surrounding_text.clone() {
                out.ops.push(TextInputOp::SetSurroundingText(surrounding.clone()));
                self.sent_surrounding_text = Some(surrounding);
            }
            if let Some(rect) = self.cursor_rect {
                out.ops.push(TextInputOp::SetCursorRectangle(rect));
                self.sent_cursor_rect = Some(rect);
            }
            out.ops.push(TextInputOp::Commit);
            return out;
        }

        // Enabled and remains enabled on the same window: check for field transition.
        if field_changed {
            let hwnd = self.focus;
            out.preedit_changed = !self.preedit.is_empty();
            out.reset_compose = true;
            self.commits.retain(|(h, _)| *h != hwnd);
            out.clear_window_events = Some(hwnd);
            self.preedit.clear();
            self.batch = TextInputEdit::default();
            self.active_field = self.wanted_field.clone();
            self.sent_cursor_rect = None;
            self.sent_surrounding_text = None;
            out.ops.push(TextInputOp::Disable);
            out.ops.push(TextInputOp::Commit);
            out.ops.push(TextInputOp::Enable);
            if let Some(surrounding) = self.surrounding_text.clone() {
                out.ops.push(TextInputOp::SetSurroundingText(surrounding.clone()));
                self.sent_surrounding_text = Some(surrounding);
            }
            if let Some(rect) = self.cursor_rect {
                out.ops.push(TextInputOp::SetCursorRectangle(rect));
                self.sent_cursor_rect = Some(rect);
            }
            out.ops.push(TextInputOp::Commit);
            return out;
        }

        // Same window, same field: propagate surrounding text and caret rectangle
        // updates only when changed, batched into a single commit.
        let mut dirty = false;
        if let Some(surrounding) = self.surrounding_text.clone() {
            if self.sent_surrounding_text.as_ref() != Some(&surrounding) {
                out.ops.push(TextInputOp::SetSurroundingText(surrounding.clone()));
                self.sent_surrounding_text = Some(surrounding);
                dirty = true;
            }
        }
        if let Some(rect) = self.cursor_rect {
            if self.sent_cursor_rect != Some(rect) {
                out.ops.push(TextInputOp::SetCursorRectangle(rect));
                self.sent_cursor_rect = Some(rect);
                dirty = true;
            }
        }
        if dirty {
            out.ops.push(TextInputOp::Commit);
        }
        out
    }
}

