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
    pub fn set_cursor_rect(&mut self, hwnd: isize, rect: Option<[i32; 4]>) -> TextInputSync {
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
                out.ops
                    .push(TextInputOp::SetSurroundingText(surrounding.clone()));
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
                out.ops
                    .push(TextInputOp::SetSurroundingText(surrounding.clone()));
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
                out.ops
                    .push(TextInputOp::SetSurroundingText(surrounding.clone()));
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn field_switch_in_same_window_clears_preedit_and_cycles_disable_enable_commit() {
        let mut ti = TextInputState::default();
        let enter_sync = ti.enter(7);
        assert!(enter_sync.ops.is_empty());

        let initial_a = SurroundingText::from_utf8("input.mkv", 9, 9);
        let first = ti.set_editing(7, Some("op:convert:source"), Some(initial_a.clone()));
        assert_eq!(
            first.ops,
            vec![
                TextInputOp::Enable,
                TextInputOp::SetSurroundingText(initial_a.clone()),
                TextInputOp::Commit,
            ]
        );
        // Repeating the identical field and surrounding text must not spam commits.
        assert!(ti
            .set_editing(7, Some("op:convert:source"), Some(initial_a))
            .ops
            .is_empty());

        let rect_a = ti.set_cursor_rect(7, Some([120, 200, 2, 35]));
        assert_eq!(
            rect_a.ops,
            vec![
                TextInputOp::SetCursorRectangle([120, 200, 2, 35]),
                TextInputOp::Commit,
            ]
        );
        // Repeating the identical rectangle must not spam compositor commits.
        assert!(ti
            .set_cursor_rect(7, Some([120, 200, 2, 35]))
            .ops
            .is_empty());

        // Simulate active IME composition and a queued commit on field A.
        ti.set_preview("かな".into(), 0, 3);
        ti.set_commit("stale".into());
        assert_eq!(ti.done(), Some((7, 0, 0)));
        assert_eq!(ti.preedit_for(7), "[か]な");

        // Move focus to another field in the SAME window.
        let initial_b = SurroundingText::from_utf8("out.mp4", 7, 0);
        let switched = ti.set_editing(7, Some("op:convert:output"), Some(initial_b.clone()));
        assert!(switched.preedit_changed);
        assert!(switched.reset_compose);
        assert_eq!(switched.clear_window_events, Some(7));
        assert_eq!(
            switched.ops,
            vec![
                TextInputOp::Disable,
                TextInputOp::Commit,
                TextInputOp::Enable,
                TextInputOp::SetSurroundingText(initial_b),
                TextInputOp::Commit,
            ]
        );
        assert!(ti.preedit_for(7).is_empty());
        assert!(ti.take_commit(7).is_none());

        // New field draws and sends its own caret rectangle.
        let rect_b = ti.set_cursor_rect(7, Some([120, 290, 2, 35]));
        assert_eq!(
            rect_b.ops,
            vec![
                TextInputOp::SetCursorRectangle([120, 290, 2, 35]),
                TextInputOp::Commit,
            ]
        );

        // Moving away from text fields disables and commits once.
        let unfocused = ti.set_editing(7, None, None);
        assert_eq!(
            unfocused.ops,
            vec![TextInputOp::Disable, TextInputOp::Commit]
        );
        assert!(ti.set_editing(7, None, None).ops.is_empty());
    }

    #[test]
    fn buffer_rect_to_surface_maps_fractional_and_integer_scales() {
        assert_eq!(
            buffer_rect_to_surface([100, 200, 2, 26], (1280, 750), (1280, 750)),
            Some([100, 200, 2, 26])
        );
        assert_eq!(
            buffer_rect_to_surface([200, 400, 4, 52], (2000, 1400), (1000, 700)),
            Some([100, 200, 2, 26])
        );
        assert_eq!(
            buffer_rect_to_surface([150, 300, 3, 39], (1500, 1050), (1000, 700)),
            Some([100, 200, 2, 26])
        );
        // Right-edge clamping always keeps non-zero valid coordinates in bounds.
        assert_eq!(
            buffer_rect_to_surface([1500, 1050, 2, 20], (1500, 1050), (1000, 700)),
            Some([999, 699, 1, 1])
        );
        assert_eq!(
            buffer_rect_to_surface([10, 10, 2, 20], (0, 0), (1000, 700)),
            None
        );
    }

    #[test]
    fn enter_after_editing_and_cursor_rect_sends_initial_rect_with_enable() {
        let mut ti = TextInputState::default();
        let surrounding = SurroundingText::from_utf8("audio", 5, 5);
        assert!(ti
            .set_editing(5, Some("settings:json:@search"), Some(surrounding.clone()))
            .ops
            .is_empty());
        assert!(ti.set_cursor_rect(5, Some([40, 80, 2, 26])).ops.is_empty());
        let entered = ti.enter(5);
        assert_eq!(
            entered.ops,
            vec![
                TextInputOp::Enable,
                TextInputOp::SetSurroundingText(surrounding),
                TextInputOp::SetCursorRectangle([40, 80, 2, 26]),
                TextInputOp::Commit,
            ]
        );
    }

    #[test]
    fn surrounding_text_edit_handles_combined_backward_and_forward_utf8_boundaries() {
        // Multi-byte UTF-8: "a"(1) + "é"(2) + "🍃"(4) + "日"(3) + "z"(1)
        // Byte offsets: a=[0..1], é=[1..3], 🍃=[3..7], 日=[7..10], z=[10..11]
        let sample = "aé🍃日z";

        // Combined backward + forward deletion around cursor at byte 3 ("aé|🍃日z").
        assert_eq!(
            apply_surrounding_text_edit(sample, 3, 2, 4, "Ω"),
            ("aΩ日z".to_owned(), 3)
        );
        // Combined deletion with empty commit string.
        assert_eq!(
            apply_surrounding_text_edit(sample, 3, 2, 4, ""),
            ("a日z".to_owned(), 1)
        );
        // Backward-only deletion ("é" = 2 bytes) before inserting commit.
        assert_eq!(
            apply_surrounding_text_edit(sample, 3, 2, 0, "E"),
            ("aE🍃日z".to_owned(), 2)
        );
        // Forward-only deletion ("🍃日" = 7 bytes) before inserting commit.
        assert_eq!(
            apply_surrounding_text_edit(sample, 3, 0, 7, "!"),
            ("aé!z".to_owned(), 4)
        );
        // Combined deletion when cursor is at the end of the string: backward
        // deletion must still run even when after_length is nonzero.
        assert_eq!(
            apply_surrounding_text_edit(sample, sample.len(), 4, 3, "語"),
            ("aé🍃語".to_owned(), 10)
        );
        // Combined deletion when cursor is at the start of the string: forward
        // deletion must still run even when before_length is nonzero.
        assert_eq!(
            apply_surrounding_text_edit(sample, 0, 5, 3, "X"),
            ("X🍃日z".to_owned(), 1)
        );
        // Mid-codepoint offsets must never panic or split UTF-8 characters.
        // At cursor 3: 3-1=2 is inside "é", 3+2=5 is inside "🍃".
        assert_eq!(surrounding_delete_range(sample, 3, 1, 2), (3, 3));
        // Valid backward (2) + invalid mid-codepoint forward (2) still applies backward.
        assert_eq!(
            apply_surrounding_text_edit(sample, 3, 2, 2, "B"),
            ("aB🍃日z".to_owned(), 2)
        );
        // Invalid mid-codepoint backward (1) + valid forward (4) still applies forward.
        assert_eq!(
            apply_surrounding_text_edit(sample, 3, 1, 4, "F"),
            ("aéF日z".to_owned(), 4)
        );
        // Oversized byte lengths clamp safely to string bounds (0 and len).
        assert_eq!(
            apply_surrounding_text_edit(sample, 3, usize::MAX, usize::MAX, "ok"),
            ("ok".to_owned(), 2)
        );
    }

    #[test]
    fn surrounding_text_from_utf8_clamps_boundaries_sanitizes_nul_and_windows_over_4000_bytes() {
        // Multi-byte UTF-8 with cursor == anchor and cursor != anchor.
        let sample = "aé🍃日z";
        assert_eq!(
            SurroundingText::from_utf8(sample, 7, 7),
            SurroundingText {
                text: sample.to_owned(),
                cursor: 7,
                anchor: 7,
            }
        );
        assert_eq!(
            SurroundingText::from_utf8(sample, 11, 0),
            SurroundingText {
                text: sample.to_owned(),
                cursor: 11,
                anchor: 0,
            }
        );

        // Mid-codepoint offsets clamp back onto valid UTF-8 character boundaries.
        // "é" is [1..3], "🍃" is [3..7].
        assert_eq!(
            SurroundingText::from_utf8(sample, 5, 2),
            SurroundingText {
                text: sample.to_owned(),
                cursor: 3,
                anchor: 1,
            }
        );

        // Embedded NUL bytes are replaced 1-for-1 with spaces so byte offsets stay exact.
        let with_nul = "ab\0é";
        let sanitized = SurroundingText::from_utf8(with_nul, 5, 3);
        assert_eq!(sanitized.text, "ab é");
        assert_eq!((sanitized.cursor, sanitized.anchor), (5, 3));

        // Text longer than 4000 bytes (2-byte UTF-8 chars: 2250 * 2 = 4500 bytes)
        // is windowed around the cursor on valid UTF-8 boundaries.
        let long_2b = "é".repeat(2250);
        let win_mid = SurroundingText::from_utf8(&long_2b, 2250, 2246);
        assert!(win_mid.text.len() <= MAX_SURROUNDING_TEXT_BYTES);
        assert!(win_mid.text.is_char_boundary(win_mid.cursor as usize));
        assert!(win_mid.text.is_char_boundary(win_mid.anchor as usize));
        assert_eq!(win_mid.cursor - win_mid.anchor, 4);

        // Selection wider than 4000 bytes on 3-byte UTF-8 chars (1500 * 3 = 4500 bytes)
        // stays <= 4000 bytes with valid boundaries and preserves cursor at end of window.
        let long_3b = "日".repeat(1500);
        let win_all = SurroundingText::from_utf8(&long_3b, long_3b.len(), 0);
        assert!(win_all.text.len() <= MAX_SURROUNDING_TEXT_BYTES);
        assert_eq!(win_all.text.len() % 3, 0);
        assert_eq!(win_all.anchor, 0);
        assert_eq!(win_all.cursor as usize, win_all.text.len());
    }

    #[test]
    fn surrounding_text_updates_on_enable_text_cursor_selection_and_reenter() {
        let mut ti = TextInputState::default();
        assert!(ti.enter(9).ops.is_empty());

        // Enabling input sends initial text + cursor/anchor atomically with enable + commit.
        let s0 = SurroundingText::from_utf8("aé🍃日z", 11, 11);
        let enable = ti.set_editing(9, Some("op:convert:source"), Some(s0.clone()));
        assert_eq!(
            enable.ops,
            vec![
                TextInputOp::Enable,
                TextInputOp::SetSurroundingText(s0.clone()),
                TextInputOp::Commit,
            ]
        );

        // No-op update emits nothing.
        assert!(ti
            .set_editing(9, Some("op:convert:source"), Some(s0))
            .ops
            .is_empty());

        // Cursor-only change (same text) emits set_surrounding_text + commit.
        let s_cursor = SurroundingText::from_utf8("aé🍃日z", 7, 7);
        let moved = ti.set_editing(9, Some("op:convert:source"), Some(s_cursor.clone()));
        assert_eq!(
            moved.ops,
            vec![
                TextInputOp::SetSurroundingText(s_cursor),
                TextInputOp::Commit,
            ]
        );

        // Selection-anchor change (same text, select-all) emits set_surrounding_text + commit.
        let s_select = SurroundingText::from_utf8("aé🍃日z", 11, 0);
        let selected = ti.set_editing(9, Some("op:convert:source"), Some(s_select.clone()));
        assert_eq!(
            selected.ops,
            vec![
                TextInputOp::SetSurroundingText(s_select),
                TextInputOp::Commit,
            ]
        );

        // Text change after edit emits set_surrounding_text + commit.
        let s_edited = SurroundingText::from_utf8("aé本z", 6, 6);
        let edited = ti.set_surrounding_text(9, Some(s_edited.clone()));
        assert_eq!(
            edited.ops,
            vec![
                TextInputOp::SetSurroundingText(s_edited.clone()),
                TextInputOp::Commit,
            ]
        );

        // Compositor leave + re-enter re-enables and re-sends the latest surrounding text.
        let left = ti.leave();
        assert!(left.ops.is_empty());
        assert!(left.reset_compose);
        let reentered = ti.enter(9);
        assert_eq!(
            reentered.ops,
            vec![
                TextInputOp::Enable,
                TextInputOp::SetSurroundingText(s_edited),
                TextInputOp::Commit,
            ]
        );
    }
}
