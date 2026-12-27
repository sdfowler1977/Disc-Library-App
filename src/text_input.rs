//! Pure-Rust text-input session state machine and buffer-to-surface rectangle
//! conversion for compositor input methods (`zwp_text_input_v3`).
//!
//! Tracks the focused window and focused field identity, clears stale preedit
//! and pending commits on field transitions, emits the ordered protocol
//! operations (`disable`/`commit`/`enable`/`set_cursor_rectangle`/`commit`),
//! and maps canvas buffer pixel rectangles into surface-local coordinates.

use std::collections::VecDeque;

/// Wire operations emitted for a `zwp_text_input_v3` proxy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextInputOp {
    Enable,
    Disable,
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
    /// Update the application's focused text field for `hwnd`.
    ///
    /// Moving focus between two fields in the same window clears any stale
    /// preedit and pending commits, resets compose state, disables and commits
    /// the previous text-input session, and immediately re-enables and commits
    /// a fresh session for the new field.
    pub fn set_editing(&mut self, hwnd: isize, field: Option<&str>) -> TextInputSync {
        let next_wanted = if field.is_some() { hwnd } else { 0 };
        let next_field = field.map(str::to_owned);
        if self.wanted != next_wanted || self.wanted_field != next_field {
            self.wanted = next_wanted;
            self.wanted_field = next_field;
            // Discard the previous field's caret until the new field draws.
            self.cursor_rect = None;
        }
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
            out.ops.push(TextInputOp::Enable);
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
            out.ops.push(TextInputOp::Disable);
            out.ops.push(TextInputOp::Commit);
            out.ops.push(TextInputOp::Enable);
            if let Some(rect) = self.cursor_rect {
                out.ops.push(TextInputOp::SetCursorRectangle(rect));
                self.sent_cursor_rect = Some(rect);
            }
            out.ops.push(TextInputOp::Commit);
            return out;
        }

        // Same window, same field: propagate caret rectangle updates only when changed.
        if let Some(rect) = self.cursor_rect {
            if self.sent_cursor_rect != Some(rect) {
                out.ops.push(TextInputOp::SetCursorRectangle(rect));
                out.ops.push(TextInputOp::Commit);
                self.sent_cursor_rect = Some(rect);
            }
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

        let first = ti.set_editing(7, Some("op:convert:source"));
        assert_eq!(first.ops, vec![TextInputOp::Enable, TextInputOp::Commit]);

        let rect_a = ti.set_cursor_rect(7, Some([120, 200, 2, 35]));
        assert_eq!(
            rect_a.ops,
            vec![
                TextInputOp::SetCursorRectangle([120, 200, 2, 35]),
                TextInputOp::Commit,
            ]
        );
        // Repeating the identical rectangle must not spam compositor commits.
        assert!(ti.set_cursor_rect(7, Some([120, 200, 2, 35])).ops.is_empty());

        // Simulate active IME composition and a queued commit on field A.
        ti.set_preview("かな".into(), 0, 3);
        ti.set_commit("stale".into());
        assert_eq!(ti.done(), Some((7, 0, 0)));
        assert_eq!(ti.preedit_for(7), "[か]な");

        // Move focus to another field in the SAME window.
        let switched = ti.set_editing(7, Some("op:convert:output"));
        assert!(switched.preedit_changed);
        assert!(switched.reset_compose);
        assert_eq!(switched.clear_window_events, Some(7));
        assert_eq!(
            switched.ops,
            vec![
                TextInputOp::Disable,
                TextInputOp::Commit,
                TextInputOp::Enable,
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
        let unfocused = ti.set_editing(7, None);
        assert_eq!(
            unfocused.ops,
            vec![TextInputOp::Disable, TextInputOp::Commit]
        );
        assert!(ti.set_editing(7, None).ops.is_empty());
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
        assert_eq!(buffer_rect_to_surface([10, 10, 2, 20], (0, 0), (1000, 700)), None);
    }

    #[test]
    fn enter_after_editing_and_cursor_rect_sends_initial_rect_with_enable() {
        let mut ti = TextInputState::default();
        assert!(ti.set_editing(5, Some("settings:json:@search")).ops.is_empty());
        assert!(ti.set_cursor_rect(5, Some([40, 80, 2, 26])).ops.is_empty());
        let entered = ti.enter(5);
        assert_eq!(
            entered.ops,
            vec![
                TextInputOp::Enable,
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
}
