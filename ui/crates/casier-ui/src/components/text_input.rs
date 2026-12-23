//! UTF-8 / UTF-16 & PT-BR IME-safe single-line [`TextInput`] implementing [`EntityInputHandler`].
//!
//! Handles Wayland `zwp_text_input_v3` / dead-key composition (`~` + `a` = `ã`, `´` + `e` = `é`,
//! `¸` + `c` = `ç`), grapheme-boundary cursor navigation, selection + overwrite, clipboard
//! copy/cut/paste, and single-line newline sanitization for Omni-Search.

use std::ops::Range;

use gpui::{
    App, Bounds, ClipboardItem, Context, CursorStyle, ElementId, ElementInputHandler, Entity,
    EntityInputHandler, EventEmitter, FocusHandle, Focusable, GlobalElementId, KeyBinding,
    LayoutId, MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent, PaintQuad, Pixels, Point,
    ShapedLine, SharedString, Style, TextRun, UTF16Selection, UnderlineStyle, Window, actions, div,
    fill, point, prelude::*, px, relative, rgba, size,
};
use unicode_segmentation::UnicodeSegmentation;

use crate::theme::{FONT_SANS, Theme, font_size};

const KEY_CONTEXT: &str = "CasierTextInput";

actions!(
    casier_text_input,
    [
        Backspace,
        Delete,
        Left,
        Right,
        SelectLeft,
        SelectRight,
        SelectAll,
        Home,
        End,
        Paste,
        Copy,
        Cut,
        Submit,
        Escape,
    ]
);

/// Registers keyboard bindings for [`TextInput`] scoped to the `CasierTextInput` key context.
pub fn register_text_input_keybindings(cx: &mut App) {
    cx.bind_keys([
        KeyBinding::new("backspace", Backspace, Some(KEY_CONTEXT)),
        KeyBinding::new("delete", Delete, Some(KEY_CONTEXT)),
        KeyBinding::new("left", Left, Some(KEY_CONTEXT)),
        KeyBinding::new("right", Right, Some(KEY_CONTEXT)),
        KeyBinding::new("shift-left", SelectLeft, Some(KEY_CONTEXT)),
        KeyBinding::new("shift-right", SelectRight, Some(KEY_CONTEXT)),
        KeyBinding::new("ctrl-a", SelectAll, Some(KEY_CONTEXT)),
        KeyBinding::new("home", Home, Some(KEY_CONTEXT)),
        KeyBinding::new("end", End, Some(KEY_CONTEXT)),
        KeyBinding::new("ctrl-v", Paste, Some(KEY_CONTEXT)),
        KeyBinding::new("ctrl-c", Copy, Some(KEY_CONTEXT)),
        KeyBinding::new("ctrl-x", Cut, Some(KEY_CONTEXT)),
        KeyBinding::new("enter", Submit, Some(KEY_CONTEXT)),
        KeyBinding::new("escape", Escape, Some(KEY_CONTEXT)),
    ]);
}

/// Events emitted by [`TextInput`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TextInputEvent {
    /// Emitted whenever text content changes (typing, IME commit, delete, paste).
    Changed(String),
    /// Emitted on `Enter`.
    Submitted(String),
    /// Emitted on `Escape`.
    Escaped,
}

/// Sanitizes pasted or IME-committed text for single-line inputs by collapsing
/// `\r\n`, `\r`, and `\n` into single spaces and stripping NUL bytes.
#[must_use]
pub fn sanitize_single_line(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '\0' => {}
            '\r' => {
                if chars.peek() == Some(&'\n') {
                    let _ = chars.next();
                }
                out.push(' ');
            }
            '\n' => out.push(' '),
            other => out.push(other),
        }
    }
    out
}

/// Clamps `offset` to `<= text.len()` and walks back to a valid UTF-8 char boundary.
#[must_use]
pub fn clamp_char_boundary(text: &str, offset: usize) -> usize {
    let mut idx = offset.min(text.len());
    while idx > 0 && !text.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

/// Single-line text input entity supporting UTF-8/UTF-16 IME composition and PT-BR dead keys.
#[allow(clippy::struct_excessive_bools)]
pub struct TextInput {
    focus_handle: FocusHandle,
    content: SharedString,
    placeholder: SharedString,
    selected_range: Range<usize>,
    selection_reversed: bool,
    marked_range: Option<Range<usize>>,
    last_layout: Option<ShapedLine>,
    last_bounds: Option<Bounds<Pixels>>,
    is_selecting: bool,
    single_line: bool,
    masked: bool,
    theme: Theme,
}

impl EventEmitter<TextInputEvent> for TextInput {}

impl Focusable for TextInput {
    fn focus_handle(&self, _cx: &App) -> FocusHandle {
        self.focus_handle.clone()
    }
}

impl TextInput {
    /// Creates a new single-line [`TextInput`] with the given placeholder text.
    pub fn new(placeholder: impl Into<SharedString>, cx: &mut Context<Self>) -> Self {
        Self {
            focus_handle: cx.focus_handle(),
            content: SharedString::default(),
            placeholder: placeholder.into(),
            selected_range: 0..0,
            selection_reversed: false,
            marked_range: None,
            last_layout: None,
            last_bounds: None,
            is_selecting: false,
            single_line: true,
            masked: false,
            theme: Theme::archival_dark(),
        }
    }

    /// Masks displayed characters with `*` (for write-only API key inputs).
    #[must_use]
    pub const fn with_masked(mut self, masked: bool) -> Self {
        self.masked = masked;
        self
    }

    /// Updates placeholder text dynamically (e.g. on live UI locale switch).
    pub fn set_placeholder(
        &mut self,
        placeholder: impl Into<SharedString>,
        cx: &mut Context<Self>,
    ) {
        self.placeholder = placeholder.into();
        cx.notify();
    }

    /// Programmatically replaces text without requiring a `&Window` reference (used when
    /// hydrating async form values from `GET /v1/config`).
    pub fn set_text_value(&mut self, value: &str, cx: &mut Context<Self>) {
        let clean = if self.single_line {
            sanitize_single_line(value)
        } else {
            value.to_owned()
        };
        let end = clean.len();
        self.content = clean.into();
        self.selected_range = end..end;
        self.selection_reversed = false;
        self.marked_range = None;
        cx.notify();
    }

    /// Returns the current text content.
    #[must_use]
    pub fn text(&self) -> &str {
        self.content.as_ref()
    }

    /// Returns the active UTF-8 selection byte range.
    #[must_use]
    pub fn selected_utf8_range(&self) -> Range<usize> {
        self.selected_range.clone()
    }

    /// Returns the active IME composition (marked) UTF-8 byte range, if any.
    #[must_use]
    pub fn marked_utf8_range(&self) -> Option<Range<usize>> {
        self.marked_range.clone()
    }

    /// Programmatically replaces the text content and moves cursor to the end.
    pub fn set_text(&mut self, value: &str, window: &Window, cx: &mut Context<Self>) {
        let clean = if self.single_line {
            sanitize_single_line(value)
        } else {
            value.to_owned()
        };
        let end = clean.len();
        self.content = clean.clone().into();
        self.selected_range = end..end;
        self.selection_reversed = false;
        self.marked_range = None;
        window.notify_text_input_changed(&self.focus_handle);
        cx.emit(TextInputEvent::Changed(clean));
        cx.notify();
    }

    /// Clears the text input.
    pub fn clear(&mut self, window: &Window, cx: &mut Context<Self>) {
        if self.content.is_empty() && self.marked_range.is_none() {
            return;
        }
        self.set_text("", window, cx);
    }

    /// Focuses this input inside `window`.
    pub fn focus(&self, window: &mut Window, cx: &mut Context<Self>) {
        window.focus(&self.focus_handle, cx);
    }

    /// Converts a UTF-16 code-unit offset into a valid UTF-8 byte offset.
    #[must_use]
    pub fn offset_from_utf16(&self, offset: usize) -> usize {
        let mut utf8_offset = 0;
        let mut utf16_count = 0;
        for ch in self.content.chars() {
            if utf16_count >= offset {
                break;
            }
            utf16_count += ch.len_utf16();
            utf8_offset += ch.len_utf8();
        }
        utf8_offset
    }

    /// Converts a UTF-8 byte offset into a UTF-16 code-unit offset.
    #[must_use]
    pub fn offset_to_utf16(&self, offset: usize) -> usize {
        let clamped = clamp_char_boundary(&self.content, offset);
        self.content[..clamped].encode_utf16().count()
    }

    /// Converts a UTF-8 byte range into a UTF-16 code-unit range.
    #[must_use]
    pub fn range_to_utf16(&self, range: &Range<usize>) -> Range<usize> {
        let start = clamp_char_boundary(&self.content, range.start);
        let end = clamp_char_boundary(&self.content, range.end).max(start);
        self.offset_to_utf16(start)..self.offset_to_utf16(end)
    }

    /// Converts a UTF-16 code-unit range into a clamped, ordered UTF-8 byte range.
    #[must_use]
    pub fn range_from_utf16(&self, range_utf16: &Range<usize>) -> Range<usize> {
        let start = self.offset_from_utf16(range_utf16.start);
        let end = self.offset_from_utf16(range_utf16.end).max(start);
        start..end
    }

    /// Returns the previous extended grapheme cluster boundary before `offset`.
    #[must_use]
    pub fn previous_boundary(&self, offset: usize) -> usize {
        let clamped = clamp_char_boundary(&self.content, offset);
        self.content
            .grapheme_indices(true)
            .rev()
            .find_map(|(idx, _)| (idx < clamped).then_some(idx))
            .unwrap_or(0)
    }

    /// Returns the next extended grapheme cluster boundary after `offset`.
    #[must_use]
    pub fn next_boundary(&self, offset: usize) -> usize {
        let clamped = clamp_char_boundary(&self.content, offset);
        self.content
            .grapheme_indices(true)
            .find_map(|(idx, _)| (idx > clamped).then_some(idx))
            .unwrap_or(self.content.len())
    }

    fn cursor_offset(&self) -> usize {
        if self.selection_reversed {
            self.selected_range.start
        } else {
            self.selected_range.end
        }
    }

    fn move_to(&mut self, offset: usize, window: &Window, cx: &mut Context<Self>) {
        let clamped = clamp_char_boundary(&self.content, offset);
        self.selected_range = clamped..clamped;
        self.selection_reversed = false;
        window.notify_text_selection_changed(&self.focus_handle);
        cx.notify();
    }

    fn select_to(&mut self, offset: usize, window: &Window, cx: &mut Context<Self>) {
        let clamped = clamp_char_boundary(&self.content, offset);
        if self.selection_reversed {
            self.selected_range.start = clamped;
        } else {
            self.selected_range.end = clamped;
        }
        if self.selected_range.end < self.selected_range.start {
            self.selection_reversed = !self.selection_reversed;
            self.selected_range = self.selected_range.end..self.selected_range.start;
        }
        window.notify_text_selection_changed(&self.focus_handle);
        cx.notify();
    }

    fn index_for_mouse_position(&self, position: Point<Pixels>) -> usize {
        if self.content.is_empty() {
            return 0;
        }
        let (Some(bounds), Some(line)) = (self.last_bounds.as_ref(), self.last_layout.as_ref())
        else {
            return 0;
        };
        if position.y < bounds.top() {
            return 0;
        }
        if position.y > bounds.bottom() {
            return self.content.len();
        }
        clamp_char_boundary(&self.content, line.closest_index_for_x(position.x - bounds.left()))
    }

    fn left(&mut self, _: &Left, window: &mut Window, cx: &mut Context<Self>) {
        if self.selected_range.is_empty() {
            self.move_to(self.previous_boundary(self.cursor_offset()), window, cx);
        } else {
            self.move_to(self.selected_range.start, window, cx);
        }
    }

    fn right(&mut self, _: &Right, window: &mut Window, cx: &mut Context<Self>) {
        if self.selected_range.is_empty() {
            self.move_to(self.next_boundary(self.selected_range.end), window, cx);
        } else {
            self.move_to(self.selected_range.end, window, cx);
        }
    }

    fn select_left(&mut self, _: &SelectLeft, window: &mut Window, cx: &mut Context<Self>) {
        self.select_to(self.previous_boundary(self.cursor_offset()), window, cx);
    }

    fn select_right(&mut self, _: &SelectRight, window: &mut Window, cx: &mut Context<Self>) {
        self.select_to(self.next_boundary(self.cursor_offset()), window, cx);
    }

    fn select_all(&mut self, _: &SelectAll, window: &mut Window, cx: &mut Context<Self>) {
        self.move_to(0, window, cx);
        self.select_to(self.content.len(), window, cx);
    }

    fn home(&mut self, _: &Home, window: &mut Window, cx: &mut Context<Self>) {
        self.move_to(0, window, cx);
    }

    fn end(&mut self, _: &End, window: &mut Window, cx: &mut Context<Self>) {
        self.move_to(self.content.len(), window, cx);
    }

    fn backspace(&mut self, _: &Backspace, window: &mut Window, cx: &mut Context<Self>) {
        if self.selected_range.is_empty() {
            let prev = self.previous_boundary(self.cursor_offset());
            if prev == self.cursor_offset() {
                return;
            }
            self.select_to(prev, window, cx);
        }
        self.replace_text_in_range(None, "", window, cx);
    }

    fn delete(&mut self, _: &Delete, window: &mut Window, cx: &mut Context<Self>) {
        if self.selected_range.is_empty() {
            let next = self.next_boundary(self.cursor_offset());
            if next == self.cursor_offset() {
                return;
            }
            self.select_to(next, window, cx);
        }
        self.replace_text_in_range(None, "", window, cx);
    }

    fn paste(&mut self, _: &Paste, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(text) = cx.read_from_clipboard().and_then(|item| item.text()) {
            self.replace_text_in_range(None, &text, window, cx);
        }
    }

    fn copy(&mut self, _: &Copy, _: &mut Window, cx: &mut Context<Self>) {
        if !self.selected_range.is_empty() {
            let start = clamp_char_boundary(&self.content, self.selected_range.start);
            let end = clamp_char_boundary(&self.content, self.selected_range.end).max(start);
            cx.write_to_clipboard(ClipboardItem::new_string(
                self.content[start..end].to_owned(),
            ));
        }
    }

    fn cut(&mut self, _: &Cut, window: &mut Window, cx: &mut Context<Self>) {
        if !self.selected_range.is_empty() {
            self.copy(&Copy, window, cx);
            self.replace_text_in_range(None, "", window, cx);
        }
    }

    fn submit(&mut self, _: &Submit, _window: &mut Window, cx: &mut Context<Self>) {
        cx.emit(TextInputEvent::Submitted(self.content.to_string()));
    }

    fn escape(&mut self, _: &Escape, _window: &mut Window, cx: &mut Context<Self>) {
        let _ = &self.focus_handle;
        cx.emit(TextInputEvent::Escaped);
    }

    fn on_mouse_down(
        &mut self,
        event: &MouseDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.is_selecting = true;
        window.focus(&self.focus_handle, cx);
        let idx = self.index_for_mouse_position(event.position);
        if event.modifiers.shift {
            self.select_to(idx, window, cx);
        } else {
            self.move_to(idx, window, cx);
        }
    }

    fn on_mouse_up(&mut self, _: &MouseUpEvent, _window: &mut Window, _: &mut Context<Self>) {
        self.is_selecting = false;
    }

    fn on_mouse_move(
        &mut self,
        event: &MouseMoveEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.is_selecting {
            let idx = self.index_for_mouse_position(event.position);
            self.select_to(idx, window, cx);
        }
    }

    fn resolve_edit_range(&self, range_utf16: Option<&Range<usize>>) -> Range<usize> {
        let raw = range_utf16
            .map(|r| self.range_from_utf16(r))
            .or_else(|| self.marked_range.clone())
            .unwrap_or_else(|| self.selected_range.clone());
        let start = clamp_char_boundary(&self.content, raw.start);
        let end = clamp_char_boundary(&self.content, raw.end).max(start);
        start..end
    }
}

impl EntityInputHandler for TextInput {
    fn text_for_range(
        &mut self,
        range_utf16: Range<usize>,
        actual_range: &mut Option<Range<usize>>,
        _window: &mut Window,
        _cx: &mut Context<Self>,
    ) -> Option<String> {
        let range = self.range_from_utf16(&range_utf16);
        actual_range.replace(self.range_to_utf16(&range));
        Some(self.content[range].to_owned())
    }

    fn selected_text_range(
        &mut self,
        _ignore_disabled_input: bool,
        _window: &mut Window,
        _cx: &mut Context<Self>,
    ) -> Option<UTF16Selection> {
        Some(UTF16Selection {
            range: self.range_to_utf16(&self.selected_range),
            reversed: self.selection_reversed,
        })
    }

    fn set_selected_text_range(
        &mut self,
        range_utf16: Range<usize>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.selected_range = self.range_from_utf16(&range_utf16);
        self.selection_reversed = false;
        window.notify_text_selection_changed(&self.focus_handle);
        cx.notify();
    }

    fn text_length_utf16(
        &mut self,
        _window: &mut Window,
        _cx: &mut Context<Self>,
    ) -> Option<usize> {
        Some(self.content.encode_utf16().count())
    }

    fn marked_text_range(
        &self,
        _window: &mut Window,
        _cx: &mut Context<Self>,
    ) -> Option<Range<usize>> {
        self.marked_range.as_ref().map(|r| self.range_to_utf16(r))
    }

    fn unmark_text(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.marked_range = None;
        window.notify_text_input_changed(&self.focus_handle);
        cx.notify();
    }

    fn replace_text_in_range(
        &mut self,
        range_utf16: Option<Range<usize>>,
        new_text: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let range = self.resolve_edit_range(range_utf16.as_ref());
        let inserted = if self.single_line {
            sanitize_single_line(new_text)
        } else {
            new_text.to_owned()
        };

        let mut next = String::with_capacity(
            self.content.len() - (range.end - range.start) + inserted.len(),
        );
        next.push_str(&self.content[..range.start]);
        next.push_str(&inserted);
        next.push_str(&self.content[range.end..]);

        let cursor = range.start + inserted.len();
        self.content = next.clone().into();
        self.selected_range = cursor..cursor;
        self.selection_reversed = false;
        self.marked_range = None;

        window.notify_text_input_changed(&self.focus_handle);
        cx.emit(TextInputEvent::Changed(next));
        cx.notify();
    }

    fn replace_and_mark_text_in_range(
        &mut self,
        range_utf16: Option<Range<usize>>,
        new_text: &str,
        new_selected_range_utf16: Option<Range<usize>>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let range = self.resolve_edit_range(range_utf16.as_ref());
        let inserted = if self.single_line {
            sanitize_single_line(new_text)
        } else {
            new_text.to_owned()
        };

        let mut next = String::with_capacity(
            self.content.len() - (range.end - range.start) + inserted.len(),
        );
        next.push_str(&self.content[..range.start]);
        next.push_str(&inserted);
        next.push_str(&self.content[range.end..]);

        self.content = next.clone().into();
        self.marked_range = if inserted.is_empty() {
            None
        } else {
            Some(range.start..range.start + inserted.len())
        };

        let insertion_start_utf16 = self.offset_to_utf16(range.start);
        let inserted_len_utf16 = inserted.encode_utf16().count();
        self.selected_range = new_selected_range_utf16.map_or_else(
            || {
                let end = range.start + inserted.len();
                end..end
            },
            |sel| {
                let s = insertion_start_utf16 + sel.start.min(inserted_len_utf16);
                let e = insertion_start_utf16 + sel.end.min(inserted_len_utf16);
                self.range_from_utf16(&(s..e.max(s)))
            },
        );
        self.selection_reversed = false;

        window.notify_text_input_changed(&self.focus_handle);
        cx.emit(TextInputEvent::Changed(next));
        cx.notify();
    }

    fn bounds_for_range(
        &mut self,
        range_utf16: Range<usize>,
        bounds: Bounds<Pixels>,
        _window: &mut Window,
        _cx: &mut Context<Self>,
    ) -> Option<Bounds<Pixels>> {
        let last_layout = self.last_layout.as_ref()?;
        if last_layout.text != self.content {
            return None;
        }
        let range = self.range_from_utf16(&range_utf16);
        Some(Bounds::from_corners(
            point(
                bounds.left() + last_layout.x_for_index(range.start),
                bounds.top(),
            ),
            point(
                bounds.left() + last_layout.x_for_index(range.end),
                bounds.bottom(),
            ),
        ))
    }

    fn selection_bounds_for_range(
        &mut self,
        range_utf16: Range<usize>,
        bounds: Bounds<Pixels>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Vec<Bounds<Pixels>> {
        self.bounds_for_range(range_utf16, bounds, window, cx)
            .into_iter()
            .collect()
    }

    fn character_index_for_point(
        &mut self,
        point: Point<Pixels>,
        _window: &mut Window,
        _cx: &mut Context<Self>,
    ) -> Option<usize> {
        let line_point = self.last_bounds?.localize(&point)?;
        let last_layout = self.last_layout.as_ref()?;
        if last_layout.text != self.content {
            return None;
        }
        let utf8_index = clamp_char_boundary(&self.content, last_layout.closest_index_for_x(line_point.x));
        Some(self.offset_to_utf16(utf8_index))
    }
}

struct TextElement {
    input: Entity<TextInput>,
}

struct PrepaintState {
    line: Option<ShapedLine>,
    cursor: Option<PaintQuad>,
    selection: Option<PaintQuad>,
}

impl gpui::Element for TextElement {
    type RequestLayoutState = ();
    type PrepaintState = PrepaintState;

    fn id(&self) -> Option<ElementId> {
        None
    }

    fn source_location(&self) -> Option<&'static core::panic::Location<'static>> {
        None
    }

    fn request_layout(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&gpui::InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, Self::RequestLayoutState) {
        let mut style = Style::default();
        style.size.width = relative(1.0).into();
        style.size.height = window.line_height().into();
        (window.request_layout(style, [], cx), ())
    }

    #[allow(clippy::too_many_lines)]
    fn prepaint(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&gpui::InspectorElementId>,
        bounds: Bounds<Pixels>,
        _request_layout: &mut Self::RequestLayoutState,
        window: &mut Window,
        cx: &mut App,
    ) -> Self::PrepaintState {
        let input = self.input.read(cx);
        let theme = input.theme;
        let content = input.content.clone();
        let is_secret = input.masked;
        let selected_range = if is_secret {
            let s = clamp_char_boundary(&content, input.selected_range.start);
            let e = clamp_char_boundary(&content, input.selected_range.end).max(s);
            content[..s].chars().count()..content[..e].chars().count()
        } else {
            input.selected_range.clone()
        };
        let cursor = if is_secret {
            let c = clamp_char_boundary(&content, input.cursor_offset());
            content[..c].chars().count()
        } else {
            input.cursor_offset()
        };
        let marked = if is_secret {
            None
        } else {
            input.marked_range.clone()
        };
        let style = window.text_style();

        let is_empty = content.is_empty();
        let (display_text, text_color) = if is_empty {
            (input.placeholder.clone(), theme.text_muted)
        } else if is_secret {
            (
                SharedString::from("*".repeat(content.chars().count())),
                style.color,
            )
        } else {
            (content, style.color)
        };

        let base_run = TextRun {
            len: display_text.len(),
            font: style.font(),
            color: text_color,
            background_color: None,
            underline: None,
            strikethrough: None,
        };

        let runs = if !is_empty
            && let Some(marked_range) = marked
        {
            let m_start = clamp_char_boundary(&display_text, marked_range.start);
            let m_end = clamp_char_boundary(&display_text, marked_range.end).max(m_start);
            vec![
                TextRun {
                    len: m_start,
                    ..base_run.clone()
                },
                TextRun {
                    len: m_end - m_start,
                    underline: Some(UnderlineStyle {
                        color: Some(theme.brass),
                        thickness: px(1.0),
                        wavy: false,
                    }),
                    ..base_run.clone()
                },
                TextRun {
                    len: display_text.len() - m_end,
                    ..base_run
                },
            ]
            .into_iter()
            .filter(|r| r.len > 0)
            .collect()
        } else {
            vec![base_run]
        };

        let px_size = style.font_size.to_pixels(window.rem_size());
        let line = window
            .text_system()
            .shape_line(display_text, px_size, &runs, None);

        let (selection_quad, cursor_quad) = if is_empty {
            (
                None,
                Some(fill(
                    Bounds::new(
                        point(bounds.left(), bounds.top()),
                        size(px(1.5), bounds.bottom() - bounds.top()),
                    ),
                    theme.brass,
                )),
            )
        } else if selected_range.is_empty() {
            let cursor_x = line.x_for_index(cursor);
            (
                None,
                Some(fill(
                    Bounds::new(
                        point(bounds.left() + cursor_x, bounds.top()),
                        size(px(1.5), bounds.bottom() - bounds.top()),
                    ),
                    theme.brass,
                )),
            )
        } else {
            let sel_start_x = line.x_for_index(selected_range.start);
            let sel_end_x = line.x_for_index(selected_range.end);
            (
                Some(fill(
                    Bounds::from_corners(
                        point(bounds.left() + sel_start_x, bounds.top()),
                        point(bounds.left() + sel_end_x, bounds.bottom()),
                    ),
                    rgba(0xF59E_0B38),
                )),
                None,
            )
        };

        PrepaintState {
            line: Some(line),
            cursor: cursor_quad,
            selection: selection_quad,
        }
    }

    fn paint(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&gpui::InspectorElementId>,
        bounds: Bounds<Pixels>,
        _request_layout: &mut Self::RequestLayoutState,
        prepaint: &mut Self::PrepaintState,
        window: &mut Window,
        cx: &mut App,
    ) {
        let focus_handle = self.input.read(cx).focus_handle.clone();
        window.handle_input(
            &focus_handle,
            ElementInputHandler::new(bounds, self.input.clone()),
            cx,
        );

        if let Some(sel) = prepaint.selection.take() {
            window.paint_quad(sel);
        }

        if let Some(line) = prepaint.line.take() {
            let _ = line.paint(
                bounds.origin,
                window.line_height(),
                gpui::TextAlign::Left,
                None,
                window,
                cx,
            );
            self.input.update(cx, |input, _cx| {
                input.last_layout = Some(line);
                input.last_bounds = Some(bounds);
            });
        }

        if focus_handle.is_focused(window)
            && let Some(cursor) = prepaint.cursor.take()
        {
            window.paint_quad(cursor);
        }
    }
}

impl Render for TextInput {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let focused = self.focus_handle.is_focused(window);
        let t = self.theme;

        div()
            .flex()
            .flex_1()
            .items_center()
            .h(px(28.0))
            .px(px(8.0))
            .bg(t.canvas)
            .border_1()
            .border_color(if focused {
                t.border_focus
            } else {
                t.border_hairline
            })
            .rounded(Theme::radius_control())
            .font_family(FONT_SANS)
            .text_size(px(font_size::BASE))
            .text_color(t.text_primary)
            .key_context(KEY_CONTEXT)
            .track_focus(&self.focus_handle)
            .cursor(CursorStyle::IBeam)
            .on_action(cx.listener(Self::backspace))
            .on_action(cx.listener(Self::delete))
            .on_action(cx.listener(Self::left))
            .on_action(cx.listener(Self::right))
            .on_action(cx.listener(Self::select_left))
            .on_action(cx.listener(Self::select_right))
            .on_action(cx.listener(Self::select_all))
            .on_action(cx.listener(Self::home))
            .on_action(cx.listener(Self::end))
            .on_action(cx.listener(Self::paste))
            .on_action(cx.listener(Self::copy))
            .on_action(cx.listener(Self::cut))
            .on_action(cx.listener(Self::submit))
            .on_action(cx.listener(Self::escape))
            .on_mouse_down(MouseButton::Left, cx.listener(Self::on_mouse_down))
            .on_mouse_up(MouseButton::Left, cx.listener(Self::on_mouse_up))
            .on_mouse_up_out(MouseButton::Left, cx.listener(Self::on_mouse_up))
            .on_mouse_move(cx.listener(Self::on_mouse_move))
            .child(div().w_full().overflow_hidden().child(TextElement {
                input: cx.entity(),
            }))
    }
}

#[cfg(test)]
mod tests {
    use gpui::{ClipboardItem, TestAppContext, VisualTestContext};

    use super::*;

    #[test]
    fn single_line_sanitizer_collapses_crlf_and_lf_and_strips_nul() {
        assert_eq!(
            sanitize_single_line("linha1\r\nlinha2\nlinha3\rlinha4\0"),
            "linha1 linha2 linha3 linha4"
        );
        assert_eq!(sanitize_single_line("ação coração café"), "ação coração café");
    }

    #[test]
    fn clamp_char_boundary_never_splits_multibyte_chars() {
        let s = "ação"; // 'a'(1) 'ç'(2) 'ã'(2) 'o'(1) => len 6
        assert_eq!(clamp_char_boundary(s, 0), 0);
        assert_eq!(clamp_char_boundary(s, 1), 1);
        assert_eq!(clamp_char_boundary(s, 2), 1); // mid-'ç'
        assert_eq!(clamp_char_boundary(s, 3), 3);
        assert_eq!(clamp_char_boundary(s, 4), 3); // mid-'ã'
        assert_eq!(clamp_char_boundary(s, 99), 6);
    }

    #[gpui::test]
    async fn ptbr_multibyte_utf16_ime_selection_and_clipboard(cx: &mut TestAppContext) {
        cx.update(register_text_input_keybindings);

        let window = cx
            .update(|cx| {
                cx.open_window(gpui::WindowOptions::default(), |_window, cx| {
                    cx.new(|cx| TextInput::new("Buscar...", cx))
                })
            })
            .await
            .expect("open test window");

        let mut cx = VisualTestContext::from_window(window.into(), cx);
        let input = window.root(&mut cx).expect("root TextInput");

        // 1. Insert PT-BR multibyte text + 4-byte emoji (2 UTF-16 code units)
        input.update_in(&mut cx, |inp, window, cx| {
            inp.replace_text_in_range(None, "ação café 🔍", window, cx);
            assert_eq!(inp.text(), "ação café 🔍");
            // UTF-16 length: "ação café " (10 BMP chars) + "🔍" (2 UTF-16 units) = 12
            assert_eq!(inp.text_length_utf16(window, cx), Some(12));

            let mut actual = None;
            // Range 0..4 in UTF-16 = "ação" (6 UTF-8 bytes)
            let extracted = inp.text_for_range(0..4, &mut actual, window, cx);
            assert_eq!(extracted.as_deref(), Some("ação"));
            assert_eq!(actual, Some(0..4));

            // Range 5..9 in UTF-16 = "café"
            let extracted2 = inp.text_for_range(5..9, &mut actual, window, cx);
            assert_eq!(extracted2.as_deref(), Some("café"));
            assert_eq!(actual, Some(5..9));
        });

        // 2. Cursor movement + backspace + delete across multibyte graphemes
        input.update_in(&mut cx, |inp, window, cx| {
            // Cursor is at end (after 🔍). Backspace deletes whole 4-byte emoji cleanly.
            inp.backspace(&Backspace, window, cx);
            assert_eq!(inp.text(), "ação café ");

            // Move left across ' ' and 'é', then delete 'é'
            inp.left(&Left, window, cx);
            inp.left(&Left, window, cx);
            inp.delete(&Delete, window, cx);
            assert_eq!(inp.text(), "ação caf ");

            // Move home, select right 4 graphemes ("ação"), overwrite with "coração"
            inp.home(&Home, window, cx);
            for _ in 0..4 {
                inp.select_right(&SelectRight, window, cx);
            }
            inp.replace_text_in_range(None, "coração", window, cx);
            assert_eq!(inp.text(), "coração caf ");
        });

        // 3. IME / dead-key composition lifecycle (`replace_and_mark_text_in_range` -> `marked_text_range` -> commit / `unmark_text`)
        input.update_in(&mut cx, |inp, window, cx| {
            inp.clear(window, cx);
            inp.replace_text_in_range(None, "ma", window, cx);
            // Dead key '~' starts composition at UTF-16 offset 2
            inp.replace_and_mark_text_in_range(None, "~", None, window, cx);
            assert_eq!(inp.text(), "ma~");
            assert_eq!(inp.marked_text_range(window, cx), Some(2..3));

            // Pressing 'a' commits 'ã' replacing the marked range
            inp.replace_text_in_range(None, "ã", window, cx);
            assert_eq!(inp.text(), "maã");
            assert_eq!(inp.marked_text_range(window, cx), None);

            // Start another composition and cancel via unmark_text
            inp.replace_and_mark_text_in_range(None, "´", None, window, cx);
            assert_eq!(inp.marked_text_range(window, cx), Some(3..4));
            inp.unmark_text(window, cx);
            assert_eq!(inp.marked_text_range(window, cx), None);
        });

        // 4. Paste sanitizes multi-line clipboard content into single line
        cx.update(|_window, app| {
            app.write_to_clipboard(ClipboardItem::new_string(
                "referência\r\nvisual\ncom ç".to_owned(),
            ));
        });
        input.update_in(&mut cx, |inp, window, cx| {
            inp.select_all(&SelectAll, window, cx);
            inp.paste(&Paste, window, cx);
            assert_eq!(inp.text(), "referência visual com ç");
        });
    }
}
