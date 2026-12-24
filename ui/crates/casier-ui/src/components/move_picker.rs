//! Modal picker for `POST /v1/items/{id}/move` (category correction + `routing_feedback`
//! and optional rename preserving the real file extension).

use std::path::Path;
use std::sync::Arc;

use casier_protocol::{CategoryMeta, ItemDetail, MoveRequest};
use gpui::{Context, Entity, EventEmitter, Subscription, Window, div, prelude::*, px};
use uuid::Uuid;

use crate::bridge::DaemonBridge;
use crate::components::{TextInput, TextInputEvent};
use crate::i18n;
use crate::state::NavEntity;
use crate::theme::{FONT_MONO, FONT_SANS, Theme, font_size, tabular_nums};

/// Events emitted by [`MovePicker`].
#[derive(Debug, Clone)]
pub enum MovePickerEvent {
    /// Item was successfully moved (and `routing_feedback` recorded by `casierd`).
    Moved {
        item: Box<ItemDetail>,
        category_folder: String,
    },
    /// User pressed `Escape` inside the rename input (routed to shell `Esc` hierarchy).
    EscapePressed,
    /// User explicitly closed the modal via button or backdrop click.
    Cancelled,
}

/// Target item snapshot loaded when opening [`MovePicker`].
#[derive(Debug, Clone)]
pub struct MovePickerTarget {
    pub item_id: Uuid,
    pub title: String,
    pub current_category: Option<String>,
    pub original_filename: Option<String>,
    pub original_ext: Option<String>,
}

/// Validates and normalizes an optional rename string into the stem expected by
/// `casierd`'s `POST /v1/items/{id}/move` (which automatically appends the real file extension).
///
/// - Empty / whitespace-only input returns `Ok(None)` (keep existing filename).
/// - Rejects path separators (`/`, `\`) and `..` traversal segments.
/// - Strips a trailing `.{original_ext}` (case-insensitive) when typed by the user so `casierd`
///   never produces doubled suffixes like `foo_png.png`.
pub fn normalize_rename_preserving_ext(
    raw_input: &str,
    original_ext: Option<&str>,
) -> Result<Option<String>, String> {
    let trimmed = raw_input.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if trimmed.contains('/') || trimmed.contains('\\') || trimmed.contains("..") {
        return Err("Nome inválido: não use barras (`/`, `\\`) nem `..`.".to_owned());
    }
    let clean_ext = original_ext
        .map(|e| e.trim().trim_start_matches('.'))
        .filter(|e| !e.is_empty());

    let Some(ext) = clean_ext else {
        return Ok(Some(trimmed.to_owned()));
    };

    let suffix = format!(".{ext}");
    let stem = if trimmed.len() >= suffix.len()
        && trimmed[trimmed.len() - suffix.len()..].eq_ignore_ascii_case(&suffix)
    {
        &trimmed[..trimmed.len() - suffix.len()]
    } else {
        trimmed
    };
    let stem = stem.trim_end_matches('.');
    if stem.is_empty() {
        return Err("Informe um nome válido antes da extensão.".to_owned());
    }
    Ok(Some(stem.to_owned()))
}

/// Formats the final filename preview (`<stem>.<ext>`) shown in [`MovePicker`].
#[must_use]
pub fn preview_filename_preserving_ext(stem: &str, original_ext: Option<&str>) -> String {
    match original_ext
        .map(|e| e.trim().trim_start_matches('.'))
        .filter(|e| !e.is_empty())
    {
        Some(ext) => format!("{stem}.{ext}"),
        None => stem.to_owned(),
    }
}

/// Extracts a clean lowercase extension from an optional explicit `ext` or filename.
#[must_use]
pub fn infer_extension(explicit_ext: Option<&str>, filename: Option<&str>) -> Option<String> {
    if let Some(ext) = explicit_ext {
        let clean = ext.trim().trim_start_matches('.');
        if !clean.is_empty() {
            return Some(clean.to_ascii_lowercase());
        }
    }
    filename
        .and_then(|name| Path::new(name).extension().and_then(|e| e.to_str()))
        .map(str::trim)
        .filter(|e| !e.is_empty())
        .map(str::to_ascii_lowercase)
}

/// Modal dialog letting the user pick a target category from `/v1/meta` and optional rename.
pub struct MovePicker {
    nav: Entity<NavEntity>,
    bridge: Option<Arc<DaemonBridge>>,
    rename_input: Entity<TextInput>,
    target: Option<MovePickerTarget>,
    selected_category: Option<String>,
    in_flight: bool,
    error: Option<String>,
    theme: Theme,
    _subs: Vec<Subscription>,
}

impl EventEmitter<MovePickerEvent> for MovePicker {}

impl MovePicker {
    /// Creates a new [`MovePicker`] modal controller.
    pub fn new(
        nav: Entity<NavEntity>,
        bridge: Option<Arc<DaemonBridge>>,
        cx: &mut Context<Self>,
    ) -> Self {
        let rename_input = cx.new(|cx| {
            TextInput::new(
                i18n::strings(nav.read(cx).locale).move_rename_placeholder,
                cx,
            )
        });

        let mut subs = Vec::new();
        subs.push(cx.observe(&nav, |this, nav, cx| {
            let ph = i18n::strings(nav.read(cx).locale).move_rename_placeholder;
            this.rename_input.update(cx, |inp, cx| inp.set_placeholder(ph, cx));
            cx.notify();
        }));
        subs.push(cx.subscribe(
            &rename_input,
            |this, _input, event: &TextInputEvent, cx| match event {
                TextInputEvent::Changed(_) => {
                    if this.error.is_some() {
                        this.error = None;
                        cx.notify();
                    }
                }
                TextInputEvent::Submitted(_) => {
                    this.submit(cx);
                }
                TextInputEvent::Escaped => {
                    cx.emit(MovePickerEvent::EscapePressed);
                }
            },
        ));

        Self {
            nav,
            bridge,
            rename_input,
            target: None,
            selected_category: None,
            in_flight: false,
            error: None,
            theme: Theme::archival_dark(),
            _subs: subs,
        }
    }

    /// Exposes the optional rename [`TextInput`] handle (for focus/tests).
    #[must_use]
    pub fn rename_input(&self) -> Entity<TextInput> {
        self.rename_input.clone()
    }

    /// Returns whether a move request is currently in-flight.
    #[must_use]
    pub const fn is_in_flight(&self) -> bool {
        self.in_flight
    }

    /// Configures the picker for `target`, pre-selecting the current or first category.
    pub fn open_for(
        &mut self,
        target: MovePickerTarget,
        window: Option<&Window>,
        cx: &mut Context<Self>,
    ) {
        let default_cat = target.current_category.clone().or_else(|| {
            self.nav
                .read(cx)
                .categories
                .first()
                .map(|c| c.slug.clone())
        });
        self.target = Some(target);
        self.selected_category = default_cat;
        self.in_flight = false;
        self.error = None;
        if let Some(win) = window {
            self.rename_input.update(cx, |inp, cx| inp.clear(win, cx));
        }
        cx.notify();
    }

    /// Clears transient state when closed.
    pub fn reset(&mut self, cx: &mut Context<Self>) {
        self.target = None;
        self.in_flight = false;
        self.error = None;
        cx.notify();
    }

    /// Submits `POST /v1/items/{id}/move` with in-flight deduplication.
    pub fn submit(&mut self, cx: &mut Context<Self>) {
        if self.in_flight {
            return;
        }
        let Some(target) = self.target.clone() else {
            return;
        };
        let Some(category_slug) = self.selected_category.clone() else {
            self.error = Some("Selecione uma pasta de destino.".to_owned());
            cx.notify();
            return;
        };

        let raw_rename = self.rename_input.read(cx).text().to_owned();
        let new_filename =
            match normalize_rename_preserving_ext(&raw_rename, target.original_ext.as_deref()) {
                Ok(name) => name,
                Err(err) => {
                    self.error = Some(err);
                    cx.notify();
                    return;
                }
            };

        let Some(bridge) = self.bridge.clone() else {
            self.error = Some("casierd offline — não é possível mover o item agora.".to_owned());
            cx.notify();
            return;
        };

        let category_folder = self
            .nav
            .read(cx)
            .categories
            .iter()
            .find(|c| c.slug == category_slug)
            .map_or_else(|| category_slug.clone(), |c| c.folder.clone());

        self.in_flight = true;
        self.error = None;
        cx.notify();

        let req = MoveRequest {
            category_slug,
            new_filename,
            reason: Some("ui_move_picker".to_owned()),
        };
        let rx = bridge.move_item(target.item_id, req);
        cx.spawn(async move |this, cx| {
            let outcome = rx
                .recv()
                .await
                .unwrap_or_else(|_| Err("canal do casierd encerrado".to_owned()));
            let _ = this.update(cx, |picker, cx| {
                picker.in_flight = false;
                match outcome {
                    Ok(resp) => {
                        picker.error = None;
                        picker.target = None;
                        cx.emit(MovePickerEvent::Moved {
                            item: Box::new(resp.item),
                            category_folder,
                        });
                    }
                    Err(err) => {
                        picker.error = Some(err);
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn render_category_row(
        &self,
        cat: &CategoryMeta,
        is_selected: bool,
        is_current: bool,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let t = self.theme;
        let slug = cat.slug.clone();
        div()
            .id(gpui::SharedString::from(format!("move-cat-{slug}")))
            .w_full()
            .flex_shrink_0()
            .px(px(10.0))
            .py(px(7.0))
            .bg(if is_selected { t.brass_subtle } else { t.card })
            .border_1()
            .border_color(if is_selected {
                t.brass
            } else {
                t.border_hairline
            })
            .rounded(Theme::radius_control())
            .flex()
            .flex_row()
            .items_center()
            .justify_between()
            .gap(px(8.0))
            .overflow_hidden()
            .hover(|s| s.bg(t.hover))
            .on_click(cx.listener(move |this, _, _, cx| {
                if !this.in_flight {
                    this.selected_category = Some(slug.clone());
                    this.error = None;
                    cx.notify();
                }
            }))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .overflow_hidden()
                    .flex()
                    .flex_col()
                    .gap(px(2.0))
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap(px(6.0))
                            .child(
                                div()
                                    .font_family(FONT_SANS)
                                    .text_size(px(font_size::BASE))
                                    .font_weight(gpui::FontWeight::MEDIUM)
                                    .text_color(if is_selected {
                                        t.brass
                                    } else {
                                        t.text_primary
                                    })
                                    .child(cat.folder.clone()),
                            )
                            .when(is_current, |el| {
                                el.child(
                                    div()
                                        .px(px(4.0))
                                        .py(px(1.0))
                                        .bg(t.rail)
                                        .border_1()
                                        .border_color(t.border_hairline)
                                        .rounded(Theme::radius_control())
                                        .font_family(FONT_MONO)
                                        .text_size(px(9.0))
                                        .text_color(t.text_muted)
                                        .child(i18n::strings(self.nav.read(cx).locale).move_current_badge),
                                )
                            }),
                    )
                    .when(!cat.description.trim().is_empty(), |el| {
                        el.child(
                            div()
                                .min_w_0()
                                .overflow_hidden()
                                .text_ellipsis()
                                .whitespace_nowrap()
                                .text_size(px(font_size::XS))
                                .text_color(t.text_muted)
                                .child(cat.description.clone()),
                        )
                    }),
            )
            .child(
                div()
                    .flex_shrink_0()
                    .font_family(FONT_MONO)
                    .text_size(px(font_size::XS))
                    .text_color(t.text_muted)
                    .font_features(tabular_nums())
                    .child(cat.count.to_string()),
            )
    }
}

impl Render for MovePicker {
    #[allow(clippy::too_many_lines)]
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let t = self.theme;
        let categories = self.nav.read(cx).categories.clone();
        let target = self.target.clone();
        let selected_slug = self.selected_category.clone();
        let in_flight = self.in_flight;

        let rename_preview = target.as_ref().and_then(|tgt| {
            let raw = self.rename_input.read(cx).text();
            normalize_rename_preserving_ext(raw, tgt.original_ext.as_deref())
                .ok()
                .flatten()
                .map(|stem| preview_filename_preserving_ext(&stem, tgt.original_ext.as_deref()))
        });

        let mut cat_list = div()
            .id("move-picker-cat-scroll")
            .w_full()
            .when(categories.len() > 5, |el| el.h(px(300.0)))
            .max_h(px(300.0))
            .overflow_y_scroll()
            .pr(px(2.0))
            .flex()
            .flex_col()
            .gap(px(4.0));

        if categories.is_empty() {
            cat_list = cat_list.child(
                div()
                    .p(px(10.0))
                    .bg(t.card)
                    .border_1()
                    .border_color(t.border_hairline)
                    .rounded(Theme::radius_control())
                    .text_size(px(font_size::SM))
                    .text_color(t.text_muted)
                    .child(i18n::strings(self.nav.read(cx).locale).move_no_categories),
            );
        } else {
            for cat in &categories {
                let is_selected = selected_slug.as_deref() == Some(cat.slug.as_str());
                let is_current = target
                    .as_ref()
                    .and_then(|tgt| tgt.current_category.as_deref())
                    == Some(cat.slug.as_str());
                cat_list =
                    cat_list.child(self.render_category_row(cat, is_selected, is_current, cx));
            }
        }

        div()
            .id("move-picker-backdrop")
            .absolute()
            .inset_0()
            .occlude()
            .bg(gpui::rgba(0x0909_0bcc))
            .flex()
            .items_center()
            .justify_center()
            .on_scroll(|_, _, cx| cx.stop_propagation())
            .on_click(cx.listener(|this, _, _, cx| {
                if !this.in_flight {
                    cx.emit(MovePickerEvent::Cancelled);
                }
            }))
            .child(
                div()
                    .id("move-picker-dialog")
                    .w(px(480.0))
                    .p(px(16.0))
                    .bg(t.elevated)
                    .border_1()
                    .border_color(t.border_strong)
                    .rounded(Theme::radius_panel())
                    .flex()
                    .flex_col()
                    .gap(px(12.0))
                    .on_click(|_, _, cx| cx.stop_propagation())
                    // Header
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .justify_between()
                            .pb(px(8.0))
                            .border_b_1()
                            .border_color(t.border_hairline)
                            .child(
                                div()
                                    .flex()
                                    .flex_col()
                                    .gap(px(2.0))
                                    .child(
                                        div()
                                            .font_family(FONT_MONO)
                                            .text_size(px(font_size::XS))
                                            .font_weight(gpui::FontWeight::SEMIBOLD)
                                            .text_color(t.brass)
                                            .child(i18n::strings(self.nav.read(cx).locale).move_title),
                                    )
                                    .when_some(target.as_ref(), |el, tgt| {
                                        el.child(
                                            div()
                                                .text_size(px(font_size::SM))
                                                .text_color(t.text_secondary)
                                                .child(tgt.title.clone()),
                                        )
                                    }),
                            )
                            .child(
                                div()
                                    .id("move-picker-close")
                                    .px(px(6.0))
                                    .py(px(2.0))
                                    .bg(t.card)
                                    .border_1()
                                    .border_color(t.border_hairline)
                                    .rounded(Theme::radius_control())
                                    .font_family(FONT_MONO)
                                    .text_size(px(font_size::XS))
                                    .text_color(t.text_secondary)
                                    .hover(|s| s.bg(t.hover))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        if !this.in_flight {
                                            cx.emit(MovePickerEvent::Cancelled);
                                        }
                                    }))
                                    .child("Esc"),
                            ),
                    )
                    // Category list
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(6.0))
                            .child(
                                div()
                                    .font_family(FONT_MONO)
                                    .text_size(px(font_size::XS))
                                    .text_color(t.text_muted)
                                    .child(i18n::strings(self.nav.read(cx).locale).move_dest_label),
                            )
                            .child(cat_list),
                    )
                    // Optional rename preserving extension
                    .when(
                        target
                            .as_ref()
                            .is_some_and(|tgt| tgt.original_filename.is_some()),
                        |el| {
                            let s = i18n::strings(self.nav.read(cx).locale);
                            let ext_hint = target
                                .as_ref()
                                .and_then(|tgt| tgt.original_ext.as_deref())
                                .map_or_else(
                                    || s.move_rename_label.to_owned(),
                                    |ext| format!("{} (.{ext})", s.move_rename_label),
                                );
                            el.child(
                                div()
                                    .flex()
                                    .flex_col()
                                    .gap(px(5.0))
                                    .child(
                                        div()
                                            .font_family(FONT_MONO)
                                            .text_size(px(font_size::XS))
                                            .text_color(t.text_muted)
                                            .child(ext_hint),
                                    )
                                    .child(
                                        div()
                                            .px(px(10.0))
                                            .py(px(6.0))
                                            .bg(t.card)
                                            .border_1()
                                            .border_color(t.border_hairline)
                                            .rounded(Theme::radius_control())
                                            .child(self.rename_input.clone()),
                                    )
                                    .when_some(rename_preview, |el, preview| {
                                        el.child(
                                            div()
                                                .font_family(FONT_MONO)
                                                .text_size(px(font_size::XS))
                                                .text_color(t.text_secondary)
                                                .child(format!(
                                                    "{} {preview}",
                                                    i18n::strings(self.nav.read(cx).locale)
                                                        .move_final_file_prefix
                                                )),
                                        )
                                    }),
                            )
                        },
                    )
                    // Inline error
                    .when_some(self.error.as_ref(), |el, err| {
                        el.child(
                            div()
                                .px(px(10.0))
                                .py(px(6.0))
                                .bg(t.card)
                                .border_1()
                                .border_color(t.status_error)
                                .rounded(Theme::radius_control())
                                .text_size(px(font_size::XS))
                                .text_color(t.status_error)
                                .child(err.clone()),
                        )
                    })
                    // Footer actions
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .justify_end()
                            .gap(px(8.0))
                            .pt(px(4.0))
                            .child(
                                div()
                                    .id("move-picker-cancel")
                                    .px(px(12.0))
                                    .py(px(6.0))
                                    .bg(t.card)
                                    .border_1()
                                    .border_color(t.border_hairline)
                                    .rounded(Theme::radius_control())
                                    .text_size(px(font_size::SM))
                                    .text_color(t.text_secondary)
                                    .hover(|s| s.bg(t.hover))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        if !this.in_flight {
                                            cx.emit(MovePickerEvent::Cancelled);
                                        }
                                    }))
                                    .child(i18n::strings(self.nav.read(cx).locale).move_cancel),
                            )
                            .child(
                                div()
                                    .id("move-picker-confirm")
                                    .px(px(14.0))
                                    .py(px(6.0))
                                    .bg(if in_flight { t.card } else { t.brass })
                                    .border_1()
                                    .border_color(if in_flight {
                                        t.border_strong
                                    } else {
                                        t.brass
                                    })
                                    .rounded(Theme::radius_control())
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_size(px(font_size::SM))
                                    .text_color(if in_flight {
                                        t.text_muted
                                    } else {
                                        t.text_inverse
                                    })
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.submit(cx);
                                    }))
                                    .child(if in_flight {
                                        i18n::strings(self.nav.read(cx).locale).move_applying
                                    } else {
                                        i18n::strings(self.nav.read(cx).locale).move_apply
                                    }),
                            ),
                    ),
            )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_rename_preserves_real_extension_and_rejects_traversal() {
        assert_eq!(normalize_rename_preserving_ext("   ", Some("png")), Ok(None));
        assert_eq!(
            normalize_rename_preserving_ext("banner_final", Some("png")),
            Ok(Some("banner_final".to_owned()))
        );
        assert_eq!(
            normalize_rename_preserving_ext("banner_final.PNG", Some("png")),
            Ok(Some("banner_final".to_owned()))
        );
        assert_eq!(
            preview_filename_preserving_ext("banner_final", Some("png")),
            "banner_final.png"
        );
        assert_eq!(
            normalize_rename_preserving_ext("nota_sem_ext", None),
            Ok(Some("nota_sem_ext".to_owned()))
        );
        assert!(normalize_rename_preserving_ext("../escape", Some("png")).is_err());
        assert!(normalize_rename_preserving_ext("sub/file", Some("png")).is_err());
        assert!(normalize_rename_preserving_ext(".png", Some("png")).is_err());
    }
}
