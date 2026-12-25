//! Fixed-height Swiss Brutalism file-explorer cards (Mosaic `S | M | L`) and detailed list rows (`108px`).
//!
//! Mosaic cards maximize visual thumbnail area (~75–81% of card height) with a crisp 2-line
//! explorer footer (1-line name + compact metadata). Full AI descriptions and clickable tag chips
//! live in Detailed List mode, `InspectorView`, and `QuickLookModal`.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use casier_protocol::{
    BundleArchetype, BundleChildEntry, BundleChildKind, ItemKind, ItemStatus, SearchMatchSource,
    UiLocale,
};
use gpui::{
    AnyElement, ClickEvent, Context, ExternalDragPayload, FileDragPaths, Modifiers, MouseButton,
    MouseDownEvent, ObjectFit, Pixels, Point, RenderImage, SharedString, Window, div, img,
    prelude::*, px,
};
use uuid::Uuid;

use crate::i18n;
use crate::state::{CatalogEntry, MosaicDensity, calibrate_search_score_pct};
use crate::theme::{FONT_MONO, FONT_SANS, Theme, font_size, tabular_nums};
use crate::thumbs::ThumbLookup;

/// Default outer height of a Mosaic card (`Medium` density, pixels).
pub const CARD_HEIGHT: f32 = 236.0;

/// Fixed uniform outer height of every row in `GridView` Detailed List mode (pixels, incl. gap).
pub const LIST_ROW_HEIGHT: f32 = 108.0;

/// Pixel distance threshold after drag initiation before starting native Wayland `start_drag`
/// so Hyprland workspace switches carry the drag without needing to leave the window border.
pub const WAYLAND_DRAG_PROMOTE_THRESHOLD_PX: f32 = 6.0;

/// Outbound drag payload carrying real on-disk paths (`Copy`-only on Wayland via patched `gpui_platform_linux`).
#[derive(Debug, Clone)]
pub struct DragPathsPayload {
    /// `(path, is_dir)` pairs offered to external applications via `text/uri-list`.
    pub entries: Vec<(PathBuf, bool)>,
    /// Compact label displayed on the in-window drag chip.
    pub label: String,
    /// Optional ready `32×32` thumbnail preview for the compact drag chip.
    pub thumb: Option<Arc<RenderImage>>,
    /// Active UI locale for `"N files"` / `"N arquivos"` multi-select badge.
    pub locale: UiLocale,
    /// Pointer position captured when GPUI initiated the drag (populated inside `on_drag`).
    pub start_position: Arc<Mutex<Option<Point<Pixels>>>>,
    /// `true` once `gpui_platform_linux::start_wayland_copy_file_drag` has taken over the drag.
    pub native_started: Arc<AtomicBool>,
}

impl DragPathsPayload {
    /// Constructs a fresh drag payload ready to track its 6px Wayland promotion threshold.
    #[must_use]
    pub fn new(
        entries: Vec<(PathBuf, bool)>,
        label: String,
        thumb: Option<Arc<RenderImage>>,
        locale: UiLocale,
    ) -> Self {
        Self {
            entries,
            label,
            thumb,
            locale,
            start_position: Arc::new(Mutex::new(None)),
            native_started: Arc::new(AtomicBool::new(false)),
        }
    }
}

/// Returns `true` when `current_pos` has moved at least `threshold_px` away from `start_pos`.
#[must_use]
pub fn exceeds_drag_threshold(
    start_pos: Point<Pixels>,
    current_pos: Point<Pixels>,
    threshold_px: f32,
) -> bool {
    let dx: f32 = (current_pos.x - start_pos.x).into();
    let dy: f32 = (current_pos.y - start_pos.y).into();
    dx.hypot(dy) >= threshold_px
}

/// Promotes an active [`DragPathsPayload`] to native Wayland `wl_data_device.start_drag`
/// (`DndAction::Copy` + `wl_surface` icon) as soon as the pointer crosses the 6px threshold,
/// enabling Hyprland workspace switching mid-drag without leaving the window viewport first.
pub fn maybe_promote_wayland_drag(payload: &DragPathsPayload, current_pos: Point<Pixels>) -> bool {
    if payload.entries.is_empty() || payload.native_started.load(Ordering::Acquire) {
        return false;
    }
    let start_pos = {
        let mut guard = payload
            .start_position
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        *guard.get_or_insert(current_pos)
    };
    if !exceeds_drag_threshold(start_pos, current_pos, WAYLAND_DRAG_PROMOTE_THRESHOLD_PX) {
        return false;
    }
    if payload.native_started.swap(true, Ordering::AcqRel) {
        return false;
    }
    let started = gpui_platform_linux::start_wayland_copy_file_drag(payload.entries.clone());
    if !started {
        payload.native_started.store(false, Ordering::Release);
    }
    started
}

/// Fixed-dimension `220×44px` Swiss Brutalism drag chip (never stretched/squashed by
/// `AvailableSpace::min_size()`). Automatically hides itself once native Wayland `wl_surface`
/// drag icon takes over.
struct DragGhostView {
    label: String,
    count: usize,
    thumb: Option<Arc<RenderImage>>,
    locale: UiLocale,
    native_started: Arc<AtomicBool>,
    theme: Theme,
}

impl gpui::Render for DragGhostView {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        if self.native_started.load(Ordering::Acquire) {
            return div().w(px(1.0)).h(px(1.0)).into_any_element();
        }
        let t = self.theme;
        let s = i18n::strings(self.locale);
        let badge_text = if self.count > 1 {
            Some(format!("{} {}", self.count, s.bundle_files_unit))
        } else {
            None
        };

        let thumb_el: AnyElement = if let Some(ref image) = self.thumb {
            img(image.clone())
                .size_full()
                .object_fit(ObjectFit::Cover)
                .into_any_element()
        } else {
            div()
                .size_full()
                .flex()
                .items_center()
                .justify_center()
                .font_family(FONT_MONO)
                .text_size(px(9.0))
                .font_weight(gpui::FontWeight::SEMIBOLD)
                .text_color(t.brass)
                .child(if self.count > 1 {
                    format!("+{}", self.count)
                } else {
                    "FILE".to_owned()
                })
                .into_any_element()
        };

        div()
            .w(px(220.0))
            .h(px(44.0))
            .px(px(6.0))
            .bg(t.elevated)
            .border_1()
            .border_color(t.brass)
            .rounded(Theme::radius_panel())
            .overflow_hidden()
            .flex()
            .flex_row()
            .items_center()
            .gap(px(8.0))
            .child(
                div()
                    .w(px(32.0))
                    .h(px(32.0))
                    .flex_shrink_0()
                    .bg(t.canvas)
                    .border_1()
                    .border_color(t.border_hairline)
                    .rounded(Theme::radius_control())
                    .overflow_hidden()
                    .child(thumb_el),
            )
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .overflow_hidden()
                    .text_ellipsis()
                    .whitespace_nowrap()
                    .font_family(FONT_SANS)
                    .text_size(px(font_size::XS))
                    .font_weight(gpui::FontWeight::MEDIUM)
                    .text_color(t.text_primary)
                    .child(truncate_chars(&self.label, 26)),
            )
            .when_some(badge_text, |el, badge| {
                el.child(
                    div()
                        .flex_shrink_0()
                        .px(px(5.0))
                        .py(px(2.0))
                        .bg(t.brass_subtle)
                        .border_1()
                        .border_color(t.brass)
                        .rounded(Theme::radius_control())
                        .font_family(FONT_MONO)
                        .text_size(px(9.0))
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(t.brass)
                        .font_features(tabular_nums())
                        .child(badge),
                )
            })
            .into_any_element()
    }
}

fn attach_outbound_drag(
    el: gpui::Stateful<gpui::Div>,
    drag_paths: Vec<(PathBuf, bool)>,
    drag_label: String,
    drag_thumb: Option<Arc<RenderImage>>,
    locale: UiLocale,
    theme: &Theme,
) -> gpui::Stateful<gpui::Div> {
    if drag_paths.is_empty() {
        return el;
    }
    let theme = *theme;
    let payload = DragPathsPayload::new(drag_paths, drag_label, drag_thumb, locale);
    el.on_drag(payload, move |p: &DragPathsPayload, _, window, cx| {
        let mut guard = p
            .start_position
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        *guard = Some(window.mouse_position());
        cx.new(|_| DragGhostView {
            label: p.label.clone(),
            count: p.entries.len(),
            thumb: p.thumb.clone(),
            locale: p.locale,
            native_started: p.native_started.clone(),
            theme,
        })
    })
    .external_drag_payload(|p: &DragPathsPayload, _, _| {
        if p.entries.is_empty() || p.native_started.load(Ordering::Acquire) {
            None
        } else {
            Some(ExternalDragPayload::Files(FileDragPaths::new(
                p.entries.iter().cloned(),
            )))
        }
    })
}

/// Callbacks wired from `GridView` into catalog cards and list rows.
pub struct CardCallbacks<S, A, C, T> {
    pub on_select: S,
    pub on_activate: A,
    pub on_context_menu: C,
    pub on_tag_click: T,
}

/// Callbacks wired from `GridView` into bundle drill-down child cards/rows.
pub struct BundleChildCallbacks<S, A, C> {
    pub on_select: S,
    pub on_activate: A,
    pub on_context_menu: C,
}

/// Renders a clean, media-first file-explorer Mosaic card at `density` (`S | M | L`).
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
pub fn render_item_card<V, S, A, C, T>(
    entry: &CatalogEntry,
    _category_label: &str,
    selected: bool,
    density: MosaicDensity,
    thumb: ThumbLookup<Arc<RenderImage>>,
    drag_paths: Vec<(PathBuf, bool)>,
    theme: &Theme,
    locale: UiLocale,
    callbacks: CardCallbacks<S, A, C, T>,
    cx: &mut Context<V>,
) -> AnyElement
where
    V: 'static,
    S: Fn(&mut V, Uuid, Modifiers, &mut Context<V>) + 'static,
    A: Fn(&mut V, Uuid, &mut Context<V>) + 'static,
    C: Fn(&mut V, Uuid, Point<Pixels>, &mut Context<V>) + 'static,
    T: Fn(&mut V, String, &mut Context<V>) + Clone + 'static,
{
    let item_id = entry.item.id;
    let t = *theme;
    let card_id = SharedString::from(format!("item-card-{item_id}"));
    let CardCallbacks {
        on_select,
        on_activate,
        on_context_menu,
        on_tag_click: _,
    } = callbacks;

    let drag_thumb = match &thumb {
        ThumbLookup::Ready(img) => Some(img.clone()),
        _ => None,
    };
    let stage_h = density.stage_height();
    let card_h = density.card_height();
    let stage = if entry.is_media_card() {
        render_media_stage(entry, thumb, stage_h, &t, locale).into_any_element()
    } else if entry.item.kind == ItemKind::Bundle {
        render_bundle_folder_stage(entry, stage_h, &t, locale).into_any_element()
    } else {
        render_typographic_stage(entry, stage_h, &t, locale).into_any_element()
    };

    let footer = render_explorer_mosaic_footer(entry, &t, locale);
    let drag_label = item_display_name(entry).to_owned();

    let card = div()
        .id(card_id)
        .flex_1()
        .min_w_0()
        .h(px(card_h))
        .flex()
        .flex_col()
        .overflow_hidden()
        .bg(t.card)
        .border_1()
        .border_color(if selected {
            t.border_accent
        } else {
            t.border_hairline
        })
        .rounded(Theme::radius_panel())
        .hover(move |s| {
            s.bg(t.hover).border_color(if selected {
                t.brass_hover
            } else {
                t.border_strong
            })
        })
        .on_click(cx.listener(move |this, ev: &ClickEvent, _, cx| {
            on_select(this, item_id, ev.modifiers(), cx);
            if ev.click_count() >= 2 && !ev.modifiers().control && !ev.modifiers().shift {
                on_activate(this, item_id, cx);
            }
        }))
        .on_mouse_down(
            MouseButton::Right,
            cx.listener(move |this, ev: &MouseDownEvent, _, cx| {
                cx.stop_propagation();
                on_context_menu(this, item_id, ev.position, cx);
            }),
        );

    let card = attach_outbound_drag(card, drag_paths, drag_label, drag_thumb, locale, &t);
    card.child(stage).child(footer).into_any_element()
}

/// Renders a fixed-height detailed list row showing thumbnail, title, up to 2 lines of AI
/// description, clickable tag chips, readable category, VLM confidence, size/origin,
/// right-click context menu, and Copy-only outbound drag.
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
pub fn render_item_list_row<V, S, A, C, T>(
    entry: &CatalogEntry,
    category_label: &str,
    selected: bool,
    thumb: ThumbLookup<Arc<RenderImage>>,
    drag_paths: Vec<(PathBuf, bool)>,
    theme: &Theme,
    locale: UiLocale,
    callbacks: CardCallbacks<S, A, C, T>,
    cx: &mut Context<V>,
) -> AnyElement
where
    V: 'static,
    S: Fn(&mut V, Uuid, Modifiers, &mut Context<V>) + 'static,
    A: Fn(&mut V, Uuid, &mut Context<V>) + 'static,
    C: Fn(&mut V, Uuid, Point<Pixels>, &mut Context<V>) + 'static,
    T: Fn(&mut V, String, &mut Context<V>) + Clone + 'static,
{
    let item_id = entry.item.id;
    let t = *theme;
    let s = i18n::strings(locale);
    let CardCallbacks {
        on_select,
        on_activate,
        on_context_menu,
        on_tag_click,
    } = callbacks;

    let display_name = item_display_name(entry);
    let summary_text = item_summary_text(entry);
    let sidecar_badge = entry.sidecar_badge();
    let status_badge = status_chip(entry.item.status, locale);

    let ext_label = match entry.item.kind {
        ItemKind::Link => "LINK".to_owned(),
        ItemKind::Note => match locale {
            UiLocale::En => "NOTE".to_owned(),
            UiLocale::PtBr => "NOTA".to_owned(),
        },
        ItemKind::Event => "ICS".to_owned(),
        ItemKind::Bundle => s.bundle_badge_prefix.to_owned(),
        ItemKind::File => entry
            .file
            .as_ref()
            .and_then(|f| f.ext.as_deref())
            .unwrap_or("FILE")
            .to_ascii_uppercase(),
    };

    let drag_thumb = match &thumb {
        ThumbLookup::Ready(img) => Some(img.clone()),
        _ => None,
    };
    let thumb_box = if entry.is_media_card() {
        match thumb {
            ThumbLookup::Ready(render_img) => img(render_img)
                .size_full()
                .object_fit(ObjectFit::Cover)
                .into_any_element(),
            ThumbLookup::Loading => div()
                .size_full()
                .flex()
                .items_center()
                .justify_center()
                .font_family(FONT_MONO)
                .text_size(px(10.0))
                .text_color(t.text_muted)
                .child(format!("{ext_label}…"))
                .into_any_element(),
            ThumbLookup::Missing => div()
                .size_full()
                .flex()
                .items_center()
                .justify_center()
                .font_family(FONT_MONO)
                .text_size(px(font_size::XS))
                .text_color(t.text_muted)
                .child(ext_label.clone())
                .into_any_element(),
        }
    } else {
        div()
            .size_full()
            .flex()
            .items_center()
            .justify_center()
            .font_family(FONT_MONO)
            .text_size(px(font_size::XS))
            .text_color(t.text_secondary)
            .child(ext_label.clone())
            .into_any_element()
    };

    let meta_size = match entry.file.as_ref() {
        Some(f) => format!("{} · {ext_label}", format_bytes(f.size_bytes)),
        None => ext_label,
    };
    let origin = entry
        .item
        .origin_domain
        .as_deref()
        .map_or_else(|| "local".to_owned(), str::to_owned);
    let conf_text = entry
        .item
        .ai_confidence
        .map(|c| format!("AI {:.0}%", (c * 100.0).clamp(0.0, 100.0)));

    let tags_row = render_clickable_tag_chips(item_id, "list", &entry.tags, 5, &t, on_tag_click, cx);

    let drag_label = display_name.to_owned();
    let row_card = div()
        .id(SharedString::from(format!("item-list-row-{item_id}")))
        .size_full()
        .px(px(10.0))
        .py(px(8.0))
        .bg(t.card)
        .border_1()
        .border_color(if selected {
            t.border_accent
        } else {
            t.border_hairline
        })
        .rounded(Theme::radius_panel())
        .flex()
        .flex_row()
        .items_center()
        .gap(px(12.0))
        .overflow_hidden()
        .hover(move |s| {
            s.bg(t.hover).border_color(if selected {
                t.brass_hover
            } else {
                t.border_strong
            })
        })
        .on_click(cx.listener(move |this, ev: &ClickEvent, _, cx| {
            on_select(this, item_id, ev.modifiers(), cx);
            if ev.click_count() >= 2 && !ev.modifiers().control && !ev.modifiers().shift {
                on_activate(this, item_id, cx);
            }
        }))
        .on_mouse_down(
            MouseButton::Right,
            cx.listener(move |this, ev: &MouseDownEvent, _, cx| {
                cx.stop_propagation();
                on_context_menu(this, item_id, ev.position, cx);
            }),
        );

    let row_card = attach_outbound_drag(row_card, drag_paths, drag_label, drag_thumb, locale, &t);

    div()
        .w_full()
        .h(px(LIST_ROW_HEIGHT))
        .pb(px(8.0))
        .child(
            row_card
                // Thumbnail stage
                .child(
                    div()
                        .w(px(96.0))
                        .h(px(82.0))
                        .flex_shrink_0()
                        .bg(t.canvas)
                        .border_1()
                        .border_color(t.border_hairline)
                        .rounded(Theme::radius_control())
                        .overflow_hidden()
                        .child(thumb_box),
                )
                // Center: title + 2-line description + clickable tags
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .h_full()
                        .flex()
                        .flex_col()
                        .justify_between()
                        .overflow_hidden()
                        // Row 1: title + badges
                        .child(
                            div()
                                .flex()
                                .flex_row()
                                .items_center()
                                .gap(px(6.0))
                                .overflow_hidden()
                                .child(
                                    div()
                                        .min_w_0()
                                        .overflow_hidden()
                                        .whitespace_nowrap()
                                        .font_family(FONT_SANS)
                                        .text_size(px(font_size::BASE))
                                        .font_weight(gpui::FontWeight::MEDIUM)
                                        .text_color(t.text_primary)
                                        .child(truncate_chars(display_name, 72)),
                                )
                                .when(entry.item.pinned, |el| {
                                    el.child(
                                        div()
                                            .px(px(4.0))
                                            .py(px(1.0))
                                            .bg(t.brass_subtle)
                                            .border_1()
                                            .border_color(t.brass)
                                            .rounded(Theme::radius_control())
                                            .font_family(FONT_MONO)
                                            .text_size(px(9.0))
                                            .text_color(t.brass)
                                            .child("PIN"),
                                    )
                                })
                                .when_some(sidecar_badge, |el, badge| {
                                    el.child(
                                        div()
                                            .px(px(5.0))
                                            .py(px(1.0))
                                            .bg(t.chrome)
                                            .border_1()
                                            .border_color(t.border_strong)
                                            .rounded(Theme::radius_control())
                                            .font_family(FONT_MONO)
                                            .text_size(px(9.0))
                                            .text_color(t.text_secondary)
                                            .child(badge),
                                    )
                                })
                                .when_some(status_badge, |el, (label, is_error)| {
                                    el.child(
                                        div()
                                            .px(px(5.0))
                                            .py(px(1.0))
                                            .bg(t.chrome)
                                            .border_1()
                                            .border_color(if is_error {
                                                t.status_error
                                            } else {
                                                t.brass
                                            })
                                            .rounded(Theme::radius_control())
                                            .font_family(FONT_MONO)
                                            .text_size(px(9.0))
                                            .text_color(if is_error {
                                                t.status_error
                                            } else {
                                                t.brass
                                            })
                                            .child(label),
                                    )
                                }),
                        )
                        // Row 2: up to 2 lines of AI description
                        .child(
                            div()
                                .w_full()
                                .h(px(30.0))
                                .overflow_hidden()
                                .font_family(FONT_SANS)
                                .text_size(px(font_size::XS))
                                .text_color(if summary_text.is_some() {
                                    t.text_secondary
                                } else {
                                    t.text_muted
                                })
                                .child(
                                    summary_text
                                        .map_or_else(
                                            || s.card_no_description.to_owned(),
                                            |txt| truncate_chars(txt, 175),
                                        ),
                                ),
                        )
                        // Row 3: clickable tag chips
                        .child(tags_row),
                )
                // Right metadata column: category, match/confidence, size & origin
                .child(
                    div()
                        .w(px(196.0))
                        .flex_shrink_0()
                        .h_full()
                        .flex()
                        .flex_col()
                        .items_end()
                        .justify_between()
                        .child(
                            div()
                                .flex()
                                .flex_row()
                                .items_center()
                                .gap(px(4.0))
                                .when_some(entry.match_score, |el, raw| {
                                    el.child(render_match_sources(&entry.match_sources, &t))
                                        .child(render_score_badge(raw, entry.calibrated_pct, &t))
                                })
                                .when(entry.match_score.is_none(), |el| {
                                    el.when_some(conf_text, |el2, conf| {
                                        el2.px(px(5.0))
                                            .py(px(1.0))
                                            .bg(t.rail)
                                            .border_1()
                                            .border_color(t.border_hairline)
                                            .rounded(Theme::radius_control())
                                            .font_family(FONT_MONO)
                                            .text_size(px(10.0))
                                            .text_color(t.text_secondary)
                                            .font_features(tabular_nums())
                                            .child(conf)
                                    })
                                }),
                        )
                        .child(
                            div()
                                .font_family(FONT_SANS)
                                .text_size(px(font_size::XS))
                                .text_color(t.text_primary)
                                .child(truncate_chars(category_label, 28)),
                        )
                        .child(
                            div()
                                .font_family(FONT_MONO)
                                .text_size(px(font_size::XS))
                                .text_color(t.text_muted)
                                .font_features(tabular_nums())
                                .child(format!("{meta_size} · {}", truncate_chars(&origin, 16))),
                        ),
                ),
        )
        .into_any_element()
}

#[allow(clippy::too_many_lines)]
fn render_media_stage(
    entry: &CatalogEntry,
    thumb: ThumbLookup<Arc<RenderImage>>,
    stage_height: f32,
    t: &Theme,
    locale: UiLocale,
) -> impl IntoElement {
    let ext_label = if entry.item.kind == ItemKind::Bundle {
        i18n::strings(locale).bundle_badge_prefix.to_owned()
    } else {
        entry
            .file
            .as_ref()
            .and_then(|f| f.ext.as_deref())
            .unwrap_or("FILE")
            .to_ascii_uppercase()
    };
    let sidecar_badge = entry.sidecar_badge();
    let status_badge = status_chip(entry.item.status, locale);

    let visual_content = match thumb {
        ThumbLookup::Ready(render_img) => img(render_img)
            .size_full()
            .object_fit(ObjectFit::Cover)
            .into_any_element(),
        ThumbLookup::Loading => div()
            .size_full()
            .flex()
            .items_center()
            .justify_center()
            .font_family(FONT_MONO)
            .text_size(px(font_size::XS))
            .text_color(t.text_muted)
            .child(format!("{ext_label} · ..."))
            .into_any_element(),
        ThumbLookup::Missing => div()
            .size_full()
            .flex()
            .items_center()
            .justify_center()
            .font_family(FONT_MONO)
            .text_size(px(font_size::SM))
            .text_color(t.text_muted)
            .child(ext_label)
            .into_any_element(),
    };

    div()
        .relative()
        .w_full()
        .h(px(stage_height))
        .bg(t.canvas)
        .border_b_1()
        .border_color(t.border_hairline)
        .overflow_hidden()
        .child(visual_content)
        // Top-right calibrated match score + sources (ONLY when active search scored this hit).
        .when_some(entry.match_score, |el, score| {
            el.child(
                div()
                    .absolute()
                    .top(px(6.0))
                    .right(px(6.0))
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(4.0))
                    .child(render_match_sources(&entry.match_sources, t))
                    .child(render_score_badge(score, entry.calibrated_pct, t)),
            )
        })
        // Bottom-left sidecar badge (`MP4 + SRT`) and optional workflow status pill.
        .child(
            div()
                .absolute()
                .bottom(px(6.0))
                .left(px(6.0))
                .flex()
                .flex_row()
                .items_center()
                .gap(px(4.0))
                .when_some(sidecar_badge, |el, badge| {
                    el.child(
                        div()
                            .px(px(6.0))
                            .py(px(2.0))
                            .bg(t.chrome)
                            .border_1()
                            .border_color(t.border_strong)
                            .rounded(Theme::radius_control())
                            .font_family(FONT_MONO)
                            .text_size(px(10.0))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(t.text_primary)
                            .child(badge),
                    )
                })
                .when_some(status_badge, |el, (label, is_error)| {
                    el.child(
                        div()
                            .px(px(5.0))
                            .py(px(2.0))
                            .bg(t.chrome)
                            .border_1()
                            .border_color(if is_error { t.status_error } else { t.brass })
                            .rounded(Theme::radius_control())
                            .font_family(FONT_MONO)
                            .text_size(px(10.0))
                            .text_color(if is_error { t.status_error } else { t.brass })
                            .child(label),
                    )
                }),
        )
}

/// Minimalist Swiss Brutalism geometric folder visual for non-media bundles
/// (`app_game`, `project`, `doc_batch`, `audio_batch`, `mixed`) — zero duplicated title/summary.
#[allow(clippy::too_many_lines)]
fn render_bundle_folder_stage(
    entry: &CatalogEntry,
    stage_height: f32,
    t: &Theme,
    locale: UiLocale,
) -> impl IntoElement {
    let s = i18n::strings(locale);
    let arch_code = match entry.bundle_archetype {
        Some(BundleArchetype::AppGame) => "APP / GAME",
        Some(BundleArchetype::Project) => "PROJECT",
        Some(BundleArchetype::DocBatch) => "DOCS",
        Some(BundleArchetype::AudioBatch) => "AUDIO",
        Some(BundleArchetype::MediaPack) => "MEDIA",
        Some(BundleArchetype::Mixed) | None => s.bundle_badge_prefix,
    };
    let count = entry.bundle_file_count.unwrap_or(0);
    let bytes = entry
        .bundle_total_bytes
        .or_else(|| entry.file.as_ref().map(|f| f.size_bytes.max(0).cast_unsigned()))
        .unwrap_or(0);
    let size_label = format_bytes(i64::try_from(bytes).unwrap_or(i64::MAX));
    let status_badge = status_chip(entry.item.status, locale);

    div()
        .relative()
        .w_full()
        .h(px(stage_height))
        .bg(t.rail)
        .border_b_1()
        .border_color(t.border_hairline)
        .flex()
        .flex_col()
        .items_center()
        .justify_center()
        .gap(px(10.0))
        .overflow_hidden()
        .child(
            div()
                .w(px(74.0))
                .flex()
                .flex_col()
                .child(
                    div()
                        .w(px(28.0))
                        .h(px(8.0))
                        .bg(t.elevated)
                        .border_t_1()
                        .border_l_1()
                        .border_r_1()
                        .border_color(t.border_strong)
                        .rounded_t(Theme::radius_control()),
                )
                .child(
                    div()
                        .w_full()
                        .h(px(46.0))
                        .bg(t.card)
                        .border_1()
                        .border_color(t.border_strong)
                        .rounded_b(Theme::radius_panel())
                        .rounded_tr(Theme::radius_control())
                        .flex()
                        .flex_col()
                        .items_center()
                        .justify_center()
                        .gap(px(3.0))
                        .child(div().w(px(26.0)).h(px(2.0)).bg(t.brass))
                        .child(
                            div()
                                .font_family(FONT_MONO)
                                .text_size(px(9.0))
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(t.text_secondary)
                                .child(arch_code),
                        ),
                ),
        )
        .child(
            div()
                .font_family(FONT_MONO)
                .text_size(px(font_size::XS))
                .text_color(t.text_muted)
                .font_features(tabular_nums())
                .child(format!("{count} {} · {size_label}", s.bundle_files_unit)),
        )
        .when_some(entry.match_score, |el, score| {
            el.child(
                div()
                    .absolute()
                    .top(px(6.0))
                    .right(px(6.0))
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(4.0))
                    .child(render_match_sources(&entry.match_sources, t))
                    .child(render_score_badge(score, entry.calibrated_pct, t)),
            )
        })
        .when_some(status_badge, |el, (label, is_error)| {
            el.child(
                div()
                    .absolute()
                    .bottom(px(6.0))
                    .left(px(6.0))
                    .px(px(5.0))
                    .py(px(2.0))
                    .bg(t.chrome)
                    .border_1()
                    .border_color(if is_error { t.status_error } else { t.brass })
                    .rounded(Theme::radius_control())
                    .font_family(FONT_MONO)
                    .text_size(px(10.0))
                    .text_color(if is_error { t.status_error } else { t.brass })
                    .child(label),
            )
        })
}

#[allow(clippy::too_many_lines)]
fn render_typographic_stage(
    entry: &CatalogEntry,
    stage_height: f32,
    t: &Theme,
    locale: UiLocale,
) -> impl IntoElement {
    let s = i18n::strings(locale);
    let kind_label = match entry.item.kind {
        ItemKind::Link => "LINK".to_owned(),
        ItemKind::Note => match locale {
            UiLocale::En => "NOTE".to_owned(),
            UiLocale::PtBr => "NOTA".to_owned(),
        },
        ItemKind::Event => match locale {
            UiLocale::En => "EVENT .ICS".to_owned(),
            UiLocale::PtBr => "EVENTO .ICS".to_owned(),
        },
        ItemKind::Bundle => s.bundle_badge_prefix.to_owned(),
        ItemKind::File => entry
            .file
            .as_ref()
            .and_then(|f| f.ext.as_deref())
            .unwrap_or("FILE")
            .to_owned(),
    }
    .to_ascii_uppercase();

    let excerpt = item_summary_text(entry).unwrap_or(s.card_no_description);
    let excerpt_short = truncate_chars(excerpt, 96);

    div()
        .w_full()
        .h(px(stage_height))
        .p(px(12.0))
        .bg(t.rail)
        .border_b_1()
        .border_color(t.border_hairline)
        .flex()
        .flex_col()
        .justify_between()
        .overflow_hidden()
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .justify_between()
                .gap(px(6.0))
                .child(
                    div()
                        .px(px(5.0))
                        .py(px(2.0))
                        .bg(t.card)
                        .border_1()
                        .border_color(t.border_hairline)
                        .rounded(Theme::radius_control())
                        .font_family(FONT_MONO)
                        .text_size(px(10.0))
                        .text_color(t.text_secondary)
                        .child(kind_label),
                )
                .when_some(entry.match_score, |el, score| {
                    el.child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap(px(4.0))
                            .child(render_match_sources(&entry.match_sources, t))
                            .child(render_score_badge(score, entry.calibrated_pct, t)),
                    )
                }),
        )
        .child(
            div()
                .flex_1()
                .pt(px(8.0))
                .overflow_hidden()
                .font_family(FONT_SANS)
                .text_size(px(font_size::XS))
                .text_color(t.text_secondary)
                .child(excerpt_short),
        )
}

/// Clean 2-line file-explorer footer for Mosaic mode (1-line name + compact metadata only).
fn render_explorer_mosaic_footer(entry: &CatalogEntry, t: &Theme, locale: UiLocale) -> AnyElement {
    let s = i18n::strings(locale);
    let display_name = item_display_name(entry).to_owned();
    let meta_line = match entry.item.kind {
        ItemKind::Bundle => {
            let count = entry.bundle_file_count.unwrap_or(0);
            let bytes = entry
                .bundle_total_bytes
                .or_else(|| entry.file.as_ref().map(|f| f.size_bytes.max(0).cast_unsigned()))
                .unwrap_or(0);
            format!(
                "{} · {count} · {}",
                s.bundle_badge_prefix,
                format_bytes(i64::try_from(bytes).unwrap_or(i64::MAX))
            )
        }
        ItemKind::File => entry.file.as_ref().map_or_else(
            || "FILE".to_owned(),
            |f| {
                let ext = f
                    .ext
                    .as_deref()
                    .unwrap_or("FILE")
                    .to_ascii_uppercase();
                format!("{ext} · {}", format_bytes(f.size_bytes))
            },
        ),
        ItemKind::Link => entry.item.origin_domain.as_deref().map_or_else(
            || "LINK".to_owned(),
            |dom| format!("LINK · {}", truncate_chars(dom, 22)),
        ),
        ItemKind::Note => match locale {
            UiLocale::En => "NOTE".to_owned(),
            UiLocale::PtBr => "NOTA".to_owned(),
        },
        ItemKind::Event => "ICS".to_owned(),
    };

    div()
        .flex_1()
        .px(px(9.0))
        .py(px(6.0))
        .flex()
        .flex_col()
        .justify_center()
        .gap(px(2.0))
        .overflow_hidden()
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .justify_between()
                .gap(px(5.0))
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .overflow_hidden()
                        .text_ellipsis()
                        .whitespace_nowrap()
                        .font_family(FONT_SANS)
                        .text_size(px(font_size::SM))
                        .font_weight(gpui::FontWeight::MEDIUM)
                        .text_color(t.text_primary)
                        .child(display_name),
                )
                .when(entry.item.pinned, |el| {
                    el.child(
                        div()
                            .flex_shrink_0()
                            .px(px(4.0))
                            .py(px(1.0))
                            .bg(t.brass_subtle)
                            .border_1()
                            .border_color(t.brass)
                            .rounded(Theme::radius_control())
                            .font_family(FONT_MONO)
                            .text_size(px(8.0))
                            .text_color(t.brass)
                            .child("PIN"),
                    )
                }),
        )
        .child(
            div()
                .min_w_0()
                .overflow_hidden()
                .text_ellipsis()
                .whitespace_nowrap()
                .font_family(FONT_MONO)
                .text_size(px(10.0))
                .text_color(t.text_muted)
                .font_features(tabular_nums())
                .child(meta_line),
        )
        .into_any_element()
}

/// Renders a single Mosaic card for a child entry inside a browsed bundle folder.
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
pub fn render_bundle_child_card<V, S, A, C>(
    child: &BundleChildEntry,
    selected: bool,
    density: MosaicDensity,
    thumb: ThumbLookup<Arc<RenderImage>>,
    drag_paths: Vec<(PathBuf, bool)>,
    theme: &Theme,
    locale: UiLocale,
    callbacks: BundleChildCallbacks<S, A, C>,
    cx: &mut Context<V>,
) -> AnyElement
where
    V: 'static,
    S: Fn(&mut V, String, Modifiers, &mut Context<V>) + 'static,
    A: Fn(&mut V, BundleChildEntry, &mut Context<V>) + 'static,
    C: Fn(&mut V, BundleChildEntry, Point<Pixels>, &mut Context<V>) + 'static,
{
    let t = *theme;
    let s = i18n::strings(locale);
    let rel_select = child.rel_path.clone();
    let child_activate = child.clone();
    let child_ctx = child.clone();
    let card_id = SharedString::from(format!("bundle-child-card-{}", child.rel_path));
    let BundleChildCallbacks {
        on_select,
        on_activate,
        on_context_menu,
    } = callbacks;

    let stage_h = density.stage_height();
    let card_h = density.card_height();
    let ext_label = if child.is_dir {
        s.bundle_folder_label.to_owned()
    } else {
        child
            .ext
            .as_deref()
            .unwrap_or("FILE")
            .to_ascii_uppercase()
    };

    let drag_thumb = match &thumb {
        ThumbLookup::Ready(img) => Some(img.clone()),
        _ => None,
    };
    let stage: AnyElement = if child.is_dir {
        div()
            .w_full()
            .h(px(stage_h))
            .bg(t.rail)
            .border_b_1()
            .border_color(t.border_hairline)
            .flex()
            .flex_col()
            .items_center()
            .justify_center()
            .child(
                div()
                    .w(px(68.0))
                    .flex()
                    .flex_col()
                    .child(
                        div()
                            .w(px(26.0))
                            .h(px(7.0))
                            .bg(t.elevated)
                            .border_t_1()
                            .border_l_1()
                            .border_r_1()
                            .border_color(t.border_strong)
                            .rounded_t(Theme::radius_control()),
                    )
                    .child(
                        div()
                            .w_full()
                            .h(px(42.0))
                            .bg(t.card)
                            .border_1()
                            .border_color(t.border_strong)
                            .rounded_b(Theme::radius_panel())
                            .rounded_tr(Theme::radius_control())
                            .flex()
                            .items_center()
                            .justify_center()
                            .child(div().w(px(22.0)).h(px(2.0)).bg(t.brass)),
                    ),
            )
            .into_any_element()
    } else if matches!(child.kind, BundleChildKind::Image | BundleChildKind::Video) {
        let visual = match thumb {
            ThumbLookup::Ready(render_img) => img(render_img)
                .size_full()
                .object_fit(ObjectFit::Cover)
                .into_any_element(),
            ThumbLookup::Loading => div()
                .size_full()
                .flex()
                .items_center()
                .justify_center()
                .font_family(FONT_MONO)
                .text_size(px(font_size::XS))
                .text_color(t.text_muted)
                .child(format!("{ext_label} · ..."))
                .into_any_element(),
            ThumbLookup::Missing => div()
                .size_full()
                .flex()
                .items_center()
                .justify_center()
                .font_family(FONT_MONO)
                .text_size(px(font_size::SM))
                .text_color(t.text_muted)
                .child(ext_label.clone())
                .into_any_element(),
        };
        div()
            .w_full()
            .h(px(stage_h))
            .bg(t.canvas)
            .border_b_1()
            .border_color(t.border_hairline)
            .overflow_hidden()
            .child(visual)
            .into_any_element()
    } else {
        div()
            .w_full()
            .h(px(stage_h))
            .bg(t.rail)
            .border_b_1()
            .border_color(t.border_hairline)
            .flex()
            .items_center()
            .justify_center()
            .child(
                div()
                    .px(px(10.0))
                    .py(px(5.0))
                    .bg(t.card)
                    .border_1()
                    .border_color(t.border_strong)
                    .rounded(Theme::radius_control())
                    .font_family(FONT_MONO)
                    .text_size(px(font_size::SM))
                    .text_color(t.text_secondary)
                    .child(ext_label.clone()),
            )
            .into_any_element()
    };

    let meta_line = if child.is_dir {
        s.bundle_folder_label.to_owned()
    } else {
        format!(
            "{ext_label} · {}",
            format_bytes(i64::try_from(child.size_bytes).unwrap_or(i64::MAX))
        )
    };

    let drag_label = child.name.clone();
    let card = div()
        .id(card_id)
        .flex_1()
        .min_w_0()
        .h(px(card_h))
        .flex()
        .flex_col()
        .overflow_hidden()
        .bg(t.card)
        .border_1()
        .border_color(if selected {
            t.border_accent
        } else {
            t.border_hairline
        })
        .rounded(Theme::radius_panel())
        .hover(move |s| {
            s.bg(t.hover).border_color(if selected {
                t.brass_hover
            } else {
                t.border_strong
            })
        })
        .on_click(cx.listener(move |this, ev: &ClickEvent, _, cx| {
            on_select(this, rel_select.clone(), ev.modifiers(), cx);
            if ev.click_count() >= 2 && !ev.modifiers().control && !ev.modifiers().shift {
                on_activate(this, child_activate.clone(), cx);
            }
        }))
        .on_mouse_down(
            MouseButton::Right,
            cx.listener(move |this, ev: &MouseDownEvent, _, cx| {
                cx.stop_propagation();
                on_context_menu(this, child_ctx.clone(), ev.position, cx);
            }),
        );

    let card = attach_outbound_drag(card, drag_paths, drag_label, drag_thumb, locale, &t);

    card.child(stage)
        .child(
            div()
                .flex_1()
                .px(px(9.0))
                .py(px(6.0))
                .flex()
                .flex_col()
                .justify_center()
                .gap(px(2.0))
                .overflow_hidden()
                .child(
                    div()
                        .min_w_0()
                        .overflow_hidden()
                        .text_ellipsis()
                        .whitespace_nowrap()
                        .font_family(FONT_SANS)
                        .text_size(px(font_size::SM))
                        .font_weight(gpui::FontWeight::MEDIUM)
                        .text_color(t.text_primary)
                        .child(child.name.clone()),
                )
                .child(
                    div()
                        .min_w_0()
                        .overflow_hidden()
                        .text_ellipsis()
                        .whitespace_nowrap()
                        .font_family(FONT_MONO)
                        .text_size(px(10.0))
                        .text_color(t.text_muted)
                        .font_features(tabular_nums())
                        .child(meta_line),
                ),
        )
        .into_any_element()
}

/// Renders a compact list row for a child entry inside a browsed bundle folder.
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
pub fn render_bundle_child_list_row<V, S, A, C>(
    child: &BundleChildEntry,
    selected: bool,
    thumb: ThumbLookup<Arc<RenderImage>>,
    drag_paths: Vec<(PathBuf, bool)>,
    theme: &Theme,
    locale: UiLocale,
    callbacks: BundleChildCallbacks<S, A, C>,
    cx: &mut Context<V>,
) -> AnyElement
where
    V: 'static,
    S: Fn(&mut V, String, Modifiers, &mut Context<V>) + 'static,
    A: Fn(&mut V, BundleChildEntry, &mut Context<V>) + 'static,
    C: Fn(&mut V, BundleChildEntry, Point<Pixels>, &mut Context<V>) + 'static,
{
    let t = *theme;
    let s = i18n::strings(locale);
    let rel_select = child.rel_path.clone();
    let child_activate = child.clone();
    let child_ctx = child.clone();
    let row_id = SharedString::from(format!("bundle-child-row-{}", child.rel_path));
    let BundleChildCallbacks {
        on_select,
        on_activate,
        on_context_menu,
    } = callbacks;
    let ext_label = if child.is_dir {
        s.bundle_folder_label.to_owned()
    } else {
        child
            .ext
            .as_deref()
            .unwrap_or("FILE")
            .to_ascii_uppercase()
    };

    let drag_thumb = match &thumb {
        ThumbLookup::Ready(img) => Some(img.clone()),
        _ => None,
    };
    let thumb_el: AnyElement =
        if matches!(child.kind, BundleChildKind::Image | BundleChildKind::Video) {
            match thumb {
                ThumbLookup::Ready(render_img) => img(render_img)
                    .size_full()
                    .object_fit(ObjectFit::Cover)
                    .into_any_element(),
                _ => div()
                    .size_full()
                    .flex()
                    .items_center()
                    .justify_center()
                    .font_family(FONT_MONO)
                    .text_size(px(10.0))
                    .text_color(t.text_muted)
                    .child(ext_label.clone())
                    .into_any_element(),
            }
        } else {
            div()
                .size_full()
                .flex()
                .items_center()
                .justify_center()
                .font_family(FONT_MONO)
                .text_size(px(10.0))
                .text_color(if child.is_dir { t.brass } else { t.text_muted })
                .child(ext_label.clone())
                .into_any_element()
        };

    let drag_label = child.name.clone();
    let row = div()
        .id(row_id)
        .w_full()
        .h(px(64.0))
        .px(px(10.0))
        .py(px(6.0))
        .bg(t.card)
        .border_1()
        .border_color(if selected {
            t.border_accent
        } else {
            t.border_hairline
        })
        .rounded(Theme::radius_panel())
        .flex()
        .flex_row()
        .items_center()
        .gap(px(12.0))
        .hover(move |s| {
            s.bg(t.hover).border_color(if selected {
                t.brass_hover
            } else {
                t.border_strong
            })
        })
        .on_click(cx.listener(move |this, ev: &ClickEvent, _, cx| {
            on_select(this, rel_select.clone(), ev.modifiers(), cx);
            if ev.click_count() >= 2 && !ev.modifiers().control && !ev.modifiers().shift {
                on_activate(this, child_activate.clone(), cx);
            }
        }))
        .on_mouse_down(
            MouseButton::Right,
            cx.listener(move |this, ev: &MouseDownEvent, _, cx| {
                cx.stop_propagation();
                on_context_menu(this, child_ctx.clone(), ev.position, cx);
            }),
        );

    let row = attach_outbound_drag(row, drag_paths, drag_label, drag_thumb, locale, &t);

    div()
        .w_full()
        .h(px(72.0))
        .pb(px(8.0))
        .child(
            row.child(
                div()
                    .w(px(52.0))
                    .h(px(50.0))
                    .flex_shrink_0()
                    .bg(t.canvas)
                    .border_1()
                    .border_color(t.border_hairline)
                    .rounded(Theme::radius_control())
                    .overflow_hidden()
                    .child(thumb_el),
            )
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .flex()
                    .flex_col()
                    .gap(px(2.0))
                    .child(
                        div()
                            .min_w_0()
                            .overflow_hidden()
                            .text_ellipsis()
                            .whitespace_nowrap()
                            .font_family(FONT_SANS)
                            .text_size(px(font_size::BASE))
                            .font_weight(gpui::FontWeight::MEDIUM)
                            .text_color(t.text_primary)
                            .child(child.name.clone()),
                    )
                    .child(
                        div()
                            .font_family(FONT_MONO)
                            .text_size(px(10.0))
                            .text_color(t.text_muted)
                            .child(child.rel_path.clone()),
                    ),
            )
            .child(
                div()
                    .flex_shrink_0()
                    .font_family(FONT_MONO)
                    .text_size(px(font_size::XS))
                    .text_color(t.text_muted)
                    .font_features(tabular_nums())
                    .child(if child.is_dir {
                        s.bundle_folder_label.to_owned()
                    } else {
                        format!(
                            "{ext_label} · {}",
                            format_bytes(i64::try_from(child.size_bytes).unwrap_or(i64::MAX))
                        )
                    }),
            ),
        )
        .into_any_element()
}

fn render_clickable_tag_chips<V, T>(
    item_id: Uuid,
    scope: &'static str,
    tags: &[String],
    max_visible: usize,
    t: &Theme,
    on_tag_click: T,
    cx: &mut Context<V>,
) -> AnyElement
where
    V: 'static,
    T: Fn(&mut V, String, &mut Context<V>) + Clone + 'static,
{
    let theme = *t;
    let mut row = div()
        .w_full()
        .h(px(20.0))
        .flex()
        .flex_row()
        .items_center()
        .gap(px(4.0))
        .overflow_hidden();

    if tags.is_empty() {
        return row.into_any_element();
    }

    for (idx, tag) in tags.iter().take(max_visible).enumerate() {
        let slug = tag.clone();
        let cb = on_tag_click.clone();
        row = row.child(
            div()
                .id(SharedString::from(format!("tag-{scope}-{item_id}-{idx}")))
                .px(px(5.0))
                .py(px(1.0))
                .bg(theme.rail)
                .border_1()
                .border_color(theme.border_hairline)
                .rounded(Theme::radius_control())
                .font_family(FONT_MONO)
                .text_size(px(9.5))
                .text_color(theme.text_secondary)
                .hover(move |s| {
                    s.bg(theme.hover)
                        .border_color(theme.brass)
                        .text_color(theme.brass)
                })
                .on_click(cx.listener(move |this, _, _, cx| {
                    cx.stop_propagation();
                    cb(this, slug.clone(), cx);
                }))
                .child(format!("#{}", truncate_chars(tag, 16))),
        );
    }

    if tags.len() > max_visible {
        let extra = tags.len() - max_visible;
        row = row.child(
            div()
                .px(px(4.0))
                .py(px(1.0))
                .font_family(FONT_MONO)
                .text_size(px(9.5))
                .text_color(theme.text_muted)
                .font_features(tabular_nums())
                .child(format!("+{extra}")),
        );
    }

    row.into_any_element()
}

/// Discreet dark calibrated match pill (`#09090B` / `1px #3F3F46` border, `#F59E0B` text ONLY on
/// top matches `>= 85%`) preserving the 97% achromatic Swiss Brutalism palette.
fn render_score_badge(raw: f32, calibrated_pct: Option<u8>, t: &Theme) -> impl IntoElement {
    let pct = calibrated_pct.unwrap_or_else(|| calibrate_search_score_pct(raw, raw));
    let is_top_match = pct >= 85;
    div()
        .px(px(6.0))
        .py(px(2.0))
        .bg(gpui::rgba(0x0909_0BE6))
        .border_1()
        .border_color(t.border_strong)
        .rounded(Theme::radius_control())
        .font_family(FONT_MONO)
        .text_size(px(10.0))
        .font_weight(gpui::FontWeight::SEMIBOLD)
        .text_color(if is_top_match {
            t.brass
        } else {
            t.text_secondary
        })
        .font_features(tabular_nums())
        .child(format!("{pct}%"))
}

fn render_match_sources(sources: &[SearchMatchSource], t: &Theme) -> impl IntoElement {
    let label = sources
        .iter()
        .map(|s| s.as_str())
        .collect::<Vec<_>>()
        .join("+");
    div().when(!label.is_empty(), |el| {
        el.px(px(5.0))
            .py(px(2.0))
            .bg(gpui::rgba(0x0909_0BE6))
            .border_1()
            .border_color(t.border_hairline)
            .rounded(Theme::radius_control())
            .font_family(FONT_MONO)
            .text_size(px(10.0))
            .text_color(t.text_muted)
            .child(label)
    })
}

fn item_display_name(entry: &CatalogEntry) -> &str {
    entry
        .file
        .as_ref()
        .and_then(|f| {
            std::path::Path::new(&f.current_path)
                .file_name()
                .and_then(|n| n.to_str())
                .filter(|s| !s.is_empty())
        })
        .unwrap_or(&entry.item.title)
}

fn item_summary_text(entry: &CatalogEntry) -> Option<&str> {
    entry
        .summary_snippet
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            let s = entry.item.summary.trim();
            (!s.is_empty()).then_some(s)
        })
        .or_else(|| {
            entry
                .snippet
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
        })
        .or_else(|| {
            let b = entry.item.body_text.trim();
            (!b.is_empty()).then_some(b)
        })
}

const fn status_chip(status: ItemStatus, locale: UiLocale) -> Option<(&'static str, bool)> {
    let s = i18n::strings(locale);
    match status {
        ItemStatus::Cooling => Some((s.badge_cooling, false)),
        ItemStatus::NeedsReview => Some((s.badge_review, false)),
        ItemStatus::Duplicate => Some((s.badge_duplicate, true)),
        ItemStatus::Missing => Some((s.badge_missing, true)),
        ItemStatus::Stabilizing | ItemStatus::QueuedVlm => Some((s.badge_processing, false)),
        ItemStatus::Archived | ItemStatus::Ignored => None,
    }
}

/// Formats byte sizes compactly for card metadata (`tabular-nums`).
#[must_use]
pub fn format_bytes(bytes: i64) -> String {
    let b = u64::try_from(bytes).unwrap_or(0);
    #[allow(clippy::cast_precision_loss)]
    let bf = b as f64;
    if b >= 1_073_741_824 {
        format!("{:.1} GB", bf / 1_073_741_824.0)
    } else if b >= 1_048_576 {
        format!("{:.1} MB", bf / 1_048_576.0)
    } else if b >= 1024 {
        format!("{:.0} KB", bf / 1024.0)
    } else {
        format!("{b} B")
    }
}

fn truncate_chars(input: &str, max_chars: usize) -> String {
    let trimmed = input.trim();
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_owned();
    }
    let mut out: String = trimmed.chars().take(max_chars.saturating_sub(1)).collect();
    out.push('…');
    out
}
