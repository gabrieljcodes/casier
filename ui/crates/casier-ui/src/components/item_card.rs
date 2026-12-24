//! Fixed-height Swiss Brutalism typed cards (Mosaic `284px`) and detailed list rows (`104px`).
//!
//! Both media cards (`.webp` thumbnail + sidecar badge like `MP4 + SRT`) and typographic cards
//! (`link`, `note`, `event`, or non-visual files) share the exact same outer height so
//! `uniform_list` rows never jitter or trigger reflow.

use std::sync::Arc;

use casier_protocol::{ItemKind, ItemStatus, SearchMatchSource, UiLocale};
use gpui::{
    AnyElement, ClickEvent, Context, ObjectFit, RenderImage, SharedString, div, img, prelude::*,
    px,
};
use uuid::Uuid;

use crate::i18n;
use crate::state::{CatalogEntry, calibrate_search_score_pct};
use crate::theme::{FONT_MONO, FONT_SANS, Theme, font_size, tabular_nums};
use crate::thumbs::ThumbLookup;

/// Fixed uniform outer height of every card in `GridView` Mosaic mode (pixels).
pub const CARD_HEIGHT: f32 = 284.0;

/// Fixed uniform outer height of every row in `GridView` Detailed List mode (pixels, incl. gap).
pub const LIST_ROW_HEIGHT: f32 = 108.0;

/// Fixed top visual / typographic stage height inside every mosaic card (pixels).
const CARD_STAGE_HEIGHT: f32 = 158.0;

/// Callbacks wired from `GridView` into cards and list rows.
pub struct CardCallbacks<S, Q, T> {
    pub on_select: S,
    pub on_quick_look: Q,
    pub on_tag_click: T,
}

/// Renders a single fixed-height typed card (media or typographic) with clickable tag chips,
/// readable category label, calibrated match pill, and double-click Quick Look trigger.
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
pub fn render_item_card<V, S, Q, T>(
    entry: &CatalogEntry,
    category_label: &str,
    selected: bool,
    thumb: ThumbLookup<Arc<RenderImage>>,
    theme: &Theme,
    locale: UiLocale,
    callbacks: CardCallbacks<S, Q, T>,
    cx: &mut Context<V>,
) -> AnyElement
where
    V: 'static,
    S: Fn(&mut V, Uuid, &mut Context<V>) + 'static,
    Q: Fn(&mut V, Uuid, &mut Context<V>) + 'static,
    T: Fn(&mut V, String, &mut Context<V>) + Clone + 'static,
{
    let item_id = entry.item.id;
    let t = *theme;
    let card_id = SharedString::from(format!("item-card-{item_id}"));
    let CardCallbacks {
        on_select,
        on_quick_look,
        on_tag_click,
    } = callbacks;

    let stage = if entry.is_media_card() {
        render_media_stage(entry, thumb, &t, locale).into_any_element()
    } else {
        render_typographic_stage(entry, &t, locale).into_any_element()
    };

    let footer = render_card_footer(entry, category_label, &t, on_tag_click, cx);

    div()
        .id(card_id)
        .flex_1()
        .min_w_0()
        .h(px(CARD_HEIGHT))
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
            on_select(this, item_id, cx);
            if ev.click_count() >= 2 {
                on_quick_look(this, item_id, cx);
            }
        }))
        .child(stage)
        .child(footer)
        .into_any_element()
}

/// Renders a fixed-height detailed list row showing thumbnail, title, up to 2 lines of AI
/// description, clickable tag chips, readable category, VLM confidence, and size/origin.
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
pub fn render_item_list_row<V, S, Q, T>(
    entry: &CatalogEntry,
    category_label: &str,
    selected: bool,
    thumb: ThumbLookup<Arc<RenderImage>>,
    theme: &Theme,
    locale: UiLocale,
    callbacks: CardCallbacks<S, Q, T>,
    cx: &mut Context<V>,
) -> AnyElement
where
    V: 'static,
    S: Fn(&mut V, Uuid, &mut Context<V>) + 'static,
    Q: Fn(&mut V, Uuid, &mut Context<V>) + 'static,
    T: Fn(&mut V, String, &mut Context<V>) + Clone + 'static,
{
    let item_id = entry.item.id;
    let t = *theme;
    let s = i18n::strings(locale);
    let CardCallbacks {
        on_select,
        on_quick_look,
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

    div()
        .w_full()
        .h(px(LIST_ROW_HEIGHT))
        .pb(px(8.0))
        .child(
            div()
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
                    on_select(this, item_id, cx);
                    if ev.click_count() >= 2 {
                        on_quick_look(this, item_id, cx);
                    }
                }))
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

fn render_media_stage(
    entry: &CatalogEntry,
    thumb: ThumbLookup<Arc<RenderImage>>,
    t: &Theme,
    locale: UiLocale,
) -> impl IntoElement {
    let ext_label = entry
        .file
        .as_ref()
        .and_then(|f| f.ext.as_deref())
        .unwrap_or("FILE")
        .to_ascii_uppercase();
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
        .h(px(CARD_STAGE_HEIGHT))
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

#[allow(clippy::too_many_lines)]
fn render_typographic_stage(
    entry: &CatalogEntry,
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
        ItemKind::Bundle => {
            let count = entry.bundle_file_count.unwrap_or(0);
            let bytes = entry
                .bundle_total_bytes
                .or_else(|| entry.file.as_ref().map(|f| f.size_bytes.max(0).cast_unsigned()))
                .unwrap_or(0);
            format!(
                "{} · {count} {} · {}",
                s.bundle_badge_prefix,
                s.bundle_files_unit,
                format_bytes(i64::try_from(bytes).unwrap_or(i64::MAX))
            )
        }
        ItemKind::File => entry
            .file
            .as_ref()
            .and_then(|f| f.ext.as_deref())
            .unwrap_or("FILE")
            .to_owned(),
    }
    .to_ascii_uppercase();

    let excerpt = item_summary_text(entry).unwrap_or(s.card_no_description);
    let excerpt_short = truncate_chars(excerpt, 128);
    let title_short = truncate_chars(&entry.item.title, 64);

    div()
        .w_full()
        .h(px(CARD_STAGE_HEIGHT))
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
                .flex()
                .flex_col()
                .gap(px(4.0))
                .overflow_hidden()
                .child(
                    div()
                        .font_family(FONT_SANS)
                        .text_size(px(font_size::MD))
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(t.text_primary)
                        .child(title_short),
                )
                .child(
                    div()
                        .font_family(FONT_SANS)
                        .text_size(px(font_size::SM))
                        .text_color(t.text_secondary)
                        .child(excerpt_short),
                ),
        )
}

#[allow(clippy::too_many_lines)]
fn render_card_footer<V, T>(
    entry: &CatalogEntry,
    category_label: &str,
    t: &Theme,
    on_tag_click: T,
    cx: &mut Context<V>,
) -> AnyElement
where
    V: 'static,
    T: Fn(&mut V, String, &mut Context<V>) + Clone + 'static,
{
    let display_name = truncate_chars(item_display_name(entry), 32);
    let summary_line = item_summary_text(entry).map(|s| truncate_chars(s, 48));

    let meta_right = match entry.file.as_ref() {
        Some(f) => {
            let ext = f
                .ext
                .as_deref()
                .unwrap_or("bin")
                .to_ascii_uppercase();
            format!("{} · {ext}", format_bytes(f.size_bytes))
        }
        None => entry.item.kind.as_str().to_ascii_uppercase(),
    };

    let tags_row = render_clickable_tag_chips(
        entry.item.id,
        "card",
        &entry.tags,
        2,
        t,
        on_tag_click,
        cx,
    );

    div()
        .flex_1()
        .px(px(10.0))
        .py(px(7.0))
        .flex()
        .flex_col()
        .justify_between()
        .overflow_hidden()
        // Row 1: Name + PIN
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .justify_between()
                .gap(px(6.0))
                .child(
                    div()
                        .min_w_0()
                        .overflow_hidden()
                        .whitespace_nowrap()
                        .font_family(FONT_SANS)
                        .text_size(px(font_size::BASE))
                        .font_weight(gpui::FontWeight::MEDIUM)
                        .text_color(t.text_primary)
                        .child(display_name),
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
                }),
        )
        // Row 2: 1-line truncated AI summary when present (or origin fallback)
        .child(
            div()
                .w_full()
                .h(px(16.0))
                .overflow_hidden()
                .whitespace_nowrap()
                .font_family(FONT_SANS)
                .text_size(px(font_size::XS))
                .text_color(if summary_line.is_some() {
                    t.text_secondary
                } else {
                    t.text_muted
                })
                .child(summary_line.unwrap_or_else(|| {
                    entry.item.origin_domain.as_deref().map_or_else(
                        || "—".to_owned(),
                        |dom| format!("origem: {}", truncate_chars(dom, 28)),
                    )
                })),
        )
        // Row 3: Clickable tag chips (`#anime`, `#character-design`, `+N`)
        .child(tags_row)
        // Row 4: Readable category folder + file size/ext
        .child(
            div()
                .w_full()
                .flex()
                .flex_row()
                .items_center()
                .justify_between()
                .gap(px(6.0))
                .overflow_hidden()
                .child(
                    div()
                        .min_w_0()
                        .overflow_hidden()
                        .whitespace_nowrap()
                        .font_family(FONT_MONO)
                        .text_size(px(10.0))
                        .text_color(t.text_secondary)
                        .child(truncate_chars(category_label, 22)),
                )
                .child(
                    div()
                        .flex_shrink_0()
                        .font_family(FONT_MONO)
                        .text_size(px(10.0))
                        .text_color(t.text_muted)
                        .font_features(tabular_nums())
                        .child(meta_right),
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
