//! Fixed-height (`248px`) Swiss Brutalism typed cards for media files and typographic items.
//!
//! Both media cards (`.webp` thumbnail + sidecar badge like `MP4 + SRT`) and typographic cards
//! (`link`, `note`, `event`, or non-visual files) share the exact same outer height so
//! `uniform_list` rows never jitter or trigger reflow.

use std::sync::Arc;

use casier_protocol::{ItemKind, ItemStatus, SearchMatchSource};
use gpui::{
    AnyElement, Context, ObjectFit, RenderImage, SharedString, div, img, prelude::*, px,
};
use uuid::Uuid;

use crate::state::CatalogEntry;
use crate::theme::{FONT_MONO, FONT_SANS, Theme, font_size, tabular_nums};
use crate::thumbs::ThumbLookup;

/// Fixed uniform outer height of every card in `GridView` (pixels).
pub const CARD_HEIGHT: f32 = 248.0;

/// Fixed top visual / typographic stage height inside every card (pixels).
const CARD_STAGE_HEIGHT: f32 = 162.0;

/// Renders a single fixed-height typed card (media or typographic) with declarative hover styling.
pub fn render_item_card<V: 'static>(
    entry: &CatalogEntry,
    selected: bool,
    thumb: ThumbLookup<Arc<RenderImage>>,
    theme: &Theme,
    on_select: impl Fn(&mut V, Uuid, &mut Context<V>) + 'static,
    cx: &mut Context<V>,
) -> AnyElement {
    let item_id = entry.item.id;
    let t = *theme;
    let card_id = SharedString::from(format!("item-card-{item_id}"));

    let stage = if entry.is_media_card() {
        render_media_stage(entry, thumb, &t).into_any_element()
    } else {
        render_typographic_stage(entry, &t).into_any_element()
    };

    let footer = render_card_footer(entry, &t);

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
        .on_click(cx.listener(move |this, _, _, cx| {
            on_select(this, item_id, cx);
        }))
        .child(stage)
        .child(footer)
        .into_any_element()
}

fn render_media_stage(
    entry: &CatalogEntry,
    thumb: ThumbLookup<Arc<RenderImage>>,
    t: &Theme,
) -> impl IntoElement {
    let ext_label = entry
        .file
        .as_ref()
        .and_then(|f| f.ext.as_deref())
        .unwrap_or("FILE")
        .to_ascii_uppercase();
    let sidecar_badge = entry.sidecar_badge();
    let status_badge = status_chip(entry.item.status);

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
        // Top-right match score + sources (ONLY when active search scored this hit).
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
                    .child(render_score_badge(score, t)),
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
fn render_typographic_stage(entry: &CatalogEntry, t: &Theme) -> impl IntoElement {
    let kind_label = match entry.item.kind {
        ItemKind::Link => "LINK",
        ItemKind::Note => "NOTA",
        ItemKind::Event => "EVENTO .ICS",
        ItemKind::File => entry
            .file
            .as_ref()
            .and_then(|f| f.ext.as_deref())
            .unwrap_or("ARQUIVO"),
    }
    .to_ascii_uppercase();

    let excerpt = entry
        .snippet
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| (!entry.item.summary.trim().is_empty()).then_some(entry.item.summary.as_str()))
        .or_else(|| {
            (!entry.item.body_text.trim().is_empty()).then_some(entry.item.body_text.as_str())
        })
        .unwrap_or("Sem resumo indexado.");

    let excerpt_short = truncate_chars(excerpt, 130);
    let title_short = truncate_chars(&entry.item.title, 68);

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
        // Top row: kind chip + optional search score/sources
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
                            .child(render_score_badge(score, t)),
                    )
                }),
        )
        // Center: title + summary snippet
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
                        .font_size_title_or_md()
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
        // Bottom subtle tag preview
        .when(!entry.tags.is_empty(), |el| {
            let tag_line = entry
                .tags
                .iter()
                .take(3)
                .map(|tag| format!("#{tag}"))
                .collect::<Vec<_>>()
                .join(" ");
            el.child(
                div()
                    .font_family(FONT_MONO)
                    .text_size(px(10.0))
                    .text_color(t.text_muted)
                    .child(tag_line),
            )
        })
}

trait CardTitleStyle: Styled {
    fn font_size_title_or_md(self) -> Self {
        self.text_size(px(font_size::MD))
    }
}

impl<T: Styled> CardTitleStyle for T {}

fn render_card_footer(entry: &CatalogEntry, t: &Theme) -> impl IntoElement {
    let display_name = entry
        .file
        .as_ref()
        .and_then(|f| {
            std::path::Path::new(&f.current_path)
                .file_name()
                .and_then(|n| n.to_str())
                .filter(|s| !s.is_empty())
        })
        .unwrap_or(&entry.item.title);
    let display_name = truncate_chars(display_name, 34);

    let origin_text = entry
        .item
        .origin_domain
        .as_deref()
        .map_or_else(
            || {
                entry
                    .item
                    .category_slug
                    .as_deref()
                    .unwrap_or("local")
                    .to_owned()
            },
            |dom| format!("origem: {dom}"),
        );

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

    div()
        .flex_1()
        .px(px(10.0))
        .py(px(8.0))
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
        .child(
            div()
                .w_full()
                .overflow_hidden()
                .whitespace_nowrap()
                .font_family(FONT_MONO)
                .text_size(px(font_size::XS))
                .text_color(t.text_secondary)
                .child(truncate_chars(&origin_text, 36)),
        )
        .child(
            div()
                .w_full()
                .overflow_hidden()
                .whitespace_nowrap()
                .font_family(FONT_MONO)
                .text_size(px(font_size::XS))
                .text_color(t.text_muted)
                .font_features(tabular_nums())
                .child(meta_right),
        )
}

fn render_score_badge(score: f32, t: &Theme) -> impl IntoElement {
    div()
        .px(px(5.0))
        .py(px(2.0))
        .bg(t.brass)
        .rounded(Theme::radius_control())
        .font_family(FONT_MONO)
        .text_size(px(10.0))
        .font_weight(gpui::FontWeight::SEMIBOLD)
        .text_color(t.text_inverse)
        .font_features(tabular_nums())
        .child(format!("match: {score:.2}"))
}

fn render_match_sources(sources: &[SearchMatchSource], t: &Theme) -> impl IntoElement {
    let label = sources
        .iter()
        .map(|s| s.as_str())
        .collect::<Vec<_>>()
        .join("+");
    div()
        .when(!label.is_empty(), |el| {
            el.px(px(5.0))
                .py(px(2.0))
                .bg(t.chrome)
                .border_1()
                .border_color(t.border_strong)
                .rounded(Theme::radius_control())
                .font_family(FONT_MONO)
                .text_size(px(10.0))
                .text_color(t.text_secondary)
                .child(label)
        })
}

const fn status_chip(status: ItemStatus) -> Option<(&'static str, bool)> {
    match status {
        ItemStatus::Cooling => Some(("CARÊNCIA", false)),
        ItemStatus::NeedsReview => Some(("REVISÃO", false)),
        ItemStatus::Duplicate => Some(("DUPLICATA", true)),
        ItemStatus::Missing => Some(("AUSENTE", true)),
        ItemStatus::Stabilizing | ItemStatus::QueuedVlm => Some(("PROCESSANDO", false)),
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
