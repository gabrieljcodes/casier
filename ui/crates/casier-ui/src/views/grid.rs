//! Virtualized responsive item grid (`GridView`) powered by `gpui::uniform_list`.
//!
//! Observes **only** [`NavEntity`], [`CatalogEntity`], and [`ThumbCacheEntity`] — NEVER
//! [`crate::state::TelemetryEntity`] — and is embedded via `.cached(StyleRefinement)` in
//! `CasierShell`, guaranteeing **0 re-renders** during NVML telemetry ticks.
//!
//! Supports:
//! - Responsive media & typographic card mosaic (`uniform_list`)
//! - Contextual `"Similares a: <título>"` banner with `"Voltar (Esc)"`
//! - Grouped `Duplicatas (BLAKE3)` virtualized view without N+1 queries (direct `Desfazer`,
//!   `Abrir canônico`, and `Thunar`)
//! - Inline quick-composer docked exclusively inside `Chat-Inbox`

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use casier_protocol::{ItemDetail, ListView};
use gpui::{
    Context, Entity, EventEmitter, ScrollStrategy, SharedString, Subscription,
    UniformListScrollHandle, Window, div, prelude::*, px, uniform_list,
};
use uuid::Uuid;

use crate::bridge::DaemonBridge;
use crate::components::{
    CARD_HEIGHT, CardCallbacks, InboxComposerEvent, InboxInlineComposer, format_bytes,
    render_item_card, render_item_list_row,
};
use crate::i18n;
use crate::state::{
    CatalogEntity, CatalogEntry, NavDestination, NavEntity, ReviewSubfilter, ViewLayoutMode,
};
use crate::theme::{FONT_MONO, FONT_SANS, Theme, font_size, layout, tabular_nums};
use crate::thumbs::{ThumbCacheEntity, ThumbCacheKey, ThumbLookup};

const MIN_CARD_WIDTH: f32 = 236.0;
const ROW_BOTTOM_GAP: f32 = layout::GRID_GAP;
const DUPLICATE_ROW_HEIGHT: f32 = 104.0;

/// Events emitted by [`GridView`] up to [`crate::views::CasierShell`].
#[derive(Debug, Clone)]
pub enum GridViewEvent {
    /// User clicked a card or duplicate row to select `item_id`.
    ItemSelected(Uuid),
    /// User double-clicked a card or list row to open Quick Look.
    OpenQuickLook(Uuid),
    /// User clicked a `#tag` chip on a card or list row to filter by tag.
    TagClicked(String),
    /// User clicked `Desfazer` on a duplicate row.
    UndoItem(Uuid),
    /// User clicked `Abrir canônico` on a duplicate row (opens Inspector on canonical item).
    InspectCanonical(Uuid),
    /// User clicked `Thunar` on a duplicate row to reveal the canonical file.
    RevealPath(PathBuf),
    /// User clicked `"Voltar (Esc)"` on the contextual `Similares` banner.
    ExitSimilar,
    /// Inline `Chat-Inbox` composer successfully captured an item.
    InboxCaptured(Box<ItemDetail>),
    /// User pressed `Escape` inside the inline `Chat-Inbox` composer input.
    EscapePressed,
}

/// Computes responsive grid column count (`1..=5`) from the available center pane width.
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn compute_grid_columns(available_width_px: f32) -> usize {
    let usable = (available_width_px - 32.0).max(MIN_CARD_WIDTH);
    let cols = ((usable + layout::GRID_GAP) / (MIN_CARD_WIDTH + layout::GRID_GAP)).floor() as usize;
    cols.clamp(1, 5)
}

/// Real virtualized grid view displaying typed media & typographic cards, grouped duplicates,
/// contextual `Similares` banner, and `Chat-Inbox` inline composer.
pub struct GridView {
    nav: Entity<NavEntity>,
    catalog: Entity<CatalogEntity>,
    thumbs: Entity<ThumbCacheEntity>,
    inbox_composer: Entity<InboxInlineComposer>,
    bridge: Option<Arc<DaemonBridge>>,
    scroll_handle: UniformListScrollHandle,
    list_scroll_handle: UniformListScrollHandle,
    dup_scroll_handle: UniformListScrollHandle,
    last_columns: usize,
    theme: Theme,
    _subs: Vec<Subscription>,
    render_counter: Option<Arc<AtomicUsize>>,
}

impl EventEmitter<GridViewEvent> for GridView {}

impl GridView {
    /// Creates a new [`GridView`] observing only `nav`, `catalog`, and `thumbs`.
    pub fn new(
        nav: Entity<NavEntity>,
        catalog: Entity<CatalogEntity>,
        thumbs: Entity<ThumbCacheEntity>,
        bridge: Option<Arc<DaemonBridge>>,
        cx: &mut Context<Self>,
    ) -> Self {
        let inbox_composer = cx.new(|cx| InboxInlineComposer::new(bridge.clone(), cx));
        let subs = vec![
            cx.observe(&nav, |_this, _entity, cx| cx.notify()),
            cx.observe(&catalog, |_this, _entity, cx| cx.notify()),
            cx.observe(&thumbs, |_this, _entity, cx| cx.notify()),
            cx.subscribe(
                &inbox_composer,
                |_this, _comp, ev: &InboxComposerEvent, cx| match ev {
                    InboxComposerEvent::Captured(detail) => {
                        cx.emit(GridViewEvent::InboxCaptured(detail.clone()));
                    }
                    InboxComposerEvent::EscapePressed => {
                        cx.emit(GridViewEvent::EscapePressed);
                    }
                },
            ),
        ];

        Self {
            nav,
            catalog,
            thumbs,
            inbox_composer,
            bridge,
            scroll_handle: UniformListScrollHandle::new(),
            list_scroll_handle: UniformListScrollHandle::new(),
            dup_scroll_handle: UniformListScrollHandle::new(),
            last_columns: 3,
            theme: Theme::archival_dark(),
            _subs: subs,
            render_counter: None,
        }
    }

    /// Exposes the inline `Chat-Inbox` composer entity (useful for focus/key-context tests).
    #[must_use]
    pub fn inbox_composer(&self) -> Entity<InboxInlineComposer> {
        self.inbox_composer.clone()
    }

    /// Attaches an external render counter for headless render-isolation tests.
    #[must_use]
    pub fn with_render_counter(mut self, counter: Arc<AtomicUsize>) -> Self {
        self.render_counter = Some(counter);
        self
    }

    /// Moves keyboard selection by `delta_x` columns and `delta_y` rows, scrolling into view.
    pub fn navigate_selection(&mut self, delta_x: isize, delta_y: isize, cx: &mut Context<Self>) {
        let (is_duplicates, is_list_mode) = {
            let nav = self.nav.read(cx);
            let is_dup = nav.similar_source.is_none()
                && nav.search_query.trim().is_empty()
                && nav.destination == NavDestination::Flow(ListView::Duplicates);
            (is_dup, nav.layout_mode == ViewLayoutMode::List)
        };
        let cols = if is_duplicates || is_list_mode {
            1
        } else {
            isize::try_from(self.last_columns.max(1)).unwrap_or(1)
        };
        let delta = delta_y.saturating_mul(cols).saturating_add(delta_x);
        let selected = self.catalog.update(cx, |cat, cx| {
            let idx = cat.move_selection(delta);
            cx.notify();
            idx.zip(cat.selected_id)
        });
        if let Some((idx, item_id)) = selected {
            if is_duplicates {
                self.dup_scroll_handle
                    .scroll_to_item(idx, ScrollStrategy::Nearest);
            } else if is_list_mode {
                self.list_scroll_handle
                    .scroll_to_item(idx, ScrollStrategy::Nearest);
            } else {
                let row = idx / self.last_columns.max(1);
                self.scroll_handle
                    .scroll_to_item(row, ScrollStrategy::Nearest);
            }
            cx.emit(GridViewEvent::ItemSelected(item_id));
        }
    }

    fn select_item(&mut self, id: Uuid, cx: &mut Context<Self>) {
        self.catalog.update(cx, |cat, cx| {
            cat.select_id(id);
            cx.notify();
        });
        cx.emit(GridViewEvent::ItemSelected(id));
    }

    #[allow(clippy::unused_self)]
    fn open_quick_look(&mut self, id: Uuid, cx: &mut Context<Self>) {
        cx.emit(GridViewEvent::OpenQuickLook(id));
    }

    #[allow(clippy::unused_self)]
    fn click_tag(&mut self, tag: String, cx: &mut Context<Self>) {
        cx.emit(GridViewEvent::TagClicked(tag));
    }

    #[allow(clippy::too_many_lines)]
    fn render_header(
        &self,
        nav: &NavEntity,
        shown_count: usize,
        loading: bool,
        took_ms: Option<u64>,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let t = self.theme;
        let s = i18n::strings(nav.locale);
        let is_plain_view = nav.similar_source.is_none() && nav.search_query.trim().is_empty();
        let is_review = is_plain_view && nav.destination == NavDestination::Flow(ListView::Review);

        let view_total = if is_review {
            match nav.review_subfilter {
                ReviewSubfilter::All => nav.counts.cooling.saturating_add(nav.counts.needs_review),
                ReviewSubfilter::Cooling => nav.counts.cooling,
                ReviewSubfilter::NeedsReview => nav.counts.needs_review,
            }
        } else {
            nav.active_count()
        };

        let mut meta_label = if let Some(ms) = took_ms {
            format!("{shown_count} {} · {ms} ms", s.grid_results_prefix)
        } else if is_plain_view && nav.active_tag.is_none() && view_total > shown_count as u64 {
            format!("{shown_count} / {view_total} {}", s.grid_items_suffix)
        } else {
            format!("{shown_count} {}", s.grid_items_suffix)
        };
        if loading {
            meta_label.push_str(" · ");
            meta_label.push_str(s.grid_loading_suffix);
        }

        let mut right_controls = div().flex().flex_row().items_center().gap(px(6.0));

        if let Some(ref active_tag) = nav.active_tag {
            right_controls = right_controls.child(
                div()
                    .id("grid-active-tag-chip")
                    .px(px(8.0))
                    .py(px(3.0))
                    .bg(t.brass_subtle)
                    .border_1()
                    .border_color(t.brass)
                    .rounded(Theme::radius_control())
                    .font_family(FONT_MONO)
                    .text_size(px(font_size::XS))
                    .text_color(t.brass)
                    .hover(|s| s.bg(t.hover))
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.nav.update(cx, |n, cx| {
                            n.set_tag_filter(None);
                            cx.notify();
                        });
                    }))
                    .child(format!("tag: #{active_tag} ×")),
            );
        }

        if is_review {
            for sub in [
                ReviewSubfilter::All,
                ReviewSubfilter::Cooling,
                ReviewSubfilter::NeedsReview,
            ] {
                let active = nav.review_subfilter == sub;
                right_controls = right_controls.child(
                    div()
                        .id(SharedString::from(format!("review-sub-{sub:?}")))
                        .px(px(8.0))
                        .py(px(3.0))
                        .rounded(Theme::radius_control())
                        .bg(if active { t.brass_subtle } else { t.card })
                        .border_1()
                        .border_color(if active { t.brass } else { t.border_hairline })
                        .font_family(FONT_SANS)
                        .text_size(px(font_size::XS))
                        .text_color(if active { t.brass } else { t.text_secondary })
                        .hover(|s| s.bg(t.hover))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.nav.update(cx, |n, cx| {
                                n.review_subfilter = sub;
                                cx.notify();
                            });
                        }))
                        .child(sub.label(nav.locale)),
                );
            }
        }

        // View mode toggle: Mosaico | Lista Detalhada
        let is_mosaic = nav.layout_mode == ViewLayoutMode::Mosaic;
        right_controls = right_controls
            .child(
                div()
                    .flex()
                    .flex_row()
                    .bg(t.rail)
                    .border_1()
                    .border_color(t.border_hairline)
                    .rounded(Theme::radius_control())
                    .overflow_hidden()
                    .child(
                        div()
                            .id("grid-mode-mosaic")
                            .px(px(8.0))
                            .py(px(3.0))
                            .bg(if is_mosaic { t.card } else { t.rail })
                            .font_family(FONT_MONO)
                            .text_size(px(10.0))
                            .text_color(if is_mosaic {
                                t.text_primary
                            } else {
                                t.text_muted
                            })
                            .hover(|s| s.bg(t.hover))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.nav.update(cx, |n, cx| {
                                    if n.layout_mode != ViewLayoutMode::Mosaic {
                                        n.layout_mode = ViewLayoutMode::Mosaic;
                                        cx.notify();
                                    }
                                });
                            }))
                            .child(s.grid_layout_mosaic),
                    )
                    .child(
                        div()
                            .id("grid-mode-list")
                            .px(px(8.0))
                            .py(px(3.0))
                            .border_l_1()
                            .border_color(t.border_hairline)
                            .bg(if is_mosaic { t.rail } else { t.card })
                            .font_family(FONT_MONO)
                            .text_size(px(10.0))
                            .text_color(if is_mosaic {
                                t.text_muted
                            } else {
                                t.text_primary
                            })
                            .hover(|s| s.bg(t.hover))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.nav.update(cx, |n, cx| {
                                    if n.layout_mode != ViewLayoutMode::List {
                                        n.layout_mode = ViewLayoutMode::List;
                                        cx.notify();
                                    }
                                });
                            }))
                            .child(s.grid_layout_list),
                    ),
            )
            // Direct Inspector (I) toggle button
            .child(
                div()
                    .id("grid-inspector-toggle")
                    .px(px(8.0))
                    .py(px(3.0))
                    .bg(if nav.inspector_open {
                        t.brass_subtle
                    } else {
                        t.card
                    })
                    .border_1()
                    .border_color(if nav.inspector_open {
                        t.brass
                    } else {
                        t.border_hairline
                    })
                    .rounded(Theme::radius_control())
                    .font_family(FONT_MONO)
                    .text_size(px(10.0))
                    .text_color(if nav.inspector_open {
                        t.brass
                    } else {
                        t.text_secondary
                    })
                    .hover(|s| s.bg(t.hover))
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.nav.update(cx, |n, cx| {
                            n.inspector_open = !n.inspector_open;
                            cx.notify();
                        });
                    }))
                    .child(s.grid_inspector_btn),
            );

        div()
            .flex()
            .flex_row()
            .items_center()
            .justify_between()
            .gap(px(10.0))
            .pb(px(10.0))
            .border_b_1()
            .border_color(t.border_hairline)
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(10.0))
                    .child(
                        div()
                            .font_family(FONT_MONO)
                            .text_size(px(font_size::XS))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(t.text_secondary)
                            .child(nav.active_heading()),
                    )
                    .child(
                        div()
                            .font_family(FONT_MONO)
                            .text_size(px(font_size::XS))
                            .text_color(t.text_muted)
                            .font_features(tabular_nums())
                            .child(meta_label),
                    ),
            )
            .child(right_controls)
    }

    fn render_similar_banner(&self, title: &str, cx: &mut Context<Self>) -> impl IntoElement {
        let t = self.theme;
        let s = i18n::strings(self.nav.read(cx).locale);
        div()
            .w_full()
            .px(px(12.0))
            .py(px(8.0))
            .bg(t.brass_subtle)
            .border_1()
            .border_color(t.brass)
            .rounded(Theme::radius_panel())
            .flex()
            .flex_row()
            .items_center()
            .justify_between()
            .gap(px(10.0))
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(8.0))
                    .child(
                        div()
                            .font_family(FONT_MONO)
                            .text_size(px(font_size::XS))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(t.brass)
                            .child(s.grid_similar_banner),
                    )
                    .child(
                        div()
                            .font_family(FONT_SANS)
                            .text_size(px(font_size::SM))
                            .text_color(t.text_primary)
                            .child(title.to_owned()),
                    ),
            )
            .child(
                div()
                    .id("similar-banner-back")
                    .px(px(8.0))
                    .py(px(3.0))
                    .bg(t.card)
                    .border_1()
                    .border_color(t.border_strong)
                    .rounded(Theme::radius_control())
                    .font_family(FONT_MONO)
                    .text_size(px(font_size::XS))
                    .text_color(t.text_primary)
                    .hover(|s| s.bg(t.hover))
                    .on_click(cx.listener(|_, _, _, cx| {
                        cx.emit(GridViewEvent::ExitSimilar);
                    }))
                    .child(s.grid_back_esc),
            )
    }

    #[allow(clippy::too_many_lines)]
    fn render_duplicates_list(
        &self,
        entry_count: usize,
        loading_more: bool,
        has_more: bool,
        cx: &mut Context<Self>,
    ) -> gpui::AnyElement {
        let t = self.theme;
        let list = uniform_list(
            "casier-duplicates-list",
            entry_count,
            cx.processor(move |this, range: std::ops::Range<usize>, _window, cx| {
                // Stable grouping by BLAKE3 hash without extra queries.
                let (entries, canonicals, selected_id) = {
                    let cat = this.catalog.read(cx);
                    let mut grouped: Vec<CatalogEntry> = cat.entries.clone();
                    grouped.sort_by(|a, b| {
                        let ha = a
                            .file
                            .as_ref()
                            .and_then(|f| f.blake3.as_deref())
                            .unwrap_or("");
                        let hb = b
                            .file
                            .as_ref()
                            .and_then(|f| f.blake3.as_deref())
                            .unwrap_or("");
                        hb.cmp(ha).then_with(|| b.item.created_at.cmp(&a.item.created_at))
                    });
                    (grouped, cat.canonical_by_blake3.clone(), cat.selected_id)
                };

                if range.end >= entries.len().saturating_sub(2) {
                    let nav_snapshot = this.nav.read(cx).clone();
                    let bridge_ref = this.bridge.clone();
                    this.catalog.update(cx, |cat, cx| {
                        cat.load_more(&nav_snapshot, bridge_ref.as_ref(), cx);
                    });
                }

                let mut rows = Vec::with_capacity(range.len());
                for idx in range {
                    let Some(entry) = entries.get(idx) else {
                        continue;
                    };
                    let item_id = entry.item.id;
                    let is_selected = selected_id == Some(item_id);
                    let hash = entry
                        .file
                        .as_ref()
                        .and_then(|f| f.blake3.as_deref())
                        .unwrap_or("");
                    let canonical = (!hash.is_empty()).then(|| canonicals.get(hash)).flatten();
                    let dup_name = entry
                        .file
                        .as_ref()
                        .map_or_else(|| entry.item.title.clone(), |f| f.original_filename.clone());
                    let dup_size = entry
                        .file
                        .as_ref()
                        .map_or_else(|| "-".to_owned(), |f| format_bytes(f.size_bytes));
                    let short_digest = if hash.len() > 14 {
                        format!("blake3: {}…{}", &hash[..8], &hash[hash.len() - 4..])
                    } else if !hash.is_empty() {
                        format!("blake3: {hash}")
                    } else {
                        "blake3: —".to_owned()
                    };

                    let canon_id = canonical.map(|c| c.item.id);
                    let canon_path = canonical
                        .and_then(|c| c.file.as_ref())
                        .map(|f| PathBuf::from(&f.current_path));
                    let nav_ref = this.nav.read(cx);
                    let s = i18n::strings(nav_ref.locale);
                    let canon_label = canonical.map_or_else(
                        || format!("{} {}", s.grid_duplicates_canon_prefix, s.grid_duplicates_canon_missing),
                        |c| {
                            let name = c
                                .file
                                .as_ref()
                                .map_or_else(|| c.item.title.clone(), |f| f.original_filename.clone());
                            let cat_name = c.item.category_slug.as_deref().map_or_else(
                                || "library".to_owned(),
                                |slug| nav_ref.category_folder_label(slug),
                            );
                            format!("{} {name} ({cat_name})", s.grid_duplicates_canon_prefix)
                        },
                    );
                    let canon_path_text = canonical
                        .and_then(|c| c.file.as_ref())
                        .map_or_default(|f| f.current_path.clone());

                    rows.push(
                        div()
                            .w_full()
                            .h(px(DUPLICATE_ROW_HEIGHT))
                            .pb(px(8.0))
                            .child(
                                div()
                                    .id(SharedString::from(format!("dup-row-{item_id}")))
                                    .size_full()
                                    .px(px(12.0))
                                    .py(px(10.0))
                                    .bg(t.card)
                                    .border_1()
                                    .border_color(if is_selected {
                                        t.border_accent
                                    } else {
                                        t.border_hairline
                                    })
                                    .rounded(Theme::radius_panel())
                                    .flex()
                                    .flex_row()
                                    .items_center()
                                    .justify_between()
                                    .gap(px(12.0))
                                    .hover(move |s| s.bg(t.hover))
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.select_item(item_id, cx);
                                    }))
                                    // Left: quarantine duplicate info + canonical link
                                    .child(
                                        div()
                                            .flex_1()
                                            .min_w_0()
                                            .flex()
                                            .flex_col()
                                            .gap(px(4.0))
                                            .child(
                                                div()
                                                    .flex()
                                                    .flex_row()
                                                    .items_center()
                                                    .gap(px(8.0))
                                                    .child(
                                                        div()
                                                            .px(px(5.0))
                                                            .py(px(1.0))
                                                            .bg(t.rail)
                                                            .border_1()
                                                            .border_color(t.status_error)
                                                            .rounded(Theme::radius_control())
                                                            .font_family(FONT_MONO)
                                                            .text_size(px(9.0))
                                                            .text_color(t.status_error)
                                                            .child(s.grid_duplicates_quarantine),
                                                    )
                                                    .child(
                                                        div()
                                                            .font_family(FONT_SANS)
                                                            .font_weight(gpui::FontWeight::MEDIUM)
                                                            .text_size(px(font_size::BASE))
                                                            .text_color(t.text_primary)
                                                            .child(dup_name),
                                                    )
                                                    .child(
                                                        div()
                                                            .font_family(FONT_MONO)
                                                            .text_size(px(font_size::XS))
                                                            .text_color(t.text_muted)
                                                            .font_features(tabular_nums())
                                                            .child(format!("{dup_size} · {short_digest}")),
                                                    ),
                                            )
                                            .child(
                                                div()
                                                    .font_family(FONT_SANS)
                                                    .text_size(px(font_size::SM))
                                                    .text_color(t.text_secondary)
                                                    .child(canon_label),
                                            )
                                            .when(!canon_path_text.is_empty(), |el| {
                                                el.child(
                                                    div()
                                                        .font_family(FONT_MONO)
                                                        .text_size(px(10.0))
                                                        .text_color(t.text_muted)
                                                        .child(canon_path_text),
                                                )
                                            }),
                                    )
                                    // Right: direct actions
                                    .child(
                                        div()
                                            .flex()
                                            .flex_row()
                                            .items_center()
                                            .gap(px(6.0))
                                            .child(
                                                div()
                                                    .id(SharedString::from(format!(
                                                        "dup-undo-{item_id}"
                                                    )))
                                                    .px(px(8.0))
                                                    .py(px(5.0))
                                                    .bg(t.rail)
                                                    .border_1()
                                                    .border_color(t.border_strong)
                                                    .rounded(Theme::radius_control())
                                                    .font_family(FONT_MONO)
                                                    .text_size(px(10.0))
                                                    .text_color(t.text_primary)
                                                    .hover(|s| s.bg(t.hover))
                                                    .on_click(cx.listener(move |_, _, _, cx| {
                                                        cx.stop_propagation();
                                                        cx.emit(GridViewEvent::UndoItem(item_id));
                                                    }))
                                                    .child(s.grid_duplicates_undo),
                                            )
                                            .when_some(canon_id, |el, cid| {
                                                el.child(
                                                    div()
                                                        .id(SharedString::from(format!(
                                                            "dup-canon-{item_id}"
                                                        )))
                                                        .px(px(8.0))
                                                        .py(px(5.0))
                                                        .bg(t.brass_subtle)
                                                        .border_1()
                                                        .border_color(t.brass)
                                                        .rounded(Theme::radius_control())
                                                        .font_family(FONT_MONO)
                                                        .text_size(px(10.0))
                                                        .text_color(t.brass)
                                                        .hover(|s| s.bg(t.hover))
                                                        .on_click(cx.listener(move |_, _, _, cx| {
                                                            cx.stop_propagation();
                                                            cx.emit(GridViewEvent::InspectCanonical(
                                                                cid,
                                                            ));
                                                        }))
                                                        .child(s.grid_duplicates_open_canon),
                                                )
                                            })
                                            .when_some(canon_path, |el, path| {
                                                el.child(
                                                    div()
                                                        .id(SharedString::from(format!(
                                                            "dup-thunar-{item_id}"
                                                        )))
                                                        .px(px(8.0))
                                                        .py(px(5.0))
                                                        .bg(t.rail)
                                                        .border_1()
                                                        .border_color(t.border_hairline)
                                                        .rounded(Theme::radius_control())
                                                        .font_family(FONT_MONO)
                                                        .text_size(px(10.0))
                                                        .text_color(t.text_secondary)
                                                        .hover(|s| s.bg(t.hover))
                                                        .on_click(cx.listener(move |_, _, _, cx| {
                                                            cx.stop_propagation();
                                                            cx.emit(GridViewEvent::RevealPath(
                                                                path.clone(),
                                                            ));
                                                        }))
                                                        .child("Thunar"),
                                                )
                                            }),
                                    ),
                            ),
                    );
                }
                rows
            }),
        )
        .track_scroll(&self.dup_scroll_handle)
        .h_full()
        .w_full();

        div()
            .w_full()
            .flex_1()
            .min_h_0()
            .flex()
            .flex_col()
            .gap(px(8.0))
            .child(div().w_full().flex_1().min_h_0().child(list))
            .when(loading_more || has_more, |el| {
                el.child(
                    div()
                        .flex()
                        .flex_row()
                        .justify_center()
                        .py(px(4.0))
                        .font_family(FONT_MONO)
                        .text_size(px(font_size::XS))
                        .text_color(t.text_muted)
                        .child(if loading_more {
                            i18n::strings(self.nav.read(cx).locale).grid_loading_more
                        } else {
                            i18n::strings(self.nav.read(cx).locale).grid_scroll_more
                        }),
                )
            })
            .into_any_element()
    }

    fn render_empty_state(
        &self,
        nav: &NavEntity,
        loading: bool,
        has_settled: bool,
        error: Option<&str>,
    ) -> impl IntoElement {
        let t = self.theme;
        let s = i18n::strings(nav.locale);
        let (title, subtitle) = if let Some(err) = error {
            ("casierd request failed", err.to_owned())
        } else if loading || !has_settled {
            (s.grid_loading_title, s.grid_loading_body.to_owned())
        } else if let Some(ref sim) = nav.similar_source {
            (s.grid_empty_title, format!("{} — Esc", sim.title))
        } else if let Some(ref tag) = nav.active_tag {
            (s.grid_empty_title, format!("#{tag}"))
        } else if !nav.search_query.trim().is_empty() {
            (
                s.grid_empty_title,
                format!(
                    "\"{}\" ({})",
                    nav.search_query.trim(),
                    nav.search_mode.as_str()
                ),
            )
        } else {
            (s.grid_empty_title, s.grid_empty_body.to_owned())
        };

        div()
            .flex_1()
            .flex()
            .items_center()
            .justify_center()
            .child(
                div()
                    .w(px(440.0))
                    .p(px(18.0))
                    .bg(t.card)
                    .border_1()
                    .border_color(if error.is_some() {
                        t.status_error
                    } else {
                        t.border_hairline
                    })
                    .rounded(Theme::radius_panel())
                    .flex()
                    .flex_col()
                    .gap(px(6.0))
                    .child(
                        div()
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_size(px(font_size::MD))
                            .text_color(if error.is_some() {
                                t.status_error
                            } else {
                                t.text_primary
                            })
                            .child(title),
                    )
                    .child(
                        div()
                            .text_size(px(font_size::SM))
                            .text_color(t.text_secondary)
                            .child(subtitle),
                    ),
            )
    }
}

impl Render for GridView {
    #[allow(clippy::too_many_lines)]
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        if let Some(ref counter) = self.render_counter {
            counter.fetch_add(1, Ordering::SeqCst);
        }

        let nav = self.nav.read(cx).clone();
        let t = self.theme;
        let is_plain_view = nav.similar_source.is_none() && nav.search_query.trim().is_empty();
        let is_inbox = is_plain_view && nav.destination == NavDestination::Flow(ListView::Inbox);
        let is_duplicates =
            is_plain_view && nav.destination == NavDestination::Flow(ListView::Duplicates);

        // Compute responsive columns from window width minus rail and optional inspector.
        let viewport_w: f32 = window.viewport_size().width.into();
        let inspector_w = if nav.inspector_open {
            layout::INSPECTOR_WIDTH
        } else {
            0.0
        };
        let cols = compute_grid_columns(viewport_w - layout::RAIL_WIDTH - inspector_w);
        self.last_columns = cols;

        let (entry_count, loading, has_settled, loading_more, has_more, error, took_ms) = {
            let cat = self.catalog.read(cx);
            (
                cat.entries.len(),
                cat.loading,
                cat.has_settled,
                cat.loading_more,
                cat.next_cursor.is_some(),
                cat.error.clone(),
                cat.last_took_ms,
            )
        };

        let row_count = entry_count.div_ceil(cols);

        let body = if entry_count == 0 {
            self.render_empty_state(&nav, loading, has_settled, error.as_deref())
                .into_any_element()
        } else if is_duplicates {
            self.render_duplicates_list(entry_count, loading_more, has_more, cx)
        } else if nav.layout_mode == ViewLayoutMode::List {
            let list = uniform_list(
                "casier-detailed-list",
                entry_count,
                cx.processor(move |this, range: std::ops::Range<usize>, _window, cx| {
                    let cat_entries = this.catalog.read(cx).entries.clone();
                    let selected_id = this.catalog.read(cx).selected_id;
                    let nav_snapshot = this.nav.read(cx).clone();

                    // Protect visible list rows (+2 overscan) from LRU eviction.
                    let pin_start = range.start.saturating_sub(2);
                    let pin_end = (range.end + 2).min(cat_entries.len());
                    let mut pinned_keys = HashSet::new();
                    for entry in &cat_entries[pin_start..pin_end] {
                        if let Some(ref f) = entry.file
                            && let Some(ref tk) = f.thumb_key
                            && !tk.trim().is_empty()
                        {
                            pinned_keys.insert(ThumbCacheKey::new(entry.item.id, tk.clone()));
                        }
                    }
                    this.thumbs.update(cx, |cache, _| {
                        cache.set_viewport_keys(pinned_keys);
                    });

                    if range.end >= cat_entries.len().saturating_sub(3) {
                        let bridge_ref = this.bridge.clone();
                        this.catalog.update(cx, |cat, cx| {
                            cat.load_more(&nav_snapshot, bridge_ref.as_ref(), cx);
                        });
                    }

                    let mut rows = Vec::with_capacity(range.len());
                    for idx in range {
                        let Some(entry) = cat_entries.get(idx) else {
                            continue;
                        };
                        let is_selected = selected_id == Some(entry.item.id);
                        let category_label = entry
                            .item
                            .category_slug
                            .as_deref()
                            .map_or_else(
                                || i18n::strings(nav_snapshot.locale).ql_uncategorized.to_owned(),
                                |slug| nav_snapshot.category_folder_label(slug),
                            );
                        let thumb_lookup = if let Some(ref f) = entry.file
                            && let Some(ref tk) = f.thumb_key
                            && !tk.trim().is_empty()
                        {
                            let key = ThumbCacheKey::new(entry.item.id, tk.clone());
                            let bridge_ref = this.bridge.clone();
                            this.thumbs.update(cx, |cache, cx| {
                                cache.lookup_or_request(key, bridge_ref.as_ref(), cx)
                            })
                        } else {
                            ThumbLookup::Missing
                        };

                        rows.push(render_item_list_row(
                            entry,
                            &category_label,
                            is_selected,
                            thumb_lookup,
                            &this.theme,
                            nav_snapshot.locale,
                            CardCallbacks {
                                on_select: Self::select_item,
                                on_quick_look: Self::open_quick_look,
                                on_tag_click: Self::click_tag,
                            },
                            cx,
                        ));
                    }
                    rows
                }),
            )
            .track_scroll(&self.list_scroll_handle)
            .h_full()
            .w_full();

            div()
                .w_full()
                .flex_1()
                .min_h_0()
                .flex()
                .flex_col()
                .gap(px(8.0))
                .child(div().w_full().flex_1().min_h_0().child(list))
                .when(loading_more || has_more, |el| {
                    el.child(
                        div()
                            .flex()
                            .flex_row()
                            .justify_center()
                            .py(px(4.0))
                            .font_family(FONT_MONO)
                            .text_size(px(font_size::XS))
                            .text_color(t.text_muted)
                            .child(if loading_more {
                                i18n::strings(nav.locale).grid_loading_more
                            } else {
                                i18n::strings(nav.locale).grid_scroll_more
                            }),
                    )
                })
                .into_any_element()
        } else {
            let list = uniform_list(
                "casier-virtual-grid",
                row_count,
                cx.processor(move |this, row_range: std::ops::Range<usize>, _window, cx| {
                    let cat_entries = this.catalog.read(cx).entries.clone();
                    let selected_id = this.catalog.read(cx).selected_id;
                    let nav_snapshot = this.nav.read(cx).clone();
                    let total_rows = cat_entries.len().div_ceil(cols);

                    // Protect visible rows (+1 overscan row above/below) from LRU eviction.
                    let pin_start = row_range.start.saturating_sub(1);
                    let pin_end = (row_range.end + 1).min(total_rows);
                    let mut pinned_keys = HashSet::new();
                    for r in pin_start..pin_end {
                        let start_idx = r * cols;
                        let end_idx = (start_idx + cols).min(cat_entries.len());
                        for entry in &cat_entries[start_idx..end_idx] {
                            if let Some(ref f) = entry.file
                                && let Some(ref tk) = f.thumb_key
                                && !tk.trim().is_empty()
                            {
                                pinned_keys.insert(ThumbCacheKey::new(entry.item.id, tk.clone()));
                            }
                        }
                    }
                    this.thumbs.update(cx, |cache, _| {
                        cache.set_viewport_keys(pinned_keys);
                    });

                    // Auto-paginate when scrolling near the end of loaded rows.
                    if row_range.end >= total_rows.saturating_sub(2) {
                        let bridge_ref = this.bridge.clone();
                        this.catalog.update(cx, |cat, cx| {
                            cat.load_more(&nav_snapshot, bridge_ref.as_ref(), cx);
                        });
                    }

                    let mut rows = Vec::with_capacity(row_range.len());
                    for row_idx in row_range {
                        let start_idx = row_idx * cols;
                        let end_idx = (start_idx + cols).min(cat_entries.len());
                        let mut row_el = div()
                            .w_full()
                            .h(px(CARD_HEIGHT + ROW_BOTTOM_GAP))
                            .pb(px(ROW_BOTTOM_GAP))
                            .flex()
                            .flex_row()
                            .gap(px(layout::GRID_GAP));

                        for entry in &cat_entries[start_idx..end_idx] {
                            let is_selected = selected_id == Some(entry.item.id);
                            let category_label = entry
                                .item
                                .category_slug
                                .as_deref()
                                .map_or_else(
                                    || "local".to_owned(),
                                    |slug| nav_snapshot.category_folder_label(slug),
                                );
                            let thumb_lookup = if let Some(ref f) = entry.file
                                && let Some(ref tk) = f.thumb_key
                                && !tk.trim().is_empty()
                            {
                                let key = ThumbCacheKey::new(entry.item.id, tk.clone());
                                let bridge_ref = this.bridge.clone();
                                this.thumbs.update(cx, |cache, cx| {
                                    cache.lookup_or_request(key, bridge_ref.as_ref(), cx)
                                })
                            } else {
                                ThumbLookup::Missing
                            };

                            row_el = row_el.child(render_item_card(
                                entry,
                                &category_label,
                                is_selected,
                                thumb_lookup,
                                &this.theme,
                                nav_snapshot.locale,
                                CardCallbacks {
                                    on_select: Self::select_item,
                                    on_quick_look: Self::open_quick_look,
                                    on_tag_click: Self::click_tag,
                                },
                                cx,
                            ));
                        }

                        // Fill incomplete final row with invisible flex spacers for uniform card widths.
                        let rendered = end_idx.saturating_sub(start_idx);
                        for _ in rendered..cols {
                            row_el = row_el.child(div().flex_1().min_w_0());
                        }
                        rows.push(row_el);
                    }
                    rows
                }),
            )
            .track_scroll(&self.scroll_handle)
            .h_full()
            .w_full();

            div()
                .w_full()
                .flex_1()
                .min_h_0()
                .flex()
                .flex_col()
                .gap(px(8.0))
                .child(div().w_full().flex_1().min_h_0().child(list))
                .when(loading_more || has_more, |el| {
                    el.child(
                        div()
                            .flex()
                            .flex_row()
                            .justify_center()
                            .py(px(4.0))
                            .font_family(FONT_MONO)
                            .text_size(px(font_size::XS))
                            .text_color(t.text_muted)
                            .child(if loading_more {
                                i18n::strings(nav.locale).grid_loading_more
                            } else {
                                i18n::strings(nav.locale).grid_scroll_more
                            }),
                    )
                })
                .into_any_element()
        };

        div()
            .size_full()
            .min_w_0()
            .min_h_0()
            .flex()
            .flex_col()
            .p(px(16.0))
            .gap(px(12.0))
            .bg(t.canvas)
            .child(self.render_header(&nav, entry_count, loading, took_ms, cx))
            .when_some(nav.similar_source.as_ref(), |el, sim| {
                el.child(self.render_similar_banner(&sim.title, cx))
            })
            .child(body)
            .when(is_inbox, |el| el.child(self.inbox_composer.clone()))
    }
}
