//! Virtualized responsive item grid (`GridView`) powered by `gpui::uniform_list`.
//!
//! Observes **only** [`NavEntity`], [`CatalogEntity`], and [`ThumbCacheEntity`] — NEVER
//! [`crate::state::TelemetryEntity`] — and is embedded via `.cached(StyleRefinement)` in
//! `CasierShell`, guaranteeing **0 re-renders** during NVML telemetry ticks.

use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use casier_protocol::ListView;
use gpui::{
    Context, Entity, ScrollStrategy, Subscription, UniformListScrollHandle, Window, div,
    prelude::*, px, uniform_list,
};
use uuid::Uuid;

use crate::bridge::DaemonBridge;
use crate::components::{CARD_HEIGHT, render_item_card};
use crate::state::{CatalogEntity, NavDestination, NavEntity, ReviewSubfilter};
use crate::theme::{FONT_MONO, FONT_SANS, Theme, font_size, layout, tabular_nums};
use crate::thumbs::{ThumbCacheEntity, ThumbCacheKey, ThumbLookup};

const MIN_CARD_WIDTH: f32 = 236.0;
const ROW_BOTTOM_GAP: f32 = layout::GRID_GAP;

/// Computes responsive grid column count (`1..=5`) from the available center pane width.
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn compute_grid_columns(available_width_px: f32) -> usize {
    let usable = (available_width_px - 32.0).max(MIN_CARD_WIDTH);
    let cols = ((usable + layout::GRID_GAP) / (MIN_CARD_WIDTH + layout::GRID_GAP)).floor() as usize;
    cols.clamp(1, 5)
}

/// Real virtualized grid view displaying typed media & typographic cards.
pub struct GridView {
    nav: Entity<NavEntity>,
    catalog: Entity<CatalogEntity>,
    thumbs: Entity<ThumbCacheEntity>,
    bridge: Option<Arc<DaemonBridge>>,
    scroll_handle: UniformListScrollHandle,
    last_columns: usize,
    theme: Theme,
    _subs: Vec<Subscription>,
    render_counter: Option<Arc<AtomicUsize>>,
}

impl GridView {
    /// Creates a new [`GridView`] observing only `nav`, `catalog`, and `thumbs`.
    pub fn new(
        nav: Entity<NavEntity>,
        catalog: Entity<CatalogEntity>,
        thumbs: Entity<ThumbCacheEntity>,
        bridge: Option<Arc<DaemonBridge>>,
        cx: &mut Context<Self>,
    ) -> Self {
        let subs = vec![
            cx.observe(&nav, |_this, _entity, cx| cx.notify()),
            cx.observe(&catalog, |_this, _entity, cx| cx.notify()),
            cx.observe(&thumbs, |_this, _entity, cx| cx.notify()),
        ];

        Self {
            nav,
            catalog,
            thumbs,
            bridge,
            scroll_handle: UniformListScrollHandle::new(),
            last_columns: 3,
            theme: Theme::archival_dark(),
            _subs: subs,
            render_counter: None,
        }
    }

    /// Attaches an external render counter for headless render-isolation tests.
    #[must_use]
    pub fn with_render_counter(mut self, counter: Arc<AtomicUsize>) -> Self {
        self.render_counter = Some(counter);
        self
    }

    /// Moves keyboard selection by `delta_x` columns and `delta_y` rows, scrolling into view.
    pub fn navigate_selection(&mut self, delta_x: isize, delta_y: isize, cx: &mut Context<Self>) {
        let cols = isize::try_from(self.last_columns.max(1)).unwrap_or(1);
        let delta = delta_y.saturating_mul(cols).saturating_add(delta_x);
        let selected_idx = self.catalog.update(cx, |cat, cx| {
            let idx = cat.move_selection(delta);
            cx.notify();
            idx
        });
        if let Some(idx) = selected_idx {
            let row = idx / self.last_columns.max(1);
            self.scroll_handle
                .scroll_to_item(row, ScrollStrategy::Nearest);
        }
    }

    fn select_item(&mut self, id: Uuid, cx: &mut Context<Self>) {
        self.catalog.update(cx, |cat, cx| {
            cat.select_id(id);
            cx.notify();
        });
    }

    fn render_header(
        &self,
        nav: &NavEntity,
        shown_count: usize,
        loading: bool,
        took_ms: Option<u64>,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let t = self.theme;
        let is_review = nav.search_query.trim().is_empty()
            && nav.destination == NavDestination::Flow(ListView::Review);

        let mut meta_label = format!("{shown_count} itens");
        if let Some(ms) = took_ms {
            meta_label = format!("{shown_count} resultados · {ms} ms");
        }
        if loading {
            meta_label.push_str(" · carregando...");
        }

        let mut header = div()
            .flex()
            .flex_row()
            .items_center()
            .justify_between()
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
            );

        if is_review {
            let mut chips = div().flex().flex_row().gap(px(4.0));
            for sub in [
                ReviewSubfilter::All,
                ReviewSubfilter::Cooling,
                ReviewSubfilter::NeedsReview,
            ] {
                let active = nav.review_subfilter == sub;
                chips = chips.child(
                    div()
                        .id(gpui::SharedString::from(format!("review-sub-{sub:?}")))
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
                        .child(sub.label()),
                );
            }
            header = header.child(chips);
        }

        header
    }

    fn render_empty_state(
        &self,
        nav: &NavEntity,
        loading: bool,
        error: Option<&str>,
    ) -> impl IntoElement {
        let t = self.theme;
        let (title, subtitle) = if let Some(err) = error {
            ("Falha ao consultar casierd", err.to_owned())
        } else if loading {
            (
                "Carregando catálogo...",
                "Consultando casierd via Unix Domain Socket.".to_owned(),
            )
        } else if !nav.search_query.trim().is_empty() {
            (
                "Nenhum resultado encontrado",
                format!(
                    "Sem correspondências para \"{}\" no modo {}.",
                    nav.search_query.trim(),
                    nav.search_mode.as_str()
                ),
            )
        } else {
            (
                "Nenhum item nesta visão",
                "Novos downloads ou capturas do Chat-Inbox aparecerão aqui automaticamente."
                    .to_owned(),
            )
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
        let is_inbox =
            nav.search_query.trim().is_empty() && nav.destination == NavDestination::Flow(ListView::Inbox);

        // Compute responsive columns from window width minus rail and optional inspector.
        let viewport_w: f32 = window.viewport_size().width.into();
        let inspector_w = if nav.inspector_open {
            layout::INSPECTOR_WIDTH
        } else {
            0.0
        };
        let cols = compute_grid_columns(viewport_w - layout::RAIL_WIDTH - inspector_w);
        self.last_columns = cols;

        let (entry_count, loading, loading_more, has_more, error, took_ms) = {
            let cat = self.catalog.read(cx);
            (
                cat.entries.len(),
                cat.loading,
                cat.loading_more,
                cat.next_cursor.is_some(),
                cat.error.clone(),
                cat.last_took_ms,
            )
        };

        let row_count = entry_count.div_ceil(cols);

        let body = if entry_count == 0 {
            self.render_empty_state(&nav, loading, error.as_deref())
                .into_any_element()
        } else {
            let list = uniform_list(
                "casier-virtual-grid",
                row_count,
                cx.processor(move |this, row_range: std::ops::Range<usize>, _window, cx| {
                    let cat_entries = this.catalog.read(cx).entries.clone();
                    let selected_id = this.catalog.read(cx).selected_id;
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
                        let nav_snapshot = this.nav.read(cx).clone();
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
                                is_selected,
                                thumb_lookup,
                                &this.theme,
                                Self::select_item,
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
                .flex_1()
                .min_h_0()
                .flex()
                .flex_col()
                .gap(px(8.0))
                .child(div().flex_1().min_h_0().child(list))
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
                                "Carregando mais itens..."
                            } else {
                                "Role para carregar mais"
                            }),
                    )
                })
                .into_any_element()
        };

        div()
            .flex_1()
            .h_full()
            .min_h_0()
            .flex()
            .flex_col()
            .p(px(16.0))
            .gap(px(12.0))
            .bg(t.canvas)
            .child(self.render_header(&nav, entry_count, loading, took_ms, cx))
            .child(body)
            .when(is_inbox, |el| {
                el.child(
                    div()
                        .px(px(12.0))
                        .py(px(8.0))
                        .bg(t.card)
                        .border_1()
                        .border_color(t.border_hairline)
                        .rounded(Theme::radius_panel())
                        .font_family(FONT_MONO)
                        .text_size(px(font_size::XS))
                        .text_color(t.text_muted)
                        .child("Chat-Inbox composer inline (URL, nota rápida ou compromisso .ics — Marco 9)"),
                )
            })
    }
}
