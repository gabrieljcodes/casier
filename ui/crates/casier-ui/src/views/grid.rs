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
    CARD_HEIGHT, InboxComposerEvent, InboxInlineComposer, format_bytes, render_item_card,
};
use crate::state::{CatalogEntity, CatalogEntry, NavDestination, NavEntity, ReviewSubfilter};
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
        let is_duplicates = {
            let nav = self.nav.read(cx);
            nav.similar_source.is_none()
                && nav.search_query.trim().is_empty()
                && nav.destination == NavDestination::Flow(ListView::Duplicates)
        };
        let cols = if is_duplicates {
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

    fn render_header(
        &self,
        nav: &NavEntity,
        shown_count: usize,
        loading: bool,
        took_ms: Option<u64>,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let t = self.theme;
        let is_review = nav.similar_source.is_none()
            && nav.search_query.trim().is_empty()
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
                        .child(sub.label()),
                );
            }
            header = header.child(chips);
        }

        header
    }

    fn render_similar_banner(&self, title: &str, cx: &mut Context<Self>) -> impl IntoElement {
        let t = self.theme;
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
                            .child("SIMILARES A:"),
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
                    .child("Voltar (Esc)"),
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
                    let canon_label = canonical.map_or_else(
                        || "Canônico: buscando ou ausente...".to_owned(),
                        |c| {
                            let name = c
                                .file
                                .as_ref()
                                .map_or_else(|| c.item.title.clone(), |f| f.original_filename.clone());
                            let cat_slug = c.item.category_slug.as_deref().unwrap_or("biblioteca");
                            format!("Canônico: {name} ({cat_slug})")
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
                                                            .child("QUARENTENA"),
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
                                                    .child("Desfazer"),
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
                                                        .child("Abrir canônico"),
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
                            "Carregando mais duplicatas..."
                        } else {
                            "Role para carregar mais"
                        }),
                )
            })
            .into_any_element()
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
        } else if let Some(ref sim) = nav.similar_source {
            (
                "Nenhum item similar encontrado",
                format!(
                    "Sem vizinhos indexados para \"{}\". Pressione Esc para voltar.",
                    sim.title
                ),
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
        } else if is_duplicates {
            self.render_duplicates_list(entry_count, loading_more, has_more, cx)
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
                                "Carregando mais itens..."
                            } else {
                                "Role para carregar mais"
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
