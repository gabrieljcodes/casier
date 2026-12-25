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

use casier_protocol::{
    BundleChildEntry, BundleChildKind, ItemDetail, ItemKind, ItemSort, ListView,
};
use gpui::{
    AnyElement, Context, Entity, EventEmitter, Modifiers, Pixels, Point, ScrollStrategy,
    SharedString, Subscription, UniformListScrollHandle, Window, anchored, deferred, div,
    prelude::*, px, uniform_list,
};
use uuid::Uuid;

use crate::bridge::DaemonBridge;
use crate::components::{
    BundleChildCallbacks, CardCallbacks, InboxComposerEvent, InboxInlineComposer, format_bytes,
    render_bundle_child_card, render_bundle_child_list_row, render_item_card,
    render_item_list_row,
};
use crate::i18n;
use crate::state::{
    BundleBrowseState, CatalogEntity, CatalogEntry, MosaicDensity, NavDestination, NavEntity,
    ReviewSubfilter, ViewLayoutMode,
};
use crate::theme::{FONT_MONO, FONT_SANS, Theme, font_size, layout, tabular_nums};
use crate::thumbs::{ThumbCacheEntity, ThumbCacheKey, ThumbLookup};

const ROW_BOTTOM_GAP: f32 = layout::GRID_GAP;
const DUPLICATE_ROW_HEIGHT: f32 = 104.0;
const BUNDLE_CHILD_LIST_ROW_HEIGHT: f32 = 72.0;

#[derive(Debug, Clone)]
enum ContextMenuTarget {
    CatalogItem(Uuid),
    BundleChild(BundleChildEntry),
}

#[derive(Debug, Clone)]
struct ContextMenuState {
    target: ContextMenuTarget,
    position: Point<Pixels>,
}

/// Events emitted by [`GridView`] up to [`crate::views::CasierShell`].
#[derive(Debug, Clone)]
pub enum GridViewEvent {
    /// User clicked a card or duplicate row to select `item_id`.
    ItemSelected(Uuid),
    /// User double-clicked a non-bundle card or chose Quick Look.
    OpenQuickLook(Uuid),
    /// User double-clicked a bundle card or chose "Browse folder".
    BrowseBundle {
        item_id: Uuid,
        bundle_title: String,
        category_label: String,
    },
    /// User opened Quick Look on a previewable child file inside a browsed bundle.
    OpenBundleChildQuickLook {
        bundle_id: Uuid,
        target_rel: String,
    },
    /// User requested opening a path/URL in the default desktop app (`xdg-open`).
    OpenExternal(String),
    /// User requested copying real file(s) (`text/uri-list`) for specific paths or current selection.
    CopyFiles(Vec<PathBuf>),
    /// User requested `MovePicker` for one or multiple selected items.
    OpenMovePicker(Vec<Uuid>),
    /// User requested toggling pin on one or multiple items.
    TogglePinItems { ids: Vec<Uuid>, next_pinned: bool },
    /// User requested `Similares` anchored on an item.
    FindSimilar { item_id: Uuid, title: String },
    /// User clicked a `#tag` chip on a list row to filter by tag.
    TagClicked(String),
    /// User requested `Undo` on one or multiple items.
    UndoItems(Vec<Uuid>),
    /// User clicked `Desfazer` on a duplicate row.
    UndoItem(Uuid),
    /// User clicked `Abrir canônico` on a duplicate row (opens Inspector on canonical item).
    InspectCanonical(Uuid),
    /// User clicked `Thunar` to reveal a local path.
    RevealPath(PathBuf),
    /// User clicked `"Voltar (Esc)"` on the contextual `Similares` banner.
    ExitSimilar,
    /// User clicked `← Back` or root breadcrumb while browsing a bundle.
    ExitBundle,
    /// Inline `Chat-Inbox` composer successfully captured an item.
    InboxCaptured(Box<ItemDetail>),
    /// User pressed `Escape` inside the inline `Chat-Inbox` composer input.
    EscapePressed,
}

/// Computes responsive grid column count from available width and [`MosaicDensity`].
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn compute_grid_columns_for_density(available_width_px: f32, density: MosaicDensity) -> usize {
    let min_w = density.min_card_width();
    let max_cols = match density {
        MosaicDensity::Small => 7,
        MosaicDensity::Medium => 5,
        MosaicDensity::Large => 4,
    };
    let usable = (available_width_px - 32.0).max(min_w);
    let cols = ((usable + layout::GRID_GAP) / (min_w + layout::GRID_GAP)).floor() as usize;
    cols.clamp(1, max_cols)
}

/// Computes responsive grid column count for the default `Medium` density.
#[must_use]
pub fn compute_grid_columns(available_width_px: f32) -> usize {
    compute_grid_columns_for_density(available_width_px, MosaicDensity::Medium)
}

/// Real virtualized explorer grid view displaying clean Mosaic cards (`S | M | L`),
/// Detailed List rows, bundle folder drill-down with breadcrumb, multi-selection bar,
/// right-click context menu, grouped duplicates, contextual `Similares` banner, and
/// `Chat-Inbox` inline composer.
pub struct GridView {
    nav: Entity<NavEntity>,
    catalog: Entity<CatalogEntity>,
    thumbs: Entity<ThumbCacheEntity>,
    inbox_composer: Entity<InboxInlineComposer>,
    bridge: Option<Arc<DaemonBridge>>,
    scroll_handle: UniformListScrollHandle,
    list_scroll_handle: UniformListScrollHandle,
    dup_scroll_handle: UniformListScrollHandle,
    bundle_scroll_handle: UniformListScrollHandle,
    context_menu: Option<ContextMenuState>,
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
            bundle_scroll_handle: UniformListScrollHandle::new(),
            context_menu: None,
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

    /// Dismisses any open right-click context menu. Returns `true` if a menu was open.
    pub fn dismiss_context_menu(&mut self, cx: &mut Context<Self>) -> bool {
        if self.context_menu.take().is_some() {
            cx.notify();
            true
        } else {
            false
        }
    }

    /// Returns whether the floating right-click context menu is currently open.
    #[cfg(test)]
    #[must_use]
    pub const fn is_context_menu_open(&self) -> bool {
        self.context_menu.is_some()
    }

    /// Opens the right-click context menu programmatically in headless tests.
    #[cfg(test)]
    pub fn open_context_menu_for_test(
        &mut self,
        item_id: Uuid,
        position: Point<Pixels>,
        cx: &mut Context<Self>,
    ) {
        self.open_item_context_menu(item_id, position, cx);
    }

    fn select_item(&mut self, id: Uuid, modifiers: Modifiers, cx: &mut Context<Self>) {
        self.context_menu = None;
        self.catalog.update(cx, |cat, cx| {
            if modifiers.shift {
                cat.select_range_to(id);
            } else if modifiers.control || modifiers.platform {
                cat.toggle_selected(id);
            } else {
                cat.select_id(id);
            }
            cx.notify();
        });
        cx.emit(GridViewEvent::ItemSelected(id));
    }

    fn activate_item(&mut self, id: Uuid, cx: &mut Context<Self>) {
        self.context_menu = None;
        let maybe_bundle = {
            let cat = self.catalog.read(cx);
            let nav = self.nav.read(cx);
            cat.entry_by_id(id).and_then(|e| {
                if e.item.kind == ItemKind::Bundle {
                    let cat_label = e.item.category_slug.as_deref().map_or_else(
                        || i18n::strings(nav.locale).ql_uncategorized.to_owned(),
                        |slug| nav.category_folder_label(slug),
                    );
                    Some((e.item.title.clone(), cat_label))
                } else {
                    None
                }
            })
        };
        if let Some((bundle_title, category_label)) = maybe_bundle {
            cx.emit(GridViewEvent::BrowseBundle {
                item_id: id,
                bundle_title,
                category_label,
            });
        } else {
            cx.emit(GridViewEvent::OpenQuickLook(id));
        }
    }

    fn open_item_context_menu(&mut self, id: Uuid, pos: Point<Pixels>, cx: &mut Context<Self>) {
        let already_selected = self.catalog.read(cx).is_selected(id);
        if !already_selected {
            self.catalog.update(cx, |cat, cx| {
                cat.select_id(id);
                cx.notify();
            });
            cx.emit(GridViewEvent::ItemSelected(id));
        }
        self.context_menu = Some(ContextMenuState {
            target: ContextMenuTarget::CatalogItem(id),
            position: pos,
        });
        cx.notify();
    }

    fn select_bundle_child(&mut self, rel: String, modifiers: Modifiers, cx: &mut Context<Self>) {
        self.context_menu = None;
        self.catalog.update(cx, |cat, cx| {
            if modifiers.shift {
                cat.select_child_range_to(&rel);
            } else if modifiers.control || modifiers.platform {
                cat.toggle_child_selected(rel);
            } else {
                cat.select_child_single(rel);
            }
            cx.notify();
        });
    }

    fn activate_bundle_child(&mut self, child: BundleChildEntry, cx: &mut Context<Self>) {
        self.context_menu = None;
        if child.is_dir {
            self.nav.update(cx, |n, cx| {
                n.navigate_bundle_subpath(child.rel_path);
                cx.notify();
            });
        } else if matches!(
            child.kind,
            BundleChildKind::Image | BundleChildKind::Video | BundleChildKind::Document
        ) && let Some(bundle_id) = self.nav.read(cx).browse_bundle.as_ref().map(|b| b.item_id)
        {
            cx.emit(GridViewEvent::OpenBundleChildQuickLook {
                bundle_id,
                target_rel: child.rel_path,
            });
        } else {
            cx.emit(GridViewEvent::OpenExternal(
                child.abs_path.to_string_lossy().into_owned(),
            ));
        }
    }

    fn open_child_context_menu(
        &mut self,
        child: BundleChildEntry,
        pos: Point<Pixels>,
        cx: &mut Context<Self>,
    ) {
        let already = self.catalog.read(cx).is_child_selected(&child.rel_path);
        if !already {
            let rel = child.rel_path.clone();
            self.catalog.update(cx, |cat, cx| {
                cat.select_child_single(rel);
                cx.notify();
            });
        }
        self.context_menu = Some(ContextMenuState {
            target: ContextMenuTarget::BundleChild(child),
            position: pos,
        });
        cx.notify();
    }

    #[allow(clippy::unused_self)]
    fn click_tag(&mut self, tag: String, cx: &mut Context<Self>) {
        cx.emit(GridViewEvent::TagClicked(tag));
    }

    fn drag_paths_for_item(cat: &CatalogEntity, entry: &CatalogEntry) -> Vec<(PathBuf, bool)> {
        if cat.selected_ids.len() > 1 && cat.selected_ids.contains(&entry.item.id) {
            return cat
                .entries
                .iter()
                .filter(|e| cat.selected_ids.contains(&e.item.id))
                .filter_map(|e| {
                    e.file
                        .as_ref()
                        .map(|f| (PathBuf::from(&f.current_path), e.item.kind == ItemKind::Bundle))
                })
                .collect();
        }
        entry
            .file
            .as_ref()
            .map_or_default(|f| vec![(PathBuf::from(&f.current_path), entry.item.kind == ItemKind::Bundle)])
    }

    fn drag_paths_for_child(cat: &CatalogEntity, child: &BundleChildEntry) -> Vec<(PathBuf, bool)> {
        if cat.selected_child_rels.len() > 1 && cat.selected_child_rels.contains(&child.rel_path) {
            return cat
                .bundle_children
                .iter()
                .filter(|c| cat.selected_child_rels.contains(&c.rel_path))
                .map(|c| (c.abs_path.clone(), c.is_dir))
                .collect();
        }
        vec![(child.abs_path.clone(), child.is_dir)]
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
        } else if is_plain_view
            && nav.active_tag.is_none()
            && nav.active_person.is_none()
            && view_total > shown_count as u64
        {
            format!("{shown_count} / {view_total} {}", s.grid_items_suffix)
        } else {
            format!("{shown_count} {}", s.grid_items_suffix)
        };
        if loading {
            meta_label.push_str(" · ");
            meta_label.push_str(s.grid_loading_suffix);
        }

        let mut right_controls = div().flex().flex_row().items_center().gap(px(6.0));

        if let Some(ref active_person) = nav.active_person {
            let person_label = active_person
                .name
                .as_deref()
                .unwrap_or(s.people_unnamed_label);
            right_controls = right_controls.child(
                div()
                    .id("grid-active-person-chip")
                    .px(px(8.0))
                    .py(px(3.0))
                    .bg(t.brass_subtle)
                    .border_1()
                    .border_color(t.brass)
                    .rounded(Theme::radius_control())
                    .font_family(FONT_MONO)
                    .text_size(px(font_size::XS))
                    .text_color(t.brass)
                    .hover(|st| st.bg(t.hover))
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.nav.update(cx, |n, cx| {
                            n.set_person_filter(None);
                            cx.notify();
                        });
                    }))
                    .child(format!("{} {person_label} ×", s.grid_person_chip_prefix)),
            );
        }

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

        // Sort selector (plain views, outside bundle drill-down)
        if is_plain_view && nav.browse_bundle.is_none() {
            let mut sort_group = div()
                .flex()
                .flex_row()
                .bg(t.rail)
                .border_1()
                .border_color(t.border_hairline)
                .rounded(Theme::radius_control())
                .overflow_hidden();
            for (idx, (sort_opt, label)) in [
                (ItemSort::Recent, s.sort_recent),
                (ItemSort::NameAsc, s.sort_name),
                (ItemSort::SizeDesc, s.sort_size),
                (ItemSort::TypeAsc, s.sort_type),
            ]
            .into_iter()
            .enumerate()
            {
                let active = nav.sort_order == sort_opt;
                let mut btn = div()
                    .id(SharedString::from(format!("grid-sort-{}", sort_opt.as_str())))
                    .px(px(7.0))
                    .py(px(3.0))
                    .bg(if active { t.brass_subtle } else { t.rail })
                    .font_family(FONT_MONO)
                    .text_size(px(10.0))
                    .text_color(if active { t.brass } else { t.text_muted })
                    .hover(|st| st.bg(t.hover))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.nav.update(cx, |n, cx| {
                            if n.sort_order != sort_opt {
                                n.sort_order = sort_opt;
                                cx.notify();
                            }
                        });
                    }))
                    .child(label);
                if idx > 0 {
                    btn = btn.border_l_1().border_color(t.border_hairline);
                }
                sort_group = sort_group.child(btn);
            }
            right_controls = right_controls.child(sort_group);
        }

        // Density / Zoom toggle (S | M | L) in Mosaic mode
        let is_mosaic = nav.layout_mode == ViewLayoutMode::Mosaic;
        if is_mosaic {
            let mut zoom_group = div()
                .flex()
                .flex_row()
                .bg(t.rail)
                .border_1()
                .border_color(t.border_hairline)
                .rounded(Theme::radius_control())
                .overflow_hidden();
            for (idx, dens) in [
                MosaicDensity::Small,
                MosaicDensity::Medium,
                MosaicDensity::Large,
            ]
            .into_iter()
            .enumerate()
            {
                let active = nav.mosaic_density == dens;
                let mut btn = div()
                    .id(SharedString::from(format!("grid-zoom-{}", dens.label())))
                    .px(px(6.0))
                    .py(px(3.0))
                    .bg(if active { t.card } else { t.rail })
                    .font_family(FONT_MONO)
                    .text_size(px(10.0))
                    .text_color(if active { t.brass } else { t.text_muted })
                    .hover(|st| st.bg(t.hover))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.nav.update(cx, |n, cx| {
                            if n.mosaic_density != dens {
                                n.mosaic_density = dens;
                                cx.notify();
                            }
                        });
                    }))
                    .child(dens.label());
                if idx > 0 {
                    btn = btn.border_l_1().border_color(t.border_hairline);
                }
                zoom_group = zoom_group.child(btn);
            }
            right_controls = right_controls.child(zoom_group);
        }

        // View mode toggle: Mosaico | Lista Detalhada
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

        let left_title: AnyElement = if let Some(ref b) = nav.browse_bundle {
            self.render_bundle_breadcrumb(b, shown_count, loading, s, cx)
                .into_any_element()
        } else {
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
                )
                .into_any_element()
        };

        div()
            .flex()
            .flex_row()
            .items_center()
            .justify_between()
            .gap(px(10.0))
            .pb(px(10.0))
            .border_b_1()
            .border_color(t.border_hairline)
            .child(left_title)
            .child(right_controls)
    }

    #[allow(clippy::too_many_lines)]
    fn render_bundle_breadcrumb(
        &self,
        bundle: &BundleBrowseState,
        child_count: usize,
        loading: bool,
        s: &i18n::Strings,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let t = self.theme;
        let mut bar = div()
            .min_w_0()
            .flex()
            .flex_row()
            .items_center()
            .gap(px(6.0))
            .child(
                div()
                    .id("bundle-breadcrumb-back")
                    .px(px(7.0))
                    .py(px(3.0))
                    .bg(t.card)
                    .border_1()
                    .border_color(t.border_strong)
                    .rounded(Theme::radius_control())
                    .font_family(FONT_MONO)
                    .text_size(px(10.0))
                    .text_color(t.text_primary)
                    .hover(|st| st.bg(t.hover))
                    .on_click(cx.listener(|this, _, _, cx| {
                        let exited = this.nav.update(cx, |n, cx| {
                            let (changed, exited) = n.step_up_bundle();
                            if changed {
                                cx.notify();
                            }
                            exited
                        });
                        if exited {
                            cx.emit(GridViewEvent::ExitBundle);
                        }
                    }))
                    .child(s.bundle_back),
            )
            // Root category segment -> exits bundle back to catalog
            .child(
                div()
                    .id("bundle-crumb-root")
                    .font_family(FONT_MONO)
                    .text_size(px(font_size::XS))
                    .text_color(t.text_muted)
                    .hover(|st| st.text_color(t.text_primary))
                    .on_click(cx.listener(|_, _, _, cx| {
                        cx.emit(GridViewEvent::ExitBundle);
                    }))
                    .child(bundle.category_label.clone()),
            )
            .child(
                div()
                    .font_family(FONT_MONO)
                    .text_size(px(font_size::XS))
                    .text_color(t.text_muted)
                    .child("/"),
            )
            // Bundle root segment
            .child(
                div()
                    .id("bundle-crumb-bundle")
                    .font_family(FONT_MONO)
                    .text_size(px(font_size::XS))
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .text_color(if bundle.subpath.is_empty() {
                        t.brass
                    } else {
                        t.text_secondary
                    })
                    .hover(|st| st.text_color(t.brass_hover))
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.nav.update(cx, |n, cx| {
                            n.navigate_bundle_subpath(String::new());
                            cx.notify();
                        });
                    }))
                    .child(bundle.bundle_title.clone()),
            );

        if !bundle.subpath.is_empty() {
            let parts: Vec<&str> = bundle.subpath.split('/').filter(|p| !p.is_empty()).collect();
            let mut acc = String::new();
            for (idx, part) in parts.iter().enumerate() {
                if !acc.is_empty() {
                    acc.push('/');
                }
                acc.push_str(part);
                let target_sub = acc.clone();
                let is_last = idx + 1 == parts.len();
                bar = bar
                    .child(
                        div()
                            .font_family(FONT_MONO)
                            .text_size(px(font_size::XS))
                            .text_color(t.text_muted)
                            .child("/"),
                    )
                    .child(
                        div()
                            .id(SharedString::from(format!("bundle-crumb-sub-{idx}")))
                            .font_family(FONT_MONO)
                            .text_size(px(font_size::XS))
                            .font_weight(if is_last {
                                gpui::FontWeight::SEMIBOLD
                            } else {
                                gpui::FontWeight::NORMAL
                            })
                            .text_color(if is_last { t.brass } else { t.text_secondary })
                            .hover(|st| st.text_color(t.brass_hover))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.nav.update(cx, |n, cx| {
                                    n.navigate_bundle_subpath(target_sub.clone());
                                    cx.notify();
                                });
                            }))
                            .child((*part).to_owned()),
                    );
            }
        }

        let count_text = if loading {
            format!("{child_count} {} · {}", s.grid_items_suffix, s.grid_loading_suffix)
        } else {
            format!("{child_count} {}", s.grid_items_suffix)
        };
        bar.child(
            div()
                .pl(px(4.0))
                .font_family(FONT_MONO)
                .text_size(px(font_size::XS))
                .text_color(t.text_muted)
                .font_features(tabular_nums())
                .child(count_text),
        )
    }

    #[allow(clippy::too_many_lines)]
    fn render_multi_select_bar(
        &self,
        in_bundle: bool,
        count: usize,
        locale: casier_protocol::UiLocale,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let t = self.theme;
        let s = i18n::strings(locale);
        let mut actions = div().flex().flex_row().items_center().gap(px(6.0));
        if !in_bundle {
            actions = actions.child(selection_bar_btn(
                "sel-act-move",
                s.sel_move,
                true,
                &t,
                cx.listener(|this, _, _, cx| {
                    let ids = this.catalog.read(cx).effective_selected_ids();
                    if !ids.is_empty() {
                        cx.emit(GridViewEvent::OpenMovePicker(ids));
                    }
                }),
            ));
        }
        actions = actions.child(selection_bar_btn(
            "sel-act-copy",
            s.sel_copy,
            false,
            &t,
            cx.listener(move |this, _, _, cx| {
                let paths: Vec<PathBuf> = if in_bundle {
                    this.catalog
                        .read(cx)
                        .effective_selected_children()
                        .into_iter()
                        .map(|c| c.abs_path)
                        .collect()
                } else {
                    let cat = this.catalog.read(cx);
                    cat.effective_selected_ids()
                        .into_iter()
                        .filter_map(|id| {
                            cat.entry_by_id(id)
                                .and_then(|e| e.file.as_ref())
                                .map(|f| PathBuf::from(&f.current_path))
                        })
                        .collect()
                };
                if !paths.is_empty() {
                    cx.emit(GridViewEvent::CopyFiles(paths));
                }
            }),
        ));
        if !in_bundle {
            actions = actions
                .child(selection_bar_btn(
                    "sel-act-pin",
                    s.sel_pin,
                    false,
                    &t,
                    cx.listener(|this, _, _, cx| {
                        let (ids, next_pinned) = {
                            let cat = this.catalog.read(cx);
                            let ids = cat.effective_selected_ids();
                            let any_unpinned = ids
                                .iter()
                                .filter_map(|id| cat.entry_by_id(*id))
                                .any(|e| !e.item.pinned);
                            (ids, any_unpinned)
                        };
                        if !ids.is_empty() {
                            cx.emit(GridViewEvent::TogglePinItems { ids, next_pinned });
                        }
                    }),
                ))
                .child(selection_bar_btn(
                    "sel-act-undo",
                    s.sel_undo,
                    false,
                    &t,
                    cx.listener(|this, _, _, cx| {
                        let ids = this.catalog.read(cx).effective_selected_ids();
                        if !ids.is_empty() {
                            cx.emit(GridViewEvent::UndoItems(ids));
                        }
                    }),
                ));
        }
        actions = actions.child(selection_bar_btn(
            "sel-act-clear",
            s.sel_clear,
            false,
            &t,
            cx.listener(move |this, _, _, cx| {
                this.catalog.update(cx, |cat, cx| {
                    if in_bundle {
                        cat.clear_child_multi_selection();
                    } else {
                        cat.clear_multi_selection();
                    }
                    cx.notify();
                });
            }),
        ));

        div()
            .px(px(10.0))
            .py(px(6.0))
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
                    .font_family(FONT_MONO)
                    .text_size(px(font_size::XS))
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .text_color(t.brass)
                    .font_features(tabular_nums())
                    .child(format!("{count} {}", s.sel_count_suffix)),
            )
            .child(actions)
    }

    #[allow(clippy::too_many_lines)]
    fn render_context_menu(
        &self,
        menu: &ContextMenuState,
        locale: casier_protocol::UiLocale,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = self.theme;
        let s = i18n::strings(locale);
        let mut panel = div()
            .id("casier-grid-context-menu")
            .w(px(210.0))
            .p(px(4.0))
            .bg(t.elevated)
            .border_1()
            .border_color(t.border_strong)
            .rounded(Theme::radius_panel())
            .flex()
            .flex_col()
            .gap(px(2.0))
            .occlude()
            .on_scroll(|_, _, cx| cx.stop_propagation())
            .on_mouse_down_out(cx.listener(|this, _, _, cx| {
                this.dismiss_context_menu(cx);
            }));

        match &menu.target {
            ContextMenuTarget::CatalogItem(item_id) => {
                let id = *item_id;
                let entry_opt = self.catalog.read(cx).entry_by_id(id).cloned();
                let Some(entry) = entry_opt else {
                    return div().into_any_element();
                };
                let is_bundle = entry.item.kind == ItemKind::Bundle;
                let title = entry.item.title.clone();
                let pinned = entry.item.pinned;
                let cat_label = entry.item.category_slug.as_deref().map_or_else(
                    || s.ql_uncategorized.to_owned(),
                    |slug| self.nav.read(cx).category_folder_label(slug),
                );
                let open_target = entry
                    .file
                    .as_ref()
                    .map(|f| f.current_path.clone())
                    .or_else(|| entry.item.origin_url.clone())
                    .or_else(|| entry.item.mirror_md_path.clone());
                let reveal_path = entry
                    .file
                    .as_ref()
                    .map(|f| PathBuf::from(&f.current_path))
                    .or_else(|| entry.item.mirror_md_path.as_ref().map(PathBuf::from));
                let copy_paths: Vec<PathBuf> = {
                    let cat = self.catalog.read(cx);
                    Self::drag_paths_for_item(cat, &entry)
                        .into_iter()
                        .map(|(p, _)| p)
                        .collect()
                };

                if let Some(target) = open_target {
                    panel = panel.child(ctx_menu_row(
                        "ctx-open",
                        s.ctx_open,
                        &t,
                        cx.listener(move |this, _, _, cx| {
                            this.dismiss_context_menu(cx);
                            cx.emit(GridViewEvent::OpenExternal(target.clone()));
                        }),
                    ));
                }
                panel = panel.child(ctx_menu_row(
                    "ctx-ql",
                    s.ctx_quick_look,
                    &t,
                    cx.listener(move |this, _, _, cx| {
                        this.dismiss_context_menu(cx);
                        cx.emit(GridViewEvent::OpenQuickLook(id));
                    }),
                ));
                if is_bundle {
                    let b_title = title.clone();
                    let b_cat = cat_label.clone();
                    panel = panel.child(ctx_menu_row(
                        "ctx-browse",
                        s.ctx_browse_folder,
                        &t,
                        cx.listener(move |this, _, _, cx| {
                            this.dismiss_context_menu(cx);
                            cx.emit(GridViewEvent::BrowseBundle {
                                item_id: id,
                                bundle_title: b_title.clone(),
                                category_label: b_cat.clone(),
                            });
                        }),
                    ));
                }
                if !copy_paths.is_empty() {
                    panel = panel.child(ctx_menu_row(
                        "ctx-copy",
                        s.ctx_copy_file,
                        &t,
                        cx.listener(move |this, _, _, cx| {
                            this.dismiss_context_menu(cx);
                            cx.emit(GridViewEvent::CopyFiles(copy_paths.clone()));
                        }),
                    ));
                }
                panel = panel
                    .child(div().h(px(1.0)).my(px(2.0)).bg(t.border_hairline))
                    .child(ctx_menu_row(
                        "ctx-move",
                        s.ctx_move_to,
                        &t,
                        cx.listener(move |this, _, _, cx| {
                            this.dismiss_context_menu(cx);
                            let ids = {
                                let cat = this.catalog.read(cx);
                                if cat.selected_ids.len() > 1 && cat.selected_ids.contains(&id) {
                                    cat.effective_selected_ids()
                                } else {
                                    vec![id]
                                }
                            };
                            cx.emit(GridViewEvent::OpenMovePicker(ids));
                        }),
                    ))
                    .child(ctx_menu_row(
                        "ctx-similar",
                        s.ctx_find_similar,
                        &t,
                        cx.listener(move |this, _, _, cx| {
                            this.dismiss_context_menu(cx);
                            cx.emit(GridViewEvent::FindSimilar {
                                item_id: id,
                                title: title.clone(),
                            });
                        }),
                    ));
                if let Some(rp) = reveal_path {
                    panel = panel.child(ctx_menu_row(
                        "ctx-reveal",
                        s.ctx_reveal_thunar,
                        &t,
                        cx.listener(move |this, _, _, cx| {
                            this.dismiss_context_menu(cx);
                            cx.emit(GridViewEvent::RevealPath(rp.clone()));
                        }),
                    ));
                }
                panel = panel
                    .child(div().h(px(1.0)).my(px(2.0)).bg(t.border_hairline))
                    .child(ctx_menu_row(
                        "ctx-pin",
                        if pinned { s.ctx_unpin } else { s.ctx_pin },
                        &t,
                        cx.listener(move |this, _, _, cx| {
                            this.dismiss_context_menu(cx);
                            cx.emit(GridViewEvent::TogglePinItems {
                                ids: vec![id],
                                next_pinned: !pinned,
                            });
                        }),
                    ))
                    .child(ctx_menu_row(
                        "ctx-undo",
                        s.ctx_undo,
                        &t,
                        cx.listener(move |this, _, _, cx| {
                            this.dismiss_context_menu(cx);
                            cx.emit(GridViewEvent::UndoItems(vec![id]));
                        }),
                    ));
            }
            ContextMenuTarget::BundleChild(child) => {
                let child = child.clone();
                let copy_paths: Vec<PathBuf> = {
                    let cat = self.catalog.read(cx);
                    Self::drag_paths_for_child(cat, &child)
                        .into_iter()
                        .map(|(p, _)| p)
                        .collect()
                };
                if child.is_dir {
                    let sub_rel = child.rel_path.clone();
                    panel = panel.child(ctx_menu_row(
                        "ctx-child-browse",
                        s.ctx_browse_folder,
                        &t,
                        cx.listener(move |this, _, _, cx| {
                            this.dismiss_context_menu(cx);
                            this.nav.update(cx, |n, cx| {
                                n.navigate_bundle_subpath(sub_rel.clone());
                                cx.notify();
                            });
                        }),
                    ));
                } else {
                    let open_p = child.abs_path.to_string_lossy().into_owned();
                    panel = panel.child(ctx_menu_row(
                        "ctx-child-open",
                        s.ctx_open,
                        &t,
                        cx.listener(move |this, _, _, cx| {
                            this.dismiss_context_menu(cx);
                            cx.emit(GridViewEvent::OpenExternal(open_p.clone()));
                        }),
                    ));
                    if matches!(
                        child.kind,
                        BundleChildKind::Image | BundleChildKind::Video | BundleChildKind::Document
                    ) && let Some(bundle_id) =
                        self.nav.read(cx).browse_bundle.as_ref().map(|b| b.item_id)
                    {
                        let rel = child.rel_path.clone();
                        panel = panel.child(ctx_menu_row(
                            "ctx-child-ql",
                            s.ctx_quick_look,
                            &t,
                            cx.listener(move |this, _, _, cx| {
                                this.dismiss_context_menu(cx);
                                cx.emit(GridViewEvent::OpenBundleChildQuickLook {
                                    bundle_id,
                                    target_rel: rel.clone(),
                                });
                            }),
                        ));
                    }
                }
                if !copy_paths.is_empty() {
                    panel = panel.child(ctx_menu_row(
                        "ctx-child-copy",
                        s.ctx_copy_file,
                        &t,
                        cx.listener(move |this, _, _, cx| {
                            this.dismiss_context_menu(cx);
                            cx.emit(GridViewEvent::CopyFiles(copy_paths.clone()));
                        }),
                    ));
                }
                let rp = child.abs_path.clone();
                panel = panel.child(ctx_menu_row(
                    "ctx-child-reveal",
                    s.ctx_reveal_thunar,
                    &t,
                    cx.listener(move |this, _, _, cx| {
                        this.dismiss_context_menu(cx);
                        cx.emit(GridViewEvent::RevealPath(rp.clone()));
                    }),
                ));
            }
        }

        deferred(
            anchored()
                .position(menu.position)
                .snap_to_window_with_margin(px(8.0))
                .child(panel),
        )
        .with_priority(2)
        .into_any_element()
    }

    #[allow(clippy::too_many_lines)]
    fn render_bundle_children_body(
        &self,
        bundle: &BundleBrowseState,
        cols: usize,
        density: MosaicDensity,
        is_list_mode: bool,
        locale: casier_protocol::UiLocale,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = self.theme;
        let s = i18n::strings(locale);
        let (child_count, loading, error) = {
            let cat = self.catalog.read(cx);
            (cat.bundle_children.len(), cat.bundle_loading, cat.bundle_error.clone())
        };
        if loading && child_count == 0 {
            return div()
                .flex_1()
                .size_full()
                .flex()
                .items_center()
                .justify_center()
                .font_family(FONT_MONO)
                .text_size(px(font_size::SM))
                .text_color(t.text_muted)
                .child(s.bundle_loading)
                .into_any_element();
        }
        if let Some(err) = error {
            return div()
                .flex_1()
                .size_full()
                .flex()
                .items_center()
                .justify_center()
                .font_family(FONT_MONO)
                .text_size(px(font_size::XS))
                .text_color(t.status_error)
                .child(err)
                .into_any_element();
        }
        if child_count == 0 {
            return div()
                .flex_1()
                .size_full()
                .flex()
                .items_center()
                .justify_center()
                .font_family(FONT_SANS)
                .text_size(px(font_size::SM))
                .text_color(t.text_muted)
                .child(s.bundle_empty)
                .into_any_element();
        }

        let bundle_id = bundle.item_id;
        if is_list_mode {
            let list = uniform_list(
                "casier-bundle-child-list",
                child_count,
                cx.processor(move |this, range: std::ops::Range<usize>, _window, cx| {
                    let children = this.catalog.read(cx).bundle_children.clone();
                    let nav_locale = this.nav.read(cx).locale;
                    let mut pinned_keys = HashSet::new();
                    for ch in &children[range.start.saturating_sub(2)..(range.end + 2).min(children.len())]
                    {
                        if matches!(ch.kind, BundleChildKind::Image | BundleChildKind::Video) {
                            pinned_keys.insert(ThumbCacheKey::new(
                                bundle_id,
                                format!("child:{}", ch.rel_path),
                            ));
                        }
                    }
                    this.thumbs.update(cx, |cache, _| cache.set_viewport_keys(pinned_keys));

                    let mut rows = Vec::with_capacity(range.len());
                    for idx in range {
                        let Some(ch) = children.get(idx) else {
                            continue;
                        };
                        let (is_sel, drag_paths) = {
                            let cat = this.catalog.read(cx);
                            (
                                cat.is_child_selected(&ch.rel_path),
                                Self::drag_paths_for_child(cat, ch),
                            )
                        };
                        let thumb_lookup = if matches!(
                            ch.kind,
                            BundleChildKind::Image | BundleChildKind::Video
                        ) {
                            let bridge_ref = this.bridge.clone();
                            this.thumbs.update(cx, |cache, cx| {
                                cache.lookup_or_request_bundle_child(
                                    bundle_id,
                                    &ch.rel_path,
                                    256,
                                    bridge_ref.as_ref(),
                                    cx,
                                )
                            })
                        } else {
                            ThumbLookup::Missing
                        };
                        rows.push(render_bundle_child_list_row(
                            ch,
                            is_sel,
                            thumb_lookup,
                            drag_paths,
                            &this.theme,
                            nav_locale,
                            BundleChildCallbacks {
                                on_select: Self::select_bundle_child,
                                on_activate: Self::activate_bundle_child,
                                on_context_menu: Self::open_child_context_menu,
                            },
                            cx,
                        ));
                    }
                    let _ = BUNDLE_CHILD_LIST_ROW_HEIGHT;
                    rows
                }),
            )
            .track_scroll(&self.bundle_scroll_handle)
            .h_full()
            .w_full();
            return div().w_full().flex_1().min_h_0().child(list).into_any_element();
        }

        let row_count = child_count.div_ceil(cols);
        let card_h = density.card_height();
        let list = uniform_list(
            "casier-bundle-child-grid",
            row_count,
            cx.processor(move |this, row_range: std::ops::Range<usize>, _window, cx| {
                let children = this.catalog.read(cx).bundle_children.clone();
                let nav_locale = this.nav.read(cx).locale;
                let total_rows = children.len().div_ceil(cols);
                let mut pinned_keys = HashSet::new();
                for r in row_range.start.saturating_sub(1)..(row_range.end + 1).min(total_rows) {
                    let s_idx = r * cols;
                    let e_idx = (s_idx + cols).min(children.len());
                    for ch in &children[s_idx..e_idx] {
                        if matches!(ch.kind, BundleChildKind::Image | BundleChildKind::Video) {
                            pinned_keys.insert(ThumbCacheKey::new(
                                bundle_id,
                                format!("child:{}", ch.rel_path),
                            ));
                        }
                    }
                }
                this.thumbs.update(cx, |cache, _| cache.set_viewport_keys(pinned_keys));

                let mut rows = Vec::with_capacity(row_range.len());
                for row_idx in row_range {
                    let s_idx = row_idx * cols;
                    let e_idx = (s_idx + cols).min(children.len());
                    let mut row_el = div()
                        .w_full()
                        .h(px(card_h + ROW_BOTTOM_GAP))
                        .pb(px(ROW_BOTTOM_GAP))
                        .flex()
                        .flex_row()
                        .gap(px(layout::GRID_GAP));

                    for ch in &children[s_idx..e_idx] {
                        let (is_sel, drag_paths) = {
                            let cat = this.catalog.read(cx);
                            (
                                cat.is_child_selected(&ch.rel_path),
                                Self::drag_paths_for_child(cat, ch),
                            )
                        };
                        let thumb_lookup = if matches!(
                            ch.kind,
                            BundleChildKind::Image | BundleChildKind::Video
                        ) {
                            let bridge_ref = this.bridge.clone();
                            this.thumbs.update(cx, |cache, cx| {
                                cache.lookup_or_request_bundle_child(
                                    bundle_id,
                                    &ch.rel_path,
                                    384,
                                    bridge_ref.as_ref(),
                                    cx,
                                )
                            })
                        } else {
                            ThumbLookup::Missing
                        };
                        row_el = row_el.child(render_bundle_child_card(
                            ch,
                            is_sel,
                            density,
                            thumb_lookup,
                            drag_paths,
                            &this.theme,
                            nav_locale,
                            BundleChildCallbacks {
                                on_select: Self::select_bundle_child,
                                on_activate: Self::activate_bundle_child,
                                on_context_menu: Self::open_child_context_menu,
                            },
                            cx,
                        ));
                    }
                    let rendered = e_idx.saturating_sub(s_idx);
                    for _ in rendered..cols {
                        row_el = row_el.child(div().flex_1().min_w_0());
                    }
                    rows.push(row_el);
                }
                rows
            }),
        )
        .track_scroll(&self.bundle_scroll_handle)
        .h_full()
        .w_full();

        div().w_full().flex_1().min_h_0().child(list).into_any_element()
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
                                        this.select_item(item_id, Modifiers::none(), cx);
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
        let density = nav.mosaic_density;
        let card_h = density.card_height();
        let cols = compute_grid_columns_for_density(
            viewport_w - layout::RAIL_WIDTH - inspector_w,
            density,
        );
        self.last_columns = cols;

        let (
            entry_count,
            loading,
            has_settled,
            loading_more,
            has_more,
            error,
            took_ms,
            multi_sel_count,
            bundle_child_count,
            bundle_loading,
            bundle_multi_sel_count,
        ) = {
            let cat = self.catalog.read(cx);
            (
                cat.entries.len(),
                cat.loading,
                cat.has_settled,
                cat.loading_more,
                cat.next_cursor.is_some(),
                cat.error.clone(),
                cat.last_took_ms,
                cat.selected_ids.len(),
                cat.bundle_children.len(),
                cat.bundle_loading,
                cat.selected_child_rels.len(),
            )
        };

        let row_count = entry_count.div_ceil(cols);
        let in_bundle = nav.browse_bundle.is_some();
        let header_count = if in_bundle {
            bundle_child_count
        } else {
            entry_count
        };
        let header_loading = if in_bundle { bundle_loading } else { loading };
        let active_multi_count = if in_bundle {
            bundle_multi_sel_count
        } else {
            multi_sel_count
        };

        let body = if let Some(ref bundle) = nav.browse_bundle {
            self.render_bundle_children_body(
                bundle,
                cols,
                density,
                nav.layout_mode == ViewLayoutMode::List,
                nav.locale,
                cx,
            )
        } else if entry_count == 0 {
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
                        let (is_selected, drag_paths) = {
                            let cat = this.catalog.read(cx);
                            (
                                cat.is_selected(entry.item.id),
                                Self::drag_paths_for_item(cat, entry),
                            )
                        };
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
                            drag_paths,
                            &this.theme,
                            nav_snapshot.locale,
                            CardCallbacks {
                                on_select: Self::select_item,
                                on_activate: Self::activate_item,
                                on_context_menu: Self::open_item_context_menu,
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
                            .h(px(card_h + ROW_BOTTOM_GAP))
                            .pb(px(ROW_BOTTOM_GAP))
                            .flex()
                            .flex_row()
                            .gap(px(layout::GRID_GAP));

                        for entry in &cat_entries[start_idx..end_idx] {
                            let (is_selected, drag_paths) = {
                                let cat = this.catalog.read(cx);
                                (
                                    cat.is_selected(entry.item.id),
                                    Self::drag_paths_for_item(cat, entry),
                                )
                            };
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
                                density,
                                thumb_lookup,
                                drag_paths,
                                &this.theme,
                                nav_snapshot.locale,
                                CardCallbacks {
                                    on_select: Self::select_item,
                                    on_activate: Self::activate_item,
                                    on_context_menu: Self::open_item_context_menu,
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

        let ctx_menu_el = self
            .context_menu
            .as_ref()
            .map(|menu| self.render_context_menu(menu, nav.locale, cx));

        div()
            .size_full()
            .min_w_0()
            .min_h_0()
            .flex()
            .flex_col()
            .p(px(16.0))
            .gap(px(10.0))
            .bg(t.canvas)
            .child(self.render_header(&nav, header_count, header_loading, took_ms, cx))
            .when(active_multi_count > 1, |el| {
                el.child(self.render_multi_select_bar(
                    in_bundle,
                    active_multi_count,
                    nav.locale,
                    cx,
                ))
            })
            .when_some(nav.similar_source.as_ref(), |el, sim| {
                el.child(self.render_similar_banner(&sim.title, cx))
            })
            .child(body)
            .when(is_inbox && !in_bundle, |el| {
                el.child(self.inbox_composer.clone())
            })
            .when_some(ctx_menu_el, gpui::ParentElement::child)
    }
}

fn selection_bar_btn(
    id: &'static str,
    label: &'static str,
    accent: bool,
    t: &Theme,
    on_click: impl Fn(&gpui::ClickEvent, &mut Window, &mut gpui::App) + 'static,
) -> impl IntoElement {
    let theme = *t;
    div()
        .id(id)
        .px(px(8.0))
        .py(px(3.0))
        .bg(if accent { theme.brass } else { theme.card })
        .border_1()
        .border_color(if accent {
            theme.brass
        } else {
            theme.border_strong
        })
        .rounded(Theme::radius_control())
        .font_family(FONT_MONO)
        .text_size(px(10.0))
        .font_weight(if accent {
            gpui::FontWeight::SEMIBOLD
        } else {
            gpui::FontWeight::NORMAL
        })
        .text_color(if accent {
            theme.text_inverse
        } else {
            theme.text_primary
        })
        .hover(move |s| {
            s.bg(if accent {
                theme.brass_hover
            } else {
                theme.hover
            })
        })
        .on_click(on_click)
        .child(label)
}

fn ctx_menu_row(
    id: &'static str,
    label: &'static str,
    t: &Theme,
    on_click: impl Fn(&gpui::ClickEvent, &mut Window, &mut gpui::App) + 'static,
) -> impl IntoElement {
    let theme = *t;
    div()
        .id(id)
        .w_full()
        .px(px(9.0))
        .py(px(5.0))
        .rounded(Theme::radius_control())
        .font_family(FONT_SANS)
        .text_size(px(font_size::SM))
        .text_color(theme.text_primary)
        .hover(move |s| s.bg(theme.hover).text_color(theme.brass))
        .on_click(on_click)
        .child(label)
}
