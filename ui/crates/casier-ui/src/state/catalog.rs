//! Catalog and Omni-Search state entity with debounce, `AbortHandle` cancellation,
//! monotonic `request_gen: u64` race protection, cursor pagination, and keyboard selection.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

use casier_protocol::{
    BundleChildEntry, FileEntry, Item, ItemKind, ItemStatus, ItemSummary, ListItemsQuery,
    ListItemsResponse, ListView, SearchHit, SearchMatchSource, SearchQuery, SearchResponse,
    SimilarQuery,
};
use gpui::{Context, Task};
use uuid::Uuid;

use crate::bridge::{CancellableOp, DaemonBridge};
use crate::state::{NavDestination, NavEntity, ReviewSubfilter, SimilarSeed};

/// Debounce interval for Omni-Search typing before hitting `GET /v1/search`.
pub const SEARCH_DEBOUNCE_MS: u64 = 180;

/// Default page size for `GET /v1/items` cursor pagination.
pub const PAGE_LIMIT: usize = 60;

/// Default hit limit for `GET /v1/search`.
pub const SEARCH_LIMIT: usize = 60;

/// Unified display record for both browsed `ItemSummary` rows and ranked `SearchHit` results.
#[derive(Debug, Clone, PartialEq)]
pub struct CatalogEntry {
    pub item: Item,
    pub file: Option<FileEntry>,
    pub tags: Vec<String>,
    pub sidecar_exts: Vec<String>,
    /// Compact AI summary / OCR snippet provided by `casierd` for cards and detailed list rows.
    pub summary_snippet: Option<String>,
    /// Populated ONLY during active search (`Some(score)`).
    pub match_score: Option<f32>,
    /// Calibrated percentage (`1..=100`) derived from RRF or cosine score for human-readable badges.
    pub calibrated_pct: Option<u8>,
    /// Populated ONLY during active search (`visual`, `fts`, `text`, ...).
    pub match_sources: Vec<SearchMatchSource>,
    /// Optional highlighted excerpt snippet from FTS5.
    pub snippet: Option<String>,
    /// Number of regular files inside an atomic bundle (`item.kind == ItemKind::Bundle`).
    pub bundle_file_count: Option<u64>,
    /// Total bytes inside an atomic bundle (`item.kind == ItemKind::Bundle`).
    pub bundle_total_bytes: Option<u64>,
    /// Detected bundle archetype (`media_pack`, `app_game`, `project`, etc.).
    pub bundle_archetype: Option<casier_protocol::BundleArchetype>,
}

/// Converts a raw hybrid RRF (`~0.015..0.06`) or direct cosine (`0.15..1.0`) score into a
/// calibrated human-readable percentage (`0..=100`) so search cards never display confusing
/// raw RRF decimals like `match: 0.02`.
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn calibrate_search_score_pct(raw: f32, top_score: f32) -> u8 {
    if !raw.is_finite() || raw <= 0.0 {
        return 0;
    }
    let pct = if top_score.is_finite() && top_score > 0.0 && top_score <= 0.15 {
        // RRF score range (`1 / (60 + rank)`): normalize proportionally against the best hit
        // with a realistic 98% ceiling so relative match quality is immediately legible.
        let ratio = (raw / top_score).clamp(0.0, 1.0);
        (ratio * 98.0).round().clamp(1.0, 98.0)
    } else {
        (raw.clamp(0.0, 1.0) * 100.0).round().clamp(1.0, 100.0)
    };
    pct as u8
}

impl From<ItemSummary> for CatalogEntry {
    fn from(summary: ItemSummary) -> Self {
        Self {
            item: summary.item,
            file: summary.file,
            tags: summary.tags,
            sidecar_exts: summary.sidecar_exts,
            summary_snippet: summary.summary_snippet,
            match_score: None,
            calibrated_pct: None,
            match_sources: Vec::new(),
            snippet: None,
            bundle_file_count: summary.bundle_file_count,
            bundle_total_bytes: summary.bundle_total_bytes,
            bundle_archetype: summary.bundle_archetype,
        }
    }
}

impl From<SearchHit> for CatalogEntry {
    fn from(hit: SearchHit) -> Self {
        let summary_snippet = if hit.item.summary.trim().is_empty() {
            hit.snippet.clone()
        } else {
            Some(hit.item.summary.trim().to_owned())
        };
        let bmeta = casier_protocol::bundle_meta_from_json(&hit.item.metadata_json);
        Self {
            item: hit.item,
            file: hit.file,
            tags: hit.tags,
            sidecar_exts: Vec::new(),
            summary_snippet,
            match_score: Some(hit.score),
            calibrated_pct: None,
            match_sources: hit.sources,
            snippet: hit.snippet,
            bundle_file_count: bmeta.file_count,
            bundle_total_bytes: bmeta.total_bytes,
            bundle_archetype: bmeta.archetype,
        }
    }
}

impl CatalogEntry {
    /// Returns whether this entry should render as a visual media card.
    #[must_use]
    pub fn is_media_card(&self) -> bool {
        if self.item.kind == ItemKind::Bundle {
            return self
                .file
                .as_ref()
                .and_then(|f| f.thumb_key.as_deref())
                .is_some_and(|k| !k.trim().is_empty());
        }
        if self.item.kind != ItemKind::File {
            return false;
        }
        let Some(ref file) = self.file else {
            return false;
        };
        if file
            .thumb_key
            .as_deref()
            .is_some_and(|k| !k.trim().is_empty())
        {
            return true;
        }
        file.mime_type.as_deref().is_some_and(|mime| {
            mime.starts_with("image/") || mime.starts_with("video/") || mime == "application/pdf"
        })
    }

    /// Formats the compact sidecar badge (e.g. `"MP4 + SRT"`) when sidecars are attached.
    #[must_use]
    pub fn sidecar_badge(&self) -> Option<String> {
        if self.sidecar_exts.is_empty() {
            return None;
        }
        let primary = self
            .file
            .as_ref()
            .and_then(|f| f.ext.as_deref())
            .filter(|e| !e.trim().is_empty())
            .unwrap_or("FILE")
            .to_ascii_uppercase();
        let exts: Vec<String> = self
            .sidecar_exts
            .iter()
            .map(|e| e.to_ascii_uppercase())
            .collect();
        Some(format!("{primary} + {}", exts.join(" + ")))
    }
}

/// Builds a [`ListItemsQuery`] reflecting the active sidebar destination, sub-filter, and tag.
#[must_use]
pub fn build_list_query(nav: &NavEntity, cursor: Option<String>) -> ListItemsQuery {
    let mut query = ListItemsQuery {
        exclude_sidecars: Some(true),
        sort: Some(nav.sort_order),
        limit: Some(PAGE_LIMIT),
        cursor,
        tag: nav.active_tag.clone(),
        person_id: nav.active_person.as_ref().map(|p| p.id),
        ..ListItemsQuery::default()
    };

    match &nav.destination {
        NavDestination::Flow(ListView::Review) => match nav.review_subfilter {
            ReviewSubfilter::All => query.view = Some(ListView::Review),
            ReviewSubfilter::Cooling => query.status = Some(ItemStatus::Cooling),
            ReviewSubfilter::NeedsReview => query.status = Some(ItemStatus::NeedsReview),
        },
        NavDestination::Flow(view) => {
            query.view = Some(*view);
        }
        NavDestination::Category(slug) => {
            query.category = Some(slug.clone());
        }
    }
    query
}

/// Builds a [`SearchQuery`] reflecting the active Omni-Search text, mode, category, and tag scope.
#[must_use]
pub fn build_search_query(nav: &NavEntity) -> SearchQuery {
    let category_slug = match &nav.destination {
        NavDestination::Category(slug) => Some(slug.clone()),
        NavDestination::Flow(_) => None,
    };
    SearchQuery {
        q: nav.search_query.trim().to_owned(),
        mode: nav.search_mode,
        kind: None,
        status: None,
        category_slug,
        tag: nav.active_tag.clone(),
        limit: SEARCH_LIMIT,
        cursor: None,
    }
}

/// Active query mode driving [`CatalogEntity`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CatalogQueryKind {
    /// Standard list browsing (`GET /v1/items`).
    #[default]
    Browse,
    /// Hybrid Omni-Search (`GET /v1/search`).
    Search,
    /// Visual/text nearest neighbors (`POST /v1/search/similar/{id}`).
    Similar,
}

/// GPUI entity owning the active catalog items or Omni-Search hits, selection, and pagination.
#[allow(clippy::struct_excessive_bools)]
pub struct CatalogEntity {
    pub entries: Vec<CatalogEntry>,
    pub next_cursor: Option<String>,
    pub loading: bool,
    /// `true` once at least one response for the current query lifecycle has settled.
    /// Prevents empty-state flicker during initial load or SSE stale-while-revalidate refreshes.
    pub has_settled: bool,
    pub loading_more: bool,
    pub error: Option<String>,
    pub selected_id: Option<Uuid>,
    /// Multi-selection set (`Ctrl+Click`, `Shift+Click`, `Ctrl+A`).
    pub selected_ids: BTreeSet<Uuid>,
    selection_anchor: Option<Uuid>,
    pub query_kind: CatalogQueryKind,
    pub last_took_ms: Option<u64>,
    /// Children listed inside the currently browsed bundle folder (`GET /v1/items/{id}/children`).
    pub bundle_children: Vec<BundleChildEntry>,
    pub bundle_loading: bool,
    pub bundle_error: Option<String>,
    pub selected_child_rel: Option<String>,
    pub selected_child_rels: BTreeSet<String>,
    bundle_child_anchor: Option<String>,
    bundle_gen: u64,
    bundle_op: Option<CancellableOp>,
    /// Deduplicated canonical item lookup by `BLAKE3` hash for the `Duplicatas` view (zero N+1).
    pub canonical_by_blake3: HashMap<String, ItemSummary>,
    blake3_in_flight: HashSet<String>,
    blake3_ops: Vec<CancellableOp>,
    request_gen: u64,
    active_op: Option<CancellableOp>,
    load_more_op: Option<CancellableOp>,
    debounce_task: Option<Task<()>>,
}

impl Default for CatalogEntity {
    fn default() -> Self {
        Self::new()
    }
}

impl CatalogEntity {
    /// Creates an empty [`CatalogEntity`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            next_cursor: None,
            loading: false,
            has_settled: false,
            loading_more: false,
            error: None,
            selected_id: None,
            selected_ids: BTreeSet::new(),
            selection_anchor: None,
            query_kind: CatalogQueryKind::Browse,
            last_took_ms: None,
            bundle_children: Vec::new(),
            bundle_loading: false,
            bundle_error: None,
            selected_child_rel: None,
            selected_child_rels: BTreeSet::new(),
            bundle_child_anchor: None,
            bundle_gen: 0,
            bundle_op: None,
            canonical_by_blake3: HashMap::new(),
            blake3_in_flight: HashSet::new(),
            blake3_ops: Vec::new(),
            request_gen: 0,
            active_op: None,
            load_more_op: None,
            debounce_task: None,
        }
    }

    /// Returns `true` ONLY when no fetch is running, at least one response has settled, and
    /// there are genuinely zero items (guarantees zero empty-state flicker during SSE refreshes).
    #[must_use]
    pub fn is_truly_empty(&self) -> bool {
        !self.loading && self.has_settled && self.entries.is_empty()
    }

    /// Returns the canonical non-duplicate item sharing `blake3`, if resolved.
    #[must_use]
    pub fn canonical_for_blake3(&self, blake3: &str) -> Option<&ItemSummary> {
        self.canonical_by_blake3.get(blake3)
    }

    /// Finds an entry currently in the catalog by UUID.
    #[must_use]
    pub fn entry_by_id(&self, id: Uuid) -> Option<&CatalogEntry> {
        self.entries.iter().find(|e| e.item.id == id)
    }

    /// Returns the current monotonic request generation counter.
    #[must_use]
    pub const fn request_gen(&self) -> u64 {
        self.request_gen
    }

    /// Advances the monotonic generation counter, cancelling any pending debounce or in-flight ops.
    pub fn bump_generation(&mut self) -> u64 {
        self.request_gen = self.request_gen.saturating_add(1);
        self.active_op = None;
        self.load_more_op = None;
        self.debounce_task = None;
        self.blake3_ops.clear();
        self.blake3_in_flight.clear();
        self.loading_more = false;
        self.request_gen
    }

    /// Reloads items, executes `POST /v1/search/similar/{id}`, or runs hybrid Omni-Search for `nav`.
    pub fn reload_for_nav(
        &mut self,
        nav: NavEntity,
        bridge: Option<Arc<DaemonBridge>>,
        debounce: bool,
        preserve_selection: bool,
        cx: &mut Context<Self>,
    ) {
        let req_gen = self.bump_generation();
        let search_trimmed = nav.search_query.trim().to_owned();
        self.query_kind = if nav.similar_source.is_some() {
            CatalogQueryKind::Similar
        } else if !search_trimmed.is_empty() {
            CatalogQueryKind::Search
        } else {
            CatalogQueryKind::Browse
        };
        self.error = None;

        let Some(bridge) = bridge else {
            self.loading = false;
            cx.notify();
            return;
        };

        self.loading = true;
        cx.notify();

        if debounce && self.query_kind == CatalogQueryKind::Search {
            let task = cx.spawn(async move |this, cx| {
                cx.background_executor()
                    .timer(Duration::from_millis(SEARCH_DEBOUNCE_MS))
                    .await;
                let _ = this.update(cx, |cat, cx| {
                    if cat.request_gen != req_gen {
                        return;
                    }
                    cat.dispatch_query(req_gen, &nav, &bridge, preserve_selection, cx);
                });
            });
            self.debounce_task = Some(task);
        } else {
            self.dispatch_query(req_gen, &nav, &bridge, preserve_selection, cx);
        }
    }

    fn dispatch_query(
        &mut self,
        req_gen: u64,
        nav: &NavEntity,
        bridge: &Arc<DaemonBridge>,
        preserve_selection: bool,
        cx: &mut Context<Self>,
    ) {
        if let Some(ref sim) = nav.similar_source {
            let (op, rx) = match &sim.seed {
                SimilarSeed::Item(item_id) => {
                    let query = SimilarQuery {
                        mode: Some(nav.search_mode),
                        limit: Some(SEARCH_LIMIT),
                        category: None,
                        tag: None,
                    };
                    bridge.fetch_similar(*item_id, query)
                }
                SimilarSeed::File(path) => {
                    bridge.fetch_similar_file(path.clone(), Some(SEARCH_LIMIT))
                }
            };
            self.active_op = op;
            cx.spawn(async move |this, cx| {
                let Ok(outcome) = rx.recv().await else {
                    return;
                };
                let _ = this.update(cx, |cat, cx| {
                    if cat.apply_search_result(req_gen, outcome, preserve_selection) {
                        cx.notify();
                    }
                });
            })
            .detach();
        } else if self.query_kind == CatalogQueryKind::Search {
            let query = build_search_query(nav);
            let (op, rx) = bridge.fetch_search(query);
            self.active_op = op;
            cx.spawn(async move |this, cx| {
                let Ok(outcome) = rx.recv().await else {
                    return; // Aborted by newer request.
                };
                let _ = this.update(cx, |cat, cx| {
                    if cat.apply_search_result(req_gen, outcome, preserve_selection) {
                        cx.notify();
                    }
                });
            })
            .detach();
        } else {
            let is_duplicates_view = nav.destination == NavDestination::Flow(ListView::Duplicates);
            let query = build_list_query(nav, None);
            let (op, rx) = bridge.fetch_list(query);
            self.active_op = op;
            let bridge_dup = bridge.clone();
            cx.spawn(async move |this, cx| {
                let Ok(outcome) = rx.recv().await else {
                    return; // Aborted by newer request.
                };
                let _ = this.update(cx, |cat, cx| {
                    if cat.apply_list_result(req_gen, false, outcome, preserve_selection) {
                        if is_duplicates_view {
                            cat.fetch_missing_canonicals(req_gen, &bridge_dup, cx);
                        }
                        cx.notify();
                    }
                });
            })
            .detach();
        }
    }

    /// Collects unique unresolved `BLAKE3` hashes from loaded entries and marks them in-flight
    /// so each unique digest triggers at most one `GET /v1/items?blake3=<hash>` request (zero N+1).
    pub fn collect_missing_blake3_hashes(&mut self) -> Vec<String> {
        let mut unique_hashes = Vec::new();
        for entry in &self.entries {
            if let Some(ref f) = entry.file
                && let Some(ref hash) = f.blake3
                && !hash.trim().is_empty()
                && !self.canonical_by_blake3.contains_key(hash)
                && self.blake3_in_flight.insert(hash.clone())
            {
                unique_hashes.push(hash.clone());
            }
        }
        unique_hashes
    }

    /// Applies the response of a deduplicated `GET /v1/items?blake3=<hash>` lookup.
    pub fn apply_canonical_lookup(
        &mut self,
        req_gen: u64,
        hash: &str,
        items: Vec<ItemSummary>,
    ) -> bool {
        self.blake3_in_flight.remove(hash);
        if self.request_gen != req_gen {
            return false;
        }
        let canonical = items.into_iter().find(|s| {
            !matches!(
                s.item.status,
                ItemStatus::Duplicate | ItemStatus::Missing | ItemStatus::Ignored
            )
        });
        if let Some(canon) = canonical {
            self.canonical_by_blake3.insert(hash.to_owned(), canon);
            true
        } else {
            false
        }
    }

    /// Deduplicates `BLAKE3` hashes across loaded duplicate rows and fetches each unique hash
    /// at most once (`GET /v1/items?blake3=<hash>`) to resolve canonical non-duplicate targets.
    pub fn fetch_missing_canonicals(
        &mut self,
        req_gen: u64,
        bridge: &Arc<DaemonBridge>,
        cx: &mut Context<Self>,
    ) {
        let unique_hashes = self.collect_missing_blake3_hashes();

        for hash in unique_hashes {
            let query = ListItemsQuery {
                blake3: Some(hash.clone()),
                exclude_sidecars: Some(true),
                limit: Some(10),
                ..ListItemsQuery::default()
            };
            let (op, rx) = bridge.fetch_list(query);
            if let Some(op) = op {
                self.blake3_ops.push(op);
            }
            cx.spawn(async move |this, cx| {
                let Ok(Ok(resp)) = rx.recv().await else {
                    return;
                };
                let _ = this.update(cx, |cat, cx| {
                    if cat.apply_canonical_lookup(req_gen, &hash, resp.items) {
                        cx.notify();
                    }
                });
            })
            .detach();
        }
    }

    /// Loads the next cursor page for list views when `next_cursor` is present and not already loading.
    pub fn load_more(
        &mut self,
        nav: &NavEntity,
        bridge: Option<&Arc<DaemonBridge>>,
        cx: &mut Context<Self>,
    ) {
        if self.query_kind != CatalogQueryKind::Browse || self.loading || self.loading_more {
            return;
        }
        let Some(cursor) = self.next_cursor.clone() else {
            return;
        };
        let Some(bridge) = bridge else {
            return;
        };

        let req_gen = self.request_gen;
        self.loading_more = true;
        let query = build_list_query(nav, Some(cursor));
        let (op, rx) = bridge.fetch_list(query);
        self.load_more_op = op;
        cx.notify();

        cx.spawn(async move |this, cx| {
            let Ok(outcome) = rx.recv().await else {
                return;
            };
            let _ = this.update(cx, |cat, cx| {
                if cat.apply_list_result(req_gen, true, outcome, true) {
                    cx.notify();
                }
            });
        })
        .detach();
    }

    /// Applies a `GET /v1/items` response only if `req_gen == self.request_gen`.
    ///
    /// Returns `true` when applied, or `false` when discarded as stale.
    pub fn apply_list_result(
        &mut self,
        req_gen: u64,
        append: bool,
        res: Result<ListItemsResponse, String>,
        preserve_selection: bool,
    ) -> bool {
        if req_gen != self.request_gen {
            return false;
        }
        if append {
            self.loading_more = false;
            self.load_more_op = None;
        } else {
            self.loading = false;
            self.has_settled = true;
            self.active_op = None;
            self.last_took_ms = None;
        }

        match res {
            Ok(resp) => {
                self.error = None;
                self.next_cursor = resp.next_cursor;
                let incoming: Vec<CatalogEntry> =
                    resp.items.into_iter().map(CatalogEntry::from).collect();
                if append {
                    for entry in incoming {
                        if !self.entries.iter().any(|e| e.item.id == entry.item.id) {
                            self.entries.push(entry);
                        }
                    }
                } else {
                    self.entries = incoming;
                    self.reconcile_selection(preserve_selection);
                }
            }
            Err(err) => {
                self.error = Some(err);
            }
        }
        true
    }

    /// Applies a `GET /v1/search` response only if `req_gen == self.request_gen`.
    ///
    /// Returns `true` when applied, or `false` when discarded as stale.
    pub fn apply_search_result(
        &mut self,
        req_gen: u64,
        res: Result<SearchResponse, String>,
        preserve_selection: bool,
    ) -> bool {
        if req_gen != self.request_gen {
            return false;
        }
        self.loading = false;
        self.has_settled = true;
        self.active_op = None;

        match res {
            Ok(resp) => {
                self.error = None;
                self.next_cursor = resp.next_cursor;
                self.last_took_ms = Some(resp.took_ms);
                let top_score = resp
                    .hits
                    .iter()
                    .map(|h| h.score)
                    .filter(|s| s.is_finite())
                    .fold(0.0_f32, f32::max);
                self.entries = resp
                    .hits
                    .into_iter()
                    .map(|hit| {
                        let raw = hit.score;
                        let mut entry = CatalogEntry::from(hit);
                        entry.calibrated_pct = Some(calibrate_search_score_pct(raw, top_score));
                        entry
                    })
                    .collect();
                self.reconcile_selection(preserve_selection);
            }
            Err(err) => {
                self.error = Some(err);
            }
        }
        true
    }

    /// Selects a single item UUID, clearing any multi-selection set.
    pub fn select_id(&mut self, id: Uuid) {
        self.selected_id = Some(id);
        self.selected_ids.clear();
        self.selection_anchor = Some(id);
    }

    /// Toggles `id` inside the multi-selection set (`Ctrl+Click`).
    pub fn toggle_selected(&mut self, id: Uuid) {
        // Promote existing single selection into the multi-select set on first Ctrl+Click.
        if self.selected_ids.is_empty()
            && let Some(prev) = self.selected_id
        {
            self.selected_ids.insert(prev);
        }
        if !self.selected_ids.remove(&id) {
            self.selected_ids.insert(id);
            self.selected_id = Some(id);
            self.selection_anchor = Some(id);
        } else if self.selected_id == Some(id) {
            self.selected_id = self.selected_ids.iter().next().copied();
        }
    }

    /// Selects a contiguous range from `selection_anchor` (or `selected_id`) to `target_id` (`Shift+Click`).
    pub fn select_range_to(&mut self, target_id: Uuid) {
        let Some(end_idx) = self.entries.iter().position(|e| e.item.id == target_id) else {
            return;
        };
        let start_idx = self
            .selection_anchor
            .or(self.selected_id)
            .and_then(|aid| self.entries.iter().position(|e| e.item.id == aid))
            .unwrap_or(end_idx);
        let (lo, hi) = if start_idx <= end_idx {
            (start_idx, end_idx)
        } else {
            (end_idx, start_idx)
        };
        self.selected_ids.clear();
        for entry in &self.entries[lo..=hi] {
            self.selected_ids.insert(entry.item.id);
        }
        self.selected_id = Some(target_id);
        if self.selection_anchor.is_none() {
            self.selection_anchor = Some(self.entries[start_idx].item.id);
        }
    }

    /// Selects every currently loaded catalog entry (`Ctrl+A`).
    pub fn select_all_loaded(&mut self) {
        self.selected_ids.clear();
        for entry in &self.entries {
            self.selected_ids.insert(entry.item.id);
        }
        if self.selected_id.is_none() {
            self.selected_id = self.entries.first().map(|e| e.item.id);
        }
    }

    /// Clears the multi-selection set while leaving single focus untouched (or clearing both).
    pub fn clear_multi_selection(&mut self) -> bool {
        let had = !self.selected_ids.is_empty();
        self.selected_ids.clear();
        had
    }

    /// Returns whether `id` is currently selected (single focus or part of multi-selection).
    #[must_use]
    pub fn is_selected(&self, id: Uuid) -> bool {
        self.selected_id == Some(id) || self.selected_ids.contains(&id)
    }

    /// Returns all effectively selected item IDs in visible catalog order.
    #[must_use]
    pub fn effective_selected_ids(&self) -> Vec<Uuid> {
        if !self.selected_ids.is_empty() {
            return self
                .entries
                .iter()
                .filter(|e| self.selected_ids.contains(&e.item.id))
                .map(|e| e.item.id)
                .collect();
        }
        self.selected_id.into_iter().collect()
    }

    /// Loads children for a bundle directory (`GET /v1/items/{id}/children`) with generation race guard.
    pub fn load_bundle_children(
        &mut self,
        item_id: Uuid,
        subpath: String,
        bridge: Option<&Arc<DaemonBridge>>,
        cx: &mut Context<Self>,
    ) {
        self.bundle_gen = self.bundle_gen.saturating_add(1);
        let req_gen = self.bundle_gen;
        self.bundle_op = None;
        self.bundle_loading = true;
        self.bundle_error = None;
        self.selected_child_rel = None;
        self.selected_child_rels.clear();
        self.bundle_child_anchor = None;
        cx.notify();

        let Some(bridge) = bridge else {
            self.bundle_loading = false;
            self.bundle_error = Some("casierd offline".to_owned());
            cx.notify();
            return;
        };

        let sub_opt = (!subpath.is_empty()).then_some(subpath);
        let (op, rx) = bridge.fetch_bundle_children(item_id, sub_opt, false);
        self.bundle_op = Some(op);
        cx.spawn(async move |this, cx| {
            let Ok(res) = rx.recv().await else {
                return;
            };
            let _ = this.update(cx, |cat, cx| {
                if cat.bundle_gen != req_gen {
                    return;
                }
                cat.bundle_loading = false;
                cat.bundle_op = None;
                match res {
                    Ok(resp) => {
                        cat.bundle_error = None;
                        cat.bundle_children = resp.children;
                    }
                    Err(err) => {
                        cat.bundle_error = Some(err);
                        cat.bundle_children.clear();
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    /// Clears bundle drill-down state and aborts any in-flight `/children` fetch.
    pub fn clear_bundle_children(&mut self) {
        self.bundle_gen = self.bundle_gen.saturating_add(1);
        self.bundle_op = None;
        self.bundle_children.clear();
        self.bundle_loading = false;
        self.bundle_error = None;
        self.selected_child_rel = None;
        self.selected_child_rels.clear();
        self.bundle_child_anchor = None;
    }

    /// Selects a single child entry inside the open bundle folder.
    pub fn select_child_single(&mut self, rel: String) {
        self.selected_child_rel = Some(rel.clone());
        self.selected_child_rels.clear();
        self.bundle_child_anchor = Some(rel);
    }

    /// Toggles a child entry in bundle multi-selection (`Ctrl+Click`).
    pub fn toggle_child_selected(&mut self, rel: String) {
        if self.selected_child_rels.is_empty()
            && let Some(ref prev) = self.selected_child_rel
        {
            self.selected_child_rels.insert(prev.clone());
        }
        if !self.selected_child_rels.remove(&rel) {
            self.selected_child_rels.insert(rel.clone());
            self.selected_child_rel = Some(rel.clone());
            self.bundle_child_anchor = Some(rel);
        } else if self.selected_child_rel.as_deref() == Some(rel.as_str()) {
            self.selected_child_rel = self.selected_child_rels.iter().next().cloned();
        }
    }

    /// Selects a contiguous range of bundle children (`Shift+Click`).
    pub fn select_child_range_to(&mut self, target_rel: &str) {
        let Some(end_idx) = self
            .bundle_children
            .iter()
            .position(|c| c.rel_path == target_rel)
        else {
            return;
        };
        let start_idx = self
            .bundle_child_anchor
            .as_deref()
            .or(self.selected_child_rel.as_deref())
            .and_then(|a| self.bundle_children.iter().position(|c| c.rel_path == a))
            .unwrap_or(end_idx);
        let (lo, hi) = if start_idx <= end_idx {
            (start_idx, end_idx)
        } else {
            (end_idx, start_idx)
        };
        self.selected_child_rels.clear();
        for ch in &self.bundle_children[lo..=hi] {
            self.selected_child_rels.insert(ch.rel_path.clone());
        }
        self.selected_child_rel = Some(target_rel.to_owned());
        if self.bundle_child_anchor.is_none() {
            self.bundle_child_anchor = Some(self.bundle_children[start_idx].rel_path.clone());
        }
    }

    /// Selects all visible children inside the currently open bundle folder (`Ctrl+A`).
    pub fn select_all_children(&mut self) {
        self.selected_child_rels.clear();
        for ch in &self.bundle_children {
            self.selected_child_rels.insert(ch.rel_path.clone());
        }
        if self.selected_child_rel.is_none() {
            self.selected_child_rel = self.bundle_children.first().map(|c| c.rel_path.clone());
        }
    }

    /// Clears bundle child multi-selection.
    pub fn clear_child_multi_selection(&mut self) -> bool {
        let had = !self.selected_child_rels.is_empty();
        self.selected_child_rels.clear();
        had
    }

    /// Returns whether `rel_path` is selected inside the current bundle folder.
    #[must_use]
    pub fn is_child_selected(&self, rel_path: &str) -> bool {
        self.selected_child_rel.as_deref() == Some(rel_path)
            || self.selected_child_rels.contains(rel_path)
    }

    /// Returns all effectively selected bundle child entries in visible order.
    #[must_use]
    pub fn effective_selected_children(&self) -> Vec<BundleChildEntry> {
        if !self.selected_child_rels.is_empty() {
            return self
                .bundle_children
                .iter()
                .filter(|c| self.selected_child_rels.contains(&c.rel_path))
                .cloned()
                .collect();
        }
        self.selected_child_rel
            .as_deref()
            .and_then(|rel| self.bundle_children.iter().find(|c| c.rel_path == rel))
            .cloned()
            .into_iter()
            .collect()
    }

    /// Moves selection by `delta` items (`-1` left, `+1` right, `-cols` up, `+cols` down).
    ///
    /// Returns the index of the newly selected entry so the grid can scroll it into view.
    pub fn move_selection(&mut self, delta: isize) -> Option<usize> {
        if self.entries.is_empty() {
            self.selected_id = None;
            return None;
        }
        let len = self.entries.len();
        let current_idx = self
            .selected_id
            .and_then(|id| self.entries.iter().position(|e| e.item.id == id));

        let next_idx = match current_idx {
            None => {
                if delta < 0 {
                    len - 1
                } else {
                    0
                }
            }
            Some(idx) => {
                let signed = isize::try_from(idx).unwrap_or(0).saturating_add(delta);
                let max_signed = isize::try_from(len - 1).unwrap_or(0);
                usize::try_from(signed.clamp(0, max_signed)).unwrap_or(0)
            }
        };
        self.selected_id = Some(self.entries[next_idx].item.id);
        self.selected_ids.clear();
        self.selection_anchor = self.selected_id;
        Some(next_idx)
    }

    fn reconcile_selection(&mut self, preserve_selection: bool) {
        if !preserve_selection {
            self.selected_id = None;
            self.selected_ids.clear();
            self.selection_anchor = None;
            return;
        }
        if let Some(sel) = self.selected_id
            && !self.entries.iter().any(|e| e.item.id == sel)
        {
            self.selected_id = None;
        }
        self.selected_ids
            .retain(|id| self.entries.iter().any(|e| e.item.id == *id));
    }
}

#[cfg(test)]
mod tests {
    use casier_protocol::SearchMode;

    use super::*;

    fn sample_summary(id: Uuid, title: &str) -> ItemSummary {
        ItemSummary {
            item: Item {
                id,
                kind: ItemKind::File,
                status: ItemStatus::Archived,
                title: title.to_owned(),
                summary: String::new(),
                body_text: String::new(),
                origin_url: None,
                referrer_url: None,
                origin_domain: Some("example.com".to_owned()),
                category_slug: Some("references-visual".to_owned()),
                ai_confidence: Some(0.92),
                pinned: false,
                mirror_md_path: None,
                transcript_source: None,
                transcript_lang: None,
                metadata_json: serde_json::json!({}),
                created_at: 1_700_000_000,
                updated_at: 1_700_000_000,
            },
            file: Some(FileEntry {
                item_id: id,
                group_id: None,
                is_sidecar_of: None,
                original_filename: format!("{title}.mp4"),
                suggested_filename: None,
                current_path: format!("/tmp/{title}.mp4"),
                recent_symlink_path: None,
                mirror_md_path: None,
                mime_type: Some("video/mp4".to_owned()),
                ext: Some("mp4".to_owned()),
                size_bytes: 2_048_000,
                blake3: None,
                phash: None,
                dev_id: None,
                inode: None,
                thumb_key: Some("aa/thumb.webp".to_owned()),
                cooling_until: None,
                archived_at: None,
            }),
            tags: vec!["video".to_owned()],
            sidecar_exts: vec!["srt".to_owned()],
            summary_snippet: Some("Night street reference".to_owned()),
            bundle_file_count: None,
            bundle_total_bytes: None,
            bundle_archetype: None,
        }
    }

    #[test]
    fn stale_generation_responses_and_pages_are_discarded() {
        let mut cat = CatalogEntity::new();
        let id1 = Uuid::now_v7();
        let id2 = Uuid::now_v7();

        let gen1 = cat.bump_generation();
        let gen2 = cat.bump_generation();

        // Stale gen1 list response arrives after gen2 started -> must be ignored.
        let applied_stale = cat.apply_list_result(
            gen1,
            false,
            Ok(ListItemsResponse {
                items: vec![sample_summary(id1, "stale")],
                next_cursor: Some("cur_stale".to_owned()),
            }),
            false,
        );
        assert!(!applied_stale);
        assert_eq!(cat.entries.len(), 0);

        // Current gen2 search response applies cleanly.
        let hit = SearchHit {
            item: sample_summary(id2, "fresh").item,
            file: sample_summary(id2, "fresh").file,
            tags: vec!["visual".to_owned()],
            score: 0.94,
            sources: vec![SearchMatchSource::Visual, SearchMatchSource::Fts],
            snippet: Some("matched".to_owned()),
        };
        let applied_fresh = cat.apply_search_result(
            gen2,
            Ok(SearchResponse {
                query: "fresh".to_owned(),
                mode: SearchMode::Visual,
                hits: vec![hit],
                total_returned: 1,
                next_cursor: None,
                took_ms: 9,
            }),
            false,
        );
        assert!(applied_fresh);
        assert_eq!(cat.entries.len(), 1);
        assert_eq!(cat.entries[0].item.id, id2);
        assert_eq!(cat.entries[0].match_score, Some(0.94));
        assert_eq!(cat.last_took_ms, Some(9));

        // Stale pagination append from gen1 is also discarded.
        assert!(!cat.apply_list_result(
            gen1,
            true,
            Ok(ListItemsResponse {
                items: vec![sample_summary(id1, "stale_page")],
                next_cursor: None,
            }),
            true,
        ));
        assert_eq!(cat.entries.len(), 1);
    }

    #[test]
    fn keyboard_selection_navigation_and_sidecar_badge_work() {
        let mut cat = CatalogEntity::new();
        let ids: Vec<Uuid> = (0..6).map(|_| Uuid::now_v7()).collect();
        let req_gen = cat.bump_generation();
        cat.apply_list_result(
            req_gen,
            false,
            Ok(ListItemsResponse {
                items: ids
                    .iter()
                    .enumerate()
                    .map(|(i, id)| sample_summary(*id, &format!("clip_{i}")))
                    .collect(),
                next_cursor: None,
            }),
            false,
        );

        assert_eq!(cat.entries[0].sidecar_badge().as_deref(), Some("MP4 + SRT"));
        assert_eq!(cat.move_selection(1), Some(0));
        assert_eq!(cat.selected_id, Some(ids[0]));
        assert_eq!(cat.move_selection(1), Some(1));
        assert_eq!(cat.move_selection(3), Some(4)); // Down 1 row in 3-col grid
        assert_eq!(cat.selected_id, Some(ids[4]));
        assert_eq!(cat.move_selection(-3), Some(1)); // Up 1 row
        assert_eq!(cat.selected_id, Some(ids[1]));

        // Refresh preserving selection retains selected_id if still present.
        let gen2 = cat.bump_generation();
        cat.apply_list_result(
            gen2,
            false,
            Ok(ListItemsResponse {
                items: ids
                    .iter()
                    .enumerate()
                    .map(|(i, id)| sample_summary(*id, &format!("clip_{i}")))
                    .collect(),
                next_cursor: None,
            }),
            true,
        );
        assert_eq!(cat.selected_id, Some(ids[1]));
    }

    #[test]
    fn stale_while_revalidate_prevents_empty_flicker_and_calibrates_rrf_scores() {
        let mut cat = CatalogEntity::new();
        // Before first response settles, catalog must NOT show empty state.
        assert!(!cat.is_truly_empty());

        let id1 = Uuid::now_v7();
        let id2 = Uuid::now_v7();
        let gen1 = cat.bump_generation();
        cat.apply_list_result(
            gen1,
            false,
            Ok(ListItemsResponse {
                items: vec![sample_summary(id1, "alpha")],
                next_cursor: None,
            }),
            false,
        );
        assert!(cat.has_settled);
        assert!(!cat.is_truly_empty());

        // Starting a background SSE refresh (loading=true) keeps previous entries intact!
        let _gen2 = cat.bump_generation();
        cat.loading = true;
        assert_eq!(cat.entries.len(), 1);
        assert!(!cat.is_truly_empty());

        // Settling an empty list finally flips is_truly_empty() to true.
        let gen3 = cat.bump_generation();
        cat.apply_list_result(
            gen3,
            false,
            Ok(ListItemsResponse {
                items: Vec::new(),
                next_cursor: None,
            }),
            false,
        );
        assert!(cat.is_truly_empty());

        // RRF scores (~0.016..0.032) calibrate cleanly to readable percentages.
        assert_eq!(calibrate_search_score_pct(0.032, 0.032), 98);
        assert_eq!(calibrate_search_score_pct(0.016, 0.032), 49);
        // Direct cosine scores (>0.15) keep natural percentage.
        assert_eq!(calibrate_search_score_pct(0.91, 0.91), 91);

        // Active tag propagates into both list and search queries.
        let mut nav = NavEntity::default();
        nav.set_tag_filter(Some("#character-design".to_owned()));
        nav.search_query = "anime".to_owned();
        assert_eq!(
            build_list_query(&nav, None).tag.as_deref(),
            Some("character-design")
        );
        assert_eq!(
            build_search_query(&nav).tag.as_deref(),
            Some("character-design")
        );
        let _ = id2;
    }
}
