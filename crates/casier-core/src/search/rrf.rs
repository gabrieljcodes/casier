use std::collections::{HashMap, HashSet};
use std::time::Instant;

use casier_protocol::api::{SearchHit, SearchMatchSource, SearchQuery, SearchResponse};
use casier_protocol::domain::{Item, ItemKind, ItemStatus, SearchMode, VectorSpace};
use image::DynamicImage;
use rusqlite::Connection;
use rusqlite::params_from_iter;
use rusqlite::types::Value;
use uuid::Uuid;

use crate::ai::traits::{SiglipCalibration, TextEmbedder, VisualEmbedder, f16_le_bytes_to_f32};
use crate::db::fts::{FtsSearchParams, search_fts};
use crate::db::repos::{files, items, tags, vectors};
use crate::db::{Database, parse_uuid};
use crate::error::{CoreError, CoreResult};
use crate::search::arena::{ArenaHit, VectorArena};

/// Smoothing constant used in Reciprocal Rank Fusion (`1 / (k + rank)`).
pub const RRF_K: f32 = 60.0;

const CHANNEL_OVERSAMPLE_FACTOR: usize = 3;
const CHANNEL_MIN_CANDIDATES: usize = 60;
const SNIPPET_MAX_CHARS: usize = 160;

// Channel weights tuned for bilingual (EN + PT-BR) archival retrieval.
const WEIGHT_ALL_FTS: f32 = 1.1;
const WEIGHT_ALL_TEXT: f32 = 1.0;
const WEIGHT_ALL_VISUAL: f32 = 0.9;

const WEIGHT_VISUAL_PRIMARY: f32 = 1.3;
const WEIGHT_VISUAL_FTS_BOOST: f32 = 0.25;

const WEIGHT_TEXT_FTS: f32 = 1.1;
const WEIGHT_TEXT_SEMANTIC: f32 = 1.0;

/// Optional filters passed to [`find_similar_with_filters`].
#[derive(Debug, Clone, Default)]
pub struct SimilarFilter {
    /// Restrict results to a specific item kind.
    pub kind: Option<ItemKind>,
    /// Restrict results to a specific item status.
    pub status: Option<ItemStatus>,
    /// Restrict results to a specific category slug.
    pub category_slug: Option<String>,
    /// Restrict results to items carrying this tag slug.
    pub tag: Option<String>,
    /// Optional override for `SigLIP` 2 sigmoid calibration.
    pub calibration: Option<SiglipCalibration>,
}

#[derive(Debug, Default)]
struct FusedAccumulator {
    score: f32,
    sources: Vec<SearchMatchSource>,
}

impl FusedAccumulator {
    fn add(&mut self, weight: f32, rank_zero_based: usize, source: SearchMatchSource) {
        #[allow(clippy::cast_precision_loss)]
        let rank_1 = (rank_zero_based + 1) as f32;
        self.score += weight / (RRF_K + rank_1);
        if !self.sources.contains(&source) {
            self.sources.push(source);
        }
    }
}

/// Runs weighted Reciprocal Rank Fusion hybrid search over SQLite FTS5,
/// `multilingual-e5-small` text embeddings, and calibrated `SigLIP` 2 visual embeddings.
///
/// Gracefully degrades to whichever channels are loaded/available (e.g. FTS5-only
/// when ONNX models are not installed).
pub fn hybrid_search(
    db: &Database,
    query: &SearchQuery,
    visual_arena: &VectorArena,
    text_arena: &VectorArena,
    visual_embedder: Option<&dyn VisualEmbedder>,
    text_embedder: Option<&dyn TextEmbedder>,
    visual_min_score: f32,
) -> CoreResult<SearchResponse> {
    let started = Instant::now();
    let trimmed = query.q.trim();
    if trimmed.is_empty() || query.limit == 0 {
        return Ok(empty_response(query.q.clone(), query.mode, started));
    }

    let effective_kind = match query.mode {
        SearchMode::Links => Some(ItemKind::Link),
        SearchMode::All | SearchMode::Visual | SearchMode::Text => query.kind,
    };

    let allowed = resolve_allowed_ids(
        db.conn(),
        effective_kind,
        query.status,
        query.category_slug.as_deref(),
        query.tag.as_deref(),
    )?;

    // Short-circuit when structured filters match zero rows.
    if matches!(&allowed, Some(set) if set.is_empty()) {
        return Ok(empty_response(query.q.clone(), query.mode, started));
    }

    let candidate_limit = query
        .limit
        .saturating_mul(CHANNEL_OVERSAMPLE_FACTOR)
        .max(CHANNEL_MIN_CANDIDATES);

    let mut fused: HashMap<Uuid, FusedAccumulator> = HashMap::new();
    let ctx = HybridContext {
        conn: db.conn(),
        trimmed,
        effective_kind,
        query,
        allowed: allowed.as_ref(),
        candidate_limit,
        visual_arena,
        text_arena,
        visual_embedder,
        text_embedder,
        visual_min_score,
    };

    match query.mode {
        SearchMode::All => score_all_channels(&ctx, &mut fused),
        SearchMode::Visual => score_visual_channel(&ctx, &mut fused)?,
        SearchMode::Text | SearchMode::Links => score_text_channel(&ctx, &mut fused),
    }

    let hits = finalize_hits(db.conn(), fused, query.limit)?;
    Ok(SearchResponse {
        query: query.q.clone(),
        mode: query.mode,
        total_returned: hits.len(),
        hits,
        next_cursor: None,
        took_ms: elapsed_ms(started),
    })
}

struct HybridContext<'a> {
    conn: &'a Connection,
    trimmed: &'a str,
    effective_kind: Option<ItemKind>,
    query: &'a SearchQuery,
    allowed: Option<&'a HashSet<Uuid>>,
    candidate_limit: usize,
    visual_arena: &'a VectorArena,
    text_arena: &'a VectorArena,
    visual_embedder: Option<&'a dyn VisualEmbedder>,
    text_embedder: Option<&'a dyn TextEmbedder>,
    visual_min_score: f32,
}

fn score_all_channels(ctx: &HybridContext<'_>, fused: &mut HashMap<Uuid, FusedAccumulator>) {
    match run_fts_channel(
        ctx.conn,
        ctx.trimmed,
        ctx.effective_kind,
        ctx.query,
        ctx.candidate_limit,
    ) {
        Ok(fts_hits) => {
            for (rank, item_id) in fts_hits.into_iter().enumerate() {
                fused
                    .entry(item_id)
                    .or_default()
                    .add(WEIGHT_ALL_FTS, rank, SearchMatchSource::Fts);
            }
        }
        Err(err) => {
            tracing::warn!(error = %err, "fts channel failed; continuing with remaining channels");
        }
    }

    if let Some(embedder) = ctx.text_embedder {
        match embedder.embed_query(ctx.trimmed) {
            Ok(q_vec) => {
                let hits = ctx
                    .text_arena
                    .search(&q_vec, ctx.allowed, ctx.candidate_limit);
                for (rank, hit) in hits.into_iter().enumerate() {
                    fused.entry(hit.item_id).or_default().add(
                        WEIGHT_ALL_TEXT,
                        rank,
                        SearchMatchSource::Text,
                    );
                }
            }
            Err(err) => {
                tracing::warn!(error = %err, "text query embedding failed; degrading channel");
            }
        }
    }

    if let Some(embedder) = ctx.visual_embedder {
        match embedder.embed_text_visual(ctx.trimmed) {
            Ok(q_vec) => {
                let cal = embedder.calibration();
                let hits = ctx.visual_arena.search_with_calibration(
                    &q_vec,
                    cal,
                    ctx.visual_min_score,
                    ctx.allowed,
                    ctx.candidate_limit,
                );
                for (rank, hit) in hits.into_iter().enumerate() {
                    fused.entry(hit.item_id).or_default().add(
                        WEIGHT_ALL_VISUAL,
                        rank,
                        SearchMatchSource::Visual,
                    );
                }
            }
            Err(err) => {
                tracing::warn!(error = %err, "visual query embedding failed; degrading channel");
            }
        }
    }
}

fn score_visual_channel(
    ctx: &HybridContext<'_>,
    fused: &mut HashMap<Uuid, FusedAccumulator>,
) -> CoreResult<()> {
    let Some(embedder) = ctx.visual_embedder else {
        return Ok(());
    };
    let q_vec = embedder.embed_text_visual(ctx.trimmed)?;
    let cal = embedder.calibration();
    let visual_hits = ctx.visual_arena.search_with_calibration(
        &q_vec,
        cal,
        ctx.visual_min_score,
        ctx.allowed,
        ctx.candidate_limit,
    );
    let mut passing_ids = HashSet::with_capacity(visual_hits.len());
    for (rank, hit) in visual_hits.into_iter().enumerate() {
        passing_ids.insert(hit.item_id);
        fused.entry(hit.item_id).or_default().add(
            WEIGHT_VISUAL_PRIMARY,
            rank,
            SearchMatchSource::Visual,
        );
    }

    // Apply light FTS/tag boost only to candidates passing `visual_min_score`.
    if !passing_ids.is_empty() {
        let fts_hits = run_fts_channel(
            ctx.conn,
            ctx.trimmed,
            ctx.effective_kind,
            ctx.query,
            ctx.candidate_limit,
        )?;
        for (rank, item_id) in fts_hits.into_iter().enumerate() {
            if passing_ids.contains(&item_id) {
                fused.entry(item_id).or_default().add(
                    WEIGHT_VISUAL_FTS_BOOST,
                    rank,
                    SearchMatchSource::Fts,
                );
            }
        }
    }
    Ok(())
}

fn score_text_channel(ctx: &HybridContext<'_>, fused: &mut HashMap<Uuid, FusedAccumulator>) {
    match run_fts_channel(
        ctx.conn,
        ctx.trimmed,
        ctx.effective_kind,
        ctx.query,
        ctx.candidate_limit,
    ) {
        Ok(fts_hits) => {
            for (rank, item_id) in fts_hits.into_iter().enumerate() {
                fused.entry(item_id).or_default().add(
                    WEIGHT_TEXT_FTS,
                    rank,
                    SearchMatchSource::Fts,
                );
            }
        }
        Err(err) => {
            tracing::warn!(error = %err, "fts channel failed; continuing with text semantic");
        }
    }

    if let Some(embedder) = ctx.text_embedder {
        match embedder.embed_query(ctx.trimmed) {
            Ok(q_vec) => {
                let hits = ctx
                    .text_arena
                    .search(&q_vec, ctx.allowed, ctx.candidate_limit);
                for (rank, hit) in hits.into_iter().enumerate() {
                    fused.entry(hit.item_id).or_default().add(
                        WEIGHT_TEXT_SEMANTIC,
                        rank,
                        SearchMatchSource::Text,
                    );
                }
            }
            Err(err) => {
                tracing::warn!(error = %err, "text query embedding failed; degrading channel");
            }
        }
    }
}

/// Finds items similar to an existing `target_item_id`, excluding `target_item_id` itself.
///
/// Uses multi-keyframe `MaxSim` when the target item has multiple visual sub-vectors.
pub fn find_similar(
    db: &Database,
    target_item_id: Uuid,
    visual_arena: &VectorArena,
    text_arena: &VectorArena,
    mode: SearchMode,
    limit: usize,
    visual_min_score: f32,
) -> CoreResult<SearchResponse> {
    find_similar_with_filters(
        db,
        target_item_id,
        visual_arena,
        text_arena,
        mode,
        limit,
        visual_min_score,
        &SimilarFilter::default(),
    )
}

/// Variant of [`find_similar`] applying optional kind, status, category, tag,
/// and calibration overrides.
#[allow(clippy::too_many_arguments)]
pub fn find_similar_with_filters(
    db: &Database,
    target_item_id: Uuid,
    visual_arena: &VectorArena,
    text_arena: &VectorArena,
    mode: SearchMode,
    limit: usize,
    visual_min_score: f32,
    filter: &SimilarFilter,
) -> CoreResult<SearchResponse> {
    let started = Instant::now();
    if items::get(db.conn(), target_item_id)?.is_none() {
        return Err(CoreError::NotFound(format!("item {target_item_id}")));
    }

    let query_label = format!("similar:{target_item_id}");
    if limit == 0 {
        return Ok(empty_response(query_label, mode, started));
    }

    let effective_kind = match mode {
        SearchMode::Links => Some(ItemKind::Link),
        SearchMode::All | SearchMode::Visual | SearchMode::Text => filter.kind,
    };

    let allowed = resolve_allowed_ids(
        db.conn(),
        effective_kind,
        filter.status,
        filter.category_slug.as_deref(),
        filter.tag.as_deref(),
    )?;

    if matches!(&allowed, Some(set) if set.is_empty()) {
        return Ok(empty_response(query_label, mode, started));
    }

    let candidate_limit = limit
        .saturating_mul(CHANNEL_OVERSAMPLE_FACTOR)
        .max(CHANNEL_MIN_CANDIDATES);
    let cal = filter.calibration.unwrap_or_default();
    let mut fused: HashMap<Uuid, FusedAccumulator> = HashMap::new();

    let use_visual = matches!(mode, SearchMode::All | SearchMode::Visual);
    let use_text = matches!(mode, SearchMode::All | SearchMode::Text | SearchMode::Links);

    if use_visual {
        let query_vecs = load_item_vectors(
            db.conn(),
            visual_arena,
            target_item_id,
            VectorSpace::VisualSiglip2,
        )?;
        if !query_vecs.is_empty() {
            let hits = visual_arena.search_maxsim_multi_calibrated(
                &query_vecs,
                cal,
                visual_min_score,
                allowed.as_ref(),
                Some(target_item_id),
                candidate_limit,
            );
            let weight = if mode == SearchMode::Visual {
                WEIGHT_VISUAL_PRIMARY
            } else {
                WEIGHT_ALL_VISUAL
            };
            for (rank, hit) in hits.into_iter().enumerate() {
                fused
                    .entry(hit.item_id)
                    .or_default()
                    .add(weight, rank, SearchMatchSource::Visual);
            }
        }
    }

    if use_text {
        let query_vecs =
            load_item_vectors(db.conn(), text_arena, target_item_id, VectorSpace::TextE5)?;
        if !query_vecs.is_empty() {
            let hits = text_arena.search_maxsim_multi(
                &query_vecs,
                allowed.as_ref(),
                Some(target_item_id),
                candidate_limit,
            );
            let weight = if mode == SearchMode::All {
                WEIGHT_ALL_TEXT
            } else {
                WEIGHT_TEXT_SEMANTIC
            };
            for (rank, hit) in hits.into_iter().enumerate() {
                fused
                    .entry(hit.item_id)
                    .or_default()
                    .add(weight, rank, SearchMatchSource::Text);
            }
        }
    }

    let hits = finalize_hits(db.conn(), fused, limit)?;
    Ok(SearchResponse {
        query: query_label,
        mode,
        total_returned: hits.len(),
        hits,
        next_cursor: None,
        took_ms: elapsed_ms(started),
    })
}

/// Finds visually similar items to an arbitrary decoded image using `SigLIP` 2 calibration.
pub fn find_similar_to_image(
    db: &Database,
    img: &DynamicImage,
    visual_arena: &VectorArena,
    visual_embedder: &dyn VisualEmbedder,
    limit: usize,
    visual_min_score: f32,
) -> CoreResult<SearchResponse> {
    let started = Instant::now();
    let query_label = "similar:image".to_owned();
    if limit == 0 {
        return Ok(empty_response(query_label, SearchMode::Visual, started));
    }

    let q_vec = visual_embedder.embed_image(img)?;
    let cal = visual_embedder.calibration();
    let arena_hits: Vec<ArenaHit> =
        visual_arena.search_with_calibration(&q_vec, cal, visual_min_score, None, limit);

    let mut hits = Vec::with_capacity(arena_hits.len());
    for ah in arena_hits {
        if let Some(hit) = hydrate_hit(
            db.conn(),
            ah.item_id,
            ah.score,
            vec![SearchMatchSource::Visual],
        )? {
            hits.push(hit);
        }
    }

    Ok(SearchResponse {
        query: query_label,
        mode: SearchMode::Visual,
        total_returned: hits.len(),
        hits,
        next_cursor: None,
        took_ms: elapsed_ms(started),
    })
}

fn run_fts_channel(
    conn: &Connection,
    trimmed_query: &str,
    effective_kind: Option<ItemKind>,
    query: &SearchQuery,
    limit: usize,
) -> CoreResult<Vec<Uuid>> {
    let params = FtsSearchParams {
        query: trimmed_query.to_owned(),
        kind: effective_kind,
        status: query.status,
        category_slug: query.category_slug.clone(),
        tag: query.tag.clone(),
        limit,
    };
    Ok(search_fts(conn, &params)?
        .into_iter()
        .map(|h| h.item_id)
        .collect())
}

fn load_item_vectors(
    conn: &Connection,
    arena: &VectorArena,
    item_id: Uuid,
    space: VectorSpace,
) -> CoreResult<Vec<Vec<f32>>> {
    let in_arena = arena.get_item_vectors_f32(item_id);
    if !in_arena.is_empty() {
        return Ok(in_arena.into_iter().map(|(_, v)| v).collect());
    }
    let db_rows = vectors::get_by_item_space(conn, item_id, space)?;
    let mut out = Vec::with_capacity(db_rows.len());
    for row in db_rows {
        let decoded = f16_le_bytes_to_f32(&row.norm_f16)?;
        if decoded.len() == arena.dims() {
            out.push(decoded);
        }
    }
    Ok(out)
}

fn resolve_allowed_ids(
    conn: &Connection,
    kind: Option<ItemKind>,
    status: Option<ItemStatus>,
    category_slug: Option<&str>,
    tag: Option<&str>,
) -> CoreResult<Option<HashSet<Uuid>>> {
    if kind.is_none() && status.is_none() && category_slug.is_none() && tag.is_none() {
        return Ok(None);
    }

    let mut sql = String::from("SELECT i.id FROM items i WHERE 1 = 1");
    let mut bind: Vec<Value> = Vec::new();

    if let Some(k) = kind {
        sql.push_str(" AND i.kind = ?");
        bind.push(Value::Text(k.as_str().to_owned()));
    }
    if let Some(s) = status {
        sql.push_str(" AND i.status = ?");
        bind.push(Value::Text(s.as_str().to_owned()));
    }
    if let Some(cat) = category_slug {
        sql.push_str(" AND i.category_slug = ?");
        bind.push(Value::Text(cat.to_owned()));
    }
    if let Some(t) = tag {
        sql.push_str(
            " AND EXISTS (
                SELECT 1
                FROM item_tags it
                JOIN tags tg ON tg.id = it.tag_id
                WHERE it.item_id = i.id AND tg.slug = ?
            )",
        );
        bind.push(Value::Text(t.to_owned()));
    }

    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt.query_map(params_from_iter(bind), |r| r.get::<_, String>(0))?;
    let mut ids = HashSet::new();
    for row in rows {
        ids.insert(parse_uuid(&row?)?);
    }
    Ok(Some(ids))
}

fn finalize_hits(
    conn: &Connection,
    fused: HashMap<Uuid, FusedAccumulator>,
    limit: usize,
) -> CoreResult<Vec<SearchHit>> {
    let mut ranked: Vec<(Uuid, FusedAccumulator)> = fused.into_iter().collect();
    ranked.sort_by(|(id_a, acc_a), (id_b, acc_b)| {
        acc_b
            .score
            .total_cmp(&acc_a.score)
            .then_with(|| id_a.cmp(id_b))
    });

    let mut hits = Vec::with_capacity(ranked.len().min(limit));
    for (item_id, acc) in ranked {
        if hits.len() >= limit {
            break;
        }
        if let Some(hit) = hydrate_hit(conn, item_id, acc.score, acc.sources)? {
            hits.push(hit);
        }
    }
    Ok(hits)
}

fn hydrate_hit(
    conn: &Connection,
    item_id: Uuid,
    score: f32,
    sources: Vec<SearchMatchSource>,
) -> CoreResult<Option<SearchHit>> {
    let Some(item) = items::get(conn, item_id)? else {
        return Ok(None);
    };
    let file = files::get(conn, item_id)?;
    let tag_slugs = tags::list_for_item(conn, item_id)?
        .into_iter()
        .map(|t| t.slug)
        .collect();
    let snippet = build_snippet(&item);
    Ok(Some(SearchHit {
        item,
        file,
        tags: tag_slugs,
        score,
        sources,
        snippet,
    }))
}

fn build_snippet(item: &Item) -> Option<String> {
    let source = if !item.summary.trim().is_empty() {
        item.summary.trim()
    } else if !item.body_text.trim().is_empty() {
        item.body_text.trim()
    } else {
        return None;
    };

    let mut chars = source.chars();
    let head: String = chars.by_ref().take(SNIPPET_MAX_CHARS).collect();
    if chars.next().is_some() {
        Some(format!("{head}..."))
    } else {
        Some(head)
    }
}

fn empty_response(query: String, mode: SearchMode, started: Instant) -> SearchResponse {
    SearchResponse {
        query,
        mode,
        hits: Vec::new(),
        total_returned: 0,
        next_cursor: None,
        took_ms: elapsed_ms(started),
    }
}

fn elapsed_ms(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}
