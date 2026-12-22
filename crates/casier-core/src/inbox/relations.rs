//! Semantic item relation scoring and persistence backed by `VectorArena` (`simsimd`).

use casier_protocol::api::RelatedItemSummary;
use casier_protocol::domain::{ItemRelation, RelationKind};
use uuid::Uuid;

use crate::db::Database;
use crate::db::repos::{items, relations};
use crate::error::CoreResult;
use crate::search::arena::VectorArena;

/// Queries `text_arena` for semantically similar items (excluding `item_id`),
/// filters hits with `score >= min_score`, persists outgoing [`RelationKind::Semantic`]
/// edges in `item_relations`, and returns UI/mirror summaries ordered by `score DESC`.
pub fn compute_and_persist_relations(
    db: &Database,
    item_id: Uuid,
    embed_f32: &[f32],
    text_arena: &VectorArena,
    min_score: f32,
    max_count: usize,
) -> CoreResult<Vec<RelatedItemSummary>> {
    if max_count == 0 || text_arena.is_empty() || embed_f32.len() != text_arena.dims() {
        return Ok(Vec::new());
    }

    let query_batch = [embed_f32.to_vec()];
    let candidates = text_arena.search_maxsim_multi(&query_batch, None, Some(item_id), max_count);

    let mut summaries = Vec::new();
    for hit in candidates {
        if !hit.score.is_finite() || hit.score < min_score {
            continue;
        }
        let Some(target) = items::get(db.conn(), hit.item_id)? else {
            continue;
        };

        let rel = ItemRelation {
            src_item_id: item_id,
            dst_item_id: hit.item_id,
            score: hit.score,
            relation: RelationKind::Semantic,
        };
        relations::upsert(db.conn(), &rel)?;

        summaries.push(RelatedItemSummary {
            item_id: target.id,
            kind: target.kind,
            title: target.title,
            origin_domain: target.origin_domain,
            score: hit.score,
            relation: RelationKind::Semantic,
        });
    }

    Ok(summaries)
}
