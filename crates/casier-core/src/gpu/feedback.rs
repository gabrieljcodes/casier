//! Few-shot `routing_feedback` selector backed by `simsimd` `f16` dot products
//! with chronological backfill when embeddings are absent.

use std::collections::HashSet;

use casier_protocol::domain::RoutingFeedback;
use simsimd::{SpatialSimilarity, f16 as SimdF16};

use crate::db::Database;
use crate::db::repos::feedback;
use crate::error::CoreResult;

/// Selects up to `limit` historical user routing overrides to guide VLM classification.
///
/// When `query_embed_f16` is present and valid (non-empty even byte length), rows
/// carrying matching-length `embed_f16` blobs are ranked by hardware-accelerated
/// `simsimd::SpatialSimilarity::dot`. Any remaining slots (or all slots when no
/// query embedding is supplied) are backfilled with the most recent feedback rows.
pub fn select_few_shot_examples(
    db: &Database,
    query_embed_f16: Option<&[u8]>,
    limit: usize,
) -> CoreResult<Vec<RoutingFeedback>> {
    if limit == 0 {
        return Ok(Vec::new());
    }

    let mut selected = Vec::with_capacity(limit);
    let mut seen_ids = HashSet::new();

    if let Some(query_bytes) = query_embed_f16
        && query_bytes.len() >= 2
        && query_bytes.len().is_multiple_of(2)
    {
        let query_vec = decode_le_f16(query_bytes);
        let candidates = feedback::list_all_with_embeddings(db.conn())?;
        let mut scored: Vec<(f64, RoutingFeedback)> = Vec::new();
        for row in candidates {
            let Some(ref cand_bytes) = row.embed_f16 else {
                continue;
            };
            if cand_bytes.len() != query_bytes.len() {
                continue;
            }
            let cand_vec = decode_le_f16(cand_bytes);
            if let Some(score) = SimdF16::dot(&query_vec, &cand_vec)
                && score.is_finite()
            {
                scored.push((score, row));
            }
        }
        scored.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| b.1.created_at.cmp(&a.1.created_at))
                .then_with(|| b.1.id.cmp(&a.1.id))
        });

        for (_, row) in scored.into_iter().take(limit) {
            seen_ids.insert(row.id);
            selected.push(row);
        }
    }

    if selected.len() < limit {
        let fetch_limit = limit.saturating_add(seen_ids.len());
        let recent = feedback::list_recent(db.conn(), fetch_limit)?;
        for row in recent {
            if seen_ids.insert(row.id) {
                selected.push(row);
                if selected.len() >= limit {
                    break;
                }
            }
        }
    }

    Ok(selected)
}

fn decode_le_f16(bytes: &[u8]) -> Vec<SimdF16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&pair| SimdF16(u16::from_le_bytes(pair)))
        .collect()
}
