use std::collections::HashMap;

use casier_protocol::domain::{Tag, TagAssignment, TagSource};
use rusqlite::{Connection, OptionalExtension, params, types::Value};
use uuid::Uuid;

use crate::db::fts::sync_item_fts;
use crate::db::parse_enum;
use crate::error::{CoreError, CoreResult};

/// Normalizes an arbitrary tag string into a strict `[a-z0-9-]+` canonical slug.
///
/// Folds common Latin diacritics to ASCII, collapses non-alphanumeric runs into
/// single hyphens, and trims leading/trailing hyphens.
///
/// # Errors
/// Returns `CoreError::InvalidInput` if nothing remains after normalization.
pub fn normalize_slug(raw: &str) -> CoreResult<String> {
    let mut out = String::with_capacity(raw.len());
    let mut pending_dash = false;

    for ch in raw.chars() {
        for lower in ch.to_lowercase() {
            if let Some(ascii) = fold_latin_to_ascii(lower) {
                if pending_dash && !out.is_empty() {
                    out.push('-');
                }
                pending_dash = false;
                out.push(ascii);
            } else if !out.is_empty() {
                pending_dash = true;
            }
        }
    }

    if out.is_empty() {
        return Err(CoreError::InvalidInput(format!(
            "tag slug '{raw}' is empty after normalization"
        )));
    }

    Ok(out)
}

/// Inserts a canonical tag if it does not already exist and returns it.
///
/// # Errors
/// Returns `CoreError::InvalidInput` if `raw_slug` normalizes to empty, or `CoreError::Sqlite`.
pub fn upsert(conn: &Connection, raw_slug: &str) -> CoreResult<Tag> {
    let slug = normalize_slug(raw_slug)?;
    conn.execute(
        "INSERT INTO tags (slug, usage_count) VALUES (?1, 0) ON CONFLICT(slug) DO NOTHING",
        params![slug],
    )?;
    get_by_slug(conn, &slug)?
        .ok_or_else(|| CoreError::NotFound(format!("tag '{slug}' disappeared after upsert")))
}

/// Fetches a canonical tag by exact normalized slug.
///
/// # Errors
/// Returns `CoreError::Sqlite` on database failure.
pub fn get_by_slug(conn: &Connection, slug: &str) -> CoreResult<Option<Tag>> {
    let tag = conn
        .query_row(
            "SELECT id, slug, usage_count FROM tags WHERE slug = ?1",
            params![slug],
            |row| {
                Ok(Tag {
                    id: row.get(0)?,
                    slug: row.get(1)?,
                    usage_count: row.get(2)?,
                })
            },
        )
        .optional()?;
    Ok(tag)
}

/// Attaches a tag to an item, maintaining `tags.usage_count` and syncing `items_fts`.
///
/// Re-attaching an existing tag does not double-count `usage_count`. If the new
/// provenance is [`TagSource::User`], it promotes an existing automated assignment.
///
/// # Errors
/// Returns `CoreError::InvalidInput` on empty normalized slug or `CoreError::Sqlite`.
pub fn attach(
    conn: &Connection,
    item_id: Uuid,
    raw_slug: &str,
    source: TagSource,
) -> CoreResult<Tag> {
    let tag = upsert(conn, raw_slug)?;
    let item_id_str = item_id.to_string();

    let inserted = conn.execute(
        "INSERT INTO item_tags (item_id, tag_id, source) VALUES (?1, ?2, ?3)
         ON CONFLICT(item_id, tag_id) DO NOTHING",
        params![item_id_str, tag.id, source.as_str()],
    )?;

    if inserted == 1 {
        conn.execute(
            "UPDATE tags SET usage_count = usage_count + 1 WHERE id = ?1",
            params![tag.id],
        )?;
    } else if source == TagSource::User {
        conn.execute(
            "UPDATE item_tags SET source = ?3 WHERE item_id = ?1 AND tag_id = ?2 AND source != ?3",
            params![item_id_str, tag.id, TagSource::User.as_str()],
        )?;
    }

    sync_item_fts(conn, &item_id_str)?;
    get_by_slug(conn, &tag.slug)?
        .ok_or_else(|| CoreError::NotFound(format!("tag '{}' disappeared after attach", tag.slug)))
}

/// Detaches a tag from an item, decrementing `tags.usage_count` and syncing `items_fts`.
///
/// Returns `true` if the tag was attached and removed, or `false` if it was absent.
///
/// # Errors
/// Returns `CoreError::InvalidInput` on empty normalized slug or `CoreError::Sqlite`.
pub fn detach(conn: &Connection, item_id: Uuid, raw_slug: &str) -> CoreResult<bool> {
    let slug = normalize_slug(raw_slug)?;
    let Some(tag) = get_by_slug(conn, &slug)? else {
        return Ok(false);
    };

    let item_id_str = item_id.to_string();
    let deleted = conn.execute(
        "DELETE FROM item_tags WHERE item_id = ?1 AND tag_id = ?2",
        params![item_id_str, tag.id],
    )?;

    if deleted == 1 {
        conn.execute(
            "UPDATE tags SET usage_count = MAX(usage_count - 1, 0) WHERE id = ?1",
            params![tag.id],
        )?;
        sync_item_fts(conn, &item_id_str)?;
        Ok(true)
    } else {
        Ok(false)
    }
}

/// Detaches all tags attached to `item_id` with a specific [`TagSource`] (e.g. clearing stale
/// automated `TagSource::Vlm` tags before re-triaging while preserving `TagSource::User` tags).
pub fn detach_by_source(
    conn: &Connection,
    item_id: Uuid,
    source: TagSource,
) -> CoreResult<usize> {
    let item_id_str = item_id.to_string();
    let mut stmt = conn.prepare(
        "SELECT tag_id FROM item_tags WHERE item_id = ?1 AND source = ?2",
    )?;
    let tag_ids: Vec<i64> = stmt
        .query_map(params![item_id_str, source.as_str()], |row| row.get(0))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    if tag_ids.is_empty() {
        return Ok(0);
    }

    let removed = conn.execute(
        "DELETE FROM item_tags WHERE item_id = ?1 AND source = ?2",
        params![item_id_str, source.as_str()],
    )?;
    for tag_id in tag_ids {
        conn.execute(
            "UPDATE tags SET usage_count = MAX(usage_count - 1, 0) WHERE id = ?1",
            params![tag_id],
        )?;
    }
    sync_item_fts(conn, &item_id_str)?;
    Ok(removed)
}

/// Detaches a specific tag slug from `item_id` ONLY when its provenance matches `source`
/// (e.g., removing an automated `TagSource::Face` tag without touching `TagSource::User`).
pub fn detach_by_slug_and_source(
    conn: &Connection,
    item_id: Uuid,
    raw_slug: &str,
    source: TagSource,
) -> CoreResult<bool> {
    let slug = normalize_slug(raw_slug)?;
    let Some(tag) = get_by_slug(conn, &slug)? else {
        return Ok(false);
    };
    let item_id_str = item_id.to_string();
    let deleted = conn.execute(
        "DELETE FROM item_tags WHERE item_id = ?1 AND tag_id = ?2 AND source = ?3",
        params![item_id_str, tag.id, source.as_str()],
    )?;
    if deleted == 1 {
        conn.execute(
            "UPDATE tags SET usage_count = MAX(usage_count - 1, 0) WHERE id = ?1",
            params![tag.id],
        )?;
        sync_item_fts(conn, &item_id_str)?;
        Ok(true)
    } else {
        Ok(false)
    }
}

/// Lists tags assigned to `item_id`, ordered by provenance relevance (`user` > `face` > `vlm`
/// > `rule` > `extractor`), then usage count descending and slug ascending.
///
/// # Errors
/// Returns `CoreError::Sqlite` or `CoreError::InvalidInput` on invalid stored `source`.
pub fn list_for_item(conn: &Connection, item_id: Uuid) -> CoreResult<Vec<TagAssignment>> {
    let mut stmt = conn.prepare(
        "SELECT t.id, t.slug, t.usage_count, it.source
         FROM item_tags it
         JOIN tags t ON t.id = it.tag_id
         WHERE it.item_id = ?1
         ORDER BY CASE it.source
                    WHEN 'user' THEN 0
                    WHEN 'face' THEN 1
                    WHEN 'vlm' THEN 2
                    WHEN 'rule' THEN 3
                    ELSE 4
                  END ASC,
                  t.usage_count DESC,
                  t.slug ASC",
    )?;
    let rows = stmt.query_map(params![item_id.to_string()], |row| {
        Ok((
            row.get::<_, i64>(0)?,
            row.get::<_, String>(1)?,
            row.get::<_, i64>(2)?,
            row.get::<_, String>(3)?,
        ))
    })?;

    let mut out = Vec::new();
    for row in rows {
        let (tag_id, slug, usage_count, source_str) = row?;
        out.push(TagAssignment {
            tag_id,
            slug,
            usage_count,
            source: parse_enum::<TagSource>(&source_str, "item_tags.source")?,
        });
    }
    Ok(out)
}

/// Batch-loads ordered tag slugs for all `item_ids` in a single query (zero N+1).
///
/// Ordered by provenance relevance (`user` > `vlm` > `rule` > `extractor`), then usage count
/// descending and slug ascending.
pub fn list_tags_for_items_batch(
    conn: &Connection,
    item_ids: &[Uuid],
) -> CoreResult<HashMap<Uuid, Vec<String>>> {
    let mut map: HashMap<Uuid, Vec<String>> = HashMap::new();
    if item_ids.is_empty() {
        return Ok(map);
    }

    let placeholders = vec!["?"; item_ids.len()].join(", ");
    let sql = format!(
        "SELECT it.item_id, t.slug
         FROM item_tags it
         JOIN tags t ON t.id = it.tag_id
         WHERE it.item_id IN ({placeholders})
         ORDER BY it.item_id ASC,
                  CASE it.source
                    WHEN 'user' THEN 0
                    WHEN 'face' THEN 1
                    WHEN 'vlm' THEN 2
                    WHEN 'rule' THEN 3
                    ELSE 4
                  END ASC,
                  t.usage_count DESC,
                  t.slug ASC"
    );
    let bind: Vec<Value> = item_ids
        .iter()
        .map(|id| Value::Text(id.to_string()))
        .collect();
    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt.query_map(rusqlite::params_from_iter(bind), |row| {
        Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
    })?;
    for row in rows {
        let (raw_id, slug) = row?;
        if let Ok(id) = Uuid::parse_str(&raw_id) {
            map.entry(id).or_default().push(slug);
        }
    }
    Ok(map)
}

/// Lists the top canonical tags currently in use (`usage_count > 0`) for VLM prompt injection.
///
/// # Errors
/// Returns `CoreError::Sqlite` on database failure.
pub fn list_canonical_top(conn: &Connection, limit: usize) -> CoreResult<Vec<Tag>> {
    if limit == 0 {
        return Ok(Vec::new());
    }
    let limit_i64 = i64::try_from(limit).unwrap_or(i64::MAX);
    let mut stmt = conn.prepare(
        "SELECT id, slug, usage_count
         FROM tags
         WHERE usage_count > 0
         ORDER BY usage_count DESC, slug ASC
         LIMIT ?1",
    )?;
    let rows = stmt.query_map(params![limit_i64], |row| {
        Ok(Tag {
            id: row.get(0)?,
            slug: row.get(1)?,
            usage_count: row.get(2)?,
        })
    })?;
    rows.collect::<rusqlite::Result<Vec<_>>>()
        .map_err(Into::into)
}

fn fold_latin_to_ascii(ch: char) -> Option<char> {
    if ch.is_ascii_lowercase() || ch.is_ascii_digit() {
        return Some(ch);
    }
    match ch {
        'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' => Some('a'),
        'ç' => Some('c'),
        'è' | 'é' | 'ê' | 'ë' => Some('e'),
        'ì' | 'í' | 'î' | 'ï' => Some('i'),
        'ñ' => Some('n'),
        'ò' | 'ó' | 'ô' | 'õ' | 'ö' => Some('o'),
        'ù' | 'ú' | 'û' | 'ü' => Some('u'),
        'ý' | 'ÿ' => Some('y'),
        _ => None,
    }
}
