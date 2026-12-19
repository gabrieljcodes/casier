use std::collections::HashSet;

use casier_protocol::domain::{ItemKind, ItemStatus};
use rusqlite::types::Value;
use rusqlite::{Connection, OptionalExtension, params, params_from_iter};
use uuid::Uuid;

use crate::error::CoreResult;

const MAX_FTS_TOKENS: usize = 32;

/// Filter options for weighted BM25 full-text search.
#[derive(Debug, Clone, Default)]
pub struct FtsSearchParams {
    /// Raw user search text; sanitized safely before hitting FTS5 `MATCH`.
    pub query: String,
    /// Restrict results to a specific item kind.
    pub kind: Option<ItemKind>,
    /// Restrict results to a specific item status.
    pub status: Option<ItemStatus>,
    /// Restrict results to a specific category slug.
    pub category_slug: Option<String>,
    /// Restrict results to items carrying this normalized tag slug.
    pub tag: Option<String>,
    /// Maximum number of results to return.
    pub limit: usize,
}

/// Ranked full-text hit returned by [`search_fts`].
#[derive(Debug, Clone, PartialEq)]
pub struct FtsHit {
    /// Matching item UUID.
    pub item_id: Uuid,
    /// Positive relevance score derived from negated SQLite `bm25(...)`.
    /// Higher values indicate a stronger match.
    pub score: f64,
    /// Item title.
    pub title: String,
    /// Original filename if the item is backed by a file entry.
    pub original_filename: Option<String>,
    /// Item kind.
    pub kind: ItemKind,
    /// Item status.
    pub status: ItemStatus,
    /// Item category slug, if assigned.
    pub category_slug: Option<String>,
    /// Item origin domain, if present.
    pub origin_domain: Option<String>,
    /// Item summary text.
    pub summary: String,
}

/// Tokenizes arbitrary user input into a safe FTS5 `MATCH` expression.
///
/// Splits on any non-alphanumeric character so FTS5 syntax characters
/// (quotes, colons, parens, dashes, `+`, `*`, `^`, etc.) and keywords
/// (`AND`, `OR`, `NOT`, `NEAR`) can never trigger parse errors.
/// Tokens of length >= 2 receive a trailing prefix wildcard (`"tok"*`).
/// Returns `None` when the input contains no searchable tokens.
#[must_use]
pub fn sanitize_fts_query(raw: &str) -> Option<String> {
    let mut seen = HashSet::new();
    let mut tokens = Vec::new();

    for segment in raw.split(|c: char| !c.is_alphanumeric()) {
        if segment.is_empty() {
            continue;
        }
        let lower = segment.to_lowercase();
        if !seen.insert(lower.clone()) {
            continue;
        }
        if lower.chars().count() >= 2 {
            tokens.push(format!("\"{lower}\"*"));
        } else {
            tokens.push(format!("\"{lower}\""));
        }
        if tokens.len() >= MAX_FTS_TOKENS {
            break;
        }
    }

    if tokens.is_empty() {
        None
    } else {
        Some(tokens.join(" "))
    }
}

/// Rebuilds the `items_fts` row for a single item inside the caller's transaction.
///
/// Must be called after creating or mutating an item, its `file_entries` row,
/// or its attached tags. If the item no longer exists, its FTS row is removed.
///
/// # Errors
/// Returns `CoreError::Sqlite` if querying or updating `items_fts` fails.
pub fn sync_item_fts(conn: &Connection, item_id: &str) -> CoreResult<()> {
    conn.execute("DELETE FROM items_fts WHERE item_id = ?1", params![item_id])?;

    let row: Option<(String, String, String, String, String, String)> = conn
        .query_row(
            "SELECT
                i.title,
                COALESCE(f.original_filename, ''),
                COALESCE((
                    SELECT group_concat(t.slug, ' ')
                    FROM item_tags it
                    JOIN tags t ON t.id = it.tag_id
                    WHERE it.item_id = i.id
                ), ''),
                COALESCE(i.origin_domain, ''),
                i.summary,
                i.body_text
             FROM items i
             LEFT JOIN file_entries f ON f.item_id = i.id
             WHERE i.id = ?1",
            params![item_id],
            |r| {
                Ok((
                    r.get(0)?,
                    r.get(1)?,
                    r.get(2)?,
                    r.get(3)?,
                    r.get(4)?,
                    r.get(5)?,
                ))
            },
        )
        .optional()?;

    if let Some((title, original_filename, tags_flat, origin_domain, summary, body_text)) = row {
        conn.execute(
            "INSERT INTO items_fts (
                item_id, title, original_filename, tags_flat, origin_domain, summary, body_text
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                item_id,
                title,
                original_filename,
                tags_flat,
                origin_domain,
                summary,
                body_text,
            ],
        )?;
    }

    Ok(())
}

/// Removes an item's row from `items_fts`.
///
/// # Errors
/// Returns `CoreError::Sqlite` if deleting the row fails.
pub fn delete_item_fts(conn: &Connection, item_id: &str) -> CoreResult<()> {
    conn.execute("DELETE FROM items_fts WHERE item_id = ?1", params![item_id])?;
    Ok(())
}

/// Runs a weighted BM25 full-text search against `items_fts`.
///
/// Column weights match the table definition:
/// `(item_id=0.0, title=10.0, original_filename=6.0, tags_flat=8.0, origin_domain=5.0, summary=4.0, body_text=1.5)`.
///
/// # Errors
/// Returns `CoreError::Sqlite` on database errors or `CoreError::InvalidInput`
/// if stored enum values or UUIDs cannot be parsed.
pub fn search_fts(conn: &Connection, params: &FtsSearchParams) -> CoreResult<Vec<FtsHit>> {
    let Some(match_expr) = sanitize_fts_query(&params.query) else {
        return Ok(Vec::new());
    };
    if params.limit == 0 {
        return Ok(Vec::new());
    }

    let mut sql = String::from(
        "SELECT
            i.id,
            -bm25(items_fts, 0.0, 10.0, 6.0, 8.0, 5.0, 4.0, 1.5) AS score,
            i.title,
            f.original_filename,
            i.kind,
            i.status,
            i.category_slug,
            i.origin_domain,
            i.summary
         FROM items_fts
         JOIN items i ON i.id = items_fts.item_id
         LEFT JOIN file_entries f ON f.item_id = i.id
         WHERE items_fts MATCH ?",
    );
    let mut bind: Vec<Value> = vec![Value::Text(match_expr)];

    if let Some(kind) = params.kind {
        sql.push_str(" AND i.kind = ?");
        bind.push(Value::Text(kind.as_str().to_owned()));
    }
    if let Some(status) = params.status {
        sql.push_str(" AND i.status = ?");
        bind.push(Value::Text(status.as_str().to_owned()));
    }
    if let Some(category_slug) = &params.category_slug {
        sql.push_str(" AND i.category_slug = ?");
        bind.push(Value::Text(category_slug.clone()));
    }
    if let Some(tag) = &params.tag {
        sql.push_str(
            " AND EXISTS (
                SELECT 1
                FROM item_tags it
                JOIN tags t ON t.id = it.tag_id
                WHERE it.item_id = i.id AND t.slug = ?
            )",
        );
        bind.push(Value::Text(tag.clone()));
    }

    sql.push_str(" ORDER BY score DESC, i.created_at DESC LIMIT ?");
    let limit_i64 = i64::try_from(params.limit).unwrap_or(i64::MAX);
    bind.push(Value::Integer(limit_i64));

    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt.query_map(params_from_iter(bind), |row| {
        Ok((
            row.get::<_, String>(0)?,
            row.get::<_, f64>(1)?,
            row.get::<_, String>(2)?,
            row.get::<_, Option<String>>(3)?,
            row.get::<_, String>(4)?,
            row.get::<_, String>(5)?,
            row.get::<_, Option<String>>(6)?,
            row.get::<_, Option<String>>(7)?,
            row.get::<_, String>(8)?,
        ))
    })?;

    let mut hits = Vec::new();
    for row in rows {
        let (
            id_str,
            score,
            title,
            original_filename,
            kind_str,
            status_str,
            category_slug,
            origin_domain,
            summary,
        ) = row?;
        hits.push(FtsHit {
            item_id: crate::db::parse_uuid(&id_str)?,
            score,
            title,
            original_filename,
            kind: crate::db::parse_enum::<ItemKind>(&kind_str, "items.kind")?,
            status: crate::db::parse_enum::<ItemStatus>(&status_str, "items.status")?,
            category_slug,
            origin_domain,
            summary,
        });
    }

    Ok(hits)
}
