use casier_protocol::domain::RoutingFeedback;
use rusqlite::{Connection, OptionalExtension, Row, params};
use uuid::Uuid;

use crate::db::parse_opt_uuid;
use crate::error::{CoreError, CoreResult};

const SELECT_FEEDBACK_COLS: &str = "
    id, item_id, original_filename, mime_type, origin_domain,
    summary_snippet, predicted_category, chosen_category, chosen_filename,
    embed_f16, created_at";

/// Input payload for recording a manual routing correction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewRoutingFeedback {
    /// Optional linked item ID (may become `None` later if the item is deleted).
    pub item_id: Option<Uuid>,
    /// Original filename at the time of correction.
    pub original_filename: Option<String>,
    /// MIME type at the time of correction.
    pub mime_type: Option<String>,
    /// Origin domain at the time of correction.
    pub origin_domain: Option<String>,
    /// Brief content summary snippet.
    pub summary_snippet: Option<String>,
    /// Category predicted before user override.
    pub predicted_category: Option<String>,
    /// Category selected by the user.
    pub chosen_category: String,
    /// Filename selected by the user, if renamed.
    pub chosen_filename: Option<String>,
    /// Optional raw `f16` embedding for few-shot nearest-neighbor retrieval.
    pub embed_f16: Option<Vec<u8>>,
    /// Unix epoch timestamp (seconds) when recorded.
    pub created_at: i64,
}

/// Inserts a manual routing correction and returns the persisted record.
///
/// # Errors
/// Returns `CoreError::Sqlite` or decode errors on failure.
pub fn record(conn: &Connection, entry: &NewRoutingFeedback) -> CoreResult<RoutingFeedback> {
    conn.execute(
        "INSERT INTO routing_feedback (
            item_id, original_filename, mime_type, origin_domain,
            summary_snippet, predicted_category, chosen_category,
            chosen_filename, embed_f16, created_at
        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
        params![
            entry.item_id.map(|id| id.to_string()),
            entry.original_filename,
            entry.mime_type,
            entry.origin_domain,
            entry.summary_snippet,
            entry.predicted_category,
            entry.chosen_category,
            entry.chosen_filename,
            entry.embed_f16,
            entry.created_at,
        ],
    )?;

    let id = conn.last_insert_rowid();
    let sql = format!("SELECT {SELECT_FEEDBACK_COLS} FROM routing_feedback WHERE id = ?1");
    let raw = conn
        .query_row(&sql, params![id], read_raw_feedback)
        .optional()?
        .ok_or_else(|| CoreError::NotFound(format!("routing_feedback {id}")))?;
    map_raw_feedback(raw)
}

/// Lists recent routing feedback records, newest first.
///
/// # Errors
/// Returns `CoreError::Sqlite` or decode errors on malformed persisted UUIDs.
pub fn list_recent(conn: &Connection, limit: usize) -> CoreResult<Vec<RoutingFeedback>> {
    if limit == 0 {
        return Ok(Vec::new());
    }
    let limit_i64 = i64::try_from(limit).unwrap_or(i64::MAX);
    let sql = format!(
        "SELECT {SELECT_FEEDBACK_COLS}
         FROM routing_feedback
         ORDER BY created_at DESC, id DESC
         LIMIT ?1"
    );
    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt.query_map(params![limit_i64], read_raw_feedback)?;
    rows.map(|r| map_raw_feedback(r?)).collect()
}

/// Lists up to `limit` routing feedback entries that store an `embed_f16` vector, newest first.
///
/// # Errors
/// Returns `CoreError::Sqlite` or decode errors on malformed persisted UUIDs.
pub fn list_with_embeddings(conn: &Connection, limit: usize) -> CoreResult<Vec<RoutingFeedback>> {
    if limit == 0 {
        return Ok(Vec::new());
    }
    let limit_i64 = i64::try_from(limit).unwrap_or(i64::MAX);
    let sql = format!(
        "SELECT {SELECT_FEEDBACK_COLS}
         FROM routing_feedback
         WHERE embed_f16 IS NOT NULL
         ORDER BY created_at DESC, id DESC
         LIMIT ?1"
    );
    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt.query_map(params![limit_i64], read_raw_feedback)?;
    rows.map(|r| map_raw_feedback(r?)).collect()
}

/// Lists all routing feedback entries that store an `embed_f16` vector, newest first.
///
/// # Errors
/// Returns `CoreError::Sqlite` or decode errors on malformed persisted UUIDs.
pub fn list_all_with_embeddings(conn: &Connection) -> CoreResult<Vec<RoutingFeedback>> {
    let sql = format!(
        "SELECT {SELECT_FEEDBACK_COLS}
         FROM routing_feedback
         WHERE embed_f16 IS NOT NULL
         ORDER BY created_at DESC, id DESC"
    );
    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt.query_map([], read_raw_feedback)?;
    rows.map(|r| map_raw_feedback(r?)).collect()
}

struct RawFeedback {
    id: i64,
    item_id: Option<String>,
    original_filename: Option<String>,
    mime_type: Option<String>,
    origin_domain: Option<String>,
    summary_snippet: Option<String>,
    predicted_category: Option<String>,
    chosen_category: String,
    chosen_filename: Option<String>,
    embed_f16: Option<Vec<u8>>,
    created_at: i64,
}

fn read_raw_feedback(row: &Row<'_>) -> rusqlite::Result<RawFeedback> {
    Ok(RawFeedback {
        id: row.get(0)?,
        item_id: row.get(1)?,
        original_filename: row.get(2)?,
        mime_type: row.get(3)?,
        origin_domain: row.get(4)?,
        summary_snippet: row.get(5)?,
        predicted_category: row.get(6)?,
        chosen_category: row.get(7)?,
        chosen_filename: row.get(8)?,
        embed_f16: row.get(9)?,
        created_at: row.get(10)?,
    })
}

fn map_raw_feedback(raw: RawFeedback) -> CoreResult<RoutingFeedback> {
    Ok(RoutingFeedback {
        id: raw.id,
        item_id: parse_opt_uuid(raw.item_id.as_deref())?,
        original_filename: raw.original_filename,
        mime_type: raw.mime_type,
        origin_domain: raw.origin_domain,
        summary_snippet: raw.summary_snippet,
        predicted_category: raw.predicted_category,
        chosen_category: raw.chosen_category,
        chosen_filename: raw.chosen_filename,
        embed_f16: raw.embed_f16,
        created_at: raw.created_at,
    })
}
