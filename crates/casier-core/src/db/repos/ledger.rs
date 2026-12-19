use casier_protocol::domain::{LedgerOp, LedgerOpKind};
use rusqlite::{Connection, OptionalExtension, Row, params};
use uuid::Uuid;

use crate::db::{parse_enum, parse_uuid};
use crate::error::{CoreError, CoreResult};

const SELECT_LEDGER_COLS: &str = "
    id, batch_id, item_id, op_kind, src_path, dst_path,
    symlink_path, blake3_verified, undone_at, created_at";

/// Input payload for inserting a reversible filesystem operation into `ledger_ops`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewLedgerOp {
    /// Logical batch UUID grouping operations for atomic undo.
    pub batch_id: Uuid,
    /// Target item UUID.
    pub item_id: Uuid,
    /// Kind of reversible filesystem operation.
    pub op_kind: LedgerOpKind,
    /// Original path before the operation, if any.
    pub src_path: Option<String>,
    /// Destination path after the operation, if any.
    pub dst_path: Option<String>,
    /// Symlink path created or modified, if any.
    pub symlink_path: Option<String>,
    /// Hex-encoded BLAKE3 digest verified during the move, if any.
    pub blake3_verified: Option<String>,
    /// Unix epoch timestamp (seconds) when recorded.
    pub created_at: i64,
}

/// Inserts a single ledger operation and returns the persisted row.
///
/// # Errors
/// Returns `CoreError::Sqlite` or decode errors on failure.
pub fn record(conn: &Connection, op: &NewLedgerOp) -> CoreResult<LedgerOp> {
    conn.execute(
        "INSERT INTO ledger_ops (
            batch_id, item_id, op_kind, src_path, dst_path,
            symlink_path, blake3_verified, undone_at, created_at
        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, NULL, ?8)",
        params![
            op.batch_id.to_string(),
            op.item_id.to_string(),
            op.op_kind.as_str(),
            op.src_path,
            op.dst_path,
            op.symlink_path,
            op.blake3_verified,
            op.created_at,
        ],
    )?;

    let id = conn.last_insert_rowid();
    let sql = format!("SELECT {SELECT_LEDGER_COLS} FROM ledger_ops WHERE id = ?1");
    let raw = conn
        .query_row(&sql, params![id], read_raw_ledger_op)
        .optional()?
        .ok_or_else(|| CoreError::NotFound(format!("ledger_op {id} missing after insert")))?;
    map_raw_ledger_op(raw)
}

/// Inserts multiple ledger operations in order. Call inside a transaction for atomicity.
///
/// # Errors
/// Returns `CoreError::Sqlite` or decode errors if any insert fails.
pub fn record_batch(conn: &Connection, ops: &[NewLedgerOp]) -> CoreResult<Vec<LedgerOp>> {
    let mut out = Vec::with_capacity(ops.len());
    for op in ops {
        out.push(record(conn, op)?);
    }
    Ok(out)
}

/// Lists all operations belonging to `batch_id` in insertion order (`id ASC`).
///
/// # Errors
/// Returns `CoreError::Sqlite` or decode errors on malformed persisted rows.
pub fn list_by_batch(conn: &Connection, batch_id: Uuid) -> CoreResult<Vec<LedgerOp>> {
    let sql = format!(
        "SELECT {SELECT_LEDGER_COLS}
         FROM ledger_ops
         WHERE batch_id = ?1
         ORDER BY id ASC"
    );
    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt.query_map(params![batch_id.to_string()], read_raw_ledger_op)?;
    rows.map(|r| map_raw_ledger_op(r?)).collect()
}

/// Lists all operations recorded for `item_id`, newest first (`id DESC`).
///
/// # Errors
/// Returns `CoreError::Sqlite` or decode errors on malformed persisted rows.
pub fn list_by_item(conn: &Connection, item_id: Uuid) -> CoreResult<Vec<LedgerOp>> {
    let sql = format!(
        "SELECT {SELECT_LEDGER_COLS}
         FROM ledger_ops
         WHERE item_id = ?1
         ORDER BY id DESC"
    );
    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt.query_map(params![item_id.to_string()], read_raw_ledger_op)?;
    rows.map(|r| map_raw_ledger_op(r?)).collect()
}

/// Returns the `batch_id` of the most recent operation that has not yet been undone.
///
/// # Errors
/// Returns `CoreError::Sqlite` or `CoreError::InvalidInput` on malformed UUIDs.
pub fn last_active_batch(conn: &Connection) -> CoreResult<Option<Uuid>> {
    let batch_str: Option<String> = conn
        .query_row(
            "SELECT batch_id
             FROM ledger_ops
             WHERE undone_at IS NULL
             ORDER BY id DESC
             LIMIT 1",
            [],
            |row| row.get(0),
        )
        .optional()?;
    batch_str.as_deref().map(parse_uuid).transpose()
}

/// Marks all un-undone operations in `batch_id` as reverted at `undone_at`.
///
/// # Errors
/// Returns `CoreError::Sqlite` on database failure.
pub fn mark_batch_undone(conn: &Connection, batch_id: Uuid, undone_at: i64) -> CoreResult<usize> {
    let changed = conn.execute(
        "UPDATE ledger_ops
         SET undone_at = ?2
         WHERE batch_id = ?1 AND undone_at IS NULL",
        params![batch_id.to_string(), undone_at],
    )?;
    Ok(changed)
}

struct RawLedgerOp {
    id: i64,
    batch_id: String,
    item_id: String,
    op_kind: String,
    src_path: Option<String>,
    dst_path: Option<String>,
    symlink_path: Option<String>,
    blake3_verified: Option<String>,
    undone_at: Option<i64>,
    created_at: i64,
}

fn read_raw_ledger_op(row: &Row<'_>) -> rusqlite::Result<RawLedgerOp> {
    Ok(RawLedgerOp {
        id: row.get(0)?,
        batch_id: row.get(1)?,
        item_id: row.get(2)?,
        op_kind: row.get(3)?,
        src_path: row.get(4)?,
        dst_path: row.get(5)?,
        symlink_path: row.get(6)?,
        blake3_verified: row.get(7)?,
        undone_at: row.get(8)?,
        created_at: row.get(9)?,
    })
}

fn map_raw_ledger_op(raw: RawLedgerOp) -> CoreResult<LedgerOp> {
    Ok(LedgerOp {
        id: raw.id,
        batch_id: parse_uuid(&raw.batch_id)?,
        item_id: parse_uuid(&raw.item_id)?,
        op_kind: parse_enum::<LedgerOpKind>(&raw.op_kind, "ledger_ops.op_kind")?,
        src_path: raw.src_path,
        dst_path: raw.dst_path,
        symlink_path: raw.symlink_path,
        blake3_verified: raw.blake3_verified,
        undone_at: raw.undone_at,
        created_at: raw.created_at,
    })
}
