use std::collections::HashMap;

use casier_protocol::domain::{FileEntry, ItemStatus};
use rusqlite::types::Value;
use rusqlite::{Connection, OptionalExtension, Row, params, params_from_iter};
use uuid::Uuid;

use crate::db::fts::sync_item_fts;
use crate::db::repos::map_sqlite_conflict;
use crate::db::{parse_opt_uuid, parse_uuid};
use crate::error::CoreResult;

const SELECT_FILE_COLS: &str = "
    item_id, group_id, is_sidecar_of, original_filename, suggested_filename,
    current_path, recent_symlink_path, mirror_md_path, mime_type, ext,
    size_bytes, blake3, phash, dev_id, inode, thumb_key, cooling_until, archived_at";

/// Inserts or updates a `file_entries` record and refreshes `items_fts` so
/// `original_filename` remains searchable.
///
/// # Errors
/// Returns `CoreError::Conflict` if `current_path` collides with another item or
/// a foreign key constraint fails, or `CoreError::Sqlite` on other DB errors.
pub fn upsert(conn: &Connection, entry: &FileEntry) -> CoreResult<()> {
    let item_id_str = entry.item_id.to_string();
    let group_id_str = entry.group_id.map(|id| id.to_string());
    let sidecar_str = entry.is_sidecar_of.map(|id| id.to_string());

    conn.execute(
        "INSERT INTO file_entries (
            item_id, group_id, is_sidecar_of, original_filename, suggested_filename,
            current_path, recent_symlink_path, mirror_md_path, mime_type, ext,
            size_bytes, blake3, phash, dev_id, inode, thumb_key, cooling_until, archived_at
        ) VALUES (
            ?1, ?2, ?3, ?4, ?5,
            ?6, ?7, ?8, ?9, ?10,
            ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18
        )
        ON CONFLICT(item_id) DO UPDATE SET
            group_id = excluded.group_id,
            is_sidecar_of = excluded.is_sidecar_of,
            original_filename = excluded.original_filename,
            suggested_filename = excluded.suggested_filename,
            current_path = excluded.current_path,
            recent_symlink_path = excluded.recent_symlink_path,
            mirror_md_path = excluded.mirror_md_path,
            mime_type = excluded.mime_type,
            ext = excluded.ext,
            size_bytes = excluded.size_bytes,
            blake3 = excluded.blake3,
            phash = excluded.phash,
            dev_id = excluded.dev_id,
            inode = excluded.inode,
            thumb_key = excluded.thumb_key,
            cooling_until = excluded.cooling_until,
            archived_at = excluded.archived_at",
        params![
            item_id_str,
            group_id_str,
            sidecar_str,
            entry.original_filename,
            entry.suggested_filename,
            entry.current_path,
            entry.recent_symlink_path,
            entry.mirror_md_path,
            entry.mime_type,
            entry.ext,
            entry.size_bytes,
            entry.blake3,
            entry.phash,
            entry.dev_id,
            entry.inode,
            entry.thumb_key,
            entry.cooling_until,
            entry.archived_at,
        ],
    )
    .map_err(|err| map_sqlite_conflict(err, "upsert file_entry"))?;

    sync_item_fts(conn, &item_id_str)?;
    Ok(())
}

/// Fetches a `file_entries` record by `item_id`.
///
/// # Errors
/// Returns `CoreError::Sqlite` or `CoreError::InvalidInput` if stored UUIDs are malformed.
pub fn get(conn: &Connection, item_id: Uuid) -> CoreResult<Option<FileEntry>> {
    let sql = format!("SELECT {SELECT_FILE_COLS} FROM file_entries WHERE item_id = ?1");
    let row = conn
        .query_row(&sql, params![item_id.to_string()], read_raw_file)
        .optional()?;
    row.map(map_raw_file).transpose()
}

/// Finds all file entries sharing the given hex-encoded BLAKE3 digest.
///
/// # Errors
/// Returns `CoreError::Sqlite` or `CoreError::InvalidInput` on malformed UUIDs.
pub fn find_by_blake3(conn: &Connection, blake3: &str) -> CoreResult<Vec<FileEntry>> {
    let sql =
        format!("SELECT {SELECT_FILE_COLS} FROM file_entries WHERE blake3 = ?1 ORDER BY item_id");
    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt.query_map(params![blake3], read_raw_file)?;
    rows.map(|r| map_raw_file(r?)).collect()
}

/// Finds a file entry by POSIX `(dev_id, inode)` identity for move/rename tracking.
///
/// # Errors
/// Returns `CoreError::Sqlite` or `CoreError::InvalidInput` on malformed UUIDs.
pub fn find_by_dev_inode(
    conn: &Connection,
    dev_id: i64,
    inode: i64,
) -> CoreResult<Option<FileEntry>> {
    let sql = format!(
        "SELECT {SELECT_FILE_COLS} FROM file_entries WHERE dev_id = ?1 AND inode = ?2 LIMIT 1"
    );
    let row = conn
        .query_row(&sql, params![dev_id, inode], read_raw_file)
        .optional()?;
    row.map(map_raw_file).transpose()
}

/// Lists cooling files whose `cooling_until` deadline has elapsed as of `now_unix`.
///
/// Filters to items still in [`ItemStatus::Cooling`] so archived, pinned-away,
/// or ignored items are excluded.
///
/// # Errors
/// Returns `CoreError::Sqlite` or `CoreError::InvalidInput` on malformed UUIDs.
pub fn list_cooling_ready(conn: &Connection, now_unix: i64) -> CoreResult<Vec<FileEntry>> {
    let mut stmt = conn.prepare(
        "SELECT
            f.item_id, f.group_id, f.is_sidecar_of, f.original_filename, f.suggested_filename,
            f.current_path, f.recent_symlink_path, f.mirror_md_path, f.mime_type, f.ext,
            f.size_bytes, f.blake3, f.phash, f.dev_id, f.inode, f.thumb_key,
            f.cooling_until, f.archived_at
         FROM file_entries f
         JOIN items i ON i.id = f.item_id
         WHERE f.cooling_until IS NOT NULL
           AND f.cooling_until <= ?1
           AND f.archived_at IS NULL
           AND i.status = ?2
         ORDER BY f.cooling_until ASC, f.item_id ASC",
    )?;
    let rows = stmt.query_map(
        params![now_unix, ItemStatus::Cooling.as_str()],
        read_raw_file,
    )?;
    rows.map(|r| map_raw_file(r?)).collect()
}

/// Lists all sidecar file entries attached to `primary_item_id`.
///
/// # Errors
/// Returns `CoreError::Sqlite` or `CoreError::InvalidInput` on malformed UUIDs.
pub fn list_sidecars_for_item(
    conn: &Connection,
    primary_item_id: Uuid,
) -> CoreResult<Vec<FileEntry>> {
    let sql = format!(
        "SELECT {SELECT_FILE_COLS}
         FROM file_entries
         WHERE is_sidecar_of = ?1
         ORDER BY COALESCE(ext, '') ASC, original_filename ASC, item_id ASC"
    );
    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt.query_map(params![primary_item_id.to_string()], read_raw_file)?;
    rows.map(|r| map_raw_file(r?)).collect()
}

/// Batch-fetches deduplicated sorted sidecar extensions for a slice of primary file item IDs.
///
/// # Errors
/// Returns `CoreError::Sqlite` or `CoreError::InvalidInput` on malformed UUIDs.
pub fn list_sidecar_exts_for_items(
    conn: &Connection,
    primary_ids: &[Uuid],
) -> CoreResult<HashMap<Uuid, Vec<String>>> {
    let mut out: HashMap<Uuid, Vec<String>> = HashMap::new();
    if primary_ids.is_empty() {
        return Ok(out);
    }

    let placeholders = vec!["?"; primary_ids.len()].join(", ");
    let sql = format!(
        "SELECT is_sidecar_of, ext, original_filename
         FROM file_entries
         WHERE is_sidecar_of IN ({placeholders})
         ORDER BY COALESCE(ext, '') ASC, original_filename ASC"
    );
    let bind: Vec<Value> = primary_ids
        .iter()
        .map(|id| Value::Text(id.to_string()))
        .collect();

    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt.query_map(params_from_iter(bind), |row| {
        Ok((
            row.get::<_, String>(0)?,
            row.get::<_, Option<String>>(1)?,
            row.get::<_, String>(2)?,
        ))
    })?;
    for row in rows {
        let (parent_raw, ext_opt, orig_name) = row?;
        let parent_id = parse_uuid(&parent_raw)?;
        let ext = ext_opt
            .filter(|e| !e.trim().is_empty())
            .or_else(|| {
                std::path::Path::new(&orig_name)
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(str::to_ascii_lowercase)
            })
            .unwrap_or_else(|| "sidecar".to_owned());
        let entry = out.entry(parent_id).or_default();
        if !entry.contains(&ext) {
            entry.push(ext);
        }
    }
    Ok(out)
}

/// Lists all file entries belonging to a logical burst/archive `group_id`.
///
/// # Errors
/// Returns `CoreError::Sqlite` or `CoreError::InvalidInput` on malformed UUIDs.
pub fn list_by_group(conn: &Connection, group_id: Uuid) -> CoreResult<Vec<FileEntry>> {
    let sql = format!(
        "SELECT {SELECT_FILE_COLS}
         FROM file_entries
         WHERE group_id = ?1
         ORDER BY original_filename ASC, item_id ASC"
    );
    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt.query_map(params![group_id.to_string()], read_raw_file)?;
    rows.map(|r| map_raw_file(r?)).collect()
}

/// Finds a file entry by its exact `current_path`.
///
/// # Errors
/// Returns `CoreError::Sqlite` or `CoreError::InvalidInput` on malformed UUIDs.
pub fn find_by_current_path(conn: &Connection, path: &str) -> CoreResult<Option<FileEntry>> {
    let sql = format!("SELECT {SELECT_FILE_COLS} FROM file_entries WHERE current_path = ?1");
    let row = conn
        .query_row(&sql, params![path], read_raw_file)
        .optional()?;
    row.map(map_raw_file).transpose()
}

/// Finds the canonical (non-duplicate, non-missing, non-ignored) file entry matching `blake3`.
///
/// Prefers `archived` entries over earlier lifecycle states, then oldest `created_at`.
///
/// # Errors
/// Returns `CoreError::Sqlite` or `CoreError::InvalidInput` on malformed UUIDs.
pub fn find_canonical_by_blake3(
    conn: &Connection,
    blake3: &str,
    exclude_item_id: Option<Uuid>,
) -> CoreResult<Option<FileEntry>> {
    let exclude = exclude_item_id.map(|id| id.to_string());
    let row = conn
        .query_row(
            "SELECT
                f.item_id, f.group_id, f.is_sidecar_of, f.original_filename, f.suggested_filename,
                f.current_path, f.recent_symlink_path, f.mirror_md_path, f.mime_type, f.ext,
                f.size_bytes, f.blake3, f.phash, f.dev_id, f.inode, f.thumb_key,
                f.cooling_until, f.archived_at
             FROM file_entries f
             JOIN items i ON i.id = f.item_id
             WHERE f.blake3 = ?1
               AND (?2 IS NULL OR f.item_id != ?2)
               AND i.status NOT IN ('duplicate', 'missing', 'ignored')
             ORDER BY CASE WHEN i.status = 'archived' THEN 0 ELSE 1 END,
                      i.created_at ASC,
                      f.item_id ASC
             LIMIT 1",
            params![blake3, exclude],
            read_raw_file,
        )
        .optional()?;
    row.map(map_raw_file).transpose()
}

/// Updates `current_path`, `dev_id`, and `inode` for a moved/renamed file entry.
///
/// # Errors
/// Returns `CoreError::Conflict` if `new_path` collides with another entry,
/// `CoreError::NotFound` if `item_id` has no file entry, or `CoreError::Sqlite`.
pub fn update_location(
    conn: &Connection,
    item_id: Uuid,
    new_path: &str,
    dev_id: Option<i64>,
    inode: Option<i64>,
) -> CoreResult<()> {
    let id_str = item_id.to_string();
    let changed = conn
        .execute(
            "UPDATE file_entries
             SET current_path = ?2, dev_id = ?3, inode = ?4
             WHERE item_id = ?1",
            params![id_str, new_path, dev_id, inode],
        )
        .map_err(|err| map_sqlite_conflict(err, "update file_entry location"))?;
    if changed == 0 {
        return Err(crate::error::CoreError::NotFound(format!(
            "file_entry {id_str}"
        )));
    }
    Ok(())
}

/// Updates `recent_symlink_path` for a file entry without touching other metadata.
///
/// # Errors
/// Returns `CoreError::NotFound` if `item_id` has no file entry, or `CoreError::Sqlite`.
pub fn update_recent_symlink(
    conn: &Connection,
    item_id: Uuid,
    symlink_path: Option<&str>,
) -> CoreResult<()> {
    let id_str = item_id.to_string();
    let changed = conn.execute(
        "UPDATE file_entries SET recent_symlink_path = ?2 WHERE item_id = ?1",
        params![id_str, symlink_path],
    )?;
    if changed == 0 {
        return Err(crate::error::CoreError::NotFound(format!(
            "file_entry {id_str}"
        )));
    }
    Ok(())
}

/// Updates extracted thumbnail key and perceptual hash (`pHash`) without touching other fields.
///
/// # Errors
/// Returns `CoreError::NotFound` if `item_id` has no file entry, or `CoreError::Sqlite`.
pub fn update_extraction_metadata(
    conn: &Connection,
    item_id: Uuid,
    thumb_key: Option<&str>,
    phash: Option<&str>,
) -> CoreResult<()> {
    let id_str = item_id.to_string();
    let changed = conn.execute(
        "UPDATE file_entries
         SET thumb_key = COALESCE(?2, thumb_key),
             phash = COALESCE(?3, phash)
         WHERE item_id = ?1",
        params![id_str, thumb_key, phash],
    )?;
    if changed == 0 {
        return Err(crate::error::CoreError::NotFound(format!(
            "file_entry {id_str}"
        )));
    }
    Ok(())
}

struct RawFileEntry {
    item_id: String,
    group_id: Option<String>,
    is_sidecar_of: Option<String>,
    original_filename: String,
    suggested_filename: Option<String>,
    current_path: String,
    recent_symlink_path: Option<String>,
    mirror_md_path: Option<String>,
    mime_type: Option<String>,
    ext: Option<String>,
    size_bytes: i64,
    blake3: Option<String>,
    phash: Option<String>,
    dev_id: Option<i64>,
    inode: Option<i64>,
    thumb_key: Option<String>,
    cooling_until: Option<i64>,
    archived_at: Option<i64>,
}

fn read_raw_file(row: &Row<'_>) -> rusqlite::Result<RawFileEntry> {
    Ok(RawFileEntry {
        item_id: row.get(0)?,
        group_id: row.get(1)?,
        is_sidecar_of: row.get(2)?,
        original_filename: row.get(3)?,
        suggested_filename: row.get(4)?,
        current_path: row.get(5)?,
        recent_symlink_path: row.get(6)?,
        mirror_md_path: row.get(7)?,
        mime_type: row.get(8)?,
        ext: row.get(9)?,
        size_bytes: row.get(10)?,
        blake3: row.get(11)?,
        phash: row.get(12)?,
        dev_id: row.get(13)?,
        inode: row.get(14)?,
        thumb_key: row.get(15)?,
        cooling_until: row.get(16)?,
        archived_at: row.get(17)?,
    })
}

fn map_raw_file(raw: RawFileEntry) -> CoreResult<FileEntry> {
    Ok(FileEntry {
        item_id: parse_uuid(&raw.item_id)?,
        group_id: parse_opt_uuid(raw.group_id.as_deref())?,
        is_sidecar_of: parse_opt_uuid(raw.is_sidecar_of.as_deref())?,
        original_filename: raw.original_filename,
        suggested_filename: raw.suggested_filename,
        current_path: raw.current_path,
        recent_symlink_path: raw.recent_symlink_path,
        mirror_md_path: raw.mirror_md_path,
        mime_type: raw.mime_type,
        ext: raw.ext,
        size_bytes: raw.size_bytes,
        blake3: raw.blake3,
        phash: raw.phash,
        dev_id: raw.dev_id,
        inode: raw.inode,
        thumb_key: raw.thumb_key,
        cooling_until: raw.cooling_until,
        archived_at: raw.archived_at,
    })
}
