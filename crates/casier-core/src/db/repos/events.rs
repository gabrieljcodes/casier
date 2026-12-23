use casier_protocol::domain::{EventEntry, Item};
use rusqlite::{Connection, OptionalExtension, Row, params};
use uuid::Uuid;

use crate::db::repos::items::{map_raw_item, read_raw_item_offset};
use crate::db::{bool_to_i64, i64_to_bool, parse_uuid};
use crate::error::{CoreError, CoreResult};

const SELECT_EVENT_COLS: &str = "
    item_id, dtstart_utc, dtend_utc, timezone, all_day,
    location, rrule, ics_path, reminded_at";

/// Inserts or updates an `event_entries` record.
///
/// # Errors
/// Returns `CoreError::Sqlite` on database or foreign key errors.
pub fn upsert(conn: &Connection, entry: &EventEntry) -> CoreResult<()> {
    conn.execute(
        "INSERT INTO event_entries (
            item_id, dtstart_utc, dtend_utc, timezone, all_day,
            location, rrule, ics_path, reminded_at
        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
        ON CONFLICT(item_id) DO UPDATE SET
            dtstart_utc = excluded.dtstart_utc,
            dtend_utc = excluded.dtend_utc,
            timezone = excluded.timezone,
            all_day = excluded.all_day,
            location = excluded.location,
            rrule = excluded.rrule,
            ics_path = excluded.ics_path,
            reminded_at = excluded.reminded_at",
        params![
            entry.item_id.to_string(),
            entry.dtstart_utc,
            entry.dtend_utc,
            entry.timezone,
            bool_to_i64(entry.all_day),
            entry.location,
            entry.rrule,
            entry.ics_path,
            entry.reminded_at,
        ],
    )?;
    Ok(())
}

/// Fetches an event entry by `item_id`.
///
/// # Errors
/// Returns `CoreError::Sqlite` or `CoreError::InvalidInput` on malformed UUIDs.
pub fn get(conn: &Connection, item_id: Uuid) -> CoreResult<Option<EventEntry>> {
    let sql = format!("SELECT {SELECT_EVENT_COLS} FROM event_entries WHERE item_id = ?1");
    let row = conn
        .query_row(&sql, params![item_id.to_string()], read_raw_event)
        .optional()?;
    row.map(map_raw_event).transpose()
}

/// Lists unreminded events starting at or before `up_to_utc`, ordered chronologically.
///
/// # Errors
/// Returns `CoreError::Sqlite` or `CoreError::InvalidInput` on malformed UUIDs.
pub fn list_unreminded(conn: &Connection, up_to_utc: i64) -> CoreResult<Vec<EventEntry>> {
    let sql = format!(
        "SELECT {SELECT_EVENT_COLS}
         FROM event_entries
         WHERE reminded_at IS NULL AND dtstart_utc <= ?1
         ORDER BY dtstart_utc ASC, item_id ASC"
    );
    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt.query_map(params![up_to_utc], read_raw_event)?;
    rows.map(|r| map_raw_event(r?)).collect()
}

/// Lists up to `limit` due unreminded events joined with their parent [`Item`],
/// ordered chronologically by `dtstart_utc ASC`.
///
/// # Errors
/// Returns `CoreError::Sqlite` or decode errors on corrupted persisted values.
pub fn list_due_unreminded(
    conn: &Connection,
    now_secs: i64,
    limit: usize,
) -> CoreResult<Vec<(Item, EventEntry)>> {
    if limit == 0 {
        return Ok(Vec::new());
    }
    let limit_i64 = i64::try_from(limit).unwrap_or(i64::MAX);
    let mut stmt = conn.prepare(
        "SELECT
            e.item_id, e.dtstart_utc, e.dtend_utc, e.timezone, e.all_day,
            e.location, e.rrule, e.ics_path, e.reminded_at,
            i.id, i.kind, i.status, i.title, i.summary, i.body_text,
            i.origin_url, i.referrer_url, i.origin_domain, i.category_slug,
            i.ai_confidence, i.pinned, i.metadata_json, i.created_at, i.updated_at,
            i.mirror_md_path, i.transcript_source, i.transcript_lang
         FROM event_entries e
         JOIN items i ON i.id = e.item_id
         WHERE e.reminded_at IS NULL AND e.dtstart_utc <= ?1
         ORDER BY e.dtstart_utc ASC, e.item_id ASC
         LIMIT ?2",
    )?;
    let rows = stmt.query_map(params![now_secs, limit_i64], |row| {
        Ok((read_raw_event(row)?, read_raw_item_offset(row, 9)?))
    })?;
    let mut out = Vec::new();
    for row in rows {
        let (raw_event, raw_item) = row?;
        out.push((map_raw_item(raw_item)?, map_raw_event(raw_event)?));
    }
    Ok(out)
}

/// Marks an event as reminded at `reminded_at`.
///
/// # Errors
/// Returns `CoreError::NotFound` if the event does not exist, or `CoreError::Sqlite`.
pub fn mark_reminded(conn: &Connection, item_id: Uuid, reminded_at: i64) -> CoreResult<()> {
    let id_str = item_id.to_string();
    let changed = conn.execute(
        "UPDATE event_entries SET reminded_at = ?2 WHERE item_id = ?1",
        params![id_str, reminded_at],
    )?;
    if changed == 0 {
        return Err(CoreError::NotFound(format!("event {id_str}")));
    }
    Ok(())
}

struct RawEventEntry {
    item_id: String,
    dtstart_utc: i64,
    dtend_utc: Option<i64>,
    timezone: String,
    all_day: i64,
    location: Option<String>,
    rrule: Option<String>,
    ics_path: Option<String>,
    reminded_at: Option<i64>,
}

fn read_raw_event(row: &Row<'_>) -> rusqlite::Result<RawEventEntry> {
    Ok(RawEventEntry {
        item_id: row.get(0)?,
        dtstart_utc: row.get(1)?,
        dtend_utc: row.get(2)?,
        timezone: row.get(3)?,
        all_day: row.get(4)?,
        location: row.get(5)?,
        rrule: row.get(6)?,
        ics_path: row.get(7)?,
        reminded_at: row.get(8)?,
    })
}

fn map_raw_event(raw: RawEventEntry) -> CoreResult<EventEntry> {
    Ok(EventEntry {
        item_id: parse_uuid(&raw.item_id)?,
        dtstart_utc: raw.dtstart_utc,
        dtend_utc: raw.dtend_utc,
        timezone: raw.timezone,
        all_day: i64_to_bool(raw.all_day),
        location: raw.location,
        rrule: raw.rrule,
        ics_path: raw.ics_path,
        reminded_at: raw.reminded_at,
    })
}
