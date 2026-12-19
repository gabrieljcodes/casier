use casier_protocol::domain::{ItemRelation, RelationKind};
use rusqlite::{Connection, Row, params};
use uuid::Uuid;

use crate::db::repos::f64_to_f32;
use crate::db::{parse_enum, parse_uuid};
use crate::error::CoreResult;

/// Inserts or updates a directed relation edge `(src_item_id, dst_item_id)`.
///
/// # Errors
/// Returns `CoreError::Sqlite` on database or foreign key errors.
pub fn upsert(conn: &Connection, rel: &ItemRelation) -> CoreResult<()> {
    conn.execute(
        "INSERT INTO item_relations (src_item_id, dst_item_id, score, relation)
         VALUES (?1, ?2, ?3, ?4)
         ON CONFLICT(src_item_id, dst_item_id) DO UPDATE SET
             score = excluded.score,
             relation = excluded.relation",
        params![
            rel.src_item_id.to_string(),
            rel.dst_item_id.to_string(),
            f64::from(rel.score),
            rel.relation.as_str(),
        ],
    )?;
    Ok(())
}

/// Lists all outgoing relations from `src_item_id`, ordered by `score DESC`.
///
/// # Errors
/// Returns `CoreError::Sqlite` or decode errors on malformed persisted values.
pub fn list_for_item(conn: &Connection, src_item_id: Uuid) -> CoreResult<Vec<ItemRelation>> {
    let mut stmt = conn.prepare(
        "SELECT src_item_id, dst_item_id, score, relation
         FROM item_relations
         WHERE src_item_id = ?1
         ORDER BY score DESC, dst_item_id ASC",
    )?;
    let rows = stmt.query_map(params![src_item_id.to_string()], read_raw_relation)?;
    rows.map(|r| map_raw_relation(&r?)).collect()
}

/// Deletes the directed relation edge `(src_item_id, dst_item_id)`.
///
/// Returns `true` if a row was removed.
///
/// # Errors
/// Returns `CoreError::Sqlite` on database failure.
pub fn delete(conn: &Connection, src_item_id: Uuid, dst_item_id: Uuid) -> CoreResult<bool> {
    let changed = conn.execute(
        "DELETE FROM item_relations WHERE src_item_id = ?1 AND dst_item_id = ?2",
        params![src_item_id.to_string(), dst_item_id.to_string()],
    )?;
    Ok(changed > 0)
}

struct RawRelation {
    src_item_id: String,
    dst_item_id: String,
    score: f64,
    relation: String,
}

fn read_raw_relation(row: &Row<'_>) -> rusqlite::Result<RawRelation> {
    Ok(RawRelation {
        src_item_id: row.get(0)?,
        dst_item_id: row.get(1)?,
        score: row.get(2)?,
        relation: row.get(3)?,
    })
}

fn map_raw_relation(raw: &RawRelation) -> CoreResult<ItemRelation> {
    Ok(ItemRelation {
        src_item_id: parse_uuid(&raw.src_item_id)?,
        dst_item_id: parse_uuid(&raw.dst_item_id)?,
        score: f64_to_f32(raw.score),
        relation: parse_enum::<RelationKind>(&raw.relation, "item_relations.relation")?,
    })
}
