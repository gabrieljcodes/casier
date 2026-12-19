use casier_protocol::domain::{VectorRecord, VectorSpace};
use rusqlite::{Connection, Row, params};
use uuid::Uuid;

use crate::db::{parse_enum, parse_uuid};
use crate::error::{CoreError, CoreResult};

/// Inserts or updates a normalized IEEE 754 `f16` vector record.
///
/// Validates that `dims > 0` and `norm_f16.len() == dims * 2` bytes.
///
/// # Errors
/// Returns `CoreError::InvalidInput` on invalid dimensions/buffer length, or `CoreError::Sqlite`.
pub fn upsert(conn: &Connection, vec: &VectorRecord) -> CoreResult<()> {
    if vec.dims == 0 {
        return Err(CoreError::InvalidInput(
            "vector dims must be greater than zero".to_owned(),
        ));
    }
    let expected_bytes = usize::try_from(vec.dims)
        .ok()
        .and_then(|d| d.checked_mul(2))
        .ok_or_else(|| CoreError::InvalidInput("vector dims overflow".to_owned()))?;
    if vec.norm_f16.len() != expected_bytes {
        return Err(CoreError::InvalidInput(format!(
            "vector byte length {} does not match dims {} * 2 ({expected_bytes})",
            vec.norm_f16.len(),
            vec.dims
        )));
    }

    conn.execute(
        "INSERT INTO item_vectors (item_id, space, sub_index, dims, norm_f16, model_id)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6)
         ON CONFLICT(item_id, space, sub_index) DO UPDATE SET
             dims = excluded.dims,
             norm_f16 = excluded.norm_f16,
             model_id = excluded.model_id",
        params![
            vec.item_id.to_string(),
            vec.space.as_str(),
            i64::from(vec.sub_index),
            i64::from(vec.dims),
            vec.norm_f16,
            vec.model_id,
        ],
    )?;
    Ok(())
}

/// Fetches all sub-vectors (e.g. video keyframes `0..N`) for an item and space,
/// ordered by `sub_index ASC`.
///
/// # Errors
/// Returns `CoreError::Sqlite` or decode errors on corrupted persisted values.
pub fn get_by_item_space(
    conn: &Connection,
    item_id: Uuid,
    space: VectorSpace,
) -> CoreResult<Vec<VectorRecord>> {
    let mut stmt = conn.prepare(
        "SELECT item_id, space, sub_index, dims, norm_f16, model_id
         FROM item_vectors
         WHERE item_id = ?1 AND space = ?2
         ORDER BY sub_index ASC",
    )?;
    let rows = stmt.query_map(params![item_id.to_string(), space.as_str()], read_raw_vec)?;
    rows.map(|r| map_raw_vec(r?)).collect()
}

/// Loads all vectors in `space` for hydrating the future `simsimd` contiguous `f16` arena.
///
/// Ordered deterministically by `(item_id ASC, sub_index ASC)`.
///
/// # Errors
/// Returns `CoreError::Sqlite` or decode errors on corrupted persisted values.
pub fn load_all_for_space(conn: &Connection, space: VectorSpace) -> CoreResult<Vec<VectorRecord>> {
    let mut stmt = conn.prepare(
        "SELECT item_id, space, sub_index, dims, norm_f16, model_id
         FROM item_vectors
         WHERE space = ?1
         ORDER BY item_id ASC, sub_index ASC",
    )?;
    let rows = stmt.query_map(params![space.as_str()], read_raw_vec)?;
    rows.map(|r| map_raw_vec(r?)).collect()
}

/// Deletes all vectors (across every space and `sub_index`) for `item_id`.
///
/// # Errors
/// Returns `CoreError::Sqlite` on database failure.
pub fn delete_by_item(conn: &Connection, item_id: Uuid) -> CoreResult<usize> {
    let changed = conn.execute(
        "DELETE FROM item_vectors WHERE item_id = ?1",
        params![item_id.to_string()],
    )?;
    Ok(changed)
}

/// Deletes all vectors for `item_id` within a specific `space`.
///
/// # Errors
/// Returns `CoreError::Sqlite` on database failure.
pub fn delete_by_item_space(
    conn: &Connection,
    item_id: Uuid,
    space: VectorSpace,
) -> CoreResult<usize> {
    let changed = conn.execute(
        "DELETE FROM item_vectors WHERE item_id = ?1 AND space = ?2",
        params![item_id.to_string(), space.as_str()],
    )?;
    Ok(changed)
}

struct RawVector {
    item_id: String,
    space: String,
    sub_index: i64,
    dims: i64,
    norm_f16: Vec<u8>,
    model_id: String,
}

fn read_raw_vec(row: &Row<'_>) -> rusqlite::Result<RawVector> {
    Ok(RawVector {
        item_id: row.get(0)?,
        space: row.get(1)?,
        sub_index: row.get(2)?,
        dims: row.get(3)?,
        norm_f16: row.get(4)?,
        model_id: row.get(5)?,
    })
}

fn map_raw_vec(raw: RawVector) -> CoreResult<VectorRecord> {
    let sub_index = u32::try_from(raw.sub_index).map_err(|_| {
        CoreError::InvalidInput(format!("invalid item_vectors.sub_index {}", raw.sub_index))
    })?;
    let dims = u32::try_from(raw.dims)
        .map_err(|_| CoreError::InvalidInput(format!("invalid item_vectors.dims {}", raw.dims)))?;
    Ok(VectorRecord {
        item_id: parse_uuid(&raw.item_id)?,
        space: parse_enum::<VectorSpace>(&raw.space, "item_vectors.space")?,
        sub_index,
        dims,
        norm_f16: raw.norm_f16,
        model_id: raw.model_id,
    })
}
