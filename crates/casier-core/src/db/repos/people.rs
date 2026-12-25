//! SQLite repository for local CPU face detection (`faces`) and people clustering (`people`).

use std::collections::HashSet;

use casier_protocol::api::{
    FaceSummary, ListPeopleResponse, MergePeopleResponse, PatchPersonRequest, PersonSummary,
};
use casier_protocol::domain::TagSource;
use rusqlite::{Connection, OptionalExtension, params};
use simsimd::SpatialSimilarity;
use uuid::Uuid;

use crate::ai::traits::l2_normalize;
use crate::db::repos::{f64_to_f32, tags};
use crate::db::{bool_to_i64, i64_to_bool, parse_uuid};
use crate::error::{CoreError, CoreResult};

/// Expected dimensionality of `ArcFace` embeddings (`w600k_mbf` / `w600k_r50`).
pub const FACE_EMBEDDING_DIMS: usize = 512;

/// Stored person cluster row including its L2-normalized centroid vector.
#[derive(Debug, Clone)]
pub struct PersonRecord {
    /// Person cluster `UUIDv7`.
    pub id: Uuid,
    /// Human-assigned display name (`None` while unnamed).
    pub name: Option<String>,
    /// Canonical tag slug applied when named (`<tag_prefix><slug>`).
    pub tag_slug: Option<String>,
    /// L2-normalized mean embedding across all faces in this cluster.
    pub centroid: Option<Vec<f32>>,
    /// Representative face `UUIDv7` used as avatar crop.
    pub cover_face_id: Option<Uuid>,
    /// Total faces assigned to this person.
    pub face_count: u64,
    /// Whether this cluster is ignored/hidden.
    pub ignored: bool,
    /// Unix epoch timestamp (seconds) when created.
    pub created_at: i64,
    /// Unix epoch timestamp (seconds) when last updated.
    pub updated_at: i64,
}

impl PersonRecord {
    /// Converts this database row into its public [`PersonSummary`] DTO.
    #[must_use]
    pub fn summary(&self) -> PersonSummary {
        PersonSummary {
            id: self.id,
            name: self.name.clone(),
            tag_slug: self.tag_slug.clone(),
            cover_face_id: self.cover_face_id,
            face_count: self.face_count,
            ignored: self.ignored,
            created_at: self.created_at,
            updated_at: self.updated_at,
        }
    }
}

/// Input payload for inserting and incrementally clustering a single detected face.
#[derive(Debug, Clone)]
pub struct NewFaceInput {
    /// Face record `UUIDv7`.
    pub id: Uuid,
    /// Owning item `UUIDv7`.
    pub item_id: Uuid,
    /// Bounding box origin X.
    pub bbox_x: f32,
    /// Bounding box origin Y.
    pub bbox_y: f32,
    /// Bounding box width.
    pub bbox_w: f32,
    /// Bounding box height.
    pub bbox_h: f32,
    /// Detector confidence score.
    pub det_score: f32,
    /// 512-d `ArcFace` embedding (will be L2-normalized before storage).
    pub embedding: Vec<f32>,
    /// Safe crop filename under `<cache_dir>/faces/` (e.g. `"<face_id>.webp"`).
    pub crop_key: String,
    /// Optional video keyframe index (`0..=2`).
    pub source_frame: Option<u32>,
}

/// Encodes a slice of `f32` values into little-endian bytes for SQLite `BLOB` storage.
#[must_use]
pub fn encode_f32_blob(values: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len().saturating_mul(4));
    for &v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

/// Decodes little-endian `f32` bytes read from SQLite `BLOB` storage.
///
/// # Errors
/// Returns [`CoreError::InvalidInput`] if the byte length is not a multiple of 4.
pub fn decode_f32_blob(bytes: &[u8]) -> CoreResult<Vec<f32>> {
    if !bytes.len().is_multiple_of(4) {
        return Err(CoreError::InvalidInput(format!(
            "corrupted f32 embedding blob length: {}",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for &chunk in bytes.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(chunk));
    }
    Ok(out)
}

/// Computes cosine similarity between two L2-normalized embeddings using `simsimd`
/// (with a scalar fallback if dimensions differ or SIMD returns `None`).
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn cosine_similarity_normalized(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    if let Some(dot) = SpatialSimilarity::dot(a, b) {
        return (dot as f32).clamp(-1.0, 1.0);
    }
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    dot.clamp(-1.0, 1.0)
}

/// Builds the canonical person tag slug combining optional `tag_prefix` and `name`.
///
/// # Errors
/// Returns [`CoreError::InvalidInput`] if the combined slug normalizes to empty.
pub fn normalize_person_tag_slug(tag_prefix: &str, name: &str) -> CoreResult<String> {
    let trimmed_prefix = tag_prefix.trim();
    let combined = if trimmed_prefix.is_empty() {
        name.to_owned()
    } else {
        format!("{trimmed_prefix}{name}")
    };
    tags::normalize_slug(&combined)
}

/// Fetches a single person cluster by UUID.
pub fn get_person(conn: &Connection, person_id: Uuid) -> CoreResult<Option<PersonRecord>> {
    let raw = conn
        .query_row(
            "SELECT id, name, tag_slug, centroid_blob, cover_face_id, face_count, ignored, created_at, updated_at
             FROM people
             WHERE id = ?1",
            params![person_id.to_string()],
            read_raw_person,
        )
        .optional()?;
    raw.map(map_raw_person).transpose()
}

/// Lists non-ignored people that currently have a centroid vector for incremental clustering.
pub fn list_active_centroids(conn: &Connection) -> CoreResult<Vec<PersonRecord>> {
    let mut stmt = conn.prepare(
        "SELECT id, name, tag_slug, centroid_blob, cover_face_id, face_count, ignored, created_at, updated_at
         FROM people
         WHERE ignored = 0 AND centroid_blob IS NOT NULL",
    )?;
    let rows = stmt.query_map([], read_raw_person)?;
    let mut out = Vec::new();
    for row in rows {
        out.push(map_raw_person(row?)?);
    }
    Ok(out)
}

/// Lists people clusters with aggregated counts for `GET /v1/people`.
pub fn list_people(
    conn: &Connection,
    include_unnamed: bool,
    include_ignored: bool,
    min_faces: u64,
    limit: usize,
) -> CoreResult<ListPeopleResponse> {
    let min_faces_i64 = i64::try_from(min_faces).unwrap_or(i64::MAX);
    let named_count: usize = conn
        .query_row(
            "SELECT COUNT(*) FROM people WHERE ignored = 0 AND name IS NOT NULL AND face_count > 0",
            [],
            |r| r.get::<_, i64>(0),
        )
        .map(|n| usize::try_from(n.max(0)).unwrap_or(0))?;
    let unnamed_count: usize = conn
        .query_row(
            "SELECT COUNT(*) FROM people WHERE ignored = 0 AND name IS NULL AND face_count >= ?1",
            params![min_faces_i64],
            |r| r.get::<_, i64>(0),
        )
        .map(|n| usize::try_from(n.max(0)).unwrap_or(0))?;
    let ignored_count: usize = conn
        .query_row(
            "SELECT COUNT(*) FROM people WHERE ignored = 1 AND face_count > 0",
            [],
            |r| r.get::<_, i64>(0),
        )
        .map(|n| usize::try_from(n.max(0)).unwrap_or(0))?;

    let mut sql = String::from(
        "SELECT id, name, tag_slug, centroid_blob, cover_face_id, face_count, ignored, created_at, updated_at
         FROM people
         WHERE face_count > 0 AND (",
    );
    let mut clauses: Vec<String> = vec!["(ignored = 0 AND name IS NOT NULL)".to_owned()];
    if include_unnamed {
        clauses.push("(ignored = 0 AND name IS NULL AND face_count >= ?1)".to_owned());
    }
    if include_ignored {
        clauses.push("(ignored = 1)".to_owned());
    }
    sql.push_str(&clauses.join(" OR "));
    sql.push_str(
        ")
         ORDER BY ignored ASC,
                  CASE WHEN name IS NOT NULL THEN 0 ELSE 1 END ASC,
                  face_count DESC,
                  LOWER(COALESCE(name, '')) ASC,
                  created_at DESC
         LIMIT ?2",
    );

    let limit_i64 = i64::try_from(limit.clamp(1, 500)).unwrap_or(200);
    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt.query_map(params![min_faces_i64, limit_i64], read_raw_person)?;
    let mut people = Vec::new();
    for row in rows {
        people.push(map_raw_person(row?)?.summary());
    }

    Ok(ListPeopleResponse {
        people,
        named_count,
        unnamed_count,
        ignored_count,
    })
}

/// Lists all detected faces attached to `item_id`, enriched with their assigned person metadata.
pub fn list_faces_for_item(conn: &Connection, item_id: Uuid) -> CoreResult<Vec<FaceSummary>> {
    let mut stmt = conn.prepare(
        "SELECT
            f.id, f.item_id, f.person_id, p.name, p.tag_slug,
            f.bbox_x, f.bbox_y, f.bbox_w, f.bbox_h, f.det_score,
            f.crop_key, f.source_frame
         FROM faces f
         LEFT JOIN people p ON p.id = f.person_id
         WHERE f.item_id = ?1
         ORDER BY COALESCE(f.source_frame, -1) ASC, f.det_score DESC, f.id ASC",
    )?;
    let rows = stmt.query_map(params![item_id.to_string()], |row| {
        Ok((
            row.get::<_, String>(0)?,
            row.get::<_, String>(1)?,
            row.get::<_, Option<String>>(2)?,
            row.get::<_, Option<String>>(3)?,
            row.get::<_, Option<String>>(4)?,
            row.get::<_, f64>(5)?,
            row.get::<_, f64>(6)?,
            row.get::<_, f64>(7)?,
            row.get::<_, f64>(8)?,
            row.get::<_, f64>(9)?,
            row.get::<_, String>(10)?,
            row.get::<_, Option<i64>>(11)?,
        ))
    })?;

    let mut out = Vec::new();
    for row in rows {
        let (
            id_s,
            item_s,
            person_s,
            person_name,
            person_tag_slug,
            bbox_x,
            bbox_y,
            bbox_w,
            bbox_h,
            det_score,
            crop_key,
            source_frame,
        ) = row?;
        out.push(FaceSummary {
            id: parse_uuid(&id_s)?,
            item_id: parse_uuid(&item_s)?,
            person_id: person_s.as_deref().map(parse_uuid).transpose()?,
            person_name,
            person_tag_slug,
            bbox_x: f64_to_f32(bbox_x),
            bbox_y: f64_to_f32(bbox_y),
            bbox_w: f64_to_f32(bbox_w),
            bbox_h: f64_to_f32(bbox_h),
            det_score: f64_to_f32(det_score),
            crop_key,
            source_frame: source_frame.and_then(|v| u32::try_from(v).ok()),
        });
    }
    Ok(out)
}

/// Returns the stored safe `crop_key` for `face_id`, if it exists.
pub fn get_face_crop_key(conn: &Connection, face_id: Uuid) -> CoreResult<Option<String>> {
    conn.query_row(
        "SELECT crop_key FROM faces WHERE id = ?1",
        params![face_id.to_string()],
        |r| r.get(0),
    )
    .optional()
    .map_err(CoreError::from)
}

/// Returns `true` if `item_id` already has at least one row in `faces`.
pub fn has_faces_for_item(conn: &Connection, item_id: Uuid) -> CoreResult<bool> {
    let found: Option<i64> = conn
        .query_row(
            "SELECT 1 FROM faces WHERE item_id = ?1 LIMIT 1",
            params![item_id.to_string()],
            |r| r.get(0),
        )
        .optional()?;
    Ok(found.is_some())
}

/// Removes any existing faces for `item_id` (and recalculates affected people counts/centroids).
/// Returns the removed `crop_key`s so callers can clean stale crop files on disk.
pub fn clear_faces_for_item(
    conn: &Connection,
    item_id: Uuid,
    now_secs: i64,
) -> CoreResult<Vec<String>> {
    let item_str = item_id.to_string();
    let mut stmt = conn.prepare("SELECT person_id, crop_key FROM faces WHERE item_id = ?1")?;
    let rows = stmt.query_map(params![item_str], |r| {
        Ok((r.get::<_, Option<String>>(0)?, r.get::<_, String>(1)?))
    })?;
    let mut affected_people = HashSet::new();
    let mut crop_keys = Vec::new();
    for row in rows {
        let (person_s, crop_key) = row?;
        crop_keys.push(crop_key);
        if let Some(ps) = person_s
            && let Ok(pid) = parse_uuid(&ps)
        {
            affected_people.insert(pid);
        }
    }
    drop(stmt);

    if crop_keys.is_empty() {
        return Ok(crop_keys);
    }

    conn.execute("DELETE FROM faces WHERE item_id = ?1", params![item_str])?;
    let _ = tags::detach_by_source(conn, item_id, TagSource::Face)?;

    for pid in affected_people {
        recompute_person_stats(conn, pid, now_secs)?;
    }

    Ok(crop_keys)
}

/// Inserts a detected face, incrementally matches it against existing non-ignored people
/// centroids via `simsimd` cosine similarity, creates a new unnamed cluster when no match
/// meets `similarity_threshold`, and attaches `TagSource::Face` when the matched person is named.
pub fn insert_face_and_cluster(
    conn: &Connection,
    input: &NewFaceInput,
    similarity_threshold: f32,
    now_secs: i64,
) -> CoreResult<FaceSummary> {
    if input.embedding.is_empty() {
        return Err(CoreError::InvalidInput(
            "face embedding cannot be empty".to_owned(),
        ));
    }
    let mut emb = input.embedding.clone();
    l2_normalize(&mut emb);
    let emb_blob = encode_f32_blob(&emb);

    // Match against all non-ignored people centroids.
    let candidates = list_active_centroids(conn)?;
    let mut best_match: Option<(PersonRecord, f32)> = None;
    for person in candidates {
        let Some(ref centroid) = person.centroid else {
            continue;
        };
        let sim = cosine_similarity_normalized(&emb, centroid);
        if sim >= similarity_threshold && best_match.as_ref().is_none_or(|(_, s)| sim > *s) {
            best_match = Some((person, sim));
        }
    }

    let (person_id, person_name, person_tag_slug) = if let Some((matched, _)) = best_match {
        conn.execute(
            "INSERT INTO faces (
                id, item_id, person_id, bbox_x, bbox_y, bbox_w, bbox_h,
                det_score, embedding_blob, crop_key, source_frame, created_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
            params![
                input.id.to_string(),
                input.item_id.to_string(),
                matched.id.to_string(),
                f64::from(input.bbox_x),
                f64::from(input.bbox_y),
                f64::from(input.bbox_w),
                f64::from(input.bbox_h),
                f64::from(input.det_score),
                emb_blob,
                input.crop_key,
                input.source_frame.map(i64::from),
                now_secs,
            ],
        )?;
        recompute_person_stats(conn, matched.id, now_secs)?;
        if let Some(ref slug) = matched.tag_slug
            && matched.name.is_some()
            && !matched.ignored
        {
            let _ = tags::attach(conn, input.item_id, slug, TagSource::Face)?;
        }
        (matched.id, matched.name, matched.tag_slug)
    } else {
        let new_person_id = Uuid::now_v7();
        conn.execute(
            "INSERT INTO people (
                id, name, tag_slug, centroid_blob, cover_face_id, face_count, ignored, created_at, updated_at
             ) VALUES (?1, NULL, NULL, ?2, ?3, 1, 0, ?4, ?4)",
            params![
                new_person_id.to_string(),
                emb_blob,
                input.id.to_string(),
                now_secs,
            ],
        )?;
        conn.execute(
            "INSERT INTO faces (
                id, item_id, person_id, bbox_x, bbox_y, bbox_w, bbox_h,
                det_score, embedding_blob, crop_key, source_frame, created_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
            params![
                input.id.to_string(),
                input.item_id.to_string(),
                new_person_id.to_string(),
                f64::from(input.bbox_x),
                f64::from(input.bbox_y),
                f64::from(input.bbox_w),
                f64::from(input.bbox_h),
                f64::from(input.det_score),
                emb_blob,
                input.crop_key,
                input.source_frame.map(i64::from),
                now_secs,
            ],
        )?;
        (new_person_id, None, None)
    };

    Ok(FaceSummary {
        id: input.id,
        item_id: input.item_id,
        person_id: Some(person_id),
        person_name,
        person_tag_slug,
        bbox_x: input.bbox_x,
        bbox_y: input.bbox_y,
        bbox_w: input.bbox_w,
        bbox_h: input.bbox_h,
        det_score: input.det_score,
        crop_key: input.crop_key.clone(),
        source_frame: input.source_frame,
    })
}

/// Updates a person's `name` and/or `ignored` flag, propagating or stripping `TagSource::Face`
/// tags and refreshing `items_fts` across all items containing this person.
pub fn patch_person(
    conn: &Connection,
    person_id: Uuid,
    req: &PatchPersonRequest,
    tag_prefix: &str,
    now_secs: i64,
) -> CoreResult<PersonSummary> {
    let existing = get_person(conn, person_id)?
        .ok_or_else(|| CoreError::NotFound(format!("person {person_id}")))?;
    let item_ids = list_item_ids_for_person(conn, person_id)?;

    let mut new_name = existing.name.clone();
    let mut new_tag_slug = existing.tag_slug.clone();
    let mut new_ignored = existing.ignored;

    if let Some(ref raw_name) = req.name {
        let trimmed = raw_name.trim();
        if trimmed.is_empty() {
            new_name = None;
            new_tag_slug = None;
        } else {
            let slug = normalize_person_tag_slug(tag_prefix, trimmed)?;
            new_name = Some(trimmed.to_owned());
            new_tag_slug = Some(slug);
            // Naming a previously ignored cluster un-ignores it unless explicitly overridden.
            if req.ignored.is_none() {
                new_ignored = false;
            }
        }
    }

    if let Some(ignored) = req.ignored {
        new_ignored = ignored;
    }

    conn.execute(
        "UPDATE people
         SET name = ?2, tag_slug = ?3, ignored = ?4, updated_at = ?5
         WHERE id = ?1",
        params![
            person_id.to_string(),
            new_name,
            new_tag_slug,
            bool_to_i64(new_ignored),
            now_secs,
        ],
    )?;

    // Detach old face tag if it changed, was cleared, or the person is now ignored.
    if let Some(ref old_slug) = existing.tag_slug {
        let should_strip_old = new_ignored || new_tag_slug.as_deref() != Some(old_slug.as_str());
        if should_strip_old {
            for &item_id in &item_ids {
                if !item_has_other_person_with_slug(conn, item_id, person_id, old_slug)? {
                    let _ = tags::detach_by_slug_and_source(
                        conn,
                        item_id,
                        old_slug,
                        TagSource::Face,
                    )?;
                }
            }
        }
    }

    // Attach new face tag if named and not ignored.
    if !new_ignored
        && let Some(ref slug) = new_tag_slug
    {
        for &item_id in &item_ids {
            let _ = tags::attach(conn, item_id, slug, TagSource::Face)?;
        }
    }

    let updated = get_person(conn, person_id)?
        .ok_or_else(|| CoreError::NotFound(format!("person {person_id} disappeared")))?;
    Ok(updated.summary())
}

/// Merges `source_id` into `target_id`: reassigns all faces, recomputes `target_id`'s
/// L2-normalized centroid and cover face, consolidates `TagSource::Face` tags, and deletes `source_id`.
pub fn merge_people(
    conn: &Connection,
    source_id: Uuid,
    target_id: Uuid,
    now_secs: i64,
) -> CoreResult<MergePeopleResponse> {
    if source_id == target_id {
        return Err(CoreError::InvalidInput(
            "cannot merge a person cluster into itself".to_owned(),
        ));
    }
    let source = get_person(conn, source_id)?
        .ok_or_else(|| CoreError::NotFound(format!("source person {source_id}")))?;
    let mut target = get_person(conn, target_id)?
        .ok_or_else(|| CoreError::NotFound(format!("target person {target_id}")))?;

    let source_items = list_item_ids_for_person(conn, source_id)?;
    let moved_faces = conn.execute(
        "UPDATE faces SET person_id = ?1 WHERE person_id = ?2",
        params![target_id.to_string(), source_id.to_string()],
    )?;

    // If target was unnamed and source was named, inherit source's name/tag_slug.
    if target.name.is_none() && source.name.is_some() {
        target.name.clone_from(&source.name);
        target.tag_slug.clone_from(&source.tag_slug);
        conn.execute(
            "UPDATE people SET name = ?2, tag_slug = ?3, updated_at = ?4 WHERE id = ?1",
            params![
                target_id.to_string(),
                target.name,
                target.tag_slug,
                now_secs,
            ],
        )?;
    }

    conn.execute(
        "DELETE FROM people WHERE id = ?1",
        params![source_id.to_string()],
    )?;

    recompute_person_stats(conn, target_id, now_secs)?;

    let mut updated_items_set = HashSet::new();
    // Strip source's old face tag if it differs from surviving target's tag.
    if let Some(ref old_slug) = source.tag_slug
        && (target.ignored || target.tag_slug.as_deref() != Some(old_slug.as_str()))
    {
        for &item_id in &source_items {
            if !item_has_other_person_with_slug(conn, item_id, source_id, old_slug)?
                && tags::detach_by_slug_and_source(conn, item_id, old_slug, TagSource::Face)?
            {
                updated_items_set.insert(item_id);
            }
        }
    }

    // Apply surviving target's face tag across all items now belonging to target.
    if !target.ignored
        && let Some(ref target_slug) = target.tag_slug
    {
        let target_items = list_item_ids_for_person(conn, target_id)?;
        for item_id in target_items {
            let _ = tags::attach(conn, item_id, target_slug, TagSource::Face)?;
            updated_items_set.insert(item_id);
        }
    }

    let final_target = get_person(conn, target_id)?
        .ok_or_else(|| CoreError::NotFound(format!("target person {target_id} disappeared")))?;
    Ok(MergePeopleResponse {
        person: final_target.summary(),
        moved_faces,
        updated_items: updated_items_set.len(),
    })
}

/// Recomputes `face_count`, `cover_face_id` (highest `det_score` face), and L2-normalized
/// mean `centroid_blob` for `person_id`. Deletes the row if it is unnamed and has 0 faces left.
pub fn recompute_person_stats(
    conn: &Connection,
    person_id: Uuid,
    now_secs: i64,
) -> CoreResult<()> {
    let person_str = person_id.to_string();
    let mut stmt = conn.prepare(
        "SELECT id, embedding_blob
         FROM faces
         WHERE person_id = ?1
         ORDER BY det_score DESC, created_at ASC",
    )?;
    let rows = stmt.query_map(params![person_str], |r| {
        Ok((r.get::<_, String>(0)?, r.get::<_, Vec<u8>>(1)?))
    })?;

    let mut count = 0_u64;
    let mut cover_face_id: Option<String> = None;
    let mut sum: Vec<f32> = Vec::new();
    for row in rows {
        let (face_id, blob) = row?;
        if cover_face_id.is_none() {
            cover_face_id = Some(face_id);
        }
        let emb = decode_f32_blob(&blob)?;
        if sum.is_empty() {
            sum = emb;
        } else if sum.len() == emb.len() {
            for (acc, v) in sum.iter_mut().zip(emb.iter()) {
                *acc += *v;
            }
        }
        count = count.saturating_add(1);
    }
    drop(stmt);

    if count == 0 {
        let is_named: bool = conn
            .query_row(
                "SELECT name IS NOT NULL FROM people WHERE id = ?1",
                params![person_str],
                |r| r.get::<_, i64>(0),
            )
            .optional()?
            .is_some_and(|v| v != 0);
        if !is_named {
            conn.execute("DELETE FROM people WHERE id = ?1", params![person_str])?;
            return Ok(());
        }
        conn.execute(
            "UPDATE people
             SET face_count = 0, cover_face_id = NULL, centroid_blob = NULL, updated_at = ?2
             WHERE id = ?1",
            params![person_str, now_secs],
        )?;
        return Ok(());
    }

    l2_normalize(&mut sum);
    let centroid_blob = encode_f32_blob(&sum);
    conn.execute(
        "UPDATE people
         SET face_count = ?2, cover_face_id = ?3, centroid_blob = ?4, updated_at = ?5
         WHERE id = ?1",
        params![
            person_str,
            i64::try_from(count).unwrap_or(i64::MAX),
            cover_face_id,
            centroid_blob,
            now_secs,
        ],
    )?;
    Ok(())
}

fn list_item_ids_for_person(conn: &Connection, person_id: Uuid) -> CoreResult<Vec<Uuid>> {
    let mut stmt = conn.prepare("SELECT DISTINCT item_id FROM faces WHERE person_id = ?1")?;
    let rows = stmt.query_map(params![person_id.to_string()], |r| r.get::<_, String>(0))?;
    let mut out = Vec::new();
    for row in rows {
        out.push(parse_uuid(&row?)?);
    }
    Ok(out)
}

fn item_has_other_person_with_slug(
    conn: &Connection,
    item_id: Uuid,
    excluded_person_id: Uuid,
    slug: &str,
) -> CoreResult<bool> {
    let found: Option<i64> = conn
        .query_row(
            "SELECT 1
             FROM faces f
             JOIN people p ON p.id = f.person_id
             WHERE f.item_id = ?1
               AND p.id != ?2
               AND p.ignored = 0
               AND p.tag_slug = ?3
             LIMIT 1",
            params![item_id.to_string(), excluded_person_id.to_string(), slug],
            |r| r.get(0),
        )
        .optional()?;
    Ok(found.is_some())
}

type RawPersonRow = (
    String,
    Option<String>,
    Option<String>,
    Option<Vec<u8>>,
    Option<String>,
    i64,
    i64,
    i64,
    i64,
);

fn read_raw_person(row: &rusqlite::Row<'_>) -> rusqlite::Result<RawPersonRow> {
    Ok((
        row.get(0)?,
        row.get(1)?,
        row.get(2)?,
        row.get(3)?,
        row.get(4)?,
        row.get(5)?,
        row.get(6)?,
        row.get(7)?,
        row.get(8)?,
    ))
}

fn map_raw_person(raw: RawPersonRow) -> CoreResult<PersonRecord> {
    let (
        id_s,
        name,
        tag_slug,
        centroid_blob,
        cover_s,
        face_count,
        ignored,
        created_at,
        updated_at,
    ) = raw;
    Ok(PersonRecord {
        id: parse_uuid(&id_s)?,
        name,
        tag_slug,
        centroid: centroid_blob.as_deref().map(decode_f32_blob).transpose()?,
        cover_face_id: cover_s.as_deref().map(parse_uuid).transpose()?,
        face_count: u64::try_from(face_count.max(0)).unwrap_or(0),
        ignored: i64_to_bool(ignored),
        created_at,
        updated_at,
    })
}
