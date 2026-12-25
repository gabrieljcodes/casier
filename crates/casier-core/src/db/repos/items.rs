use casier_protocol::api::ItemSort;
use casier_protocol::domain::{Item, ItemKind, ItemStatus, TranscriptSource};
use rusqlite::types::Value;
use rusqlite::{Connection, OptionalExtension, Row, params, params_from_iter};
use uuid::Uuid;

use crate::db::fts::{delete_item_fts, sync_item_fts};
use crate::db::repos::{map_sqlite_conflict, opt_f64_to_f32};
use crate::db::{bool_to_i64, i64_to_bool, parse_enum, parse_uuid};
use crate::error::{CoreError, CoreResult};

/// Pagination cursor for [`list`]: keyset `(created_at DESC, id DESC)` for [`ItemSort::Recent`]
/// or offset-based pagination for secondary explorer sort orders.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ItemCursor {
    /// Keyset cursor for `Recent` ordering.
    Keyset {
        /// Timestamp (`created_at`) of the last item returned on the previous page.
        created_at: i64,
        /// UUID of the last item returned on the previous page.
        id: Uuid,
    },
    /// Offset cursor for non-default sort orders (`name_asc`, `size_desc`, `type_asc`).
    Offset(usize),
}

/// Filter options for listing items with stable pagination.
#[derive(Debug, Clone, Default)]
pub struct ItemListFilter {
    /// Restrict results to a specific item kind.
    pub kind: Option<ItemKind>,
    /// Restrict results to any of these item kinds.
    pub kinds: Option<Vec<ItemKind>>,
    /// Restrict results to a specific item status.
    pub status: Option<ItemStatus>,
    /// Restrict results to any of these item statuses.
    pub statuses: Option<Vec<ItemStatus>>,
    /// Exclude items having any of these statuses.
    pub exclude_statuses: Option<Vec<ItemStatus>>,
    /// Restrict results to a specific category slug.
    pub category_slug: Option<String>,
    /// Restrict results to items carrying this tag slug.
    pub tag: Option<String>,
    /// Restrict results to items containing a detected face assigned to this person UUID.
    pub person_id: Option<Uuid>,
    /// Restrict results by pinned flag.
    pub pinned: Option<bool>,
    /// Restrict results to file items matching this exact `BLAKE3` digest.
    pub blake3: Option<String>,
    /// Restrict results to items matching any of these local filesystem paths
    /// (`file_entries.current_path`, `file_entries.recent_symlink_path`, or `items.mirror_md_path`).
    pub path_candidates: Option<Vec<String>>,
    /// When `true`, exclude sidecar file rows (`file_entries.is_sidecar_of IS NOT NULL`).
    pub exclude_sidecars: bool,
    /// Sort ordering (`Recent` by default).
    pub sort: ItemSort,
    /// Resume after this cursor.
    pub cursor: Option<ItemCursor>,
    /// Maximum number of items per page.
    pub limit: usize,
}

/// Inserts a new item and synchronizes its `items_fts` entry.
///
/// Call inside a transaction when atomicity across `items` and `items_fts` is required.
///
/// # Errors
/// Returns `CoreError::Conflict` on duplicate primary key, `CoreError::Serialization`
/// if `metadata_json` fails to encode, or `CoreError::Sqlite` on DB failures.
pub fn insert(conn: &Connection, item: &Item) -> CoreResult<()> {
    let id_str = item.id.to_string();
    let metadata_str = serde_json::to_string(&item.metadata_json)?;
    conn.execute(
        "INSERT INTO items (
            id, kind, status, title, summary, body_text,
            origin_url, referrer_url, origin_domain, category_slug,
            ai_confidence, pinned, metadata_json, created_at, updated_at,
            mirror_md_path, transcript_source, transcript_lang
        ) VALUES (
            ?1, ?2, ?3, ?4, ?5, ?6,
            ?7, ?8, ?9, ?10,
            ?11, ?12, ?13, ?14, ?15,
            ?16, ?17, ?18
        )",
        params![
            id_str,
            item.kind.as_str(),
            item.status.as_str(),
            item.title,
            item.summary,
            item.body_text,
            item.origin_url,
            item.referrer_url,
            item.origin_domain,
            item.category_slug,
            item.ai_confidence.map(f64::from),
            bool_to_i64(item.pinned),
            metadata_str,
            item.created_at,
            item.updated_at,
            item.mirror_md_path,
            item.transcript_source.map(TranscriptSource::as_str),
            item.transcript_lang,
        ],
    )
    .map_err(|err| map_sqlite_conflict(err, "insert item"))?;
    sync_item_fts(conn, &id_str)?;
    Ok(())
}

/// Fetches an item by UUID.
///
/// # Errors
/// Returns `CoreError::Sqlite` or `CoreError::InvalidInput`/`Serialization` if stored data is invalid.
pub fn get(conn: &Connection, id: Uuid) -> CoreResult<Option<Item>> {
    let id_str = id.to_string();
    let row = conn
        .query_row(
            "SELECT
                id, kind, status, title, summary, body_text,
                origin_url, referrer_url, origin_domain, category_slug,
                ai_confidence, pinned, metadata_json, created_at, updated_at,
                mirror_md_path, transcript_source, transcript_lang
             FROM items
             WHERE id = ?1",
            params![id_str],
            read_raw_item,
        )
        .optional()?;
    row.map(map_raw_item).transpose()
}

/// Updates an existing item and synchronizes its `items_fts` entry.
///
/// # Errors
/// Returns `CoreError::NotFound` if the item does not exist, or serialization/DB errors.
pub fn update(conn: &Connection, item: &Item) -> CoreResult<()> {
    let id_str = item.id.to_string();
    let metadata_str = serde_json::to_string(&item.metadata_json)?;
    let changed = conn.execute(
        "UPDATE items
         SET kind = ?2,
             status = ?3,
             title = ?4,
             summary = ?5,
             body_text = ?6,
             origin_url = ?7,
             referrer_url = ?8,
             origin_domain = ?9,
             category_slug = ?10,
             ai_confidence = ?11,
             pinned = ?12,
             metadata_json = ?13,
             updated_at = ?14,
             mirror_md_path = ?15,
             transcript_source = ?16,
             transcript_lang = ?17
         WHERE id = ?1",
        params![
            id_str,
            item.kind.as_str(),
            item.status.as_str(),
            item.title,
            item.summary,
            item.body_text,
            item.origin_url,
            item.referrer_url,
            item.origin_domain,
            item.category_slug,
            item.ai_confidence.map(f64::from),
            bool_to_i64(item.pinned),
            metadata_str,
            item.updated_at,
            item.mirror_md_path,
            item.transcript_source.map(TranscriptSource::as_str),
            item.transcript_lang,
        ],
    )?;
    if changed == 0 {
        return Err(CoreError::NotFound(format!("item {id_str}")));
    }
    sync_item_fts(conn, &id_str)?;
    Ok(())
}

/// Deletes an item, decrements `tags.usage_count` for its tags, and removes its FTS row.
///
/// Dependent rows in `file_entries`, `event_entries`, `item_tags`, `item_vectors`,
/// `item_relations`, `jobs`, and `ledger_ops` are removed via `ON DELETE CASCADE`.
///
/// # Errors
/// Returns `CoreError::NotFound` if the item does not exist, or `CoreError::Sqlite`.
pub fn delete(conn: &Connection, id: Uuid) -> CoreResult<()> {
    let id_str = id.to_string();
    let exists: Option<i64> = conn
        .query_row("SELECT 1 FROM items WHERE id = ?1", params![id_str], |r| {
            r.get(0)
        })
        .optional()?;
    if exists.is_none() {
        return Err(CoreError::NotFound(format!("item {id_str}")));
    }

    let _ = crate::db::repos::people::clear_faces_for_item(
        conn,
        id,
        crate::db::migrations::now_unix_secs(),
    )?;
    conn.execute(
        "UPDATE tags
         SET usage_count = MAX(usage_count - 1, 0)
         WHERE id IN (SELECT tag_id FROM item_tags WHERE item_id = ?1)",
        params![id_str],
    )?;
    delete_item_fts(conn, &id_str)?;
    conn.execute("DELETE FROM items WHERE id = ?1", params![id_str])?;
    Ok(())
}

/// Lists items matching `filter` in `(created_at DESC, id DESC)` order.
///
/// Returns the page of items and an optional cursor pointing to the last item
/// when more rows are available.
///
/// # Errors
/// Returns `CoreError::Sqlite` or decode errors on corrupted persisted values.
pub fn list(
    conn: &Connection,
    filter: &ItemListFilter,
) -> CoreResult<(Vec<Item>, Option<ItemCursor>)> {
    if filter.limit == 0 {
        return Ok((Vec::new(), None));
    }

    let needs_file_join = matches!(filter.sort, ItemSort::SizeDesc | ItemSort::TypeAsc);
    let mut sql = String::from(
        "SELECT
            i.id, i.kind, i.status, i.title, i.summary, i.body_text,
            i.origin_url, i.referrer_url, i.origin_domain, i.category_slug,
            i.ai_confidence, i.pinned, i.metadata_json, i.created_at, i.updated_at,
            i.mirror_md_path, i.transcript_source, i.transcript_lang
         FROM items i",
    );
    if needs_file_join {
        sql.push_str(" LEFT JOIN file_entries fe_sort ON fe_sort.item_id = i.id");
    }
    sql.push_str(" WHERE 1 = 1");
    let mut bind: Vec<Value> = Vec::new();
    append_list_filters(&mut sql, &mut bind, filter);

    let offset = match (filter.sort, filter.cursor) {
        (ItemSort::Recent, _) => 0,
        (_, Some(ItemCursor::Offset(off))) => off,
        _ => 0,
    };

    let order_clause = match filter.sort {
        ItemSort::Recent => " ORDER BY i.created_at DESC, i.id DESC LIMIT ?",
        ItemSort::NameAsc => " ORDER BY LOWER(i.title) ASC, i.id ASC LIMIT ? OFFSET ?",
        ItemSort::SizeDesc => {
            " ORDER BY COALESCE(fe_sort.size_bytes, 0) DESC, i.created_at DESC, i.id DESC LIMIT ? OFFSET ?"
        }
        ItemSort::TypeAsc => {
            " ORDER BY i.kind ASC, LOWER(COALESCE(fe_sort.ext, '')) ASC, LOWER(i.title) ASC, i.id ASC LIMIT ? OFFSET ?"
        }
    };
    sql.push_str(order_clause);
    let fetch_limit = filter.limit.saturating_add(1);
    bind.push(Value::Integer(
        i64::try_from(fetch_limit).unwrap_or(i64::MAX),
    ));
    if filter.sort != ItemSort::Recent {
        bind.push(Value::Integer(i64::try_from(offset).unwrap_or(i64::MAX)));
    }

    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt.query_map(params_from_iter(bind), read_raw_item)?;

    let mut items = Vec::new();
    for row in rows {
        items.push(map_raw_item(row?)?);
    }

    let next_cursor = if items.len() > filter.limit {
        items.truncate(filter.limit);
        match filter.sort {
            ItemSort::Recent => items.last().map(|last| ItemCursor::Keyset {
                created_at: last.created_at,
                id: last.id,
            }),
            _ => Some(ItemCursor::Offset(offset.saturating_add(items.len()))),
        }
    } else {
        None
    };

    Ok((items, next_cursor))
}

#[allow(clippy::too_many_lines)]
fn append_list_filters(sql: &mut String, bind: &mut Vec<Value>, filter: &ItemListFilter) {
    if let Some(kind) = filter.kind {
        sql.push_str(" AND i.kind = ?");
        bind.push(Value::Text(kind.as_str().to_owned()));
    }
    if let Some(kinds) = &filter.kinds
        && !kinds.is_empty()
    {
        let placeholders = vec!["?"; kinds.len()].join(", ");
        sql.push_str(" AND i.kind IN (");
        sql.push_str(&placeholders);
        sql.push(')');
        for kind in kinds {
            bind.push(Value::Text(kind.as_str().to_owned()));
        }
    }
    if let Some(status) = filter.status {
        sql.push_str(" AND i.status = ?");
        bind.push(Value::Text(status.as_str().to_owned()));
    }
    if let Some(statuses) = &filter.statuses
        && !statuses.is_empty()
    {
        let placeholders = vec!["?"; statuses.len()].join(", ");
        sql.push_str(" AND i.status IN (");
        sql.push_str(&placeholders);
        sql.push(')');
        for status in statuses {
            bind.push(Value::Text(status.as_str().to_owned()));
        }
    }
    if let Some(excluded) = &filter.exclude_statuses
        && !excluded.is_empty()
    {
        let placeholders = vec!["?"; excluded.len()].join(", ");
        sql.push_str(" AND i.status NOT IN (");
        sql.push_str(&placeholders);
        sql.push(')');
        for status in excluded {
            bind.push(Value::Text(status.as_str().to_owned()));
        }
    }
    if let Some(category_slug) = &filter.category_slug {
        sql.push_str(" AND i.category_slug = ?");
        bind.push(Value::Text(category_slug.clone()));
    }
    if let Some(tag) = &filter.tag {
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
    if let Some(person_id) = filter.person_id {
        sql.push_str(
            " AND EXISTS (
                SELECT 1
                FROM faces fc
                WHERE fc.item_id = i.id AND fc.person_id = ?
            )",
        );
        bind.push(Value::Text(person_id.to_string()));
    }
    if let Some(pinned) = filter.pinned {
        sql.push_str(" AND i.pinned = ?");
        bind.push(Value::Integer(bool_to_i64(pinned)));
    }
    if let Some(blake3) = &filter.blake3 {
        sql.push_str(
            " AND EXISTS (
                SELECT 1
                FROM file_entries f
                WHERE f.item_id = i.id AND f.blake3 = ?
            )",
        );
        bind.push(Value::Text(blake3.clone()));
    }
    if let Some(paths) = &filter.path_candidates {
        append_path_filter(sql, bind, paths);
    }
    if filter.exclude_sidecars {
        sql.push_str(
            " AND NOT EXISTS (
                SELECT 1
                FROM file_entries f
                WHERE f.item_id = i.id AND f.is_sidecar_of IS NOT NULL
            )",
        );
    }
    if filter.sort == ItemSort::Recent
        && let Some(ItemCursor::Keyset { created_at, id }) = filter.cursor
    {
        let cursor_id = id.to_string();
        sql.push_str(" AND (i.created_at < ? OR (i.created_at = ? AND i.id < ?))");
        bind.push(Value::Integer(created_at));
        bind.push(Value::Integer(created_at));
        bind.push(Value::Text(cursor_id));
    }
}

fn append_path_filter(sql: &mut String, bind: &mut Vec<Value>, paths: &[String]) {
    if paths.is_empty() {
        return;
    }
    let placeholders = vec!["?"; paths.len()].join(", ");
    let _ = std::fmt::Write::write_fmt(
        sql,
        format_args!(
            " AND (
                EXISTS (
                    SELECT 1
                    FROM file_entries f
                    WHERE f.item_id = i.id
                      AND (f.current_path IN ({placeholders}) OR f.recent_symlink_path IN ({placeholders}))
                )
                OR i.mirror_md_path IN ({placeholders})
            )"
        ),
    );
    for _ in 0..3 {
        for p in paths {
            bind.push(Value::Text(p.clone()));
        }
    }
}

/// Sets or clears the `pinned` flag on an item.
///
/// # Errors
/// Returns `CoreError::NotFound` if the item does not exist, or `CoreError::Sqlite`.
pub fn set_pin(conn: &Connection, id: Uuid, pinned: bool, updated_at: i64) -> CoreResult<()> {
    let id_str = id.to_string();
    let changed = conn.execute(
        "UPDATE items SET pinned = ?2, updated_at = ?3 WHERE id = ?1",
        params![id_str, bool_to_i64(pinned), updated_at],
    )?;
    if changed == 0 {
        return Err(CoreError::NotFound(format!("item {id_str}")));
    }
    Ok(())
}

/// Updates the lifecycle `status` of an item.
///
/// # Errors
/// Returns `CoreError::NotFound` if the item does not exist, or `CoreError::Sqlite`.
pub fn set_status(
    conn: &Connection,
    id: Uuid,
    status: ItemStatus,
    updated_at: i64,
) -> CoreResult<()> {
    let id_str = id.to_string();
    let changed = conn.execute(
        "UPDATE items SET status = ?2, updated_at = ?3 WHERE id = ?1",
        params![id_str, status.as_str(), updated_at],
    )?;
    if changed == 0 {
        return Err(CoreError::NotFound(format!("item {id_str}")));
    }
    Ok(())
}

/// Updates an item's `title` and `updated_at`, then refreshes its `items_fts` entry.
///
/// # Errors
/// Returns `CoreError::NotFound` if the item does not exist, or `CoreError::Sqlite`.
pub fn update_title_and_sync_fts(
    conn: &Connection,
    id: Uuid,
    title: &str,
    updated_at: i64,
) -> CoreResult<()> {
    let id_str = id.to_string();
    let changed = conn.execute(
        "UPDATE items SET title = ?2, updated_at = ?3 WHERE id = ?1",
        params![id_str, title, updated_at],
    )?;
    if changed == 0 {
        return Err(CoreError::NotFound(format!("item {id_str}")));
    }
    sync_item_fts(conn, &id_str)?;
    Ok(())
}

/// Updates an item's `body_text` and `updated_at`, then refreshes its `items_fts` entry.
///
/// # Errors
/// Returns `CoreError::NotFound` if the item does not exist, or `CoreError::Sqlite`.
pub fn update_body_text_and_sync_fts(
    conn: &Connection,
    id: Uuid,
    body_text: &str,
    updated_at: i64,
) -> CoreResult<()> {
    let id_str = id.to_string();
    let changed = conn.execute(
        "UPDATE items SET body_text = ?2, updated_at = ?3 WHERE id = ?1",
        params![id_str, body_text, updated_at],
    )?;
    if changed == 0 {
        return Err(CoreError::NotFound(format!("item {id_str}")));
    }
    sync_item_fts(conn, &id_str)?;
    Ok(())
}

/// Updates an item's canonical unidirectional Markdown mirror path (`items.mirror_md_path`).
///
/// # Errors
/// Returns `CoreError::NotFound` if the item does not exist, or `CoreError::Sqlite`.
pub fn update_mirror_md_path(
    conn: &Connection,
    id: Uuid,
    mirror_md_path: Option<&str>,
    updated_at: i64,
) -> CoreResult<()> {
    let id_str = id.to_string();
    let changed = conn.execute(
        "UPDATE items SET mirror_md_path = ?2, updated_at = ?3 WHERE id = ?1",
        params![id_str, mirror_md_path, updated_at],
    )?;
    if changed == 0 {
        return Err(CoreError::NotFound(format!("item {id_str}")));
    }
    Ok(())
}

/// Returns the set of item UUIDs matching optional metadata filters, suitable for
/// pre-filtering `VectorArena` scans during hybrid RRF search.
///
/// # Errors
/// Returns `CoreError::Sqlite` or `CoreError::InvalidInput` on malformed UUIDs.
pub fn list_filtered_ids(
    conn: &Connection,
    kind: Option<ItemKind>,
    status: Option<ItemStatus>,
    category_slug: Option<&str>,
    tag: Option<&str>,
) -> CoreResult<std::collections::HashSet<Uuid>> {
    let mut sql = String::from("SELECT i.id FROM items i WHERE 1 = 1");
    let mut bind: Vec<Value> = Vec::new();

    if let Some(kind) = kind {
        sql.push_str(" AND i.kind = ?");
        bind.push(Value::Text(kind.as_str().to_owned()));
    }
    if let Some(status) = status {
        sql.push_str(" AND i.status = ?");
        bind.push(Value::Text(status.as_str().to_owned()));
    }
    if let Some(category_slug) = category_slug {
        sql.push_str(" AND i.category_slug = ?");
        bind.push(Value::Text(category_slug.to_owned()));
    }
    if let Some(tag) = tag {
        sql.push_str(
            " AND EXISTS (
                SELECT 1
                FROM item_tags it
                JOIN tags t ON t.id = it.tag_id
                WHERE it.item_id = i.id AND t.slug = ?
            )",
        );
        bind.push(Value::Text(tag.to_owned()));
    }

    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt.query_map(params_from_iter(bind), |row| row.get::<_, String>(0))?;
    let mut ids = std::collections::HashSet::new();
    for row in rows {
        ids.insert(parse_uuid(&row?)?);
    }
    Ok(ids)
}

/// Updates an item's transcript metadata (`transcript_source`, `transcript_lang`),
/// merges `body_text`, and resynchronizes its `items_fts` entry.
pub fn update_transcript_and_sync_fts(
    conn: &Connection,
    id: Uuid,
    body_text: &str,
    source: TranscriptSource,
    lang: Option<&str>,
    updated_at: i64,
) -> CoreResult<()> {
    let id_str = id.to_string();
    let changed = conn.execute(
        "UPDATE items
         SET body_text = ?2,
             transcript_source = ?3,
             transcript_lang = ?4,
             updated_at = ?5
         WHERE id = ?1",
        params![id_str, body_text, source.as_str(), lang, updated_at],
    )?;
    if changed == 0 {
        return Err(CoreError::NotFound(format!("item {id_str}")));
    }
    sync_item_fts(conn, &id_str)?;
    Ok(())
}

pub(crate) struct RawItem {
    id: String,
    kind: String,
    status: String,
    title: String,
    summary: String,
    body_text: String,
    origin_url: Option<String>,
    referrer_url: Option<String>,
    origin_domain: Option<String>,
    category_slug: Option<String>,
    ai_confidence: Option<f64>,
    pinned: i64,
    metadata_json: String,
    created_at: i64,
    updated_at: i64,
    mirror_md_path: Option<String>,
    transcript_source: Option<String>,
    transcript_lang: Option<String>,
}

pub(crate) fn read_raw_item(row: &Row<'_>) -> rusqlite::Result<RawItem> {
    read_raw_item_offset(row, 0)
}

pub(crate) fn read_raw_item_offset(row: &Row<'_>, offset: usize) -> rusqlite::Result<RawItem> {
    Ok(RawItem {
        id: row.get(offset)?,
        kind: row.get(offset + 1)?,
        status: row.get(offset + 2)?,
        title: row.get(offset + 3)?,
        summary: row.get(offset + 4)?,
        body_text: row.get(offset + 5)?,
        origin_url: row.get(offset + 6)?,
        referrer_url: row.get(offset + 7)?,
        origin_domain: row.get(offset + 8)?,
        category_slug: row.get(offset + 9)?,
        ai_confidence: row.get(offset + 10)?,
        pinned: row.get(offset + 11)?,
        metadata_json: row.get(offset + 12)?,
        created_at: row.get(offset + 13)?,
        updated_at: row.get(offset + 14)?,
        mirror_md_path: row.get(offset + 15)?,
        transcript_source: row.get(offset + 16)?,
        transcript_lang: row.get(offset + 17)?,
    })
}

pub(crate) fn map_raw_item(raw: RawItem) -> CoreResult<Item> {
    let transcript_source = raw
        .transcript_source
        .as_deref()
        .map(|s| parse_enum::<TranscriptSource>(s, "items.transcript_source"))
        .transpose()?;
    Ok(Item {
        id: parse_uuid(&raw.id)?,
        kind: parse_enum::<ItemKind>(&raw.kind, "items.kind")?,
        status: parse_enum::<ItemStatus>(&raw.status, "items.status")?,
        title: raw.title,
        summary: raw.summary,
        body_text: raw.body_text,
        origin_url: raw.origin_url,
        referrer_url: raw.referrer_url,
        origin_domain: raw.origin_domain,
        category_slug: raw.category_slug,
        ai_confidence: opt_f64_to_f32(raw.ai_confidence),
        pinned: i64_to_bool(raw.pinned),
        metadata_json: serde_json::from_str(&raw.metadata_json)?,
        created_at: raw.created_at,
        updated_at: raw.updated_at,
        mirror_md_path: raw.mirror_md_path,
        transcript_source,
        transcript_lang: raw.transcript_lang,
    })
}
