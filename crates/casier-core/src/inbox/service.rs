//! Chat-Inbox capture orchestrator combining URL extraction, deterministic
//! PT-BR/EN event parsing, SQLite persistence (with NO artificial `file_entries`
//! row), optional CPU `text_e5` embedding + `item_relations`, atomic `.ics`
//! export, and strictly unidirectional `.md` mirror writes.

use std::collections::BTreeMap;
use std::sync::Arc;

use casier_protocol::api::{EventInput, InboxRequest, InboxResponse, RelatedItemSummary};
use casier_protocol::config::{CasierConfig, expand_path};
use casier_protocol::domain::{
    EventEntry, Item, ItemKind, ItemStatus, TagSource, VectorRecord, VectorSpace,
};
use chrono::{DateTime, Utc};
use serde_json::json;
use url::Url;
use uuid::Uuid;

use crate::ai::traits::{TextEmbedder, f32_to_f16_le_bytes};
use crate::db::Database;
use crate::db::repos::tags::normalize_slug;
use crate::db::repos::{events, items, tags, vectors};
use crate::error::{CoreError, CoreResult};
use crate::fs::guard::SelfWriteGuard;
use crate::fs::pipeline::build_item_detail;
use crate::inbox::events::{
    detect_and_parse_event, local_timezone_name, render_ics, write_ics_atomic,
};
use crate::inbox::extractors::{ExtractedUrl, extract_url};
use crate::inbox::mirror::{render_markdown_mirror, write_markdown_mirror_atomic};
use crate::inbox::net::{UrlFetcher, clean_url};
use crate::inbox::relations::compute_and_persist_relations;
use crate::search::arena::VectorArena;

const MAX_TITLE_CHARS: usize = 120;
const MAX_SUMMARY_CHARS: usize = 400;
const MAX_EMBED_PASSAGE_BYTES: usize = 4096;

/// Resolves and sanitizes a target URL from an [`InboxRequest`], if any.
///
/// Rejects `ItemKind::File`, allows only `http`/`https`, strips userinfo and
/// tracking parameters (`utm_*`, etc.). Auto-detects bare `http(s)://` URLs
/// supplied in `body_text` for `ItemKind::Note`.
pub fn resolve_inbox_url(req: &InboxRequest) -> CoreResult<Option<Url>> {
    if req.kind == ItemKind::File {
        return Err(CoreError::InvalidInput(
            "file items must be ingested via /v1/ingest, not /v1/inbox".to_owned(),
        ));
    }

    if let Some(raw) = req
        .origin_url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return clean_url(raw).map(Some);
    }

    let trimmed_body = req.body_text.trim();
    if req.kind == ItemKind::Link {
        if trimmed_body.is_empty() {
            return Err(CoreError::InvalidInput(
                "link inbox item requires origin_url or a URL in body_text".to_owned(),
            ));
        }
        return clean_url(trimmed_body).map(Some);
    }

    if req.kind == ItemKind::Note
        && !trimmed_body.contains(char::is_whitespace)
        && (trimmed_body.starts_with("http://") || trimmed_body.starts_with("https://"))
    {
        return clean_url(trimmed_body).map(Some);
    }

    Ok(None)
}

/// Full async capture entrypoint chaining [`resolve_inbox_url`], [`extract_url`],
/// and [`persist_inbox_item`].
///
/// For daemon routes holding `db` behind a `std::sync::Mutex`, call
/// [`resolve_inbox_url`] + [`extract_url`] first without holding any lock, then
/// call [`persist_inbox_item`] synchronously inside `spawn_blocking`.
#[allow(clippy::too_many_arguments)]
pub async fn capture_inbox_item(
    db: &mut Database,
    config: &CasierConfig,
    guard: &SelfWriteGuard,
    req: &InboxRequest,
    fetcher: Arc<dyn UrlFetcher>,
    text_embedder: Option<&dyn TextEmbedder>,
    text_arena: Option<&mut VectorArena>,
    now_utc: DateTime<Utc>,
) -> CoreResult<InboxResponse> {
    let url = resolve_inbox_url(req)?;
    let extracted = match url {
        Some(target_url) => Some((
            target_url.clone(),
            extract_url(&target_url, fetcher, config).await?,
        )),
        None => None,
    };

    persist_inbox_item(
        db,
        config,
        guard,
        req,
        extracted,
        text_embedder,
        text_arena,
        now_utc,
    )
}

/// Synchronously persists an inbox capture after any optional network extraction
/// has already completed (never awaits and never blocks on GPU).
///
/// Guarantee checklist:
/// - Never creates an artificial `file_entries` row for `link`/`note`/`event`.
/// - Persists normalized English tags and updates `items_fts`.
/// - Runs instant CPU `text_e5` embedding + `item_relations` when `text_embedder` is `Some`.
/// - Writes RFC 5545 `.ics` (for `Event`) and unidirectional `.md` mirror atomically
///   with `SelfWriteGuard`, storing `items.mirror_md_path`.
#[allow(clippy::too_many_arguments)]
pub fn persist_inbox_item(
    db: &mut Database,
    config: &CasierConfig,
    guard: &SelfWriteGuard,
    req: &InboxRequest,
    extracted: Option<(Url, ExtractedUrl)>,
    text_embedder: Option<&dyn TextEmbedder>,
    text_arena: Option<&mut VectorArena>,
    now_utc: DateTime<Utc>,
) -> CoreResult<InboxResponse> {
    if req.kind == ItemKind::File {
        return Err(CoreError::InvalidInput(
            "file items must be ingested via /v1/ingest, not /v1/inbox".to_owned(),
        ));
    }

    let now_secs = now_utc.timestamp();
    let item_id = Uuid::now_v7();
    let local_tz = local_timezone_name();
    let mut warnings = Vec::new();

    let (cleaned_url, extracted_data) = match extracted {
        Some((url, data)) => {
            warnings.extend(data.warnings.clone());
            (Some(url), Some(data))
        }
        None => (resolve_inbox_url(req)?, None),
    };

    let (kind, mut event_entry, parsed_event_title) =
        classify_kind_and_event(req, item_id, cleaned_url.is_some(), now_utc, &local_tz)?;

    let (title, summary, body_text, origin_url, origin_domain, metadata_json) = compose_item_fields(
        req,
        kind,
        cleaned_url.as_ref(),
        extracted_data.as_ref(),
        parsed_event_title.as_deref(),
    );

    let item = Item {
        id: item_id,
        kind,
        status: ItemStatus::Archived,
        title,
        summary,
        body_text,
        origin_url,
        referrer_url: None,
        origin_domain,
        category_slug: req.category_slug.clone(),
        ai_confidence: None,
        pinned: false,
        metadata_json,
        created_at: now_secs,
        updated_at: now_secs,
        mirror_md_path: None,
        transcript_source: None,
        transcript_lang: None,
    };

    let collected_tags = collect_normalized_tags(req, extracted_data.as_ref(), &mut warnings);

    db.with_transaction(|tx| {
        items::insert(tx, &item)?;
        if let Some(ev) = event_entry.as_ref() {
            events::upsert(tx, ev)?;
        }
        for (slug, source) in &collected_tags {
            tags::attach(tx, item_id, slug, *source)?;
        }
        Ok(())
    })?;

    let related = embed_and_relate(db, &item, config, text_embedder, text_arena, &mut warnings)?;

    let event_exported = if let Some(ev) = event_entry.as_mut() {
        let events_dir = expand_path(&config.paths.events_ics_dir)
            .unwrap_or_else(|_| config.paths.events_ics_dir.clone());
        let ics_content = render_ics(ev, &item, now_utc);
        let ics_path = write_ics_atomic(&events_dir, item_id, &ics_content, guard)?;
        ev.ics_path = Some(ics_path.to_string_lossy().into_owned());
        events::upsert(db.conn(), ev)?;
        Some(ics_path)
    } else {
        None
    };

    let tag_slugs: Vec<String> = collected_tags.keys().cloned().collect();
    let mirror_dir = expand_path(&config.paths.notes_mirror_dir)
        .unwrap_or_else(|_| config.paths.notes_mirror_dir.clone());
    let ics_path_str = event_exported
        .as_ref()
        .map(|p| p.to_string_lossy().into_owned());
    let md_content = render_markdown_mirror(&item, &tag_slugs, &related, ics_path_str.as_deref());
    let mirror_path = write_markdown_mirror_atomic(&mirror_dir, &item, &md_content, guard)?;
    let mirror_path_str = mirror_path.to_string_lossy().into_owned();
    items::update_mirror_md_path(db.conn(), item_id, Some(&mirror_path_str), now_secs)?;

    let detail = build_item_detail(db.conn(), item_id)?
        .ok_or_else(|| CoreError::NotFound(format!("item {item_id}")))?;

    Ok(InboxResponse {
        item: detail,
        related,
        event_exported,
        warnings,
    })
}

fn classify_kind_and_event(
    req: &InboxRequest,
    item_id: Uuid,
    has_url: bool,
    now_utc: DateTime<Utc>,
    local_tz: &str,
) -> CoreResult<(ItemKind, Option<EventEntry>, Option<String>)> {
    if let Some(ev_input) = &req.event {
        return Ok((
            ItemKind::Event,
            Some(event_entry_from_input(item_id, ev_input)),
            None,
        ));
    }

    if req.kind == ItemKind::Event {
        let source_text = if req.body_text.trim().is_empty() {
            req.title.as_deref().unwrap_or("")
        } else {
            req.body_text.as_str()
        };
        let parsed =
            detect_and_parse_event(source_text, now_utc, local_tz, true).ok_or_else(|| {
                CoreError::InvalidInput(
                    "could not parse date/time for event; provide explicit event fields".to_owned(),
                )
            })?;
        let title = parsed.title.clone();
        return Ok((
            ItemKind::Event,
            Some(event_entry_from_parsed(item_id, parsed)),
            Some(title),
        ));
    }

    if has_url {
        return Ok((ItemKind::Link, None, None));
    }

    // Auto-detect conservative PT-BR/EN events from free-form note text on CPU.
    let detect_text = match req
        .title
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(t) if !req.body_text.trim().is_empty() => format!("{t}\n{}", req.body_text),
        Some(t) => t.to_owned(),
        None => req.body_text.clone(),
    };
    if let Some(parsed) = detect_and_parse_event(&detect_text, now_utc, local_tz, false) {
        let title = parsed.title.clone();
        return Ok((
            ItemKind::Event,
            Some(event_entry_from_parsed(item_id, parsed)),
            Some(title),
        ));
    }

    Ok((ItemKind::Note, None, None))
}

fn event_entry_from_input(item_id: Uuid, input: &EventInput) -> EventEntry {
    EventEntry {
        item_id,
        dtstart_utc: input.dtstart_utc,
        dtend_utc: input.dtend_utc,
        timezone: input.timezone.clone(),
        all_day: input.all_day,
        location: input.location.clone(),
        rrule: input.rrule.clone(),
        ics_path: None,
        reminded_at: None,
    }
}

fn event_entry_from_parsed(item_id: Uuid, parsed: crate::inbox::events::ParsedEvent) -> EventEntry {
    EventEntry {
        item_id,
        dtstart_utc: parsed.dtstart_utc,
        dtend_utc: parsed.dtend_utc,
        timezone: parsed.timezone,
        all_day: parsed.all_day,
        location: parsed.location,
        rrule: None,
        ics_path: None,
        reminded_at: None,
    }
}

fn compose_item_fields(
    req: &InboxRequest,
    kind: ItemKind,
    cleaned_url: Option<&Url>,
    extracted: Option<&ExtractedUrl>,
    parsed_event_title: Option<&str>,
) -> (
    String,
    String,
    String,
    Option<String>,
    Option<String>,
    serde_json::Value,
) {
    let origin_url = cleaned_url.map(|u| u.as_str().to_owned());
    let origin_domain = extracted.map(|e| e.domain.clone()).or_else(|| {
        cleaned_url.and_then(|u| {
            u.host_str().map(|h| {
                let lower = h.to_ascii_lowercase();
                lower.strip_prefix("www.").unwrap_or(&lower).to_owned()
            })
        })
    });

    let explicit_title = req
        .title
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let title = if let Some(t) = explicit_title {
        truncate_chars(t, MAX_TITLE_CHARS)
    } else if let Some(ext) = extracted.filter(|e| !e.title.trim().is_empty()) {
        truncate_chars(ext.title.trim(), MAX_TITLE_CHARS)
    } else if let Some(ev_t) = parsed_event_title.filter(|s| !s.trim().is_empty()) {
        truncate_chars(ev_t.trim(), MAX_TITLE_CHARS)
    } else if let Some(first_line) = req.body_text.lines().map(str::trim).find(|l| !l.is_empty()) {
        truncate_chars(first_line, MAX_TITLE_CHARS)
    } else {
        match kind {
            ItemKind::Link => origin_domain
                .clone()
                .unwrap_or_else(|| "Untitled link".to_owned()),
            ItemKind::Event => "Untitled event".to_owned(),
            ItemKind::Bundle => "Untitled bundle".to_owned(),
            ItemKind::Note | ItemKind::File => "Untitled note".to_owned(),
        }
    };

    let req_body = req.body_text.trim();
    let body_is_only_url = !req_body.is_empty()
        && !req_body.contains(char::is_whitespace)
        && (req_body.starts_with("http://") || req_body.starts_with("https://"));

    let body_text = match extracted {
        Some(ext) => {
            if req_body.is_empty() || body_is_only_url {
                ext.body_markdown.clone()
            } else if ext.body_markdown.trim().is_empty() {
                req_body.to_owned()
            } else {
                format!("{req_body}\n\n{}", ext.body_markdown)
            }
        }
        None => req_body.to_owned(),
    };

    let summary = match extracted.filter(|e| !e.summary.trim().is_empty()) {
        Some(ext) => truncate_chars(ext.summary.trim(), MAX_SUMMARY_CHARS),
        None => truncate_chars(&body_text, MAX_SUMMARY_CHARS),
    };

    let metadata_json = extracted.map_or_else(|| json!({}), |ext| ext.metadata.clone());

    (
        title,
        summary,
        body_text,
        origin_url,
        origin_domain,
        metadata_json,
    )
}

fn collect_normalized_tags(
    req: &InboxRequest,
    extracted: Option<&ExtractedUrl>,
    warnings: &mut Vec<String>,
) -> BTreeMap<String, TagSource> {
    let mut out = BTreeMap::new();
    if let Some(ext) = extracted {
        for raw in &ext.tags {
            if let Ok(slug) = normalize_slug(raw) {
                out.entry(slug).or_insert(TagSource::Extractor);
            }
        }
    }
    for raw in &req.tags {
        match normalize_slug(raw) {
            Ok(slug) => {
                // User tag provenance overrides automated extractor tags.
                out.insert(slug, TagSource::User);
            }
            Err(err) => warnings.push(format!("ignored invalid tag '{raw}': {err}")),
        }
    }
    out
}

fn embed_and_relate(
    db: &Database,
    item: &Item,
    config: &CasierConfig,
    text_embedder: Option<&dyn TextEmbedder>,
    text_arena: Option<&mut VectorArena>,
    warnings: &mut Vec<String>,
) -> CoreResult<Vec<RelatedItemSummary>> {
    let Some(embedder) = text_embedder else {
        return Ok(Vec::new());
    };

    let passage = build_embed_passage(item);
    if passage.is_empty() {
        return Ok(Vec::new());
    }

    let embed_f32 = match embedder.embed_passage(&passage) {
        Ok(vec) => vec,
        Err(err) => {
            warnings.push(format!("text embedding skipped: {err}"));
            return Ok(Vec::new());
        }
    };

    let Ok(dims_u32) = u32::try_from(embed_f32.len()) else {
        warnings.push("text embedding dims overflow".to_owned());
        return Ok(Vec::new());
    };
    if dims_u32 == 0 {
        return Ok(Vec::new());
    }

    let record = VectorRecord {
        item_id: item.id,
        space: VectorSpace::TextE5,
        sub_index: 0,
        dims: dims_u32,
        norm_f16: f32_to_f16_le_bytes(&embed_f32),
        model_id: embedder.model_id().to_owned(),
    };
    vectors::upsert(db.conn(), &record)?;

    let Some(arena) = text_arena else {
        return Ok(Vec::new());
    };
    if embed_f32.len() != arena.dims() {
        warnings.push(format!(
            "text embedding dims {} do not match arena dims {}; skipping semantic relations",
            embed_f32.len(),
            arena.dims()
        ));
        return Ok(Vec::new());
    }

    let related = compute_and_persist_relations(
        db,
        item.id,
        &embed_f32,
        arena,
        config.inbox.relation_min_score,
        config.inbox.relation_max_count,
    )?;
    arena.upsert_f32(item.id, 0, &embed_f32)?;

    Ok(related)
}

fn build_embed_passage(item: &Item) -> String {
    let mut parts = Vec::new();
    if !item.title.trim().is_empty() {
        parts.push(item.title.trim());
    }
    if !item.summary.trim().is_empty() && item.summary.trim() != item.title.trim() {
        parts.push(item.summary.trim());
    }
    if !item.body_text.trim().is_empty()
        && item.body_text.trim() != item.summary.trim()
        && item.body_text.trim() != item.title.trim()
    {
        parts.push(item.body_text.trim());
    }
    let joined = parts.join("\n");
    truncate_utf8_bytes(&joined, MAX_EMBED_PASSAGE_BYTES)
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut chars = s.chars();
    let out: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        out.trim_end().to_owned()
    } else {
        out
    }
}

fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_owned();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s[..end].trim_end().to_owned()
}
