use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use casier_protocol::api::{
    DryRunAction, DryRunResponse, IngestResponse, ItemDetail, MoveResponse, RetriageResponse,
    UndoRequest, UndoResponse,
};
use casier_protocol::config::{CasierConfig, CategoryConfig};
use casier_protocol::domain::{
    FileEntry, Item, ItemKind, ItemStatus, JobKind, JobStatus, LedgerOp, LedgerOpKind, TagSource,
    VectorSpace, bundle_meta_from_json,
};
use globset::{Glob, GlobSet, GlobSetBuilder};
use rusqlite::Connection;
use serde_json::json;
use uuid::Uuid;

use crate::db::Database;
use crate::db::migrations::now_unix_secs;
use crate::db::repos::feedback::NewRoutingFeedback;
use crate::db::repos::items::ItemListFilter;
use crate::db::repos::jobs::EnqueueJob;
use crate::db::repos::ledger::NewLedgerOp;
use crate::db::repos::{events, feedback, files, items, jobs, ledger, relations, tags, vectors};
use crate::error::{CoreError, CoreResult};
use crate::extract::bundle::{
    build_bundle_manifest_text, default_category_for_archetype, is_bundle_manifest_hash,
    scan_bundle_metadata,
};
use crate::fs::bundle_ops::{
    atomic_move_dir_no_replace, find_processes_using_dir, resolve_non_colliding_dir_path,
};
use crate::fs::guard::SelfWriteGuard;
use crate::fs::inspect::{
    FileInspection, extract_origin_domain, hash_file_blake3, inspect_file, redact_url,
};
use crate::fs::mover::{atomic_move_no_replace, resolve_non_colliding_path};
use crate::fs::naming::is_generic_filename;
use crate::fs::sidecar::{find_primary_for_sidecar, group_sidecars_in_dir, is_sidecar_path};
use crate::fs::symlinks::{create_or_retarget_recent_symlink, remove_recent_symlink_if_matches};

/// Optional metadata overrides supplied when manually ingesting a file.
#[derive(Debug, Clone, Default)]
pub struct IngestOptions {
    /// Override origin URL (redacted before storage).
    pub origin_url: Option<String>,
    /// Override referrer URL (redacted before storage).
    pub referrer_url: Option<String>,
    /// Optional suggested canonical filename stem or full name.
    pub suggested_filename: Option<String>,
    /// Optional initial tags to attach.
    pub tags: Vec<String>,
    /// Optional explicit category slug override.
    pub category_slug: Option<String>,
}

/// Stateless organizer pipeline orchestrating inspection, deduplication,
/// cooling transitions, atomic moves, quarantine, sidecars, and undo.
#[derive(Debug, Clone, Copy, Default)]
pub struct OrganizerService;

impl OrganizerService {
    /// Returns `true` if `path` should be ignored according to `config`.
    #[must_use]
    pub fn is_ignored_path(path: &Path, config: &CasierConfig) -> bool {
        is_ignored_path(path, config)
    }

    /// Inspects and ingests `path` into SQLite, handling sidecars and exact `BLAKE3` deduplication.
    ///
    /// When `now` is `true` and the item is eligible (`Cooling` — deterministic category or
    /// duplicate), it is immediately moved/quarantined unless `dry_run` or `config.general.dry_run`
    /// is enabled.
    pub fn ingest_path(
        db: &mut Database,
        config: &CasierConfig,
        guard: &SelfWriteGuard,
        path: &Path,
        now: bool,
        dry_run: bool,
    ) -> CoreResult<IngestResponse> {
        Self::ingest_path_with_opts(
            db,
            config,
            guard,
            path,
            now,
            dry_run,
            &IngestOptions::default(),
        )
    }

    /// Variant of [`Self::ingest_path`] accepting explicit metadata overrides from `/v1/ingest`.
    pub fn ingest_path_with_opts(
        db: &mut Database,
        config: &CasierConfig,
        guard: &SelfWriteGuard,
        path: &Path,
        now: bool,
        dry_run: bool,
        opts: &IngestOptions,
    ) -> CoreResult<IngestResponse> {
        let effective_dry_run = dry_run || config.general.dry_run;
        let now_secs = now_unix_secs();
        if let Ok(meta) = std::fs::symlink_metadata(path)
            && meta.file_type().is_dir()
        {
            return Self::ingest_bundle_with_opts(db, config, guard, path, now, dry_run, opts);
        }
        let path_str = path.to_string_lossy().into_owned();

        if let Some(existing) = files::find_by_current_path(db.conn(), &path_str)? {
            let duplicate_of = items::get(db.conn(), existing.item_id)?
                .and_then(|item| duplicate_of_from_metadata(&item));
            if now && !effective_dry_run {
                let _ = Self::process_single_cooling_item(
                    db,
                    config,
                    guard,
                    existing.item_id,
                    now_secs,
                )?;
            }
            let detail = build_item_detail(db.conn(), existing.item_id)?
                .ok_or_else(|| CoreError::NotFound(format!("item {}", existing.item_id)))?;
            return Ok(IngestResponse {
                item: detail,
                duplicate_of,
                dry_run: effective_dry_run,
            });
        }

        let prepared = prepare_ingest(db.conn(), config, path, &path_str, now, opts, now_secs)?;

        if effective_dry_run {
            let detail = ItemDetail {
                transcript_source: prepared.item.transcript_source,
                transcript_lang: prepared.item.transcript_lang.clone(),
                bundle_file_count: None,
                bundle_total_bytes: None,
                bundle_archetype: None,
                vlm_job_status: None,
                faces: Vec::new(),
                item: prepared.item,
                file: Some(prepared.file_entry),
                event: None,
                tags: Vec::new(),
                vectors: Vec::new(),
                relations: Vec::new(),
                ledger_ops: Vec::new(),
                sidecars: Vec::new(),
            };
            return Ok(IngestResponse {
                item: detail,
                duplicate_of: prepared.duplicate_of,
                dry_run: true,
            });
        }

        let sidecar_inspections = inspect_untracked_sidecars(db.conn(), &prepared.sidecar_paths)?;
        let item_id = prepared.item.id;
        let should_process_now =
            now && prepared.item.status == ItemStatus::Cooling && prepared.is_sidecar_of.is_none();

        db.with_transaction(|tx| {
            items::insert(tx, &prepared.item)?;
            files::upsert(tx, &prepared.file_entry)?;
            for raw_tag in &opts.tags {
                tags::attach(tx, item_id, raw_tag, TagSource::User)?;
            }
            enqueue_tier_jobs(tx, &prepared, config, now_secs)?;
            if let Some(gid) = prepared.group_id {
                for sc in &sidecar_inspections {
                    insert_sidecar_record(
                        tx,
                        item_id,
                        gid,
                        sc,
                        prepared.item.category_slug.as_deref(),
                        now_secs,
                    )?;
                }
            }
            Ok(())
        })?;

        if should_process_now {
            let _ = Self::process_single_cooling_item(db, config, guard, item_id, now_secs)?;
        }

        let detail = build_item_detail(db.conn(), item_id)?
            .ok_or_else(|| CoreError::NotFound(format!("item {item_id}")))?;
        Ok(IngestResponse {
            item: detail,
            duplicate_of: prepared.duplicate_of,
            dry_run: false,
        })
    }

    /// Inspects and ingests a top-level directory as an atomic [`ItemKind::Bundle`].
    ///
    /// Never hashes payload gigabytes — computes a deterministic manifest digest
    /// (`bundle:<hex>`), detects archetype, queues `CpuExtract` (2x2 collage + README/tree),
    /// `CpuEmbed`, and single-shot `GpuVlm`. When `now == true` and the bundle has a
    /// deterministic archetype category, moves the whole folder immediately (unless in use
    /// according to `/proc` or `dry_run == true`).
    #[allow(clippy::too_many_lines)]
    pub fn ingest_bundle_with_opts(
        db: &mut Database,
        config: &CasierConfig,
        guard: &SelfWriteGuard,
        dir_path: &Path,
        now: bool,
        dry_run: bool,
        opts: &IngestOptions,
    ) -> CoreResult<IngestResponse> {
        let effective_dry_run = dry_run || config.general.dry_run;
        let now_secs = now_unix_secs();
        let meta = std::fs::symlink_metadata(dir_path)?;
        if !meta.file_type().is_dir() {
            return Err(CoreError::Validation(format!(
                "bundle path is not a real directory (symlinks rejected): {}",
                dir_path.display()
            )));
        }
        let path_str = dir_path.to_string_lossy().into_owned();

        if let Some(existing) = files::find_by_current_path(db.conn(), &path_str)? {
            if now && !effective_dry_run {
                let _ = Self::process_single_cooling_item(
                    db,
                    config,
                    guard,
                    existing.item_id,
                    now_secs,
                )?;
            }
            let detail = build_item_detail(db.conn(), existing.item_id)?
                .ok_or_else(|| CoreError::NotFound(format!("item {}", existing.item_id)))?;
            return Ok(IngestResponse {
                item: detail,
                duplicate_of: None,
                dry_run: effective_dry_run,
            });
        }

        let scan = scan_bundle_metadata(dir_path)?;
        let folder_name = dir_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("bundle")
            .to_owned();
        let (dev_id, inode) = crate::fs::inspect::file_dev_inode(&meta);
        let manifest_text = build_bundle_manifest_text(&scan);

        let category_slug = opts
            .category_slug
            .clone()
            .filter(|s| find_category(config, s).is_some())
            .or_else(|| default_category_for_archetype(scan.archetype, config));

        let status = if category_slug.is_some() {
            ItemStatus::Cooling
        } else {
            ItemStatus::QueuedVlm
        };
        let cooling_until = if status == ItemStatus::Cooling {
            if now {
                Some(now_secs)
            } else {
                let delay =
                    i64::try_from(config.organizer.cooling_period_secs).unwrap_or(i64::MAX);
                Some(now_secs.saturating_add(delay))
            }
        } else {
            None
        };

        let item_id = Uuid::now_v7();
        let item = Item {
            id: item_id,
            kind: ItemKind::Bundle,
            status,
            title: folder_name.clone(),
            summary: String::new(),
            body_text: manifest_text,
            origin_url: opts.origin_url.as_deref().and_then(redact_url),
            referrer_url: opts.referrer_url.as_deref().and_then(redact_url),
            origin_domain: None,
            category_slug: category_slug.clone(),
            ai_confidence: category_slug.as_ref().map(|_| 0.90),
            pinned: false,
            mirror_md_path: None,
            transcript_source: None,
            transcript_lang: None,
            metadata_json: json!({
                "bundle_file_count": scan.file_count,
                "bundle_total_bytes": scan.total_bytes,
                "bundle_archetype": scan.archetype.as_str(),
                "bundle_truncated": scan.truncated,
            }),
            created_at: now_secs,
            updated_at: now_secs,
        };
        let file_entry = FileEntry {
            item_id,
            group_id: None,
            is_sidecar_of: None,
            original_filename: folder_name,
            suggested_filename: None,
            current_path: path_str,
            recent_symlink_path: None,
            mirror_md_path: None,
            mime_type: Some("inode/directory".to_owned()),
            ext: None,
            size_bytes: i64::try_from(scan.total_bytes).unwrap_or(i64::MAX),
            blake3: Some(scan.manifest_hash),
            phash: None,
            dev_id: i64::try_from(dev_id).ok(),
            inode: i64::try_from(inode).ok(),
            thumb_key: None,
            cooling_until,
            archived_at: None,
        };

        if effective_dry_run {
            let detail = ItemDetail {
                transcript_source: None,
                transcript_lang: None,
                bundle_file_count: Some(scan.file_count),
                bundle_total_bytes: Some(scan.total_bytes),
                bundle_archetype: Some(scan.archetype),
                vlm_job_status: None,
                faces: Vec::new(),
                item,
                file: Some(file_entry),
                event: None,
                tags: Vec::new(),
                vectors: Vec::new(),
                relations: Vec::new(),
                ledger_ops: Vec::new(),
                sidecars: Vec::new(),
            };
            return Ok(IngestResponse {
                item: detail,
                duplicate_of: None,
                dry_run: true,
            });
        }

        let should_move_now = now && status == ItemStatus::Cooling;
        db.with_transaction(|tx| {
            items::insert(tx, &item)?;
            files::upsert(tx, &file_entry)?;
            for raw_tag in &opts.tags {
                tags::attach(tx, item_id, raw_tag, TagSource::User)?;
            }
            let enqueue = |kind: JobKind, priority: i64| -> CoreResult<()> {
                jobs::enqueue(
                    tx,
                    &EnqueueJob {
                        item_id,
                        kind,
                        priority,
                        max_attempts: 5,
                        run_after: now_secs,
                    },
                    now_secs,
                )?;
                Ok(())
            };
            enqueue(JobKind::CpuExtract, 10)?;
            enqueue(JobKind::CpuEmbed, 2)?;
            if config.ai_gpu.enabled {
                enqueue(JobKind::GpuVlm, 0)?;
            }
            Ok(())
        })?;

        if should_move_now {
            let _ = Self::process_single_cooling_item(db, config, guard, item_id, now_secs)?;
        }

        let detail = build_item_detail(db.conn(), item_id)?
            .ok_or_else(|| CoreError::NotFound(format!("item {item_id}")))?;
        Ok(IngestResponse {
            item: detail,
            duplicate_of: None,
            dry_run: false,
        })
    }

    /// Processes all eligible cooling items whose `cooling_until <= now_secs`.
    pub fn process_cooling_due(
        db: &mut Database,
        config: &CasierConfig,
        guard: &SelfWriteGuard,
        now_secs: i64,
    ) -> CoreResult<Vec<MoveResponse>> {
        if config.general.dry_run {
            return Ok(Vec::new());
        }

        let due = files::list_cooling_ready(db.conn(), now_secs)?;
        let mut results = Vec::new();
        for entry in due {
            if entry.is_sidecar_of.is_some() {
                continue;
            }
            let Some(item) = items::get(db.conn(), entry.item_id)? else {
                continue;
            };
            if item.pinned {
                continue;
            }
            match Self::process_single_cooling_item(db, config, guard, entry.item_id, now_secs) {
                Ok(Some(moved)) => results.push(moved),
                Ok(None) => {}
                Err(CoreError::Io(ref io_err))
                    if io_err.kind() == std::io::ErrorKind::NotFound =>
                {
                    tracing::warn!(
                        item_id = %entry.item_id,
                        path = %entry.current_path,
                        error = %io_err,
                        "cooling source file disappeared; marking item as missing"
                    );
                    let _ = mark_cooling_item_missing(db, entry.item_id, now_secs);
                }
                Err(err) => {
                    tracing::warn!(
                        item_id = %entry.item_id,
                        path = %entry.current_path,
                        error = %err,
                        "failed to move cooling item; deferring retry"
                    );
                    let retry_at = now_secs.saturating_add(60);
                    let _ = db.with_transaction(|tx| {
                        if let Some(mut f) = files::get(tx, entry.item_id)? {
                            f.cooling_until = Some(retry_at);
                            files::upsert(tx, &f)?;
                        }
                        Ok(())
                    });
                }
            }
        }
        Ok(results)
    }

    /// Computes planned moves and quarantines for cooling items without touching disk.
    pub fn plan_dry_run(db: &Database, config: &CasierConfig) -> CoreResult<DryRunResponse> {
        let (cooling_items, _) = items::list(
            db.conn(),
            &ItemListFilter {
                kind: Some(ItemKind::File),
                status: Some(ItemStatus::Cooling),
                pinned: Some(false),
                limit: 1_000,
                ..Default::default()
            },
        )?;

        let mut actions = Vec::new();
        for item in cooling_items {
            let Some(file) = files::get(db.conn(), item.id)? else {
                continue;
            };
            if file.is_sidecar_of.is_some() {
                continue;
            }
            let src_path = PathBuf::from(&file.current_path);
            let blake3 = file.blake3.as_deref().unwrap_or("00000000");

            if let Some(canon_id) = duplicate_of_from_metadata(&item).or_else(|| {
                files::find_canonical_by_blake3(db.conn(), blake3, Some(item.id))
                    .ok()
                    .flatten()
                    .map(|f| f.item_id)
            }) {
                let dst_path = quarantine_dest_path(
                    &config.paths.quarantine_dir,
                    blake3,
                    &file.original_filename,
                );
                actions.push(DryRunAction {
                    item_id: Some(item.id),
                    src_path,
                    dst_path,
                    action: LedgerOpKind::QuarantineMove,
                    reason: format!("exact BLAKE3 duplicate of {canon_id}"),
                    sidecars: Vec::new(),
                });
                continue;
            }

            let Some(cat_slug) = item.category_slug.as_deref() else {
                continue;
            };
            let Some(cat) = find_category(config, cat_slug) else {
                continue;
            };
            let dest_dir = cat.resolved_dir(&config.paths.library_dir);
            let stem = chosen_stem(&file, None, config.organizer.rename_generic_only);
            let dst_path =
                resolve_non_colliding_path(&dest_dir, &stem, file.ext.as_deref(), blake3);
            let sidecars = collect_sidecar_paths(db.conn(), &file, &src_path)?;
            actions.push(DryRunAction {
                item_id: Some(item.id),
                src_path,
                dst_path,
                action: LedgerOpKind::MoveRename,
                reason: format!("deterministic route to category `{cat_slug}`"),
                sidecars,
            });
        }

        Ok(DryRunResponse { actions })
    }

    /// Moves an item (and any associated sidecars) to `category_slug`, updates its
    /// `Recentes` symlink, records `ledger_ops`, and optionally logs `routing_feedback`.
    pub fn move_item(
        db: &mut Database,
        config: &CasierConfig,
        guard: &SelfWriteGuard,
        item_id: Uuid,
        category_slug: &str,
        new_stem: Option<&str>,
        record_feedback: bool,
    ) -> CoreResult<MoveResponse> {
        Self::move_item_with_feedback_embed(
            db,
            config,
            guard,
            item_id,
            category_slug,
            new_stem,
            record_feedback,
            None,
        )
    }

    /// Variant of [`Self::move_item`] persisting an optional `f16` embedding in
    /// `routing_feedback` for few-shot nearest-neighbor VLM prompt selection.
    #[allow(clippy::too_many_arguments)]
    pub fn move_item_with_feedback_embed(
        db: &mut Database,
        config: &CasierConfig,
        guard: &SelfWriteGuard,
        item_id: Uuid,
        category_slug: &str,
        new_stem: Option<&str>,
        record_feedback: bool,
        feedback_embed_f16: Option<Vec<u8>>,
    ) -> CoreResult<MoveResponse> {
        let op_kind = if record_feedback {
            LedgerOpKind::UserOverride
        } else {
            LedgerOpKind::MoveRename
        };
        Self::move_item_inner(
            db,
            config,
            guard,
            item_id,
            category_slug,
            new_stem,
            op_kind,
            record_feedback,
            feedback_embed_f16,
            now_unix_secs(),
        )
    }

    /// Persists sanitized Tier 2 VLM triage output for an item, transitioning
    /// non-pinned items to [`ItemStatus::Cooling`] or [`ItemStatus::NeedsReview`]
    /// according to `config.organizer.min_confidence_to_move`, attaching VLM tags,
    /// and syncing `items_fts`.
    #[allow(clippy::too_many_arguments)]
    pub fn persist_vlm_triage(
        db: &mut Database,
        config: &CasierConfig,
        item_id: Uuid,
        category_slug: &str,
        suggested_filename: Option<&str>,
        summary: &str,
        vlm_tags: &[String],
        confidence: f32,
        now_secs: i64,
    ) -> CoreResult<ItemDetail> {
        Self::persist_vlm_triage_inner(
            db,
            config,
            item_id,
            category_slug,
            suggested_filename,
            summary,
            vlm_tags,
            confidence,
            false,
            now_secs,
        )
    }

    /// Persists VLM enrichment (`summary`, `tags`, `ai_confidence`) while preserving the item's
    /// deterministic category folder (and keeping already-`archived` items archived) — used for
    /// video/audio enrichment where folder routing stays extension-based.
    #[allow(clippy::too_many_arguments)]
    pub fn persist_vlm_enrichment_preserving_route(
        db: &mut Database,
        config: &CasierConfig,
        item_id: Uuid,
        category_slug: &str,
        suggested_filename: Option<&str>,
        summary: &str,
        vlm_tags: &[String],
        confidence: f32,
        now_secs: i64,
    ) -> CoreResult<ItemDetail> {
        Self::persist_vlm_triage_inner(
            db,
            config,
            item_id,
            category_slug,
            suggested_filename,
            summary,
            vlm_tags,
            confidence,
            true,
            now_secs,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn persist_vlm_triage_inner(
        db: &mut Database,
        config: &CasierConfig,
        item_id: Uuid,
        category_slug: &str,
        suggested_filename: Option<&str>,
        summary: &str,
        vlm_tags: &[String],
        confidence: f32,
        preserve_route: bool,
        now_secs: i64,
    ) -> CoreResult<ItemDetail> {
        if find_category(config, category_slug).is_none() {
            return Err(CoreError::Validation(format!(
                "unknown category slug: {category_slug}"
            )));
        }
        if !confidence.is_finite() {
            return Err(CoreError::Validation(
                "VLM confidence must be finite".to_owned(),
            ));
        }
        let clamped_confidence = confidence.clamp(0.0, 1.0);

        db.with_transaction(|tx| {
            let mut item = items::get(tx, item_id)?
                .ok_or_else(|| CoreError::NotFound(format!("item {item_id}")))?;
            let mut file = files::get(tx, item_id)?
                .ok_or_else(|| CoreError::NotFound(format!("file_entry {item_id}")))?;

            summary.clone_into(&mut item.summary);
            if !preserve_route || item.category_slug.is_none() {
                item.category_slug = Some(category_slug.to_owned());
            }
            item.ai_confidence = Some(clamped_confidence);
            item.updated_at = now_secs;

            let keep_archived = item.status == ItemStatus::Archived || file.archived_at.is_some();
            if let Some(suggested) = suggested_filename
                && !keep_archived
                && item.kind != ItemKind::Bundle
            {
                file.suggested_filename = Some(suggested.to_owned());
            }

            if !item.pinned && !keep_archived {
                if clamped_confidence >= config.organizer.min_confidence_to_move {
                    item.status = ItemStatus::Cooling;
                    let delay =
                        i64::try_from(config.organizer.cooling_period_secs).unwrap_or(i64::MAX);
                    file.cooling_until = Some(now_secs.saturating_add(delay));
                } else {
                    item.status = ItemStatus::NeedsReview;
                    file.cooling_until = None;
                }
            } else if keep_archived {
                item.status = ItemStatus::Archived;
                file.cooling_until = None;
            }

            items::update(tx, &item)?;
            files::upsert(tx, &file)?;

            // Replace stale automated VLM tags while strictly preserving user/rule/extractor tags.
            let _ = tags::detach_by_source(tx, item_id, TagSource::Vlm)?;
            for raw_tag in vlm_tags {
                if let Ok(slug) = tags::normalize_slug(raw_tag) {
                    tags::attach(tx, item_id, &slug, TagSource::Vlm)?;
                }
            }
            Ok(())
        })?;

        build_item_detail(db.conn(), item_id)?
            .ok_or_else(|| CoreError::NotFound(format!("item {item_id}")))
    }

    /// Re-enqueues ONLY `gpu_vlm` jobs for existing images (skipping Tier 1 CPU/thumbnails/embeddings
    /// and strictly skipping `pinned = 1` items; existing `user` tags are preserved by `persist_vlm_triage`).
    pub fn enqueue_retriage(
        db: &mut Database,
        category_slug: Option<&str>,
        limit: usize,
        now_secs: i64,
    ) -> CoreResult<RetriageResponse> {
        Self::enqueue_retriage_filtered(db, category_slug, None, false, limit, now_secs)
    }

    /// Re-enqueues `gpu_vlm` jobs with optional `kind` (`"image"`, `"video"`, `"audio"`,
    /// `"bundle"`, or `"all"`) and `missing_summary` filters while strictly skipping `pinned = 1`
    /// items.
    pub fn enqueue_retriage_filtered(
        db: &mut Database,
        category_slug: Option<&str>,
        kind: Option<&str>,
        missing_summary: bool,
        limit: usize,
        now_secs: i64,
    ) -> CoreResult<RetriageResponse> {
        let effective_limit = limit.clamp(1, 500);
        let category_filter = category_slug
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let kind_clause = match kind
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            None | Some("image" | "images") => {
                " AND i.kind = 'file' AND f.is_sidecar_of IS NULL AND (LOWER(COALESCE(f.mime_type, '')) LIKE 'image/%' OR LOWER(COALESCE(f.ext, '')) IN ('png','jpg','jpeg','webp','gif','bmp','tif','tiff','avif'))"
            }
            Some("video" | "videos") => {
                " AND i.kind = 'file' AND f.is_sidecar_of IS NULL AND (LOWER(COALESCE(f.mime_type, '')) LIKE 'video/%' OR LOWER(COALESCE(f.ext, '')) IN ('mp4','mkv','webm','mov','avi','m4v','flv','wmv','ogv','ts'))"
            }
            Some("audio" | "audios") => {
                " AND i.kind = 'file' AND f.is_sidecar_of IS NULL AND (LOWER(COALESCE(f.mime_type, '')) LIKE 'audio/%' OR LOWER(COALESCE(f.ext, '')) IN ('mp3','wav','ogg','opus','m4a','flac','aac','wma'))"
            }
            Some("bundle" | "bundles") => " AND i.kind = 'bundle'",
            Some("all") => " AND i.kind IN ('file', 'bundle') AND f.is_sidecar_of IS NULL",
            Some(other) => {
                return Err(CoreError::Validation(format!(
                    "invalid retriage kind `{other}`; expected image, video, audio, bundle, or all"
                )));
            }
        };

        let (item_ids, skipped_pinned) = db.with_transaction(|tx| {
            let mut sql = String::from(
                "SELECT i.id, i.pinned
                 FROM items i
                 JOIN file_entries f ON f.item_id = i.id
                 WHERE i.status NOT IN ('duplicate', 'missing', 'ignored')",
            );
            sql.push_str(kind_clause);
            if missing_summary {
                sql.push_str(" AND TRIM(COALESCE(i.summary, '')) = ''");
            }
            let mut params_vec: Vec<rusqlite::types::Value> = Vec::new();
            if let Some(ref cat) = category_filter {
                sql.push_str(" AND i.category_slug = ?1");
                params_vec.push(rusqlite::types::Value::Text(cat.clone()));
            }
            sql.push_str(" ORDER BY i.updated_at ASC, i.id ASC");

            let mut stmt = tx.prepare(&sql)?;
            let rows = stmt
                .query_map(rusqlite::params_from_iter(params_vec), |row| {
                    Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)? != 0))
                })?
                .collect::<rusqlite::Result<Vec<_>>>()?;

            let mut enqueued_ids = Vec::new();
            let mut skipped_pinned = 0_usize;

            for (raw_id, pinned) in rows {
                if enqueued_ids.len() >= effective_limit {
                    break;
                }
                if pinned {
                    skipped_pinned += 1;
                    continue;
                }
                let Ok(item_id) = Uuid::parse_str(&raw_id) else {
                    continue;
                };
                // Avoid duplicate queued/running gpu_vlm job for the same item.
                let already_queued: Option<i64> = tx
                    .query_row(
                        "SELECT 1 FROM jobs WHERE item_id = ?1 AND kind = 'gpu_vlm' AND status IN ('queued', 'running') LIMIT 1",
                        rusqlite::params![raw_id],
                        |row| row.get(0),
                    )
                    .ok();
                if already_queued.is_some() {
                    continue;
                }
                tx.execute(
                    "INSERT INTO jobs (
                        item_id, kind, status, priority, attempts, max_attempts,
                        run_after, last_error, created_at, updated_at
                    ) VALUES (?1, 'gpu_vlm', 'queued', 10, 0, 3, ?2, NULL, ?2, ?2)
                    ON CONFLICT(item_id, kind) DO UPDATE SET
                        status = 'queued',
                        priority = MAX(jobs.priority, excluded.priority),
                        attempts = 0,
                        max_attempts = 3,
                        run_after = excluded.run_after,
                        last_error = NULL,
                        updated_at = excluded.updated_at",
                    rusqlite::params![raw_id, now_secs],
                )?;
                enqueued_ids.push(item_id);
            }

            Ok::<_, CoreError>((enqueued_ids, skipped_pinned))
        })?;

        Ok(RetriageResponse {
            enqueued: item_ids.len(),
            skipped_pinned,
            item_ids,
        })
    }

    /// Reverts a ledger batch (`batch_id`, latest active batch for `item_id`, or global `"last"`).
    #[allow(clippy::too_many_lines)]
    pub fn undo(
        db: &mut Database,
        config: &CasierConfig,
        guard: &SelfWriteGuard,
        req: &UndoRequest,
    ) -> CoreResult<UndoResponse> {
        let batch_id = resolve_undo_batch(db.conn(), req)?;
        let mut ops = ledger::list_by_batch(db.conn(), batch_id)?;
        ops.retain(|op| op.undone_at.is_none());
        if ops.is_empty() {
            return Err(CoreError::NotFound(format!(
                "no active operations remaining in batch {batch_id}"
            )));
        }

        ops.reverse();
        let now_secs = now_unix_secs();
        let mut reverted_ops = 0_usize;
        let mut affected_items = BTreeSet::new();

        for op in &ops {
            match op.op_kind {
                LedgerOpKind::SymlinkCreate => {
                    if let Some(ref sym_str) = op.symlink_path {
                        let sym_path = Path::new(sym_str);
                        let expected_target = op.dst_path.as_deref().map(Path::new);
                        let _ = remove_recent_symlink_if_matches(sym_path, expected_target, guard)?;
                        let _ = db.with_transaction(|tx| {
                            if files::get(tx, op.item_id)?.is_some() {
                                files::update_recent_symlink(tx, op.item_id, None)?;
                            }
                            Ok(())
                        });
                        affected_items.insert(op.item_id);
                        reverted_ops += 1;
                    }
                }
                LedgerOpKind::MoveRename
                | LedgerOpKind::QuarantineMove
                | LedgerOpKind::UserOverride => {
                    let (Some(src_str), Some(dst_str)) = (&op.src_path, &op.dst_path) else {
                        continue;
                    };
                    let current = Path::new(dst_str);
                    let restore_to = Path::new(src_str);
                    if !current.exists() {
                        return Err(CoreError::NotFound(format!(
                            "cannot undo op {}: missing current file {}",
                            op.id,
                            current.display()
                        )));
                    }
                    let is_bundle_op = op
                        .blake3_verified
                        .as_deref()
                        .is_some_and(is_bundle_manifest_hash)
                        || items::get(db.conn(), op.item_id)?
                            .is_some_and(|it| it.kind == ItemKind::Bundle);
                    if !is_bundle_op
                        && let Some(ref expected) = op.blake3_verified
                    {
                        let actual = hash_file_blake3(current)?;
                        if !actual.eq_ignore_ascii_case(expected) {
                            return Err(CoreError::Validation(format!(
                                "blake3 mismatch undoing op {}: expected {expected}, got {actual}",
                                op.id
                            )));
                        }
                    }
                    let allowed_root = restore_to.parent().ok_or_else(|| {
                        CoreError::SecurityViolation(format!(
                            "restore target has no parent directory: {}",
                            restore_to.display()
                        ))
                    })?;
                    let moved = if is_bundle_op {
                        atomic_move_dir_no_replace(
                            current,
                            restore_to,
                            allowed_root,
                            op.blake3_verified.as_deref().unwrap_or(""),
                            guard,
                        )?
                    } else {
                        atomic_move_no_replace(
                            current,
                            restore_to,
                            allowed_root,
                            op.blake3_verified.as_deref(),
                            guard,
                        )?
                    };
                    db.with_transaction(|tx| {
                        if let Some(mut entry) = files::get(tx, op.item_id)? {
                            entry.current_path = moved.dst_path.to_string_lossy().into_owned();
                            entry.dev_id = i64::try_from(moved.dev_id).ok();
                            entry.inode = i64::try_from(moved.inode).ok();
                            entry.archived_at = None;
                            entry.cooling_until = None;
                            files::upsert(tx, &entry)?;
                        }
                        if items::get(tx, op.item_id)?.is_some() {
                            items::set_status(tx, op.item_id, ItemStatus::NeedsReview, now_secs)?;
                        }
                        Ok(())
                    })?;
                    affected_items.insert(op.item_id);
                    reverted_ops += 1;
                }
            }
        }

        // Clear undo timestamp on the whole batch.
        let _ = config;
        db.with_transaction(|tx| {
            ledger::mark_batch_undone(tx, batch_id, now_secs)?;
            Ok(())
        })?;

        Ok(UndoResponse {
            batch_id,
            reverted_ops,
            affected_items: affected_items.into_iter().collect(),
        })
    }

    fn process_single_cooling_item(
        db: &mut Database,
        config: &CasierConfig,
        guard: &SelfWriteGuard,
        item_id: Uuid,
        now_secs: i64,
    ) -> CoreResult<Option<MoveResponse>> {
        let Some(item) = items::get(db.conn(), item_id)? else {
            return Ok(None);
        };
        let Some(file) = files::get(db.conn(), item_id)? else {
            return Ok(None);
        };
        let src_path = Path::new(&file.current_path);
        if !src_path.exists() {
            tracing::warn!(
                item_id = %item.id,
                path = %src_path.display(),
                "cooling source path missing on disk; marking item as missing"
            );
            mark_cooling_item_missing(db, item_id, now_secs)?;
            return Ok(None);
        }
        let blake3 = file.blake3.as_deref().unwrap_or_default();
        let is_bundle = item.kind == ItemKind::Bundle || is_bundle_manifest_hash(blake3);
        if is_bundle {
            // Trava 2 (/proc): defer move cleanly if any process of the current UID holds cwd/fd inside.
            let src_path = Path::new(&file.current_path);
            let holders = find_processes_using_dir(src_path);
            if !holders.is_empty() {
                tracing::info!(
                    item_id = %item.id,
                    path = %src_path.display(),
                    holders = ?holders,
                    "deferring bundle move because directory is currently in use"
                );
                let retry_at = now_secs.saturating_add(30);
                let _ = db.with_transaction(|tx| {
                    let mut updated = file.clone();
                    updated.cooling_until = Some(retry_at);
                    files::upsert(tx, &updated)
                });
                return Ok(None);
            }
        }
        let canonical_id = if is_bundle {
            None
        } else {
            duplicate_of_from_metadata(&item).or_else(|| {
                if blake3.is_empty() {
                    None
                } else {
                    files::find_canonical_by_blake3(db.conn(), blake3, Some(item.id))
                        .ok()
                        .flatten()
                        .map(|f| f.item_id)
                }
            })
        };

        if let Some(canon_id) = canonical_id {
            let moved = Self::quarantine_item(db, config, guard, item_id, canon_id, now_secs)?;
            return Ok(Some(moved));
        }
        let Some(cat_slug) = item.category_slug else {
            return Ok(None);
        };
        if find_category(config, &cat_slug).is_none() {
            return Ok(None);
        }
        let moved = Self::move_item_inner(
            db,
            config,
            guard,
            item_id,
            &cat_slug,
            None,
            LedgerOpKind::MoveRename,
            false,
            None,
            now_secs,
        )?;
        Ok(Some(moved))
    }

    fn quarantine_item(
        db: &mut Database,
        config: &CasierConfig,
        guard: &SelfWriteGuard,
        item_id: Uuid,
        canonical_id: Uuid,
        now_secs: i64,
    ) -> CoreResult<MoveResponse> {
        let file = files::get(db.conn(), item_id)?
            .ok_or_else(|| CoreError::NotFound(format!("file_entry {item_id}")))?;
        let canonical_file = files::get(db.conn(), canonical_id)?
            .ok_or_else(|| CoreError::NotFound(format!("canonical file_entry {canonical_id}")))?;
        let src_path = PathBuf::from(&file.current_path);
        let blake3 = match file.blake3 {
            Some(ref h) => h.clone(),
            None => hash_file_blake3(&src_path)?,
        };
        let dst_path = quarantine_dest_path(
            &config.paths.quarantine_dir,
            &blake3,
            &file.original_filename,
        );
        let move_res = atomic_move_no_replace(
            &src_path,
            &dst_path,
            &config.paths.quarantine_dir,
            Some(&blake3),
            guard,
        )?;

        let canonical_target = PathBuf::from(&canonical_file.current_path);
        let sym_outcome = if canonical_target.exists() {
            Some(create_or_retarget_recent_symlink(
                &config.paths.recent_symlinks_dir,
                &canonical_target,
                &file.original_filename,
                &blake3,
                guard,
            )?)
        } else {
            None
        };

        let batch_id = Uuid::now_v7();
        let moved_ops: Vec<LedgerOp> = db.with_transaction(|tx| {
            let mut updated_entry = file.clone();
            updated_entry.current_path = move_res.dst_path.to_string_lossy().into_owned();
            updated_entry.blake3 = Some(move_res.blake3_verified.clone());
            updated_entry.dev_id = i64::try_from(move_res.dev_id).ok();
            updated_entry.inode = i64::try_from(move_res.inode).ok();
            updated_entry.cooling_until = None;
            updated_entry.archived_at = Some(now_secs);
            updated_entry.recent_symlink_path = sym_outcome
                .as_ref()
                .map(|s| s.symlink_path.to_string_lossy().into_owned());
            files::upsert(tx, &updated_entry)?;
            items::set_status(tx, item_id, ItemStatus::Duplicate, now_secs)?;

            let mut ops = vec![NewLedgerOp {
                batch_id,
                item_id,
                op_kind: LedgerOpKind::QuarantineMove,
                src_path: Some(move_res.src_path.to_string_lossy().into_owned()),
                dst_path: Some(move_res.dst_path.to_string_lossy().into_owned()),
                symlink_path: None,
                blake3_verified: Some(move_res.blake3_verified.clone()),
                created_at: now_secs,
            }];
            if let Some(ref sym) = sym_outcome
                && !sym.reused
            {
                ops.push(NewLedgerOp {
                    batch_id,
                    item_id,
                    op_kind: LedgerOpKind::SymlinkCreate,
                    src_path: None,
                    dst_path: Some(sym.target_path.to_string_lossy().into_owned()),
                    symlink_path: Some(sym.symlink_path.to_string_lossy().into_owned()),
                    blake3_verified: None,
                    created_at: now_secs,
                });
            }
            ledger::record_batch(tx, &ops)
        })?;

        let detail = build_item_detail(db.conn(), item_id)?
            .ok_or_else(|| CoreError::NotFound(format!("item {item_id}")))?;
        Ok(MoveResponse {
            batch_id: batch_id.to_string(),
            moved: moved_ops,
            item: detail,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn move_item_inner(
        db: &mut Database,
        config: &CasierConfig,
        guard: &SelfWriteGuard,
        item_id: Uuid,
        category_slug: &str,
        new_stem: Option<&str>,
        op_kind: LedgerOpKind,
        record_feedback: bool,
        feedback_embed_f16: Option<Vec<u8>>,
        now_secs: i64,
    ) -> CoreResult<MoveResponse> {
        let cat = find_category(config, category_slug).ok_or_else(|| {
            CoreError::Validation(format!("unknown category slug: {category_slug}"))
        })?;
        let item = items::get(db.conn(), item_id)?
            .ok_or_else(|| CoreError::NotFound(format!("item {item_id}")))?;
        let file = files::get(db.conn(), item_id)?
            .ok_or_else(|| CoreError::NotFound(format!("file_entry {item_id}")))?;

        let dest_dir = cat.resolved_dir(&config.paths.library_dir);
        let allowed_root = if cat.path_override.is_some() {
            dest_dir.as_path()
        } else {
            config.paths.library_dir.as_path()
        };

        let src_path = PathBuf::from(&file.current_path);
        let is_bundle = item.kind == ItemKind::Bundle;
        let blake3 = match file.blake3 {
            Some(ref h) => h.clone(),
            None if is_bundle => scan_bundle_metadata(&src_path)?.manifest_hash,
            None => hash_file_blake3(&src_path)?,
        };
        let (dst_path, primary_name_final, primary_move, sidecar_moves) = if is_bundle {
            let orig_folder = src_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(&file.original_filename)
                .to_owned();
            let dst = resolve_non_colliding_dir_path(&dest_dir, &orig_folder, &blake3);
            let final_name = dst
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(&orig_folder)
                .to_owned();
            let mv =
                atomic_move_dir_no_replace(&src_path, &dst, allowed_root, &blake3, guard)?;
            (dst, final_name, mv, Vec::new())
        } else {
            let stem = chosen_stem(&file, new_stem, config.organizer.rename_generic_only);
            let dst = resolve_non_colliding_path(&dest_dir, &stem, file.ext.as_deref(), &blake3);
            let primary_stem_final = dst
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or(&stem)
                .to_owned();
            let final_name = dst
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("unnamed")
                .to_owned();
            let sidecar_entries = collect_sidecar_entries(db.conn(), &file, &src_path)?;
            let mv =
                atomic_move_no_replace(&src_path, &dst, allowed_root, Some(&blake3), guard)?;
            let sc_moves = move_sidecars_or_rollback(
                sidecar_entries,
                &mv,
                &dest_dir,
                &src_path,
                allowed_root,
                &primary_stem_final,
                &final_name,
                &blake3,
                guard,
            )?;
            (dst, final_name, mv, sc_moves)
        };
        let _ = &dst_path;

        let sym_outcome = create_or_retarget_recent_symlink(
            &config.paths.recent_symlinks_dir,
            &primary_move.dst_path,
            &primary_name_final,
            &primary_move.blake3_verified,
            guard,
        )?;

        let batch_id = Uuid::now_v7();
        let moved_ops = persist_move_transaction(
            db,
            PersistMoveCtx {
                batch_id,
                item: &item,
                file: &file,
                primary_move: &primary_move,
                sidecar_moves: &sidecar_moves,
                sym_outcome: &sym_outcome,
                category_slug,
                primary_name_final: &primary_name_final,
                op_kind,
                record_feedback,
                feedback_embed_f16,
                has_explicit_stem: new_stem.is_some(),
                now_secs,
            },
        )?;

        let detail = build_item_detail(db.conn(), item_id)?
            .ok_or_else(|| CoreError::NotFound(format!("item {item_id}")))?;
        Ok(MoveResponse {
            batch_id: batch_id.to_string(),
            moved: moved_ops,
            item: detail,
        })
    }
}

fn mark_cooling_item_missing(db: &mut Database, item_id: Uuid, now_secs: i64) -> CoreResult<()> {
    db.with_transaction(|tx| {
        if let Some(mut entry) = files::get(tx, item_id)? {
            entry.cooling_until = None;
            files::upsert(tx, &entry)?;
        }
        if items::get(tx, item_id)?.is_some() {
            items::set_status(tx, item_id, ItemStatus::Missing, now_secs)?;
        }
        Ok(())
    })
}

/// Returns `true` if `path` is ignored by `ignore_globs`, internal temp prefix,
/// `recent_symlinks_dir`, or resides inside a subdirectory of `downloads_dir`.
#[must_use]
pub fn is_ignored_path(path: &Path, config: &CasierConfig) -> bool {
    if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
        if name.starts_with(".casier-tmp-") || name.starts_with(".casier-lnk-") {
            return true;
        }
        if compile_ignore_globs(&config.organizer.ignore_globs)
            .is_some_and(|globset| globset.is_match(name))
        {
            return true;
        }
    }

    if path.starts_with(&config.paths.recent_symlinks_dir) {
        return true;
    }

    if path
        .strip_prefix(&config.paths.downloads_dir)
        .is_ok_and(|rel| rel.components().count() > 1)
    {
        return true;
    }

    false
}

/// Assembles a full [`ItemDetail`] view from SQLite repositories.
pub fn build_item_detail(conn: &Connection, item_id: Uuid) -> CoreResult<Option<ItemDetail>> {
    let Some(item) = items::get(conn, item_id)? else {
        return Ok(None);
    };
    let file = files::get(conn, item_id)?;
    let event = events::get(conn, item_id)?;
    let tag_assignments = tags::list_for_item(conn, item_id)?;
    let mut vec_meta = Vec::new();
    for rec in vectors::get_by_item_space(conn, item_id, VectorSpace::VisualSiglip2)? {
        vec_meta.push(rec.meta());
    }
    for rec in vectors::get_by_item_space(conn, item_id, VectorSpace::TextE5)? {
        vec_meta.push(rec.meta());
    }
    let rels = relations::list_for_item(conn, item_id)?;
    let ops = ledger::list_by_item(conn, item_id)?;
    let sidecars = if file.is_some() {
        files::list_sidecars_for_item(conn, item_id)?
    } else {
        Vec::new()
    };

    let bmeta = bundle_meta_from_json(&item.metadata_json);
    let vlm_job_status: Option<JobStatus> =
        jobs::get_by_item_and_kind(conn, item_id, JobKind::GpuVlm)?.map(|j| j.status);
    let faces = crate::db::repos::people::list_faces_for_item(conn, item_id)?;
    Ok(Some(ItemDetail {
        transcript_source: item.transcript_source,
        transcript_lang: item.transcript_lang.clone(),
        bundle_file_count: bmeta.file_count,
        bundle_total_bytes: bmeta.total_bytes,
        bundle_archetype: bmeta.archetype,
        vlm_job_status,
        faces,
        item,
        file,
        event,
        tags: tag_assignments,
        vectors: vec_meta,
        relations: rels,
        ledger_ops: ops,
        sidecars,
    }))
}

fn compile_ignore_globs(patterns: &[String]) -> Option<GlobSet> {
    let mut builder = GlobSetBuilder::new();
    for pat in patterns {
        if let Ok(glob) = Glob::new(pat) {
            builder.add(glob);
        }
    }
    builder.build().ok()
}

fn find_category<'a>(config: &'a CasierConfig, slug: &str) -> Option<&'a CategoryConfig> {
    config.categories.iter().find(|c| c.slug == slug)
}

fn classify_deterministic_category<'a>(
    ext: Option<&str>,
    config: &'a CasierConfig,
) -> Option<&'a CategoryConfig> {
    let ext = ext?.to_ascii_lowercase();
    config
        .categories
        .iter()
        .find(|cat| cat.deterministic_exts.iter().any(|e| e == &ext))
}

fn duplicate_of_from_metadata(item: &Item) -> Option<Uuid> {
    item.metadata_json
        .get("duplicate_of")
        .and_then(serde_json::Value::as_str)
        .and_then(|raw| Uuid::parse_str(raw).ok())
}

fn quarantine_dest_path(quarantine_dir: &Path, blake3: &str, filename: &str) -> PathBuf {
    let shard: String = blake3.chars().take(2).collect();
    let shard_dir = if shard.is_empty() { "00" } else { &shard };
    let bucket_dir = quarantine_dir.join(shard_dir).join(blake3);
    let p = Path::new(filename);
    let stem = p
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("duplicate");
    let ext = p.extension().and_then(|e| e.to_str());
    resolve_non_colliding_path(&bucket_dir, stem, ext, blake3)
}

fn chosen_stem(file: &FileEntry, explicit_stem: Option<&str>, rename_generic_only: bool) -> String {
    if let Some(stem) = explicit_stem {
        return stem.to_owned();
    }
    if let Some(ref suggested) = file.suggested_filename
        && (!rename_generic_only || is_generic_filename(&file.original_filename))
    {
        return Path::new(suggested)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(suggested)
            .to_owned();
    }
    Path::new(&file.original_filename)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("unnamed")
        .to_owned()
}

fn resolve_sidecar_links(
    conn: &Connection,
    path: &Path,
) -> CoreResult<(Option<Uuid>, Option<Uuid>, Vec<PathBuf>)> {
    if is_sidecar_path(path) {
        if let Some(primary_path) = find_primary_for_sidecar(path)? {
            let primary_str = primary_path.to_string_lossy().into_owned();
            if let Some(primary_entry) = files::find_by_current_path(conn, &primary_str)? {
                let gid = primary_entry.group_id.unwrap_or_else(Uuid::now_v7);
                return Ok((Some(gid), Some(primary_entry.item_id), Vec::new()));
            }
        }
        return Ok((None, None, Vec::new()));
    }

    let sidecars = group_sidecars_in_dir(path)?;
    if sidecars.is_empty() {
        Ok((None, None, Vec::new()))
    } else {
        Ok((Some(Uuid::now_v7()), None, sidecars))
    }
}

fn inspect_untracked_sidecars(
    conn: &Connection,
    paths: &[PathBuf],
) -> CoreResult<Vec<FileInspection>> {
    let mut out = Vec::new();
    for sc in paths {
        let sc_str = sc.to_string_lossy().into_owned();
        if files::find_by_current_path(conn, &sc_str)?.is_some() {
            continue;
        }
        if let Ok(insp) = inspect_file(sc) {
            out.push(insp);
        }
    }
    Ok(out)
}

fn insert_sidecar_record(
    conn: &Connection,
    primary_id: Uuid,
    group_id: Uuid,
    sc: &FileInspection,
    category_slug: Option<&str>,
    now_secs: i64,
) -> CoreResult<()> {
    let item = Item {
        id: Uuid::now_v7(),
        kind: ItemKind::File,
        status: ItemStatus::Cooling,
        title: sc.original_filename.clone(),
        summary: String::new(),
        body_text: String::new(),
        origin_url: sc.origin_url.clone(),
        referrer_url: sc.referrer_url.clone(),
        origin_domain: sc.origin_domain.clone(),
        category_slug: category_slug.map(str::to_owned),
        ai_confidence: None,
        pinned: false,
        metadata_json: json!({ "sidecar_of": primary_id.to_string() }),
        created_at: now_secs,
        updated_at: now_secs,
        mirror_md_path: None,
        transcript_source: None,
        transcript_lang: None,
    };
    let entry = FileEntry {
        item_id: item.id,
        group_id: Some(group_id),
        is_sidecar_of: Some(primary_id),
        original_filename: sc.original_filename.clone(),
        suggested_filename: None,
        current_path: sc.path.to_string_lossy().into_owned(),
        recent_symlink_path: None,
        mirror_md_path: None,
        mime_type: sc.mime_type.clone(),
        ext: sc.ext.clone(),
        size_bytes: i64::try_from(sc.size_bytes).unwrap_or(i64::MAX),
        blake3: Some(sc.blake3.clone()),
        phash: None,
        dev_id: i64::try_from(sc.dev_id).ok(),
        inode: i64::try_from(sc.inode).ok(),
        thumb_key: None,
        cooling_until: None,
        archived_at: None,
    };
    items::insert(conn, &item)?;
    files::upsert(conn, &entry)?;
    Ok(())
}

struct PreparedIngest {
    item: Item,
    file_entry: FileEntry,
    duplicate_of: Option<Uuid>,
    group_id: Option<Uuid>,
    is_sidecar_of: Option<Uuid>,
    sidecar_paths: Vec<PathBuf>,
}

struct SidecarCandidate {
    item_id: Option<Uuid>,
    path: PathBuf,
    expected_blake3: Option<String>,
}

struct PersistMoveCtx<'a> {
    batch_id: Uuid,
    item: &'a Item,
    file: &'a FileEntry,
    primary_move: &'a crate::fs::mover::MoveResult,
    sidecar_moves: &'a [(Option<Uuid>, crate::fs::mover::MoveResult)],
    sym_outcome: &'a crate::fs::symlinks::SymlinkOutcome,
    category_slug: &'a str,
    primary_name_final: &'a str,
    op_kind: LedgerOpKind,
    record_feedback: bool,
    feedback_embed_f16: Option<Vec<u8>>,
    has_explicit_stem: bool,
    now_secs: i64,
}

fn resolve_ingest_origin(
    inspection: &FileInspection,
    opts: &IngestOptions,
) -> (Option<String>, Option<String>, Option<String>) {
    let origin_url = opts
        .origin_url
        .as_deref()
        .and_then(redact_url)
        .or_else(|| inspection.origin_url.clone());
    let referrer_url = opts
        .referrer_url
        .as_deref()
        .and_then(redact_url)
        .or_else(|| inspection.referrer_url.clone());
    let origin_domain = origin_url
        .as_deref()
        .and_then(extract_origin_domain)
        .or_else(|| referrer_url.as_deref().and_then(extract_origin_domain))
        .or_else(|| inspection.origin_domain.clone());
    (origin_url, referrer_url, origin_domain)
}

fn prepare_ingest(
    conn: &Connection,
    config: &CasierConfig,
    path: &Path,
    path_str: &str,
    now: bool,
    opts: &IngestOptions,
    now_secs: i64,
) -> CoreResult<PreparedIngest> {
    let inspection = inspect_file(path)?;
    let (origin_url, referrer_url, origin_domain) = resolve_ingest_origin(&inspection, opts);

    let (group_id, is_sidecar_of, sidecar_paths) = resolve_sidecar_links(conn, path)?;
    let canonical = if is_sidecar_of.is_some() {
        None
    } else {
        files::find_canonical_by_blake3(conn, &inspection.blake3, None)?
    };
    let duplicate_of = canonical.as_ref().map(|entry| entry.item_id);

    let category_slug = if let Some(ref canon) = canonical {
        items::get(conn, canon.item_id)?.and_then(|i| i.category_slug)
    } else if let Some(ref explicit) = opts.category_slug {
        if find_category(config, explicit).is_none() {
            return Err(CoreError::Validation(format!(
                "unknown category slug: {explicit}"
            )));
        }
        Some(explicit.clone())
    } else {
        classify_deterministic_category(inspection.ext.as_deref(), config)
            .map(|cat| cat.slug.clone())
    };

    let status = if duplicate_of.is_some() || category_slug.is_some() {
        ItemStatus::Cooling
    } else {
        ItemStatus::QueuedVlm
    };
    let cooling_until = if status == ItemStatus::Cooling && is_sidecar_of.is_none() {
        let delay = if now {
            0
        } else {
            i64::try_from(config.organizer.cooling_period_secs).unwrap_or(i64::MAX)
        };
        Some(now_secs.saturating_add(delay))
    } else {
        None
    };
    let metadata_json = match duplicate_of {
        Some(canon_id) => json!({ "duplicate_of": canon_id.to_string() }),
        None => json!({}),
    };

    let item = Item {
        id: Uuid::now_v7(),
        kind: ItemKind::File,
        status,
        title: inspection.original_filename.clone(),
        summary: String::new(),
        body_text: String::new(),
        origin_url,
        referrer_url,
        origin_domain,
        category_slug,
        ai_confidence: duplicate_of.map(|_| 1.0_f32),
        pinned: false,
        metadata_json,
        created_at: now_secs,
        updated_at: now_secs,
        mirror_md_path: None,
        transcript_source: None,
        transcript_lang: None,
    };
    let file_entry = FileEntry {
        item_id: item.id,
        group_id,
        is_sidecar_of,
        original_filename: inspection.original_filename,
        suggested_filename: opts.suggested_filename.clone(),
        current_path: path_str.to_owned(),
        recent_symlink_path: None,
        mirror_md_path: None,
        mime_type: inspection.mime_type,
        ext: inspection.ext,
        size_bytes: i64::try_from(inspection.size_bytes).unwrap_or(i64::MAX),
        blake3: Some(inspection.blake3),
        phash: None,
        dev_id: i64::try_from(inspection.dev_id).ok(),
        inode: i64::try_from(inspection.inode).ok(),
        thumb_key: None,
        cooling_until,
        archived_at: None,
    };

    Ok(PreparedIngest {
        item,
        file_entry,
        duplicate_of,
        group_id,
        is_sidecar_of,
        sidecar_paths,
    })
}

#[allow(clippy::too_many_arguments)]
fn move_sidecars_or_rollback(
    sidecar_entries: Vec<SidecarCandidate>,
    primary_move: &crate::fs::mover::MoveResult,
    dest_dir: &Path,
    src_path: &Path,
    allowed_root: &Path,
    primary_stem_final: &str,
    primary_name_final: &str,
    fallback_blake3: &str,
    guard: &SelfWriteGuard,
) -> CoreResult<Vec<(Option<Uuid>, crate::fs::mover::MoveResult)>> {
    let mut sidecar_moves: Vec<(Option<Uuid>, crate::fs::mover::MoveResult)> = Vec::new();
    for sc in sidecar_entries {
        let sc_dst = build_sidecar_destination(
            dest_dir,
            src_path,
            &sc.path,
            primary_stem_final,
            primary_name_final,
            sc.expected_blake3.as_deref().unwrap_or(fallback_blake3),
        );
        match atomic_move_no_replace(
            &sc.path,
            &sc_dst,
            allowed_root,
            sc.expected_blake3.as_deref(),
            guard,
        ) {
            Ok(res) => sidecar_moves.push((sc.item_id, res)),
            Err(err) => {
                // Best-effort rollback on partial sidecar failure.
                for (_, prev) in sidecar_moves.into_iter().rev() {
                    if let Some(p) = prev.src_path.parent() {
                        let _ = atomic_move_no_replace(
                            &prev.dst_path,
                            &prev.src_path,
                            p,
                            Some(&prev.blake3_verified),
                            guard,
                        );
                    }
                }
                if let Some(p) = primary_move.src_path.parent() {
                    let _ = atomic_move_no_replace(
                        &primary_move.dst_path,
                        &primary_move.src_path,
                        p,
                        Some(&primary_move.blake3_verified),
                        guard,
                    );
                }
                return Err(err);
            }
        }
    }
    Ok(sidecar_moves)
}

fn persist_move_transaction(
    db: &mut Database,
    ctx: PersistMoveCtx<'_>,
) -> CoreResult<Vec<LedgerOp>> {
    let item_id = ctx.item.id;
    db.with_transaction(|tx| {
        let mut updated_file = ctx.file.clone();
        updated_file.current_path = ctx.primary_move.dst_path.to_string_lossy().into_owned();
        updated_file.blake3 = Some(ctx.primary_move.blake3_verified.clone());
        updated_file.dev_id = i64::try_from(ctx.primary_move.dev_id).ok();
        updated_file.inode = i64::try_from(ctx.primary_move.inode).ok();
        updated_file.cooling_until = None;
        updated_file.archived_at = Some(ctx.now_secs);
        updated_file.recent_symlink_path =
            Some(ctx.sym_outcome.symlink_path.to_string_lossy().into_owned());
        files::upsert(tx, &updated_file)?;

        let mut updated_item = ctx.item.clone();
        updated_item.status = ItemStatus::Archived;
        updated_item.category_slug = Some(ctx.category_slug.to_owned());
        updated_item.updated_at = ctx.now_secs;
        items::update(tx, &updated_item)?;

        let mut ledger_inputs = vec![NewLedgerOp {
            batch_id: ctx.batch_id,
            item_id,
            op_kind: ctx.op_kind,
            src_path: Some(ctx.primary_move.src_path.to_string_lossy().into_owned()),
            dst_path: Some(ctx.primary_move.dst_path.to_string_lossy().into_owned()),
            symlink_path: None,
            blake3_verified: Some(ctx.primary_move.blake3_verified.clone()),
            created_at: ctx.now_secs,
        }];

        for (sc_id_opt, sc_move) in ctx.sidecar_moves {
            let target_id = sc_id_opt.unwrap_or(item_id);
            if let Some(sc_id) = sc_id_opt {
                if let Some(mut sc_entry) = files::get(tx, *sc_id)? {
                    sc_entry.current_path = sc_move.dst_path.to_string_lossy().into_owned();
                    sc_entry.blake3 = Some(sc_move.blake3_verified.clone());
                    sc_entry.dev_id = i64::try_from(sc_move.dev_id).ok();
                    sc_entry.inode = i64::try_from(sc_move.inode).ok();
                    sc_entry.cooling_until = None;
                    sc_entry.archived_at = Some(ctx.now_secs);
                    files::upsert(tx, &sc_entry)?;
                }
                if let Some(mut sc_item) = items::get(tx, *sc_id)? {
                    sc_item.status = ItemStatus::Archived;
                    sc_item.category_slug = Some(ctx.category_slug.to_owned());
                    sc_item.updated_at = ctx.now_secs;
                    items::update(tx, &sc_item)?;
                }
            }
            ledger_inputs.push(NewLedgerOp {
                batch_id: ctx.batch_id,
                item_id: target_id,
                op_kind: ctx.op_kind,
                src_path: Some(sc_move.src_path.to_string_lossy().into_owned()),
                dst_path: Some(sc_move.dst_path.to_string_lossy().into_owned()),
                symlink_path: None,
                blake3_verified: Some(sc_move.blake3_verified.clone()),
                created_at: ctx.now_secs,
            });
        }

        if !ctx.sym_outcome.reused {
            ledger_inputs.push(NewLedgerOp {
                batch_id: ctx.batch_id,
                item_id,
                op_kind: LedgerOpKind::SymlinkCreate,
                src_path: None,
                dst_path: Some(ctx.sym_outcome.target_path.to_string_lossy().into_owned()),
                symlink_path: Some(ctx.sym_outcome.symlink_path.to_string_lossy().into_owned()),
                blake3_verified: None,
                created_at: ctx.now_secs,
            });
        }

        if ctx.record_feedback {
            feedback::record(
                tx,
                &NewRoutingFeedback {
                    item_id: Some(item_id),
                    original_filename: Some(ctx.file.original_filename.clone()),
                    mime_type: ctx.file.mime_type.clone(),
                    origin_domain: ctx.item.origin_domain.clone(),
                    summary_snippet: (!ctx.item.summary.is_empty())
                        .then(|| ctx.item.summary.clone()),
                    predicted_category: ctx.item.category_slug.clone(),
                    chosen_category: ctx.category_slug.to_owned(),
                    chosen_filename: ctx
                        .has_explicit_stem
                        .then(|| ctx.primary_name_final.to_owned()),
                    embed_f16: ctx.feedback_embed_f16,
                    created_at: ctx.now_secs,
                },
            )?;
        }

        ledger::record_batch(tx, &ledger_inputs)
    })
}

fn collect_sidecar_paths(
    conn: &Connection,
    file: &FileEntry,
    src_path: &Path,
) -> CoreResult<Vec<PathBuf>> {
    Ok(collect_sidecar_entries(conn, file, src_path)?
        .into_iter()
        .map(|c| c.path)
        .collect())
}

fn collect_sidecar_entries(
    conn: &Connection,
    file: &FileEntry,
    src_path: &Path,
) -> CoreResult<Vec<SidecarCandidate>> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();

    if let Some(gid) = file.group_id {
        for member in files::list_by_group(conn, gid)? {
            if member.is_sidecar_of == Some(file.item_id) {
                let p = PathBuf::from(&member.current_path);
                if p.exists() && seen.insert(p.clone()) {
                    out.push(SidecarCandidate {
                        item_id: Some(member.item_id),
                        path: p,
                        expected_blake3: member.blake3,
                    });
                }
            }
        }
    }

    for sc_path in group_sidecars_in_dir(src_path)? {
        if seen.insert(sc_path.clone()) {
            let tracked = files::find_by_current_path(conn, &sc_path.to_string_lossy())?;
            let (item_id, expected_blake3) = match tracked {
                Some(entry) => (Some(entry.item_id), entry.blake3),
                None => (None, None),
            };
            out.push(SidecarCandidate {
                item_id,
                path: sc_path,
                expected_blake3,
            });
        }
    }

    Ok(out)
}

fn build_sidecar_destination(
    dest_dir: &Path,
    primary_src: &Path,
    sidecar_src: &Path,
    primary_stem_final: &str,
    primary_name_final: &str,
    blake3: &str,
) -> PathBuf {
    let sidecar_name = sidecar_src
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("sidecar");
    let primary_name = primary_src
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("");
    let primary_stem = primary_src
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(primary_name);

    let mapped_name = if let Some(rest) = sidecar_name.strip_prefix(primary_name) {
        format!("{primary_name_final}{rest}")
    } else if let Some(rest) = sidecar_name.strip_prefix(primary_stem) {
        format!("{primary_stem_final}{rest}")
    } else {
        sidecar_name.to_owned()
    };

    let candidate = dest_dir.join(&mapped_name);
    if std::fs::symlink_metadata(&candidate).is_err() {
        return candidate;
    }

    let p = Path::new(&mapped_name);
    let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("sidecar");
    let ext = p.extension().and_then(|e| e.to_str());
    resolve_non_colliding_path(dest_dir, stem, ext, blake3)
}

fn resolve_undo_batch(conn: &Connection, req: &UndoRequest) -> CoreResult<Uuid> {
    if let Some(batch_id) = req.batch_id {
        return Ok(batch_id);
    }
    if let Some(item_id) = req.item_id {
        let ops = ledger::list_by_item(conn, item_id)?;
        return ops
            .into_iter()
            .find(|op| op.undone_at.is_none())
            .map(|op| op.batch_id)
            .ok_or_else(|| {
                CoreError::NotFound(format!("no active ledger batch for item {item_id}"))
            });
    }
    ledger::last_active_batch(conn)?
        .ok_or_else(|| CoreError::NotFound("no active ledger batch to undo".to_owned()))
}

fn enqueue_tier_jobs(
    tx: &Connection,
    prepared: &PreparedIngest,
    config: &CasierConfig,
    now_secs: i64,
) -> CoreResult<()> {
    let item_id = prepared.item.id;
    let is_duplicate = prepared.duplicate_of.is_some();
    let is_primary = prepared.is_sidecar_of.is_none();

    let enqueue_one = |kind: JobKind, priority: i64| -> CoreResult<()> {
        jobs::enqueue(
            tx,
            &EnqueueJob {
                item_id,
                kind,
                priority,
                max_attempts: 5,
                run_after: now_secs,
            },
            now_secs,
        )?;
        Ok(())
    };

    // Duplicates skip expensive OCR/embedding work; only lightweight extraction is queued.
    enqueue_one(JobKind::CpuExtract, 10)?;
    if !is_duplicate && is_primary {
        if config.ai_cpu.ocr.enabled
            && is_ocr_eligible(
                prepared.file_entry.mime_type.as_deref(),
                prepared.file_entry.ext.as_deref(),
            )
        {
            enqueue_one(JobKind::CpuOcr, 5)?;
        }
        enqueue_one(JobKind::CpuEmbed, 2)?;
        if prepared.item.status == ItemStatus::QueuedVlm {
            enqueue_one(JobKind::GpuVlm, 0)?;
        }
    }
    Ok(())
}

fn is_ocr_eligible(mime_type: Option<&str>, ext: Option<&str>) -> bool {
    if mime_type.is_some_and(|mime| {
        mime == "application/pdf" || (mime.starts_with("image/") && mime != "image/svg+xml")
    }) {
        return true;
    }
    ext.is_some_and(|e| {
        matches!(
            e.to_ascii_lowercase().as_str(),
            "png" | "jpg" | "jpeg" | "webp" | "bmp" | "tif" | "tiff" | "gif" | "pdf"
        )
    })
}
