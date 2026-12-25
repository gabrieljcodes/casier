use std::collections::HashMap;
use std::convert::Infallible;
use std::io::ErrorKind;
use std::path::{Component, Path};
use std::sync::PoisonError;
use std::sync::atomic::Ordering;
use std::time::Duration;

use axum::extract::rejection::{JsonRejection, QueryRejection};
use axum::extract::{Path as AxumPath, Query, Request, State};
use axum::middleware::{self, Next};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, patch, post, put};
use axum::{Json, Router};
use casier_core::CoreError;
use casier_core::ai::f32_to_f16_le_bytes;
use casier_core::db::repos::items::{ItemCursor, ItemListFilter};
use casier_core::db::repos::{files, items, jobs, people, tags};
use casier_core::extract::bundle::{list_bundle_children, resolve_contained_bundle_child};
use casier_core::extract::faces::{is_safe_face_crop_key, should_skip_illustrated};
use casier_core::extract::pdf::render_pdf_cover;
use casier_core::extract::thumb::{
    DEFAULT_PREVIEW_MAX_EDGE, MAX_PREVIEW_EDGE, encode_webp_preview, load_bounded_image,
};
use casier_core::extract::video::extract_video_keyframes;
use casier_core::fs::naming::validate_within_root;
use casier_core::fs::pipeline::{IngestOptions, OrganizerService, build_item_detail};
use casier_core::gpu::OpenAiVlmClient;
use casier_core::inbox::{extract_url, persist_inbox_item, resolve_inbox_url};
use casier_core::models::list_model_status;
use casier_core::search::rrf::{
    SimilarFilter, find_similar_to_image, find_similar_with_filters, hybrid_search,
};
use casier_protocol::api::{
    ApiError, BundleChildPreviewQuery, BundleChildrenQuery, BundleChildrenResponse, CategoryMeta,
    ConfigResponse, DryRunResponse, ErrorCode, FacesScanRequest, FacesScanResponse,
    GpuActionResponse, InboxRequest, InboxResponse, IngestRequest, IngestResponse, ItemDetail,
    ItemSort, ItemSummary, ListItemsQuery, ListItemsResponse, ListPeopleQuery, ListPeopleResponse,
    ListView, MergePeopleRequest, MergePeopleResponse, MetaResponse, ModelStatusResponse,
    MoveRequest, MoveResponse, PatchConfigRequest, PatchPersonRequest, PersonSummary, PinRequest,
    PinResponse, ProfileSummaryDto, RetriageRequest, RetriageResponse, SearchQuery, SearchResponse,
    SimilarFileRequest, SimilarQuery, SseEvent, StatusResponse, TagMeta, TestProfileRequest,
    TestProfileResponse, UndoRequest, UndoResponse, UpsertProfileRequest, ViewCounts,
};
use casier_protocol::config::{VlmProfile, VlmProfileKind, expand_path};
use casier_protocol::domain::{GpuState, ItemKind, ItemStatus, JobKind, JobStatus, SearchMode};
use chrono::Utc;
use futures_util::stream::{self, Stream, StreamExt};
use http::{StatusCode, header};
use tokio_stream::wrappers::BroadcastStream;
use tokio_stream::wrappers::errors::BroadcastStreamRecvError;
use uuid::Uuid;

use crate::error::DaemonError;
use crate::state::{AppState, constant_time_eq, now_unix_secs};

const DEFAULT_LIST_LIMIT: usize = 50;
const MAX_QUERY_LIMIT: usize = 500;
const SSE_KEEP_ALIVE_SECS: u64 = 15;

/// Builds the pure domain Axum router mounted on the owner-only `0600` Unix Domain Socket.
pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/v1/status", get(get_status))
        .route("/v1/meta", get(get_meta))
        .route("/v1/config", get(get_config).patch(patch_config))
        .route("/v1/config/profiles", post(create_profile))
        .route("/v1/config/profiles/test", post(test_profile))
        .route(
            "/v1/config/profiles/{id}",
            put(update_profile).delete(delete_profile),
        )
        .route("/v1/retriage", post(retriage_items))
        .route("/v1/search", get(search_items))
        .route("/v1/search/similar/{id}", post(search_similar_item))
        .route("/v1/search/similar-file", post(search_similar_file))
        .route("/v1/gpu/drain", post(gpu_drain))
        .route("/v1/gpu/evict", post(gpu_evict))
        .route("/v1/models", get(get_models))
        .route("/v1/thumbs/{id}", get(get_thumb))
        .route("/v1/items/{id}/preview", get(get_item_preview))
        .route("/v1/items/{id}/children", get(get_bundle_children))
        .route("/v1/items/{id}/child-preview", get(get_bundle_child_preview))
        .route("/v1/inbox", post(capture_inbox))
        .route("/v1/items", get(list_items))
        .route("/v1/items/{id}", get(get_item))
        .route("/v1/items/{id}/transcribe", post(transcribe_item))
        .route("/v1/ingest", post(ingest_file))
        .route("/v1/dry-run", get(get_dry_run))
        .route("/v1/items/{id}/move", post(move_item))
        .route("/v1/items/{id}/pin", post(pin_item))
        .route("/v1/people", get(list_people))
        .route("/v1/people/{id}", patch(patch_person))
        .route("/v1/people/merge", post(merge_people))
        .route("/v1/faces/{id}/crop", get(get_face_crop))
        .route("/v1/faces/scan", post(scan_faces))
        .route("/v1/undo", post(undo_batch))
        .route("/v1/events", get(sse_events))
        .with_state(state)
}

/// Builds the optional loopback HTTP router protected by constant-time Bearer token auth.
pub fn build_http_router(state: AppState) -> Result<Router, DaemonError> {
    if state.http_bearer_token.is_none() {
        return Err(DaemonError::HttpAuthRequired(
            "loopback HTTP listener requires a configured bearer token".to_owned(),
        ));
    }
    let router = build_router(state.clone()).layer(middleware::from_fn_with_state(
        state,
        bearer_auth_middleware,
    ));
    Ok(router)
}

async fn bearer_auth_middleware(
    State(state): State<AppState>,
    req: Request,
    next: Next,
) -> Response {
    let Some(expected) = state.http_bearer_token.as_deref() else {
        return unauthorized_response("bearer authentication is not configured");
    };
    let Some(auth_header) = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|val| val.to_str().ok())
    else {
        return unauthorized_response("missing Authorization Bearer token");
    };
    let Some((scheme, token)) = auth_header.split_once(' ') else {
        return unauthorized_response("malformed Authorization header");
    };
    if !scheme.eq_ignore_ascii_case("bearer") || token.is_empty() {
        return unauthorized_response("Authorization header must use Bearer scheme");
    }
    if !constant_time_eq(token.as_bytes(), expected.as_bytes()) {
        return unauthorized_response("invalid bearer token");
    }
    next.run(req).await
}

fn unauthorized_response(message: &str) -> Response {
    let body = Json(ApiError {
        code: ErrorCode::BadRequest,
        message: message.to_owned(),
        details: None,
    });
    let mut resp = (StatusCode::UNAUTHORIZED, body).into_response();
    resp.headers_mut().insert(
        header::WWW_AUTHENTICATE,
        header::HeaderValue::from_static("Bearer"),
    );
    resp
}

#[derive(Debug)]
struct HttpApiError(StatusCode, ApiError);

impl HttpApiError {
    fn new(status: StatusCode, code: ErrorCode, message: impl Into<String>) -> Self {
        Self(
            status,
            ApiError {
                code,
                message: message.into(),
                details: None,
            },
        )
    }

    fn bad_request(message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, ErrorCode::BadRequest, message)
    }

    fn not_found(message: impl Into<String>) -> Self {
        Self::new(StatusCode::NOT_FOUND, ErrorCode::NotFound, message)
    }

    fn internal(message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            ErrorCode::Internal,
            message,
        )
    }
}

impl From<CoreError> for HttpApiError {
    fn from(err: CoreError) -> Self {
        match err {
            CoreError::NotFound(msg) => Self::not_found(msg),
            CoreError::Conflict(msg) | CoreError::AlreadyExists(msg) => {
                Self::new(StatusCode::CONFLICT, ErrorCode::Conflict, msg)
            }
            CoreError::Validation(msg)
            | CoreError::InvalidInput(msg)
            | CoreError::SecurityViolation(msg) => {
                Self::new(StatusCode::BAD_REQUEST, ErrorCode::ValidationFailed, msg)
            }
            CoreError::Protocol(inner) => Self::new(
                StatusCode::BAD_REQUEST,
                ErrorCode::ValidationFailed,
                inner.to_string(),
            ),
            CoreError::Io(io_err) if io_err.kind() == ErrorKind::NotFound => {
                Self::not_found(io_err.to_string())
            }
            CoreError::Io(io_err) => {
                tracing::error!(error = %io_err, "unexpected i/o error in daemon route");
                Self::internal(io_err.to_string())
            }
            CoreError::Sqlite(db_err) => {
                tracing::error!(error = %db_err, "sqlite error in daemon route");
                Self::internal(db_err.to_string())
            }
            CoreError::Serialization(ser_err) => {
                tracing::error!(error = %ser_err, "serialization error in daemon route");
                Self::internal(ser_err.to_string())
            }
        }
    }
}

impl IntoResponse for HttpApiError {
    fn into_response(self) -> Response {
        (self.0, Json(self.1)).into_response()
    }
}

async fn run_db<T, F>(state: &AppState, f: F) -> Result<T, HttpApiError>
where
    T: Send + 'static,
    F: FnOnce(&mut casier_core::db::Database) -> Result<T, CoreError> + Send + 'static,
{
    let db = state.db.clone();
    tokio::task::spawn_blocking(move || {
        let mut guard = db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        f(&mut guard)
    })
    .await
    .map_err(|err| HttpApiError::internal(format!("worker task panicked: {err}")))?
    .map_err(HttpApiError::from)
}

fn parse_uuid_param(raw: &str) -> Result<Uuid, HttpApiError> {
    Uuid::parse_str(raw)
        .map_err(|_| HttpApiError::bad_request(format!("invalid item UUID `{raw}`")))
}

fn encode_item_cursor(cursor: ItemCursor) -> String {
    match cursor {
        ItemCursor::Keyset { created_at, id } => format!("{created_at}:{id}"),
        ItemCursor::Offset(off) => format!("off:{off}"),
    }
}

fn decode_item_cursor(raw: &str) -> Result<ItemCursor, HttpApiError> {
    if let Some(off_str) = raw.strip_prefix("off:") {
        let off = off_str
            .parse::<usize>()
            .map_err(|_| HttpApiError::bad_request(format!("invalid cursor offset `{off_str}`")))?;
        return Ok(ItemCursor::Offset(off));
    }
    let Some((ts_str, id_str)) = raw.split_once(':') else {
        return Err(HttpApiError::bad_request(format!(
            "invalid cursor `{raw}`: expected `<created_at>:<uuid>` or `off:<n>`"
        )));
    };
    let created_at = ts_str
        .parse::<i64>()
        .map_err(|_| HttpApiError::bad_request(format!("invalid cursor timestamp `{ts_str}`")))?;
    let id = Uuid::parse_str(id_str)
        .map_err(|_| HttpApiError::bad_request(format!("invalid cursor UUID `{id_str}`")))?;
    Ok(ItemCursor::Keyset { created_at, id })
}

fn extract_json<T>(res: Result<Json<T>, JsonRejection>) -> Result<T, HttpApiError> {
    res.map(|Json(inner)| inner)
        .map_err(|err| HttpApiError::bad_request(err.body_text()))
}

fn extract_query<T>(res: Result<Query<T>, QueryRejection>) -> Result<T, HttpApiError> {
    res.map(|Query(inner)| inner)
        .map_err(|err| HttpApiError::bad_request(err.body_text()))
}

async fn get_status(State(state): State<AppState>) -> Result<Json<StatusResponse>, HttpApiError> {
    let (queued_jobs, running_jobs, failed_jobs, total_items, cooling_items, needs_review_items) =
        run_db(&state, |db| {
            let conn = db.conn();
            let mut queued_jobs = 0_u64;
            let mut running_jobs = 0_u64;
            let mut failed_jobs = 0_u64;

            let mut job_stmt = conn.prepare("SELECT status, COUNT(*) FROM jobs GROUP BY status")?;
            let job_rows = job_stmt.query_map([], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?))
            })?;
            for row in job_rows {
                let (status, count_i64) = row?;
                let count = u64::try_from(count_i64).unwrap_or(0);
                if status == JobStatus::Queued.as_str() {
                    queued_jobs = count;
                } else if status == JobStatus::Running.as_str() {
                    running_jobs = count;
                } else if status == JobStatus::Failed.as_str() {
                    failed_jobs = count;
                }
            }

            let mut total_items = 0_u64;
            let mut cooling_items = 0_u64;
            let mut needs_review_items = 0_u64;

            let mut item_stmt =
                conn.prepare("SELECT status, COUNT(*) FROM items GROUP BY status")?;
            let item_rows = item_stmt.query_map([], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?))
            })?;
            for row in item_rows {
                let (status, count_i64) = row?;
                let count = u64::try_from(count_i64).unwrap_or(0);
                total_items = total_items.saturating_add(count);
                if status == ItemStatus::Cooling.as_str() {
                    cooling_items = count;
                } else if status == ItemStatus::NeedsReview.as_str() {
                    needs_review_items = count;
                }
            }

            Ok((
                queued_jobs,
                running_jobs,
                failed_jobs,
                total_items,
                cooling_items,
                needs_review_items,
            ))
        })
        .await?;

    let gpu = state.snapshot_gpu_telemetry();

    Ok(Json(StatusResponse {
        version: env!("CARGO_PKG_VERSION").to_owned(),
        dry_run: state.config().general.dry_run,
        uptime_secs: state.uptime_secs(),
        gpu,
        queued_jobs,
        running_jobs,
        failed_jobs,
        total_items,
        cooling_items,
        needs_review_items,
        watcher_active: state.is_watcher_active(),
        cpu_ai: Some(state.cpu_runtime_status()),
    }))
}

#[allow(clippy::too_many_lines)]
async fn get_meta(State(state): State<AppState>) -> Result<Json<MetaResponse>, HttpApiError> {
    let cfg = state.config();
    let categories_cfg = cfg.categories.clone();
    let reserved_cfg = cfg.ai_gpu.reserved_tags.clone();
    let (counts, cat_counts, top_tags, reserved_tags) = run_db(&state, move |db| {
        let conn = db.conn();
        let mut counts = ViewCounts::default();

        let mut stmt = conn.prepare(
            "SELECT i.kind, i.status, COUNT(*)
             FROM items i
             WHERE NOT EXISTS (
                 SELECT 1 FROM file_entries f
                 WHERE f.item_id = i.id AND f.is_sidecar_of IS NOT NULL
             )
             GROUP BY i.kind, i.status",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, i64>(2)?,
            ))
        })?;
        for row in rows {
            let (kind, status, count_i64) = row?;
            let count = u64::try_from(count_i64).unwrap_or(0);
            counts.total = counts.total.saturating_add(count);

            if status != ItemStatus::Duplicate.as_str()
                && status != ItemStatus::Missing.as_str()
                && status != ItemStatus::Ignored.as_str()
            {
                counts.recent = counts.recent.saturating_add(count);
            }
            if status == ItemStatus::Cooling.as_str() {
                counts.cooling = counts.cooling.saturating_add(count);
            } else if status == ItemStatus::NeedsReview.as_str() {
                counts.needs_review = counts.needs_review.saturating_add(count);
            } else if status == ItemStatus::Duplicate.as_str() {
                counts.duplicates = counts.duplicates.saturating_add(count);
            }

            if kind == ItemKind::Link.as_str()
                || kind == ItemKind::Note.as_str()
                || kind == ItemKind::Event.as_str()
            {
                counts.inbox = counts.inbox.saturating_add(count);
            }
            if kind == ItemKind::Event.as_str() {
                counts.events = counts.events.saturating_add(count);
            }
        }

        let mut cat_counts: HashMap<String, u64> = HashMap::new();
        let mut cat_stmt = conn.prepare(
            "SELECT i.category_slug, COUNT(*)
             FROM items i
             WHERE i.category_slug IS NOT NULL
               AND NOT EXISTS (
                   SELECT 1 FROM file_entries f
                   WHERE f.item_id = i.id AND f.is_sidecar_of IS NOT NULL
               )
             GROUP BY i.category_slug",
        )?;
        let cat_rows = cat_stmt.query_map([], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?))
        })?;
        for row in cat_rows {
            let (slug, count_i64) = row?;
            cat_counts.insert(slug, u64::try_from(count_i64).unwrap_or(0));
        }

        let top_tags: Vec<TagMeta> = tags::list_canonical_top(conn, 30)?
            .into_iter()
            .map(|t| TagMeta {
                slug: t.slug,
                count: u64::try_from(t.usage_count).unwrap_or(0),
            })
            .collect();

        let mut reserved_tags = Vec::new();
        for raw in &reserved_cfg {
            let Ok(slug) = tags::normalize_slug(raw) else {
                continue;
            };
            let count_i64: Option<i64> = conn
                .query_row(
                    "SELECT usage_count FROM tags WHERE slug = ?1",
                    [&slug],
                    |row| row.get(0),
                )
                .ok();
            let count = count_i64.and_then(|c| u64::try_from(c).ok()).unwrap_or(0);
            if count > 0 {
                reserved_tags.push(TagMeta { slug, count });
            }
        }
        reserved_tags.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| a.slug.cmp(&b.slug)));

        Ok((counts, cat_counts, top_tags, reserved_tags))
    })
    .await?;

    let categories = categories_cfg
        .into_iter()
        .map(|cat| {
            let count = cat_counts.get(&cat.slug).copied().unwrap_or(0);
            CategoryMeta {
                slug: cat.slug,
                folder: cat.folder,
                description: cat.description,
                count,
            }
        })
        .collect();

    Ok(Json(MetaResponse {
        categories,
        counts,
        top_tags,
        reserved_tags,
    }))
}

async fn search_items(
    State(state): State<AppState>,
    query_res: Result<Query<SearchQuery>, QueryRejection>,
) -> Result<Json<SearchResponse>, HttpApiError> {
    let mut query = extract_query(query_res)?;
    query.limit = query.limit.min(MAX_QUERY_LIMIT);

    let visual_arena = state.visual_arena.clone();
    let text_arena = state.text_arena.clone();
    let cpu_ai = state.cpu_ai.clone();
    let visual_min_score = state.config().ai_cpu.visual_min_score;

    let response = run_db(&state, move |db| {
        let visual_embedder = if matches!(query.mode, SearchMode::All | SearchMode::Visual) {
            cpu_ai.try_visual_embedder()
        } else {
            None
        };
        let text_embedder = if matches!(
            query.mode,
            SearchMode::All | SearchMode::Text | SearchMode::Links
        ) {
            cpu_ai.try_text_embedder()
        } else {
            None
        };

        let visual_guard = visual_arena.read().unwrap_or_else(PoisonError::into_inner);
        let text_guard = text_arena.read().unwrap_or_else(PoisonError::into_inner);
        hybrid_search(
            db,
            &query,
            &visual_guard,
            &text_guard,
            visual_embedder.as_deref(),
            text_embedder.as_deref(),
            visual_min_score,
        )
    })
    .await?;

    Ok(Json(response))
}

async fn search_similar_item(
    State(state): State<AppState>,
    AxumPath(raw_id): AxumPath<String>,
    body_res: Result<Json<SimilarQuery>, JsonRejection>,
) -> Result<Json<SearchResponse>, HttpApiError> {
    let id = parse_uuid_param(&raw_id)?;
    let req = extract_json(body_res)?;
    let mode = req.mode.unwrap_or(SearchMode::All);
    let limit = req.limit.unwrap_or(DEFAULT_LIST_LIMIT).min(MAX_QUERY_LIMIT);
    let filter = SimilarFilter {
        kind: None,
        status: None,
        category_slug: req.category,
        tag: req.tag,
        calibration: None,
    };

    let visual_arena = state.visual_arena.clone();
    let text_arena = state.text_arena.clone();
    let visual_min_score = state.config().ai_cpu.visual_min_score;

    let response = run_db(&state, move |db| {
        let visual_guard = visual_arena.read().unwrap_or_else(PoisonError::into_inner);
        let text_guard = text_arena.read().unwrap_or_else(PoisonError::into_inner);
        find_similar_with_filters(
            db,
            id,
            &visual_guard,
            &text_guard,
            mode,
            limit,
            visual_min_score,
            &filter,
        )
    })
    .await?;

    Ok(Json(response))
}

async fn search_similar_file(
    State(state): State<AppState>,
    body_res: Result<Json<SimilarFileRequest>, JsonRejection>,
) -> Result<Json<SearchResponse>, HttpApiError> {
    let req = extract_json(body_res)?;
    if req.path.as_os_str().is_empty() {
        return Err(HttpApiError::bad_request(
            "similar-file path cannot be empty",
        ));
    }
    if !req.path.is_absolute() {
        return Err(HttpApiError::bad_request(
            "similar-file path must be an absolute path",
        ));
    }
    let meta = std::fs::symlink_metadata(&req.path).map_err(|err| {
        if err.kind() == ErrorKind::NotFound {
            HttpApiError::not_found(format!("file `{}` not found", req.path.display()))
        } else {
            HttpApiError::bad_request(format!("cannot stat `{}`: {err}", req.path.display()))
        }
    })?;
    if !meta.file_type().is_file() {
        return Err(HttpApiError::bad_request(format!(
            "`{}` must be a regular file",
            req.path.display()
        )));
    }

    let embedder = match state.cpu_ai.visual_embedder() {
        Ok(embedder) => embedder,
        Err(err) => {
            return Err(HttpApiError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                ErrorCode::Unavailable,
                format!("visual embedding model unavailable: {err}"),
            ));
        }
    };

    let limit = req.limit.unwrap_or(DEFAULT_LIST_LIMIT).min(MAX_QUERY_LIMIT);
    let path = req.path;
    let visual_arena = state.visual_arena.clone();
    let visual_min_score = state.config().ai_cpu.visual_min_score;

    let response = run_db(&state, move |db| {
        let img = load_bounded_image(&path)?;
        let visual_guard = visual_arena.read().unwrap_or_else(PoisonError::into_inner);
        find_similar_to_image(
            db,
            &img,
            &visual_guard,
            embedder.as_ref(),
            limit,
            visual_min_score,
        )
    })
    .await?;

    Ok(Json(response))
}

async fn get_models(
    State(state): State<AppState>,
) -> Result<Json<ModelStatusResponse>, HttpApiError> {
    let config = state.config();
    let models = tokio::task::spawn_blocking(move || list_model_status(&config, false))
        .await
        .map_err(|err| HttpApiError::internal(format!("worker task panicked: {err}")))?;
    Ok(Json(ModelStatusResponse { models }))
}

async fn get_thumb(
    State(state): State<AppState>,
    AxumPath(raw_id): AxumPath<String>,
) -> Result<Response, HttpApiError> {
    let id = parse_uuid_param(&raw_id)?;
    let thumb_key = run_db(&state, move |db| {
        let entry = files::get(db.conn(), id)?;
        Ok(entry.and_then(|file| file.thumb_key))
    })
    .await?
    .filter(|key| !key.trim().is_empty())
    .ok_or_else(|| HttpApiError::not_found(format!("thumbnail for item {id} not found")))?;

    if !is_safe_thumb_key(&thumb_key) {
        return Err(HttpApiError::new(
            StatusCode::BAD_REQUEST,
            ErrorCode::ValidationFailed,
            "invalid thumbnail key path",
        ));
    }

    let thumbs_root = state.config().paths.cache_dir.join("thumbs");
    let candidate = thumbs_root.join(&thumb_key);
    let bytes = tokio::task::spawn_blocking(move || {
        let contained = validate_within_root(&candidate, &thumbs_root)?;
        let meta = match std::fs::metadata(&contained) {
            Ok(meta) => meta,
            Err(err) if err.kind() == ErrorKind::NotFound => {
                return Err(CoreError::NotFound(format!(
                    "thumbnail file `{thumb_key}` not found"
                )));
            }
            Err(err) => return Err(CoreError::Io(err)),
        };
        if !meta.file_type().is_file() {
            return Err(CoreError::SecurityViolation(
                "thumbnail path is not a regular file".to_owned(),
            ));
        }
        std::fs::read(&contained).map_err(CoreError::Io)
    })
    .await
    .map_err(|err| HttpApiError::internal(format!("worker task panicked: {err}")))?
    .map_err(HttpApiError::from)?;

    let response = (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "image/webp"),
            (header::CACHE_CONTROL, "private, max-age=3600"),
        ],
        bytes,
    )
        .into_response();
    Ok(response)
}

#[derive(Debug, Default, serde::Deserialize)]
#[serde(default)]
struct PreviewQuery {
    max_edge: Option<u32>,
    frame: Option<usize>,
}

async fn get_item_preview(
    State(state): State<AppState>,
    AxumPath(raw_id): AxumPath<String>,
    query_res: Result<Query<PreviewQuery>, QueryRejection>,
) -> Result<Response, HttpApiError> {
    let id = parse_uuid_param(&raw_id)?;
    let query = extract_query(query_res)?;
    let max_edge = query
        .max_edge
        .unwrap_or(DEFAULT_PREVIEW_MAX_EDGE)
        .clamp(64, MAX_PREVIEW_EDGE);
    let frame_idx = query.frame.unwrap_or(0).min(2);

    let file = run_db(&state, move |db| files::get(db.conn(), id))
        .await?
        .ok_or_else(|| HttpApiError::not_found(format!("file preview for item {id} not found")))?;

    let current_path = std::path::PathBuf::from(&file.current_path);
    let cfg = state.config();
    let allowed_roots = [
        cfg.paths.library_dir.clone(),
        cfg.paths.downloads_dir.clone(),
        cfg.paths.quarantine_dir.clone(),
    ];
    let contained = allowed_roots
        .iter()
        .find_map(|root| validate_within_root(&current_path, root).ok())
        .ok_or_else(|| {
            HttpApiError::new(
                StatusCode::BAD_REQUEST,
                ErrorCode::ValidationFailed,
                "preview path is outside managed casier directories",
            )
        })?;

    let mime = file.mime_type.as_deref().unwrap_or("").to_ascii_lowercase();
    let ext = file.ext.as_deref().unwrap_or("").to_ascii_lowercase();
    let timeout = Duration::from_secs(state.config().ai_cpu.subprocess_timeout_secs.max(1));

    let encoded: Result<Vec<u8>, CoreError> = if mime == "inode/directory" || contained.is_dir() {
        read_cached_thumb_fallback(&state, file.thumb_key.as_deref()).await
    } else if mime.starts_with("video/")
        || matches!(ext.as_str(), "mp4" | "mkv" | "webm" | "mov" | "avi" | "m4v" | "mpg")
    {
        match extract_video_keyframes(&contained, timeout).await {
            Ok(frames) if !frames.is_empty() => {
                let chosen = frames[frame_idx.min(frames.len() - 1)].clone();
                tokio::task::spawn_blocking(move || encode_webp_preview(&chosen, max_edge))
                    .await
                    .map_err(|err| CoreError::Io(std::io::Error::other(err.to_string())))?
            }
            _ => read_cached_thumb_fallback(&state, file.thumb_key.as_deref()).await,
        }
    } else if mime == "application/pdf" || ext == "pdf" {
        match render_pdf_cover(&contained, timeout).await {
            Ok(cover) => {
                tokio::task::spawn_blocking(move || encode_webp_preview(&cover, max_edge))
                    .await
                    .map_err(|err| CoreError::Io(std::io::Error::other(err.to_string())))?
            }
            Err(_) => read_cached_thumb_fallback(&state, file.thumb_key.as_deref()).await,
        }
    } else {
        tokio::task::spawn_blocking(move || {
            let img = load_bounded_image(&contained)?;
            encode_webp_preview(&img, max_edge)
        })
        .await
        .map_err(|err| CoreError::Io(std::io::Error::other(err.to_string())))?
    };

    let bytes = encoded.map_err(HttpApiError::from)?;
    Ok((
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "image/webp"),
            (header::CACHE_CONTROL, "private, max-age=300"),
        ],
        bytes,
    )
        .into_response())
}

async fn resolve_managed_bundle_root(
    state: &AppState,
    id: Uuid,
) -> Result<(String, std::path::PathBuf), HttpApiError> {
    let (item, file) = run_db(state, move |db| {
        let Some(item) = items::get(db.conn(), id)? else {
            return Ok(None);
        };
        let Some(file) = files::get(db.conn(), id)? else {
            return Ok(None);
        };
        Ok(Some((item, file)))
    })
    .await?
    .ok_or_else(|| HttpApiError::not_found(format!("bundle item {id} not found")))?;

    if item.kind != ItemKind::Bundle {
        return Err(HttpApiError::new(
            StatusCode::BAD_REQUEST,
            ErrorCode::ValidationFailed,
            "item is not a folder bundle",
        ));
    }

    let current_path = std::path::PathBuf::from(&file.current_path);
    let cfg = state.config();
    let allowed_roots = [
        cfg.paths.library_dir.clone(),
        cfg.paths.downloads_dir.clone(),
        cfg.paths.quarantine_dir.clone(),
    ];
    let contained = allowed_roots
        .iter()
        .find_map(|root| validate_within_root(&current_path, root).ok())
        .ok_or_else(|| {
            HttpApiError::new(
                StatusCode::BAD_REQUEST,
                ErrorCode::ValidationFailed,
                "bundle path is outside managed casier directories",
            )
        })?;
    if !contained.is_dir() {
        return Err(HttpApiError::not_found(format!(
            "bundle directory for item {id} is missing on disk"
        )));
    }
    Ok((item.title, contained))
}

async fn get_bundle_children(
    State(state): State<AppState>,
    AxumPath(raw_id): AxumPath<String>,
    query_res: Result<Query<BundleChildrenQuery>, QueryRejection>,
) -> Result<Json<BundleChildrenResponse>, HttpApiError> {
    let id = parse_uuid_param(&raw_id)?;
    let query = extract_query(query_res)?;
    let (bundle_title, bundle_root) = resolve_managed_bundle_root(&state, id).await?;
    let subpath_opt = query.subpath.clone();
    let recursive = query.recursive_images.unwrap_or(false);

    let (subpath, children) = tokio::task::spawn_blocking(move || {
        list_bundle_children(&bundle_root, subpath_opt.as_deref(), recursive)
    })
    .await
    .map_err(|err| HttpApiError::from(CoreError::Io(std::io::Error::other(err.to_string()))))?
    .map_err(HttpApiError::from)?;

    Ok(Json(BundleChildrenResponse {
        item_id: id,
        bundle_title,
        subpath,
        children,
    }))
}

async fn get_bundle_child_preview(
    State(state): State<AppState>,
    AxumPath(raw_id): AxumPath<String>,
    query_res: Result<Query<BundleChildPreviewQuery>, QueryRejection>,
) -> Result<Response, HttpApiError> {
    let id = parse_uuid_param(&raw_id)?;
    let query = extract_query(query_res)?;
    let max_edge = query
        .max_edge
        .unwrap_or(DEFAULT_PREVIEW_MAX_EDGE)
        .clamp(64, MAX_PREVIEW_EDGE);
    let (_title, bundle_root) = resolve_managed_bundle_root(&state, id).await?;
    let rel = query.rel.clone();
    let contained = tokio::task::spawn_blocking(move || {
        resolve_contained_bundle_child(&bundle_root, &rel, false).map(|(p, _)| p)
    })
    .await
    .map_err(|err| HttpApiError::from(CoreError::Io(std::io::Error::other(err.to_string()))))?
    .map_err(HttpApiError::from)?;

    if !contained.is_file() {
        return Err(HttpApiError::not_found(
            "bundle child preview is only available for regular files",
        ));
    }
    let ext = contained
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let timeout = Duration::from_secs(state.config().ai_cpu.subprocess_timeout_secs.max(1));

    let encoded: Result<Vec<u8>, CoreError> = if matches!(
        ext.as_str(),
        "mp4" | "mkv" | "webm" | "mov" | "avi" | "m4v" | "mpg"
    ) {
        let frames = extract_video_keyframes(&contained, timeout).await?;
        let chosen = frames
            .into_iter()
            .next()
            .ok_or_else(|| CoreError::NotFound("video preview unavailable".to_owned()))?;
        tokio::task::spawn_blocking(move || encode_webp_preview(&chosen, max_edge))
            .await
            .map_err(|err| CoreError::Io(std::io::Error::other(err.to_string())))?
    } else if ext == "pdf" {
        let cover = render_pdf_cover(&contained, timeout).await?;
        tokio::task::spawn_blocking(move || encode_webp_preview(&cover, max_edge))
            .await
            .map_err(|err| CoreError::Io(std::io::Error::other(err.to_string())))?
    } else if matches!(
        ext.as_str(),
        "png" | "jpg" | "jpeg" | "webp" | "gif" | "bmp" | "tif" | "tiff" | "avif"
    ) {
        tokio::task::spawn_blocking(move || {
            let img = load_bounded_image(&contained)?;
            encode_webp_preview(&img, max_edge)
        })
        .await
        .map_err(|err| CoreError::Io(std::io::Error::other(err.to_string())))?
    } else {
        Err(CoreError::NotFound("preview unavailable".to_owned()))
    };

    let bytes = encoded.map_err(HttpApiError::from)?;
    Ok((
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "image/webp"),
            (header::CACHE_CONTROL, "private, max-age=300"),
        ],
        bytes,
    )
        .into_response())
}

async fn read_cached_thumb_fallback(
    state: &AppState,
    thumb_key: Option<&str>,
) -> Result<Vec<u8>, CoreError> {
    let key = thumb_key
        .filter(|k| is_safe_thumb_key(k))
        .ok_or_else(|| CoreError::NotFound("preview unavailable".to_owned()))?
        .to_owned();
    let cfg = state.config();
    let cache_dir = casier_protocol::expand_path(&cfg.paths.cache_dir)
        .unwrap_or_else(|_| cfg.paths.cache_dir.clone());
    let thumbs_root = cache_dir.join("thumbs");
    let candidate = thumbs_root.join(&key);
    tokio::task::spawn_blocking(move || {
        let contained = validate_within_root(&candidate, &thumbs_root)?;
        std::fs::read(&contained).map_err(CoreError::Io)
    })
    .await
    .map_err(|err| CoreError::Io(std::io::Error::other(err.to_string())))?
}

fn is_safe_thumb_key(key: &str) -> bool {
    if key.is_empty() || key.contains('\0') || key.contains('\\') || key.starts_with('/') {
        return false;
    }
    let path = Path::new(key);
    let mut has_normal = false;
    for component in path.components() {
        match component {
            Component::Normal(_) => has_normal = true,
            Component::ParentDir
            | Component::CurDir
            | Component::RootDir
            | Component::Prefix(_) => {
                return false;
            }
        }
    }
    has_normal
}

async fn gpu_drain(State(state): State<AppState>) -> Json<GpuActionResponse> {
    state.gpu_evict_requested.store(false, Ordering::Release);
    state.gpu_drain_notify.notify_one();
    let current = state.snapshot_gpu_telemetry().state;
    Json(GpuActionResponse {
        state: current,
        message: "signaled GPU VLM worker to drain queued jobs".to_owned(),
    })
}

async fn gpu_evict(State(state): State<AppState>) -> Json<GpuActionResponse> {
    state.gpu_evict_requested.store(true, Ordering::Release);
    state.gpu_drain_notify.notify_one();
    let next_state = if state.config().ai_gpu.enabled {
        Some(GpuState::Idle)
    } else {
        Some(GpuState::Disabled)
    };
    state.shutdown_gpu_supervisor(next_state).await;
    let current = state.snapshot_gpu_telemetry().state;
    Json(GpuActionResponse {
        state: current,
        message: "evicted GPU VLM subprocess to free VRAM".to_owned(),
    })
}

fn build_summary_snippet(summary: &str) -> Option<String> {
    let trimmed = summary.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.chars().count() <= 160 {
        return Some(trimmed.to_owned());
    }
    let mut out: String = trimmed.chars().take(159).collect();
    out.push('…');
    Some(out)
}

fn resolve_path_candidates(raw: &str) -> Option<Vec<String>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut candidates = vec![trimmed.to_owned()];
    if let Ok(canon) = std::fs::canonicalize(trimmed) {
        let canon_str = canon.to_string_lossy().into_owned();
        if !candidates.contains(&canon_str) {
            candidates.push(canon_str);
        }
    }
    Some(candidates)
}

#[allow(clippy::too_many_lines)]
async fn list_items(
    State(state): State<AppState>,
    query_res: Result<Query<ListItemsQuery>, QueryRejection>,
) -> Result<Json<ListItemsResponse>, HttpApiError> {
    let query = extract_query(query_res)?;
    let cursor = query
        .cursor
        .as_deref()
        .map(decode_item_cursor)
        .transpose()?;
    let limit = query
        .limit
        .unwrap_or(DEFAULT_LIST_LIMIT)
        .min(MAX_QUERY_LIMIT);

    let (view_kinds, view_statuses, view_exclude_statuses) = match query.view {
        Some(ListView::Recent) => (
            None,
            None,
            Some(vec![
                ItemStatus::Duplicate,
                ItemStatus::Missing,
                ItemStatus::Ignored,
            ]),
        ),
        Some(ListView::Review) => (
            None,
            Some(vec![
                ItemStatus::Cooling,
                ItemStatus::NeedsReview,
                ItemStatus::Stabilizing,
                ItemStatus::QueuedVlm,
            ]),
            None,
        ),
        Some(ListView::Inbox) => (
            Some(vec![ItemKind::Link, ItemKind::Note, ItemKind::Event]),
            None,
            None,
        ),
        Some(ListView::Duplicates) => (None, Some(vec![ItemStatus::Duplicate]), None),
        None => (None, None, None),
    };

    let blake3 = query
        .blake3
        .map(|raw| raw.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty());

    let path_candidates = query
        .path
        .as_deref()
        .and_then(resolve_path_candidates);

    let filter = ItemListFilter {
        kind: query.kind,
        kinds: view_kinds,
        status: query.status,
        statuses: view_statuses,
        exclude_statuses: view_exclude_statuses,
        category_slug: query.category,
        tag: query.tag,
        person_id: query.person_id,
        pinned: query.pinned,
        blake3,
        path_candidates,
        exclude_sidecars: query.exclude_sidecars.unwrap_or(false),
        sort: query.sort.unwrap_or(ItemSort::Recent),
        cursor,
        limit,
    };

    let (summaries, next_cursor) = run_db(&state, move |db| {
        let conn = db.conn();
        let (rows, next) = items::list(conn, &filter)?;
        let all_ids: Vec<Uuid> = rows.iter().map(|item| item.id).collect();
        let file_ids: Vec<Uuid> = rows
            .iter()
            .filter(|item| matches!(item.kind, ItemKind::File | ItemKind::Bundle))
            .map(|item| item.id)
            .collect();
        let mut sidecar_map = files::list_sidecar_exts_for_items(conn, &file_ids)?;
        let mut tags_map = tags::list_tags_for_items_batch(conn, &all_ids)?;

        let mut summaries = Vec::with_capacity(rows.len());
        for item in rows {
            let file = if matches!(item.kind, ItemKind::File | ItemKind::Bundle) {
                files::get(conn, item.id)?
            } else {
                None
            };
            let item_tags = tags_map.remove(&item.id).unwrap_or_default();
            let sidecar_exts = sidecar_map.remove(&item.id).unwrap_or_default();
            let summary_snippet = build_summary_snippet(&item.summary);
            let bmeta = casier_protocol::bundle_meta_from_json(&item.metadata_json);
            summaries.push(ItemSummary {
                item,
                file,
                tags: item_tags,
                sidecar_exts,
                summary_snippet,
                bundle_file_count: bmeta.file_count,
                bundle_total_bytes: bmeta.total_bytes,
                bundle_archetype: bmeta.archetype,
            });
        }
        Ok((summaries, next))
    })
    .await?;

    Ok(Json(ListItemsResponse {
        items: summaries,
        next_cursor: next_cursor.map(encode_item_cursor),
    }))
}

async fn capture_inbox(
    State(state): State<AppState>,
    body_res: Result<Json<InboxRequest>, JsonRejection>,
) -> Result<Json<InboxResponse>, HttpApiError> {
    let req = extract_json(body_res)?;
    let resolved_url = resolve_inbox_url(&req).map_err(HttpApiError::from)?;
    let extracted = if let Some(url) = resolved_url {
        let cfg = state.config();
        let data = extract_url(&url, state.url_fetcher.clone(), &cfg)
            .await
            .map_err(HttpApiError::from)?;
        Some((url, data))
    } else {
        None
    };

    let permit = if state.cpu_ai.text_available() {
        state
            .cpu_ai
            .inference_semaphore()
            .acquire_owned()
            .await
            .ok()
    } else {
        None
    };
    let text_embedder = if permit.is_some() {
        state.cpu_ai.try_text_embedder()
    } else {
        None
    };

    let config = state.config();
    let guard = state.guard.clone();
    let text_arena = state.text_arena.clone();
    let now_utc = Utc::now();

    let resp = run_db(&state, move |db| {
        let _permit = permit;
        let mut arena_guard = text_arena.write().unwrap_or_else(PoisonError::into_inner);
        persist_inbox_item(
            db,
            &config,
            &guard,
            &req,
            extracted,
            text_embedder.as_deref(),
            Some(&mut arena_guard),
            now_utc,
        )
    })
    .await?;

    state.publish_event(SseEvent::ItemCreated {
        item_id: resp.item.item.id,
        kind: resp.item.item.kind,
    });
    state.publish_event(SseEvent::ItemUpdated {
        item_id: resp.item.item.id,
        status: resp.item.item.status,
    });

    Ok(Json(resp))
}

async fn get_item(
    State(state): State<AppState>,
    AxumPath(raw_id): AxumPath<String>,
) -> Result<Json<ItemDetail>, HttpApiError> {
    let id = parse_uuid_param(&raw_id)?;
    let detail = run_db(&state, move |db| build_item_detail(db.conn(), id))
        .await?
        .ok_or_else(|| HttpApiError::not_found(format!("item {id} not found")))?;
    Ok(Json(detail))
}

async fn transcribe_item(
    State(state): State<AppState>,
    AxumPath(raw_id): AxumPath<String>,
) -> Result<Json<casier_protocol::TranscribeResponse>, HttpApiError> {
    let item_id = parse_uuid_param(&raw_id)?;
    let now_secs = now_unix_secs();
    let job_id = run_db(&state, move |db| {
        let Some(_item) = items::get(db.conn(), item_id)? else {
            return Err(CoreError::NotFound(format!("item {item_id} not found")));
        };
        let Some(_file) = files::get(db.conn(), item_id)? else {
            return Err(CoreError::Validation(
                "only file items can be transcribed".to_owned(),
            ));
        };
        db.conn().execute(
            "INSERT INTO jobs (
                item_id, kind, status, priority, attempts, max_attempts,
                run_after, last_error, created_at, updated_at
            ) VALUES (?1, 'audio_transcribe', 'queued', 20, 0, 3, ?2, NULL, ?2, ?2)
            ON CONFLICT(item_id, kind) DO UPDATE SET
                status = 'queued',
                priority = MAX(jobs.priority, excluded.priority),
                attempts = 0,
                max_attempts = 3,
                run_after = excluded.run_after,
                last_error = NULL,
                updated_at = excluded.updated_at",
            [&item_id.to_string(), &now_secs.to_string()],
        )?;
        let id: i64 = db.conn().query_row(
            "SELECT id FROM jobs WHERE item_id = ?1 AND kind = 'audio_transcribe'",
            [&item_id.to_string()],
            |r| r.get(0),
        )?;
        Ok(id)
    })
    .await?;

    state.audio_notify.notify_one();
    Ok(Json(casier_protocol::TranscribeResponse {
        job_id,
        item_id,
        enqueued: true,
        message: "queued audio_transcribe".to_owned(),
    }))
}

async fn ingest_file(
    State(state): State<AppState>,
    body_res: Result<Json<IngestRequest>, JsonRejection>,
) -> Result<Json<IngestResponse>, HttpApiError> {
    let req = extract_json(body_res)?;
    if req.path.trim().is_empty() {
        return Err(HttpApiError::bad_request("ingest path cannot be empty"));
    }
    if !Path::new(&req.path).is_absolute() {
        return Err(HttpApiError::bad_request(
            "ingest path must be an absolute path",
        ));
    }

    let config = state.config();
    let guard = state.guard.clone();
    let (existed, resp) = run_db(&state, move |db| {
        let existed = files::find_by_current_path(db.conn(), &req.path)?.is_some();
        let opts = IngestOptions {
            origin_url: req.origin_url,
            referrer_url: req.referrer_url,
            suggested_filename: req.suggested_filename,
            tags: req.tags,
            category_slug: req.category_slug,
        };
        let resp = OrganizerService::ingest_path_with_opts(
            db,
            &config,
            &guard,
            Path::new(&req.path),
            req.now,
            req.dry_run,
            &opts,
        )?;
        Ok((existed, resp))
    })
    .await?;

    if !resp.dry_run {
        let item_id = resp.item.item.id;
        if !existed {
            state.publish_event(SseEvent::ItemCreated {
                item_id,
                kind: resp.item.item.kind,
            });
            if let Some(first_op) = resp.item.ledger_ops.first() {
                let batch_id = first_op.batch_id;
                let ops_count = resp
                    .item
                    .ledger_ops
                    .iter()
                    .filter(|op| op.batch_id == batch_id)
                    .count();
                state.publish_event(SseEvent::LedgerExecuted {
                    batch_id,
                    ops_count,
                });
            }
        }
        state.publish_event(SseEvent::ItemUpdated {
            item_id,
            status: resp.item.item.status,
        });
    }

    Ok(Json(resp))
}

async fn get_dry_run(State(state): State<AppState>) -> Result<Json<DryRunResponse>, HttpApiError> {
    let config = state.config();
    let plan = run_db(&state, move |db| {
        OrganizerService::plan_dry_run(db, &config)
    })
    .await?;
    Ok(Json(plan))
}

async fn move_item(
    State(state): State<AppState>,
    AxumPath(raw_id): AxumPath<String>,
    body_res: Result<Json<MoveRequest>, JsonRejection>,
) -> Result<Json<MoveResponse>, HttpApiError> {
    let id = parse_uuid_param(&raw_id)?;
    let req = extract_json(body_res)?;
    if req.category_slug.trim().is_empty() {
        return Err(HttpApiError::bad_request("category_slug cannot be empty"));
    }

    let feedback_embed_f16 = compute_move_feedback_embedding(&state, id).await;
    let config = state.config();
    let guard = state.guard.clone();
    let resp = run_db(&state, move |db| {
        OrganizerService::move_item_with_feedback_embed(
            db,
            &config,
            &guard,
            id,
            &req.category_slug,
            req.new_filename.as_deref(),
            true,
            feedback_embed_f16,
        )
    })
    .await?;

    if let Ok(batch_id) = Uuid::parse_str(&resp.batch_id) {
        state.publish_event(SseEvent::LedgerExecuted {
            batch_id,
            ops_count: resp.moved.len(),
        });
    }
    state.publish_event(SseEvent::ItemUpdated {
        item_id: resp.item.item.id,
        status: resp.item.item.status,
    });

    Ok(Json(resp))
}

async fn pin_item(
    State(state): State<AppState>,
    AxumPath(raw_id): AxumPath<String>,
    body_res: Result<Json<PinRequest>, JsonRejection>,
) -> Result<Json<PinResponse>, HttpApiError> {
    let id = parse_uuid_param(&raw_id)?;
    let req = extract_json(body_res)?;
    let pinned = req.pinned;
    let status = run_db(&state, move |db| {
        items::set_pin(db.conn(), id, pinned, now_unix_secs())?;
        let item =
            items::get(db.conn(), id)?.ok_or_else(|| CoreError::NotFound(format!("item {id}")))?;
        Ok(item.status)
    })
    .await?;

    state.publish_event(SseEvent::ItemUpdated {
        item_id: id,
        status,
    });
    Ok(Json(PinResponse {
        item_id: id,
        pinned,
    }))
}

async fn undo_batch(
    State(state): State<AppState>,
    body_res: Result<Json<UndoRequest>, JsonRejection>,
) -> Result<Json<UndoResponse>, HttpApiError> {
    let req = extract_json(body_res)?;
    let config = state.config();
    let guard = state.guard.clone();
    let (resp, updated_statuses) = run_db(&state, move |db| {
        let resp = OrganizerService::undo(db, &config, &guard, &req)?;
        let mut statuses = Vec::with_capacity(resp.affected_items.len());
        for &item_id in &resp.affected_items {
            if let Some(item) = items::get(db.conn(), item_id)? {
                statuses.push((item_id, item.status));
            }
        }
        Ok((resp, statuses))
    })
    .await?;

    state.publish_event(SseEvent::LedgerUndone {
        batch_id: resp.batch_id,
        reverted_ops: resp.reverted_ops,
    });
    for (item_id, status) in updated_statuses {
        state.publish_event(SseEvent::ItemUpdated { item_id, status });
    }

    Ok(Json(resp))
}

async fn sse_events(
    State(state): State<AppState>,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    let rx = state.events_tx.subscribe();
    let connected = SseEvent::Connected {
        version: env!("CARGO_PKG_VERSION").to_owned(),
    };
    let initial = stream::once(async move { Ok(encode_sse_event(&connected)) });
    let live = BroadcastStream::new(rx).filter_map(|msg| async move {
        match msg {
            Ok(ev) => Some(Ok(encode_sse_event(&ev))),
            Err(BroadcastStreamRecvError::Lagged(skipped)) => {
                tracing::warn!(skipped, "SSE client lagged behind broadcast channel");
                None
            }
        }
    });

    let mut shutdown_rx = state.shutdown_rx.clone();
    let shutdown_fut = async move {
        if *shutdown_rx.borrow() {
            return;
        }
        while shutdown_rx.changed().await.is_ok() {
            if *shutdown_rx.borrow() {
                return;
            }
        }
    };

    Sse::new(initial.chain(live).take_until(shutdown_fut)).keep_alive(
        KeepAlive::new()
            .interval(Duration::from_secs(SSE_KEEP_ALIVE_SECS))
            .text("keep-alive"),
    )
}

fn encode_sse_event(ev: &SseEvent) -> Event {
    let name = sse_event_name(ev);
    let event = Event::default().event(name);
    match event.json_data(ev) {
        Ok(encoded) => encoded,
        Err(err) => {
            tracing::error!(error = %err, event = name, "failed to serialize SSE event");
            Event::default().event("error").data("{}")
        }
    }
}

const fn sse_event_name(ev: &SseEvent) -> &'static str {
    match ev {
        SseEvent::Connected { .. } => "connected",
        SseEvent::ItemCreated { .. } => "item_created",
        SseEvent::ItemUpdated { .. } => "item_updated",
        SseEvent::ItemDeleted { .. } => "item_deleted",
        SseEvent::JobUpdated { .. } => "job_updated",
        SseEvent::GpuStateChanged { .. } => "gpu_state_changed",
        SseEvent::LedgerExecuted { .. } => "ledger_executed",
        SseEvent::LedgerUndone { .. } => "ledger_undone",
        SseEvent::ConfigUpdated { .. } => "config_updated",
        SseEvent::Heartbeat { .. } => "heartbeat",
    }
}

fn build_profile_summary(id: &str, prof: &VlmProfile) -> ProfileSummaryDto {
    let env_present = prof
        .api_key_env
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(|v| std::env::var(v).ok())
        .is_some_and(|s| !s.trim().is_empty());
    let file_present = prof
        .api_key_file
        .as_ref()
        .and_then(|p| expand_path(p).ok())
        .and_then(|p| std::fs::read_to_string(p).ok())
        .is_some_and(|s| !s.trim().is_empty());

    ProfileSummaryDto {
        id: id.to_owned(),
        label: prof.display_label(id),
        kind: prof.kind,
        model: prof.model_id.clone(),
        base_url: prof.base_url.clone(),
        api_key_env: prof.api_key_env.clone(),
        api_key_file: prof
            .api_key_file
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned()),
        has_api_key: env_present || file_present,
        model_path: prof
            .model_path_override
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned()),
        mmproj_path: prof
            .mmproj_path_override
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned()),
        context_size: prof.ctx_size,
        gpu_layers: prof.gpu_layers,
        required_free_vram_mib: prof.required_free_vram_mib,
        kv_cache_type: prof.cache_type_k.clone(),
        flash_attn: prof.flash_attn,
        timeout_secs: prof.request_timeout_secs,
    }
}

async fn build_config_response(state: &AppState) -> Result<ConfigResponse, HttpApiError> {
    let cfg = state.config();
    let categories_cfg = cfg.categories.clone();
    let category_counts = run_db(state, |db| {
        let mut stmt = db.conn().prepare(
            "SELECT category_slug, COUNT(*)
             FROM items
             WHERE category_slug IS NOT NULL
               AND status NOT IN ('duplicate', 'missing', 'ignored')
             GROUP BY category_slug",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?))
        })?;
        let mut map = HashMap::new();
        for row in rows {
            let (slug, cnt) = row?;
            map.insert(slug, u64::try_from(cnt).unwrap_or(0));
        }
        Ok(map)
    })
    .await?;

    let categories: Vec<CategoryMeta> = categories_cfg
        .into_iter()
        .map(|cat| CategoryMeta {
            count: category_counts.get(&cat.slug).copied().unwrap_or(0),
            slug: cat.slug,
            folder: cat.folder,
            description: cat.description,
        })
        .collect();

    let profiles: Vec<ProfileSummaryDto> = cfg
        .ai_gpu
        .profiles
        .iter()
        .map(|(id, prof)| build_profile_summary(id, prof))
        .collect();

    Ok(ConfigResponse {
        dry_run: cfg.general.dry_run,
        locale: cfg.general.locale,
        cooling_period_secs: cfg.organizer.cooling_period_secs,
        downloads_dir: cfg.paths.downloads_dir.to_string_lossy().into_owned(),
        library_dir: cfg.paths.library_dir.to_string_lossy().into_owned(),
        categories,
        active_profile: cfg.ai_gpu.active_profile.clone(),
        profiles,
        tagging_instructions: cfg.ai_gpu.tagging_instructions.clone(),
        reserved_tags: cfg.ai_gpu.reserved_tags.clone(),
        idle_shutdown_secs: cfg.ai_gpu.idle_shutdown_secs,
        required_free_vram_mib: cfg.ai_gpu.required_free_vram_mib,
        max_gpu_util_avg_pct: cfg.ai_gpu.max_gpu_util_avg_pct,
        emergency_floor_vram_mib: cfg.ai_gpu.emergency_floor_vram_mib,
        audio_enabled: cfg.ai_audio.enabled,
        audio_use_gpu: cfg.ai_audio.use_gpu,
        audio_model_profile: cfg.ai_audio.model_profile.clone(),
        audio_max_transcribe_secs: cfg.ai_audio.max_transcribe_secs,
        audio_language: cfg.ai_audio.language.clone(),
        faces_enabled: cfg.ai_faces.enabled,
        faces_skip_illustrated: cfg.ai_faces.skip_illustrated,
        faces_include_video_keyframes: cfg.ai_faces.include_video_keyframes,
        faces_similarity_threshold: cfg.ai_faces.similarity_threshold,
        faces_min_det_score: cfg.ai_faces.min_det_score,
        faces_min_face_px: cfg.ai_faces.min_face_px,
        faces_tag_prefix: cfg.ai_faces.tag_prefix.clone(),
        faces_models_ready: state.face_ai.is_ready(&cfg),
    })
}

async fn get_config(State(state): State<AppState>) -> Result<Json<ConfigResponse>, HttpApiError> {
    Ok(Json(build_config_response(&state).await?))
}

async fn patch_config(
    State(state): State<AppState>,
    payload: Result<Json<PatchConfigRequest>, JsonRejection>,
) -> Result<Json<ConfigResponse>, HttpApiError> {
    let Json(req) = payload.map_err(|err| HttpApiError::bad_request(err.body_text()))?;
    let mut next_cfg = state.disk_config();

    if let Some(active) = req.active_profile {
        let slug = active.trim().to_owned();
        if !next_cfg.ai_gpu.profiles.contains_key(&slug) {
            return Err(HttpApiError::not_found(format!(
                "unknown VLM profile `{slug}`"
            )));
        }
        next_cfg.ai_gpu.active_profile = slug;
        // Clear legacy flat override once user explicitly switches named profiles.
        next_cfg.ai_gpu.remote_base_url = None;
        next_cfg.ai_gpu.remote_model = None;
        next_cfg.ai_gpu.remote_api_key_env = None;
        next_cfg.ai_gpu.remote_api_key_file = None;
    }
    if let Some(dry_run) = req.dry_run {
        next_cfg.general.dry_run = dry_run;
    }
    if let Some(locale) = req.locale {
        next_cfg.general.locale = locale;
    }
    if let Some(cooling) = req.cooling_period_secs {
        next_cfg.organizer.cooling_period_secs = cooling;
    }
    if let Some(instructions) = req.tagging_instructions {
        let trimmed = instructions.trim().to_owned();
        next_cfg.ai_gpu.tagging_instructions = (!trimmed.is_empty()).then_some(trimmed);
    }
    if let Some(reserved) = req.reserved_tags {
        let cleaned: Vec<String> = reserved
            .into_iter()
            .filter_map(|t| tags::normalize_slug(&t).ok())
            .collect();
        next_cfg.ai_gpu.reserved_tags = cleaned;
    }
    if let Some(idle_secs) = req.idle_shutdown_secs {
        next_cfg.ai_gpu.idle_shutdown_secs = idle_secs;
    }
    if let Some(req_vram) = req.required_free_vram_mib {
        next_cfg.ai_gpu.required_free_vram_mib = (req_vram > 0).then_some(req_vram);
    }
    if let Some(max_util) = req.max_gpu_util_avg_pct {
        next_cfg.ai_gpu.max_gpu_util_avg_pct = max_util;
    }
    if let Some(floor) = req.emergency_floor_vram_mib {
        next_cfg.ai_gpu.emergency_floor_vram_mib = floor;
    }
    if let Some(enabled) = req.audio_enabled {
        next_cfg.ai_audio.enabled = enabled;
    }
    if let Some(use_gpu) = req.audio_use_gpu {
        next_cfg.ai_audio.use_gpu = use_gpu;
    }
    if let Some(profile) = req.audio_model_profile {
        profile.trim().clone_into(&mut next_cfg.ai_audio.model_profile);
    }
    if let Some(max_secs) = req.audio_max_transcribe_secs {
        next_cfg.ai_audio.max_transcribe_secs = max_secs;
    }
    if let Some(lang) = req.audio_language {
        lang.trim().clone_into(&mut next_cfg.ai_audio.language);
    }
    if let Some(enabled) = req.faces_enabled {
        next_cfg.ai_faces.enabled = enabled;
    }
    if let Some(skip) = req.faces_skip_illustrated {
        next_cfg.ai_faces.skip_illustrated = skip;
    }
    if let Some(include_kf) = req.faces_include_video_keyframes {
        next_cfg.ai_faces.include_video_keyframes = include_kf;
    }
    if let Some(th) = req.faces_similarity_threshold {
        next_cfg.ai_faces.similarity_threshold = th;
    }
    if let Some(score) = req.faces_min_det_score {
        next_cfg.ai_faces.min_det_score = score;
    }
    if let Some(min_px) = req.faces_min_face_px {
        next_cfg.ai_faces.min_face_px = min_px;
    }
    if let Some(prefix) = req.faces_tag_prefix {
        prefix.trim().clone_into(&mut next_cfg.ai_faces.tag_prefix);
    }

    state
        .apply_config_update(next_cfg)
        .await
        .map_err(map_daemon_error)?;
    Ok(Json(build_config_response(&state).await?))
}

fn apply_upsert_profile(
    state: &AppState,
    existing: Option<&VlmProfile>,
    id: &str,
    req: UpsertProfileRequest,
) -> Result<VlmProfile, HttpApiError> {
    let mut prof = existing.cloned().unwrap_or_default();
    id.clone_into(&mut prof.id);
    let label = req.label.trim();
    prof.label = if label.is_empty() {
        id.to_owned()
    } else {
        label.to_owned()
    };
    prof.kind = req.kind;
    if !req.model.trim().is_empty() {
        req.model.trim().clone_into(&mut prof.model_id);
    } else if prof.kind == VlmProfileKind::Remote {
        prof.model_id = String::new();
    }

    match prof.kind {
        VlmProfileKind::Remote => {
            prof.base_url = req
                .base_url
                .map(|u| u.trim().to_owned())
                .filter(|u| !u.is_empty());
            prof.api_key_env = req
                .api_key_env
                .map(|e| e.trim().to_owned())
                .filter(|e| !e.is_empty());
            if let Some(raw_key) = req.api_key.as_deref().map(str::trim).filter(|k| !k.is_empty()) {
                let saved_path = state
                    .save_profile_api_key(id, raw_key)
                    .map_err(map_daemon_error)?;
                prof.api_key_file = Some(saved_path);
            } else if let Some(path_str) = req.api_key_file {
                let trimmed = path_str.trim();
                prof.api_key_file = (!trimmed.is_empty()).then(|| std::path::PathBuf::from(trimmed));
            }
            if let Some(t) = req.timeout_secs {
                prof.request_timeout_secs = t;
            }
        }
        VlmProfileKind::Local => {
            prof.base_url = None;
            prof.api_key_env = None;
            prof.api_key_file = None;
            if let Some(mp) = req.model_path {
                let trimmed = mp.trim();
                prof.model_path_override =
                    (!trimmed.is_empty()).then(|| std::path::PathBuf::from(trimmed));
            }
            if let Some(mm) = req.mmproj_path {
                let trimmed = mm.trim();
                prof.mmproj_path_override =
                    (!trimmed.is_empty()).then(|| std::path::PathBuf::from(trimmed));
            }
            if let Some(c) = req.context_size {
                prof.ctx_size = c;
            }
            if let Some(ngl) = req.gpu_layers {
                prof.gpu_layers = ngl;
            }
            if let Some(vram) = req.required_free_vram_mib {
                prof.required_free_vram_mib = vram;
            }
            if let Some(kv) = req.kv_cache_type
                && !kv.trim().is_empty()
            {
                let kv_trimmed = kv.trim().to_owned();
                prof.cache_type_k.clone_from(&kv_trimmed);
                prof.cache_type_v = kv_trimmed;
            }
            if let Some(fa) = req.flash_attn {
                prof.flash_attn = fa;
            }
            if let Some(t) = req.timeout_secs {
                prof.request_timeout_secs = t;
            }
        }
    }
    Ok(prof)
}

async fn create_profile(
    State(state): State<AppState>,
    payload: Result<Json<UpsertProfileRequest>, JsonRejection>,
) -> Result<Json<ConfigResponse>, HttpApiError> {
    let Json(req) = payload.map_err(|err| HttpApiError::bad_request(err.body_text()))?;
    let id = req.id.trim().to_owned();
    if id.is_empty() {
        return Err(HttpApiError::bad_request("profile `id` must not be empty"));
    }
    let mut next_cfg = state.disk_config();
    if next_cfg.ai_gpu.profiles.contains_key(&id) {
        return Err(HttpApiError::new(
            StatusCode::CONFLICT,
            ErrorCode::Conflict,
            format!("profile `{id}` already exists"),
        ));
    }
    let activate = req.activate;
    let prof = apply_upsert_profile(&state, None, &id, req)?;
    next_cfg.ai_gpu.profiles.insert(id.clone(), prof);
    if activate {
        next_cfg.ai_gpu.active_profile = id;
        next_cfg.ai_gpu.remote_base_url = None;
        next_cfg.ai_gpu.remote_model = None;
        next_cfg.ai_gpu.remote_api_key_env = None;
        next_cfg.ai_gpu.remote_api_key_file = None;
    }
    state
        .apply_config_update(next_cfg)
        .await
        .map_err(map_daemon_error)?;
    Ok(Json(build_config_response(&state).await?))
}

async fn update_profile(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
    payload: Result<Json<UpsertProfileRequest>, JsonRejection>,
) -> Result<Json<ConfigResponse>, HttpApiError> {
    let Json(req) = payload.map_err(|err| HttpApiError::bad_request(err.body_text()))?;
    let id = id.trim().to_owned();
    let mut next_cfg = state.disk_config();
    let existing = next_cfg.ai_gpu.profiles.get(&id).cloned();
    if existing.is_none() {
        return Err(HttpApiError::not_found(format!(
            "profile `{id}` not found"
        )));
    }
    let activate = req.activate;
    let prof = apply_upsert_profile(&state, existing.as_ref(), &id, req)?;
    next_cfg.ai_gpu.profiles.insert(id.clone(), prof);
    if activate {
        next_cfg.ai_gpu.active_profile = id;
        next_cfg.ai_gpu.remote_base_url = None;
        next_cfg.ai_gpu.remote_model = None;
        next_cfg.ai_gpu.remote_api_key_env = None;
        next_cfg.ai_gpu.remote_api_key_file = None;
    }
    state
        .apply_config_update(next_cfg)
        .await
        .map_err(map_daemon_error)?;
    Ok(Json(build_config_response(&state).await?))
}

async fn delete_profile(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> Result<Json<ConfigResponse>, HttpApiError> {
    let id = id.trim().to_owned();
    let mut next_cfg = state.disk_config();
    if !next_cfg.ai_gpu.profiles.contains_key(&id) {
        return Err(HttpApiError::not_found(format!(
            "profile `{id}` not found"
        )));
    }
    if next_cfg.ai_gpu.active_profile == id {
        return Err(HttpApiError::new(
            StatusCode::CONFLICT,
            ErrorCode::Conflict,
            format!("cannot delete currently active profile `{id}`"),
        ));
    }
    if next_cfg.ai_gpu.profiles.len() <= 1 {
        return Err(HttpApiError::new(
            StatusCode::CONFLICT,
            ErrorCode::Conflict,
            "cannot delete the last remaining VLM profile",
        ));
    }
    next_cfg.ai_gpu.profiles.remove(&id);
    state
        .apply_config_update(next_cfg)
        .await
        .map_err(map_daemon_error)?;
    Ok(Json(build_config_response(&state).await?))
}

async fn test_profile(
    State(state): State<AppState>,
    payload: Result<Json<TestProfileRequest>, JsonRejection>,
) -> Result<Json<TestProfileResponse>, HttpApiError> {
    let Json(req) = payload.map_err(|err| HttpApiError::bad_request(err.body_text()))?;
    let cfg = state.config();
    let saved_prof = req
        .profile_id
        .as_deref()
        .and_then(|id| cfg.ai_gpu.profiles.get(id));

    let base_url = req
        .base_url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| saved_prof.and_then(|p| p.base_url.clone()))
        .ok_or_else(|| HttpApiError::bad_request("base_url is required to test remote profile"))?;

    let mut api_key = req
        .api_key
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);

    if api_key.is_none() {
        let env_var = req
            .api_key_env
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or_else(|| saved_prof.and_then(|p| p.api_key_env.as_deref()));
        if let Some(var) = env_var
            && let Ok(val) = std::env::var(var)
            && !val.trim().is_empty()
        {
            api_key = Some(val.trim().to_owned());
        }
    }
    if api_key.is_none() {
        let key_file = req
            .api_key_file
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(std::path::PathBuf::from)
            .or_else(|| saved_prof.and_then(|p| p.api_key_file.clone()));
        if let Some(ref kf) = key_file
            && let Ok(expanded) = expand_path(kf)
            && let Ok(contents) = std::fs::read_to_string(expanded)
            && !contents.trim().is_empty()
        {
            api_key = Some(contents.trim().to_owned());
        }
    }

    let client = OpenAiVlmClient::new_remote(&base_url, None, api_key)
        .map_err(|err| HttpApiError::bad_request(err.to_string()))?;

    let probe_res = tokio::task::spawn_blocking(move || client.probe_models(Duration::from_secs(12)))
        .await
        .map_err(|err| HttpApiError::internal(format!("profile test task panicked: {err}")))?;

    match probe_res {
        Ok((status, models, latency_ms)) => {
            let ok = (200..300).contains(&status);
            let message = if ok {
                if models.is_empty() {
                    format!("Conectado (HTTP {status} em {latency_ms} ms)")
                } else {
                    format!(
                        "OK ({latency_ms} ms) · modelos: {}",
                        models.join(", ")
                    )
                }
            } else if status == 401 || status == 403 {
                format!("Falha de autenticação (HTTP {status}) — verifique a API Key")
            } else {
                format!("Servidor respondeu HTTP {status} ({latency_ms} ms)")
            };
            Ok(Json(TestProfileResponse {
                ok,
                status_code: Some(status),
                models,
                latency_ms,
                message,
            }))
        }
        Err(err) => Ok(Json(TestProfileResponse {
            ok: false,
            status_code: None,
            models: Vec::new(),
            latency_ms: 0,
            message: format!("Falha ao conectar: {err}"),
        })),
    }
}

async fn retriage_items(
    State(state): State<AppState>,
    payload: Result<Json<RetriageRequest>, JsonRejection>,
) -> Result<Json<RetriageResponse>, HttpApiError> {
    let Json(req) = payload.map_err(|err| HttpApiError::bad_request(err.body_text()))?;
    let limit = req.limit.unwrap_or(50).clamp(1, 500);
    let category = req.category.clone();
    let kind = req.kind.clone();
    let missing_summary = req.missing_summary;
    let now_secs = now_unix_secs();

    let resp = run_db(&state, move |db| {
        OrganizerService::enqueue_retriage_filtered(
            db,
            category.as_deref(),
            kind.as_deref(),
            missing_summary,
            limit,
            now_secs,
        )
    })
    .await?;

    if resp.enqueued > 0 {
        state.gpu_drain_notify.notify_one();
    }
    Ok(Json(resp))
}

fn map_daemon_error(err: DaemonError) -> HttpApiError {
    match err {
        DaemonError::Protocol(perr) => HttpApiError::new(
            StatusCode::UNPROCESSABLE_ENTITY,
            ErrorCode::ValidationFailed,
            perr.to_string(),
        ),
        DaemonError::Config(msg) => HttpApiError::bad_request(msg),
        other => HttpApiError::internal(other.to_string()),
    }
}

async fn compute_move_feedback_embedding(state: &AppState, item_id: Uuid) -> Option<Vec<u8>> {
    if !state.cpu_ai.text_available() {
        return None;
    }

    let text = run_db(state, move |db| {
        let Some(item) = items::get(db.conn(), item_id)? else {
            return Ok(None);
        };
        let file = files::get(db.conn(), item_id)?;
        let mut parts = Vec::new();
        if let Some(ref f) = file
            && !f.original_filename.trim().is_empty()
        {
            parts.push(f.original_filename.trim().to_owned());
        } else if !item.title.trim().is_empty() {
            parts.push(item.title.trim().to_owned());
        }
        if !item.summary.trim().is_empty() {
            parts.push(item.summary.trim().to_owned());
        }
        if let Some(ref domain) = item.origin_domain
            && !domain.trim().is_empty()
        {
            parts.push(domain.trim().to_owned());
        }
        if parts.is_empty() {
            Ok(None)
        } else {
            Ok(Some(parts.join("\n")))
        }
    })
    .await
    .ok()
    .flatten()?;

    let permit = state
        .cpu_ai
        .inference_semaphore()
        .acquire_owned()
        .await
        .ok()?;
    let cpu_ai = state.cpu_ai.clone();
    match tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let embedder = cpu_ai.text_embedder()?;
        let vec = embedder.embed_passage(&text)?;
        Ok::<_, CoreError>(f32_to_f16_le_bytes(&vec))
    })
    .await
    {
        Ok(Ok(bytes)) => Some(bytes),
        Ok(Err(err)) => {
            tracing::warn!(item_id = %item_id, error = %err, "failed to embed move feedback");
            None
        }
        Err(join_err) => {
            tracing::warn!(item_id = %item_id, error = %join_err, "move feedback embed task panicked");
            None
        }
    }
}

async fn list_people(
    State(state): State<AppState>,
    query_res: Result<Query<ListPeopleQuery>, QueryRejection>,
) -> Result<Json<ListPeopleResponse>, HttpApiError> {
    let query = extract_query(query_res)?;
    let include_unnamed = query.include_unnamed.unwrap_or(false);
    let include_ignored = query.include_ignored.unwrap_or(false);
    let min_faces = query.min_faces.unwrap_or(2);
    let limit = query.limit.unwrap_or(200).clamp(1, 500);

    let resp = run_db(&state, move |db| {
        people::list_people(db.conn(), include_unnamed, include_ignored, min_faces, limit)
    })
    .await?;
    Ok(Json(resp))
}

async fn patch_person(
    State(state): State<AppState>,
    AxumPath(raw_id): AxumPath<String>,
    payload: Result<Json<PatchPersonRequest>, JsonRejection>,
) -> Result<Json<PersonSummary>, HttpApiError> {
    let id = parse_uuid_param(&raw_id)?;
    let req = extract_json(payload)?;
    let tag_prefix = state.config().ai_faces.tag_prefix.clone();
    let now_secs = now_unix_secs();

    let updated = run_db(&state, move |db| {
        db.with_transaction(|tx| people::patch_person(tx, id, &req, &tag_prefix, now_secs))
    })
    .await?;

    Ok(Json(updated))
}

async fn merge_people(
    State(state): State<AppState>,
    payload: Result<Json<MergePeopleRequest>, JsonRejection>,
) -> Result<Json<MergePeopleResponse>, HttpApiError> {
    let req = extract_json(payload)?;
    let now_secs = now_unix_secs();

    let resp = run_db(&state, move |db| {
        db.with_transaction(|tx| people::merge_people(tx, req.source_id, req.target_id, now_secs))
    })
    .await?;

    Ok(Json(resp))
}

async fn get_face_crop(
    State(state): State<AppState>,
    AxumPath(raw_id): AxumPath<String>,
) -> Result<Response, HttpApiError> {
    let id = parse_uuid_param(&raw_id)?;
    let crop_key = run_db(&state, move |db| people::get_face_crop_key(db.conn(), id))
        .await?
        .filter(|k| !k.trim().is_empty())
        .ok_or_else(|| HttpApiError::not_found(format!("face crop {id} not found")))?;

    if !is_safe_face_crop_key(&crop_key) {
        return Err(HttpApiError::new(
            StatusCode::BAD_REQUEST,
            ErrorCode::ValidationFailed,
            "invalid face crop key",
        ));
    }

    let faces_root = state.config().paths.cache_dir.join("faces");
    let candidate = faces_root.join(&crop_key);
    let bytes = tokio::task::spawn_blocking(move || {
        let contained = validate_within_root(&candidate, &faces_root)?;
        let meta = match std::fs::metadata(&contained) {
            Ok(meta) => meta,
            Err(err) if err.kind() == ErrorKind::NotFound => {
                return Err(CoreError::NotFound(format!(
                    "face crop file `{crop_key}` not found"
                )));
            }
            Err(err) => return Err(CoreError::Io(err)),
        };
        if !meta.file_type().is_file() {
            return Err(CoreError::SecurityViolation(
                "face crop path is not a regular file".to_owned(),
            ));
        }
        std::fs::read(&contained).map_err(CoreError::Io)
    })
    .await
    .map_err(|err| HttpApiError::internal(format!("worker task panicked: {err}")))?
    .map_err(HttpApiError::from)?;

    let response = (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "image/webp"),
            (header::CACHE_CONTROL, "private, max-age=3600"),
        ],
        bytes,
    )
        .into_response();
    Ok(response)
}

#[allow(clippy::too_many_lines)]
async fn scan_faces(
    State(state): State<AppState>,
    payload: Result<Json<FacesScanRequest>, JsonRejection>,
) -> Result<Json<FacesScanResponse>, HttpApiError> {
    let req = match payload {
        Ok(Json(req)) => req,
        Err(_) => FacesScanRequest::default(),
    };
    let limit = req.limit.unwrap_or(200).clamp(1, 2000);
    let cfg = state.config();
    let models_ready = state.face_ai.is_ready(&cfg);
    if !models_ready {
        return Ok(Json(FacesScanResponse {
            enqueued: 0,
            skipped_illustrated: 0,
            skipped_existing: 0,
            models_ready: false,
            message: "Face ONNX models missing — run `casier models pull --faces` first."
                .to_owned(),
        }));
    }

    let cfg_owned = (*cfg).clone();
    let now_secs = now_unix_secs();
    let (enqueued, skipped_illustrated, skipped_existing) = run_db(&state, move |db| {
        let mut stmt = db.conn().prepare(
            "SELECT i.id, i.category_slug, f.mime_type, f.ext
             FROM items i
             JOIN file_entries f ON f.item_id = i.id
             WHERE i.kind = 'file'
               AND i.status NOT IN ('duplicate', 'missing', 'ignored')
               AND f.is_sidecar_of IS NULL
             ORDER BY i.created_at DESC",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, Option<String>>(1)?,
                row.get::<_, Option<String>>(2)?,
                row.get::<_, Option<String>>(3)?,
            ))
        })?;
        let mut candidates = Vec::new();
        for row in rows {
            candidates.push(row?);
        }
        drop(stmt);

        let mut enqueued = 0_usize;
        let mut skipped_illustrated = 0_usize;
        let mut skipped_existing = 0_usize;

        for (id_str, category_slug, mime_opt, ext_opt) in candidates {
            if enqueued >= limit {
                break;
            }
            let Ok(item_id) = Uuid::parse_str(&id_str) else {
                continue;
            };
            let mime = mime_opt.as_deref().unwrap_or("");
            let ext = ext_opt.as_deref().unwrap_or("");
            let is_image = crate::worker::is_face_image_candidate(mime, ext);
            let is_video = cfg_owned.ai_faces.include_video_keyframes
                && crate::worker::is_face_video_candidate(mime, ext);
            if !is_image && !is_video {
                continue;
            }
            if people::has_faces_for_item(db.conn(), item_id)? {
                skipped_existing += 1;
                continue;
            }
            if let Some(existing_job) =
                jobs::get_by_item_and_kind(db.conn(), item_id, JobKind::CpuFaces)?
                && matches!(
                    existing_job.status,
                    JobStatus::Done | JobStatus::Queued | JobStatus::Running
                )
            {
                skipped_existing += 1;
                continue;
            }
            let item_tags: Vec<String> = tags::list_for_item(db.conn(), item_id)?
                .into_iter()
                .map(|t| t.slug)
                .collect();
            if should_skip_illustrated(&cfg_owned, category_slug.as_deref(), &item_tags) {
                skipped_illustrated += 1;
                continue;
            }

            let _ = jobs::enqueue(
                db.conn(),
                &jobs::EnqueueJob {
                    item_id,
                    kind: JobKind::CpuFaces,
                    priority: -1,
                    max_attempts: 3,
                    run_after: now_secs,
                },
                now_secs,
            )?;
            enqueued += 1;
        }

        Ok((enqueued, skipped_illustrated, skipped_existing))
    })
    .await?;

    let message = if enqueued == 0 {
        format!(
            "No new eligible items queued (skipped {skipped_existing} existing, {skipped_illustrated} illustrated)."
        )
    } else if !cfg.ai_faces.enabled {
        format!(
            "Queued {enqueued} items for cpu_faces (enable People & Faces in Settings to process)."
        )
    } else {
        format!(
            "Queued {enqueued} items for local CPU face detection (skipped {skipped_existing} existing, {skipped_illustrated} illustrated)."
        )
    };

    Ok(Json(FacesScanResponse {
        enqueued,
        skipped_illustrated,
        skipped_existing,
        models_ready,
        message,
    }))
}
