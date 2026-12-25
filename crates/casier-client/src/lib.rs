//! Lightweight HTTP/1.1 keep-alive + SSE client for `casierd` over Unix Domain Socket.
//!
//! Intentionally depends only on `casier-protocol` and async HTTP transport crates —
//! zero SQLite, ONNX, NVML, or `casier-core` dependencies — so both `casier-cli` and
//! `casier-ui` share the exact same thin-client transport.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use bytes::Bytes;
use casier_protocol::{
    ApiError, ConfigResponse, DryRunResponse, ErrorCode, GpuActionResponse, InboxRequest,
    InboxResponse, IngestRequest, IngestResponse, ItemDetail, ListItemsQuery, ListItemsResponse,
    MetaResponse, ModelStatusResponse, MoveRequest, MoveResponse, PatchConfigRequest, PinRequest,
    PinResponse, RetriageRequest, RetriageResponse, SearchQuery, SearchResponse,
    SimilarFileRequest, SimilarQuery, SseEvent, StatusResponse, TestProfileRequest,
    TestProfileResponse, UndoRequest, UndoResponse, UpsertProfileRequest,
};
use http::{Method, Request, StatusCode, header};
use http_body_util::{BodyExt, Full};
use hyper::client::conn::http1;
use hyper_util::rt::TokioIo;
use serde::Serialize;
use serde::de::DeserializeOwned;
use thiserror::Error;
use tokio::net::UnixStream;
use tokio::sync::Mutex;
use uuid::Uuid;

const DEFAULT_MAX_IDLE_CONNS: usize = 4;

/// Errors returned by [`CasierClient`] transport and API operations.
#[derive(Debug, Error)]
pub enum ClientError {
    /// Failed to connect to the `casierd` Unix Domain Socket.
    #[error("cannot connect to casierd at {socket}: {source}. Start the daemon with `casierd`")]
    DaemonUnavailable {
        /// Socket path that was attempted.
        socket: PathBuf,
        /// Underlying OS error.
        source: std::io::Error,
    },

    /// Transport or HTTP protocol failure.
    #[error("HTTP error while {context}: {message}")]
    Http {
        /// High-level operation description.
        context: String,
        /// Error detail.
        message: String,
    },

    /// Non-2xx response returned by `casierd`.
    #[error("daemon returned HTTP {status} ({code}): {message}", code = .error.code, message = .error.message)]
    Api {
        /// HTTP status code.
        status: StatusCode,
        /// Structured error envelope from the daemon (or synthesized fallback).
        error: ApiError,
    },

    /// Failed to serialize/deserialize JSON or SSE payload.
    #[error("invalid JSON payload: {0}")]
    Json(#[from] serde_json::Error),
}

struct PooledConn {
    sender: http1::SendRequest<Full<Bytes>>,
    conn_task: tokio::task::JoinHandle<()>,
}

impl Drop for PooledConn {
    fn drop(&mut self) {
        self.conn_task.abort();
    }
}

/// Async HTTP/1.1 keep-alive + SSE client bound to a `casierd` Unix Domain Socket.
///
/// Cloning shares the same bounded idle keep-alive pool so concurrent bursts
/// (e.g. `GET /v1/thumbs/{id}` during grid scroll) reuse open UDS connections.
#[derive(Clone)]
pub struct CasierClient {
    socket_path: PathBuf,
    pool: Arc<Mutex<Vec<PooledConn>>>,
    max_idle: usize,
}

impl std::fmt::Debug for CasierClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CasierClient")
            .field("socket_path", &self.socket_path)
            .field("max_idle", &self.max_idle)
            .finish_non_exhaustive()
    }
}

impl CasierClient {
    /// Creates a new client targeting `socket_path` with a bounded keep-alive pool.
    #[must_use]
    pub fn new(socket_path: impl Into<PathBuf>) -> Self {
        Self::with_pool_size(socket_path, DEFAULT_MAX_IDLE_CONNS)
    }

    /// Creates a new client with an explicit idle keep-alive connection pool cap.
    #[must_use]
    pub fn with_pool_size(socket_path: impl Into<PathBuf>, max_idle: usize) -> Self {
        Self {
            socket_path: socket_path.into(),
            pool: Arc::new(Mutex::new(Vec::with_capacity(max_idle))),
            max_idle,
        }
    }

    /// Returns the configured Unix Domain Socket path.
    #[must_use]
    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    /// Returns the current number of idle keep-alive connections stored in the pool.
    pub async fn idle_connections(&self) -> usize {
        self.pool.lock().await.len()
    }

    /// Queries `GET /v1/status`.
    pub async fn status(&self) -> Result<StatusResponse, ClientError> {
        self.request_json::<(), _>(Method::GET, "/v1/status", None)
            .await
    }

    /// Queries `GET /v1/meta` (configured categories and sidebar flow counts).
    pub async fn meta(&self) -> Result<MetaResponse, ClientError> {
        self.request_json::<(), _>(Method::GET, "/v1/meta", None)
            .await
    }

    /// Queries `GET /v1/models`.
    pub async fn models(&self) -> Result<ModelStatusResponse, ClientError> {
        self.request_json::<(), _>(Method::GET, "/v1/models", None)
            .await
    }

    /// Queries `GET /v1/search`.
    pub async fn search(&self, query: &SearchQuery) -> Result<SearchResponse, ClientError> {
        let mut pairs = vec![
            ("q", query.q.clone()),
            ("mode", query.mode.as_str().to_owned()),
            ("limit", query.limit.to_string()),
        ];
        if let Some(kind) = query.kind {
            pairs.push(("kind", kind.as_str().to_owned()));
        }
        if let Some(status) = query.status {
            pairs.push(("status", status.as_str().to_owned()));
        }
        if let Some(ref category) = query.category_slug {
            pairs.push(("category_slug", category.clone()));
        }
        if let Some(ref tag) = query.tag {
            pairs.push(("tag", tag.clone()));
        }
        if let Some(ref cursor) = query.cursor {
            pairs.push(("cursor", cursor.clone()));
        }
        let target = format!("/v1/search{}", build_query(&pairs));
        self.request_json::<(), _>(Method::GET, &target, None).await
    }

    /// Sends `POST /v1/search/similar/{id}`.
    pub async fn similar_item(
        &self,
        id: Uuid,
        query: &SimilarQuery,
    ) -> Result<SearchResponse, ClientError> {
        let target = format!("/v1/search/similar/{id}");
        self.request_json(Method::POST, &target, Some(query)).await
    }

    /// Sends `POST /v1/search/similar-file`.
    pub async fn similar_file(
        &self,
        req: &SimilarFileRequest,
    ) -> Result<SearchResponse, ClientError> {
        self.request_json(Method::POST, "/v1/search/similar-file", Some(req))
            .await
    }

    /// Queries `GET /v1/items`.
    pub async fn list_items(
        &self,
        query: &ListItemsQuery,
    ) -> Result<ListItemsResponse, ClientError> {
        let mut pairs = Vec::new();
        if let Some(view) = query.view {
            pairs.push(("view", view.as_str().to_owned()));
        }
        if let Some(kind) = query.kind {
            pairs.push(("kind", kind.as_str().to_owned()));
        }
        if let Some(status) = query.status {
            pairs.push(("status", status.as_str().to_owned()));
        }
        if let Some(ref category) = query.category {
            pairs.push(("category", category.clone()));
        }
        if let Some(ref tag) = query.tag {
            pairs.push(("tag", tag.clone()));
        }
        if let Some(person_id) = query.person_id {
            pairs.push(("person_id", person_id.to_string()));
        }
        if let Some(pinned) = query.pinned {
            pairs.push(("pinned", pinned.to_string()));
        }
        if let Some(ref blake3) = query.blake3 {
            pairs.push(("blake3", blake3.clone()));
        }
        if let Some(ref path) = query.path {
            pairs.push(("path", path.clone()));
        }
        if let Some(exclude_sidecars) = query.exclude_sidecars {
            pairs.push(("exclude_sidecars", exclude_sidecars.to_string()));
        }
        if let Some(sort) = query.sort {
            pairs.push(("sort", sort.as_str().to_owned()));
        }
        if let Some(limit) = query.limit {
            pairs.push(("limit", limit.to_string()));
        }
        if let Some(ref cursor) = query.cursor {
            pairs.push(("cursor", cursor.clone()));
        }
        let target = format!("/v1/items{}", build_query(&pairs));
        self.request_json::<(), _>(Method::GET, &target, None).await
    }

    /// Queries `GET /v1/items/{id}`.
    pub async fn get_item(&self, id: Uuid) -> Result<ItemDetail, ClientError> {
        let target = format!("/v1/items/{id}");
        self.request_json::<(), _>(Method::GET, &target, None).await
    }

    /// Fetches raw `.webp` thumbnail bytes from `GET /v1/thumbs/{id}`.
    pub async fn thumb_bytes(&self, id: Uuid) -> Result<Bytes, ClientError> {
        let target = format!("/v1/thumbs/{id}");
        self.request_raw(Method::GET, &target, "image/webp", None, Bytes::new())
            .await
    }

    /// Fetches a high-resolution `.webp` preview from `GET /v1/items/{id}/preview`
    /// (with EXIF orientation applied and optional video keyframe index `0..=2`).
    pub async fn preview_bytes(
        &self,
        id: Uuid,
        max_edge: Option<u32>,
        frame: Option<usize>,
    ) -> Result<Bytes, ClientError> {
        let mut pairs = Vec::new();
        if let Some(edge) = max_edge {
            pairs.push(("max_edge", edge.to_string()));
        }
        if let Some(idx) = frame {
            pairs.push(("frame", idx.to_string()));
        }
        let target = format!("/v1/items/{id}/preview{}", build_query(&pairs));
        self.request_raw(Method::GET, &target, "image/webp", None, Bytes::new())
            .await
    }

    /// Queries `GET /v1/items/{id}/children` to list direct children (or recursive images) of a bundle.
    pub async fn bundle_children(
        &self,
        id: Uuid,
        subpath: Option<&str>,
        recursive_images: bool,
    ) -> Result<casier_protocol::BundleChildrenResponse, ClientError> {
        let mut pairs = Vec::new();
        if let Some(sub) = subpath
            && !sub.trim().is_empty()
        {
            pairs.push(("subpath", sub.to_owned()));
        }
        if recursive_images {
            pairs.push(("recursive_images", "true".to_owned()));
        }
        let target = format!("/v1/items/{id}/children{}", build_query(&pairs));
        self.request_json::<(), _>(Method::GET, &target, None).await
    }

    /// Fetches a `.webp` preview for a specific child file inside a bundle via
    /// `GET /v1/items/{id}/child-preview?rel=...&max_edge=...`.
    pub async fn bundle_child_preview_bytes(
        &self,
        id: Uuid,
        rel_path: &str,
        max_edge: Option<u32>,
    ) -> Result<Bytes, ClientError> {
        let mut pairs = vec![("rel", rel_path.to_owned())];
        if let Some(edge) = max_edge {
            pairs.push(("max_edge", edge.to_string()));
        }
        let target = format!("/v1/items/{id}/child-preview{}", build_query(&pairs));
        self.request_raw(Method::GET, &target, "image/webp", None, Bytes::new())
            .await
    }

    /// Sends `POST /v1/inbox` to capture a link, note, or calendar event.
    pub async fn inbox_add(&self, req: &InboxRequest) -> Result<InboxResponse, ClientError> {
        self.request_json(Method::POST, "/v1/inbox", Some(req))
            .await
    }

    /// Sends `POST /v1/ingest`.
    pub async fn ingest(&self, req: &IngestRequest) -> Result<IngestResponse, ClientError> {
        self.request_json(Method::POST, "/v1/ingest", Some(req))
            .await
    }

    /// Queries `GET /v1/dry-run`.
    pub async fn dry_run(&self) -> Result<DryRunResponse, ClientError> {
        self.request_json::<(), _>(Method::GET, "/v1/dry-run", None)
            .await
    }

    /// Sends `POST /v1/items/{id}/move`.
    pub async fn move_item(
        &self,
        id: Uuid,
        req: &MoveRequest,
    ) -> Result<MoveResponse, ClientError> {
        let target = format!("/v1/items/{id}/move");
        self.request_json(Method::POST, &target, Some(req)).await
    }

    /// Sends `POST /v1/items/{id}/pin`.
    pub async fn set_pin(&self, id: Uuid, pinned: bool) -> Result<PinResponse, ClientError> {
        let target = format!("/v1/items/{id}/pin");
        let req = PinRequest { pinned };
        self.request_json(Method::POST, &target, Some(&req)).await
    }

    /// Sends `POST /v1/undo`.
    pub async fn undo(&self, req: &UndoRequest) -> Result<UndoResponse, ClientError> {
        self.request_json(Method::POST, "/v1/undo", Some(req)).await
    }

    /// Sends `POST /v1/gpu/drain`.
    pub async fn gpu_drain(&self) -> Result<GpuActionResponse, ClientError> {
        self.request_json::<(), _>(Method::POST, "/v1/gpu/drain", None)
            .await
    }

    /// Sends `POST /v1/gpu/evict`.
    pub async fn gpu_evict(&self) -> Result<GpuActionResponse, ClientError> {
        self.request_json::<(), _>(Method::POST, "/v1/gpu/evict", None)
            .await
    }

    /// Queries `GET /v1/config` (redacted runtime config and VLM profiles).
    pub async fn get_config(&self) -> Result<ConfigResponse, ClientError> {
        self.request_json::<(), _>(Method::GET, "/v1/config", None)
            .await
    }

    /// Sends `PATCH /v1/config` to update settings or hot-swap the active VLM profile.
    pub async fn patch_config(
        &self,
        req: &PatchConfigRequest,
    ) -> Result<ConfigResponse, ClientError> {
        self.request_json(Method::PATCH, "/v1/config", Some(req))
            .await
    }

    /// Sends `POST /v1/config/profiles` to create a new local or remote VLM profile.
    pub async fn create_profile(
        &self,
        req: &UpsertProfileRequest,
    ) -> Result<ConfigResponse, ClientError> {
        self.request_json(Method::POST, "/v1/config/profiles", Some(req))
            .await
    }

    /// Sends `PUT /v1/config/profiles/{id}` to update an existing VLM profile.
    pub async fn update_profile(
        &self,
        id: &str,
        req: &UpsertProfileRequest,
    ) -> Result<ConfigResponse, ClientError> {
        let target = format!("/v1/config/profiles/{id}");
        self.request_json(Method::PUT, &target, Some(req)).await
    }

    /// Sends `DELETE /v1/config/profiles/{id}` to remove an inactive VLM profile.
    pub async fn delete_profile(&self, id: &str) -> Result<ConfigResponse, ClientError> {
        let target = format!("/v1/config/profiles/{id}");
        self.request_json::<(), _>(Method::DELETE, &target, None)
            .await
    }

    /// Sends `POST /v1/config/profiles/test` to probe `/v1/models` on a remote VLM endpoint.
    pub async fn test_profile(
        &self,
        req: &TestProfileRequest,
    ) -> Result<TestProfileResponse, ClientError> {
        self.request_json(Method::POST, "/v1/config/profiles/test", Some(req))
            .await
    }

    /// Sends `POST /v1/retriage` to re-enqueue `gpu_vlm` only for non-pinned images.
    pub async fn retriage(&self, req: &RetriageRequest) -> Result<RetriageResponse, ClientError> {
        self.request_json(Method::POST, "/v1/retriage", Some(req))
            .await
    }

    /// Sends `POST /v1/items/{id}/transcribe` to force-enqueue `audio_transcribe`.
    pub async fn transcribe_item(
        &self,
        item_id: Uuid,
    ) -> Result<casier_protocol::TranscribeResponse, ClientError> {
        let path = format!("/v1/items/{item_id}/transcribe");
        self.request_json::<(), _>(Method::POST, &path, None).await
    }

    /// Queries `GET /v1/people`.
    pub async fn list_people(
        &self,
        query: &casier_protocol::ListPeopleQuery,
    ) -> Result<casier_protocol::ListPeopleResponse, ClientError> {
        let mut pairs = Vec::new();
        if let Some(v) = query.include_unnamed {
            pairs.push(("include_unnamed", v.to_string()));
        }
        if let Some(v) = query.include_ignored {
            pairs.push(("include_ignored", v.to_string()));
        }
        if let Some(v) = query.min_faces {
            pairs.push(("min_faces", v.to_string()));
        }
        if let Some(v) = query.limit {
            pairs.push(("limit", v.to_string()));
        }
        let target = format!("/v1/people{}", build_query(&pairs));
        self.request_json::<(), _>(Method::GET, &target, None).await
    }

    /// Sends `PATCH /v1/people/{id}` to name, rename, or ignore a person cluster.
    pub async fn patch_person(
        &self,
        person_id: Uuid,
        req: &casier_protocol::PatchPersonRequest,
    ) -> Result<casier_protocol::PersonSummary, ClientError> {
        let path = format!("/v1/people/{person_id}");
        self.request_json(Method::PATCH, &path, Some(req)).await
    }

    /// Sends `POST /v1/people/merge` to merge two person clusters.
    pub async fn merge_people(
        &self,
        req: &casier_protocol::MergePeopleRequest,
    ) -> Result<casier_protocol::MergePeopleResponse, ClientError> {
        self.request_json(Method::POST, "/v1/people/merge", Some(req))
            .await
    }

    /// Fetches raw `96×96` `.webp` face avatar bytes from `GET /v1/faces/{id}/crop`.
    pub async fn face_crop_bytes(&self, face_id: Uuid) -> Result<Bytes, ClientError> {
        let path = format!("/v1/faces/{face_id}/crop");
        self.request_raw(Method::GET, &path, "image/webp", None, Bytes::new())
            .await
    }

    /// Sends `POST /v1/faces/scan` to enqueue retroactive `cpu_faces` jobs for eligible items.
    pub async fn scan_faces(
        &self,
        req: &casier_protocol::FacesScanRequest,
    ) -> Result<casier_protocol::FacesScanResponse, ClientError> {
        self.request_json(Method::POST, "/v1/faces/scan", Some(req))
            .await
    }

    /// Streams Server-Sent Events from `GET /v1/events` on a dedicated UDS connection.
    ///
    /// Stops cleanly when `on_event` returns `Ok(false)` or the server closes the stream.
    pub async fn stream_events<F, E>(&self, mut on_event: F) -> Result<(), E>
    where
        F: FnMut(SseEvent) -> Result<bool, E>,
        E: From<ClientError>,
    {
        let mut conn = self.connect_fresh().await?;
        let req = Request::builder()
            .method(Method::GET)
            .uri("/v1/events")
            .header(header::HOST, "localhost")
            .header(header::ACCEPT, "text/event-stream")
            .body(Full::new(Bytes::new()))
            .map_err(|err| {
                ClientError::Http {
                    context: "building GET /v1/events request".to_owned(),
                    message: err.to_string(),
                }
            })?;

        let response = conn.sender.send_request(req).await.map_err(|err| {
            ClientError::Http {
                context: "sending GET /v1/events".to_owned(),
                message: err.to_string(),
            }
        })?;

        let status = response.status();
        let mut body = response.into_body();
        if !status.is_success() {
            let bytes = body
                .collect()
                .await
                .map_err(|err| ClientError::Http {
                    context: "reading error body for GET /v1/events".to_owned(),
                    message: err.to_string(),
                })?
                .to_bytes();
            return Err(parse_api_error(status, &bytes).into());
        }

        let mut parser = SseParser::new();
        while let Some(frame_res) = body.frame().await {
            let frame = frame_res.map_err(|err| ClientError::Http {
                context: "reading SSE stream chunk".to_owned(),
                message: err.to_string(),
            })?;
            if let Ok(chunk) = frame.into_data() {
                for sse_frame in parser.push(&chunk) {
                    if let Some(event) = decode_sse_event(&sse_frame)?
                        && !on_event(event)?
                    {
                        return Ok(());
                    }
                }
            }
        }

        Ok(())
    }

    async fn connect_fresh(&self) -> Result<PooledConn, ClientError> {
        let stream = UnixStream::connect(&self.socket_path)
            .await
            .map_err(|err| ClientError::DaemonUnavailable {
                socket: self.socket_path.clone(),
                source: err,
            })?;
        let io = TokioIo::new(stream);
        let (sender, conn) = http1::handshake(io)
            .await
            .map_err(|err| ClientError::Http {
                context: format!("HTTP/1.1 handshake on {}", self.socket_path.display()),
                message: err.to_string(),
            })?;
        let conn_task = tokio::spawn(async move {
            let _ = conn.await;
        });
        Ok(PooledConn { sender, conn_task })
    }

    async fn checkout_conn(&self) -> Result<(PooledConn, bool), ClientError> {
        loop {
            let candidate = {
                let mut guard = self.pool.lock().await;
                guard.pop()
            };
            let Some(mut conn) = candidate else {
                let fresh = self.connect_fresh().await?;
                return Ok((fresh, false));
            };
            if !conn.conn_task.is_finished() && conn.sender.ready().await.is_ok() {
                return Ok((conn, true));
            }
            // Stale idle connection dropped automatically via PooledConn::drop.
        }
    }

    async fn checkin_conn(&self, conn: PooledConn) {
        if self.max_idle == 0 || conn.conn_task.is_finished() || !conn.sender.is_ready() {
            return;
        }
        let mut guard = self.pool.lock().await;
        if guard.len() < self.max_idle {
            guard.push(conn);
        }
    }

    async fn request_json<Req, Resp>(
        &self,
        method: Method,
        target: &str,
        body: Option<&Req>,
    ) -> Result<Resp, ClientError>
    where
        Req: Serialize,
        Resp: DeserializeOwned,
    {
        let (content_type, payload) = if let Some(req_body) = body {
            (
                Some("application/json"),
                Bytes::from(serde_json::to_vec(req_body)?),
            )
        } else {
            (None, Bytes::new())
        };
        let raw_bytes = self
            .request_raw(method, target, "application/json", content_type, payload)
            .await?;
        Ok(serde_json::from_slice(&raw_bytes)?)
    }

    async fn request_raw(
        &self,
        method: Method,
        target: &str,
        accept: &str,
        content_type: Option<&str>,
        payload: Bytes,
    ) -> Result<Bytes, ClientError> {
        let context = format!("{method} {target}");
        let (mut conn, from_pool) = self.checkout_conn().await?;

        let build_req = |body_bytes: Bytes| -> Result<Request<Full<Bytes>>, ClientError> {
            let mut builder = Request::builder()
                .method(method.clone())
                .uri(target)
                .header(header::HOST, "localhost")
                .header(header::ACCEPT, accept);
            if let Some(ct) = content_type {
                builder = builder.header(header::CONTENT_TYPE, ct);
            }
            builder.body(Full::new(body_bytes)).map_err(|err| {
                ClientError::Http {
                    context: format!("building {context}"),
                    message: err.to_string(),
                }
            })
        };

        let response = match conn.sender.send_request(build_req(payload.clone())?).await {
            Ok(resp) => resp,
            Err(_err) if from_pool && method == Method::GET => {
                // Server closed an idle pooled keep-alive socket between ready() and send_request().
                drop(conn);
                conn = self.connect_fresh().await?;
                conn.sender
                    .send_request(build_req(payload)?)
                    .await
                    .map_err(|retry_err| ClientError::Http {
                        context: format!("sending {context} (after keep-alive reconnect)"),
                        message: retry_err.to_string(),
                    })?
            }
            Err(err) => {
                return Err(ClientError::Http {
                    context: format!("sending {context}"),
                    message: err.to_string(),
                });
            }
        };

        let status = response.status();
        let should_close = response
            .headers()
            .get(header::CONNECTION)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v.eq_ignore_ascii_case("close"));

        let raw_bytes = response
            .into_body()
            .collect()
            .await
            .map_err(|err| ClientError::Http {
                context: format!("reading response body for {context}"),
                message: err.to_string(),
            })?
            .to_bytes();

        if !should_close {
            self.checkin_conn(conn).await;
        }

        if !status.is_success() {
            return Err(parse_api_error(status, &raw_bytes));
        }

        Ok(raw_bytes)
    }
}

/// Raw Server-Sent Event frame emitted by [`SseParser`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SseFrame {
    /// Optional `event:` field value.
    pub event: Option<String>,
    /// Joined `data:` field lines separated by `\n`.
    pub data: String,
}

/// Incremental, chunk-boundary-safe parser for `text/event-stream`.
#[derive(Debug, Default)]
pub struct SseParser {
    buf: Vec<u8>,
    current_event: Option<String>,
    data_lines: Vec<String>,
    saw_data: bool,
}

impl SseParser {
    /// Creates an empty parser state machine.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Feeds raw bytes from an HTTP chunk and returns all complete SSE frames.
    pub fn push(&mut self, chunk: &[u8]) -> Vec<SseFrame> {
        self.buf.extend_from_slice(chunk);
        let mut frames = Vec::new();

        while let Some(line_bytes) = self.next_line() {
            let line = String::from_utf8_lossy(&line_bytes);
            if line.is_empty() {
                if self.saw_data {
                    frames.push(SseFrame {
                        event: self.current_event.take(),
                        data: self.data_lines.join("\n"),
                    });
                    self.data_lines.clear();
                    self.saw_data = false;
                } else {
                    self.current_event = None;
                }
                continue;
            }

            if line.starts_with(':') {
                continue;
            }

            let (field, value) = match line.split_once(':') {
                Some((field, raw_val)) => {
                    let trimmed = raw_val.strip_prefix(' ').unwrap_or(raw_val);
                    (field, trimmed)
                }
                None => (line.as_ref(), ""),
            };

            match field {
                "event" => {
                    self.current_event = if value.is_empty() {
                        None
                    } else {
                        Some(value.to_owned())
                    };
                }
                "data" => {
                    self.data_lines.push(value.to_owned());
                    self.saw_data = true;
                }
                _ => {}
            }
        }

        frames
    }

    fn next_line(&mut self) -> Option<Vec<u8>> {
        let mut idx = 0;
        while idx < self.buf.len() {
            match self.buf[idx] {
                b'\n' => {
                    let line = self.buf[..idx].to_vec();
                    self.buf.drain(..=idx);
                    return Some(line);
                }
                b'\r' => {
                    if idx + 1 == self.buf.len() {
                        // Wait for next byte so CRLF split across chunks is handled once.
                        return None;
                    }
                    let line = self.buf[..idx].to_vec();
                    let drain_end = if self.buf[idx + 1] == b'\n' {
                        idx + 2
                    } else {
                        idx + 1
                    };
                    self.buf.drain(..drain_end);
                    return Some(line);
                }
                _ => idx += 1,
            }
        }
        None
    }
}

/// Decodes a raw [`SseFrame`] into a typed [`SseEvent`].
///
/// Accepts both tagged JSON payloads (`{"event":"...","data":{...}}`) and Axum's
/// split format (`event: <name>` + `data: {...}`).
pub fn decode_sse_event(frame: &SseFrame) -> Result<Option<SseEvent>, ClientError> {
    if frame.data.trim().is_empty() {
        return Ok(None);
    }
    if let Ok(event) = serde_json::from_str::<SseEvent>(&frame.data) {
        return Ok(Some(event));
    }
    if let Some(ref event_name) = frame.event
        && event_name != "message"
    {
        let payload: serde_json::Value = serde_json::from_str(&frame.data)?;
        let wrapped = serde_json::json!({
            "event": event_name,
            "data": payload,
        });
        return Ok(Some(serde_json::from_value::<SseEvent>(wrapped)?));
    }
    Ok(Some(serde_json::from_str::<SseEvent>(&frame.data)?))
}

fn parse_api_error(status: StatusCode, body: &[u8]) -> ClientError {
    let error = serde_json::from_slice::<ApiError>(body).unwrap_or_else(|_| {
        let message = String::from_utf8_lossy(body).trim().to_owned();
        let message = if message.is_empty() {
            status
                .canonical_reason()
                .unwrap_or("request failed")
                .to_owned()
        } else {
            message
        };
        ApiError {
            code: status_to_error_code(status),
            message,
            details: None,
        }
    });
    ClientError::Api { status, error }
}

const fn status_to_error_code(status: StatusCode) -> ErrorCode {
    match status.as_u16() {
        400 => ErrorCode::BadRequest,
        404 => ErrorCode::NotFound,
        409 => ErrorCode::Conflict,
        422 => ErrorCode::ValidationFailed,
        429 | 503 => ErrorCode::GpuBusy,
        _ => ErrorCode::Internal,
    }
}

fn build_query(pairs: &[(&str, String)]) -> String {
    if pairs.is_empty() {
        return String::new();
    }
    let mut out = String::from("?");
    for (idx, (key, value)) in pairs.iter().enumerate() {
        if idx > 0 {
            out.push('&');
        }
        out.push_str(&encode_query_component(key));
        out.push('=');
        out.push_str(&encode_query_component(value));
    }
    out
}

/// Percent-encodes a single URL query key or value per RFC 3986 unreserved bytes.
#[must_use]
pub fn encode_query_component(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for byte in input.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(char::from(byte));
        } else {
            let _ = write!(out, "%{byte:02X}");
        }
    }
    out
}
