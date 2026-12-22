//! Lightweight HTTP/1.1 + SSE client for `casierd` over Unix Domain Socket.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use bytes::Bytes;
use casier_protocol::{
    ApiError, DryRunResponse, ErrorCode, GpuActionResponse, InboxRequest, InboxResponse,
    IngestRequest, IngestResponse, ItemDetail, ListItemsQuery, ListItemsResponse, MoveRequest,
    MoveResponse, PinRequest, PinResponse, ProtocolError, SearchQuery, SearchResponse,
    SimilarFileRequest, SimilarQuery, SseEvent, StatusResponse, UndoRequest, UndoResponse,
};
use http::{Method, Request, StatusCode, header};
use http_body_util::{BodyExt, Full};
use hyper::client::conn::http1;
use hyper_util::rt::TokioIo;
use serde::Serialize;
use serde::de::DeserializeOwned;
use thiserror::Error;
use tokio::net::UnixStream;
use uuid::Uuid;

/// Errors returned by `casier` CLI operations.
#[derive(Debug, Error)]
pub enum CliError {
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

    /// Protocol configuration or path-expansion error.
    #[error(transparent)]
    Protocol(#[from] ProtocolError),

    /// Filesystem I/O failure.
    #[error("I/O error while {context}: {source}")]
    Io {
        /// High-level operation description.
        context: String,
        /// Underlying OS error.
        source: std::io::Error,
    },

    /// Attempted to initialize an already-existing config file without `--force`.
    #[error("config already exists at {path}; pass --force to overwrite")]
    ConfigExists {
        /// Existing config file path.
        path: PathBuf,
    },

    /// Invalid CLI argument value.
    #[error("invalid undo target `{value}`: expected `last`, a batch UUID, or an item UUID")]
    InvalidUndoTarget {
        /// Raw user argument.
        value: String,
    },

    /// Path could not be represented as UTF-8.
    #[error("invalid path {path}: {reason}")]
    InvalidPath {
        /// Offending path.
        path: PathBuf,
        /// Reason string.
        reason: String,
    },

    /// Standalone `casier-core` error (e.g. model manifest/download).
    #[error(transparent)]
    Core(#[from] casier_core::error::CoreError),

    /// Invalid arguments passed to `casier models`.
    #[error("{0}")]
    InvalidModelsArgs(String),

    /// Background blocking task failed to join.
    #[error("background task failed: {0}")]
    TaskJoin(String),

    /// Item has no file, mirror, or calendar path to reveal.
    #[error("item {id} has no local file, mirror, or calendar path to reveal")]
    NoRevealPath {
        /// Item UUID.
        id: Uuid,
    },
}

/// Async HTTP/1.1 + SSE client bound to a `casierd` Unix Domain Socket.
#[derive(Debug, Clone)]
pub struct CasierClient {
    socket_path: PathBuf,
}

impl CasierClient {
    /// Creates a new client targeting `socket_path`.
    pub fn new(socket_path: impl Into<PathBuf>) -> Self {
        Self {
            socket_path: socket_path.into(),
        }
    }

    /// Returns the configured Unix Domain Socket path.
    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    /// Queries `GET /v1/status`.
    pub async fn status(&self) -> Result<StatusResponse, CliError> {
        self.request_json::<(), _>(Method::GET, "/v1/status", None)
            .await
    }

    /// Queries `GET /v1/search`.
    pub async fn search(&self, query: &SearchQuery) -> Result<SearchResponse, CliError> {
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
    ) -> Result<SearchResponse, CliError> {
        let target = format!("/v1/search/similar/{id}");
        self.request_json(Method::POST, &target, Some(query)).await
    }

    /// Sends `POST /v1/search/similar-file`.
    pub async fn similar_file(&self, req: &SimilarFileRequest) -> Result<SearchResponse, CliError> {
        self.request_json(Method::POST, "/v1/search/similar-file", Some(req))
            .await
    }

    /// Queries `GET /v1/items`.
    pub async fn list_items(&self, query: &ListItemsQuery) -> Result<ListItemsResponse, CliError> {
        let mut pairs = Vec::new();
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
    pub async fn get_item(&self, id: Uuid) -> Result<ItemDetail, CliError> {
        let target = format!("/v1/items/{id}");
        self.request_json::<(), _>(Method::GET, &target, None).await
    }

    /// Sends `POST /v1/inbox` to capture a link, note, or calendar event.
    pub async fn inbox_add(&self, req: &InboxRequest) -> Result<InboxResponse, CliError> {
        self.request_json(Method::POST, "/v1/inbox", Some(req))
            .await
    }

    /// Sends `POST /v1/ingest`.
    pub async fn ingest(&self, req: &IngestRequest) -> Result<IngestResponse, CliError> {
        self.request_json(Method::POST, "/v1/ingest", Some(req))
            .await
    }

    /// Queries `GET /v1/dry-run`.
    pub async fn dry_run(&self) -> Result<DryRunResponse, CliError> {
        self.request_json::<(), _>(Method::GET, "/v1/dry-run", None)
            .await
    }

    /// Sends `POST /v1/items/{id}/move`.
    pub async fn move_item(&self, id: Uuid, req: &MoveRequest) -> Result<MoveResponse, CliError> {
        let target = format!("/v1/items/{id}/move");
        self.request_json(Method::POST, &target, Some(req)).await
    }

    /// Sends `POST /v1/items/{id}/pin`.
    pub async fn set_pin(&self, id: Uuid, pinned: bool) -> Result<PinResponse, CliError> {
        let target = format!("/v1/items/{id}/pin");
        let req = PinRequest { pinned };
        self.request_json(Method::POST, &target, Some(&req)).await
    }

    /// Sends `POST /v1/undo`.
    pub async fn undo(&self, req: &UndoRequest) -> Result<UndoResponse, CliError> {
        self.request_json(Method::POST, "/v1/undo", Some(req)).await
    }

    /// Sends `POST /v1/gpu/drain`.
    pub async fn gpu_drain(&self) -> Result<GpuActionResponse, CliError> {
        self.request_json::<(), _>(Method::POST, "/v1/gpu/drain", None)
            .await
    }

    /// Sends `POST /v1/gpu/evict`.
    pub async fn gpu_evict(&self) -> Result<GpuActionResponse, CliError> {
        self.request_json::<(), _>(Method::POST, "/v1/gpu/evict", None)
            .await
    }

    /// Streams Server-Sent Events from `GET /v1/events`.
    ///
    /// Stops cleanly when `on_event` returns `Ok(false)` or the server closes the stream.
    pub async fn stream_events<F>(&self, mut on_event: F) -> Result<(), CliError>
    where
        F: FnMut(SseEvent) -> Result<bool, CliError>,
    {
        let (mut sender, conn_task) = self.connect().await?;
        let req = Request::builder()
            .method(Method::GET)
            .uri("/v1/events")
            .header(header::HOST, "localhost")
            .header(header::ACCEPT, "text/event-stream")
            .body(Full::new(Bytes::new()))
            .map_err(|err| CliError::Http {
                context: "building GET /v1/events request".to_owned(),
                message: err.to_string(),
            })?;

        let response = sender
            .send_request(req)
            .await
            .map_err(|err| CliError::Http {
                context: "sending GET /v1/events".to_owned(),
                message: err.to_string(),
            })?;

        let status = response.status();
        let mut body = response.into_body();
        if !status.is_success() {
            let bytes = body
                .collect()
                .await
                .map_err(|err| CliError::Http {
                    context: "reading error body for GET /v1/events".to_owned(),
                    message: err.to_string(),
                })?
                .to_bytes();
            return Err(parse_api_error(status, &bytes));
        }

        let mut parser = SseParser::new();
        while let Some(frame_res) = body.frame().await {
            let frame = frame_res.map_err(|err| CliError::Http {
                context: "reading SSE stream chunk".to_owned(),
                message: err.to_string(),
            })?;
            if let Ok(chunk) = frame.into_data() {
                for sse_frame in parser.push(&chunk) {
                    if let Some(event) = decode_sse_event(&sse_frame)?
                        && !on_event(event)?
                    {
                        conn_task.abort();
                        return Ok(());
                    }
                }
            }
        }

        conn_task.abort();
        Ok(())
    }

    async fn connect(
        &self,
    ) -> Result<(http1::SendRequest<Full<Bytes>>, tokio::task::JoinHandle<()>), CliError> {
        let stream = UnixStream::connect(&self.socket_path)
            .await
            .map_err(|err| CliError::DaemonUnavailable {
                socket: self.socket_path.clone(),
                source: err,
            })?;
        let io = TokioIo::new(stream);
        let (sender, conn) = http1::handshake(io).await.map_err(|err| CliError::Http {
            context: format!("HTTP/1.1 handshake on {}", self.socket_path.display()),
            message: err.to_string(),
        })?;
        let conn_task = tokio::spawn(async move {
            let _ = conn.await;
        });
        Ok((sender, conn_task))
    }

    async fn request_json<Req, Resp>(
        &self,
        method: Method,
        target: &str,
        body: Option<&Req>,
    ) -> Result<Resp, CliError>
    where
        Req: Serialize,
        Resp: DeserializeOwned,
    {
        let context = format!("{method} {target}");
        let (mut sender, conn_task) = self.connect().await?;

        let mut builder = Request::builder()
            .method(method)
            .uri(target)
            .header(header::HOST, "localhost")
            .header(header::ACCEPT, "application/json");

        let payload = if let Some(req_body) = body {
            builder = builder.header(header::CONTENT_TYPE, "application/json");
            Bytes::from(serde_json::to_vec(req_body)?)
        } else {
            Bytes::new()
        };

        let request = builder
            .body(Full::new(payload))
            .map_err(|err| CliError::Http {
                context: format!("building {context}"),
                message: err.to_string(),
            })?;

        let response = sender
            .send_request(request)
            .await
            .map_err(|err| CliError::Http {
                context: format!("sending {context}"),
                message: err.to_string(),
            })?;

        let status = response.status();
        let raw_bytes = response
            .into_body()
            .collect()
            .await
            .map_err(|err| CliError::Http {
                context: format!("reading response body for {context}"),
                message: err.to_string(),
            })?
            .to_bytes();

        conn_task.abort();

        if !status.is_success() {
            return Err(parse_api_error(status, &raw_bytes));
        }

        Ok(serde_json::from_slice(&raw_bytes)?)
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
pub fn decode_sse_event(frame: &SseFrame) -> Result<Option<SseEvent>, CliError> {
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

fn parse_api_error(status: StatusCode, body: &[u8]) -> CliError {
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
    CliError::Api { status, error }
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
