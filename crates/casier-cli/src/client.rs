//! CLI error envelope and thin wrapper around `casier-client`.

use std::path::{Path, PathBuf};

pub use casier_client::{
    ClientError, SseFrame, SseParser, decode_sse_event, encode_query_component,
};
use casier_protocol::{
    ApiError, DryRunResponse, GpuActionResponse, InboxRequest, InboxResponse, IngestRequest,
    IngestResponse, ItemDetail, ListItemsQuery, ListItemsResponse, MetaResponse, MoveRequest,
    MoveResponse, PinResponse, ProtocolError, SearchQuery, SearchResponse, SimilarFileRequest,
    SimilarQuery, SseEvent, StatusResponse, UndoRequest, UndoResponse,
};
use http::StatusCode;
use thiserror::Error;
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

    /// Invalid UUID passed on the command line.
    #[error("invalid UUID `{value}`")]
    InvalidUuid {
        /// Raw argument value supplied by the user.
        value: String,
    },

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

impl From<ClientError> for CliError {
    fn from(err: ClientError) -> Self {
        match err {
            ClientError::DaemonUnavailable { socket, source } => {
                Self::DaemonUnavailable { socket, source }
            }
            ClientError::Http { context, message } => Self::Http { context, message },
            ClientError::Api { status, error } => Self::Api { status, error },
            ClientError::Json(inner) => Self::Json(inner),
        }
    }
}

/// Async HTTP/1.1 + SSE client bound to a `casierd` Unix Domain Socket.
#[derive(Debug, Clone)]
pub struct CasierClient {
    inner: casier_client::CasierClient,
}

impl CasierClient {
    /// Creates a new client targeting `socket_path`.
    pub fn new(socket_path: impl Into<PathBuf>) -> Self {
        Self {
            inner: casier_client::CasierClient::new(socket_path),
        }
    }

    /// Returns the configured Unix Domain Socket path.
    pub fn socket_path(&self) -> &Path {
        self.inner.socket_path()
    }

    /// Queries `GET /v1/status`.
    pub async fn status(&self) -> Result<StatusResponse, CliError> {
        Ok(self.inner.status().await?)
    }

    /// Queries `GET /v1/meta`.
    pub async fn meta(&self) -> Result<MetaResponse, CliError> {
        Ok(self.inner.meta().await?)
    }

    /// Queries `GET /v1/search`.
    pub async fn search(&self, query: &SearchQuery) -> Result<SearchResponse, CliError> {
        Ok(self.inner.search(query).await?)
    }

    /// Sends `POST /v1/search/similar/{id}`.
    pub async fn similar_item(
        &self,
        id: Uuid,
        query: &SimilarQuery,
    ) -> Result<SearchResponse, CliError> {
        Ok(self.inner.similar_item(id, query).await?)
    }

    /// Sends `POST /v1/search/similar-file`.
    pub async fn similar_file(&self, req: &SimilarFileRequest) -> Result<SearchResponse, CliError> {
        Ok(self.inner.similar_file(req).await?)
    }

    /// Queries `GET /v1/items`.
    pub async fn list_items(&self, query: &ListItemsQuery) -> Result<ListItemsResponse, CliError> {
        Ok(self.inner.list_items(query).await?)
    }

    /// Queries `GET /v1/items/{id}`.
    pub async fn get_item(&self, id: Uuid) -> Result<ItemDetail, CliError> {
        Ok(self.inner.get_item(id).await?)
    }

    /// Sends `POST /v1/inbox` to capture a link, note, or calendar event.
    pub async fn inbox_add(&self, req: &InboxRequest) -> Result<InboxResponse, CliError> {
        Ok(self.inner.inbox_add(req).await?)
    }

    /// Sends `POST /v1/ingest`.
    pub async fn ingest(&self, req: &IngestRequest) -> Result<IngestResponse, CliError> {
        Ok(self.inner.ingest(req).await?)
    }

    /// Queries `GET /v1/dry-run`.
    pub async fn dry_run(&self) -> Result<DryRunResponse, CliError> {
        Ok(self.inner.dry_run().await?)
    }

    /// Sends `POST /v1/items/{id}/move`.
    pub async fn move_item(&self, id: Uuid, req: &MoveRequest) -> Result<MoveResponse, CliError> {
        Ok(self.inner.move_item(id, req).await?)
    }

    /// Sends `POST /v1/items/{id}/pin`.
    pub async fn set_pin(&self, id: Uuid, pinned: bool) -> Result<PinResponse, CliError> {
        Ok(self.inner.set_pin(id, pinned).await?)
    }

    /// Sends `POST /v1/undo`.
    pub async fn undo(&self, req: &UndoRequest) -> Result<UndoResponse, CliError> {
        Ok(self.inner.undo(req).await?)
    }

    /// Sends `POST /v1/gpu/drain`.
    pub async fn gpu_drain(&self) -> Result<GpuActionResponse, CliError> {
        Ok(self.inner.gpu_drain().await?)
    }

    /// Sends `POST /v1/gpu/evict`.
    pub async fn gpu_evict(&self) -> Result<GpuActionResponse, CliError> {
        Ok(self.inner.gpu_evict().await?)
    }

    /// Sends `POST /v1/retriage`.
    pub async fn retriage(
        &self,
        req: &casier_protocol::RetriageRequest,
    ) -> Result<casier_protocol::RetriageResponse, CliError> {
        Ok(self.inner.retriage(req).await?)
    }

    /// Sends `POST /v1/items/{id}/transcribe`.
    pub async fn transcribe_item(
        &self,
        id: Uuid,
    ) -> Result<casier_protocol::TranscribeResponse, CliError> {
        Ok(self.inner.transcribe_item(id).await?)
    }

    /// Sends `POST /v1/faces/scan`.
    pub async fn scan_faces(
        &self,
        req: &casier_protocol::FacesScanRequest,
    ) -> Result<casier_protocol::FacesScanResponse, CliError> {
        Ok(self.inner.scan_faces(req).await?)
    }

    /// Streams Server-Sent Events from `GET /v1/events`.
    pub async fn stream_events<F>(&self, on_event: F) -> Result<(), CliError>
    where
        F: FnMut(SseEvent) -> Result<bool, CliError>,
    {
        self.inner.stream_events(on_event).await
    }
}
