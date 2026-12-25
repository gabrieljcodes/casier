//! Request, response, telemetry, error, and SSE DTOs for `/v1/*` daemon routes.

use std::fmt;
use std::path::PathBuf;
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::config::{UiLocale, VlmProfileKind};
use crate::domain::{
    BundleArchetype, EventEntry, FileEntry, GpuState, Item, ItemKind, ItemRelation, ItemStatus,
    ItemVectorMeta, JobKind, JobStatus, LedgerOp, LedgerOpKind, RelationKind, SearchMode,
    TagAssignment, TranscriptSource,
};
use crate::error::ProtocolError;

/// Canonical API error code returned by daemon routes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorCode {
    /// Request syntax or parameter validation failed.
    BadRequest,
    /// Semantic validation failed on a payload or config value.
    ValidationFailed,
    /// Requested resource does not exist.
    NotFound,
    /// Operation conflicts with current item or job state.
    Conflict,
    /// GPU scheduler is busy with an external process or VRAM floor.
    GpuBusy,
    /// Required dependency or subsystem is unavailable.
    Unavailable,
    /// Unexpected internal error.
    Internal,
}

impl ErrorCode {
    /// Returns the canonical `snake_case` identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BadRequest => "bad_request",
            Self::ValidationFailed => "validation_failed",
            Self::NotFound => "not_found",
            Self::Conflict => "conflict",
            Self::GpuBusy => "gpu_busy",
            Self::Unavailable => "unavailable",
            Self::Internal => "internal",
        }
    }
}

impl fmt::Display for ErrorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ErrorCode {
    type Err = ProtocolError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "bad_request" => Ok(Self::BadRequest),
            "validation_failed" => Ok(Self::ValidationFailed),
            "not_found" => Ok(Self::NotFound),
            "conflict" => Ok(Self::Conflict),
            "gpu_busy" => Ok(Self::GpuBusy),
            "unavailable" => Ok(Self::Unavailable),
            "internal" => Ok(Self::Internal),
            other => Err(ProtocolError::InvalidEnumValue {
                enum_name: "ErrorCode",
                value: other.to_owned(),
            }),
        }
    }
}

/// Structured error envelope returned by `/v1/*` routes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApiError {
    /// Machine-readable error code.
    pub code: ErrorCode,
    /// Human-readable error message.
    pub message: String,
    /// Optional structured context.
    #[serde(default)]
    pub details: Option<serde_json::Value>,
}

/// Currently executing `gpu_vlm` classification job exposed in [`GpuTelemetry`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActiveVlmJob {
    /// Item `UUIDv7` currently being analyzed.
    pub item_id: Uuid,
    /// Short display filename (e.g. `"sketch.png"`).
    pub filename: String,
    /// Unix epoch timestamp (seconds) when VLM inference began.
    pub started_at: i64,
    /// Active VLM profile label or model identifier.
    pub profile_label: String,
    /// `true` when executed against a remote OpenAI-compatible server.
    pub is_remote: bool,
}

/// Summary of a recently completed `gpu_vlm` classification job.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecentVlmActivity {
    /// Classified item `UUIDv7`.
    pub item_id: Uuid,
    /// Short display filename.
    pub filename: String,
    /// Assigned category slug, if any.
    #[serde(default)]
    pub category_slug: Option<String>,
    /// Up to a few top tags attached during classification.
    #[serde(default)]
    pub tags: Vec<String>,
    /// Unix epoch timestamp (seconds) when classification completed.
    pub completed_at: i64,
    /// Measured wall-clock inference duration in seconds.
    pub duration_secs: f32,
}

/// Live GPU telemetry and scheduler status snapshot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpuTelemetry {
    /// Current GPU scheduler state.
    pub state: GpuState,
    /// GPU device name reported by NVML, when available.
    pub device_name: Option<String>,
    /// Currently free VRAM in MiB, when available.
    pub free_vram_mib: Option<u32>,
    /// Total VRAM in MiB, when available.
    pub total_vram_mib: Option<u32>,
    /// Instantaneous GPU utilization percentage, when available.
    pub util_instant_pct: Option<u8>,
    /// Moving-average GPU utilization percentage over `util_window_secs`.
    pub util_avg_pct: Option<f32>,
    /// Moving-average window length in seconds.
    pub util_window_secs: u64,
    /// Configured active VLM profile key.
    pub active_profile: String,
    /// Model ID currently loaded in VRAM, if any.
    pub loaded_model: Option<String>,
    /// Name of the blocked external process currently occupying the GPU, if any.
    pub blocked_by_process: Option<String>,
    /// OS process ID of the managed `llama-server` subprocess, if running.
    #[serde(default)]
    pub child_pid: Option<u32>,
    /// Total number of mid-batch or idle-safe GPU preemptions since daemon start.
    #[serde(default)]
    pub preemptions: u64,
    /// `true` when the active VLM profile routes to a remote OpenAI-compatible server.
    #[serde(default)]
    pub is_remote: bool,
    /// Human-readable active VLM profile label.
    #[serde(default)]
    pub profile_label: Option<String>,
    /// Currently executing `gpu_vlm` job, when actively classifying.
    #[serde(default)]
    pub active_job: Option<ActiveVlmJob>,
    /// Up to 5 most recently completed `gpu_vlm` jobs (newest first).
    #[serde(default)]
    pub recent_completions: Vec<RecentVlmActivity>,
    /// Number of `gpu_vlm` jobs completed since daemon start.
    #[serde(default)]
    pub completed_session_count: u64,
    /// Rolling average seconds per classified item across the last ~10 jobs.
    #[serde(default)]
    pub avg_secs_per_item: Option<f32>,
    /// Filename of the most recently classified item.
    #[serde(default)]
    pub last_completed_filename: Option<String>,
    /// Category slug assigned to the most recently classified item.
    #[serde(default)]
    pub last_completed_category: Option<String>,
    /// Unix epoch timestamp (seconds) of the most recent completion.
    #[serde(default)]
    pub last_completed_at: Option<i64>,
    /// Queued `gpu_vlm` jobs waiting for classification.
    #[serde(default)]
    pub queue_pending: u64,
    /// Queued Tier 1 CPU jobs (`cpu_extract`, `cpu_embed`, `cpu_ocr`).
    #[serde(default)]
    pub cpu_queue_pending: u64,
}

/// Response payload for `POST /v1/gpu/drain` and `POST /v1/gpu/evict`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuActionResponse {
    /// Resulting GPU scheduler state.
    pub state: GpuState,
    /// Human-readable action summary.
    pub message: String,
}

/// Live CPU embedding runtime and vector arena counts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CpuRuntimeStatus {
    /// Whether the visual ONNX embedder is currently loaded in memory.
    pub visual_loaded: bool,
    /// Whether the text ONNX embedder is currently loaded in memory.
    pub text_loaded: bool,
    /// Number of vectors currently held in the visual arena.
    pub visual_vectors: usize,
    /// Number of vectors currently held in the text arena.
    pub text_vectors: usize,
}

/// Response payload for `GET /v1/status`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StatusResponse {
    /// Daemon version string.
    pub version: String,
    /// Whether `dry_run` mode is active.
    pub dry_run: bool,
    /// Daemon uptime in seconds.
    pub uptime_secs: u64,
    /// Current GPU telemetry snapshot.
    pub gpu: GpuTelemetry,
    /// Number of queued background jobs.
    pub queued_jobs: u64,
    /// Number of currently running background jobs.
    pub running_jobs: u64,
    /// Number of failed jobs awaiting inspection/retry.
    pub failed_jobs: u64,
    /// Total number of tracked items.
    pub total_items: u64,
    /// Number of items currently in cooling state.
    pub cooling_items: u64,
    /// Number of items awaiting user review.
    pub needs_review_items: u64,
    /// Whether filesystem watchers are currently active.
    #[serde(default)]
    pub watcher_active: bool,
    /// Optional Tier 1 CPU AI session and vector arena telemetry.
    #[serde(default)]
    pub cpu_ai: Option<CpuRuntimeStatus>,
}

/// Retrieval channel contributing to a search hit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SearchMatchSource {
    /// BM25 match from SQLite FTS5.
    Fts,
    /// Visual similarity match from `SigLIP` 2.
    Visual,
    /// Semantic text similarity match from multilingual-e5-small.
    Text,
    /// Exact filter/filename/hash match.
    Exact,
    /// Combined via Reciprocal Rank Fusion.
    Hybrid,
}

impl SearchMatchSource {
    /// Returns the canonical `snake_case` identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fts => "fts",
            Self::Visual => "visual",
            Self::Text => "text",
            Self::Exact => "exact",
            Self::Hybrid => "hybrid",
        }
    }
}

impl fmt::Display for SearchMatchSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for SearchMatchSource {
    type Err = ProtocolError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "fts" => Ok(Self::Fts),
            "visual" => Ok(Self::Visual),
            "text" => Ok(Self::Text),
            "exact" => Ok(Self::Exact),
            "hybrid" => Ok(Self::Hybrid),
            other => Err(ProtocolError::InvalidEnumValue {
                enum_name: "SearchMatchSource",
                value: other.to_owned(),
            }),
        }
    }
}

/// Default result limit for [`SearchQuery`].
const fn default_search_limit() -> usize {
    30
}

/// Query payload for `GET /v1/search` or `POST /v1/search`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SearchQuery {
    /// Free-text or multimodal query string.
    pub q: String,
    /// Retrieval mode (`all`, `visual`, `text`, `links`).
    #[serde(default)]
    pub mode: SearchMode,
    /// Optional filter by item kind.
    #[serde(default)]
    pub kind: Option<ItemKind>,
    /// Optional filter by item status.
    #[serde(default)]
    pub status: Option<ItemStatus>,
    /// Optional filter by category slug.
    #[serde(default)]
    pub category_slug: Option<String>,
    /// Optional filter by canonical tag slug.
    #[serde(default)]
    pub tag: Option<String>,
    /// Maximum hits to return.
    #[serde(default = "default_search_limit")]
    pub limit: usize,
    /// Optional opaque pagination cursor.
    #[serde(default)]
    pub cursor: Option<String>,
}

/// Single ranked search hit returned by `/v1/search`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchHit {
    /// Core item row.
    pub item: Item,
    /// Attached file metadata for file items.
    pub file: Option<FileEntry>,
    /// Canonical tag slugs attached to this item.
    pub tags: Vec<String>,
    /// Final fused or channel score.
    pub score: f32,
    /// Retrieval sources contributing to this hit.
    pub sources: Vec<SearchMatchSource>,
    /// Optional highlighted excerpt snippet.
    pub snippet: Option<String>,
}

/// Response payload for `/v1/search`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchResponse {
    /// Echoed raw query string.
    pub query: String,
    /// Mode used to execute the search.
    pub mode: SearchMode,
    /// Ranked hits.
    pub hits: Vec<SearchHit>,
    /// Number of hits returned in this page.
    pub total_returned: usize,
    /// Optional cursor for fetching the next page.
    pub next_cursor: Option<String>,
    /// Query latency in milliseconds.
    pub took_ms: u64,
}

/// Query payload for `POST /v1/search/similar/{id}`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SimilarQuery {
    /// Optional search mode override (`all`, `visual`, `text`, `links`).
    pub mode: Option<SearchMode>,
    /// Optional maximum number of similar items to return.
    pub limit: Option<usize>,
    /// Optional filter by category slug.
    pub category: Option<String>,
    /// Optional filter by canonical tag slug.
    pub tag: Option<String>,
}

/// Request payload for `POST /v1/search/similar-file`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimilarFileRequest {
    /// Absolute path to the local image file used as query.
    pub path: PathBuf,
    /// Optional maximum number of similar items to return.
    #[serde(default)]
    pub limit: Option<usize>,
}

/// Role of a managed local model artifact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelKind {
    /// Visual/multimodal embedding ONNX artifact (`SigLIP` 2).
    Visual,
    /// Text embedding ONNX artifact (`multilingual-e5-small`).
    Text,
    /// Primary local VLM GGUF weights.
    Vlm,
    /// Multimodal projector (`mmproj`) GGUF weights.
    Mmproj,
    /// Speech-to-text GGML model (`whisper-cli`).
    Asr,
    /// Voice Activity Detection GGML model (`ggml-silero-*.bin`).
    Vad,
    /// Local CPU face detection ONNX model (`SCRFD`).
    FaceDetector,
    /// Local CPU face recognition ONNX model (`ArcFace`).
    FaceRecognizer,
}

impl ModelKind {
    /// All variants in declaration order.
    pub const ALL: &'static [Self] = &[
        Self::Visual,
        Self::Text,
        Self::Vlm,
        Self::Mmproj,
        Self::Asr,
        Self::Vad,
        Self::FaceDetector,
        Self::FaceRecognizer,
    ];

    /// Returns the canonical `snake_case` identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Visual => "visual",
            Self::Text => "text",
            Self::Vlm => "vlm",
            Self::Mmproj => "mmproj",
            Self::Asr => "asr",
            Self::Vad => "vad",
            Self::FaceDetector => "face_detector",
            Self::FaceRecognizer => "face_recognizer",
        }
    }
}

impl fmt::Display for ModelKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ModelKind {
    type Err = ProtocolError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "visual" => Ok(Self::Visual),
            "text" => Ok(Self::Text),
            "vlm" => Ok(Self::Vlm),
            "mmproj" => Ok(Self::Mmproj),
            "asr" => Ok(Self::Asr),
            "vad" => Ok(Self::Vad),
            "face_detector" => Ok(Self::FaceDetector),
            "face_recognizer" => Ok(Self::FaceRecognizer),
            other => Err(ProtocolError::InvalidEnumValue {
                enum_name: "ModelKind",
                value: other.to_owned(),
            }),
        }
    }
}

/// Status of a single managed model artifact reported by `casier models list` / `GET /v1/models`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelStatusEntry {
    /// Logical model group identifier (e.g. `siglip2-base-patch16-256`, `qwen3-vl-4b`).
    pub id: String,
    /// Artifact role.
    pub kind: ModelKind,
    /// Safe filename on disk (or basename when overridden).
    pub filename: String,
    /// Resolved local filesystem path.
    pub path: PathBuf,
    /// Pinned upstream revision identifier.
    pub revision: String,
    /// Expected hex-encoded SHA256 digest, when pinned.
    pub expected_sha256: Option<String>,
    /// Whether the artifact file exists locally.
    pub installed: bool,
    /// Whether the local file matched `expected_sha256` during verification.
    pub verified: bool,
    /// Actual file size in bytes when installed.
    pub size_bytes: Option<u64>,
    /// Approximate expected download size in MiB, when known.
    pub size_hint_mib: Option<u64>,
}

/// Response payload for `GET /v1/models`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelStatusResponse {
    /// Status entries for all configured/managed model artifacts.
    pub models: Vec<ModelStatusEntry>,
}

/// High-level UI flow view accepted by `GET /v1/items`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ListView {
    /// Recent active items (excludes duplicates, missing, and ignored entries).
    Recent,
    /// Items in cooling, needs-review, stabilizing, or queued-VLM triage states.
    Review,
    /// Chat-Inbox stream (`link`, `note`, and `event` items).
    Inbox,
    /// Exact `BLAKE3` duplicate items in reversible quarantine.
    Duplicates,
}

impl ListView {
    /// All variants in declaration order.
    pub const ALL: &'static [Self] = &[Self::Recent, Self::Review, Self::Inbox, Self::Duplicates];

    /// Returns the canonical `snake_case` identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Recent => "recent",
            Self::Review => "review",
            Self::Inbox => "inbox",
            Self::Duplicates => "duplicates",
        }
    }
}

impl fmt::Display for ListView {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ListView {
    type Err = ProtocolError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "recent" => Ok(Self::Recent),
            "review" => Ok(Self::Review),
            "inbox" => Ok(Self::Inbox),
            "duplicates" => Ok(Self::Duplicates),
            other => Err(ProtocolError::InvalidEnumValue {
                enum_name: "ListView",
                value: other.to_owned(),
            }),
        }
    }
}

/// Configured library category metadata and live item count returned by `GET /v1/meta`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CategoryMeta {
    /// Canonical lowercase category slug.
    pub slug: String,
    /// Display folder name under `paths.library_dir`.
    pub folder: String,
    /// Human-readable category description.
    pub description: String,
    /// Number of non-sidecar items currently assigned to this category.
    pub count: u64,
}

/// Aggregated sidebar view counters returned by `GET /v1/meta`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ViewCounts {
    /// Total non-sidecar tracked items.
    pub total: u64,
    /// Active recent items (excluding duplicate, missing, and ignored).
    pub recent: u64,
    /// Items currently in cooling period.
    pub cooling: u64,
    /// Items awaiting manual review.
    pub needs_review: u64,
    /// Items in Chat-Inbox (`link`, `note`, `event`).
    pub inbox: u64,
    /// Items marked as exact `BLAKE3` duplicates.
    pub duplicates: u64,
    /// Calendar event items.
    pub events: u64,
}

/// Top canonical tag summary returned inside [`MetaResponse`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TagMeta {
    /// Canonical lowercase tag slug.
    pub slug: String,
    /// Number of items carrying this tag.
    pub count: u64,
}

/// Navigation metadata and sidebar counters returned by `GET /v1/meta`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MetaResponse {
    /// Configured categories in daemon configuration order.
    pub categories: Vec<CategoryMeta>,
    /// Aggregated counts per flow view.
    pub counts: ViewCounts,
    /// Most frequently used canonical tags across the library (ordered by count desc).
    #[serde(default)]
    pub top_tags: Vec<TagMeta>,
    /// Configured `ai_gpu.reserved_tags` that currently have `usage_count > 0`, for pinning in the sidebar.
    #[serde(default)]
    pub reserved_tags: Vec<TagMeta>,
}

/// Sort ordering for `GET /v1/items`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ItemSort {
    /// Newest first (`created_at DESC, id DESC`).
    #[default]
    Recent,
    /// Alphabetical by title (`LOWER(title) ASC, id ASC`).
    NameAsc,
    /// Largest file or bundle first (`size_bytes DESC, created_at DESC, id DESC`).
    SizeDesc,
    /// Grouped by kind and extension (`kind ASC, ext ASC, LOWER(title) ASC, id ASC`).
    TypeAsc,
}

impl ItemSort {
    /// Canonical wire string used in query parameters.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Recent => "recent",
            Self::NameAsc => "name_asc",
            Self::SizeDesc => "size_desc",
            Self::TypeAsc => "type_asc",
        }
    }
}

impl fmt::Display for ItemSort {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ItemSort {
    type Err = ProtocolError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "recent" => Ok(Self::Recent),
            "name_asc" => Ok(Self::NameAsc),
            "size_desc" => Ok(Self::SizeDesc),
            "type_asc" => Ok(Self::TypeAsc),
            other => Err(ProtocolError::InvalidEnumValue {
                enum_name: "ItemSort",
                value: other.to_owned(),
            }),
        }
    }
}

/// Coarse display kind for an entry inside a bundle directory (`GET /v1/items/{id}/children`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BundleChildKind {
    /// Nested subdirectory inside the bundle.
    Dir,
    /// Image file (`png`, `jpg`, `webp`, etc.).
    Image,
    /// Video file (`mp4`, `mkv`, `webm`, etc.).
    Video,
    /// Audio file (`mp3`, `flac`, `wav`, etc.).
    Audio,
    /// Document or text file (`pdf`, `md`, `txt`, etc.).
    Document,
    /// Any other file type.
    Other,
}

impl BundleChildKind {
    /// Canonical lowercase string label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Dir => "dir",
            Self::Image => "image",
            Self::Video => "video",
            Self::Audio => "audio",
            Self::Document => "document",
            Self::Other => "other",
        }
    }
}

/// A direct child (or recursive image entry) inside an atomic bundle directory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BundleChildEntry {
    /// Entry basename (file or subdirectory name).
    pub name: String,
    /// Forward-slash relative path from the bundle root (validated, no `..`, no leading `/`).
    pub rel_path: String,
    /// Absolute on-disk path for external open, reveal, clipboard, or outbound Copy-only drag-and-drop.
    pub abs_path: PathBuf,
    /// `true` when this entry is a subdirectory.
    pub is_dir: bool,
    /// File size in bytes (`0` for subdirectories).
    pub size_bytes: u64,
    /// Lowercase extension without leading dot, if any.
    #[serde(default)]
    pub ext: Option<String>,
    /// Coarse display kind (`dir`, `image`, `video`, `audio`, `document`, `other`).
    pub kind: BundleChildKind,
}

/// Query parameters for `GET /v1/items/{id}/children`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct BundleChildrenQuery {
    /// Optional relative subdirectory inside the bundle (forward slashes; empty = bundle root).
    pub subpath: Option<String>,
    /// When `true`, returns a bounded flat list of image files inside the bundle for filmstrip gallery.
    pub recursive_images: Option<bool>,
}

/// Response payload for `GET /v1/items/{id}/children`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BundleChildrenResponse {
    /// Parent bundle item UUID.
    pub item_id: Uuid,
    /// Parent bundle title/folder name.
    pub bundle_title: String,
    /// Normalized relative subpath listed (`""` for root).
    pub subpath: String,
    /// Children sorted directories-first then case-insensitively by name (or by `rel_path` when recursive).
    pub children: Vec<BundleChildEntry>,
}

/// Query parameters for `GET /v1/items/{id}/child-preview`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct BundleChildPreviewQuery {
    /// Relative path from the bundle root to the child file.
    pub rel: String,
    /// Optional maximum longest edge in pixels (clamped server-side).
    pub max_edge: Option<u32>,
}

/// Query parameters for `GET /v1/items`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ListItemsQuery {
    /// Optional high-level UI flow view (`recent`, `review`, `inbox`, `duplicates`).
    pub view: Option<ListView>,
    /// Optional filter by item kind.
    pub kind: Option<ItemKind>,
    /// Optional filter by item status.
    pub status: Option<ItemStatus>,
    /// Optional filter by category slug.
    pub category: Option<String>,
    /// Optional filter by canonical tag slug.
    pub tag: Option<String>,
    /// Optional filter by detected person UUID (`faces.person_id`).
    pub person_id: Option<Uuid>,
    /// Optional filter by pinned flag.
    pub pinned: Option<bool>,
    /// Optional filter by exact `BLAKE3` digest (for duplicate grouping/inspection).
    pub blake3: Option<String>,
    /// Optional filter by local file path (matches `current_path`, `recent_symlink_path`,
    /// canonicalized symlink target, or `mirror_md_path` for `casier-ui --item <path>`).
    pub path: Option<String>,
    /// When `true`, omits sidecar file rows (`is_sidecar_of IS NOT NULL`) from results.
    pub exclude_sidecars: Option<bool>,
    /// Optional sort ordering (`recent`, `name_asc`, `size_desc`, `type_asc`).
    pub sort: Option<ItemSort>,
    /// Optional maximum number of items to return.
    pub limit: Option<usize>,
    /// Optional opaque pagination cursor.
    pub cursor: Option<String>,
}

/// Compact item row returned inside [`ListItemsResponse`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ItemSummary {
    /// Core item record.
    pub item: Item,
    /// Attached file metadata when `item.kind == ItemKind::File`.
    pub file: Option<FileEntry>,
    /// Canonical tag slugs attached to this item (ordered by provenance relevance).
    #[serde(default)]
    pub tags: Vec<String>,
    /// Uppercase/lowercase extensions of sidecar files attached to this primary file (e.g. `["srt"]`).
    #[serde(default)]
    pub sidecar_exts: Vec<String>,
    /// Optional concise AI summary excerpt (`<= 160` chars) for grid/list card display.
    #[serde(default)]
    pub summary_snippet: Option<String>,
    /// Number of regular files inside an atomic bundle (`item.kind == ItemKind::Bundle`).
    #[serde(default)]
    pub bundle_file_count: Option<u64>,
    /// Total bytes inside an atomic bundle (`item.kind == ItemKind::Bundle`).
    #[serde(default)]
    pub bundle_total_bytes: Option<u64>,
    /// Detected bundle archetype (`media_pack`, `app_game`, `project`, etc.).
    #[serde(default)]
    pub bundle_archetype: Option<BundleArchetype>,
}

/// Response payload for `GET /v1/items`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ListItemsResponse {
    /// Returned item summaries.
    pub items: Vec<ItemSummary>,
    /// Optional cursor for fetching the next page.
    pub next_cursor: Option<String>,
}

/// Planned filesystem operation returned by `GET /v1/dry-run`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DryRunAction {
    /// Target item ID, when already persisted.
    pub item_id: Option<Uuid>,
    /// Current source path on disk.
    pub src_path: PathBuf,
    /// Planned destination path on disk.
    pub dst_path: PathBuf,
    /// Planned ledger operation kind.
    pub action: LedgerOpKind,
    /// Human-readable explanation for the planned action.
    pub reason: String,
    /// Sidecar files that will move alongside the primary file.
    pub sidecars: Vec<PathBuf>,
}

/// Response payload for `GET /v1/dry-run`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DryRunResponse {
    /// Planned actions that would execute without `dry_run`.
    pub actions: Vec<DryRunAction>,
}

/// Detailed item payload returned by `GET /v1/items/{id}`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ItemDetail {
    /// Core item record.
    pub item: Item,
    /// File metadata when `item.kind == ItemKind::File`.
    pub file: Option<FileEntry>,
    /// Calendar event metadata when `item.kind == ItemKind::Event`.
    pub event: Option<EventEntry>,
    /// Assigned tags with provenance.
    pub tags: Vec<TagAssignment>,
    /// Stored embedding vector metadata (without raw `f16` bytes).
    pub vectors: Vec<ItemVectorMeta>,
    /// Outgoing semantic, duplicate, or user relations.
    pub relations: Vec<ItemRelation>,
    /// Reversible filesystem ledger history for this item.
    pub ledger_ops: Vec<LedgerOp>,
    /// Sidecar file entries attached to this primary file (e.g. `.srt`, `.xmp`).
    #[serde(default)]
    pub sidecars: Vec<FileEntry>,
    /// Optional origin of any attached audio/video transcript (`sidecar`, `embedded`, or `whisper`).
    #[serde(default)]
    pub transcript_source: Option<TranscriptSource>,
    /// Optional detected/configured language code of the transcript (e.g. `"pt"`, `"en"`).
    #[serde(default)]
    pub transcript_lang: Option<String>,
    /// Number of regular files inside an atomic bundle (`item.kind == ItemKind::Bundle`).
    #[serde(default)]
    pub bundle_file_count: Option<u64>,
    /// Total bytes inside an atomic bundle (`item.kind == ItemKind::Bundle`).
    #[serde(default)]
    pub bundle_total_bytes: Option<u64>,
    /// Detected bundle archetype (`media_pack`, `app_game`, `project`, etc.).
    #[serde(default)]
    pub bundle_archetype: Option<BundleArchetype>,
    /// Current lifecycle status of this item's `gpu_vlm` background job, if any.
    #[serde(default)]
    pub vlm_job_status: Option<JobStatus>,
    /// Detected faces attached to this item (photos and/or video keyframes).
    #[serde(default)]
    pub faces: Vec<FaceSummary>,
}

/// Detected face summary exposed on [`ItemDetail`] and face management routes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FaceSummary {
    /// Face record `UUIDv7`.
    pub id: Uuid,
    /// Owning item `UUIDv7`.
    pub item_id: Uuid,
    /// Assigned person cluster `UUIDv7`, if clustered.
    #[serde(default)]
    pub person_id: Option<Uuid>,
    /// Display name of the assigned person, when named.
    #[serde(default)]
    pub person_name: Option<String>,
    /// Canonical tag slug propagated for this person, when named.
    #[serde(default)]
    pub person_tag_slug: Option<String>,
    /// Normalized or pixel bounding box X origin.
    pub bbox_x: f32,
    /// Normalized or pixel bounding box Y origin.
    pub bbox_y: f32,
    /// Bounding box width.
    pub bbox_w: f32,
    /// Bounding box height.
    pub bbox_h: f32,
    /// Face detector confidence score in `[0.0, 1.0]`.
    pub det_score: f32,
    /// Safe face crop key under `<cache_dir>/faces/` (e.g. `"<uuid>.webp"`).
    pub crop_key: String,
    /// Optional video keyframe index (`0..=2`) when detected on a video keyframe.
    #[serde(default)]
    pub source_frame: Option<u32>,
}

/// Person cluster summary returned by `GET /v1/people` and `PATCH /v1/people/{id}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PersonSummary {
    /// Person cluster `UUIDv7`.
    pub id: Uuid,
    /// Human-assigned name (`None` while unnamed).
    #[serde(default)]
    pub name: Option<String>,
    /// Canonical tag slug applied when named (e.g. `"ana"` or `"person-ana"`).
    #[serde(default)]
    pub tag_slug: Option<String>,
    /// Representative face `UUIDv7` used to fetch `/v1/faces/{id}/crop`.
    #[serde(default)]
    pub cover_face_id: Option<Uuid>,
    /// Number of faces assigned to this person cluster.
    pub face_count: u64,
    /// Whether this cluster is hidden/ignored.
    pub ignored: bool,
    /// Unix epoch timestamp (seconds) when created.
    pub created_at: i64,
    /// Unix epoch timestamp (seconds) when last updated.
    pub updated_at: i64,
}

/// Query parameters for `GET /v1/people`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ListPeopleQuery {
    /// Include unnamed clusters (`name IS NULL`).
    pub include_unnamed: Option<bool>,
    /// Include ignored clusters (`ignored = 1`).
    pub include_ignored: Option<bool>,
    /// Minimum number of faces required for unnamed clusters (default `1` or `2`).
    pub min_faces: Option<u64>,
    /// Optional maximum clusters returned.
    pub limit: Option<usize>,
}

/// Response payload for `GET /v1/people`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ListPeopleResponse {
    /// Matching person clusters ordered named-first then by `face_count DESC`.
    pub people: Vec<PersonSummary>,
    /// Total non-ignored named people in the database.
    pub named_count: usize,
    /// Total non-ignored unnamed clusters meeting `min_faces`.
    pub unnamed_count: usize,
    /// Total ignored clusters in the database.
    pub ignored_count: usize,
}

/// Request payload for `PATCH /v1/people/{id}`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct PatchPersonRequest {
    /// Set or update the person's display name (empty string clears name & removes face tags).
    pub name: Option<String>,
    /// Mark or unmark the cluster as ignored (ignoring also strips its auto face tags).
    pub ignored: Option<bool>,
}

/// Request payload for `POST /v1/people/merge`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MergePeopleRequest {
    /// Cluster whose faces will be moved into `target_id` and then deleted.
    pub source_id: Uuid,
    /// Surviving destination cluster.
    pub target_id: Uuid,
}

/// Response payload for `POST /v1/people/merge`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MergePeopleResponse {
    /// Updated surviving destination person cluster.
    pub person: PersonSummary,
    /// Number of faces reassigned from `source_id` to `target_id`.
    pub moved_faces: usize,
    /// Number of distinct items whose tags/FTS were updated.
    pub updated_items: usize,
}

/// Request payload for `POST /v1/faces/scan` (`casier faces scan`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct FacesScanRequest {
    /// Maximum number of eligible items to enqueue for `cpu_faces` (default `200`, max `2000`).
    pub limit: Option<usize>,
}

/// Response payload for `POST /v1/faces/scan`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FacesScanResponse {
    /// Number of `cpu_faces` jobs newly queued or re-queued.
    pub enqueued: usize,
    /// Number of candidate items skipped because they matched `skip_illustrated`.
    pub skipped_illustrated: usize,
    /// Number of candidate items skipped because they already had completed `cpu_faces` or faces.
    pub skipped_existing: usize,
    /// Whether required local ONNX face models (`SCRFD` + `ArcFace`) are installed.
    pub models_ready: bool,
    /// Human-readable summary message.
    pub message: String,
}

/// Optional calendar event metadata supplied via [`InboxRequest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EventInput {
    /// Start timestamp in Unix epoch seconds (UTC).
    pub dtstart_utc: i64,
    /// Optional end timestamp in Unix epoch seconds (UTC).
    #[serde(default)]
    pub dtend_utc: Option<i64>,
    /// IANA timezone identifier.
    pub timezone: String,
    /// Whether this event spans the entire day.
    #[serde(default)]
    pub all_day: bool,
    /// Optional location string.
    #[serde(default)]
    pub location: Option<String>,
    /// Optional RFC 5545 recurrence rule.
    #[serde(default)]
    pub rrule: Option<String>,
}

/// Request payload for `POST /v1/inbox` (notes, links, events).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InboxRequest {
    /// Kind of inbox entry (`note`, `link`, or `event`).
    pub kind: ItemKind,
    /// Optional explicit title; derived from content if omitted.
    #[serde(default)]
    pub title: Option<String>,
    /// Main text body or note content.
    #[serde(default)]
    pub body_text: String,
    /// Source URL for link entries.
    #[serde(default)]
    pub origin_url: Option<String>,
    /// Initial tags to attach.
    #[serde(default)]
    pub tags: Vec<String>,
    /// Optional explicit category slug.
    #[serde(default)]
    pub category_slug: Option<String>,
    /// Schedule details when `kind == ItemKind::Event`.
    #[serde(default)]
    pub event: Option<EventInput>,
}

/// Summary of a related item returned inside [`InboxResponse`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RelatedItemSummary {
    /// Related item `UUIDv7`.
    pub item_id: Uuid,
    /// Related item kind.
    pub kind: ItemKind,
    /// Display title of the related item.
    pub title: String,
    /// Normalized domain when the related item has an origin URL.
    pub origin_domain: Option<String>,
    /// Similarity score in `[0.0, 1.0]` (or raw arena score).
    pub score: f32,
    /// Relationship kind linking the captured item to this item.
    pub relation: RelationKind,
}

/// Response payload for `POST /v1/inbox`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InboxResponse {
    /// Captured item detail including tags, event metadata, and `mirror_md_path`.
    pub item: ItemDetail,
    /// Top semantically related existing items persisted in `item_relations`.
    pub related: Vec<RelatedItemSummary>,
    /// Exported RFC 5545 `.ics` file path when captured as an event.
    pub event_exported: Option<PathBuf>,
    /// Non-fatal fallback warnings encountered during capture.
    pub warnings: Vec<String>,
}

/// Request payload for `POST /v1/ingest` (registering a local file).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IngestRequest {
    /// Absolute path to the file on disk.
    pub path: String,
    /// Optional download origin URL captured externally.
    #[serde(default)]
    pub origin_url: Option<String>,
    /// Optional referring page URL.
    #[serde(default)]
    pub referrer_url: Option<String>,
    /// Optional suggested canonical filename.
    #[serde(default)]
    pub suggested_filename: Option<String>,
    /// Optional initial tags to attach.
    #[serde(default)]
    pub tags: Vec<String>,
    /// Optional initial category slug hint.
    #[serde(default)]
    pub category_slug: Option<String>,
    /// When `true`, skip cooling delay so eligible items move immediately.
    #[serde(default)]
    pub now: bool,
    /// When `true`, plan the ingest without mutating files on disk.
    #[serde(default)]
    pub dry_run: bool,
}

/// Response payload for `POST /v1/ingest`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IngestResponse {
    /// Persisted or planned item detail.
    pub item: ItemDetail,
    /// Canonical item ID when an exact `BLAKE3` duplicate was detected.
    pub duplicate_of: Option<Uuid>,
    /// Whether this ingest executed in dry-run mode.
    pub dry_run: bool,
}

/// Request payload for `POST /v1/items/{id}/move`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MoveRequest {
    /// Target category slug.
    pub category_slug: String,
    /// Optional replacement filename.
    #[serde(default)]
    pub new_filename: Option<String>,
    /// Optional user note stored for routing feedback.
    #[serde(default)]
    pub reason: Option<String>,
}

/// Response payload for `POST /v1/items/{id}/move`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MoveResponse {
    /// Logical batch ID grouping all ledger ops from this move.
    pub batch_id: String,
    /// Ledger operations recorded for this move (including sidecars).
    pub moved: Vec<LedgerOp>,
    /// Updated item detail after the move.
    pub item: ItemDetail,
}

/// Request payload for `POST /v1/items/{id}/pin`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PinRequest {
    /// Desired pinned state.
    pub pinned: bool,
}

/// Response payload for `POST /v1/items/{id}/pin`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PinResponse {
    /// Target item `UUIDv7`.
    pub item_id: Uuid,
    /// Updated pinned state.
    pub pinned: bool,
}

/// Request payload for `POST /v1/undo`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UndoRequest {
    /// Specific ledger batch to revert.
    #[serde(default)]
    pub batch_id: Option<Uuid>,
    /// Revert the latest active ledger batch affecting this item.
    #[serde(default)]
    pub item_id: Option<Uuid>,
    /// Explicitly request reverting the most recent active batch (also the default when IDs are omitted).
    #[serde(default)]
    pub last: bool,
}

/// Response payload for `POST /v1/undo`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UndoResponse {
    /// Batch ID that was reverted.
    pub batch_id: Uuid,
    /// Number of ledger operations successfully reverted.
    pub reverted_ops: usize,
    /// Item IDs affected by the rollback.
    pub affected_items: Vec<Uuid>,
}

/// Server-Sent Event payload emitted on `GET /v1/events`.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", content = "data", rename_all = "snake_case")]
pub enum SseEvent {
    /// Initial handshake emitted when a client connects to `/v1/events`.
    Connected {
        /// Daemon version string.
        version: String,
    },
    /// A new item was inserted.
    ItemCreated {
        /// New item `UUIDv7`.
        item_id: Uuid,
        /// Item kind.
        kind: ItemKind,
    },
    /// An existing item changed state or metadata.
    ItemUpdated {
        /// Updated item `UUIDv7`.
        item_id: Uuid,
        /// Latest status.
        status: ItemStatus,
    },
    /// An item was deleted.
    ItemDeleted {
        /// Deleted item `UUIDv7`.
        item_id: Uuid,
    },
    /// A background job transitioned status.
    JobUpdated {
        /// Job row ID.
        job_id: i64,
        /// Target item `UUIDv7`.
        item_id: Uuid,
        /// Job kind.
        kind: JobKind,
        /// Latest job status.
        status: JobStatus,
    },
    /// GPU telemetry or scheduler state changed.
    GpuStateChanged {
        /// Updated telemetry snapshot.
        telemetry: GpuTelemetry,
    },
    /// A ledger batch was executed (move, rename, symlink, or quarantine).
    LedgerExecuted {
        /// Executed batch ID.
        batch_id: Uuid,
        /// Count of operations recorded in the batch.
        ops_count: usize,
    },
    /// A ledger batch was undone.
    LedgerUndone {
        /// Reverted batch ID.
        batch_id: Uuid,
        /// Count of reverted operations.
        reverted_ops: usize,
    },
    /// Runtime configuration or active VLM profile changed via `/v1/config*`.
    ConfigUpdated {
        /// Newly active VLM profile slug.
        active_profile: String,
        /// Current `dry_run` flag.
        dry_run: bool,
        /// Current UI locale when provided.
        #[serde(default)]
        locale: Option<UiLocale>,
    },
    /// Periodic keep-alive tick.
    Heartbeat {
        /// Unix epoch timestamp in seconds.
        ts: i64,
    },
}

/// Result status of a single `casier doctor` diagnostic check.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DoctorStatus {
    /// Check passed with no issues.
    Ok,
    /// Optional component missing or non-fatal condition detected.
    Warn,
    /// Required invariant or configured asset failed validation.
    Fail,
}

impl DoctorStatus {
    /// All variants in declaration order.
    pub const ALL: &'static [Self] = &[Self::Ok, Self::Warn, Self::Fail];

    /// Returns the canonical `snake_case` identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Warn => "warn",
            Self::Fail => "fail",
        }
    }
}

impl fmt::Display for DoctorStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for DoctorStatus {
    type Err = ProtocolError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "ok" => Ok(Self::Ok),
            "warn" => Ok(Self::Warn),
            "fail" => Ok(Self::Fail),
            other => Err(ProtocolError::InvalidEnumValue {
                enum_name: "DoctorStatus",
                value: other.to_owned(),
            }),
        }
    }
}

/// Single diagnostic check reported by `casier doctor`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DoctorCheck {
    /// Short identifier for the checked subsystem.
    pub name: String,
    /// Outcome status (`ok`, `warn`, or `fail`).
    pub status: DoctorStatus,
    /// Concise observed status detail.
    pub detail: String,
    /// Optional remediation hint when status is `warn` or `fail`.
    #[serde(default)]
    pub hint: Option<String>,
}

/// Aggregated diagnostic report emitted by `casier doctor`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DoctorReport {
    /// Ordered list of diagnostic checks executed.
    pub checks: Vec<DoctorCheck>,
    /// Number of checks with [`DoctorStatus::Ok`].
    pub ok_count: usize,
    /// Number of checks with [`DoctorStatus::Warn`].
    pub warn_count: usize,
    /// Number of checks with [`DoctorStatus::Fail`].
    pub fail_count: usize,
    /// Process exit code (`0` = all ok, `2` = warn only, `1` = any fail).
    pub exit_code: i32,
}

impl DoctorReport {
    /// Builds a [`DoctorReport`] computing status counts and exit code from `checks`.
    #[must_use]
    pub fn from_checks(checks: Vec<DoctorCheck>) -> Self {
        let mut ok_count = 0_usize;
        let mut warn_count = 0_usize;
        let mut fail_count = 0_usize;
        for check in &checks {
            match check.status {
                DoctorStatus::Ok => ok_count += 1,
                DoctorStatus::Warn => warn_count += 1,
                DoctorStatus::Fail => fail_count += 1,
            }
        }
        let exit_code = if fail_count > 0 {
            1
        } else if warn_count > 0 {
            2
        } else {
            0
        };
        Self {
            checks,
            ok_count,
            warn_count,
            fail_count,
            exit_code,
        }
    }
}

/// Operation performed on Thunar `uca.xml` custom actions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThunarActionMode {
    /// Install or update `casier-*` custom actions.
    Install,
    /// Remove only `casier-*` custom actions.
    Uninstall,
}

impl ThunarActionMode {
    /// All variants in declaration order.
    pub const ALL: &'static [Self] = &[Self::Install, Self::Uninstall];

    /// Returns the canonical `snake_case` identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Install => "install",
            Self::Uninstall => "uninstall",
        }
    }
}

impl fmt::Display for ThunarActionMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ThunarActionMode {
    type Err = ProtocolError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "install" => Ok(Self::Install),
            "uninstall" => Ok(Self::Uninstall),
            other => Err(ProtocolError::InvalidEnumValue {
                enum_name: "ThunarActionMode",
                value: other.to_owned(),
            }),
        }
    }
}

/// Summary of a Thunar `uca.xml` install or uninstall operation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThunarActionResult {
    /// Whether actions were installed or uninstalled.
    pub mode: ThunarActionMode,
    /// Configured `uca.xml` path (may be a symlink).
    pub uca_path: PathBuf,
    /// Canonical target path resolved on disk (equals `uca_path` when not a symlink).
    pub resolved_path: PathBuf,
    /// Whether `uca_path` was a symlink whose target was preserved.
    pub followed_symlink: bool,
    /// Timestamped backup path written before mutating `resolved_path`, when created.
    #[serde(default)]
    pub backup_path: Option<PathBuf>,
    /// Number of `casier-*` action entries added, updated, or removed.
    pub actions_changed: usize,
    /// Whether the operation ran in preview-only mode without writing to disk.
    pub dry_run: bool,
    /// Resulting XML preview populated when `dry_run` is `true`.
    #[serde(default)]
    pub xml_preview: Option<String>,
}

/// Redacted VLM profile view returned by `GET /v1/config` (never exposes raw API keys).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProfileSummaryDto {
    /// Unique profile slug.
    pub id: String,
    /// Human-readable label.
    pub label: String,
    /// Backend kind (`local` or `remote`).
    pub kind: VlmProfileKind,
    /// Model ID (`Qwen3-VL-4B`, `nemochonk-nano-95b`, etc.).
    pub model: String,
    /// Remote base URL when `kind == Remote`.
    #[serde(default)]
    pub base_url: Option<String>,
    /// Environment variable name holding API key, if configured.
    #[serde(default)]
    pub api_key_env: Option<String>,
    /// Path to `0600` API key file, if configured.
    #[serde(default)]
    pub api_key_file: Option<String>,
    /// `true` when an API key is configured via file or environment variable (secret itself is NEVER returned).
    pub has_api_key: bool,
    /// Optional local GGUF path.
    #[serde(default)]
    pub model_path: Option<String>,
    /// Optional local `mmproj` GGUF path.
    #[serde(default)]
    pub mmproj_path: Option<String>,
    /// Local context size (`-c`).
    pub context_size: u32,
    /// Local GPU layers (`-ngl`).
    pub gpu_layers: u32,
    /// Minimum free VRAM (MiB) required for local launch.
    pub required_free_vram_mib: u32,
    /// Local KV cache quantization (`q8_0`, `f16`, etc.).
    pub kv_cache_type: String,
    /// Whether flash attention (`-fa`) is enabled locally.
    pub flash_attn: bool,
    /// Request timeout in seconds.
    pub timeout_secs: u64,
}

/// Redacted runtime configuration snapshot returned by `GET /v1/config`.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConfigResponse {
    /// Whether `dry_run` simulation mode is active.
    pub dry_run: bool,
    /// UI display language (`"en"` or `"pt-BR"`).
    #[serde(default)]
    pub locale: UiLocale,
    /// Cooling period in seconds before moving classified items.
    pub cooling_period_secs: u64,
    /// Resolved watched downloads directory.
    pub downloads_dir: String,
    /// Resolved organized library directory.
    pub library_dir: String,
    /// Active semantic categories summary.
    pub categories: Vec<CategoryMeta>,
    /// Currently active VLM profile slug.
    pub active_profile: String,
    /// Registered local and remote VLM profiles (with API keys redacted).
    pub profiles: Vec<ProfileSummaryDto>,
    /// Optional archival tagging instructions appended to the VLM prompt.
    #[serde(default)]
    pub tagging_instructions: Option<String>,
    /// Reserved canonical English tags always included in VLM prompts.
    #[serde(default)]
    pub reserved_tags: Vec<String>,
    /// Local `llama-server` idle unload timeout in seconds.
    pub idle_shutdown_secs: u64,
    /// Optional global free VRAM floor override (MiB).
    #[serde(default)]
    pub required_free_vram_mib: Option<u32>,
    /// Moving-average GPU utilization ceiling (`1..=100`).
    pub max_gpu_util_avg_pct: u8,
    /// Emergency VRAM floor triggering immediate preemption (MiB).
    pub emergency_floor_vram_mib: u32,
    /// Whether automatic GPU-gated audio/video transcription is enabled.
    #[serde(default = "default_audio_enabled")]
    pub audio_enabled: bool,
    /// Whether `whisper-cli` uses GPU (Vulkan) acceleration.
    #[serde(default = "default_audio_enabled")]
    pub audio_use_gpu: bool,
    /// Active Whisper model profile (`"whisper-turbo"` or `"whisper-large"`).
    #[serde(default = "default_audio_profile")]
    pub audio_model_profile: String,
    /// Maximum media duration (seconds) eligible for automatic transcription.
    #[serde(default = "default_audio_max_secs")]
    pub audio_max_transcribe_secs: u64,
    /// Default transcription language (`"auto"`, `"pt"`, `"en"`, ...).
    #[serde(default = "default_audio_lang")]
    pub audio_language: String,
    /// Opt-in local CPU face detection & people clustering toggle (`[ai_faces].enabled`).
    #[serde(default)]
    pub faces_enabled: bool,
    /// Whether illustrated/anime items are skipped during face detection.
    #[serde(default = "default_faces_true")]
    pub faces_skip_illustrated: bool,
    /// Whether video keyframes are scanned for faces.
    #[serde(default = "default_faces_true")]
    pub faces_include_video_keyframes: bool,
    /// Cosine similarity clustering threshold (`0.58` strict / `0.50` balanced / `0.42` loose).
    #[serde(default = "default_faces_threshold")]
    pub faces_similarity_threshold: f32,
    /// Minimum face detector confidence score.
    #[serde(default = "default_faces_det_score")]
    pub faces_min_det_score: f32,
    /// Minimum face bounding-box side in pixels.
    #[serde(default = "default_faces_min_px")]
    pub faces_min_face_px: u32,
    /// Optional prefix applied to auto-generated person tag slugs.
    #[serde(default)]
    pub faces_tag_prefix: String,
    /// Whether the required local CPU ONNX face models (`SCRFD` + `ArcFace`) are installed.
    #[serde(default)]
    pub faces_models_ready: bool,
}

const fn default_audio_enabled() -> bool {
    true
}

fn default_audio_profile() -> String {
    "whisper-turbo".to_owned()
}

const fn default_audio_max_secs() -> u64 {
    900
}

fn default_audio_lang() -> String {
    "auto".to_owned()
}

const fn default_faces_true() -> bool {
    true
}

const fn default_faces_threshold() -> f32 {
    0.50
}

const fn default_faces_det_score() -> f32 {
    0.65
}

const fn default_faces_min_px() -> u32 {
    40
}

/// Partial update payload accepted by `PATCH /v1/config`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PatchConfigRequest {
    /// Switch active VLM profile in runtime (with automatic local/remote hot-swap).
    #[serde(default)]
    pub active_profile: Option<String>,
    /// Toggle `general.dry_run`.
    #[serde(default)]
    pub dry_run: Option<bool>,
    /// Update `general.locale`.
    #[serde(default)]
    pub locale: Option<UiLocale>,
    /// Update `organizer.cooling_period_secs`.
    #[serde(default)]
    pub cooling_period_secs: Option<u64>,
    /// Update `ai_gpu.tagging_instructions` (empty string clears it).
    #[serde(default)]
    pub tagging_instructions: Option<String>,
    /// Replace `ai_gpu.reserved_tags`.
    #[serde(default)]
    pub reserved_tags: Option<Vec<String>>,
    /// Update `ai_gpu.idle_shutdown_secs`.
    #[serde(default)]
    pub idle_shutdown_secs: Option<u64>,
    /// Update `ai_gpu.required_free_vram_mib` (`Some(0)` clears override; `Some(n)` sets override).
    #[serde(default)]
    pub required_free_vram_mib: Option<u32>,
    /// Update `ai_gpu.max_gpu_util_avg_pct`.
    #[serde(default)]
    pub max_gpu_util_avg_pct: Option<u8>,
    /// Update `ai_gpu.emergency_floor_vram_mib`.
    #[serde(default)]
    pub emergency_floor_vram_mib: Option<u32>,
    /// Update `ai_audio.enabled`.
    #[serde(default)]
    pub audio_enabled: Option<bool>,
    /// Update `ai_audio.use_gpu`.
    #[serde(default)]
    pub audio_use_gpu: Option<bool>,
    /// Update `ai_audio.model_profile` (`"whisper-turbo"` or `"whisper-large"`).
    #[serde(default)]
    pub audio_model_profile: Option<String>,
    /// Update `ai_audio.max_transcribe_secs`.
    #[serde(default)]
    pub audio_max_transcribe_secs: Option<u64>,
    /// Update `ai_audio.language`.
    #[serde(default)]
    pub audio_language: Option<String>,
    /// Update `ai_faces.enabled`.
    #[serde(default)]
    pub faces_enabled: Option<bool>,
    /// Update `ai_faces.skip_illustrated`.
    #[serde(default)]
    pub faces_skip_illustrated: Option<bool>,
    /// Update `ai_faces.include_video_keyframes`.
    #[serde(default)]
    pub faces_include_video_keyframes: Option<bool>,
    /// Update `ai_faces.similarity_threshold`.
    #[serde(default)]
    pub faces_similarity_threshold: Option<f32>,
    /// Update `ai_faces.min_det_score`.
    #[serde(default)]
    pub faces_min_det_score: Option<f32>,
    /// Update `ai_faces.min_face_px`.
    #[serde(default)]
    pub faces_min_face_px: Option<u32>,
    /// Update `ai_faces.tag_prefix`.
    #[serde(default)]
    pub faces_tag_prefix: Option<String>,
}

/// Response payload for `POST /v1/items/{id}/transcribe` (`casier transcribe`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranscribeResponse {
    /// Queued or existing `audio_transcribe` job ID.
    pub job_id: i64,
    /// Target item `UUIDv7`.
    pub item_id: Uuid,
    /// `true` when a job was newly queued or reset to `queued`.
    pub enqueued: bool,
    /// Human-readable status summary.
    pub message: String,
}

/// Create/update payload for `POST /v1/config/profiles` and `PUT /v1/config/profiles/{id}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpsertProfileRequest {
    /// Unique slug identifier (e.g. `"nemochonk-95b"` or `"local-4b"`).
    pub id: String,
    /// Human-readable label.
    pub label: String,
    /// Backend kind (`local` or `remote`).
    pub kind: VlmProfileKind,
    /// Model ID (`"Qwen3-VL-4B"` or remote model name).
    #[serde(default)]
    pub model: String,
    /// Remote `OpenAI` base URL when `kind == Remote`.
    #[serde(default)]
    pub base_url: Option<String>,
    /// Optional write-only raw API key (saved exclusively to `~/.config/casier/keys/<id>` with mode `0600`).
    #[serde(default)]
    pub api_key: Option<String>,
    /// Optional environment variable name holding the API key.
    #[serde(default)]
    pub api_key_env: Option<String>,
    /// Optional existing API key file path.
    #[serde(default)]
    pub api_key_file: Option<String>,
    /// Optional local GGUF model path.
    #[serde(default)]
    pub model_path: Option<String>,
    /// Optional local `mmproj` path.
    #[serde(default)]
    pub mmproj_path: Option<String>,
    /// Local context size (`-c`).
    #[serde(default)]
    pub context_size: Option<u32>,
    /// Local GPU layers (`-ngl`).
    #[serde(default)]
    pub gpu_layers: Option<u32>,
    /// Minimum free VRAM (MiB) for local launch.
    #[serde(default)]
    pub required_free_vram_mib: Option<u32>,
    /// Local KV cache quantization (`q8_0`, `f16`, ...).
    #[serde(default)]
    pub kv_cache_type: Option<String>,
    /// Flash attention toggle for local profiles.
    #[serde(default)]
    pub flash_attn: Option<bool>,
    /// Request timeout in seconds.
    #[serde(default)]
    pub timeout_secs: Option<u64>,
    /// When `true`, immediately activates this profile after saving.
    #[serde(default)]
    pub activate: bool,
}

/// Request payload for `POST /v1/config/profiles/test` (live `/v1/models` connectivity probe).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TestProfileRequest {
    /// Optional existing profile ID to pull saved `base_url` / `api_key_file` from.
    #[serde(default)]
    pub profile_id: Option<String>,
    /// Remote base URL to probe (overrides `profile_id` when non-empty).
    #[serde(default)]
    pub base_url: Option<String>,
    /// Optional write-only raw API key to test before saving.
    #[serde(default)]
    pub api_key: Option<String>,
    /// Optional API key env var name.
    #[serde(default)]
    pub api_key_env: Option<String>,
    /// Optional API key file path.
    #[serde(default)]
    pub api_key_file: Option<String>,
}

/// Response payload from `POST /v1/config/profiles/test`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TestProfileResponse {
    /// `true` if `/v1/models` returned HTTP 2xx.
    pub ok: bool,
    /// HTTP status code received, if a response arrived.
    #[serde(default)]
    pub status_code: Option<u16>,
    /// Model IDs reported by `/v1/models`.
    #[serde(default)]
    pub models: Vec<String>,
    /// Round-trip latency in milliseconds.
    pub latency_ms: u64,
    /// Concise status/error summary (never contains API keys).
    pub message: String,
}

/// Request payload for `POST /v1/retriage` (`casier retriage`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetriageRequest {
    /// Optional category slug filter (e.g. `"references-visual"` or `"videos-clips"`).
    #[serde(default)]
    pub category: Option<String>,
    /// Optional media kind filter (`"image"`, `"video"`, `"audio"`, or `"all"`; defaults to `"image"`).
    #[serde(default)]
    pub kind: Option<String>,
    /// When `true`, only re-enqueue items whose `summary` is empty/whitespace.
    #[serde(default)]
    pub missing_summary: bool,
    /// Maximum number of non-pinned items to re-enqueue for `gpu_vlm` (default 50, max 500).
    #[serde(default)]
    pub limit: Option<usize>,
}

/// Response payload for `POST /v1/retriage`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetriageResponse {
    /// Number of `gpu_vlm` jobs enqueued.
    pub enqueued: usize,
    /// Number of matching items skipped because `pinned = 1`.
    pub skipped_pinned: usize,
    /// Item UUIDs enqueued for VLM re-triage.
    #[serde(default)]
    pub item_ids: Vec<Uuid>,
}
