//! Shared domain types, declarative configuration, and `/v1/*` API DTOs for `casier`.

pub mod api;
pub mod config;
pub mod domain;
pub mod error;

pub use api::{
    ApiError, CategoryMeta, CpuRuntimeStatus, DoctorCheck, DoctorReport, DoctorStatus,
    DryRunAction, DryRunResponse, ErrorCode, EventInput, GpuActionResponse, GpuTelemetry,
    InboxRequest, InboxResponse, IngestRequest, IngestResponse, ItemDetail, ItemSummary,
    ListItemsQuery, ListItemsResponse, ListView, MetaResponse, ModelKind, ModelStatusEntry,
    ModelStatusResponse, MoveRequest, MoveResponse, PinRequest, PinResponse, RelatedItemSummary,
    SearchHit, SearchMatchSource, SearchQuery, SearchResponse, SimilarFileRequest, SimilarQuery,
    SseEvent, StatusResponse, TagMeta, ThunarActionMode, ThunarActionResult, UndoRequest,
    UndoResponse, ViewCounts,
};
pub use config::{
    AiCpuConfig, AiGpuConfig, CasierConfig, CategoryConfig, GeneralConfig, InboxConfig,
    MirrorConfig, NotesMirrorMode, OcrConfig, OrganizerConfig, PathsConfig, ServerConfig,
    VlmProfile, default_categories, default_config_path, default_config_path_with_lookup,
    default_uds_path, default_uds_path_with_lookup, default_vlm_profiles, expand_path,
    expand_path_with_lookup,
};
pub use domain::{
    EventEntry, FileEntry, GpuState, Item, ItemKind, ItemRelation, ItemStatus, ItemTag,
    ItemVectorMeta, Job, JobKind, JobStatus, LedgerOp, LedgerOpKind, RelationKind, RoutingFeedback,
    SearchMode, Tag, TagAssignment, TagSource, VectorRecord, VectorSpace,
};
pub use error::ProtocolError;
