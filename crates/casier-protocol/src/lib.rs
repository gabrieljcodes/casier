//! Shared domain types, declarative configuration, and `/v1/*` API DTOs for `casier`.

pub mod api;
pub mod config;
pub mod domain;
pub mod error;

pub use api::{
    ActiveVlmJob, ApiError, BundleChildEntry, BundleChildKind, BundleChildPreviewQuery,
    BundleChildrenQuery, BundleChildrenResponse, CategoryMeta, ConfigResponse, CpuRuntimeStatus,
    DoctorCheck, DoctorReport, DoctorStatus, DryRunAction, DryRunResponse, ErrorCode, EventInput,
    FaceSummary, FacesScanRequest, FacesScanResponse, GpuActionResponse, GpuTelemetry,
    InboxRequest, InboxResponse, IngestRequest, IngestResponse, ItemDetail, ItemSort, ItemSummary,
    ListItemsQuery, ListItemsResponse, ListPeopleQuery, ListPeopleResponse, ListView,
    MergePeopleRequest, MergePeopleResponse, MetaResponse, ModelKind, ModelStatusEntry,
    ModelStatusResponse, MoveRequest, MoveResponse, PatchConfigRequest, PatchPersonRequest,
    PersonSummary, PinRequest, PinResponse, ProfileSummaryDto, RecentVlmActivity,
    RelatedItemSummary, RetriageRequest, RetriageResponse, SearchHit, SearchMatchSource,
    SearchQuery, SearchResponse, SimilarFileRequest, SimilarQuery, SseEvent, StatusResponse,
    TagMeta, TestProfileRequest, TestProfileResponse, ThunarActionMode, ThunarActionResult,
    TranscribeResponse, UndoRequest, UndoResponse, UpsertProfileRequest, ViewCounts,
};
pub use config::{
    AiAudioConfig, AiCpuConfig, AiFacesConfig, AiGpuConfig, CasierConfig, CategoryConfig,
    GeneralConfig, InboxConfig, MirrorConfig, NotesMirrorMode, OcrConfig, OrganizerConfig,
    PathsConfig, ResolvedRemoteProfile, ServerConfig, UiLocale, VlmProfile, VlmProfileKind,
    default_categories, default_config_path, default_config_path_with_lookup,
    default_reserved_tags, default_uds_path, default_uds_path_with_lookup, default_vlm_profiles,
    expand_path, expand_path_with_lookup,
};
pub use domain::{
    BundleArchetype, BundleMeta, EventEntry, FileEntry, GpuState, Item, ItemKind, ItemRelation,
    ItemStatus, ItemTag, ItemVectorMeta, Job, JobKind, JobStatus, LedgerOp, LedgerOpKind,
    RelationKind, RoutingFeedback, SearchMode, Tag, TagAssignment, TagSource, TranscriptSource,
    VectorRecord, VectorSpace, bundle_meta_from_json,
};
pub use error::ProtocolError;
