//! Pure domain types aligned 1:1 with `casier`'s SQLite schema and `CHECK` constraints.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::error::ProtocolError;

macro_rules! string_enum {
    (
        $(#[$meta:meta])*
        pub enum $name:ident {
            $(
                $(#[$vmeta:meta])*
                $variant:ident => $str:literal,
            )+
        }
    ) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
        #[serde(rename_all = "snake_case")]
        pub enum $name {
            $(
                $(#[$vmeta])*
                $variant,
            )+
        }

        impl $name {
            /// All variants in declaration order.
            pub const ALL: &'static [Self] = &[$(Self::$variant),+];

            /// Canonical `snake_case` representation matching SQLite `CHECK` constraints.
            #[must_use]
            pub const fn as_str(self) -> &'static str {
                match self {
                    $(Self::$variant => $str,)+
                }
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(self.as_str())
            }
        }

        impl FromStr for $name {
            type Err = ProtocolError;

            fn from_str(s: &str) -> Result<Self, Self::Err> {
                match s {
                    $($str => Ok(Self::$variant),)+
                    other => Err(ProtocolError::InvalidEnumValue {
                        enum_name: stringify!($name),
                        value: other.to_owned(),
                    }),
                }
            }
        }
    };
}

string_enum! {
    /// Kind of library item stored in `items`.
    pub enum ItemKind {
        /// A local file tracked via `file_entries`.
        File => "file",
        /// A bookmarked or captured URL.
        Link => "link",
        /// A free-form text note from the Chat-Inbox.
        Note => "note",
        /// A calendar event tracked via `event_entries` and `.ics` vdir mirror.
        Event => "event",
        /// An atomic directory bundle (media pack, app/game, project, or file batch).
        Bundle => "bundle",
    }
}

string_enum! {
    /// Deterministic structural archetype detected for an atomic [`ItemKind::Bundle`] directory.
    pub enum BundleArchetype {
        /// Collection dominated by images and/or videos (`>= 75%`).
        MediaPack => "media_pack",
        /// Extracted game, launcher, mod, or portable desktop binary package.
        AppGame => "app_game",
        /// Source code, creative, Godot, Blender, or video editing project directory.
        Project => "project",
        /// Batch dominated by PDFs and office/text documents (`>= 75%`).
        DocBatch => "doc_batch",
        /// Batch dominated by audio tracks/recordings (`>= 75%`).
        AudioBatch => "audio_batch",
        /// Mixed or unclassified directory bundle.
        Mixed => "mixed",
    }
}

/// Extracted lightweight bundle metadata read from `items.metadata_json`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BundleMeta {
    /// Number of regular files discovered during the bounded scan.
    pub file_count: Option<u64>,
    /// Total byte size discovered during the bounded scan.
    pub total_bytes: Option<u64>,
    /// Detected deterministic archetype.
    pub archetype: Option<BundleArchetype>,
}

/// Extracts optional bundle summary fields stored inside `items.metadata_json`.
#[must_use]
pub fn bundle_meta_from_json(metadata: &serde_json::Value) -> BundleMeta {
    let file_count = metadata.get("bundle_file_count").and_then(serde_json::Value::as_u64);
    let total_bytes = metadata.get("bundle_total_bytes").and_then(serde_json::Value::as_u64);
    let archetype = metadata
        .get("bundle_archetype")
        .and_then(serde_json::Value::as_str)
        .and_then(|s| s.parse::<BundleArchetype>().ok());
    BundleMeta {
        file_count,
        total_bytes,
        archetype,
    }
}

string_enum! {
    /// Lifecycle status of an item in `items`.
    pub enum ItemStatus {
        /// File size/mtime is still changing (download in progress).
        Stabilizing => "stabilizing",
        /// Enqueued for optional GPU VLM enrichment.
        QueuedVlm => "queued_vlm",
        /// Classified and waiting for the cooling period before moving.
        Cooling => "cooling",
        /// Confidence below threshold or ambiguous; awaiting user review.
        NeedsReview => "needs_review",
        /// Organized into its final library destination.
        Archived => "archived",
        /// Exact duplicate moved to reversible quarantine.
        Duplicate => "duplicate",
        /// Explicitly ignored by user or rule.
        Ignored => "ignored",
        /// Expected file path no longer exists on disk.
        Missing => "missing",
    }
}

string_enum! {
    /// Provenance of a tag attached in `item_tags`.
    pub enum TagSource {
        /// Manually added by the user.
        User => "user",
        /// Derived from deterministic rules or configuration.
        Rule => "rule",
        /// Suggested by the local VLM profile.
        Vlm => "vlm",
        /// Extracted deterministically by CPU parsers/OCR.
        Extractor => "extractor",
        /// Automatically attached via local CPU face recognition & people clustering.
        Face => "face",
    }
}

string_enum! {
    /// Embedding vector space stored in `item_vectors`.
    pub enum VectorSpace {
        /// Visual/multimodal `SigLIP` 2 space.
        VisualSiglip2 => "visual_siglip2",
        /// Multilingual E5 text embedding space.
        TextE5 => "text_e5",
    }
}

string_enum! {
    /// Relationship type stored in `item_relations`.
    pub enum RelationKind {
        /// Nearest-neighbor semantic similarity link.
        Semantic => "semantic",
        /// Near-duplicate image/content relation (e.g. perceptual hash).
        DuplicateNear => "duplicate_near",
        /// Explicitly linked by the user.
        User => "user",
    }
}

string_enum! {
    /// Origin of an item's attached audio/video transcript.
    pub enum TranscriptSource {
        /// Parsed from a paired `.srt`, `.vtt`, or `.ass` sidecar file.
        Sidecar => "sidecar",
        /// Extracted from an embedded textual subtitle track in the container.
        Embedded => "embedded",
        /// Transcribed locally via `whisper-cli` (one-shot GPU/CPU ASR).
        Whisper => "whisper",
    }
}

string_enum! {
    /// Background job kinds stored in `jobs`.
    pub enum JobKind {
        /// Deterministic CPU extraction (MIME, BLAKE3, PDF text, EXIF, keyframes).
        CpuExtract => "cpu_extract",
        /// Optional CPU `tesseract` OCR (EN + PT-BR) for images/screenshots.
        CpuOcr => "cpu_ocr",
        /// CPU ONNX embedding generation (`SigLIP` 2 / `multilingual-e5-small`).
        CpuEmbed => "cpu_embed",
        /// Opt-in low-priority CPU ONNX face detection & clustering (`SCRFD` + `ArcFace`).
        CpuFaces => "cpu_faces",
        /// Preemptible local GPU VLM classification and naming.
        GpuVlm => "gpu_vlm",
        /// One-shot GPU-gated `whisper-cli` audio/video transcription.
        AudioTranscribe => "audio_transcribe",
        /// Metadata fetch for captured links.
        UrlFetch => "url_fetch",
    }
}

string_enum! {
    /// Execution state of a job in `jobs`.
    pub enum JobStatus {
        /// Waiting to be claimed by a worker.
        Queued => "queued",
        /// Currently leased by a worker.
        Running => "running",
        /// Completed successfully.
        Done => "done",
        /// Exhausted retries or hit a fatal error.
        Failed => "failed",
        /// Cancelled before completion.
        Cancelled => "cancelled",
    }
}

string_enum! {
    /// Reversible filesystem operation recorded in `ledger_ops`.
    pub enum LedgerOpKind {
        /// Moved and optionally renamed a file into the library.
        MoveRename => "move_rename",
        /// Created a symlink in the recent downloads view.
        SymlinkCreate => "symlink_create",
        /// Moved an exact duplicate into reversible quarantine.
        QuarantineMove => "quarantine_move",
        /// Manual user move/override recorded for undo.
        UserOverride => "user_override",
    }
}

string_enum! {
    /// Search mode accepted by `/v1/search`.
    #[derive(Default)]
    pub enum SearchMode {
        /// Hybrid search across all indexed signals and kinds.
        #[default]
        All => "all",
        /// Visual similarity via `SigLIP` 2 embeddings.
        Visual => "visual",
        /// Text semantic + BM25 search via E5 and FTS5.
        Text => "text",
        /// Restrict to link items.
        Links => "links",
    }
}

string_enum! {
    /// Runtime state of the GPU VLM scheduler.
    pub enum GpuState {
        /// GPU free and VLM process unloaded.
        Idle => "idle",
        /// External workload exceeded utilization, VRAM floor, or process blocklist.
        BusyExternal => "busy_external",
        /// `llama-server` subprocess currently loaded in VRAM.
        ModelLoaded => "model_loaded",
        /// Waiting for idle shutdown or post-preemption cooldown.
        CoolingDown => "cooling_down",
        /// GPU acceleration disabled in configuration.
        Disabled => "disabled",
        /// NVML or `llama-server` unavailable on this host.
        Unavailable => "unavailable",
    }
}

/// Core record mirroring the `items` table 1:1.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Item {
    /// `UUIDv7` identifier.
    pub id: Uuid,
    /// Item kind (`file`, `link`, `note`, `event`).
    pub kind: ItemKind,
    /// Lifecycle status.
    pub status: ItemStatus,
    /// Display title.
    pub title: String,
    /// Concise summary (extracted or VLM-generated).
    pub summary: String,
    /// Searchable full text body (notes, PDF text, OCR output).
    pub body_text: String,
    /// Source download URL or bookmarked link URL, when known.
    pub origin_url: Option<String>,
    /// Referring page URL captured from browser metadata, when known.
    pub referrer_url: Option<String>,
    /// Normalized domain derived from `origin_url` or `referrer_url`.
    pub origin_domain: Option<String>,
    /// Assigned category slug from `CasierConfig::categories`.
    pub category_slug: Option<String>,
    /// Classifier confidence score in `[0.0, 1.0]`, when scored.
    pub ai_confidence: Option<f32>,
    /// Whether the item is pinned (exempt from automatic reorganization).
    pub pinned: bool,
    /// Optional unidirectional Markdown mirror path stored in `items.mirror_md_path` (v2).
    #[serde(default)]
    pub mirror_md_path: Option<String>,
    /// Optional origin of any attached audio/video transcript (`items.transcript_source`, v3).
    #[serde(default)]
    pub transcript_source: Option<TranscriptSource>,
    /// Optional BCP-47 language code detected/supplied for the transcript (`items.transcript_lang`, v3).
    #[serde(default)]
    pub transcript_lang: Option<String>,
    /// Arbitrary extensible JSON metadata blob stored in `metadata_json`.
    pub metadata_json: serde_json::Value,
    /// Unix epoch timestamp in seconds when created.
    pub created_at: i64,
    /// Unix epoch timestamp in seconds when last updated.
    pub updated_at: i64,
}

/// File metadata mirroring the `file_entries` table 1:1.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileEntry {
    /// Foreign key referencing `items.id`.
    pub item_id: Uuid,
    /// Optional logical group ID for burst downloads or extracted archives.
    pub group_id: Option<Uuid>,
    /// Parent item ID when this file is a sidecar (e.g. `.srt`, `.xmp`).
    pub is_sidecar_of: Option<Uuid>,
    /// Original filename as first observed.
    pub original_filename: String,
    /// AI- or rule-suggested canonical English filename.
    pub suggested_filename: Option<String>,
    /// Current absolute path on disk (unique).
    pub current_path: String,
    /// Optional symlink path inside `recent_symlinks_dir`.
    pub recent_symlink_path: Option<String>,
    /// Optional unidirectional Markdown mirror path.
    pub mirror_md_path: Option<String>,
    /// Detected MIME type.
    pub mime_type: Option<String>,
    /// Lowercase file extension without leading dot.
    pub ext: Option<String>,
    /// File size in bytes.
    pub size_bytes: i64,
    /// Hex-encoded BLAKE3 digest.
    pub blake3: Option<String>,
    /// Hex-encoded perceptual hash for images/keyframes.
    pub phash: Option<String>,
    /// POSIX device ID (`st_dev`) for rename tracking.
    pub dev_id: Option<i64>,
    /// POSIX inode number (`st_ino`) for rename tracking.
    pub inode: Option<i64>,
    /// Cache key for generated thumbnail previews.
    pub thumb_key: Option<String>,
    /// Unix epoch timestamp (seconds) after which cooling completes.
    pub cooling_until: Option<i64>,
    /// Unix epoch timestamp (seconds) when archived into the library.
    pub archived_at: Option<i64>,
}

/// Calendar event metadata mirroring the `event_entries` table 1:1.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EventEntry {
    /// Foreign key referencing `items.id`.
    pub item_id: Uuid,
    /// Event start time in Unix epoch seconds (UTC).
    pub dtstart_utc: i64,
    /// Optional event end time in Unix epoch seconds (UTC).
    pub dtend_utc: Option<i64>,
    /// IANA timezone identifier (e.g. `"America/Sao_Paulo"`).
    pub timezone: String,
    /// Whether this event spans the entire day.
    pub all_day: bool,
    /// Optional location text.
    pub location: Option<String>,
    /// Optional RFC 5545 recurrence rule.
    pub rrule: Option<String>,
    /// Optional mirrored `.ics` file path in the `vdir` folder.
    pub ics_path: Option<String>,
    /// Unix epoch timestamp (seconds) when a reminder was last emitted.
    pub reminded_at: Option<i64>,
}

/// Canonical tag record mirroring the `tags` table 1:1.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tag {
    /// Autoincrement primary key.
    pub id: i64,
    /// Normalized lowercase slug matching `[a-z0-9-]+`.
    pub slug: String,
    /// Cached number of items using this tag.
    pub usage_count: i64,
}

/// Join row mirroring the `item_tags` table 1:1.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ItemTag {
    /// Foreign key referencing `items.id`.
    pub item_id: Uuid,
    /// Foreign key referencing `tags.id`.
    pub tag_id: i64,
    /// Origin of this tag assignment.
    pub source: TagSource,
}

/// Joined tag view including slug, usage count, and provenance.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TagAssignment {
    /// Tag row ID.
    pub tag_id: i64,
    /// Normalized lowercase slug.
    pub slug: String,
    /// Cached number of items using this tag.
    pub usage_count: i64,
    /// Origin of this tag assignment.
    pub source: TagSource,
}

/// Vector metadata mirroring `item_vectors` without the raw `f16` payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ItemVectorMeta {
    /// Foreign key referencing `items.id`.
    pub item_id: Uuid,
    /// Embedding vector space.
    pub space: VectorSpace,
    /// Sub-vector index (e.g. `0..N` for video keyframes).
    pub sub_index: u32,
    /// Vector dimensionality.
    pub dims: u32,
    /// Identifier of the model that produced the embedding.
    pub model_id: String,
}

/// Full vector row mirroring `item_vectors` 1:1 including raw little-endian `f16` bytes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VectorRecord {
    /// Foreign key referencing `items.id`.
    pub item_id: Uuid,
    /// Embedding vector space.
    pub space: VectorSpace,
    /// Sub-vector index (e.g. `0..N` for video keyframes).
    pub sub_index: u32,
    /// Vector dimensionality.
    pub dims: u32,
    /// L2-normalized embedding stored as little-endian IEEE 754 `f16` bytes.
    pub norm_f16: Vec<u8>,
    /// Identifier of the model that produced the embedding.
    pub model_id: String,
}

impl VectorRecord {
    /// Returns metadata without cloning the raw vector bytes.
    #[must_use]
    pub fn meta(&self) -> ItemVectorMeta {
        ItemVectorMeta {
            item_id: self.item_id,
            space: self.space,
            sub_index: self.sub_index,
            dims: self.dims,
            model_id: self.model_id.clone(),
        }
    }
}

/// Directed item relationship mirroring `item_relations` 1:1.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ItemRelation {
    /// Source item ID.
    pub src_item_id: Uuid,
    /// Destination item ID.
    pub dst_item_id: Uuid,
    /// Similarity or confidence score.
    pub score: f32,
    /// Relationship kind.
    pub relation: RelationKind,
}

/// Background job record mirroring `jobs` 1:1.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Job {
    /// Autoincrement primary key.
    pub id: i64,
    /// Target item ID.
    pub item_id: Uuid,
    /// Job kind.
    pub kind: JobKind,
    /// Current job status.
    pub status: JobStatus,
    /// Higher values run sooner.
    pub priority: i64,
    /// Number of execution attempts so far.
    pub attempts: i64,
    /// Maximum allowed attempts before transitioning to `Failed`.
    pub max_attempts: i64,
    /// Earliest Unix epoch timestamp (seconds) when the job may run.
    pub run_after: i64,
    /// Last recorded error message, if any.
    pub last_error: Option<String>,
    /// Unix epoch timestamp (seconds) when created.
    pub created_at: i64,
    /// Unix epoch timestamp (seconds) when last updated.
    pub updated_at: i64,
}

/// Reversible filesystem audit row mirroring `ledger_ops` 1:1.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LedgerOp {
    /// Autoincrement primary key.
    pub id: i64,
    /// Logical batch ID grouping related operations for atomic undo.
    pub batch_id: Uuid,
    /// Target item ID.
    pub item_id: Uuid,
    /// Operation kind.
    pub op_kind: LedgerOpKind,
    /// Original path before the operation, when applicable.
    pub src_path: Option<String>,
    /// Destination path after the operation, when applicable.
    pub dst_path: Option<String>,
    /// Symlink path created or modified, when applicable.
    pub symlink_path: Option<String>,
    /// Hex-encoded BLAKE3 digest verified during the move, when applicable.
    pub blake3_verified: Option<String>,
    /// Unix epoch timestamp (seconds) when reverted, if undone.
    pub undone_at: Option<i64>,
    /// Unix epoch timestamp (seconds) when recorded.
    pub created_at: i64,
}

/// User routing correction record mirroring `routing_feedback` 1:1.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoutingFeedback {
    /// Autoincrement primary key.
    pub id: i64,
    /// Optional item ID (nullable because `ON DELETE SET NULL`).
    pub item_id: Option<Uuid>,
    /// Original filename at the time of correction.
    pub original_filename: Option<String>,
    /// MIME type at the time of correction.
    pub mime_type: Option<String>,
    /// Source domain at the time of correction.
    pub origin_domain: Option<String>,
    /// Short snippet summarizing the item.
    pub summary_snippet: Option<String>,
    /// Category previously predicted by rules/AI.
    pub predicted_category: Option<String>,
    /// Category chosen by the user.
    pub chosen_category: String,
    /// Filename chosen by the user, if renamed.
    pub chosen_filename: Option<String>,
    /// Optional raw `f16` embedding for few-shot nearest-neighbor retrieval.
    pub embed_f16: Option<Vec<u8>>,
    /// Unix epoch timestamp (seconds) when recorded.
    pub created_at: i64,
}
