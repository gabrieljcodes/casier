//! Command-line argument definitions for `casier`.

use std::path::PathBuf;

use casier_protocol::{ItemKind, ItemStatus, SearchMode};
use clap::{Args, Parser, Subcommand, ValueEnum};
use uuid::Uuid;

/// Local-first download organizer, hybrid search, and personal archive CLI.
#[derive(Debug, Clone, Parser)]
#[command(
    name = "casier",
    version,
    about = "Minimalist CLI client for casierd over Unix Domain Socket"
)]
pub struct Cli {
    /// Override daemon Unix Domain Socket path.
    #[arg(long, global = true, value_name = "PATH")]
    pub socket: Option<PathBuf>,

    /// Override TOML configuration file path.
    #[arg(long, global = true, value_name = "PATH")]
    pub config: Option<PathBuf>,

    /// Emit raw machine-readable JSON output.
    #[arg(long, global = true)]
    pub json: bool,

    /// Subcommand to execute.
    #[command(subcommand)]
    pub command: Command,
}

/// Top-level `casier` subcommands.
#[derive(Debug, Clone, Subcommand)]
pub enum Command {
    /// Show daemon status, queue counters, and GPU telemetry.
    Status,

    /// Search tracked items via hybrid/FTS5 retrieval.
    Search(SearchArgs),

    /// Find items similar to an item UUID or a local image file.
    Similar(SimilarArgs),

    /// List tracked items with optional filters.
    List(ListArgs),

    /// List items currently in `cooling` or `needs_review` status.
    Review(ReviewArgs),

    /// Inspect full details, tags, vectors, relations, and ledger history for an item.
    Show {
        /// Item UUID.
        id: Uuid,
    },

    /// Register a local file path with `casierd`.
    Ingest(IngestArgs),

    /// Capture a link, note, or calendar event into the Chat-Inbox.
    Add(AddArgs),

    /// Show planned moves and quarantines without modifying files on disk.
    DryRun,

    /// Move an item into a target category (and optionally rename its stem).
    Move(MoveArgs),

    /// Pin an item so automatic reorganization leaves it untouched.
    Pin {
        /// Item UUID.
        id: Uuid,
    },

    /// Unpin an item so automatic reorganization can manage it again.
    Unpin {
        /// Item UUID.
        id: Uuid,
    },

    /// Revert a filesystem ledger batch (`last`, batch UUID, or item UUID).
    Undo {
        /// Rollback target: `"last"`, a batch UUID, or an item UUID.
        #[arg(default_value = "last")]
        target: String,
    },

    /// Stream live Server-Sent Events from `casierd`.
    WatchEvents,

    /// Manage the declarative `casier` TOML configuration file.
    Config(ConfigArgs),

    /// Inspect and download local AI models without requiring `casierd`.
    Models(ModelsArgs),

    /// Inspect or control the Tier 2 GPU VLM scheduler.
    Gpu(GpuArgs),

    /// Re-enqueue `gpu_vlm` only for existing non-pinned images (preserving Tier 1 & user tags).
    Retriage(RetriageArgs),

    /// Force-enqueue one-shot `audio_transcribe` for a video or audio item (even if > 15 min).
    Transcribe {
        /// Target item UUID.
        id: String,
    },

    /// Manage opt-in local CPU face detection & people scanning.
    Faces(FacesArgs),

    /// Reveal an item UUID or local path in the desktop file manager.
    Reveal {
        /// Item UUID or local file path.
        target: String,
    },

    /// Install or uninstall Thunar custom actions for `casier`.
    Thunar(ThunarArgs),

    /// Run standalone system, dependency, database, and desktop diagnostics.
    Doctor,
}

/// Arguments for `casier similar`.
#[derive(Debug, Clone, Args)]
pub struct SimilarArgs {
    /// Target item UUID or local image file path.
    pub target: String,

    /// Similarity space (`all`, `visual`, `text`).
    #[arg(long, value_enum, default_value_t = SimilarModeArg::All)]
    pub mode: SimilarModeArg,

    /// Maximum number of similar hits to return.
    #[arg(long)]
    pub limit: Option<usize>,
}

/// Arguments for `casier search`.
#[derive(Debug, Clone, Args)]
pub struct SearchArgs {
    /// Search query string.
    pub query: String,

    /// Retrieval mode (`all`, `visual`, `text`, `links`).
    #[arg(long, value_enum, default_value_t = SearchModeArg::All)]
    pub mode: SearchModeArg,

    /// Filter by category slug.
    #[arg(long, value_name = "SLUG")]
    pub category: Option<String>,

    /// Filter by canonical tag slug.
    #[arg(long, value_name = "SLUG")]
    pub tag: Option<String>,

    /// Maximum number of hits to return.
    #[arg(long, default_value_t = 30)]
    pub limit: usize,
}

/// Arguments for `casier retriage`.
#[derive(Debug, Clone, Args)]
pub struct RetriageArgs {
    /// Optional category slug to restrict re-triage (e.g. `references-visual` or `videos-clips`).
    #[arg(long, value_name = "SLUG")]
    pub category: Option<String>,

    /// Media kind to re-enqueue (`image`, `video`, `audio`, `bundle`, or `all`; defaults to `image`).
    #[arg(long, value_name = "KIND")]
    pub kind: Option<String>,

    /// Only re-enqueue items whose AI `summary` is empty.
    #[arg(long)]
    pub missing_summary: bool,

    /// Maximum number of non-pinned items to re-enqueue for `gpu_vlm` (default 50, max 500).
    #[arg(long)]
    pub limit: Option<usize>,
}

/// Arguments for `casier list`.
#[derive(Debug, Clone, Args)]
pub struct ListArgs {
    /// Filter by item kind (`file`, `link`, `note`, `event`).
    #[arg(long, value_enum)]
    pub kind: Option<ItemKindArg>,

    /// Filter by lifecycle status.
    #[arg(long, value_enum)]
    pub status: Option<ItemStatusArg>,

    /// Filter by category slug.
    #[arg(long, value_name = "SLUG")]
    pub category: Option<String>,

    /// Filter by canonical tag slug.
    #[arg(long, value_name = "SLUG")]
    pub tag: Option<String>,

    /// Maximum number of items to return.
    #[arg(long)]
    pub limit: Option<usize>,
}

/// Arguments for `casier review`.
#[derive(Debug, Clone, Args)]
pub struct ReviewArgs {
    /// Maximum number of items per status group (`cooling`, `needs_review`).
    #[arg(long)]
    pub limit: Option<usize>,
}

/// Arguments for `casier ingest`.
#[derive(Debug, Clone, Args)]
pub struct IngestArgs {
    /// Path to a local file (relative paths are resolved before sending).
    pub path: PathBuf,

    /// Skip waiting for the cooling period when supported by the daemon.
    #[arg(long)]
    pub now: bool,

    /// Preview ingestion without applying filesystem moves.
    #[arg(long)]
    pub dry_run: bool,
}

/// Arguments for `casier move`.
#[derive(Debug, Clone, Args)]
pub struct MoveArgs {
    /// Item UUID.
    pub id: Uuid,

    /// Destination category slug.
    pub category: String,

    /// Optional replacement filename stem (extension preserved by the daemon).
    #[arg(long, value_name = "NAME")]
    pub stem: Option<String>,
}

/// Arguments for `casier config`.
#[derive(Debug, Clone, Args)]
pub struct ConfigArgs {
    /// Configuration subcommand.
    #[command(subcommand)]
    pub command: ConfigCommand,
}

/// Subcommands under `casier config`.
#[derive(Debug, Clone, Subcommand)]
pub enum ConfigCommand {
    /// Write the default TOML configuration file, creating parent directories.
    Init {
        /// Overwrite an existing configuration file.
        #[arg(long)]
        force: bool,
    },

    /// Display the active configuration (from disk if present, otherwise defaults).
    Show,

    /// Print the resolved configuration file path.
    Path,
}

/// Arguments for `casier models`.
#[derive(Debug, Clone, Args)]
pub struct ModelsArgs {
    /// Model management subcommand.
    #[command(subcommand)]
    pub command: ModelsCommand,
}

/// Subcommands under `casier models`.
#[derive(Debug, Clone, Subcommand)]
pub enum ModelsCommand {
    /// List configured model files and installation/checksum status.
    List {
        /// Recompute SHA-256 checksums for installed model files.
        #[arg(long)]
        verify: bool,
    },

    /// Download model files directly into `paths.models_dir`.
    Pull {
        /// Specific model IDs to download (omit with `--all` or `--faces`).
        ids: Vec<String>,

        /// Download all manifest models.
        #[arg(long)]
        all: bool,

        /// Download the opt-in local CPU face detection & recognition models (`SCRFD` + `ArcFace`).
        #[arg(long)]
        faces: bool,

        /// Re-verify SHA-256 checksums of already-installed files.
        #[arg(long)]
        verify: bool,
    },
}

/// Arguments for `casier faces`.
#[derive(Debug, Clone, Args)]
pub struct FacesArgs {
    /// Face detection subcommand.
    #[command(subcommand)]
    pub command: FacesCommand,
}

/// Subcommands under `casier faces`.
#[derive(Debug, Clone, Subcommand)]
pub enum FacesCommand {
    /// Enqueue retroactive local CPU face detection (`cpu_faces`) for existing eligible media.
    Scan {
        /// Maximum number of eligible items to enqueue (default 200, max 2000).
        #[arg(long)]
        limit: Option<usize>,
    },
}

/// Arguments for `casier gpu`.
#[derive(Debug, Clone, Args)]
pub struct GpuArgs {
    /// GPU scheduler subcommand.
    #[command(subcommand)]
    pub command: GpuCommand,
}

/// Subcommands under `casier gpu`.
#[derive(Debug, Clone, Subcommand)]
pub enum GpuCommand {
    /// Display detailed GPU and NVML scheduler telemetry from `casierd`.
    Status,

    /// Wake the Tier 2 GPU worker to drain queued VLM jobs immediately.
    Drain,

    /// Evict the loaded VLM subprocess immediately and free all VRAM.
    Evict,
}

/// Arguments for `casier thunar`.
#[derive(Debug, Clone, Args)]
pub struct ThunarArgs {
    /// Thunar integration subcommand.
    #[command(subcommand)]
    pub command: ThunarCommand,
}

/// Subcommands under `casier thunar`.
#[derive(Debug, Clone, Subcommand)]
pub enum ThunarCommand {
    /// Install or update `casier-*` custom actions in Thunar's `uca.xml`.
    InstallActions {
        /// Override path to Thunar's `uca.xml` file.
        #[arg(long, value_name = "PATH")]
        uca_path: Option<PathBuf>,

        /// Override the `casier` binary path embedded in action commands.
        #[arg(long, value_name = "PATH")]
        bin: Option<PathBuf>,

        /// Also install the optional `Inspect in casier` GUI action (`casier-ui --item %f`).
        #[arg(long)]
        with_ui: bool,

        /// Explicit `casier-ui` binary path (implies `--with-ui`).
        #[arg(long, value_name = "PATH")]
        ui_bin: Option<PathBuf>,

        /// Preview changes without creating backups or writing to disk.
        #[arg(long)]
        dry_run: bool,
    },

    /// Remove only `casier-*` custom actions from Thunar's `uca.xml`.
    UninstallActions {
        /// Override path to Thunar's `uca.xml` file.
        #[arg(long, value_name = "PATH")]
        uca_path: Option<PathBuf>,

        /// Preview changes without creating backups or writing to disk.
        #[arg(long)]
        dry_run: bool,
    },
}

/// Arguments for `casier add`.
#[derive(Debug, Clone, Args)]
pub struct AddArgs {
    /// Free-text note, calendar event description, or HTTP(S) URL to capture.
    pub text_or_url: String,

    /// Explicit inbox item kind (`link`, `note`, or `event`). Auto-detected if omitted.
    #[arg(long, value_enum)]
    pub kind: Option<InboxKindArg>,

    /// Canonical tag slug to attach (may be repeated).
    #[arg(long = "tag", value_name = "SLUG")]
    pub tags: Vec<String>,

    /// Optional explicit item title.
    #[arg(long, value_name = "TITLE")]
    pub title: Option<String>,
}

/// CLI value enum restricting `casier add --kind` to `link|note|event`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum InboxKindArg {
    /// Captured HTTP(S) URL.
    Link,
    /// Free-form note.
    Note,
    /// Calendar event exported as `.ics`.
    Event,
}

impl From<InboxKindArg> for ItemKind {
    fn from(value: InboxKindArg) -> Self {
        match value {
            InboxKindArg::Link => Self::Link,
            InboxKindArg::Note => Self::Note,
            InboxKindArg::Event => Self::Event,
        }
    }
}

/// CLI value enum restricting `casier similar --mode` to `all|visual|text`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum SimilarModeArg {
    /// Combine visual and text similarity.
    All,
    /// Visual similarity via `SigLIP` 2 embeddings.
    Visual,
    /// Text semantic similarity via E5 embeddings.
    Text,
}

impl From<SimilarModeArg> for SearchMode {
    fn from(value: SimilarModeArg) -> Self {
        match value {
            SimilarModeArg::All => Self::All,
            SimilarModeArg::Visual => Self::Visual,
            SimilarModeArg::Text => Self::Text,
        }
    }
}

/// CLI value enum mirroring [`SearchMode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum SearchModeArg {
    /// Hybrid search across all indexed signals.
    All,
    /// Visual similarity mode.
    Visual,
    /// Text semantic and BM25 mode.
    Text,
    /// Restrict results to link items.
    Links,
}

impl From<SearchModeArg> for SearchMode {
    fn from(value: SearchModeArg) -> Self {
        match value {
            SearchModeArg::All => Self::All,
            SearchModeArg::Visual => Self::Visual,
            SearchModeArg::Text => Self::Text,
            SearchModeArg::Links => Self::Links,
        }
    }
}

/// CLI value enum mirroring [`ItemKind`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ItemKindArg {
    /// Local file item.
    File,
    /// Bookmarked or captured URL.
    Link,
    /// Free-form text note.
    Note,
    /// Calendar event.
    Event,
}

impl From<ItemKindArg> for ItemKind {
    fn from(value: ItemKindArg) -> Self {
        match value {
            ItemKindArg::File => Self::File,
            ItemKindArg::Link => Self::Link,
            ItemKindArg::Note => Self::Note,
            ItemKindArg::Event => Self::Event,
        }
    }
}

/// CLI value enum mirroring [`ItemStatus`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ItemStatusArg {
    /// Download still changing size/mtime.
    Stabilizing,
    /// Queued for GPU VLM enrichment.
    QueuedVlm,
    /// Waiting for cooling period completion.
    Cooling,
    /// Waiting for user review.
    NeedsReview,
    /// Organized in the library.
    Archived,
    /// Exact duplicate in quarantine.
    Duplicate,
    /// Ignored by user or rule.
    Ignored,
    /// File missing from disk.
    Missing,
}

impl From<ItemStatusArg> for ItemStatus {
    fn from(value: ItemStatusArg) -> Self {
        match value {
            ItemStatusArg::Stabilizing => Self::Stabilizing,
            ItemStatusArg::QueuedVlm => Self::QueuedVlm,
            ItemStatusArg::Cooling => Self::Cooling,
            ItemStatusArg::NeedsReview => Self::NeedsReview,
            ItemStatusArg::Archived => Self::Archived,
            ItemStatusArg::Duplicate => Self::Duplicate,
            ItemStatusArg::Ignored => Self::Ignored,
            ItemStatusArg::Missing => Self::Missing,
        }
    }
}
