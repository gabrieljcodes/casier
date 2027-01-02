//! Declarative TOML configuration, validation, and path expansion helpers.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::error::ProtocolError;

/// Top-level `casier` configuration loaded from TOML.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CasierConfig {
    /// General runtime preferences.
    pub general: GeneralConfig,
    /// Filesystem locations used by the daemon and mirrors.
    pub paths: PathsConfig,
    /// Download triage, cooling, and quarantine policies.
    pub organizer: OrganizerConfig,
    /// Configured library categories.
    pub categories: Vec<CategoryConfig>,
    /// CPU-only embedding and optional OCR configuration.
    pub ai_cpu: AiCpuConfig,
    /// Preemptible local GPU VLM scheduler configuration.
    pub ai_gpu: AiGpuConfig,
    /// One-shot GPU-gated audio/video transcription configuration (`whisper-cli`).
    pub ai_audio: AiAudioConfig,
    /// Opt-in local CPU ONNX face detection and people clustering configuration.
    pub ai_faces: AiFacesConfig,
    /// Mirroring mode configuration.
    pub mirror: MirrorConfig,
    /// Chat-Inbox URL fetch, event, mirror, and reminder settings.
    pub inbox: InboxConfig,
    /// Local daemon IPC/HTTP server settings.
    pub server: ServerConfig,
}

impl Default for CasierConfig {
    fn default() -> Self {
        Self {
            general: GeneralConfig::default(),
            paths: PathsConfig::default(),
            organizer: OrganizerConfig::default(),
            categories: default_categories(),
            ai_cpu: AiCpuConfig::default(),
            ai_gpu: AiGpuConfig::default(),
            ai_audio: AiAudioConfig::default(),
            ai_faces: AiFacesConfig::default(),
            mirror: MirrorConfig::default(),
            inbox: InboxConfig::default(),
            server: ServerConfig::default(),
        }
    }
}

impl CasierConfig {
    /// Parses a TOML configuration string and validates every section.
    ///
    /// # Errors
    /// Returns [`ProtocolError::TomlParse`] on syntax/type errors or
    /// [`ProtocolError::Validation`] if semantic constraints fail.
    pub fn from_toml_str(input: &str) -> Result<Self, ProtocolError> {
        let cfg: Self =
            toml::from_str(input).map_err(|err| ProtocolError::TomlParse(err.to_string()))?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Serializes this configuration to a formatted TOML string.
    ///
    /// # Errors
    /// Returns [`ProtocolError::TomlSerialize`] if serialization fails.
    pub fn to_toml_string(&self) -> Result<String, ProtocolError> {
        toml::to_string_pretty(self).map_err(|err| ProtocolError::TomlSerialize(err.to_string()))
    }

    /// Validates all configuration invariants.
    ///
    /// # Errors
    /// Returns [`ProtocolError::Validation`] describing the first violated rule.
    pub fn validate(&self) -> Result<(), ProtocolError> {
        self.general.validate()?;
        self.paths.validate()?;
        self.organizer.validate()?;
        validate_categories(&self.categories)?;
        self.ai_cpu.validate()?;
        self.ai_gpu.validate()?;
        self.ai_audio.validate()?;
        self.ai_faces.validate()?;
        self.inbox.validate()?;
        self.server.validate()?;
        Ok(())
    }
}

/// UI display language persisted in `general.locale`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum UiLocale {
    /// English (default).
    #[default]
    #[serde(rename = "en")]
    En,
    /// Brazilian Portuguese.
    #[serde(rename = "pt-BR")]
    PtBr,
}

impl UiLocale {
    /// All supported UI locales in declaration order.
    pub const ALL: &'static [Self] = &[Self::En, Self::PtBr];

    /// Returns the canonical BCP-47 tag (`"en"` or `"pt-BR"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::En => "en",
            Self::PtBr => "pt-BR",
        }
    }

    /// Returns the native display label for locale pickers.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::En => "English (en)",
            Self::PtBr => "Português (pt-BR)",
        }
    }
}

impl fmt::Display for UiLocale {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for UiLocale {
    type Err = ProtocolError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim() {
            "en" | "EN" | "en-US" | "en_US" => Ok(Self::En),
            "pt-BR" | "pt-br" | "pt_BR" | "pt" => Ok(Self::PtBr),
            other => Err(ProtocolError::InvalidEnumValue {
                enum_name: "UiLocale",
                value: other.to_owned(),
            }),
        }
    }
}

/// Default maximum audio/video duration (seconds) eligible for automatic `audio_transcribe`.
const fn default_max_transcribe_secs() -> u64 {
    900
}

/// Default minimum free VRAM (MiB) required before launching `whisper-cli` on GPU.
const fn default_audio_required_free_vram_mib() -> u32 {
    2200
}

/// Default wall-clock timeout (seconds) for a single `whisper-cli` transcription call.
const fn default_audio_timeout_secs() -> u64 {
    180
}

/// Default `whisper-cli` `--no-speech-thold` threshold.
const fn default_no_speech_thold() -> f32 {
    0.60
}

/// Default `whisper-cli` model profile slug (`"whisper-turbo"` or `"whisper-large"`).
fn default_audio_model_profile() -> String {
    "whisper-turbo".to_owned()
}

/// Default `whisper-cli` language (`"auto"` for automatic PT-BR/EN detection).
fn default_audio_language() -> String {
    "auto".to_owned()
}

/// Default `whisper-cli` binary name (auto-discovered on `PATH` or overridden path).
fn default_whisper_bin() -> String {
    "whisper-cli".to_owned()
}

const fn default_true() -> bool {
    true
}

/// One-shot GPU-gated audio/video transcription settings (`[ai_audio]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AiAudioConfig {
    /// Whether automatic Tier 2 `audio_transcribe` jobs are enabled (when model is present).
    pub enabled: bool,
    /// `whisper-cli` binary name or path (defaults to `"whisper-cli"` on `PATH`).
    pub whisper_bin: String,
    /// Model profile (`"whisper-turbo"` or `"whisper-large"`).
    pub model_profile: String,
    /// Whether to run `whisper-cli` on GPU via Vulkan (passes `-ng` when `false`).
    pub use_gpu: bool,
    /// Minimum free VRAM (MiB) required by `VramGate` before launching GPU transcription.
    pub required_free_vram_mib: u32,
    /// Maximum media duration (seconds) eligible for automatic transcription (`900` = 15 min).
    pub max_transcribe_secs: u64,
    /// Language hint passed to `-l` (`"auto"`, `"pt"`, `"en"`, etc.).
    pub language: String,
    /// When `true`, writes a paired `<stem>.srt` sidecar next to the media file.
    pub write_srt_sidecar: bool,
    /// Wall-clock timeout (seconds) for a single transcription subprocess.
    pub timeout_secs: u64,
    /// Whisper `--no-speech-thold` threshold (`0.0..=1.0`).
    pub no_speech_thold: f32,
}

impl Default for AiAudioConfig {
    fn default() -> Self {
        Self {
            enabled: default_true(),
            whisper_bin: default_whisper_bin(),
            model_profile: default_audio_model_profile(),
            use_gpu: default_true(),
            required_free_vram_mib: default_audio_required_free_vram_mib(),
            max_transcribe_secs: default_max_transcribe_secs(),
            language: default_audio_language(),
            write_srt_sidecar: false,
            timeout_secs: default_audio_timeout_secs(),
            no_speech_thold: default_no_speech_thold(),
        }
    }
}

impl AiAudioConfig {
    /// Validates `[ai_audio]` configuration values.
    pub fn validate(&self) -> Result<(), ProtocolError> {
        require_non_empty("ai_audio.whisper_bin", &self.whisper_bin)?;
        require_non_empty("ai_audio.language", &self.language)?;
        if !matches!(self.model_profile.as_str(), "whisper-turbo" | "whisper-large") {
            return Err(ProtocolError::validation(
                "ai_audio.model_profile",
                format!(
                    "must be `whisper-turbo` or `whisper-large`, got `{}`",
                    self.model_profile
                ),
            ));
        }
        if self.timeout_secs < 10 {
            return Err(ProtocolError::validation(
                "ai_audio.timeout_secs",
                "must be at least 10 seconds",
            ));
        }
        if self.max_transcribe_secs == 0 {
            return Err(ProtocolError::validation(
                "ai_audio.max_transcribe_secs",
                "must be greater than 0",
            ));
        }
        if !self.no_speech_thold.is_finite()
            || self.no_speech_thold < 0.0
            || self.no_speech_thold > 1.0
        {
            return Err(ProtocolError::validation(
                "ai_audio.no_speech_thold",
                "must be finite and in [0.0, 1.0]",
            ));
        }
        Ok(())
    }
}

/// Default cosine similarity threshold for incremental face clustering (`Balanced = 0.50`).
const fn default_faces_similarity_threshold() -> f32 {
    0.50
}

/// Default minimum SCRFD face detection confidence score (`0.65`).
const fn default_faces_min_det_score() -> f32 {
    0.65
}

/// Default minimum face bounding-box side in pixels (`40`).
const fn default_faces_min_face_px() -> u32 {
    40
}

/// Default `InsightFace` recognizer profile (`"faces-fast"` = `w600k_mbf.onnx`).
fn default_faces_model_profile() -> String {
    "faces-fast".to_owned()
}

/// Opt-in local CPU ONNX face detection and people clustering settings (`[ai_faces]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AiFacesConfig {
    /// Strictly opt-in toggle (`false` by default). When `true` and models are installed,
    /// eligible photos/keyframes are enqueued for low-priority `cpu_faces` jobs.
    pub enabled: bool,
    /// Skip items in art/anime categories or carrying illustration tags (`anime`, `illustration`,
    /// `pixel-art`, `comics`, `character-design`) to prevent 2D character false clusters.
    pub skip_illustrated: bool,
    /// When `true`, also scan the 3 extracted video keyframes (`source_frame = 0..2`).
    pub include_video_keyframes: bool,
    /// Cosine similarity threshold (`Strict = 0.58`, `Balanced = 0.50`, `Loose = 0.42`).
    pub similarity_threshold: f32,
    /// Minimum face detector confidence score in `[0.10, 0.99]`.
    pub min_det_score: f32,
    /// Minimum face bounding-box width/height in pixels (`>= 16`).
    pub min_face_px: u32,
    /// Optional prefix prepended to auto-generated person tag slugs (e.g. `""` -> `#ana`,
    /// `"person-"` -> `#person-ana`).
    pub tag_prefix: String,
    /// Face recognition model profile (`"faces-fast"` = `MobileFaceNet`, `"faces-quality"` = `ResNet50`).
    pub model_profile: String,
}

impl Default for AiFacesConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            skip_illustrated: default_true(),
            include_video_keyframes: default_true(),
            similarity_threshold: default_faces_similarity_threshold(),
            min_det_score: default_faces_min_det_score(),
            min_face_px: default_faces_min_face_px(),
            tag_prefix: String::new(),
            model_profile: default_faces_model_profile(),
        }
    }
}

impl AiFacesConfig {
    /// Validates `[ai_faces]` configuration values.
    pub fn validate(&self) -> Result<(), ProtocolError> {
        if !self.similarity_threshold.is_finite()
            || self.similarity_threshold < 0.10
            || self.similarity_threshold > 0.95
        {
            return Err(ProtocolError::validation(
                "ai_faces.similarity_threshold",
                "must be finite and in [0.10, 0.95]",
            ));
        }
        if !self.min_det_score.is_finite()
            || self.min_det_score < 0.10
            || self.min_det_score > 0.99
        {
            return Err(ProtocolError::validation(
                "ai_faces.min_det_score",
                "must be finite and in [0.10, 0.99]",
            ));
        }
        if self.min_face_px < 16 {
            return Err(ProtocolError::validation(
                "ai_faces.min_face_px",
                "must be at least 16 pixels",
            ));
        }
        if self.tag_prefix.len() > 32
            || self
                .tag_prefix
                .chars()
                .any(|c| c.is_control() || c.is_whitespace())
        {
            return Err(ProtocolError::validation(
                "ai_faces.tag_prefix",
                "must be <= 32 chars with no whitespace or control characters",
            ));
        }
        if !matches!(self.model_profile.as_str(), "faces-fast" | "faces-quality") {
            return Err(ProtocolError::validation(
                "ai_faces.model_profile",
                format!(
                    "must be `faces-fast` or `faces-quality`, got `{}`",
                    self.model_profile
                ),
            ));
        }
        Ok(())
    }
}

/// General runtime preferences.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct GeneralConfig {
    /// When `true`, record planned moves without mutating files on disk.
    pub dry_run: bool,
    /// Log level filter (e.g. `"info"`, `"debug"`).
    pub log_level: String,
    /// UI display language (`"en"` or `"pt-BR"`).
    pub locale: UiLocale,
    /// Language used for auto-generated filenames of generic downloads.
    pub rename_language: String,
    /// Language used for the canonical tag vocabulary.
    pub tags_language: String,
}

impl Default for GeneralConfig {
    fn default() -> Self {
        Self {
            dry_run: false,
            log_level: "info".to_owned(),
            locale: UiLocale::default(),
            rename_language: "en".to_owned(),
            tags_language: "en".to_owned(),
        }
    }
}

impl GeneralConfig {
    fn validate(&self) -> Result<(), ProtocolError> {
        require_non_empty("general.log_level", &self.log_level)?;
        require_non_empty("general.rename_language", &self.rename_language)?;
        require_non_empty("general.tags_language", &self.tags_language)?;
        Ok(())
    }
}

/// Filesystem paths used by `casier`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct PathsConfig {
    /// Watched downloads directory.
    pub downloads_dir: PathBuf,
    /// Root destination library directory (XDG personal dirs stay untouched).
    pub library_dir: PathBuf,
    /// View directory holding TTL-bounded symlinks to recent downloads.
    pub recent_symlinks_dir: PathBuf,
    /// Reversible quarantine directory for exact `BLAKE3` duplicates.
    pub quarantine_dir: PathBuf,
    /// Unidirectional Markdown mirror directory (`SQLite -> .md`).
    pub notes_mirror_dir: PathBuf,
    /// `vdir` directory storing exported `.ics` calendar events.
    pub events_ics_dir: PathBuf,
    /// Primary SQLite database path.
    pub db_path: PathBuf,
    /// Cache directory for thumbnails and derived artifacts.
    pub cache_dir: PathBuf,
    /// Directory storing downloaded ONNX and GGUF model files.
    pub models_dir: PathBuf,
}

impl Default for PathsConfig {
    fn default() -> Self {
        Self {
            downloads_dir: PathBuf::from("~/Downloads"),
            library_dir: PathBuf::from("~/Biblioteca"),
            recent_symlinks_dir: PathBuf::from("~/Downloads/Recentes"),
            quarantine_dir: PathBuf::from("~/.local/share/casier/quarantine"),
            notes_mirror_dir: PathBuf::from("~/Biblioteca/Notas & Links"),
            events_ics_dir: PathBuf::from("~/Biblioteca/Compromissos"),
            db_path: PathBuf::from("~/.local/share/casier/casier.db"),
            cache_dir: PathBuf::from("~/.cache/casier"),
            models_dir: PathBuf::from("~/.local/share/casier/models"),
        }
    }
}

impl PathsConfig {
    fn validate(&self) -> Result<(), ProtocolError> {
        require_non_empty_path("paths.downloads_dir", &self.downloads_dir)?;
        require_non_empty_path("paths.library_dir", &self.library_dir)?;
        require_non_empty_path("paths.recent_symlinks_dir", &self.recent_symlinks_dir)?;
        require_non_empty_path("paths.quarantine_dir", &self.quarantine_dir)?;
        require_non_empty_path("paths.notes_mirror_dir", &self.notes_mirror_dir)?;
        require_non_empty_path("paths.events_ics_dir", &self.events_ics_dir)?;
        require_non_empty_path("paths.db_path", &self.db_path)?;
        require_non_empty_path("paths.cache_dir", &self.cache_dir)?;
        require_non_empty_path("paths.models_dir", &self.models_dir)?;
        Ok(())
    }

    /// Expands `~` and `$VAR` / `${VAR}` placeholders in all paths using process env.
    ///
    /// # Errors
    /// Returns [`ProtocolError::MissingEnvVar`] or [`ProtocolError::InvalidPath`]
    /// if any path fails expansion.
    pub fn expand_all(&self) -> Result<Self, ProtocolError> {
        self.expand_all_with_lookup(|var| std::env::var(var).ok())
    }

    /// Expands all paths using a caller-supplied environment lookup function.
    ///
    /// # Errors
    /// Returns [`ProtocolError::MissingEnvVar`] or [`ProtocolError::InvalidPath`]
    /// if any path fails expansion.
    pub fn expand_all_with_lookup(
        &self,
        lookup: impl Fn(&str) -> Option<String>,
    ) -> Result<Self, ProtocolError> {
        Ok(Self {
            downloads_dir: expand_path_with_lookup(&self.downloads_dir, &lookup)?,
            library_dir: expand_path_with_lookup(&self.library_dir, &lookup)?,
            recent_symlinks_dir: expand_path_with_lookup(&self.recent_symlinks_dir, &lookup)?,
            quarantine_dir: expand_path_with_lookup(&self.quarantine_dir, &lookup)?,
            notes_mirror_dir: expand_path_with_lookup(&self.notes_mirror_dir, &lookup)?,
            events_ics_dir: expand_path_with_lookup(&self.events_ics_dir, &lookup)?,
            db_path: expand_path_with_lookup(&self.db_path, &lookup)?,
            cache_dir: expand_path_with_lookup(&self.cache_dir, &lookup)?,
            models_dir: expand_path_with_lookup(&self.models_dir, &lookup)?,
        })
    }
}

/// Download organizer rules and retention thresholds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OrganizerConfig {
    /// Seconds to keep classified downloads in place before moving.
    pub cooling_period_secs: u64,
    /// Minimum confidence in `(0.0, 1.0]` required for automatic moves.
    pub min_confidence_to_move: f32,
    /// Maximum age in days for symlinks kept in `recent_symlinks_dir`.
    pub recent_ttl_days: u32,
    /// Maximum number of symlinks retained in `recent_symlinks_dir`.
    pub recent_max_symlinks: usize,
    /// Optional retention window in days before quarantined duplicates may be pruned.
    pub quarantine_ttl_days: Option<u32>,
    /// Only auto-rename files whose original name looks generic/hashed.
    pub rename_generic_only: bool,
    /// Glob patterns ignored by the downloads watcher.
    pub ignore_globs: Vec<String>,
}

impl Default for OrganizerConfig {
    fn default() -> Self {
        Self {
            cooling_period_secs: 600,
            min_confidence_to_move: 0.78,
            recent_ttl_days: 7,
            recent_max_symlinks: 60,
            quarantine_ttl_days: None,
            rename_generic_only: true,
            ignore_globs: vec![
                ".*".to_owned(),
                "*.part".to_owned(),
                "*.crdownload".to_owned(),
                "*.download".to_owned(),
                "*.opdownload".to_owned(),
                "*.tmp".to_owned(),
            ],
        }
    }
}

impl OrganizerConfig {
    fn validate(&self) -> Result<(), ProtocolError> {
        if !self.min_confidence_to_move.is_finite()
            || self.min_confidence_to_move <= 0.0
            || self.min_confidence_to_move > 1.0
        {
            return Err(ProtocolError::validation(
                "organizer.min_confidence_to_move",
                "must be finite and in (0.0, 1.0]",
            ));
        }
        if self.recent_max_symlinks == 0 {
            return Err(ProtocolError::validation(
                "organizer.recent_max_symlinks",
                "must be greater than 0",
            ));
        }
        if self.quarantine_ttl_days == Some(0) {
            return Err(ProtocolError::validation(
                "organizer.quarantine_ttl_days",
                "must be greater than 0 when set",
            ));
        }
        for (idx, glob) in self.ignore_globs.iter().enumerate() {
            validate_glob(&format!("organizer.ignore_globs[{idx}]"), glob)?;
        }
        Ok(())
    }
}

/// Destination library category definition.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CategoryConfig {
    /// Strict lowercase identifier matching `[a-z0-9-]+`.
    pub slug: String,
    /// Folder name created under `paths.library_dir` when `path_override` is unset.
    pub folder: String,
    /// English description injected into routing prompts.
    pub description: String,
    /// Optional explicit directory overriding `paths.library_dir/<folder>`.
    #[serde(default)]
    pub path_override: Option<PathBuf>,
    /// Lowercase extensions (without leading dot) routed deterministically.
    #[serde(default)]
    pub deterministic_exts: Vec<String>,
}

impl CategoryConfig {
    /// Resolves the destination directory for this category.
    #[must_use]
    pub fn resolved_dir(&self, library_dir: &Path) -> PathBuf {
        self.path_override
            .clone()
            .unwrap_or_else(|| library_dir.join(&self.folder))
    }
}

/// Returns the default library categories for `casier`.
#[must_use]
pub fn default_categories() -> Vec<CategoryConfig> {
    vec![
        CategoryConfig {
            slug: "references-visual".to_owned(),
            folder: "Visual References".to_owned(),
            description: "Visual inspiration, concept art, design references, and screenshots"
                .to_owned(),
            path_override: None,
            deterministic_exts: vec_strings(&["psd", "kra", "xcf", "clip", "fig", "aseprite"]),
        },
        CategoryConfig {
            slug: "videos-clips".to_owned(),
            folder: "Videos & Clips".to_owned(),
            description: "Videos, screen recordings, animations, and short clips".to_owned(),
            path_override: None,
            deterministic_exts: vec_strings(&["mp4", "mkv", "webm", "mov", "avi", "m4v"]),
        },
        CategoryConfig {
            slug: "documents-pdfs".to_owned(),
            folder: "Documents & PDFs".to_owned(),
            description: "Documents, PDFs, papers, ebooks, spreadsheets, and slides".to_owned(),
            path_override: None,
            deterministic_exts: vec_strings(&[
                "pdf", "doc", "docx", "odt", "rtf", "epub", "pptx", "xlsx", "csv",
            ]),
        },
        CategoryConfig {
            slug: "code-assets".to_owned(),
            folder: "Code & Assets".to_owned(),
            description: "Source code, configuration files, fonts, shaders, and 3D assets"
                .to_owned(),
            path_override: None,
            deterministic_exts: vec_strings(&[
                "rs", "py", "ts", "tsx", "js", "jsx", "go", "c", "cpp", "h", "hpp", "toml", "yaml",
                "yml", "json", "nix", "sh", "sql", "wasm", "ttf", "otf", "woff2", "blend", "glb",
                "gltf", "obj",
            ]),
        },
        CategoryConfig {
            slug: "installers-archives".to_owned(),
            folder: "Installers & Archives".to_owned(),
            description: "Archives, disk images, packages, and executable installers".to_owned(),
            path_override: None,
            deterministic_exts: vec_strings(&[
                "zip", "tar", "gz", "xz", "zst", "bz2", "7z", "rar", "appimage", "deb", "rpm",
                "iso", "flatpak", "whl",
            ]),
        },
    ]
}

fn validate_categories(categories: &[CategoryConfig]) -> Result<(), ProtocolError> {
    if categories.is_empty() {
        return Err(ProtocolError::validation(
            "categories",
            "must define at least one category",
        ));
    }
    let mut seen = BTreeSet::new();
    for (idx, cat) in categories.iter().enumerate() {
        let prefix = format!("categories[{idx}]");
        validate_slug(&format!("{prefix}.slug"), &cat.slug)?;
        if !seen.insert(cat.slug.as_str()) {
            return Err(ProtocolError::validation(
                format!("{prefix}.slug"),
                format!("duplicate category slug `{}`", cat.slug),
            ));
        }
        require_non_empty(&format!("{prefix}.folder"), &cat.folder)?;
        if cat.folder.contains('/') || cat.folder.contains('\\') || cat.folder == ".." {
            return Err(ProtocolError::validation(
                format!("{prefix}.folder"),
                "must be a single directory name without path separators or `..`",
            ));
        }
        require_non_empty(&format!("{prefix}.description"), &cat.description)?;
        if let Some(override_path) = &cat.path_override {
            require_non_empty_path(&format!("{prefix}.path_override"), override_path)?;
        }
        for (ext_idx, ext) in cat.deterministic_exts.iter().enumerate() {
            if ext.is_empty()
                || ext.starts_with('.')
                || !ext
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
            {
                return Err(ProtocolError::validation(
                    format!("{prefix}.deterministic_exts[{ext_idx}]"),
                    "must be lowercase ASCII alphanumeric without a leading dot",
                ));
            }
        }
    }
    Ok(())
}

/// Optional CPU `tesseract` OCR configuration for Tier 1 image/screenshot extraction.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct OcrConfig {
    /// Whether Tier 1 CPU OCR runs on images and screenshots.
    pub enabled: bool,
    /// Tesseract traineddata language codes (default EN + PT-BR).
    pub languages: Vec<String>,
    /// Maximum edge length in pixels before downscaling prior to OCR.
    pub max_image_edge_px: u32,
}

impl Default for OcrConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            languages: vec_strings(&["eng", "por"]),
            max_image_edge_px: 2048,
        }
    }
}

impl OcrConfig {
    fn validate(&self) -> Result<(), ProtocolError> {
        if self.enabled && self.languages.is_empty() {
            return Err(ProtocolError::validation(
                "ai_cpu.ocr.languages",
                "must contain at least one language when OCR is enabled",
            ));
        }
        for (idx, lang) in self.languages.iter().enumerate() {
            if lang.is_empty() || !lang.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
                return Err(ProtocolError::validation(
                    format!("ai_cpu.ocr.languages[{idx}]"),
                    "must be non-empty ASCII alphanumeric or `_`",
                ));
            }
        }
        if self.max_image_edge_px < 64 {
            return Err(ProtocolError::validation(
                "ai_cpu.ocr.max_image_edge_px",
                "must be at least 64 pixels",
            ));
        }
        Ok(())
    }
}

/// CPU-only embedding and OCR pipeline configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AiCpuConfig {
    /// Visual embedding model identifier.
    pub visual_model: String,
    /// Text embedding model identifier.
    pub text_model: String,
    /// Seconds of inactivity before unloading ONNX CPU sessions.
    pub idle_unload_secs: u64,
    /// Intra-op thread count for ONNX Runtime.
    pub intra_op_threads: usize,
    /// Maximum concurrent Tier 1 CPU extraction/OCR jobs.
    pub max_concurrent_jobs: usize,
    /// Timeout in seconds for bounded extraction subprocesses (`ffmpeg`, `ffprobe`, `pdftotext`, `pdftoppm`).
    pub subprocess_timeout_secs: u64,
    /// Maximum number of PDF pages extracted for FTS5 indexing.
    pub pdf_max_pages: u32,
    /// Maximum UTF-8 byte budget for extracted PDF text.
    pub pdf_max_text_bytes: usize,
    /// Maximum number of archive entry names inspected (headers only).
    pub archive_max_entries: usize,
    /// Timeout in seconds for CPU `tesseract` OCR runs.
    pub ocr_timeout_secs: u64,
    /// Minimum calibrated `SigLIP` 2 sigmoid score in `[0.0, 1.0]` for visual search hits.
    pub visual_min_score: f32,
    /// Lightweight CPU OCR configuration (`tesseract`).
    pub ocr: OcrConfig,
}

impl Default for AiCpuConfig {
    fn default() -> Self {
        Self {
            visual_model: "siglip2-base-patch16-256".to_owned(),
            text_model: "multilingual-e5-small".to_owned(),
            idle_unload_secs: 60,
            intra_op_threads: 4,
            max_concurrent_jobs: 2,
            subprocess_timeout_secs: 25,
            pdf_max_pages: 20,
            pdf_max_text_bytes: 262_144,
            archive_max_entries: 500,
            ocr_timeout_secs: 20,
            visual_min_score: 0.15,
            ocr: OcrConfig::default(),
        }
    }
}

impl AiCpuConfig {
    fn validate(&self) -> Result<(), ProtocolError> {
        require_non_empty("ai_cpu.visual_model", &self.visual_model)?;
        require_non_empty("ai_cpu.text_model", &self.text_model)?;
        if self.intra_op_threads == 0 {
            return Err(ProtocolError::validation(
                "ai_cpu.intra_op_threads",
                "must be greater than 0",
            ));
        }
        if self.max_concurrent_jobs == 0 {
            return Err(ProtocolError::validation(
                "ai_cpu.max_concurrent_jobs",
                "must be at least 1",
            ));
        }
        if self.subprocess_timeout_secs == 0 {
            return Err(ProtocolError::validation(
                "ai_cpu.subprocess_timeout_secs",
                "must be at least 1",
            ));
        }
        if self.pdf_max_pages == 0 {
            return Err(ProtocolError::validation(
                "ai_cpu.pdf_max_pages",
                "must be at least 1",
            ));
        }
        if self.pdf_max_text_bytes < 1024 {
            return Err(ProtocolError::validation(
                "ai_cpu.pdf_max_text_bytes",
                "must be at least 1024",
            ));
        }
        if self.archive_max_entries == 0 {
            return Err(ProtocolError::validation(
                "ai_cpu.archive_max_entries",
                "must be at least 1",
            ));
        }
        if self.ocr_timeout_secs == 0 {
            return Err(ProtocolError::validation(
                "ai_cpu.ocr_timeout_secs",
                "must be at least 1",
            ));
        }
        if !self.visual_min_score.is_finite() || !(0.0..=1.0).contains(&self.visual_min_score) {
            return Err(ProtocolError::validation(
                "ai_cpu.visual_min_score",
                "must be finite and in [0.0, 1.0]",
            ));
        }
        self.ocr.validate()?;
        Ok(())
    }
}

/// Execution backend kind for a named VLM profile.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VlmProfileKind {
    /// Local `llama-server` subprocess managed by the daemon's NVML `VramGate`.
    #[default]
    Local,
    /// External OpenAI-compatible HTTP/HTTPS `/v1/chat/completions` endpoint.
    Remote,
}

impl VlmProfileKind {
    /// Returns the canonical `snake_case` identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::Remote => "remote",
        }
    }
}

impl fmt::Display for VlmProfileKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Resolved remote VLM endpoint metadata used by `casierd`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedRemoteProfile {
    /// Profile slug (`"nemochonk-95b"`, or `"legacy-remote"` for old flat `remote_*` fields).
    pub profile_id: String,
    /// Human-readable display label.
    pub label: String,
    /// Base URL (`https://...` or `http://...`).
    pub base_url: String,
    /// Optional model ID included in `/v1/chat/completions`.
    pub model: Option<String>,
    /// Optional env var holding the Bearer API key.
    pub api_key_env: Option<String>,
    /// Optional `0600` file path holding the Bearer API key.
    pub api_key_file: Option<PathBuf>,
    /// Request wall-clock timeout in seconds.
    pub timeout_secs: u64,
}

/// Named VLM profile supporting both managed local `llama-server` and remote `OpenAI` endpoints.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct VlmProfile {
    /// Unique profile slug (e.g. `"local-4b"` or `"nemochonk-95b"`).
    pub id: String,
    /// Human-readable label shown in the UI (defaults to `id` if empty).
    pub label: String,
    /// Backend kind (`local` or `remote`).
    pub kind: VlmProfileKind,
    /// Model identifier (`"Qwen3-VL-4B"` locally, or remote model name like `"nemochonk-nano-95b"`).
    #[serde(alias = "model")]
    pub model_id: String,
    /// Primary GGUF quantization for local profiles (e.g. `"Q5_K_M"` or `"Q4_K_M"`).
    pub quantization: String,
    /// Multimodal projector (`mmproj`) quantization for local profiles (`"Q8_0"` to save VRAM).
    pub mmproj_quantization: String,
    /// Minimum free VRAM (MiB) required before launching a local profile.
    pub required_free_vram_mib: u32,
    /// Context length passed as `-c` for local profiles.
    #[serde(alias = "context_size")]
    pub ctx_size: u32,
    /// Number of layers offloaded to GPU (`-ngl`) for local profiles.
    pub gpu_layers: u32,
    /// Whether flash attention (`-fa`) is enabled for local profiles.
    pub flash_attn: bool,
    /// Key KV cache quantization passed as `-ctk`.
    #[serde(alias = "kv_cache_type")]
    pub cache_type_k: String,
    /// Value KV cache quantization passed as `-ctv`.
    pub cache_type_v: String,
    /// Parallel slot count passed as `-np`.
    pub parallel: u32,
    /// Optional local GGUF model path overriding `casier models pull`.
    #[serde(alias = "model_path")]
    pub model_path_override: Option<PathBuf>,
    /// Optional local `mmproj` GGUF path overriding `casier models pull`.
    #[serde(alias = "mmproj_path")]
    pub mmproj_path_override: Option<PathBuf>,
    /// Reasoning mode passed to `--reasoning` (`"off"`, `"on"`, or `"auto"`).
    pub reasoning_mode: Option<String>,
    /// Optional multimodal token budget passed to `--image-max-tokens`.
    pub image_max_tokens: Option<u32>,
    /// Seconds to wait for local `llama-server` `/health` to report ready.
    pub startup_timeout_secs: u64,
    /// Seconds to wait for a single VLM chat completion request.
    #[serde(alias = "timeout_secs")]
    pub request_timeout_secs: u64,
    /// Base URL for `kind = "remote"` profiles (e.g. `"https://llama.gabrieljcodes.online"`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
    /// Optional environment variable holding the Bearer API key for `kind = "remote"`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub api_key_env: Option<String>,
    /// Optional `0600` file path holding the Bearer API key for `kind = "remote"`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub api_key_file: Option<PathBuf>,
}

impl Default for VlmProfile {
    fn default() -> Self {
        Self {
            id: String::new(),
            label: String::new(),
            kind: VlmProfileKind::Local,
            model_id: "Qwen3-VL-4B".to_owned(),
            quantization: "Q4_K_M".to_owned(),
            mmproj_quantization: "Q8_0".to_owned(),
            required_free_vram_mib: 4200,
            ctx_size: 4096,
            gpu_layers: 99,
            flash_attn: true,
            cache_type_k: "q8_0".to_owned(),
            cache_type_v: "q8_0".to_owned(),
            parallel: 1,
            model_path_override: None,
            mmproj_path_override: None,
            reasoning_mode: default_reasoning_mode(),
            image_max_tokens: default_image_max_tokens(),
            startup_timeout_secs: default_startup_timeout_secs(),
            request_timeout_secs: default_request_timeout_secs(),
            base_url: None,
            api_key_env: None,
            api_key_file: None,
        }
    }
}

impl VlmProfile {
    /// Returns the human-readable label (falling back to `id` or `model_id`).
    #[must_use]
    pub fn display_label(&self, fallback_id: &str) -> String {
        let trimmed = self.label.trim();
        if !trimmed.is_empty() {
            return trimmed.to_owned();
        }
        let id_trimmed = self.id.trim();
        if !id_trimmed.is_empty() {
            return id_trimmed.to_owned();
        }
        fallback_id.to_owned()
    }
}

#[allow(clippy::unnecessary_wraps)]
fn default_reasoning_mode() -> Option<String> {
    Some("off".to_owned())
}

#[allow(clippy::unnecessary_wraps)]
const fn default_image_max_tokens() -> Option<u32> {
    Some(1024)
}

const fn default_startup_timeout_secs() -> u64 {
    90
}

const fn default_request_timeout_secs() -> u64 {
    60
}

/// Default reserved English content-rating tags always injected into VLM prompts outside
/// the top-64 DB tag competition.
#[must_use]
pub fn default_reserved_tags() -> Vec<String> {
    vec_strings(&[
        "nsfw",
        "nude",
        "topless",
        "lingerie",
        "bikini",
        "suggestive",
        "ecchi",
        "hentai",
    ])
}

fn serialize_profiles<S>(
    profiles: &BTreeMap<String, VlmProfile>,
    serializer: S,
) -> Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    let list: Vec<VlmProfile> = profiles
        .iter()
        .map(|(key, prof)| {
            let mut item = prof.clone();
            if item.id.trim().is_empty() {
                item.id.clone_from(key);
            }
            if item.label.trim().is_empty() {
                item.label.clone_from(&item.id);
            }
            item
        })
        .collect();
    list.serialize(serializer)
}

fn deserialize_profiles<'de, D>(
    deserializer: D,
) -> Result<BTreeMap<String, VlmProfile>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum ProfilesInput {
        List(Vec<VlmProfile>),
        Map(BTreeMap<String, VlmProfile>),
    }

    let mut out = BTreeMap::new();
    match ProfilesInput::deserialize(deserializer)? {
        ProfilesInput::List(items) => {
            for mut prof in items {
                let id = prof.id.trim().to_owned();
                if id.is_empty() {
                    return Err(serde::de::Error::custom(
                        "each [[ai_gpu.profiles]] entry must declare a non-empty `id`",
                    ));
                }
                if prof.label.trim().is_empty() {
                    prof.label.clone_from(&id);
                }
                prof.id.clone_from(&id);
                out.insert(id, prof);
            }
        }
        ProfilesInput::Map(map) => {
            for (key, mut prof) in map {
                if prof.id.trim().is_empty() {
                    prof.id.clone_from(&key);
                }
                if prof.label.trim().is_empty() {
                    prof.label.clone_from(&key);
                }
                out.insert(key, prof);
            }
        }
    }
    Ok(out)
}

/// Returns the default VLM profiles tuned for an 8 GiB RTX 4060.
#[must_use]
pub fn default_vlm_profiles() -> BTreeMap<String, VlmProfile> {
    let mut profiles = BTreeMap::new();
    // Light/safe profile: Qwen3-VL-4B (Q5_K_M / Q4_K_M) + Q8_0 mmproj.
    profiles.insert(
        "fast".to_owned(),
        VlmProfile {
            id: "fast".to_owned(),
            label: "Qwen3-VL 4B (Local)".to_owned(),
            kind: VlmProfileKind::Local,
            model_id: "Qwen3-VL-4B".to_owned(),
            quantization: "Q5_K_M".to_owned(),
            mmproj_quantization: "Q8_0".to_owned(),
            required_free_vram_mib: 4200,
            ctx_size: 4096,
            gpu_layers: 99,
            flash_attn: true,
            cache_type_k: "q8_0".to_owned(),
            cache_type_v: "q8_0".to_owned(),
            parallel: 1,
            model_path_override: None,
            mmproj_path_override: None,
            reasoning_mode: default_reasoning_mode(),
            image_max_tokens: default_image_max_tokens(),
            startup_timeout_secs: default_startup_timeout_secs(),
            request_timeout_secs: default_request_timeout_secs(),
            base_url: None,
            api_key_env: None,
            api_key_file: None,
        },
    );
    // Quality profile: Qwen3-VL-8B (or Qwen3.5-9B override) + Q8_0 mmproj.
    profiles.insert(
        "quality".to_owned(),
        VlmProfile {
            id: "quality".to_owned(),
            label: "Qwen3-VL 8B (Local)".to_owned(),
            kind: VlmProfileKind::Local,
            model_id: "Qwen3-VL-8B".to_owned(),
            quantization: "Q4_K_M".to_owned(),
            mmproj_quantization: "Q8_0".to_owned(),
            required_free_vram_mib: 6600,
            ctx_size: 4096,
            gpu_layers: 99,
            flash_attn: true,
            cache_type_k: "q8_0".to_owned(),
            cache_type_v: "q8_0".to_owned(),
            parallel: 1,
            model_path_override: None,
            mmproj_path_override: None,
            reasoning_mode: default_reasoning_mode(),
            image_max_tokens: default_image_max_tokens(),
            startup_timeout_secs: default_startup_timeout_secs(),
            request_timeout_secs: default_request_timeout_secs(),
            base_url: None,
            api_key_env: None,
            api_key_file: None,
        },
    );
    profiles
}

/// Preemptible local GPU VLM scheduler configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct AiGpuConfig {
    /// Master toggle for Tier 2 GPU VLM processing.
    pub enabled: bool,
    /// Key inside `profiles` selected for inference.
    pub active_profile: String,
    /// Path to the `llama-server` executable.
    pub llama_server_bin: PathBuf,
    /// Loopback bind address for the managed `llama-server` subprocess.
    pub bind_addr: String,
    /// Optional external OpenAI-compatible VLM base URL (legacy fallback; prefer `[[ai_gpu.profiles]]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remote_base_url: Option<String>,
    /// Optional model identifier included in legacy remote `/v1/chat/completions` requests.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remote_model: Option<String>,
    /// Optional environment variable name storing the Bearer API key for legacy `remote_base_url`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remote_api_key_env: Option<String>,
    /// Optional file path containing the Bearer API key for legacy `remote_base_url`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remote_api_key_file: Option<PathBuf>,
    /// Optional user-configured archival tagging instructions appended to the VLM system prompt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tagging_instructions: Option<String>,
    /// Reserved canonical English tags ALWAYS injected into VLM prompts outside the top-64 DB
    /// tag competition (e.g. `nsfw`, `nude`, `topless`, `lingerie`, `suggestive`, `ecchi`).
    #[serde(default = "default_reserved_tags")]
    pub reserved_tags: Vec<String>,
    /// Optional global override replacing the active profile's free VRAM floor (MiB).
    pub required_free_vram_mib: Option<u32>,
    /// Emergency free VRAM floor (MiB) triggering immediate preemption.
    pub emergency_floor_vram_mib: u32,
    /// Sustained moving-average GPU utilization ceiling (`1..=100`).
    pub max_gpu_util_avg_pct: u8,
    /// Moving-average window duration in seconds for GPU utilization hysteresis.
    pub gpu_util_window_secs: u64,
    /// Seconds of queue idleness before terminating `llama-server`.
    pub idle_shutdown_secs: u64,
    /// Maximum image edge in pixels before resizing for VLM inference.
    pub max_image_edge_px: u32,
    /// Process substrings whose presence immediately yields the GPU.
    pub blocked_gpu_processes: Vec<String>,
    /// External VRAM growth spike (MiB) above baseline triggering mid-batch preemption.
    pub external_vram_spike_mib: u64,
    /// Hard UTF-8 character budget for untrusted extracted/OCR text in VLM prompts.
    pub max_untrusted_text_chars: usize,
    /// Maximum canonical English tags injected into VLM prompts.
    pub max_canonical_tags: usize,
    /// Maximum few-shot routing corrections injected into VLM prompts.
    pub few_shot_examples: usize,
    /// NVML sampling and scheduler poll interval in milliseconds.
    pub poll_interval_ms: u64,
    /// Backoff seconds before retrying a preempted GPU job.
    pub preemption_backoff_secs: u64,
    /// Grace period in seconds between `SIGTERM` and `SIGKILL` when stopping `llama-server`.
    pub shutdown_grace_secs: u64,
    /// When `true`, video files also pass through `gpu_vlm` (3-frame contact sheet + transcript)
    /// to generate AI `summary`, `tags`, and `content_rating` while preserving deterministic folders.
    #[serde(default = "default_true")]
    pub enrich_videos_with_vlm: bool,
    /// When `true`, audio files with extracted/transcribed text also pass through `gpu_vlm`
    /// to generate AI `summary`, `tags`, and `content_rating` while preserving deterministic folders.
    #[serde(default = "default_true")]
    pub enrich_audio_with_vlm: bool,
    /// Named VLM profiles ready for selection (accepts both `[[ai_gpu.profiles]]` and legacy
    /// `[ai_gpu.profiles.<id>]` TOML forms).
    #[serde(
        serialize_with = "serialize_profiles",
        deserialize_with = "deserialize_profiles"
    )]
    pub profiles: BTreeMap<String, VlmProfile>,
}

impl Default for AiGpuConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            active_profile: "fast".to_owned(),
            llama_server_bin: PathBuf::from("~/.local/bin/llama-server"),
            bind_addr: "127.0.0.1:18432".to_owned(),
            remote_base_url: None,
            remote_model: None,
            remote_api_key_env: None,
            remote_api_key_file: None,
            tagging_instructions: None,
            reserved_tags: default_reserved_tags(),
            required_free_vram_mib: None,
            emergency_floor_vram_mib: 550,
            max_gpu_util_avg_pct: 48,
            gpu_util_window_secs: 8,
            idle_shutdown_secs: 60,
            max_image_edge_px: 1024,
            blocked_gpu_processes: vec_strings(&[
                "blender",
                "resolve",
                "ollama",
                "comfyui",
                "gamescope",
                "wine64-preloader",
            ]),
            external_vram_spike_mib: 1024,
            max_untrusted_text_chars: 2400,
            max_canonical_tags: 64,
            few_shot_examples: 4,
            poll_interval_ms: 2000,
            preemption_backoff_secs: 15,
            shutdown_grace_secs: 5,
            enrich_videos_with_vlm: true,
            enrich_audio_with_vlm: true,
            profiles: default_vlm_profiles(),
        }
    }
}

impl AiGpuConfig {
    /// Returns the active [`VlmProfile`].
    ///
    /// # Errors
    /// Returns [`ProtocolError::Validation`] if `active_profile` is missing from `profiles`.
    pub fn active_vlm_profile(&self) -> Result<&VlmProfile, ProtocolError> {
        self.profiles.get(&self.active_profile).ok_or_else(|| {
            ProtocolError::validation(
                "ai_gpu.active_profile",
                format!("unknown profile `{}`", self.active_profile),
            )
        })
    }

    /// Returns the effective remote endpoint when the active profile has `kind = "remote"`
    /// (or falls back to legacy top-level `ai_gpu.remote_base_url` if set).
    #[must_use]
    pub fn effective_remote_profile(&self) -> Option<ResolvedRemoteProfile> {
        if let Ok(profile) = self.active_vlm_profile()
            && profile.kind == VlmProfileKind::Remote
            && let Some(ref url) = profile.base_url
            && !url.trim().is_empty()
        {
            let model = (!profile.model_id.trim().is_empty()).then(|| profile.model_id.clone());
            return Some(ResolvedRemoteProfile {
                profile_id: self.active_profile.clone(),
                label: profile.display_label(&self.active_profile),
                base_url: url.trim().to_owned(),
                model,
                api_key_env: profile.api_key_env.clone(),
                api_key_file: profile.api_key_file.clone(),
                timeout_secs: profile.request_timeout_secs,
            });
        }
        if let Some(ref url) = self.remote_base_url
            && !url.trim().is_empty()
        {
            let timeout_secs = self
                .active_vlm_profile()
                .map_or(60, |p| p.request_timeout_secs);
            return Some(ResolvedRemoteProfile {
                profile_id: self.active_profile.clone(),
                label: self
                    .remote_model
                    .clone()
                    .unwrap_or_else(|| "remote".to_owned()),
                base_url: url.trim().to_owned(),
                model: self.remote_model.clone(),
                api_key_env: self.remote_api_key_env.clone(),
                api_key_file: self.remote_api_key_file.clone(),
                timeout_secs,
            });
        }
        None
    }

    /// Returns the effective minimum free VRAM (MiB) required before spawning the VLM.
    ///
    /// # Errors
    /// Returns [`ProtocolError::Validation`] if `active_profile` is missing from `profiles`.
    pub fn effective_required_free_vram_mib(&self) -> Result<u32, ProtocolError> {
        if let Some(override_mib) = self.required_free_vram_mib {
            return Ok(override_mib);
        }
        Ok(self.active_vlm_profile()?.required_free_vram_mib)
    }

    fn validate(&self) -> Result<(), ProtocolError> {
        require_non_empty_path("ai_gpu.llama_server_bin", &self.llama_server_bin)?;
        require_non_empty("ai_gpu.bind_addr", &self.bind_addr)?;
        if let Some(ref remote) = self.remote_base_url {
            let trimmed = remote.trim();
            if trimmed.is_empty()
                || !(trimmed.starts_with("https://") || trimmed.starts_with("http://"))
                || trimmed.chars().any(char::is_whitespace)
            {
                return Err(ProtocolError::validation(
                    "ai_gpu.remote_base_url",
                    "must be a valid http:// or https:// URL without whitespace",
                ));
            }
        }
        if self.emergency_floor_vram_mib == 0 {
            return Err(ProtocolError::validation(
                "ai_gpu.emergency_floor_vram_mib",
                "must be greater than 0",
            ));
        }
        if self.max_gpu_util_avg_pct == 0 || self.max_gpu_util_avg_pct > 100 {
            return Err(ProtocolError::validation(
                "ai_gpu.max_gpu_util_avg_pct",
                "must be in 1..=100",
            ));
        }
        if self.gpu_util_window_secs == 0 {
            return Err(ProtocolError::validation(
                "ai_gpu.gpu_util_window_secs",
                "must be greater than 0",
            ));
        }
        if self.max_image_edge_px < 64 {
            return Err(ProtocolError::validation(
                "ai_gpu.max_image_edge_px",
                "must be at least 64 pixels",
            ));
        }
        if let Some(req_mib) = self.required_free_vram_mib
            && req_mib <= self.emergency_floor_vram_mib
        {
            return Err(ProtocolError::validation(
                "ai_gpu.required_free_vram_mib",
                "must exceed emergency_floor_vram_mib",
            ));
        }
        self.validate_scheduler_limits()?;
        if self.profiles.is_empty() {
            return Err(ProtocolError::validation(
                "ai_gpu.profiles",
                "must define at least one VLM profile",
            ));
        }
        for (name, profile) in &self.profiles {
            self.validate_profile(name, profile)?;
        }
        let _active = self.active_vlm_profile()?;
        Ok(())
    }

    fn validate_scheduler_limits(&self) -> Result<(), ProtocolError> {
        if self.external_vram_spike_mib < 64 {
            return Err(ProtocolError::validation(
                "ai_gpu.external_vram_spike_mib",
                "must be at least 64",
            ));
        }
        if self.max_untrusted_text_chars < 256 {
            return Err(ProtocolError::validation(
                "ai_gpu.max_untrusted_text_chars",
                "must be at least 256",
            ));
        }
        if self.max_canonical_tags == 0 {
            return Err(ProtocolError::validation(
                "ai_gpu.max_canonical_tags",
                "must be at least 1",
            ));
        }
        if self.few_shot_examples > 16 {
            return Err(ProtocolError::validation(
                "ai_gpu.few_shot_examples",
                "must be at most 16",
            ));
        }
        if self.poll_interval_ms < 200 {
            return Err(ProtocolError::validation(
                "ai_gpu.poll_interval_ms",
                "must be at least 200",
            ));
        }
        if self.preemption_backoff_secs == 0 {
            return Err(ProtocolError::validation(
                "ai_gpu.preemption_backoff_secs",
                "must be at least 1",
            ));
        }
        if self.shutdown_grace_secs == 0 {
            return Err(ProtocolError::validation(
                "ai_gpu.shutdown_grace_secs",
                "must be at least 1",
            ));
        }
        Ok(())
    }

    fn validate_profile(&self, name: &str, profile: &VlmProfile) -> Result<(), ProtocolError> {
        let prefix = format!("ai_gpu.profiles.{name}");
        validate_slug(&prefix, name)?;
        if profile.request_timeout_secs < 5 {
            return Err(ProtocolError::validation(
                format!("{prefix}.request_timeout_secs"),
                "must be at least 5",
            ));
        }

        match profile.kind {
            VlmProfileKind::Remote => {
                let raw_url = profile.base_url.as_deref().map_or("", str::trim);
                if raw_url.is_empty()
                    || !(raw_url.starts_with("https://") || raw_url.starts_with("http://"))
                    || raw_url.chars().any(char::is_whitespace)
                {
                    return Err(ProtocolError::validation(
                        format!("{prefix}.base_url"),
                        "remote profile must define a valid http:// or https:// base_url without whitespace",
                    ));
                }
                if let Some(path) = &profile.api_key_file {
                    require_non_empty_path(&format!("{prefix}.api_key_file"), path)?;
                }
            }
            VlmProfileKind::Local => {
                require_non_empty(&format!("{prefix}.model_id"), &profile.model_id)?;
                require_non_empty(&format!("{prefix}.quantization"), &profile.quantization)?;
                require_non_empty(
                    &format!("{prefix}.mmproj_quantization"),
                    &profile.mmproj_quantization,
                )?;
                require_non_empty(&format!("{prefix}.cache_type_k"), &profile.cache_type_k)?;
                require_non_empty(&format!("{prefix}.cache_type_v"), &profile.cache_type_v)?;
                if profile.ctx_size < 256 {
                    return Err(ProtocolError::validation(
                        format!("{prefix}.ctx_size"),
                        "must be at least 256",
                    ));
                }
                if profile.parallel == 0 {
                    return Err(ProtocolError::validation(
                        format!("{prefix}.parallel"),
                        "must be at least 1",
                    ));
                }
                if profile.required_free_vram_mib <= self.emergency_floor_vram_mib {
                    return Err(ProtocolError::validation(
                        format!("{prefix}.required_free_vram_mib"),
                        "must exceed ai_gpu.emergency_floor_vram_mib",
                    ));
                }
                if let Some(mode) = &profile.reasoning_mode
                    && !matches!(mode.as_str(), "off" | "on" | "auto")
                {
                    return Err(ProtocolError::validation(
                        format!("{prefix}.reasoning_mode"),
                        "must be one of `off`, `on`, or `auto`",
                    ));
                }
                if let Some(max_tokens) = profile.image_max_tokens
                    && max_tokens < 64
                {
                    return Err(ProtocolError::validation(
                        format!("{prefix}.image_max_tokens"),
                        "must be at least 64",
                    ));
                }
                if profile.startup_timeout_secs < 5 {
                    return Err(ProtocolError::validation(
                        format!("{prefix}.startup_timeout_secs"),
                        "must be at least 5",
                    ));
                }
                if let Some(path) = &profile.model_path_override {
                    require_non_empty_path(&format!("{prefix}.model_path_override"), path)?;
                }
                if let Some(path) = &profile.mmproj_path_override {
                    require_non_empty_path(&format!("{prefix}.mmproj_path_override"), path)?;
                }
            }
        }
        Ok(())
    }
}

/// Direction of the Markdown notes mirror.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NotesMirrorMode {
    /// Export changes strictly from SQLite to `.md` files.
    #[default]
    Unidirectional,
    /// Export from SQLite to `.md` and sync Obsidian edits (title, tags, body, wikilinks) back to SQLite.
    Bidirectional,
}

/// Configuration for derived filesystem mirrors.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct MirrorConfig {
    /// Synchronization strategy for Markdown notes mirror.
    pub notes_mode: NotesMirrorMode,
}

/// Chat-Inbox URL capture, semantic relation, and event reminder configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct InboxConfig {
    /// Per-request timeout in seconds for URL fetching.
    pub url_timeout_secs: u64,
    /// Maximum allowed HTTP response body size in bytes.
    pub max_response_bytes: usize,
    /// Maximum number of validated redirect hops followed per URL fetch.
    pub max_redirects: usize,
    /// Optional `yt-dlp` binary name or path for video metadata extraction.
    pub ytdlp_bin: String,
    /// Timeout in seconds for bounded `yt-dlp` invocations.
    pub ytdlp_timeout_secs: u64,
    /// Minimum cosine similarity in `[0.0, 1.0]` for semantic `item_relations`.
    pub relation_min_score: f32,
    /// Maximum number of semantic relations saved per captured item.
    pub relation_max_count: usize,
    /// Polling interval in seconds for due unreminded calendar events.
    pub reminder_poll_secs: u64,
    /// Master toggle for desktop D-Bus event notifications.
    pub notifications_enabled: bool,
}

impl Default for InboxConfig {
    fn default() -> Self {
        Self {
            url_timeout_secs: 15,
            max_response_bytes: 8 * 1024 * 1024,
            max_redirects: 5,
            ytdlp_bin: "yt-dlp".to_owned(),
            ytdlp_timeout_secs: 25,
            relation_min_score: 0.55,
            relation_max_count: 5,
            reminder_poll_secs: 30,
            notifications_enabled: true,
        }
    }
}

impl InboxConfig {
    fn validate(&self) -> Result<(), ProtocolError> {
        if self.url_timeout_secs == 0 {
            return Err(ProtocolError::validation(
                "inbox.url_timeout_secs",
                "must be at least 1",
            ));
        }
        if self.max_response_bytes < 1024 {
            return Err(ProtocolError::validation(
                "inbox.max_response_bytes",
                "must be at least 1024",
            ));
        }
        if self.max_redirects > 20 {
            return Err(ProtocolError::validation(
                "inbox.max_redirects",
                "must be at most 20",
            ));
        }
        require_non_empty("inbox.ytdlp_bin", &self.ytdlp_bin)?;
        if self.ytdlp_timeout_secs == 0 {
            return Err(ProtocolError::validation(
                "inbox.ytdlp_timeout_secs",
                "must be at least 1",
            ));
        }
        if !self.relation_min_score.is_finite() || !(0.0..=1.0).contains(&self.relation_min_score) {
            return Err(ProtocolError::validation(
                "inbox.relation_min_score",
                "must be finite and in [0.0, 1.0]",
            ));
        }
        if self.relation_max_count > 50 {
            return Err(ProtocolError::validation(
                "inbox.relation_max_count",
                "must be at most 50",
            ));
        }
        if self.reminder_poll_secs == 0 {
            return Err(ProtocolError::validation(
                "inbox.reminder_poll_secs",
                "must be at least 1",
            ));
        }
        Ok(())
    }
}

/// Daemon IPC and optional loopback HTTP configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ServerConfig {
    /// Unix domain socket path for local clients.
    pub uds_path: PathBuf,
    /// Optional loopback HTTP listener for browser companion or local UI.
    pub http_enabled: bool,
    /// Bind address used when `http_enabled` is `true`.
    pub http_bind: String,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            uds_path: PathBuf::from("$XDG_RUNTIME_DIR/casier.sock"),
            http_enabled: false,
            http_bind: "127.0.0.1:7842".to_owned(),
        }
    }
}

impl ServerConfig {
    fn validate(&self) -> Result<(), ProtocolError> {
        require_non_empty_path("server.uds_path", &self.uds_path)?;
        if self.http_enabled {
            require_non_empty("server.http_bind", &self.http_bind)?;
        }
        Ok(())
    }
}

/// Returns the default `config.toml` path respecting `XDG_CONFIG_HOME` and `HOME`.
#[must_use]
pub fn default_config_path() -> PathBuf {
    default_config_path_with_lookup(|var| std::env::var(var).ok())
}

/// Returns the default `config.toml` path using a caller-supplied env lookup.
#[must_use]
pub fn default_config_path_with_lookup(lookup: impl Fn(&str) -> Option<String>) -> PathBuf {
    if let Some(xdg) = lookup("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(xdg).join("casier/config.toml");
    }
    if let Some(home) = lookup("HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(home).join(".config/casier/config.toml");
    }
    PathBuf::from(".config/casier/config.toml")
}

/// Returns the default daemon UDS path respecting `XDG_RUNTIME_DIR` and `HOME`.
#[must_use]
pub fn default_uds_path() -> PathBuf {
    default_uds_path_with_lookup(|var| std::env::var(var).ok())
}

/// Returns the default daemon UDS path using a caller-supplied env lookup.
#[must_use]
pub fn default_uds_path_with_lookup(lookup: impl Fn(&str) -> Option<String>) -> PathBuf {
    if let Some(runtime) = lookup("XDG_RUNTIME_DIR").filter(|v| !v.is_empty()) {
        return PathBuf::from(runtime).join("casier.sock");
    }
    if let Some(home) = lookup("HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(home).join(".cache/casier/casier.sock");
    }
    PathBuf::from("/tmp/casier.sock")
}

/// Expands leading `~` and `$VAR` / `${VAR}` placeholders using process environment variables.
///
/// # Errors
/// Returns [`ProtocolError::MissingEnvVar`] or [`ProtocolError::InvalidPath`]
/// when expansion fails.
pub fn expand_path(path: &Path) -> Result<PathBuf, ProtocolError> {
    expand_path_with_lookup(path, |var| std::env::var(var).ok())
}

/// Expands leading `~` and `$VAR` / `${VAR}` placeholders using a custom env lookup.
///
/// # Errors
/// Returns [`ProtocolError::MissingEnvVar`] or [`ProtocolError::InvalidPath`]
/// when expansion fails.
pub fn expand_path_with_lookup(
    path: &Path,
    lookup: impl Fn(&str) -> Option<String>,
) -> Result<PathBuf, ProtocolError> {
    let raw = path.to_str().ok_or_else(|| ProtocolError::InvalidPath {
        path: path.display().to_string(),
        reason: "path is not valid UTF-8".to_owned(),
    })?;

    if raw.is_empty() {
        return Err(ProtocolError::InvalidPath {
            path: raw.to_owned(),
            reason: "path cannot be empty".to_owned(),
        });
    }

    let after_tilde = if raw == "~" {
        lookup_required_var("HOME", raw, &lookup)?
    } else if let Some(rest) = raw.strip_prefix("~/") {
        let home = lookup_required_var("HOME", raw, &lookup)?;
        format!("{}/{rest}", home.trim_end_matches('/'))
    } else {
        raw.to_owned()
    };

    let expanded = expand_env_vars(&after_tilde, raw, &lookup)?;
    Ok(PathBuf::from(expanded))
}

fn expand_env_vars(
    input: &str,
    original: &str,
    lookup: &impl Fn(&str) -> Option<String>,
) -> Result<String, ProtocolError> {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.char_indices().peekable();

    while let Some((_, ch)) = chars.next() {
        if ch != '$' {
            out.push(ch);
            continue;
        }
        let Some(&(next_idx, next_ch)) = chars.peek() else {
            out.push('$');
            continue;
        };
        if next_ch == '{' {
            chars.next();
            let start = next_idx + 1;
            let mut end = None;
            for (idx, inner) in chars.by_ref() {
                if inner == '}' {
                    end = Some(idx);
                    break;
                }
            }
            let Some(end_idx) = end else {
                return Err(ProtocolError::InvalidPath {
                    path: original.to_owned(),
                    reason: "unclosed `${...}` variable reference".to_owned(),
                });
            };
            let var = &input[start..end_idx];
            if !is_valid_env_name(var) {
                return Err(ProtocolError::InvalidPath {
                    path: original.to_owned(),
                    reason: format!("invalid environment variable name `{var}`"),
                });
            }
            out.push_str(&lookup_required_var(var, original, lookup)?);
        } else if next_ch.is_ascii_alphabetic() || next_ch == '_' {
            let start = next_idx;
            let mut end = next_idx + next_ch.len_utf8();
            chars.next();
            while let Some(&(idx, inner)) = chars.peek() {
                if inner.is_ascii_alphanumeric() || inner == '_' {
                    end = idx + inner.len_utf8();
                    chars.next();
                } else {
                    break;
                }
            }
            let var = &input[start..end];
            out.push_str(&lookup_required_var(var, original, lookup)?);
        } else {
            out.push('$');
        }
    }

    Ok(out)
}

fn lookup_required_var(
    var: &str,
    original: &str,
    lookup: &impl Fn(&str) -> Option<String>,
) -> Result<String, ProtocolError> {
    lookup(var)
        .filter(|val| !val.is_empty())
        .ok_or_else(|| ProtocolError::MissingEnvVar {
            var: var.to_owned(),
            path: original.to_owned(),
        })
}

fn is_valid_env_name(name: &str) -> bool {
    let mut bytes = name.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == b'_')
        && bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

fn validate_slug(field: &str, slug: &str) -> Result<(), ProtocolError> {
    let valid = !slug.is_empty()
        && !slug.starts_with('-')
        && !slug.ends_with('-')
        && slug
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-');
    if !valid {
        return Err(ProtocolError::validation(
            field,
            format!("slug `{slug}` must match [a-z0-9-]+ without leading or trailing `-`"),
        ));
    }
    Ok(())
}

fn validate_glob(field: &str, glob: &str) -> Result<(), ProtocolError> {
    if glob.is_empty() {
        return Err(ProtocolError::validation(field, "glob cannot be empty"));
    }
    if glob.contains('\0') {
        return Err(ProtocolError::validation(
            field,
            "glob cannot contain null bytes",
        ));
    }
    let mut in_bracket = false;
    let mut escaped = false;
    for ch in glob.chars() {
        if escaped {
            escaped = false;
            continue;
        }
        match ch {
            '\\' => escaped = true,
            '[' if !in_bracket => in_bracket = true,
            ']' if in_bracket => in_bracket = false,
            _ => {}
        }
    }
    if escaped {
        return Err(ProtocolError::validation(
            field,
            "glob cannot end with an unescaped backslash",
        ));
    }
    if in_bracket {
        return Err(ProtocolError::validation(
            field,
            "glob contains an unclosed `[` character class",
        ));
    }
    Ok(())
}

fn require_non_empty(field: &str, value: &str) -> Result<(), ProtocolError> {
    if value.trim().is_empty() {
        return Err(ProtocolError::validation(field, "cannot be empty"));
    }
    Ok(())
}

fn require_non_empty_path(field: &str, path: &Path) -> Result<(), ProtocolError> {
    if path.as_os_str().is_empty() {
        return Err(ProtocolError::validation(field, "path cannot be empty"));
    }
    Ok(())
}

fn vec_strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_owned()).collect()
}
