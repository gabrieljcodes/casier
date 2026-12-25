//! Standalone environment diagnostics (`casier doctor`).
//!
//! Runs completely offline and without requiring `casierd` to be running.
//! All side effects are isolated behind [`DoctorEnv`] so tests can cover every
//! `OK`, `WARN`, and `FAIL` path deterministically via [`MockDoctorEnv`].

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{ErrorKind, Read};
use std::os::unix::fs::{FileTypeExt, PermissionsExt};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use casier_protocol::api::{DoctorCheck, DoctorReport, DoctorStatus, ModelStatusEntry};
use casier_protocol::config::{
    CasierConfig, default_uds_path_with_lookup, expand_path_with_lookup,
};
use rusqlite::{Connection, OpenFlags};

use crate::desktop::thunar::{ThunarInspectStatus, inspect_thunar_actions};
use crate::gpu::probe::{GpuProbe, NvmlProbe};
use crate::models::list_model_status;

/// Expected `SQLite` schema version for this `casier` build.
pub const EXPECTED_SCHEMA_VERSION: i64 = 5;

/// Required `tesseract` traineddata languages for EN + PT-BR OCR.
pub const REQUIRED_TESSERACT_LANGS: &[&str] = &["eng", "por"];

/// Core Tier 1 CPU model IDs checked by `doctor`.
pub const CORE_CPU_MODEL_IDS: &[&str] = &["siglip2-base-patch16-256", "multilingual-e5-small"];

/// Required external CLI tools for Tier 1 CPU extraction and OCR.
pub const REQUIRED_CLI_TOOLS: &[&str] =
    &["ffmpeg", "ffprobe", "pdftotext", "pdftoppm", "tesseract"];

/// Optional external CLI tools enhancing Chat-Inbox extraction and audio transcription.
pub const OPTIONAL_CLI_TOOLS: &[&str] = &["yt-dlp", "whisper-cli"];

const SHORT_CMD_TIMEOUT: Duration = Duration::from_secs(5);
const SHORT_CMD_POLL_INTERVAL: Duration = Duration::from_millis(25);
const SHORT_CMD_MAX_BYTES: usize = 64 * 1024;
const SQLITE_BUSY_TIMEOUT: Duration = Duration::from_secs(2);

/// Result of inspecting the `SQLite` database file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SqliteDoctorState {
    /// Database file does not exist yet.
    Missing,
    /// Database opened read-only and responded to `PRAGMA quick_check`.
    Healthy {
        /// Highest applied version in `schema_migrations`.
        schema_version: i64,
        /// Result string returned by `PRAGMA quick_check` (`"ok"` when healthy).
        quick_check: String,
    },
    /// Database is corrupted, unreadable, or missing expected schema metadata.
    Corrupt {
        /// Human-readable diagnostic message.
        detail: String,
    },
}

/// Result of probing `NVML` GPU telemetry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NvmlDoctorState {
    /// `NVML` loaded and returned a device snapshot.
    Available {
        /// Concise telemetry summary (VRAM / utilization).
        summary: String,
    },
    /// `NVML` is unavailable on this host.
    Unavailable {
        /// Reason `NVML` could not be probed.
        reason: String,
    },
}

/// Result of probing the `casierd` Unix domain socket.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UdsDoctorState {
    /// Socket path does not exist (daemon stopped).
    Missing,
    /// Live `casierd` accepted a connection on the socket.
    Live,
    /// Socket file exists, but connection returned `ConnectionRefused`.
    Stale {
        /// Underlying connection error message.
        reason: String,
    },
    /// Path exists, but is not a Unix socket.
    NotASocket,
    /// Unexpected error inspecting or connecting to the socket.
    Error {
        /// Human-readable error message.
        reason: String,
    },
}

/// Abstraction over host environment probes used by [`run_doctor`].
pub trait DoctorEnv {
    /// Reads an environment variable value.
    fn env_var(&self, key: &str) -> Option<String>;
    /// Returns `true` if `path` exists (following symlinks or inspecting metadata).
    fn path_exists(&self, path: &Path) -> bool;
    /// Returns `true` if `path` exists and is a directory.
    fn path_is_dir(&self, path: &Path) -> bool;
    /// Returns `true` if `path` exists and is a readable regular file.
    fn path_is_readable_file(&self, path: &Path) -> bool;
    /// Returns `true` if `path` exists, is a regular file, and has any execute bit set.
    fn path_is_executable(&self, path: &Path) -> bool;
    /// Returns POSIX permission bits (`mode & 0o777`) for `path`, if accessible.
    fn path_mode(&self, path: &Path) -> Option<u32>;
    /// Reads UTF-8 text from `path`.
    fn read_to_string(&self, path: &Path) -> std::io::Result<String>;
    /// Inspects `SQLite` integrity and schema version without mutating the database.
    fn check_sqlite(&self, db_path: &Path) -> SqliteDoctorState;
    /// Returns installation status for managed `ONNX` and `GGUF` artifacts.
    fn probe_models(&self, config: &CasierConfig) -> Vec<ModelStatusEntry>;
    /// Probes runtime `NVML` availability and basic telemetry.
    fn probe_nvml(&self) -> NvmlDoctorState;
    /// Locates an executable binary in `PATH`.
    fn find_in_path(&self, bin: &str) -> Option<PathBuf>;
    /// Lists installed `tesseract` traineddata language codes.
    fn tesseract_langs(&self, bin: &Path) -> Result<Vec<String>, String>;
    /// Inspects `Thunar` `uca.xml` for installed `casier-*` actions.
    fn inspect_thunar(&self, uca_path: &Path) -> ThunarInspectStatus;
    /// Probes the `casierd` Unix domain socket.
    fn probe_uds(&self, socket_path: &Path) -> UdsDoctorState;
}

/// Real host implementation of [`DoctorEnv`].
#[derive(Debug, Default, Clone, Copy)]
pub struct RealDoctorEnv;

impl DoctorEnv for RealDoctorEnv {
    fn env_var(&self, key: &str) -> Option<String> {
        std::env::var(key).ok()
    }

    fn path_exists(&self, path: &Path) -> bool {
        std::fs::symlink_metadata(path).is_ok()
    }

    fn path_is_dir(&self, path: &Path) -> bool {
        std::fs::metadata(path).is_ok_and(|m| m.is_dir())
    }

    fn path_is_readable_file(&self, path: &Path) -> bool {
        File::open(path).is_ok_and(|f| f.metadata().is_ok_and(|m| m.is_file()))
    }

    fn path_is_executable(&self, path: &Path) -> bool {
        std::fs::metadata(path).is_ok_and(|m| m.is_file() && (m.permissions().mode() & 0o111) != 0)
    }

    fn path_mode(&self, path: &Path) -> Option<u32> {
        std::fs::metadata(path)
            .ok()
            .map(|m| m.permissions().mode() & 0o777)
    }

    fn read_to_string(&self, path: &Path) -> std::io::Result<String> {
        std::fs::read_to_string(path)
    }

    fn check_sqlite(&self, db_path: &Path) -> SqliteDoctorState {
        if std::fs::symlink_metadata(db_path).is_err() {
            return SqliteDoctorState::Missing;
        }
        let flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
        let conn = match Connection::open_with_flags(db_path, flags) {
            Ok(conn) => conn,
            Err(err) => {
                return SqliteDoctorState::Corrupt {
                    detail: format!("failed to open database read-only: {err}"),
                };
            }
        };
        if let Err(err) = conn.busy_timeout(SQLITE_BUSY_TIMEOUT) {
            return SqliteDoctorState::Corrupt {
                detail: format!("failed to set busy_timeout: {err}"),
            };
        }
        let quick_check = match run_quick_check(&conn) {
            Ok(val) => val,
            Err(err) => {
                return SqliteDoctorState::Corrupt {
                    detail: format!("PRAGMA quick_check failed: {err}"),
                };
            }
        };
        if !quick_check.eq_ignore_ascii_case("ok") {
            return SqliteDoctorState::Healthy {
                schema_version: 0,
                quick_check,
            };
        }
        let schema_version: i64 = match conn.query_row(
            "SELECT COALESCE(MAX(version), 0) FROM schema_migrations;",
            [],
            |row| row.get(0),
        ) {
            Ok(ver) => ver,
            Err(err) => {
                return SqliteDoctorState::Corrupt {
                    detail: format!("schema_migrations query failed: {err}"),
                };
            }
        };
        SqliteDoctorState::Healthy {
            schema_version,
            quick_check,
        }
    }

    fn probe_models(&self, config: &CasierConfig) -> Vec<ModelStatusEntry> {
        list_model_status(config, false)
    }

    fn probe_nvml(&self) -> NvmlDoctorState {
        let probe = NvmlProbe::load();
        match probe.probe() {
            Ok(Some(snap)) => NvmlDoctorState::Available {
                summary: format!(
                    "VRAM {}/{} MiB free, util {}%",
                    snap.free_vram_mib, snap.total_vram_mib, snap.gpu_util_pct
                ),
            },
            Ok(None) => NvmlDoctorState::Unavailable {
                reason: "libnvidia-ml.so.1 unavailable or no NVIDIA device detected".to_owned(),
            },
            Err(err) => NvmlDoctorState::Unavailable {
                reason: err.to_string(),
            },
        }
    }

    fn find_in_path(&self, bin: &str) -> Option<PathBuf> {
        let paths = std::env::var_os("PATH")?;
        for dir in std::env::split_paths(&paths) {
            let candidate = dir.join(bin);
            if self.path_is_executable(&candidate) {
                return Some(candidate);
            }
        }
        None
    }

    fn tesseract_langs(&self, bin: &Path) -> Result<Vec<String>, String> {
        let output = run_short_sync_command(bin, &["--list-langs"], SHORT_CMD_TIMEOUT)?;
        Ok(parse_tesseract_langs(&output))
    }

    fn inspect_thunar(&self, uca_path: &Path) -> ThunarInspectStatus {
        inspect_thunar_actions(uca_path)
    }

    fn probe_uds(&self, socket_path: &Path) -> UdsDoctorState {
        let meta = match std::fs::symlink_metadata(socket_path) {
            Ok(meta) => meta,
            Err(err) if err.kind() == ErrorKind::NotFound => return UdsDoctorState::Missing,
            Err(err) => {
                return UdsDoctorState::Error {
                    reason: err.to_string(),
                };
            }
        };
        if !meta.file_type().is_socket() {
            return UdsDoctorState::NotASocket;
        }
        match UnixStream::connect(socket_path) {
            Ok(_stream) => UdsDoctorState::Live,
            Err(err) if err.kind() == ErrorKind::ConnectionRefused => UdsDoctorState::Stale {
                reason: err.to_string(),
            },
            Err(err) => UdsDoctorState::Error {
                reason: err.to_string(),
            },
        }
    }
}

/// Deterministic in-memory mock implementation of [`DoctorEnv`] for offline tests.
#[derive(Debug, Clone)]
pub struct MockDoctorEnv {
    /// Simulated environment variables.
    pub env_vars: BTreeMap<String, String>,
    /// Directories present on the mock filesystem (with optional POSIX mode bits).
    pub dirs: BTreeMap<PathBuf, u32>,
    /// Readable regular files mapped to optional UTF-8 contents.
    pub files: BTreeMap<PathBuf, String>,
    /// Executable regular files.
    pub executables: BTreeSet<PathBuf>,
    /// Simulated `SQLite` state.
    pub sqlite: SqliteDoctorState,
    /// Simulated model installation entries.
    pub models: Vec<ModelStatusEntry>,
    /// Simulated `NVML` probe state.
    pub nvml: NvmlDoctorState,
    /// Simulated `PATH` binaries (`name -> full path`).
    pub path_bins: BTreeMap<String, PathBuf>,
    /// Simulated `tesseract --list-langs` output.
    pub tesseract_langs: Result<Vec<String>, String>,
    /// Simulated `Thunar` `uca.xml` inspection result.
    pub thunar: ThunarInspectStatus,
    /// Simulated `casierd` UDS probe state.
    pub uds: UdsDoctorState,
}

impl Default for MockDoctorEnv {
    fn default() -> Self {
        Self {
            env_vars: BTreeMap::new(),
            dirs: BTreeMap::new(),
            files: BTreeMap::new(),
            executables: BTreeSet::new(),
            sqlite: SqliteDoctorState::Missing,
            models: Vec::new(),
            nvml: NvmlDoctorState::Unavailable {
                reason: "mock unavailable".to_owned(),
            },
            path_bins: BTreeMap::new(),
            tesseract_langs: Ok(Vec::new()),
            thunar: ThunarInspectStatus::Missing,
            uds: UdsDoctorState::Missing,
        }
    }
}

impl DoctorEnv for MockDoctorEnv {
    fn env_var(&self, key: &str) -> Option<String> {
        self.env_vars.get(key).cloned()
    }

    fn path_exists(&self, path: &Path) -> bool {
        self.dirs.contains_key(path)
            || self.files.contains_key(path)
            || self.executables.contains(path)
    }

    fn path_is_dir(&self, path: &Path) -> bool {
        self.dirs.contains_key(path)
    }

    fn path_is_readable_file(&self, path: &Path) -> bool {
        self.files.contains_key(path) || self.executables.contains(path)
    }

    fn path_is_executable(&self, path: &Path) -> bool {
        self.executables.contains(path)
    }

    fn path_mode(&self, path: &Path) -> Option<u32> {
        self.dirs.get(path).copied()
    }

    fn read_to_string(&self, path: &Path) -> std::io::Result<String> {
        self.files
            .get(path)
            .cloned()
            .ok_or_else(|| std::io::Error::new(ErrorKind::NotFound, "mock file not found"))
    }

    fn check_sqlite(&self, _db_path: &Path) -> SqliteDoctorState {
        self.sqlite.clone()
    }

    fn probe_models(&self, _config: &CasierConfig) -> Vec<ModelStatusEntry> {
        self.models.clone()
    }

    fn probe_nvml(&self) -> NvmlDoctorState {
        self.nvml.clone()
    }

    fn find_in_path(&self, bin: &str) -> Option<PathBuf> {
        self.path_bins.get(bin).cloned()
    }

    fn tesseract_langs(&self, _bin: &Path) -> Result<Vec<String>, String> {
        self.tesseract_langs.clone()
    }

    fn inspect_thunar(&self, _uca_path: &Path) -> ThunarInspectStatus {
        self.thunar.clone()
    }

    fn probe_uds(&self, _socket_path: &Path) -> UdsDoctorState {
        self.uds.clone()
    }
}

/// Runs all 12 standalone `casier doctor` checks and returns a summarized report.
#[must_use]
pub fn run_doctor(config: &CasierConfig, config_path: &Path, env: &dyn DoctorEnv) -> DoctorReport {
    let checks = vec![
        check_xdg_dirs(config, config_path, env),
        check_config_file(config_path, env),
        check_sqlite_db(config, env),
        check_ort_dylib(env),
        check_models(config, env),
        check_faces(config, env),
        check_nvml(env),
        check_llama_server(config, env),
        check_external_tools(config, env),
        check_dbus_session(env),
        check_thunar_uca(env),
        check_casierd_uds(config, env),
    ];
    DoctorReport::from_checks(checks)
}

fn expand_with_env(path: &Path, env: &dyn DoctorEnv) -> PathBuf {
    expand_path_with_lookup(path, |var| env.env_var(var)).unwrap_or_else(|_| path.to_path_buf())
}

fn check_xdg_dirs(config: &CasierConfig, config_path: &Path, env: &dyn DoctorEnv) -> DoctorCheck {
    let db_path = expand_with_env(&config.paths.db_path, env);
    let mut required: Vec<(&str, PathBuf)> = vec![
        ("library", expand_with_env(&config.paths.library_dir, env)),
        (
            "downloads",
            expand_with_env(&config.paths.downloads_dir, env),
        ),
        (
            "recent_symlinks",
            expand_with_env(&config.paths.recent_symlinks_dir, env),
        ),
        (
            "quarantine",
            expand_with_env(&config.paths.quarantine_dir, env),
        ),
        (
            "notes_mirror",
            expand_with_env(&config.paths.notes_mirror_dir, env),
        ),
        (
            "events_ics",
            expand_with_env(&config.paths.events_ics_dir, env),
        ),
        ("cache", expand_with_env(&config.paths.cache_dir, env)),
        ("models", expand_with_env(&config.paths.models_dir, env)),
    ];
    if let Some(parent) = config_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        required.insert(0, ("config", parent.to_path_buf()));
    }
    if let Some(parent) = db_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        required.push(("db_parent", parent.to_path_buf()));
    }

    let mut non_dirs = Vec::new();
    let mut missing = Vec::new();
    let mut insecure = Vec::new();

    for (label, path) in &required {
        if env.path_is_dir(path) {
            if matches!(*label, "quarantine" | "cache" | "db_parent")
                && let Some(mode) = env.path_mode(path)
                && (mode & 0o002) != 0
            {
                insecure.push(format!("{label} ({mode:04o})"));
            }
        } else if env.path_exists(path) {
            non_dirs.push(format!("{label}={}", path.display()));
        } else {
            missing.push(label.to_string());
        }
    }

    if let Some(runtime_dir) = env.env_var("XDG_RUNTIME_DIR").filter(|v| !v.is_empty()) {
        let rt_path = PathBuf::from(runtime_dir);
        if !env.path_is_dir(&rt_path) {
            missing.push("XDG_RUNTIME_DIR".to_owned());
        } else if let Some(mode) = env.path_mode(&rt_path)
            && (mode & 0o077) != 0
        {
            insecure.push(format!("XDG_RUNTIME_DIR ({mode:04o}, expected 0700)"));
        }
    }

    if !non_dirs.is_empty() {
        return DoctorCheck {
            name: "xdg_dirs".to_owned(),
            status: DoctorStatus::Fail,
            detail: format!(
                "expected directory but found non-directory: {}",
                non_dirs.join(", ")
            ),
            hint: Some(
                "Remove or move the conflicting path(s) and re-run `casier doctor`.".to_owned(),
            ),
        };
    }
    if !missing.is_empty() || !insecure.is_empty() {
        let mut parts = Vec::new();
        if !missing.is_empty() {
            parts.push(format!("missing: {}", missing.join(", ")));
        }
        if !insecure.is_empty() {
            parts.push(format!("overly permissive: {}", insecure.join(", ")));
        }
        return DoctorCheck {
            name: "xdg_dirs".to_owned(),
            status: DoctorStatus::Warn,
            detail: parts.join("; "),
            hint: Some(
                "Create missing directories and ensure XDG_RUNTIME_DIR is chmod 0700.".to_owned(),
            ),
        };
    }

    DoctorCheck {
        name: "xdg_dirs".to_owned(),
        status: DoctorStatus::Ok,
        detail: format!(
            "{} directories present with safe permissions",
            required.len()
        ),
        hint: None,
    }
}

fn check_config_file(config_path: &Path, env: &dyn DoctorEnv) -> DoctorCheck {
    if !env.path_exists(config_path) {
        return DoctorCheck {
            name: "config".to_owned(),
            status: DoctorStatus::Warn,
            detail: format!("{} not found; using defaults", config_path.display()),
            hint: Some(
                "Create config.toml to customize paths, categories, and GPU profiles.".to_owned(),
            ),
        };
    }
    let raw = match env.read_to_string(config_path) {
        Ok(raw) => raw,
        Err(err) => {
            return DoctorCheck {
                name: "config".to_owned(),
                status: DoctorStatus::Fail,
                detail: format!("failed to read {}: {err}", config_path.display()),
                hint: Some("Check file permissions on config.toml.".to_owned()),
            };
        }
    };
    match CasierConfig::from_toml_str(&raw) {
        Ok(_) => DoctorCheck {
            name: "config".to_owned(),
            status: DoctorStatus::Ok,
            detail: format!("valid TOML at {}", config_path.display()),
            hint: None,
        },
        Err(err) => DoctorCheck {
            name: "config".to_owned(),
            status: DoctorStatus::Fail,
            detail: format!("invalid {}: {err}", config_path.display()),
            hint: Some("Fix the syntax or validation error in config.toml.".to_owned()),
        },
    }
}

fn check_sqlite_db(config: &CasierConfig, env: &dyn DoctorEnv) -> DoctorCheck {
    let db_path = expand_with_env(&config.paths.db_path, env);
    match env.check_sqlite(&db_path) {
        SqliteDoctorState::Missing => DoctorCheck {
            name: "sqlite".to_owned(),
            status: DoctorStatus::Warn,
            detail: format!("database not created yet at {}", db_path.display()),
            hint: Some(
                "Start `casierd` once to initialize and migrate the SQLite database.".to_owned(),
            ),
        },
        SqliteDoctorState::Healthy {
            schema_version,
            quick_check,
        } => {
            if !quick_check.eq_ignore_ascii_case("ok") {
                return DoctorCheck {
                    name: "sqlite".to_owned(),
                    status: DoctorStatus::Fail,
                    detail: format!("PRAGMA quick_check failed: {quick_check}"),
                    hint: Some("Restore from backup before restarting `casierd`.".to_owned()),
                };
            }
            if schema_version < EXPECTED_SCHEMA_VERSION {
                return DoctorCheck {
                    name: "sqlite".to_owned(),
                    status: DoctorStatus::Warn,
                    detail: format!(
                        "quick_check ok; schema_version={schema_version} (expected {EXPECTED_SCHEMA_VERSION})"
                    ),
                    hint: Some("Start `casierd` to apply pending migrations.".to_owned()),
                };
            }
            if schema_version > EXPECTED_SCHEMA_VERSION {
                return DoctorCheck {
                    name: "sqlite".to_owned(),
                    status: DoctorStatus::Fail,
                    detail: format!(
                        "schema_version={schema_version} is newer than supported {EXPECTED_SCHEMA_VERSION}"
                    ),
                    hint: Some("Upgrade `casier` to a version supporting this schema.".to_owned()),
                };
            }
            DoctorCheck {
                name: "sqlite".to_owned(),
                status: DoctorStatus::Ok,
                detail: format!("quick_check=ok, schema_version={schema_version}"),
                hint: None,
            }
        }
        SqliteDoctorState::Corrupt { detail } => DoctorCheck {
            name: "sqlite".to_owned(),
            status: DoctorStatus::Fail,
            detail,
            hint: Some(
                "Inspect or restore the SQLite database before running `casierd`.".to_owned(),
            ),
        },
    }
}

fn check_ort_dylib(env: &dyn DoctorEnv) -> DoctorCheck {
    let Some(raw) = env
        .env_var("ORT_DYLIB_PATH")
        .filter(|v| !v.trim().is_empty())
    else {
        return DoctorCheck {
            name: "ort_dylib".to_owned(),
            status: DoctorStatus::Warn,
            detail: "ORT_DYLIB_PATH is unset".to_owned(),
            hint: Some(
                "Set ORT_DYLIB_PATH to CPU libonnxruntime.so (e.g. inside `nix develop`)."
                    .to_owned(),
            ),
        };
    };
    let path = Path::new(&raw);
    if env.path_is_readable_file(path) {
        DoctorCheck {
            name: "ort_dylib".to_owned(),
            status: DoctorStatus::Ok,
            detail: format!("readable: {}", path.display()),
            hint: None,
        }
    } else {
        DoctorCheck {
            name: "ort_dylib".to_owned(),
            status: DoctorStatus::Fail,
            detail: format!(
                "ORT_DYLIB_PATH points to missing/unreadable file: {}",
                path.display()
            ),
            hint: Some(
                "Verify ORT_DYLIB_PATH points to an existing readable libonnxruntime.so."
                    .to_owned(),
            ),
        }
    }
}

fn check_models(config: &CasierConfig, env: &dyn DoctorEnv) -> DoctorCheck {
    let entries = env.probe_models(config);
    if entries.is_empty() {
        return DoctorCheck {
            name: "models".to_owned(),
            status: DoctorStatus::Warn,
            detail: "no managed model entries reported".to_owned(),
            hint: Some("Run `casier models pull` to install CPU ONNX models.".to_owned()),
        };
    }

    let mut missing_core = BTreeSet::new();
    let mut core_total = 0_usize;
    let mut core_installed = 0_usize;
    let mut optional_total = 0_usize;
    let mut optional_installed = 0_usize;

    for entry in &entries {
        if CORE_CPU_MODEL_IDS.contains(&entry.id.as_str()) {
            core_total += 1;
            if entry.installed {
                core_installed += 1;
            } else {
                missing_core.insert(entry.id.clone());
            }
        } else {
            optional_total += 1;
            if entry.installed {
                optional_installed += 1;
            }
        }
    }

    for &core_id in CORE_CPU_MODEL_IDS {
        if !entries.iter().any(|e| e.id == core_id) {
            missing_core.insert(core_id.to_owned());
        }
    }

    if !missing_core.is_empty() {
        let missing_list: Vec<String> = missing_core.into_iter().collect();
        return DoctorCheck {
            name: "models".to_owned(),
            status: DoctorStatus::Warn,
            detail: format!(
                "missing core CPU model(s): {} ({core_installed}/{core_total} core, {optional_installed}/{optional_total} GPU artifacts)",
                missing_list.join(", ")
            ),
            hint: Some(
                "Run `casier models pull siglip2-base-patch16-256 multilingual-e5-small`."
                    .to_owned(),
            ),
        };
    }

    DoctorCheck {
        name: "models".to_owned(),
        status: DoctorStatus::Ok,
        detail: format!(
            "core CPU models installed ({core_installed}/{core_total} core, {optional_installed}/{optional_total} GPU artifacts)"
        ),
        hint: None,
    }
}

fn check_faces(config: &CasierConfig, env: &dyn DoctorEnv) -> DoctorCheck {
    let entries = env.probe_models(config);
    let det_installed = entries
        .iter()
        .any(|e| e.id == "faces-det" && e.installed);
    let rec_id = if config.ai_faces.model_profile == "faces-quality" {
        "faces-quality"
    } else {
        "faces-fast"
    };
    let rec_installed = entries.iter().any(|e| e.id == rec_id && e.installed);

    if !config.ai_faces.enabled {
        let status_note = if det_installed && rec_installed {
            "disabled (opt-in; local CPU ONNX models installed)"
        } else {
            "disabled (opt-in; run `casier models pull --faces` before enabling)"
        };
        return DoctorCheck {
            name: "faces".to_owned(),
            status: DoctorStatus::Ok,
            detail: status_note.to_owned(),
            hint: None,
        };
    }

    if det_installed && rec_installed {
        DoctorCheck {
            name: "faces".to_owned(),
            status: DoctorStatus::Ok,
            detail: format!(
                "enabled (local CPU ONNX SCRFD + {rec_id}, threshold {:.2})",
                config.ai_faces.similarity_threshold
            ),
            hint: None,
        }
    } else {
        DoctorCheck {
            name: "faces".to_owned(),
            status: DoctorStatus::Warn,
            detail: format!(
                "enabled but face ONNX models missing (det={det_installed}, rec={rec_id}:{rec_installed})"
            ),
            hint: Some("Run `casier models pull --faces` to download SCRFD + ArcFace ONNX models.".to_owned()),
        }
    }
}

fn check_nvml(env: &dyn DoctorEnv) -> DoctorCheck {
    match env.probe_nvml() {
        NvmlDoctorState::Available { summary } => DoctorCheck {
            name: "nvml".to_owned(),
            status: DoctorStatus::Ok,
            detail: summary,
            hint: None,
        },
        NvmlDoctorState::Unavailable { reason } => DoctorCheck {
            name: "nvml".to_owned(),
            status: DoctorStatus::Warn,
            detail: format!("unavailable: {reason}"),
            hint: Some("GPU VLM triage will stay disabled on headless/CPU-only hosts.".to_owned()),
        },
    }
}

fn check_llama_server(config: &CasierConfig, env: &dyn DoctorEnv) -> DoctorCheck {
    let bin = expand_with_env(&config.ai_gpu.llama_server_bin, env);
    if env.path_is_executable(&bin) {
        DoctorCheck {
            name: "llama_server".to_owned(),
            status: DoctorStatus::Ok,
            detail: format!("executable: {}", bin.display()),
            hint: None,
        }
    } else if env.path_exists(&bin) {
        DoctorCheck {
            name: "llama_server".to_owned(),
            status: DoctorStatus::Warn,
            detail: format!("exists but not executable: {}", bin.display()),
            hint: Some(format!("Run `chmod +x {}`.", bin.display())),
        }
    } else {
        DoctorCheck {
            name: "llama_server".to_owned(),
            status: DoctorStatus::Warn,
            detail: format!("missing: {}", bin.display()),
            hint: Some(
                "Install `llama-server` or update `ai_gpu.llama_server_bin` in config.toml."
                    .to_owned(),
            ),
        }
    }
}

fn check_external_tools(config: &CasierConfig, env: &dyn DoctorEnv) -> DoctorCheck {
    let mut found = Vec::new();
    let mut missing_required = Vec::new();
    let mut missing_optional = Vec::new();
    let mut warnings = Vec::new();

    for &tool in REQUIRED_CLI_TOOLS {
        if let Some(path) = env.find_in_path(tool) {
            found.push(tool.to_owned());
            if tool == "tesseract" {
                match env.tesseract_langs(&path) {
                    Ok(langs) => {
                        let mut required_langs: BTreeSet<&str> =
                            REQUIRED_TESSERACT_LANGS.iter().copied().collect();
                        for lang in &config.ai_cpu.ocr.languages {
                            required_langs.insert(lang.as_str());
                        }
                        let missing_langs: Vec<&str> = required_langs
                            .into_iter()
                            .filter(|req| !langs.iter().any(|have| have == req))
                            .collect();
                        if !missing_langs.is_empty() {
                            warnings.push(format!(
                                "tesseract missing lang(s): {}",
                                missing_langs.join(", ")
                            ));
                        }
                    }
                    Err(err) => {
                        warnings.push(format!("tesseract --list-langs failed: {err}"));
                    }
                }
            }
        } else {
            missing_required.push(tool.to_owned());
        }
    }

    for &tool in OPTIONAL_CLI_TOOLS {
        if env.find_in_path(tool).is_some() {
            found.push(tool.to_owned());
        } else {
            missing_optional.push(tool.to_owned());
        }
    }

    if !missing_required.is_empty() || !warnings.is_empty() || !missing_optional.is_empty() {
        let mut parts = Vec::new();
        if !missing_required.is_empty() {
            parts.push(format!("missing: {}", missing_required.join(", ")));
        }
        parts.extend(warnings);
        if !missing_optional.is_empty() {
            parts.push(format!("optional missing: {}", missing_optional.join(", ")));
        }
        if !found.is_empty() {
            parts.push(format!("found: {}", found.join(", ")));
        }
        return DoctorCheck {
            name: "external_tools".to_owned(),
            status: DoctorStatus::Warn,
            detail: parts.join("; "),
            hint: Some(
                "Ensure ffmpeg, ffprobe, pdftotext, pdftoppm, tesseract (eng+por), and optional yt-dlp are in PATH."
                    .to_owned(),
            ),
        };
    }

    DoctorCheck {
        name: "external_tools".to_owned(),
        status: DoctorStatus::Ok,
        detail: format!("all tools available: {}", found.join(", ")),
        hint: None,
    }
}

fn check_dbus_session(env: &dyn DoctorEnv) -> DoctorCheck {
    if let Some(addr) = env
        .env_var("DBUS_SESSION_BUS_ADDRESS")
        .filter(|v| !v.trim().is_empty())
    {
        return DoctorCheck {
            name: "dbus".to_owned(),
            status: DoctorStatus::Ok,
            detail: format!("DBUS_SESSION_BUS_ADDRESS set ({addr})"),
            hint: None,
        };
    }
    if let Some(runtime_dir) = env.env_var("XDG_RUNTIME_DIR").filter(|v| !v.is_empty()) {
        let bus = PathBuf::from(runtime_dir).join("bus");
        if env.path_exists(&bus) {
            return DoctorCheck {
                name: "dbus".to_owned(),
                status: DoctorStatus::Ok,
                detail: format!("session bus socket present at {}", bus.display()),
                hint: None,
            };
        }
    }
    DoctorCheck {
        name: "dbus".to_owned(),
        status: DoctorStatus::Warn,
        detail: "no D-Bus session bus detected".to_owned(),
        hint: Some(
            "Desktop reminders and `casier reveal` degrade gracefully without D-Bus.".to_owned(),
        ),
    }
}

fn check_thunar_uca(env: &dyn DoctorEnv) -> DoctorCheck {
    let uca_path = default_thunar_uca_path(env);
    match env.inspect_thunar(&uca_path) {
        ThunarInspectStatus::Installed { count } => DoctorCheck {
            name: "thunar_uca".to_owned(),
            status: DoctorStatus::Ok,
            detail: format!(
                "{count} casier action(s) installed in {}",
                uca_path.display()
            ),
            hint: None,
        },
        ThunarInspectStatus::Missing => DoctorCheck {
            name: "thunar_uca".to_owned(),
            status: DoctorStatus::Warn,
            detail: format!("{} not found", uca_path.display()),
            hint: Some(
                "Run `casier thunar install-actions` to register Thunar actions.".to_owned(),
            ),
        },
        ThunarInspectStatus::NoneInstalled => DoctorCheck {
            name: "thunar_uca".to_owned(),
            status: DoctorStatus::Warn,
            detail: format!("no casier actions installed in {}", uca_path.display()),
            hint: Some(
                "Run `casier thunar install-actions` to register Thunar actions.".to_owned(),
            ),
        },
        ThunarInspectStatus::Partial { count, expected } => DoctorCheck {
            name: "thunar_uca".to_owned(),
            status: DoctorStatus::Warn,
            detail: format!(
                "only {count}/{expected} casier actions installed in {}",
                uca_path.display()
            ),
            hint: Some("Run `casier thunar install-actions` to update Thunar actions.".to_owned()),
        },
        ThunarInspectStatus::Error(err) => DoctorCheck {
            name: "thunar_uca".to_owned(),
            status: DoctorStatus::Warn,
            detail: format!("could not inspect {}: {err}", uca_path.display()),
            hint: Some("Check XML validity and permissions on Thunar uca.xml.".to_owned()),
        },
    }
}

fn check_casierd_uds(config: &CasierConfig, env: &dyn DoctorEnv) -> DoctorCheck {
    let socket_path = expand_path_with_lookup(&config.server.uds_path, |var| env.env_var(var))
        .unwrap_or_else(|_| default_uds_path_with_lookup(|var| env.env_var(var)));

    match env.probe_uds(&socket_path) {
        UdsDoctorState::Live => DoctorCheck {
            name: "casierd_uds".to_owned(),
            status: DoctorStatus::Ok,
            detail: format!("casierd reachable at {}", socket_path.display()),
            hint: None,
        },
        UdsDoctorState::Missing => DoctorCheck {
            name: "casierd_uds".to_owned(),
            status: DoctorStatus::Warn,
            detail: format!(
                "socket absent at {} (daemon stopped)",
                socket_path.display()
            ),
            hint: Some("Start `casierd` (or `systemctl --user start casierd`).".to_owned()),
        },
        UdsDoctorState::Stale { reason } => DoctorCheck {
            name: "casierd_uds".to_owned(),
            status: DoctorStatus::Warn,
            detail: format!("stale socket at {}: {reason}", socket_path.display()),
            hint: Some("Restart `casierd` to clean up the stale socket automatically.".to_owned()),
        },
        UdsDoctorState::NotASocket => DoctorCheck {
            name: "casierd_uds".to_owned(),
            status: DoctorStatus::Warn,
            detail: format!("{} exists but is not a Unix socket", socket_path.display()),
            hint: Some(
                "Inspect and move the non-socket file before starting `casierd`.".to_owned(),
            ),
        },
        UdsDoctorState::Error { reason } => DoctorCheck {
            name: "casierd_uds".to_owned(),
            status: DoctorStatus::Warn,
            detail: format!("probe failed at {}: {reason}", socket_path.display()),
            hint: Some("Check socket permissions and XDG_RUNTIME_DIR.".to_owned()),
        },
    }
}

fn default_thunar_uca_path(env: &dyn DoctorEnv) -> PathBuf {
    if let Some(xdg) = env.env_var("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(xdg).join("Thunar/uca.xml");
    }
    if let Some(home) = env.env_var("HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(home).join(".config/Thunar/uca.xml");
    }
    PathBuf::from(".config/Thunar/uca.xml")
}

fn parse_tesseract_langs(output: &str) -> Vec<String> {
    output
        .lines()
        .skip(1)
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(str::to_owned)
        .collect()
}

fn run_quick_check(conn: &Connection) -> rusqlite::Result<String> {
    let mut stmt = conn.prepare("PRAGMA quick_check;")?;
    let rows = stmt.query_map([], |row| row.get::<_, String>(0))?;
    let mut messages = Vec::new();
    for row in rows {
        messages.push(row?);
    }
    Ok(messages.join("; "))
}

fn run_short_sync_command(bin: &Path, args: &[&str], timeout: Duration) -> Result<String, String> {
    let mut child = Command::new(bin)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|err| format!("spawn failed: {err}"))?;

    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                if !status.success() {
                    return Err(format!("exited with status {status}"));
                }
                let mut stdout = child
                    .stdout
                    .take()
                    .ok_or_else(|| "stdout unavailable".to_owned())?;
                let mut buf = Vec::new();
                let limit = u64::try_from(SHORT_CMD_MAX_BYTES).unwrap_or(u64::MAX);
                stdout
                    .by_ref()
                    .take(limit)
                    .read_to_end(&mut buf)
                    .map_err(|err| format!("stdout read failed: {err}"))?;
                return Ok(String::from_utf8_lossy(&buf).into_owned());
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!("timed out after {timeout:?}"));
                }
                std::thread::sleep(SHORT_CMD_POLL_INTERVAL);
            }
            Err(err) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("wait failed: {err}"));
            }
        }
    }
}
