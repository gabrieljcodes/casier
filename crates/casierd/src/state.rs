use std::fs::{self, DirBuilder, OpenOptions};
use std::io::{ErrorKind, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use casier_core::db::Database;
use casier_core::fs::guard::SelfWriteGuard;
use casier_protocol::api::SseEvent;
use casier_protocol::config::CasierConfig;
use tokio::sync::{broadcast, watch};

use crate::error::DaemonError;

/// Default capacity of the daemon's live SSE broadcast channel.
pub const DEFAULT_EVENT_CHANNEL_CAPACITY: usize = 256;

/// Shared runtime state passed to Axum route handlers and background workers.
#[derive(Clone)]
pub struct AppState {
    /// Validated configuration with expanded filesystem paths.
    pub config: Arc<CasierConfig>,
    /// SQLite handle guarded by a synchronous `Mutex`; always accessed inside `spawn_blocking`.
    pub db: Arc<Mutex<Database>>,
    /// Shared guard suppressing watcher feedback loops on daemon-initiated FS writes.
    pub guard: Arc<SelfWriteGuard>,
    /// Broadcast channel feeding `GET /v1/events` SSE clients.
    pub events_tx: broadcast::Sender<SseEvent>,
    /// Monotonic daemon startup instant for uptime reporting.
    pub started_at: Instant,
    /// Whether filesystem watchers are currently active.
    pub watcher_active: Arc<AtomicBool>,
    /// Optional Bearer token required exclusively on the loopback HTTP listener.
    pub http_bearer_token: Option<Arc<String>>,
    /// Shutdown signal observed by long-lived SSE streams so graceful shutdown never hangs.
    pub shutdown_rx: watch::Receiver<bool>,
}

impl AppState {
    /// Constructs a new `AppState` with a fresh SSE broadcast channel.
    pub fn new(
        config: Arc<CasierConfig>,
        db: Arc<Mutex<Database>>,
        guard: Arc<SelfWriteGuard>,
        http_bearer_token: Option<String>,
    ) -> Self {
        let (events_tx, _) = broadcast::channel(DEFAULT_EVENT_CHANNEL_CAPACITY);
        let (_shutdown_tx, shutdown_rx) = watch::channel(false);
        Self {
            config,
            db,
            guard,
            events_tx,
            started_at: Instant::now(),
            watcher_active: Arc::new(AtomicBool::new(false)),
            http_bearer_token: http_bearer_token.map(Arc::new),
            shutdown_rx,
        }
    }

    /// Attaches an external shutdown receiver for long-lived SSE streams.
    #[must_use]
    pub fn with_shutdown(mut self, shutdown_rx: watch::Receiver<bool>) -> Self {
        self.shutdown_rx = shutdown_rx;
        self
    }

    /// Returns daemon uptime in whole seconds.
    pub fn uptime_secs(&self) -> u64 {
        self.started_at.elapsed().as_secs()
    }

    /// Records whether filesystem watchers are running.
    pub fn set_watcher_active(&self, active: bool) {
        self.watcher_active.store(active, Ordering::Release);
    }

    /// Returns whether filesystem watchers are currently marked active.
    pub fn is_watcher_active(&self) -> bool {
        self.watcher_active.load(Ordering::Acquire)
    }

    /// Publishes an event to all connected SSE subscribers, ignoring closed/no-subscriber cases.
    pub fn publish_event(&self, event: SseEvent) {
        let _ = self.events_tx.send(event);
    }
}

/// Returns the default `0600` bearer token file path for the optional loopback HTTP server.
pub fn default_api_token_path() -> PathBuf {
    if let Some(xdg) = std::env::var_os("XDG_DATA_HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(xdg).join("casier/api.token");
    }
    if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(home).join(".local/share/casier/api.token");
    }
    PathBuf::from(".local/share/casier/api.token")
}

/// Loads an existing HTTP bearer token from `path` or atomically generates a fresh
/// 256-bit CSPRNG hex token with mode `0600`.
pub fn load_or_create_api_token(path: &Path) -> Result<String, DaemonError> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        match fs::symlink_metadata(parent) {
            Ok(meta) => {
                if !meta.is_dir() {
                    return Err(DaemonError::HttpAuthRequired(format!(
                        "token parent `{}` is not a directory",
                        parent.display()
                    )));
                }
            }
            Err(err) if err.kind() == ErrorKind::NotFound => {
                DirBuilder::new()
                    .recursive(true)
                    .mode(0o700)
                    .create(parent)?;
            }
            Err(err) => return Err(DaemonError::Io(err)),
        }
    }

    match read_existing_token(path) {
        Ok(Some(token)) => return Ok(token),
        Ok(None) => {}
        Err(err) => return Err(err),
    }

    let token = generate_hex_token()?;
    match OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)
    {
        Ok(mut file) => {
            file.write_all(token.as_bytes())?;
            file.write_all(b"\n")?;
            file.sync_all()?;
            Ok(token)
        }
        Err(err) if err.kind() == ErrorKind::AlreadyExists => {
            // Another instance raced to create the token file; read and validate it.
            read_existing_token(path)?.ok_or_else(|| {
                DaemonError::HttpAuthRequired(format!(
                    "token file `{}` disappeared after creation race",
                    path.display()
                ))
            })
        }
        Err(err) => Err(DaemonError::Io(err)),
    }
}

fn read_existing_token(path: &Path) -> Result<Option<String>, DaemonError> {
    let meta = match fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(DaemonError::Io(err)),
    };
    if !meta.file_type().is_file() {
        return Err(DaemonError::HttpAuthRequired(format!(
            "token path `{}` must be a regular file",
            path.display()
        )));
    }
    let mode = meta.permissions().mode() & 0o777;
    if mode != 0o600 {
        tracing::warn!(
            path = %path.display(),
            mode = format_args!("{mode:04o}"),
            "tightening api.token permissions to 0600"
        );
        fs::set_permissions(path, fs::Permissions::from_mode(0o600))?;
    }
    let raw = fs::read_to_string(path)?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(DaemonError::HttpAuthRequired(format!(
            "token file `{}` is empty",
            path.display()
        )));
    }
    Ok(Some(trimmed.to_owned()))
}

fn generate_hex_token() -> Result<String, DaemonError> {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut bytes = [0u8; 32];
    getrandom::fill(&mut bytes).map_err(|err| {
        DaemonError::HttpAuthRequired(format!("failed to generate CSPRNG token: {err}"))
    })?;
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push(char::from(HEX[usize::from(byte >> 4)]));
        out.push(char::from(HEX[usize::from(byte & 0x0f)]));
    }
    Ok(out)
}

/// Constant-time byte slice equality check for bearer token verification.
pub(crate) fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = u8::from(a.len() != b.len());
    let max_len = a.len().max(b.len());
    for i in 0..max_len {
        let ab = a.get(i).copied().unwrap_or(0);
        let bb = b.get(i).copied().unwrap_or(0);
        diff |= ab ^ bb;
    }
    diff == 0
}

/// Returns current Unix timestamp in seconds (clamped to `0` if before epoch).
pub fn now_unix_secs() -> i64 {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    i64::try_from(secs).unwrap_or(i64::MAX)
}
