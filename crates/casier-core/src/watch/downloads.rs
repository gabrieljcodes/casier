//! Multi-directory watcher with download-stabilization debouncing and safety guards.

use std::collections::{BTreeMap, HashMap};
use std::path::{Component, Path, PathBuf};
use std::sync::mpsc;
use std::time::{Duration, Instant, UNIX_EPOCH};

use casier_protocol::config::{WatchDirConfig, WatchMode};
use globset::{Glob, GlobSet, GlobSetBuilder};
use notify::event::{AccessKind, AccessMode, ModifyKind, RenameMode};
use notify::{Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};

use crate::error::{CoreError, CoreResult};
use crate::watch::WatchConfig;

/// Lowercase temporary download extensions always ignored regardless of `ignore_globs`.
const TEMP_EXTENSIONS: &[&str] = &[
    "part",
    "crdownload",
    "tmp",
    "partial",
    "download",
    "opdownload",
];

/// Directory names never entered or indexed during recursive watches.
const PROTECTED_DIRS: &[&str] = &[
    ".git",
    ".hg",
    ".svn",
    ".ssh",
    ".gnupg",
    "node_modules",
    "target",
    ".venv",
    "venv",
    "__pycache__",
    "dist",
    "build",
    ".next",
    ".cache",
];

/// Secret file extensions always ignored regardless of `ignore_globs`.
const SECRET_EXTENSIONS: &[&str] = &["pem", "key", "pfx", "p12"];

/// Allowed non-secret `.env` template filenames.
const ALLOWED_ENV_TEMPLATES: &[&str] = &[".env.example", ".env.sample", ".env.template"];

/// Soft cap before stale (deleted) entries are pruned from the emitted signature cache.
const MAX_EMITTED_CACHE: usize = 4096;

/// A regular file inside a watched directory whose size and mtime stayed unchanged
/// for the configured `quiet_window`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StabilizedFile {
    /// Path to the stabilized regular file.
    pub path: PathBuf,
    /// Watch policy (`Organize` or `IndexOnly`) inherited from the matching watch root.
    pub mode: WatchMode,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FileSignature {
    size_bytes: u64,
    mtime_secs: i64,
    mtime_nanos: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PendingEntry {
    signature: FileSignature,
    mode: WatchMode,
    last_change_at: Instant,
}

struct CompiledWatchRoot {
    path: PathBuf,
    canonical_path: Option<PathBuf>,
    mode: WatchMode,
    recursive: bool,
    ignore_globs: GlobSet,
}

impl CompiledWatchRoot {
    fn matches_path(&self, path: &Path) -> bool {
        let relative = path
            .strip_prefix(&self.path)
            .ok()
            .or_else(|| {
                self.canonical_path
                    .as_deref()
                    .and_then(|canon| path.strip_prefix(canon).ok())
            });
        let Some(rel) = relative else {
            return false;
        };
        if rel.as_os_str().is_empty() {
            return false;
        }
        if !self.recursive {
            return rel.components().count() == 1;
        }
        // Reject files nested inside protected directory names.
        let mut components = rel.components().peekable();
        while let Some(comp) = components.next() {
            if components.peek().is_some()
                && let Component::Normal(name) = comp
                && let Some(name_str) = name.to_str()
                && is_protected_dir_name(name_str)
            {
                return false;
            }
        }
        true
    }
}

/// Multi-directory watcher and stabilization state machine.
///
/// The OS watch setup (`start_watcher`) is decoupled from the deterministic state
/// machine (`initial_scan`, `handle_notify_event`, `poll_stabilized`) so tests can
/// drive stabilization transitions with synthetic `Instant` clocks and no flaky sleeps.
pub struct DownloadsWatcher {
    downloads_dir: PathBuf,
    roots: Vec<CompiledWatchRoot>,
    recent_symlinks_dir: PathBuf,
    canonical_recent_dir: Option<PathBuf>,
    quiet_window: Duration,
    pending: BTreeMap<PathBuf, PendingEntry>,
    emitted: HashMap<PathBuf, FileSignature>,
}

impl DownloadsWatcher {
    /// Creates a new `DownloadsWatcher` and compiles global + per-directory `ignore_globs`.
    pub fn new(config: &WatchConfig) -> CoreResult<Self> {
        let effective_dirs: Vec<WatchDirConfig> = if config.watch_dirs.is_empty() {
            vec![WatchDirConfig {
                path: config.downloads_dir.clone(),
                mode: WatchMode::Organize,
                recursive: false,
                ignore_globs: Vec::new(),
            }]
        } else {
            config.watch_dirs.clone()
        };

        let mut roots = Vec::with_capacity(effective_dirs.len());
        for entry in effective_dirs {
            let mut merged_globs = config.ignore_globs.clone();
            merged_globs.extend(entry.ignore_globs);
            let ignore_globs = compile_ignore_globs(&merged_globs)?;
            let canonical_path = std::fs::canonicalize(&entry.path)
                .ok()
                .filter(|c| c != &entry.path);
            roots.push(CompiledWatchRoot {
                path: entry.path,
                canonical_path,
                mode: entry.mode,
                recursive: entry.recursive,
                ignore_globs,
            });
        }

        let recent_symlinks_dir = config.recent_symlinks_dir.clone();
        let canonical_recent_dir = std::fs::canonicalize(&recent_symlinks_dir)
            .ok()
            .filter(|c| c != &recent_symlinks_dir);

        Ok(Self {
            downloads_dir: config.downloads_dir.clone(),
            roots,
            recent_symlinks_dir,
            canonical_recent_dir,
            quiet_window: config.quiet_window,
            pending: BTreeMap::new(),
            emitted: HashMap::new(),
        })
    }

    /// Starts a `notify::RecommendedWatcher` covering all existing configured watch directories.
    ///
    /// Missing extra directories are logged and skipped rather than aborting startup.
    pub fn start_watcher(
        &self,
        tx: mpsc::Sender<notify::Result<Event>>,
    ) -> CoreResult<RecommendedWatcher> {
        let mut watcher = notify::recommended_watcher(move |res| {
            let _ = tx.send(res);
        })
        .map_err(|err| {
            CoreError::InvalidInput(format!("failed to create downloads watcher: {err}"))
        })?;

        let mut watched_count = 0usize;
        for root in &self.roots {
            if !root.path.exists() {
                tracing::warn!(
                    path = %root.path.display(),
                    mode = ?root.mode,
                    "skipping non-existent watch directory"
                );
                continue;
            }
            let rec_mode = if root.recursive {
                RecursiveMode::Recursive
            } else {
                RecursiveMode::NonRecursive
            };
            watcher.watch(&root.path, rec_mode).map_err(|err| {
                CoreError::InvalidInput(format!(
                    "failed to watch directory {}: {err}",
                    root.path.display()
                ))
            })?;
            watched_count += 1;
            tracing::info!(
                path = %root.path.display(),
                mode = ?root.mode,
                recursive = root.recursive,
                quiet_window_ms = self.quiet_window.as_millis(),
                "started directory watcher"
            );
        }

        if watched_count == 0 {
            return Err(CoreError::InvalidInput(
                "no configured watch directory exists".to_owned(),
            ));
        }

        Ok(watcher)
    }

    /// Scans all configured watch directories (never following symlinks and pruning
    /// protected directories when `recursive` is enabled) and enqueues eligible regular files.
    pub fn initial_scan(&mut self, now: Instant) -> CoreResult<usize> {
        let scan_specs: Vec<(PathBuf, bool)> = self
            .roots
            .iter()
            .map(|r| (r.path.clone(), r.recursive))
            .collect();

        let mut observed = 0usize;
        for (root_path, recursive) in scan_specs {
            self.scan_dir(&root_path, recursive, now, &mut observed)?;
        }
        Ok(observed)
    }

    fn scan_dir(
        &mut self,
        dir: &Path,
        recursive: bool,
        now: Instant,
        observed: &mut usize,
    ) -> CoreResult<()> {
        let read_dir = match std::fs::read_dir(dir) {
            Ok(iter) => iter,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(err) => return Err(CoreError::Io(err)),
        };

        for entry_res in read_dir {
            let entry = entry_res?;
            let path = entry.path();
            let Ok(meta) = std::fs::symlink_metadata(&path) else {
                continue;
            };
            let ft = meta.file_type();
            if ft.is_symlink() {
                continue;
            }
            if ft.is_dir() {
                if recursive
                    && path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|name| !is_protected_dir_name(name))
                {
                    self.scan_dir(&path, true, now, observed)?;
                }
                continue;
            }
            if ft.is_file() && self.observe_path(&path, now) {
                *observed += 1;
            }
        }
        Ok(())
    }

    /// Processes a single `notify::Event` against the stabilization state machine.
    pub fn handle_notify_event(&mut self, event: &Event, now: Instant) {
        match event.kind {
            EventKind::Remove(_) | EventKind::Modify(ModifyKind::Name(RenameMode::From)) => {
                for path in &event.paths {
                    self.forget_path(path);
                }
            }
            EventKind::Modify(ModifyKind::Name(RenameMode::Both)) => {
                if let Some(old_path) = event.paths.first() {
                    self.forget_path(old_path);
                }
                if let Some(new_path) = event.paths.get(1) {
                    self.observe_path(new_path, now);
                }
            }
            EventKind::Access(AccessKind::Close(AccessMode::Write))
            | EventKind::Create(_)
            | EventKind::Modify(_)
            | EventKind::Any
            | EventKind::Other => {
                for path in &event.paths {
                    self.observe_path(path, now);
                }
            }
            EventKind::Access(_) => {}
        }
    }

    /// Checks all pending entries as of `now` and returns files whose `(size, mtime)`
    /// remained unchanged for at least `quiet_window` and that still exist as regular files.
    pub fn poll_stabilized(&mut self, now: Instant) -> Vec<StabilizedFile> {
        let mut ready = Vec::new();
        let mut drop_paths = Vec::new();
        let mut refresh_updates = Vec::new();

        for (path, entry) in &self.pending {
            let Some(mode) = self.eligible_mode_for_path(path) else {
                drop_paths.push(path.clone());
                continue;
            };

            let Ok(meta) = std::fs::symlink_metadata(path) else {
                drop_paths.push(path.clone());
                continue;
            };
            if !meta.file_type().is_file() {
                drop_paths.push(path.clone());
                continue;
            }

            let current_sig = signature_from_metadata(&meta);
            if current_sig != entry.signature {
                refresh_updates.push((path.clone(), current_sig, mode));
                continue;
            }

            if now.saturating_duration_since(entry.last_change_at) >= self.quiet_window {
                ready.push((path.clone(), current_sig, mode));
            }
        }

        for path in drop_paths {
            self.forget_path(&path);
        }
        for (path, sig, mode) in refresh_updates {
            self.emitted.remove(&path);
            self.pending.insert(
                path,
                PendingEntry {
                    signature: sig,
                    mode,
                    last_change_at: now,
                },
            );
        }

        let mut emitted_now = Vec::with_capacity(ready.len());
        for (path, sig, mode) in ready {
            self.pending.remove(&path);
            self.emitted.insert(path.clone(), sig);
            emitted_now.push(StabilizedFile { path, mode });
        }

        if self.emitted.len() > MAX_EMITTED_CACHE {
            self.emitted.retain(|path, _| path.exists());
        }

        emitted_now
    }

    /// Returns the number of files currently waiting in the stabilization queue.
    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }

    /// Returns the earliest deadline at which a pending file may stabilize.
    pub fn next_deadline(&self) -> Option<Instant> {
        self.pending
            .values()
            .filter_map(|entry| entry.last_change_at.checked_add(self.quiet_window))
            .min()
    }

    /// Returns the configured primary downloads directory.
    pub fn downloads_dir(&self) -> &Path {
        &self.downloads_dir
    }

    /// Clears tracked state for `path` (for example after the pipeline archives or removes it).
    pub fn forget_path(&mut self, path: &Path) {
        self.pending.remove(path);
        self.emitted.remove(path);
    }

    fn observe_path(&mut self, path: &Path, now: Instant) -> bool {
        let Some(mode) = self.eligible_mode_for_path(path) else {
            self.forget_path(path);
            return false;
        };

        let Ok(meta) = std::fs::symlink_metadata(path) else {
            self.forget_path(path);
            return false;
        };
        if !meta.file_type().is_file() {
            self.forget_path(path);
            return false;
        }

        let sig = signature_from_metadata(&meta);
        if self.emitted.get(path) == Some(&sig) {
            return false;
        }

        match self.pending.get_mut(path) {
            Some(entry) if entry.signature == sig && entry.mode == mode => false,
            Some(entry) => {
                self.emitted.remove(path);
                entry.signature = sig;
                entry.mode = mode;
                entry.last_change_at = now;
                true
            }
            None => {
                self.emitted.remove(path);
                self.pending.insert(
                    path.to_path_buf(),
                    PendingEntry {
                        signature: sig,
                        mode,
                        last_change_at: now,
                    },
                );
                true
            }
        }
    }

    fn eligible_mode_for_path(&self, path: &Path) -> Option<WatchMode> {
        if self.is_in_recent_dir(path) {
            return None;
        }

        let file_name = path.file_name().and_then(|n| n.to_str())?;
        if file_name.is_empty() || is_secret_filename(file_name) || has_temp_extension(path) {
            return None;
        }

        for root in &self.roots {
            if root.matches_path(path) {
                if root.ignore_globs.is_match(file_name) {
                    return None;
                }
                return Some(root.mode);
            }
        }
        None
    }

    fn is_in_recent_dir(&self, path: &Path) -> bool {
        if path.starts_with(&self.recent_symlinks_dir) {
            return true;
        }
        self.canonical_recent_dir
            .as_deref()
            .is_some_and(|canon| path.starts_with(canon))
    }
}

fn compile_ignore_globs(patterns: &[String]) -> CoreResult<GlobSet> {
    let mut builder = GlobSetBuilder::new();
    for pattern in patterns {
        let glob = Glob::new(pattern).map_err(|err| {
            CoreError::InvalidInput(format!("invalid ignore glob '{pattern}': {err}"))
        })?;
        builder.add(glob);
    }
    builder
        .build()
        .map_err(|err| CoreError::InvalidInput(format!("failed to compile ignore globs: {err}")))
}

fn is_protected_dir_name(name: &str) -> bool {
    PROTECTED_DIRS.contains(&name)
}

fn is_secret_filename(file_name: &str) -> bool {
    let lower = file_name.to_ascii_lowercase();
    if (lower == ".env" || lower.starts_with(".env."))
        && !ALLOWED_ENV_TEMPLATES.contains(&lower.as_str())
    {
        return true;
    }
    Path::new(&lower)
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| SECRET_EXTENSIONS.contains(&ext))
}

fn has_temp_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| {
            let lower = ext.to_ascii_lowercase();
            TEMP_EXTENSIONS.contains(&lower.as_str())
        })
}

fn signature_from_metadata(meta: &std::fs::Metadata) -> FileSignature {
    let (mtime_secs, mtime_nanos) = match meta.modified() {
        Ok(ts) => match ts.duration_since(UNIX_EPOCH) {
            Ok(dur) => (
                i64::try_from(dur.as_secs()).unwrap_or(i64::MAX),
                dur.subsec_nanos(),
            ),
            Err(err) => {
                let dur = err.duration();
                let secs = i64::try_from(dur.as_secs()).unwrap_or(i64::MAX);
                if dur.subsec_nanos() == 0 {
                    (-secs, 0)
                } else {
                    (-secs - 1, 1_000_000_000 - dur.subsec_nanos())
                }
            }
        },
        Err(_) => (0, 0),
    };

    FileSignature {
        size_bytes: meta.len(),
        mtime_secs,
        mtime_nanos,
    }
}
