//! Non-recursive `~/Downloads` watcher with download-stabilization debouncing.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::{Duration, Instant, UNIX_EPOCH};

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

/// Soft cap before stale (deleted) entries are pruned from the emitted signature cache.
const MAX_EMITTED_CACHE: usize = 4096;

/// A top-level regular file in `downloads_dir` whose size and mtime stayed unchanged
/// for the configured `quiet_window`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StabilizedFile {
    /// Path to the stabilized regular file.
    pub path: PathBuf,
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
    last_change_at: Instant,
}

/// Non-recursive watcher and stabilization state machine for `downloads_dir`.
///
/// The OS watch setup (`start_watcher`) is decoupled from the deterministic state
/// machine (`initial_scan`, `handle_notify_event`, `poll_stabilized`) so tests can
/// drive stabilization transitions with synthetic `Instant` clocks and no flaky sleeps.
pub struct DownloadsWatcher {
    downloads_dir: PathBuf,
    canonical_downloads_dir: Option<PathBuf>,
    recent_symlinks_dir: PathBuf,
    canonical_recent_dir: Option<PathBuf>,
    ignore_globs: GlobSet,
    quiet_window: Duration,
    pending: BTreeMap<PathBuf, PendingEntry>,
    emitted: HashMap<PathBuf, FileSignature>,
}

impl DownloadsWatcher {
    /// Creates a new `DownloadsWatcher` and compiles `config.ignore_globs`.
    pub fn new(config: &WatchConfig) -> CoreResult<Self> {
        let ignore_globs = compile_ignore_globs(&config.ignore_globs)?;
        let downloads_dir = config.downloads_dir.clone();
        let canonical_downloads_dir = std::fs::canonicalize(&downloads_dir)
            .ok()
            .filter(|c| c != &downloads_dir);
        let recent_symlinks_dir = config.recent_symlinks_dir.clone();
        let canonical_recent_dir = std::fs::canonicalize(&recent_symlinks_dir)
            .ok()
            .filter(|c| c != &recent_symlinks_dir);

        Ok(Self {
            downloads_dir,
            canonical_downloads_dir,
            recent_symlinks_dir,
            canonical_recent_dir,
            ignore_globs,
            quiet_window: config.quiet_window,
            pending: BTreeMap::new(),
            emitted: HashMap::new(),
        })
    }

    /// Starts a non-recursive `notify::RecommendedWatcher` on `downloads_dir`.
    ///
    /// Events are forwarded to `tx`; the caller must keep the returned watcher alive
    /// for as long as events should be delivered.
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

        watcher
            .watch(&self.downloads_dir, RecursiveMode::NonRecursive)
            .map_err(|err| {
                CoreError::InvalidInput(format!(
                    "failed to watch downloads dir {}: {err}",
                    self.downloads_dir.display()
                ))
            })?;

        tracing::info!(
            downloads_dir = %self.downloads_dir.display(),
            quiet_window_ms = self.quiet_window.as_millis(),
            "started non-recursive downloads watcher"
        );
        Ok(watcher)
    }

    /// Scans top-level entries of `downloads_dir` (never descending into subdirectories)
    /// and enqueues eligible regular files into the stabilization state machine.
    ///
    /// Returns the number of newly observed or refreshed pending entries.
    pub fn initial_scan(&mut self, now: Instant) -> CoreResult<usize> {
        let read_dir = match std::fs::read_dir(&self.downloads_dir) {
            Ok(iter) => iter,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(0),
            Err(err) => return Err(CoreError::Io(err)),
        };

        let mut observed = 0usize;
        for entry_res in read_dir {
            let entry = entry_res?;
            let path = entry.path();
            if self.observe_path(&path, now) {
                observed += 1;
            }
        }
        Ok(observed)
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
            if !self.is_eligible_path(path) {
                drop_paths.push(path.clone());
                continue;
            }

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
                refresh_updates.push((path.clone(), current_sig));
                continue;
            }

            if now.saturating_duration_since(entry.last_change_at) >= self.quiet_window {
                ready.push((path.clone(), current_sig));
            }
        }

        for path in drop_paths {
            self.forget_path(&path);
        }
        for (path, sig) in refresh_updates {
            self.emitted.remove(&path);
            self.pending.insert(
                path,
                PendingEntry {
                    signature: sig,
                    last_change_at: now,
                },
            );
        }

        let mut emitted_now = Vec::with_capacity(ready.len());
        for (path, sig) in ready {
            self.pending.remove(&path);
            self.emitted.insert(path.clone(), sig);
            emitted_now.push(StabilizedFile { path });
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

    /// Returns the configured downloads directory.
    pub fn downloads_dir(&self) -> &Path {
        &self.downloads_dir
    }

    /// Clears tracked state for `path` (for example after the pipeline archives or removes it).
    pub fn forget_path(&mut self, path: &Path) {
        self.pending.remove(path);
        self.emitted.remove(path);
    }

    fn observe_path(&mut self, path: &Path, now: Instant) -> bool {
        if !self.is_eligible_path(path) {
            self.forget_path(path);
            return false;
        }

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
            Some(entry) if entry.signature == sig => false,
            Some(entry) => {
                self.emitted.remove(path);
                entry.signature = sig;
                entry.last_change_at = now;
                true
            }
            None => {
                self.emitted.remove(path);
                self.pending.insert(
                    path.to_path_buf(),
                    PendingEntry {
                        signature: sig,
                        last_change_at: now,
                    },
                );
                true
            }
        }
    }

    fn is_eligible_path(&self, path: &Path) -> bool {
        if self.is_in_recent_dir(path) {
            return false;
        }

        let Some(parent) = path.parent() else {
            return false;
        };
        let is_top_level = parent == self.downloads_dir
            || self
                .canonical_downloads_dir
                .as_deref()
                .is_some_and(|canon| parent == canon);
        if !is_top_level {
            return false;
        }

        let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
            return false;
        };
        if file_name.is_empty() || self.ignore_globs.is_match(file_name) {
            return false;
        }
        if has_temp_extension(path) {
            return false;
        }

        true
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
