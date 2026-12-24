//! Recursive library reconciler with strict self-write suppression.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use casier_protocol::domain::{FileEntry, ItemStatus};
use notify::event::{AccessKind, AccessMode, ModifyKind, RenameMode};
use notify::{Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use uuid::Uuid;

use crate::db::Database;
use crate::db::fts::sync_item_fts;
use crate::db::repos::{files, items};
use crate::error::{CoreError, CoreResult};
use crate::fs::guard::SelfWriteGuard;
use crate::fs::inspect::{file_dev_inode, hash_file_blake3};
use crate::fs::symlinks;
use crate::watch::WatchConfig;

const SCAN_PAGE_SIZE: usize = 200;

/// Normalized filesystem event accepted by [`LibraryReconciler::handle_event`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReconcileEvent {
    /// A file appeared or finished writing at this path.
    Arrived(PathBuf),
    /// A file was removed or renamed away from this path.
    Removed(PathBuf),
    /// An atomic rename pair within the library tree.
    Renamed {
        /// Original path before the rename.
        from: PathBuf,
        /// Destination path after the rename.
        to: PathBuf,
    },
}

impl ReconcileEvent {
    /// Converts a raw `notify::Event` into zero or more normalized reconcile events.
    #[must_use]
    pub fn from_notify(event: &Event) -> Vec<Self> {
        match event.kind {
            EventKind::Create(_)
            | EventKind::Modify(ModifyKind::Name(RenameMode::To))
            | EventKind::Access(AccessKind::Close(AccessMode::Write)) => {
                event.paths.iter().cloned().map(Self::Arrived).collect()
            }
            EventKind::Remove(_) | EventKind::Modify(ModifyKind::Name(RenameMode::From)) => {
                event.paths.iter().cloned().map(Self::Removed).collect()
            }
            EventKind::Modify(ModifyKind::Name(RenameMode::Both)) => {
                if let (Some(from), Some(to)) = (event.paths.first(), event.paths.get(1)) {
                    vec![Self::Renamed {
                        from: from.clone(),
                        to: to.clone(),
                    }]
                } else {
                    event.paths.iter().cloned().map(Self::Arrived).collect()
                }
            }
            EventKind::Modify(ModifyKind::Name(RenameMode::Any)) => event
                .paths
                .iter()
                .map(|path| {
                    if std::fs::symlink_metadata(path).is_ok() {
                        Self::Arrived(path.clone())
                    } else {
                        Self::Removed(path.clone())
                    }
                })
                .collect(),
            EventKind::Access(_) | EventKind::Modify(_) | EventKind::Any | EventKind::Other => {
                Vec::new()
            }
        }
    }
}

/// Outcome emitted by [`LibraryReconciler`] when handling events, flushes, or full scans.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReconcileOutcome {
    /// Event ignored (self-write, outside library, non-regular file, unchanged, or untracked).
    Ignored {
        /// Path associated with the ignored event.
        path: PathBuf,
        /// Short machine-readable reason why no database mutation occurred.
        reason: &'static str,
    },
    /// Tracked item relocated to a new path without altering AI metadata or status.
    Relocated {
        /// UUID of the reconciled item.
        item_id: Uuid,
        /// Previous `current_path`.
        old_path: PathBuf,
        /// Updated `current_path`.
        new_path: PathBuf,
        /// Strategy that matched the file (`"dev_inode"` or `"blake3"`).
        matched_by: &'static str,
        /// Whether `recent_symlink_path` was atomically retargeted.
        symlink_retargeted: bool,
    },
    /// External removal queued until `removal_grace` elapses.
    RemovalQueued {
        /// Removed path pending grace expiration.
        path: PathBuf,
    },
    /// Tracked item marked [`ItemStatus::Missing`] after the grace window expired.
    MarkedMissing {
        /// UUID of the missing item.
        item_id: Uuid,
        /// Missing `current_path`.
        missing_path: PathBuf,
    },
}

/// Recursive watcher and reconciler for `library_dir`.
///
/// Tracks external moves/renames via O(1) `(dev_id, inode)` lookup with a streaming
/// `BLAKE3` fallback for cross-filesystem moves, while strictly ignoring self-initiated
/// writes recorded in [`SelfWriteGuard`].
pub struct LibraryReconciler {
    library_dir: PathBuf,
    canonical_library_dir: Option<PathBuf>,
    ignored_subdirs: Vec<PathBuf>,
    guard: Arc<SelfWriteGuard>,
    removal_grace: Duration,
    pending_removals: BTreeMap<PathBuf, Instant>,
}

impl LibraryReconciler {
    /// Creates a new `LibraryReconciler` sharing `guard` with the organizer pipeline.
    #[must_use]
    pub fn new(config: &WatchConfig, guard: Arc<SelfWriteGuard>) -> Self {
        let library_dir = config.library_dir.clone();
        let canonical_library_dir = std::fs::canonicalize(&library_dir)
            .ok()
            .filter(|c| c != &library_dir);
        let ignored_subdirs = expand_ignored_subdirs(&config.ignored_subdirs);
        Self {
            library_dir,
            canonical_library_dir,
            ignored_subdirs,
            guard,
            removal_grace: config.removal_grace,
            pending_removals: BTreeMap::new(),
        }
    }

    /// Starts a recursive `notify::RecommendedWatcher` on `library_dir`.
    pub fn start_watcher(
        &self,
        tx: mpsc::Sender<notify::Result<Event>>,
    ) -> CoreResult<RecommendedWatcher> {
        let mut watcher = notify::recommended_watcher(move |res| {
            let _ = tx.send(res);
        })
        .map_err(|err| {
            CoreError::InvalidInput(format!(
                "failed to create library reconciler watcher: {err}"
            ))
        })?;

        watcher
            .watch(&self.library_dir, RecursiveMode::Recursive)
            .map_err(|err| {
                CoreError::InvalidInput(format!(
                    "failed to watch library dir {}: {err}",
                    self.library_dir.display()
                ))
            })?;

        tracing::info!(
            library_dir = %self.library_dir.display(),
            removal_grace_ms = self.removal_grace.as_millis(),
            "started recursive library reconciler"
        );
        Ok(watcher)
    }

    /// Processes a raw `notify::Event`, returning one outcome per derived [`ReconcileEvent`].
    pub fn handle_notify_event(
        &mut self,
        db: &mut Database,
        event: &Event,
        now: Instant,
    ) -> CoreResult<Vec<ReconcileOutcome>> {
        let mut outcomes = Vec::new();
        for reconcile_event in ReconcileEvent::from_notify(event) {
            outcomes.push(self.handle_event(db, reconcile_event, now)?);
        }
        Ok(outcomes)
    }

    /// Processes a single normalized [`ReconcileEvent`] deterministically.
    pub fn handle_event(
        &mut self,
        db: &mut Database,
        event: ReconcileEvent,
        now: Instant,
    ) -> CoreResult<ReconcileOutcome> {
        match event {
            ReconcileEvent::Renamed { from, to } => {
                if self.is_ignored_subdir(&from) || self.is_ignored_subdir(&to) {
                    let path = if self.is_ignored_subdir(&to) {
                        to
                    } else {
                        from
                    };
                    return Ok(ReconcileOutcome::Ignored {
                        path,
                        reason: "ignored_subdir",
                    });
                }
                if self.guard.should_ignore_path(&from) || self.guard.should_ignore_path(&to) {
                    return Ok(ReconcileOutcome::Ignored {
                        path: to,
                        reason: "self_write_path",
                    });
                }
                let outcome = self.reconcile_arrival(db, &to)?;
                if matches!(outcome, ReconcileOutcome::Relocated { .. }) {
                    self.pending_removals.remove(&from);
                    return Ok(outcome);
                }
                // If `to` did not relocate a tracked item, still track `from` if it vanished.
                if self.is_within_library(&from) && std::fs::symlink_metadata(&from).is_err() {
                    self.pending_removals.entry(from.clone()).or_insert(now);
                }
                Ok(outcome)
            }
            ReconcileEvent::Arrived(path) => self.reconcile_arrival(db, &path),
            ReconcileEvent::Removed(path) => {
                if self.is_ignored_subdir(&path) {
                    return Ok(ReconcileOutcome::Ignored {
                        path,
                        reason: "ignored_subdir",
                    });
                }
                if !self.is_within_library(&path) {
                    return Ok(ReconcileOutcome::Ignored {
                        path,
                        reason: "outside_library",
                    });
                }
                if self.guard.should_ignore_path(&path) {
                    return Ok(ReconcileOutcome::Ignored {
                        path,
                        reason: "self_write_path",
                    });
                }
                self.pending_removals.entry(path.clone()).or_insert(now);
                Ok(ReconcileOutcome::RemovalQueued { path })
            }
        }
    }

    /// Marks tracked items as [`ItemStatus::Missing`] for removals whose grace period elapsed.
    pub fn flush_pending_removals(
        &mut self,
        db: &mut Database,
        now: Instant,
        now_unix: i64,
    ) -> CoreResult<Vec<ReconcileOutcome>> {
        let expired: Vec<PathBuf> = self
            .pending_removals
            .iter()
            .filter(|(_, queued_at)| {
                now.saturating_duration_since(**queued_at) >= self.removal_grace
            })
            .map(|(path, _)| path.clone())
            .collect();

        let mut outcomes = Vec::new();
        for old_path in expired {
            self.pending_removals.remove(&old_path);
            if self.is_ignored_subdir(&old_path) {
                outcomes.push(ReconcileOutcome::Ignored {
                    path: old_path,
                    reason: "ignored_subdir",
                });
                continue;
            }
            if self.guard.should_ignore_path(&old_path) {
                outcomes.push(ReconcileOutcome::Ignored {
                    path: old_path,
                    reason: "self_write_path",
                });
                continue;
            }
            if old_path.exists() || std::fs::symlink_metadata(&old_path).is_ok() {
                outcomes.push(ReconcileOutcome::Ignored {
                    path: old_path,
                    reason: "still_exists",
                });
                continue;
            }

            let old_path_str = old_path.to_string_lossy();
            let Some(entry) = files::find_by_current_path(db.conn(), &old_path_str)? else {
                outcomes.push(ReconcileOutcome::Ignored {
                    path: old_path,
                    reason: "untracked_or_relocated",
                });
                continue;
            };
            if entry.current_path != old_path_str.as_ref() {
                outcomes.push(ReconcileOutcome::Ignored {
                    path: old_path,
                    reason: "relocated",
                });
                continue;
            }

            let Some(item) = items::get(db.conn(), entry.item_id)? else {
                continue;
            };
            if matches!(
                item.status,
                ItemStatus::Missing | ItemStatus::Duplicate | ItemStatus::Ignored
            ) {
                continue;
            }

            items::set_status(db.conn(), item.id, ItemStatus::Missing, now_unix)?;
            outcomes.push(ReconcileOutcome::MarkedMissing {
                item_id: item.id,
                missing_path: old_path,
            });
        }
        Ok(outcomes)
    }

    /// Performs a full recursive reconciliation scan of `library_dir`.
    ///
    /// First reconciles any moved/renamed files on disk (without following symlinks),
    /// then marks tracked library items whose `current_path` no longer exists as
    /// [`ItemStatus::Missing`].
    pub fn reconcile_full_scan(
        &mut self,
        db: &mut Database,
        now_unix: i64,
    ) -> CoreResult<Vec<ReconcileOutcome>> {
        let mut outcomes = Vec::new();
        let mut discovered = Vec::new();
        self.collect_regular_files(&self.library_dir, &mut discovered)?;
        discovered.sort();

        for path in discovered {
            let outcome = self.reconcile_arrival(db, &path)?;
            if !matches!(outcome, ReconcileOutcome::Ignored { .. }) {
                outcomes.push(outcome);
            }
        }

        let mut cursor = None;
        loop {
            let filter = items::ItemListFilter {
                cursor,
                limit: SCAN_PAGE_SIZE,
                ..items::ItemListFilter::default()
            };
            let (batch, next_cursor) = items::list(db.conn(), &filter)?;
            for item in batch {
                if matches!(
                    item.status,
                    ItemStatus::Missing | ItemStatus::Duplicate | ItemStatus::Ignored
                ) {
                    continue;
                }
                let Some(entry) = files::get(db.conn(), item.id)? else {
                    continue;
                };
                let current_path = PathBuf::from(&entry.current_path);
                if self.is_ignored_subdir(&current_path) {
                    continue;
                }
                if !self.is_within_library(&current_path) {
                    continue;
                }
                if self.guard.should_ignore_path(&current_path) {
                    continue;
                }
                if current_path.exists() || std::fs::symlink_metadata(&current_path).is_ok() {
                    continue;
                }

                items::set_status(db.conn(), item.id, ItemStatus::Missing, now_unix)?;
                self.pending_removals.remove(&current_path);
                outcomes.push(ReconcileOutcome::MarkedMissing {
                    item_id: item.id,
                    missing_path: current_path,
                });
            }

            if next_cursor.is_none() {
                break;
            }
            cursor = next_cursor;
        }

        Ok(outcomes)
    }

    /// Returns the number of paths currently waiting in the removal grace queue.
    pub fn pending_removal_count(&self) -> usize {
        self.pending_removals.len()
    }

    /// Returns the earliest deadline at which a queued removal becomes eligible for marking missing.
    pub fn next_removal_deadline(&self) -> Option<Instant> {
        self.pending_removals
            .values()
            .filter_map(|queued_at| queued_at.checked_add(self.removal_grace))
            .min()
    }

    /// Returns the configured library directory.
    pub fn library_dir(&self) -> &Path {
        &self.library_dir
    }

    fn reconcile_arrival(
        &mut self,
        db: &mut Database,
        path: &Path,
    ) -> CoreResult<ReconcileOutcome> {
        let (dev, ino) = match self.check_arrival_eligibility(path) {
            Ok(id) => id,
            Err(reason) => {
                return Ok(ReconcileOutcome::Ignored {
                    path: path.to_path_buf(),
                    reason,
                });
            }
        };

        // Never reconcile individual files living inside a tracked bundle directory.
        if is_inside_tracked_bundle(db.conn(), path) {
            return Ok(ReconcileOutcome::Ignored {
                path: path.to_path_buf(),
                reason: "inside_bundle",
            });
        }

        self.pending_removals.remove(path);

        let path_str = path.to_string_lossy().into_owned();
        let dev_i64 = i64::try_from(dev).ok();
        let ino_i64 = i64::try_from(ino).ok();

        if let Some(existing) = files::find_by_current_path(db.conn(), &path_str)? {
            if existing.dev_id != dev_i64 || existing.inode != ino_i64 {
                db.with_immediate_transaction(|tx| {
                    files::update_location(tx, existing.item_id, &path_str, dev_i64, ino_i64)
                })?;
            }
            return Ok(ReconcileOutcome::Ignored {
                path: path.to_path_buf(),
                reason: "unchanged",
            });
        }

        let matched = if let (Some(d), Some(i)) = (dev_i64, ino_i64) {
            files::find_by_dev_inode(db.conn(), d, i)?.map(|entry| (entry, "dev_inode"))
        } else {
            None
        };

        let is_dir = std::fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_dir());
        let matched = match matched {
            Some(found) => Some(found),
            None if is_dir => None,
            None => self.find_relocation_candidate_by_blake3(db, path, &path_str)?,
        };

        let Some((entry, matched_by)) = matched else {
            return Ok(ReconcileOutcome::Ignored {
                path: path.to_path_buf(),
                reason: "untracked",
            });
        };

        let old_path = PathBuf::from(&entry.current_path);
        if self.guard.should_ignore_path(&old_path) {
            return Ok(ReconcileOutcome::Ignored {
                path: path.to_path_buf(),
                reason: "self_write_source",
            });
        }

        db.with_immediate_transaction(|tx| {
            files::update_location(tx, entry.item_id, &path_str, dev_i64, ino_i64)?;
            sync_item_fts(tx, &entry.item_id.to_string())?;
            Ok(())
        })?;

        self.pending_removals.remove(&old_path);

        let symlink_retargeted = match entry.recent_symlink_path.as_deref() {
            Some(link_str) => {
                symlinks::retarget_existing_symlink(Path::new(link_str), path, &self.guard)?
            }
            None => false,
        };

        tracing::info!(
            item_id = %entry.item_id,
            old_path = %old_path.display(),
            new_path = %path.display(),
            matched_by,
            symlink_retargeted,
            "reconciled externally relocated library file"
        );

        Ok(ReconcileOutcome::Relocated {
            item_id: entry.item_id,
            old_path,
            new_path: path.to_path_buf(),
            matched_by,
            symlink_retargeted,
        })
    }

    fn check_arrival_eligibility(&self, path: &Path) -> Result<(u64, u64), &'static str> {
        if self.is_ignored_subdir(path) {
            return Err("ignored_subdir");
        }
        if !self.is_within_library(path) {
            return Err("outside_library");
        }
        if self.guard.should_ignore_path(path) {
            return Err("self_write_path");
        }

        let meta = std::fs::symlink_metadata(path).map_err(|_| "not_found")?;
        if !meta.file_type().is_file() && !meta.file_type().is_dir() {
            return Err("not_regular_file_or_dir");
        }

        let (dev, ino) = file_dev_inode(&meta);
        if self.guard.should_ignore_dev_inode(dev, ino) {
            return Err("self_write_inode");
        }

        Ok((dev, ino))
    }

    fn find_relocation_candidate_by_blake3(
        &self,
        db: &Database,
        path: &Path,
        new_path_str: &str,
    ) -> CoreResult<Option<(FileEntry, &'static str)>> {
        let digest = hash_file_blake3(path)?;
        let candidates = files::find_by_blake3(db.conn(), &digest)?;

        let mut missing_matches = Vec::new();
        for entry in candidates {
            if entry.current_path == new_path_str {
                continue;
            }
            let old_path = Path::new(&entry.current_path);
            if self.is_ignored_subdir(old_path) || self.guard.should_ignore_path(old_path) {
                continue;
            }
            if old_path.exists() || std::fs::symlink_metadata(old_path).is_ok() {
                continue;
            }
            let Some(item) = items::get(db.conn(), entry.item_id)? else {
                continue;
            };
            if matches!(item.status, ItemStatus::Duplicate | ItemStatus::Ignored) {
                continue;
            }
            missing_matches.push((entry, item.status));
        }

        if missing_matches.len() == 1 {
            let (entry, _) = missing_matches.remove(0);
            return Ok(Some((entry, "blake3")));
        }

        if missing_matches.len() > 1 {
            let archived_matches: Vec<FileEntry> = missing_matches
                .into_iter()
                .filter(|(_, status)| *status == ItemStatus::Archived)
                .map(|(entry, _)| entry)
                .collect();
            if archived_matches.len() == 1 {
                return Ok(archived_matches.into_iter().next().map(|e| (e, "blake3")));
            }
        }

        Ok(None)
    }

    fn is_within_library(&self, path: &Path) -> bool {
        if path.starts_with(&self.library_dir) {
            return true;
        }
        self.canonical_library_dir
            .as_deref()
            .is_some_and(|canon| path.starts_with(canon))
    }

    fn is_ignored_subdir(&self, path: &Path) -> bool {
        if self.ignored_subdirs.iter().any(|dir| path.starts_with(dir)) {
            return true;
        }
        canonicalize_lossy(path).is_some_and(|canon| {
            self.ignored_subdirs
                .iter()
                .any(|dir| canon.starts_with(dir))
        })
    }

    fn collect_regular_files(&self, dir: &Path, out: &mut Vec<PathBuf>) -> CoreResult<()> {
        if self.is_ignored_subdir(dir) {
            return Ok(());
        }
        let entries = match std::fs::read_dir(dir) {
            Ok(iter) => iter,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(err) => return Err(CoreError::Io(err)),
        };

        for entry_res in entries {
            let entry = entry_res?;
            let path = entry.path();
            if self.is_ignored_subdir(&path) {
                continue;
            }
            let Ok(meta) = std::fs::symlink_metadata(&path) else {
                continue;
            };
            let ft = meta.file_type();
            if ft.is_symlink() {
                continue;
            }
            if ft.is_dir() {
                self.collect_regular_files(&path, out)?;
            } else if ft.is_file() {
                out.push(path);
            }
        }
        Ok(())
    }
}

fn is_inside_tracked_bundle(conn: &rusqlite::Connection, path: &Path) -> bool {
    let mut ancestor = path.parent();
    while let Some(dir) = ancestor {
        let dir_str = dir.to_string_lossy();
        let found: Option<i64> = conn
            .query_row(
                "SELECT 1 FROM items i
                 JOIN file_entries f ON f.item_id = i.id
                 WHERE i.kind = 'bundle' AND f.current_path = ?1
                 LIMIT 1",
                [dir_str.as_ref()],
                |row| row.get(0),
            )
            .ok();
        if found.is_some() {
            return true;
        }
        ancestor = dir.parent();
    }
    false
}

fn expand_ignored_subdirs(dirs: &[PathBuf]) -> Vec<PathBuf> {
    let mut expanded = Vec::with_capacity(dirs.len() * 2);
    for dir in dirs {
        if !expanded.contains(dir) {
            expanded.push(dir.clone());
        }
        if let Some(canon) = canonicalize_lossy(dir)
            && !expanded.contains(&canon)
        {
            expanded.push(canon);
        }
    }
    expanded
}

fn canonicalize_lossy(path: &Path) -> Option<PathBuf> {
    if let Ok(canon) = std::fs::canonicalize(path) {
        return Some(canon);
    }
    let mut suffix = Vec::new();
    let mut current = path;
    while let Some(name) = current.file_name() {
        suffix.push(name.to_os_string());
        let parent = current.parent()?;
        if parent.as_os_str().is_empty() {
            break;
        }
        if let Ok(mut canon) = std::fs::canonicalize(parent) {
            for component in suffix.into_iter().rev() {
                canon.push(component);
            }
            return Some(canon);
        }
        current = parent;
    }
    None
}
