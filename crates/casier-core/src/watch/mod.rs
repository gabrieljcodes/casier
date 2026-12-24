//! Filesystem watchers for `~/Downloads` stabilization and library reconciliation.

pub mod downloads;
pub mod reconciler;

use std::path::PathBuf;
use std::time::Duration;

use casier_protocol::config::CasierConfig;

pub use downloads::{DownloadsWatcher, StabilizedFile};
pub use reconciler::{LibraryReconciler, ReconcileEvent, ReconcileOutcome};

/// Default quiet window before a download is considered stabilized.
pub const DEFAULT_QUIET_WINDOW: Duration = Duration::from_secs(3);

/// Default recursive quiet window before a directory bundle is considered stabilized (anti-unzip).
pub const DEFAULT_DIR_QUIET_WINDOW: Duration = Duration::from_secs(25);

/// Default grace window before an external removal marks an item as `Missing`.
pub const DEFAULT_REMOVAL_GRACE: Duration = Duration::from_millis(500);

/// Shared configuration for [`DownloadsWatcher`] and [`LibraryReconciler`].
///
/// Paths should already be expanded (for example via `CasierConfig::paths.expand_all()`).
#[derive(Debug, Clone)]
pub struct WatchConfig {
    /// Watched downloads directory (observed non-recursively).
    pub downloads_dir: PathBuf,
    /// Root destination library directory (observed recursively).
    pub library_dir: PathBuf,
    /// Directory containing TTL-bounded symlinks to recent downloads (ignored by `DownloadsWatcher`).
    pub recent_symlinks_dir: PathBuf,
    /// Subdirectories excluded from `LibraryReconciler` live events and full scans
    /// (e.g., `notes_mirror_dir`, `events_ics_dir`, `quarantine_dir`).
    pub ignored_subdirs: Vec<PathBuf>,
    /// Glob patterns ignored by `DownloadsWatcher` (matched against filename).
    pub ignore_globs: Vec<String>,
    /// Quiet period with unchanged `(size, mtime)` before emitting a [`StabilizedFile`].
    pub quiet_window: Duration,
    /// Recursive quiet period before emitting a stabilized top-level directory bundle.
    pub dir_quiet_window: Duration,
    /// Grace window before an external removal marks an item as `Missing`.
    pub removal_grace: Duration,
}

impl WatchConfig {
    /// Builds a `WatchConfig` from a [`CasierConfig`] using expanded paths if available.
    #[must_use]
    pub fn from_casier_config(config: &CasierConfig) -> Self {
        let paths = config
            .paths
            .expand_all()
            .unwrap_or_else(|_| config.paths.clone());
        Self {
            downloads_dir: paths.downloads_dir,
            library_dir: paths.library_dir,
            recent_symlinks_dir: paths.recent_symlinks_dir,
            ignored_subdirs: vec![
                paths.notes_mirror_dir,
                paths.events_ics_dir,
                paths.quarantine_dir,
            ],
            ignore_globs: config.organizer.ignore_globs.clone(),
            quiet_window: DEFAULT_QUIET_WINDOW,
            dir_quiet_window: DEFAULT_DIR_QUIET_WINDOW,
            removal_grace: DEFAULT_REMOVAL_GRACE,
        }
    }

    /// Overrides the subdirectories excluded from [`LibraryReconciler`].
    #[must_use]
    pub fn with_ignored_subdirs(mut self, ignored_subdirs: Vec<PathBuf>) -> Self {
        self.ignored_subdirs = ignored_subdirs;
        self
    }

    /// Overrides the stabilization quiet window.
    #[must_use]
    pub fn with_quiet_window(mut self, quiet_window: Duration) -> Self {
        self.quiet_window = quiet_window;
        self
    }

    /// Overrides the recursive directory bundle quiet window.
    #[must_use]
    pub fn with_dir_quiet_window(mut self, dir_quiet_window: Duration) -> Self {
        self.dir_quiet_window = dir_quiet_window;
        self
    }

    /// Overrides the external removal grace window.
    #[must_use]
    pub fn with_removal_grace(mut self, removal_grace: Duration) -> Self {
        self.removal_grace = removal_grace;
        self
    }
}
