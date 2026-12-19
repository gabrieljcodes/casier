use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

/// Default suppression TTL after a self-initiated filesystem operation drops.
pub const DEFAULT_GUARD_TTL: Duration = Duration::from_secs(5);

#[derive(Debug, Default)]
struct GuardState {
    active_paths: HashMap<PathBuf, usize>,
    recent_paths: HashMap<PathBuf, Instant>,
    active_inodes: HashMap<(u64, u64), usize>,
    recent_inodes: HashMap<(u64, u64), Instant>,
}

impl GuardState {
    fn prune_expired(&mut self, now: Instant) {
        self.recent_paths.retain(|_, expires_at| *expires_at > now);
        self.recent_inodes.retain(|_, expires_at| *expires_at > now);
    }

    fn activate_path(&mut self, path: PathBuf) {
        *self.active_paths.entry(path).or_insert(0) += 1;
    }

    fn release_path(&mut self, path: &Path, expires_at: Instant) {
        if let Some(count) = self.active_paths.get_mut(path) {
            if *count <= 1 {
                self.active_paths.remove(path);
            } else {
                *count -= 1;
            }
        }
        self.recent_paths.insert(path.to_path_buf(), expires_at);
    }

    fn activate_inode(&mut self, key: (u64, u64)) {
        *self.active_inodes.entry(key).or_insert(0) += 1;
    }

    fn release_inode(&mut self, key: (u64, u64), expires_at: Instant) {
        if let Some(count) = self.active_inodes.get_mut(&key) {
            if *count <= 1 {
                self.active_inodes.remove(&key);
            } else {
                *count -= 1;
            }
        }
        self.recent_inodes.insert(key, expires_at);
    }
}

/// Thread-safe tracker of in-flight and recently completed self-initiated
/// filesystem mutations, preventing watcher/reconciler event loops.
#[derive(Debug)]
pub struct SelfWriteGuard {
    ttl: Duration,
    inner: Mutex<GuardState>,
}

impl Default for SelfWriteGuard {
    fn default() -> Self {
        Self::new(DEFAULT_GUARD_TTL)
    }
}

impl SelfWriteGuard {
    /// Creates a new guard retaining completed writes for `ttl`.
    #[must_use]
    pub fn new(ttl: Duration) -> Self {
        Self {
            ttl,
            inner: Mutex::new(GuardState::default()),
        }
    }

    /// Configured suppression TTL after an operation guard drops.
    #[must_use]
    pub const fn ttl(&self) -> Duration {
        self.ttl
    }

    /// Registers `paths` and `(dev_id, inode)` pairs as actively mutated by `casier`.
    ///
    /// When the returned [`SelfWriteOp`] drops, entries remain suppressed for `ttl`.
    pub fn begin_op<P, I>(&self, paths: P, dev_inodes: I) -> SelfWriteOp<'_>
    where
        P: IntoIterator<Item = PathBuf>,
        I: IntoIterator<Item = (u64, u64)>,
    {
        let mut tracked_paths = Vec::new();
        let mut tracked_inodes = Vec::new();
        let mut state = self.lock();
        state.prune_expired(Instant::now());

        for path in paths {
            for variant in expand_path_variants(&path) {
                state.activate_path(variant.clone());
                tracked_paths.push(variant);
            }
        }
        for key in dev_inodes {
            state.activate_inode(key);
            tracked_inodes.push(key);
        }

        SelfWriteOp {
            guard: self,
            paths: tracked_paths,
            inodes: tracked_inodes,
        }
    }

    /// Returns `true` if `path` is currently active or within the recent-write TTL.
    #[must_use]
    pub fn should_ignore_path(&self, path: &Path) -> bool {
        let now = Instant::now();
        let mut state = self.lock();
        state.prune_expired(now);

        expand_path_variants(path).into_iter().any(|variant| {
            state.active_paths.contains_key(&variant)
                || state
                    .recent_paths
                    .get(&variant)
                    .is_some_and(|exp| *exp > now)
        })
    }

    /// Returns `true` if `(dev, inode)` is currently active or within the recent-write TTL.
    #[must_use]
    pub fn should_ignore_dev_inode(&self, dev: u64, inode: u64) -> bool {
        let now = Instant::now();
        let mut state = self.lock();
        state.prune_expired(now);
        let key = (dev, inode);

        state.active_inodes.contains_key(&key)
            || state.recent_inodes.get(&key).is_some_and(|exp| *exp > now)
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, GuardState> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// RAII handle keeping paths and inodes suppressed for the duration of an operation
/// and for [`SelfWriteGuard::ttl`] afterwards.
#[derive(Debug)]
pub struct SelfWriteOp<'a> {
    guard: &'a SelfWriteGuard,
    paths: Vec<PathBuf>,
    inodes: Vec<(u64, u64)>,
}

impl SelfWriteOp<'_> {
    /// Adds an extra path (e.g., cross-FS temp file) to this active operation.
    pub fn add_path(&mut self, path: &Path) {
        let mut state = self.guard.lock();
        for variant in expand_path_variants(path) {
            state.activate_path(variant.clone());
            self.paths.push(variant);
        }
    }

    /// Adds an extra `(dev_id, inode)` pair (e.g., newly created temp file or symlink).
    pub fn add_dev_inode(&mut self, dev: u64, inode: u64) {
        let key = (dev, inode);
        let mut state = self.guard.lock();
        state.activate_inode(key);
        self.inodes.push(key);
    }
}

impl Drop for SelfWriteOp<'_> {
    fn drop(&mut self) {
        let now = Instant::now();
        let expires_at = now + self.guard.ttl;
        let mut state = self.guard.lock();
        state.prune_expired(now);
        for path in &self.paths {
            state.release_path(path, expires_at);
        }
        for key in &self.inodes {
            state.release_inode(*key, expires_at);
        }
    }
}

fn expand_path_variants(path: &Path) -> Vec<PathBuf> {
    let mut variants = vec![path.to_path_buf()];
    if let Ok(canon) = std::fs::canonicalize(path) {
        if canon != path {
            variants.push(canon);
        }
    } else if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty())
        && let Some(name) = path.file_name()
    {
        if let Ok(canon_parent) = std::fs::canonicalize(parent) {
            let joined = canon_parent.join(name);
            if joined != path {
                variants.push(joined);
            }
        }
    }
    variants
}
