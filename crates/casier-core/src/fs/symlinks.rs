use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use uuid::Uuid;

use crate::error::CoreResult;
use crate::fs::guard::SelfWriteGuard;
use crate::fs::inspect::file_dev_inode;
use crate::fs::naming::{build_safe_filename, build_safe_filename_with_suffix};

const HASH_PREFIX_LEN: usize = 8;
const SECS_PER_DAY: i64 = 86_400;

/// Result of creating or reusing a symlink in `recent_symlinks_dir`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SymlinkOutcome {
    /// Symlink path inside `recent_symlinks_dir`.
    pub symlink_path: PathBuf,
    /// Target file path pointed to by the symlink.
    pub target_path: PathBuf,
    /// `true` if an existing symlink already pointed to `target_path`.
    pub reused: bool,
}

/// Summary of a garbage-collection sweep over `recent_symlinks_dir`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GcStats {
    /// Broken symlinks removed.
    pub removed_broken: usize,
    /// Live symlinks older than `ttl_days` removed.
    pub removed_expired: usize,
    /// Oldest excess symlinks removed to honor `max_symlinks`.
    pub removed_overflow: usize,
    /// Non-symlink entries (regular files/dirs) safely skipped with a warning.
    pub skipped_non_symlinks: usize,
}

/// Creates a symlink in `recent_dir` pointing to `target`, using deterministic
/// collision naming (`<stem>__<blake3[..8]>.<ext>`, then `_<n>`).
///
/// If an existing symlink already points to `target`, it is reused unchanged.
pub fn create_or_retarget_recent_symlink(
    recent_dir: &Path,
    target: &Path,
    preferred_filename: &str,
    blake3: &str,
    guard: &SelfWriteGuard,
) -> CoreResult<SymlinkOutcome> {
    std::fs::create_dir_all(recent_dir)?;

    let preferred_path = Path::new(preferred_filename);
    let stem = preferred_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("unnamed");
    let ext = preferred_path.extension().and_then(|e| e.to_str());
    let hash_prefix: String = blake3.chars().take(HASH_PREFIX_LEN).collect();

    let mut attempt: u64 = 0;
    loop {
        let candidate_name = match attempt {
            0 => build_safe_filename(stem, ext),
            1 => build_safe_filename_with_suffix(stem, &format!("__{hash_prefix}"), ext),
            n => build_safe_filename_with_suffix(stem, &format!("__{hash_prefix}_{n}"), ext),
        };
        let candidate = recent_dir.join(candidate_name);

        match std::fs::symlink_metadata(&candidate) {
            Ok(meta) if meta.file_type().is_symlink() => {
                if std::fs::read_link(&candidate).is_ok_and(|existing| existing == target) {
                    return Ok(SymlinkOutcome {
                        symlink_path: candidate,
                        target_path: target.to_path_buf(),
                        reused: true,
                    });
                }
                attempt += 1;
            }
            Ok(_) => {
                // Regular file or directory occupies this name; never touch or overwrite it.
                attempt += 1;
            }
            Err(_) => {
                let mut op = guard.begin_op([candidate.clone()], []);
                symlink(target, &candidate)?;
                if let Ok(meta) = std::fs::symlink_metadata(&candidate) {
                    let (dev, ino) = file_dev_inode(&meta);
                    op.add_dev_inode(dev, ino);
                }
                return Ok(SymlinkOutcome {
                    symlink_path: candidate,
                    target_path: target.to_path_buf(),
                    reused: false,
                });
            }
        }
    }
}

/// Atomically retargets an existing symlink to `new_target` without deleting non-symlinks.
///
/// Returns `true` if `symlink_path` was a symlink and was updated, or `false` if absent
/// or not a symlink.
pub fn retarget_existing_symlink(
    symlink_path: &Path,
    new_target: &Path,
    guard: &SelfWriteGuard,
) -> CoreResult<bool> {
    let Ok(meta) = std::fs::symlink_metadata(symlink_path) else {
        return Ok(false);
    };
    if !meta.file_type().is_symlink() {
        tracing::warn!(
            path = %symlink_path.display(),
            "refusing to retarget non-symlink entry"
        );
        return Ok(false);
    }
    if std::fs::read_link(symlink_path).is_ok_and(|existing| existing == new_target) {
        return Ok(true);
    }

    let Some(parent) = symlink_path.parent() else {
        return Ok(false);
    };
    let tmp_link = parent.join(format!(".casier-lnk-{}", Uuid::now_v7()));
    let (old_dev, old_ino) = file_dev_inode(&meta);
    let mut op = guard.begin_op(
        [symlink_path.to_path_buf(), tmp_link.clone()],
        [(old_dev, old_ino)],
    );

    symlink(new_target, &tmp_link)?;
    if let Ok(tmp_meta) = std::fs::symlink_metadata(&tmp_link) {
        let (dev, ino) = file_dev_inode(&tmp_meta);
        op.add_dev_inode(dev, ino);
    }
    if let Err(err) = std::fs::rename(&tmp_link, symlink_path) {
        let _ = std::fs::remove_file(&tmp_link);
        return Err(err.into());
    }
    Ok(true)
}

/// Safely removes `symlink_path` ONLY if `symlink_metadata().file_type().is_symlink()`
/// and (when provided) its target equals `expected_target`.
pub fn remove_recent_symlink_if_matches(
    symlink_path: &Path,
    expected_target: Option<&Path>,
    guard: &SelfWriteGuard,
) -> CoreResult<bool> {
    let Ok(meta) = std::fs::symlink_metadata(symlink_path) else {
        return Ok(false);
    };
    if !meta.file_type().is_symlink() {
        tracing::warn!(
            path = %symlink_path.display(),
            "refusing to remove non-symlink entry from recent_symlinks_dir"
        );
        return Ok(false);
    }
    if expected_target
        .is_some_and(|expected| std::fs::read_link(symlink_path).ok().as_deref() != Some(expected))
    {
        return Ok(false);
    }
    let (dev, ino) = file_dev_inode(&meta);
    let _op = guard.begin_op([symlink_path.to_path_buf()], [(dev, ino)]);
    std::fs::remove_file(symlink_path)?;
    Ok(true)
}

/// Garbage-collects broken, expired, and excess symlinks in `recent_dir`.
///
/// Strictly verifies `symlink_metadata().file_type().is_symlink()` before every removal,
/// skipping regular files and directories with a warning. Never touches target files.
pub fn gc_recent_symlinks(
    recent_dir: &Path,
    ttl_days: u32,
    max_symlinks: usize,
    now_secs: i64,
    guard: &SelfWriteGuard,
) -> CoreResult<GcStats> {
    let mut stats = GcStats::default();
    if !recent_dir.exists() {
        return Ok(stats);
    }

    let ttl_secs = i64::from(ttl_days).saturating_mul(SECS_PER_DAY);
    let mut live: Vec<(PathBuf, i64, (u64, u64))> = Vec::new();

    for entry in std::fs::read_dir(recent_dir)? {
        let entry = entry?;
        let path = entry.path();
        let Ok(meta) = std::fs::symlink_metadata(&path) else {
            continue;
        };
        if !meta.file_type().is_symlink() {
            tracing::warn!(
                path = %path.display(),
                "skipping non-symlink entry during recent_symlinks_dir GC"
            );
            stats.skipped_non_symlinks += 1;
            continue;
        }

        let dev_ino = file_dev_inode(&meta);
        if matches!(
            std::fs::metadata(&path),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound
        ) {
            let _op = guard.begin_op([path.clone()], [dev_ino]);
            if std::fs::symlink_metadata(&path).is_ok_and(|m| m.file_type().is_symlink()) {
                std::fs::remove_file(&path)?;
                stats.removed_broken += 1;
            }
            continue;
        }

        let mtime_secs = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .and_then(|d| i64::try_from(d.as_secs()).ok())
            .unwrap_or(0);

        if ttl_secs > 0 && now_secs.saturating_sub(mtime_secs) > ttl_secs {
            let _op = guard.begin_op([path.clone()], [dev_ino]);
            if std::fs::symlink_metadata(&path).is_ok_and(|m| m.file_type().is_symlink()) {
                std::fs::remove_file(&path)?;
                stats.removed_expired += 1;
            }
            continue;
        }

        live.push((path, mtime_secs, dev_ino));
    }

    // Newest first; remove oldest entries exceeding max_symlinks.
    live.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.0.cmp(&a.0)));
    if live.len() > max_symlinks {
        for (path, _, dev_ino) in live.into_iter().skip(max_symlinks) {
            let _op = guard.begin_op([path.clone()], [dev_ino]);
            if std::fs::symlink_metadata(&path).is_ok_and(|m| m.file_type().is_symlink()) {
                std::fs::remove_file(&path)?;
                stats.removed_overflow += 1;
            }
        }
    }

    Ok(stats)
}
