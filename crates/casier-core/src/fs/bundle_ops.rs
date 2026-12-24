//! Atomic directory operations and Linux `/proc` in-use safety checks for bundles.
//!
//! Guarantees:
//! - Preserves exact original folder name (only appends `__<hash8>` on collision).
//! - Uses `renameat2(..., RENAME_NOREPLACE)` for O(1) same-filesystem atomic moves.
//! - On `EXDEV`, recursively copies into a sibling temp dir preserving POSIX permissions
//!   and internal symlinks, syncs, atomically renames into place, and removes the source.
//! - Pure-Rust `/proc/<pid>/{cwd,fd}` scan checks only processes owned by the current UID.

use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::fs::{MetadataExt, PermissionsExt, symlink};
use std::path::{Path, PathBuf};

use uuid::Uuid;

use crate::error::{CoreError, CoreResult};
use crate::extract::bundle::strip_bundle_hash_prefix;
use crate::fs::guard::SelfWriteGuard;
use crate::fs::inspect::file_dev_inode;
use crate::fs::mover::{MoveResult, renameat2_no_replace};
use crate::fs::naming::validate_within_root;

const COPY_BUF_BYTES: usize = 64 * 1024;
const HASH_PREFIX_LEN: usize = 8;

/// Computes a non-colliding directory destination inside `parent` while **preserving the
/// exact original folder name** (no stem sanitization or extension rewriting).
#[must_use]
pub fn resolve_non_colliding_dir_path(parent: &Path, folder_name: &str, manifest_hash: &str) -> PathBuf {
    let first = parent.join(folder_name);
    if std::fs::symlink_metadata(&first).is_err() {
        return first;
    }
    let prefix: String = strip_bundle_hash_prefix(manifest_hash)
        .chars()
        .take(HASH_PREFIX_LEN)
        .collect();
    let second = parent.join(format!("{folder_name}__{prefix}"));
    if std::fs::symlink_metadata(&second).is_err() {
        return second;
    }
    let mut counter: u64 = 2;
    loop {
        let candidate = parent.join(format!("{folder_name}__{prefix}_{counter}"));
        if std::fs::symlink_metadata(&candidate).is_err() {
            return candidate;
        }
        counter += 1;
    }
}

/// Pure helper checking whether `target` lies equal to or nested inside `dir`.
#[must_use]
pub fn path_is_inside_dir(target: &Path, dir: &Path) -> bool {
    target == dir || target.starts_with(dir)
}

/// Inspects `/proc/<pid>/{cwd,fd/*}` for processes owned by the current UID and returns
/// any `(pid, reason)` holding a working directory or open file descriptor inside `dir`.
///
/// Always skips the current process (`std::process::id()`).
#[must_use]
pub fn find_processes_using_dir(dir: &Path) -> Vec<(u32, String)> {
    // SAFETY: `geteuid()` is always safe and side-effect free on POSIX.
    let my_uid = unsafe { libc::geteuid() };
    let current_pid = std::process::id();
    let canon_dir = std::fs::canonicalize(dir).ok();
    let mut matches = Vec::new();

    let Ok(proc_iter) = std::fs::read_dir("/proc") else {
        return matches;
    };
    for entry in proc_iter.filter_map(Result::ok) {
        let Ok(name) = entry.file_name().into_string() else {
            continue;
        };
        let Ok(pid) = name.parse::<u32>() else {
            continue;
        };
        if pid == current_pid {
            continue;
        }
        let pid_dir = entry.path();
        let Ok(meta) = std::fs::metadata(&pid_dir) else {
            continue;
        };
        if meta.uid() != my_uid {
            continue;
        }

        // Check cwd.
        if let Ok(cwd_target) = std::fs::read_link(pid_dir.join("cwd"))
            && matches_dir_target(&cwd_target, dir, canon_dir.as_deref())
        {
            matches.push((pid, format!("cwd={}", cwd_target.display())));
            continue;
        }

        // Check open fds.
        if let Ok(fd_iter) = std::fs::read_dir(pid_dir.join("fd")) {
            for fd_entry in fd_iter.filter_map(Result::ok) {
                if let Ok(fd_target) = std::fs::read_link(fd_entry.path())
                    && matches_dir_target(&fd_target, dir, canon_dir.as_deref())
                {
                    matches.push((pid, format!("fd={}", fd_target.display())));
                    break;
                }
            }
        }
    }

    matches
}

fn matches_dir_target(target: &Path, dir: &Path, canon_dir: Option<&Path>) -> bool {
    if path_is_inside_dir(target, dir) {
        return true;
    }
    if let Some(canon) = canon_dir
        && path_is_inside_dir(target, canon)
    {
        return true;
    }
    false
}

/// Atomically moves an entire directory bundle from `src` to `dst` without overwriting.
///
/// Uses Linux `renameat2(..., RENAME_NOREPLACE)`. On `EXDEV`, falls back to a safe recursive
/// copy preserving POSIX executable bits and internal symlinks.
pub fn atomic_move_dir_no_replace(
    src: &Path,
    dst: &Path,
    allowed_root: &Path,
    manifest_hash: &str,
    guard: &SelfWriteGuard,
) -> CoreResult<MoveResult> {
    let safe_dst = validate_within_root(dst, allowed_root)?;
    let src_meta = std::fs::symlink_metadata(src)?;
    if !src_meta.file_type().is_dir() {
        return Err(CoreError::Validation(format!(
            "source bundle is not a directory: {}",
            src.display()
        )));
    }
    let (src_dev, src_inode) = file_dev_inode(&src_meta);

    if let Some(parent) = safe_dst.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let mut op = guard.begin_op([src.to_path_buf(), safe_dst.clone()], [(src_dev, src_inode)]);
    match renameat2_no_replace(src, &safe_dst) {
        Ok(()) => {
            let dst_meta = std::fs::symlink_metadata(&safe_dst)?;
            let (dev_id, inode) = file_dev_inode(&dst_meta);
            op.add_dev_inode(dev_id, inode);
            Ok(MoveResult {
                src_path: src.to_path_buf(),
                dst_path: safe_dst,
                blake3_verified: manifest_hash.to_owned(),
                dev_id,
                inode,
                used_cross_fs_copy: false,
            })
        }
        Err(err) if err.raw_os_error() == Some(libc::EEXIST) => {
            Err(CoreError::AlreadyExists(safe_dst.display().to_string()))
        }
        Err(err) if err.raw_os_error() == Some(libc::EXDEV) => {
            drop(op);
            copy_dir_cross_fs_no_replace(src, &safe_dst, allowed_root, manifest_hash, guard)
        }
        Err(err) => Err(CoreError::Io(err)),
    }
}

/// Safe recursive cross-filesystem copy + atomic `renameat2(RENAME_NOREPLACE)` + source removal.
pub fn copy_dir_cross_fs_no_replace(
    src: &Path,
    dst: &Path,
    allowed_root: &Path,
    manifest_hash: &str,
    guard: &SelfWriteGuard,
) -> CoreResult<MoveResult> {
    let safe_dst = validate_within_root(dst, allowed_root)?;
    let src_meta = std::fs::symlink_metadata(src)?;
    if !src_meta.file_type().is_dir() {
        return Err(CoreError::Validation(format!(
            "source bundle is not a directory: {}",
            src.display()
        )));
    }
    let (src_dev, src_inode) = file_dev_inode(&src_meta);
    let dst_parent = safe_dst
        .parent()
        .ok_or_else(|| CoreError::InvalidInput("destination has no parent directory".to_owned()))?;
    std::fs::create_dir_all(dst_parent)?;

    let tmp_dir = dst_parent.join(format!(".casier-dir-tmp-{}", Uuid::now_v7()));
    let mut op = guard.begin_op(
        [src.to_path_buf(), safe_dst.clone(), tmp_dir.clone()],
        [(src_dev, src_inode)],
    );

    let copy_res = (|| -> CoreResult<(u64, u64)> {
        copy_dir_recursive(src, &tmp_dir)?;
        let tmp_meta = std::fs::symlink_metadata(&tmp_dir)?;
        let (tmp_dev, tmp_inode) = file_dev_inode(&tmp_meta);
        op.add_dev_inode(tmp_dev, tmp_inode);
        renameat2_no_replace(&tmp_dir, &safe_dst).map_err(|err| {
            if err.raw_os_error() == Some(libc::EEXIST) {
                CoreError::AlreadyExists(safe_dst.display().to_string())
            } else {
                CoreError::Io(err)
            }
        })?;
        Ok((tmp_dev, tmp_inode))
    })();

    let (dev_id, inode) = match copy_res {
        Ok(pair) => pair,
        Err(err) => {
            let _ = std::fs::remove_dir_all(&tmp_dir);
            return Err(err);
        }
    };

    if let Ok(dir_file) = File::open(dst_parent) {
        let _ = dir_file.sync_all();
    }
    std::fs::remove_dir_all(src)?;

    Ok(MoveResult {
        src_path: src.to_path_buf(),
        dst_path: safe_dst,
        blake3_verified: manifest_hash.to_owned(),
        dev_id,
        inode,
        used_cross_fs_copy: true,
    })
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> CoreResult<()> {
    let src_meta = std::fs::symlink_metadata(src)?;
    std::fs::create_dir(dst)?;
    let mode = src_meta.permissions().mode();
    let _ = std::fs::set_permissions(dst, std::fs::Permissions::from_mode(mode));

    for entry in std::fs::read_dir(src)? {
        let entry = entry?;
        let s_path = entry.path();
        let d_path = dst.join(entry.file_name());
        let meta = std::fs::symlink_metadata(&s_path)?;
        let ft = meta.file_type();
        if ft.is_symlink() {
            let target = std::fs::read_link(&s_path)?;
            symlink(&target, &d_path)?;
        } else if ft.is_dir() {
            copy_dir_recursive(&s_path, &d_path)?;
        } else if ft.is_file() {
            let mut src_f = File::open(&s_path)?;
            let mut dst_f = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&d_path)?;
            let mut buf = vec![0_u8; COPY_BUF_BYTES];
            loop {
                let n = src_f.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                dst_f.write_all(&buf[..n])?;
            }
            dst_f.sync_all()?;
            let _ = std::fs::set_permissions(
                &d_path,
                std::fs::Permissions::from_mode(meta.permissions().mode()),
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::process::{Command, Stdio};

    use tempfile::tempdir;

    use super::*;

    #[test]
    fn resolves_non_colliding_dir_preserving_original_name() {
        let root = tempdir().unwrap();
        let first = resolve_non_colliding_dir_path(root.path(), "BlushySpicy_2026-August", "bundle:abcdef123456");
        assert_eq!(first, root.path().join("BlushySpicy_2026-August"));
        std::fs::create_dir(&first).unwrap();
        let second = resolve_non_colliding_dir_path(root.path(), "BlushySpicy_2026-August", "bundle:abcdef123456");
        assert_eq!(second, root.path().join("BlushySpicy_2026-August__abcdef12"));
    }

    #[test]
    fn cross_fs_dir_copy_preserves_executable_bit_and_symlinks() {
        let src_root = tempdir().unwrap();
        let dst_root = tempdir().unwrap();
        let src_dir = src_root.path().join("calcite-linux-x64");
        std::fs::create_dir(&src_dir).unwrap();
        let bin = src_dir.join("calcite");
        std::fs::write(&bin, b"#!/bin/sh\necho hi\n").unwrap();
        std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
        symlink("calcite", src_dir.join("calcite-link")).unwrap();

        let guard = SelfWriteGuard::default();
        let dst_dir = dst_root.path().join("calcite-linux-x64");
        let moved = copy_dir_cross_fs_no_replace(
            &src_dir,
            &dst_dir,
            dst_root.path(),
            "bundle:01234567",
            &guard,
        )
        .unwrap();
        assert!(moved.used_cross_fs_copy);
        assert!(!src_dir.exists());
        let mode = std::fs::metadata(dst_dir.join("calcite")).unwrap().permissions().mode();
        assert_eq!(mode & 0o111, 0o111, "executable bits must survive EXDEV copy");
        assert_eq!(
            std::fs::read_link(dst_dir.join("calcite-link")).unwrap(),
            Path::new("calcite")
        );
    }

    #[test]
    fn proc_check_detects_child_process_with_cwd_inside_dir() {
        let dir = tempdir().unwrap();
        let mut child = Command::new("sleep")
            .arg("5")
            .current_dir(dir.path())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn sleep");
        // Give the child a moment to chdir.
        std::thread::sleep(std::time::Duration::from_millis(50));
        let holders = find_processes_using_dir(dir.path());
        let _ = child.kill();
        let _ = child.wait();
        assert!(
            holders.iter().any(|(pid, _)| *pid == child.id()),
            "expected /proc check to detect child cwd inside bundle dir, got {holders:?}"
        );
    }
}
