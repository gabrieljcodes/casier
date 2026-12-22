use std::ffi::CString;
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

use uuid::Uuid;

use crate::error::{CoreError, CoreResult};
use crate::fs::guard::SelfWriteGuard;
use crate::fs::inspect::{file_dev_inode, hash_file_blake3};
use crate::fs::naming::{
    build_safe_filename, build_safe_filename_with_suffix, validate_within_root,
};

const COPY_BUF_BYTES: usize = 64 * 1024;
const HASH_PREFIX_LEN: usize = 8;

/// Metadata returned after a non-overwriting atomic move.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MoveResult {
    /// Original source path.
    pub src_path: PathBuf,
    /// Final destination path.
    pub dst_path: PathBuf,
    /// Verified lowercase hex `BLAKE3` digest.
    pub blake3_verified: String,
    /// Final POSIX device ID (`st_dev`) at `dst_path`.
    pub dev_id: u64,
    /// Final POSIX inode (`st_ino`) at `dst_path`.
    pub inode: u64,
    /// `true` when the cross-filesystem copy+verify fallback ran.
    pub used_cross_fs_copy: bool,
}

/// Computes a deterministic non-colliding destination path inside `dir`.
///
/// Order: `<stem>.<ext>`, then `<stem>__<blake3[..8]>.<ext>`, then `<stem>__<blake3[..8]>_<n>.<ext>`.
#[must_use]
pub fn resolve_non_colliding_path(
    dir: &Path,
    stem: &str,
    ext: Option<&str>,
    blake3: &str,
) -> PathBuf {
    let base = build_safe_filename(stem, ext);
    let first = dir.join(base);
    if std::fs::symlink_metadata(&first).is_err() {
        return first;
    }

    let hash_prefix: String = blake3.chars().take(HASH_PREFIX_LEN).collect();
    let hash_suffix = format!("__{hash_prefix}");
    let second = dir.join(build_safe_filename_with_suffix(stem, &hash_suffix, ext));
    if std::fs::symlink_metadata(&second).is_err() {
        return second;
    }

    let mut counter: u64 = 2;
    loop {
        let numbered_suffix = format!("{hash_suffix}_{counter}");
        let candidate = dir.join(build_safe_filename_with_suffix(stem, &numbered_suffix, ext));
        if std::fs::symlink_metadata(&candidate).is_err() {
            return candidate;
        }
        counter += 1;
    }
}

/// Atomically moves `src` to `dst` without ever overwriting an existing destination.
///
/// Uses Linux `renameat2(..., RENAME_NOREPLACE)`. On `EXDEV`, falls back to streaming
/// copy to a temp file inside `dst.parent()`, incremental `BLAKE3` verification,
/// `sync_all`, `renameat2(RENAME_NOREPLACE)`, directory `sync_all`, and removing `src`.
pub fn atomic_move_no_replace(
    src: &Path,
    dst: &Path,
    allowed_root: &Path,
    expected_blake3: Option<&str>,
    guard: &SelfWriteGuard,
) -> CoreResult<MoveResult> {
    let safe_dst = validate_within_root(dst, allowed_root)?;
    let src_meta = std::fs::symlink_metadata(src)?;
    if !src_meta.file_type().is_file() {
        return Err(CoreError::Validation(format!(
            "source is not a regular file: {}",
            src.display()
        )));
    }
    let (src_dev, src_inode) = file_dev_inode(&src_meta);

    if let Some(parent) = safe_dst.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let mut op = guard.begin_op(
        [src.to_path_buf(), safe_dst.clone()],
        [(src_dev, src_inode)],
    );
    match renameat2_no_replace(src, &safe_dst) {
        Ok(()) => {
            let blake3_verified = match expected_blake3 {
                Some(expected) => expected.to_owned(),
                None => hash_file_blake3(&safe_dst)?,
            };
            let dst_meta = std::fs::symlink_metadata(&safe_dst)?;
            let (dev_id, inode) = file_dev_inode(&dst_meta);
            op.add_dev_inode(dev_id, inode);
            Ok(MoveResult {
                src_path: src.to_path_buf(),
                dst_path: safe_dst,
                blake3_verified,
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
            copy_cross_fs_no_replace(src, &safe_dst, allowed_root, expected_blake3, guard)
        }
        Err(err) => Err(CoreError::Io(err)),
    }
}

/// Public cross-filesystem copy + `BLAKE3` verify + `fsync` + `RENAME_NOREPLACE` path.
///
/// Called automatically by [`atomic_move_no_replace`] on `EXDEV`, and exposed so
/// tests can verify the full fallback path deterministically on a single filesystem.
pub fn copy_cross_fs_no_replace(
    src: &Path,
    dst: &Path,
    allowed_root: &Path,
    expected_blake3: Option<&str>,
    guard: &SelfWriteGuard,
) -> CoreResult<MoveResult> {
    let safe_dst = validate_within_root(dst, allowed_root)?;
    let src_meta = std::fs::symlink_metadata(src)?;
    if !src_meta.file_type().is_file() {
        return Err(CoreError::Validation(format!(
            "source is not a regular file: {}",
            src.display()
        )));
    }
    let (src_dev, src_inode) = file_dev_inode(&src_meta);

    let dst_parent = safe_dst
        .parent()
        .ok_or_else(|| CoreError::InvalidInput("destination has no parent directory".to_owned()))?;
    std::fs::create_dir_all(dst_parent)?;

    let tmp_path = dst_parent.join(format!(".casier-tmp-{}", Uuid::now_v7()));
    let mut op = guard.begin_op(
        [src.to_path_buf(), safe_dst.clone(), tmp_path.clone()],
        [(src_dev, src_inode)],
    );

    let copy_result = (|| -> CoreResult<(String, u64, u64)> {
        let mut src_file = File::open(src)?;
        let mut tmp_file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        let mode = src_meta.permissions().mode();
        std::fs::set_permissions(&tmp_path, std::fs::Permissions::from_mode(mode))?;

        let tmp_meta = tmp_file.metadata()?;
        let (tmp_dev, tmp_inode) = file_dev_inode(&tmp_meta);
        op.add_dev_inode(tmp_dev, tmp_inode);

        let mut hasher = blake3::Hasher::new();
        let mut buf = vec![0_u8; COPY_BUF_BYTES];
        loop {
            let read = src_file.read(&mut buf)?;
            if read == 0 {
                break;
            }
            tmp_file.write_all(&buf[..read])?;
            hasher.update(&buf[..read]);
        }

        let digest = hasher.finalize().to_hex().to_string();
        if expected_blake3.is_some_and(|expected| !digest.eq_ignore_ascii_case(expected)) {
            return Err(CoreError::Validation(format!(
                "blake3 mismatch copying {} -> {}: expected {}, got {digest}",
                src.display(),
                safe_dst.display(),
                expected_blake3.unwrap_or_default()
            )));
        }

        tmp_file.sync_all()?;
        drop(tmp_file);

        renameat2_no_replace(&tmp_path, &safe_dst).map_err(|err| {
            if err.raw_os_error() == Some(libc::EEXIST) {
                CoreError::AlreadyExists(safe_dst.display().to_string())
            } else {
                CoreError::Io(err)
            }
        })?;
        Ok((digest, tmp_dev, tmp_inode))
    })();

    let (blake3_verified, dev_id, inode) = match copy_result {
        Ok(tuple) => tuple,
        Err(err) => {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(err);
        }
    };

    if let Ok(dir_file) = File::open(dst_parent) {
        dir_file.sync_all()?;
    }
    std::fs::remove_file(src)?;

    Ok(MoveResult {
        src_path: src.to_path_buf(),
        dst_path: safe_dst,
        blake3_verified,
        dev_id,
        inode,
        used_cross_fs_copy: true,
    })
}

/// Calls Linux `renameat2(AT_FDCWD, src, AT_FDCWD, dst, RENAME_NOREPLACE)`.
pub(crate) fn renameat2_no_replace(src: &Path, dst: &Path) -> std::io::Result<()> {
    let c_src = path_to_cstring(src)?;
    let c_dst = path_to_cstring(dst)?;
    // SAFETY: `c_src` and `c_dst` are valid NUL-terminated paths alive for the duration of the syscall.
    let rc = unsafe {
        libc::syscall(
            libc::SYS_renameat2,
            libc::AT_FDCWD,
            c_src.as_ptr(),
            libc::AT_FDCWD,
            c_dst.as_ptr(),
            libc::RENAME_NOREPLACE,
        )
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

fn path_to_cstring(path: &Path) -> std::io::Result<CString> {
    CString::new(path.as_os_str().as_bytes())
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "path contains NUL"))
}
