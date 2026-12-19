use std::fs::{self, DirBuilder};
use std::io::ErrorKind;
use std::os::unix::fs::{DirBuilderExt, FileTypeExt, MetadataExt, PermissionsExt};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};

use tokio::net::UnixListener;

use crate::error::DaemonError;

/// RAII guard that removes the bound Unix domain socket on drop only when the
/// path still refers to the exact `(dev, ino)` socket created by this daemon.
#[derive(Debug)]
pub struct UdsGuard {
    path: PathBuf,
    dev: u64,
    ino: u64,
}

impl UdsGuard {
    /// Path to the guarded Unix domain socket.
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for UdsGuard {
    fn drop(&mut self) {
        let Ok(meta) = fs::symlink_metadata(&self.path) else {
            return;
        };
        if meta.file_type().is_socket()
            && meta.dev() == self.dev
            && meta.ino() == self.ino
            && let Err(err) = fs::remove_file(&self.path)
            && err.kind() != ErrorKind::NotFound
        {
            tracing::warn!(
                path = %self.path.display(),
                error = %err,
                "failed to remove unix socket on shutdown"
            );
        }
    }
}

/// Exclusively binds a Unix domain socket with `0600` permissions after probing
/// any existing path for a live daemon instance.
///
/// Safety guarantees:
/// - Never unlinks a regular file, directory, symlink, FIFO, or device node.
/// - Refuses to start with [`DaemonError::AlreadyRunning`] if `connect()` succeeds.
/// - Unlinks an existing socket only when `connect()` returns `ConnectionRefused`
///   (or races with `NotFound`).
/// - Creates a missing parent directory with mode `0700` and warns when an existing
///   parent directory is not `0700`.
pub fn bind_uds_exclusively(path: &Path) -> Result<(UnixListener, UdsGuard), DaemonError> {
    if path.as_os_str().is_empty() {
        return Err(DaemonError::SocketPathInvalid {
            path: path.to_path_buf(),
            reason: "path cannot be empty".to_owned(),
        });
    }

    ensure_parent_dir(path)?;
    probe_and_clear_stale_socket(path)?;

    let listener = UnixListener::bind(path)?;
    if let Err(err) = fs::set_permissions(path, fs::Permissions::from_mode(0o600)) {
        let _ = fs::remove_file(path);
        return Err(DaemonError::Io(err));
    }

    let meta = match fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(err) => {
            let _ = fs::remove_file(path);
            return Err(DaemonError::Io(err));
        }
    };
    if !meta.file_type().is_socket() {
        return Err(DaemonError::SocketPathInvalid {
            path: path.to_path_buf(),
            reason: "bound path is not a unix domain socket".to_owned(),
        });
    }

    let guard = UdsGuard {
        path: path.to_path_buf(),
        dev: meta.dev(),
        ino: meta.ino(),
    };
    Ok((listener, guard))
}

fn ensure_parent_dir(path: &Path) -> Result<(), DaemonError> {
    let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) else {
        return Ok(());
    };

    match fs::symlink_metadata(parent) {
        Ok(meta) => {
            if !meta.is_dir() {
                return Err(DaemonError::SocketPathInvalid {
                    path: path.to_path_buf(),
                    reason: format!("parent `{}` is not a directory", parent.display()),
                });
            }
            let mode = meta.permissions().mode() & 0o777;
            if mode != 0o700 {
                tracing::warn!(
                    parent = %parent.display(),
                    mode = format_args!("{mode:04o}"),
                    "unix socket parent directory permissions are not 0700"
                );
            }
            Ok(())
        }
        Err(err) if err.kind() == ErrorKind::NotFound => {
            DirBuilder::new()
                .recursive(true)
                .mode(0o700)
                .create(parent)?;
            Ok(())
        }
        Err(err) => Err(DaemonError::Io(err)),
    }
}

fn probe_and_clear_stale_socket(path: &Path) -> Result<(), DaemonError> {
    let meta = match fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(()),
        Err(err) => return Err(DaemonError::Io(err)),
    };

    if !meta.file_type().is_socket() {
        return Err(DaemonError::SocketPathInvalid {
            path: path.to_path_buf(),
            reason: "path already exists and is not a unix socket".to_owned(),
        });
    }

    match UnixStream::connect(path) {
        Ok(_stream) => Err(DaemonError::AlreadyRunning(path.to_path_buf())),
        Err(err) if err.kind() == ErrorKind::ConnectionRefused => {
            tracing::warn!(
                path = %path.display(),
                "removing stale orphaned unix socket after ConnectionRefused"
            );
            // Re-check right before unlink to avoid removing a swapped non-socket path.
            let latest = match fs::symlink_metadata(path) {
                Ok(latest) => latest,
                Err(meta_err) if meta_err.kind() == ErrorKind::NotFound => return Ok(()),
                Err(meta_err) => return Err(DaemonError::Io(meta_err)),
            };
            if !latest.file_type().is_socket() {
                return Err(DaemonError::SocketPathInvalid {
                    path: path.to_path_buf(),
                    reason: "path changed to non-socket during stale socket cleanup".to_owned(),
                });
            }
            match fs::remove_file(path) {
                Ok(()) => Ok(()),
                Err(rm_err) if rm_err.kind() == ErrorKind::NotFound => Ok(()),
                Err(rm_err) => Err(DaemonError::Io(rm_err)),
            }
        }
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(()),
        Err(err) => Err(DaemonError::Io(err)),
    }
}
