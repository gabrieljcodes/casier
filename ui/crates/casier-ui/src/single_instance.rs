//! Single-instance IPC protocol, pre-Vulkan handoff client, and guarded UDS listener
//! for `casier-ui` (`$XDG_RUNTIME_DIR/casier-ui.sock`).
//!
//! Safety guarantees mirror `casierd`:
//! - Secondary invocations probe and hand off commands **before** GPUI/Vulkan initializes
//!   (0 MiB VRAM overhead on `casier-ui --item <path>` from Thunar).
//! - Primary listener never unlinks regular files, directories, symlinks, or FIFOs.
//! - Existing socket is unlinked only after `connect()` returns `ConnectionRefused`.
//! - Bound socket permissions are locked to `0600` (missing parent dir created `0700`).
//! - RAII [`SingleInstanceServer`] stops the accept thread cleanly and removes the socket
//!   only when `(st_dev, st_ino)` still match the exact socket created by this process.

use std::fs::{self, DirBuilder};
use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::os::unix::fs::{DirBuilderExt, FileTypeExt, MetadataExt, PermissionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::Duration;

use serde::{Deserialize, Serialize};

const IPC_IO_TIMEOUT: Duration = Duration::from_millis(500);
const MAX_COMMAND_BYTES: u64 = 16 * 1024;
const ACK_LINE: &str = "ok\n";

/// Control command sent by a secondary `casier-ui` invocation to the primary instance.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "cmd", content = "arg", rename_all = "snake_case")]
pub enum InstanceCommand {
    /// Raise and focus the existing main window.
    Focus,
    /// Focus the window and inspect/select an item by UUID or absolute filesystem path.
    InspectItem(String),
}

/// Resolves the owner-only control socket path (`$XDG_RUNTIME_DIR/casier-ui.sock`).
#[must_use]
pub fn default_ui_socket_path() -> PathBuf {
    default_ui_socket_path_with_lookup(|k| std::env::var(k).ok())
}

/// Deterministic helper for resolving the single-instance socket path in unit tests.
#[must_use]
pub fn default_ui_socket_path_with_lookup(lookup: impl Fn(&str) -> Option<String>) -> PathBuf {
    if let Some(runtime_dir) = lookup("XDG_RUNTIME_DIR").filter(|v| !v.is_empty()) {
        return PathBuf::from(runtime_dir).join("casier-ui.sock");
    }
    PathBuf::from("/tmp/casier-ui.sock")
}

/// Attempts to hand off `command` to an already-running primary `casier-ui` instance.
///
/// Must be called **before** initializing GPUI/Vulkan.
/// - Returns `Ok(true)` when a live primary instance accepted the command and replied with ACK.
/// - Returns `Ok(false)` when no live instance is listening (`NotFound` or `ConnectionRefused`).
/// - Returns `Err(...)` only on unexpected I/O/protocol failures.
pub fn try_handoff_to_running(
    socket_path: &Path,
    command: &InstanceCommand,
) -> Result<bool, String> {
    let mut stream = match UnixStream::connect(socket_path) {
        Ok(s) => s,
        Err(err)
            if matches!(
                err.kind(),
                ErrorKind::NotFound | ErrorKind::ConnectionRefused
            ) =>
        {
            return Ok(false);
        }
        Err(err) => {
            return Err(format!(
                "failed connecting to single-instance socket `{}`: {err}",
                socket_path.display()
            ));
        }
    };

    let _ = stream.set_write_timeout(Some(IPC_IO_TIMEOUT));
    let _ = stream.set_read_timeout(Some(IPC_IO_TIMEOUT));

    let mut payload = serde_json::to_string(command)
        .map_err(|err| format!("failed serializing InstanceCommand: {err}"))?;
    payload.push('\n');

    stream
        .write_all(payload.as_bytes())
        .and_then(|()| stream.flush())
        .map_err(|err| format!("failed sending InstanceCommand: {err}"))?;

    let mut reader = BufReader::new(stream.take(128));
    let mut ack = String::new();
    reader
        .read_line(&mut ack)
        .map_err(|err| format!("failed reading single-instance ACK: {err}"))?;

    if ack.trim() == "ok" {
        Ok(true)
    } else {
        Err(format!("unexpected single-instance ACK: `{}`", ack.trim()))
    }
}

/// Error returned when binding the primary single-instance listener fails.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BindError {
    /// Another primary instance is actively listening on the socket path.
    AlreadyRunning,
    /// Socket path is invalid or points to a non-socket filesystem entry.
    InvalidPath(String),
    /// Underlying OS I/O error.
    Io(String),
}

impl std::fmt::Display for BindError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::AlreadyRunning => f.write_str("another casier-ui instance is already running"),
            Self::InvalidPath(msg) | Self::Io(msg) => f.write_str(msg),
        }
    }
}

/// Guarded primary single-instance UDS server.
///
/// Stops its accept thread and removes the socket (only if `(st_dev, st_ino)` still match)
/// automatically on [`Drop`].
pub struct SingleInstanceServer {
    path: PathBuf,
    dev: u64,
    ino: u64,
    shutdown: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl SingleInstanceServer {
    /// Returns the bound control socket path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for SingleInstanceServer {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        // Wake blocking `accept()` immediately by connecting once from this process.
        let _ = UnixStream::connect(&self.path);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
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
                "failed removing casier-ui control socket on shutdown"
            );
        }
    }
}

/// Binds the exclusive owner-only (`0600`) single-instance control socket and starts the
/// lightweight listener thread forwarding [`InstanceCommand`] messages into GPUI.
pub fn bind_single_instance(
    socket_path: &Path,
) -> Result<(SingleInstanceServer, async_channel::Receiver<InstanceCommand>), BindError> {
    if socket_path.as_os_str().is_empty() {
        return Err(BindError::InvalidPath(
            "single-instance socket path cannot be empty".to_owned(),
        ));
    }

    ensure_parent_dir(socket_path)?;
    probe_and_clear_stale_socket(socket_path)?;

    let listener = UnixListener::bind(socket_path).map_err(|err| BindError::Io(err.to_string()))?;
    if let Err(err) = fs::set_permissions(socket_path, fs::Permissions::from_mode(0o600)) {
        let _ = fs::remove_file(socket_path);
        return Err(BindError::Io(err.to_string()));
    }

    let meta = match fs::symlink_metadata(socket_path) {
        Ok(m) => m,
        Err(err) => {
            let _ = fs::remove_file(socket_path);
            return Err(BindError::Io(err.to_string()));
        }
    };
    if !meta.file_type().is_socket() {
        return Err(BindError::InvalidPath(format!(
            "bound path `{}` is not a unix socket",
            socket_path.display()
        )));
    }

    let (tx, rx) = async_channel::bounded(16);
    let shutdown = Arc::new(AtomicBool::new(false));
    let shutdown_thread = shutdown.clone();

    let thread = std::thread::Builder::new()
        .name("casier-ui-ipc".to_owned())
        .spawn(move || accept_loop(&listener, &shutdown_thread, &tx))
        .map_err(|err| BindError::Io(err.to_string()))?;

    let server = SingleInstanceServer {
        path: socket_path.to_path_buf(),
        dev: meta.dev(),
        ino: meta.ino(),
        shutdown,
        thread: Some(thread),
    };
    Ok((server, rx))
}

fn accept_loop(
    listener: &UnixListener,
    shutdown: &AtomicBool,
    tx: &async_channel::Sender<InstanceCommand>,
) {
    for incoming in listener.incoming() {
        if shutdown.load(Ordering::SeqCst) {
            break;
        }
        let Ok(mut stream) = incoming else {
            continue;
        };
        let _ = stream.set_read_timeout(Some(IPC_IO_TIMEOUT));
        let _ = stream.set_write_timeout(Some(IPC_IO_TIMEOUT));

        let mut line = String::new();
        let read_ok = {
            let mut reader = BufReader::new((&stream).take(MAX_COMMAND_BYTES));
            reader.read_line(&mut line).is_ok()
        };
        if !read_ok || line.trim().is_empty() {
            continue;
        }
        if let Ok(cmd) = serde_json::from_str::<InstanceCommand>(line.trim()) {
            let _ = tx.send_blocking(cmd);
            let _ = stream.write_all(ACK_LINE.as_bytes());
            let _ = stream.flush();
        }
    }
}

fn ensure_parent_dir(path: &Path) -> Result<(), BindError> {
    let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) else {
        return Ok(());
    };
    match fs::symlink_metadata(parent) {
        Ok(meta) => {
            if !meta.is_dir() {
                return Err(BindError::InvalidPath(format!(
                    "socket parent `{}` is not a directory",
                    parent.display()
                )));
            }
            Ok(())
        }
        Err(err) if err.kind() == ErrorKind::NotFound => DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(parent)
            .map_err(|e| BindError::Io(e.to_string())),
        Err(err) => Err(BindError::Io(err.to_string())),
    }
}

fn probe_and_clear_stale_socket(path: &Path) -> Result<(), BindError> {
    let meta = match fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(()),
        Err(err) => return Err(BindError::Io(err.to_string())),
    };

    if !meta.file_type().is_socket() {
        return Err(BindError::InvalidPath(format!(
            "refusing to remove non-socket path `{}`",
            path.display()
        )));
    }

    match UnixStream::connect(path) {
        Ok(_) => Err(BindError::AlreadyRunning),
        Err(err) if err.kind() == ErrorKind::ConnectionRefused => {
            let latest = match fs::symlink_metadata(path) {
                Ok(m) => m,
                Err(e) if e.kind() == ErrorKind::NotFound => return Ok(()),
                Err(e) => return Err(BindError::Io(e.to_string())),
            };
            if !latest.file_type().is_socket() {
                return Err(BindError::InvalidPath(format!(
                    "path `{}` changed to non-socket during stale cleanup",
                    path.display()
                )));
            }
            match fs::remove_file(path) {
                Ok(()) => Ok(()),
                Err(e) if e.kind() == ErrorKind::NotFound => Ok(()),
                Err(e) => Err(BindError::Io(e.to_string())),
            }
        }
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(()),
        Err(err) => Err(BindError::Io(err.to_string())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use uuid::Uuid;

    fn temp_sock(tag: &str) -> (PathBuf, PathBuf) {
        let dir = std::env::temp_dir().join(format!("casier-ui-ipc-{tag}-{}", Uuid::now_v7()));
        fs::create_dir_all(&dir).expect("mkdir");
        let sock = dir.join("casier-ui.sock");
        (dir, sock)
    }

    #[test]
    fn instance_command_roundtrips_json() {
        let cmd = InstanceCommand::InspectItem("/home/user/Biblioteca/ref.png".to_owned());
        let encoded = serde_json::to_string(&cmd).expect("encode");
        let decoded: InstanceCommand = serde_json::from_str(&encoded).expect("decode");
        assert_eq!(decoded, cmd);
    }

    #[test]
    fn socket_path_prefers_xdg_runtime_dir() {
        let p = default_ui_socket_path_with_lookup(|k| {
            (k == "XDG_RUNTIME_DIR").then(|| "/run/user/1000".to_owned())
        });
        assert_eq!(p, PathBuf::from("/run/user/1000/casier-ui.sock"));
    }

    #[test]
    fn primary_binds_0600_handoffs_commands_and_cleans_socket_on_drop() {
        let (dir, sock) = temp_sock("handoff");

        assert!(
            !try_handoff_to_running(&sock, &InstanceCommand::Focus).expect("probe missing"),
            "missing socket must report no running instance"
        );

        let (server, rx) = bind_single_instance(&sock).expect("bind primary");
        let mode = fs::symlink_metadata(&sock).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);

        // Second bind must fail with AlreadyRunning.
        assert_eq!(
            bind_single_instance(&sock).err(),
            Some(BindError::AlreadyRunning)
        );

        // Handoff Focus + InspectItem succeed with ACK.
        assert!(try_handoff_to_running(&sock, &InstanceCommand::Focus).expect("handoff focus"));
        assert!(
            try_handoff_to_running(
                &sock,
                &InstanceCommand::InspectItem("/home/user/Biblioteca/ref.png".to_owned())
            )
            .expect("handoff inspect")
        );

        assert_eq!(rx.recv_blocking().unwrap(), InstanceCommand::Focus);
        assert_eq!(
            rx.recv_blocking().unwrap(),
            InstanceCommand::InspectItem("/home/user/Biblioteca/ref.png".to_owned())
        );

        drop(server);
        assert!(!sock.exists(), "socket must be unlinked cleanly on drop");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn stale_socket_is_rebound_and_regular_file_is_never_unlinked() {
        let (dir, sock) = temp_sock("stale");

        // Create an orphaned dead socket (bind + drop listener without unlinking).
        {
            let _dead = UnixListener::bind(&sock).expect("bind dead");
        }
        assert!(sock.exists());

        // Handoff sees ConnectionRefused -> Ok(false).
        assert!(!try_handoff_to_running(&sock, &InstanceCommand::Focus).expect("probe stale"));

        // Primary cleanly removes stale socket and binds.
        let (server, _rx) = bind_single_instance(&sock).expect("rebind stale");
        drop(server);

        // Regular file at socket path is NEVER unlinked!
        fs::write(&sock, b"keep-me").expect("write regular file");
        assert!(matches!(
            bind_single_instance(&sock),
            Err(BindError::InvalidPath(_))
        ));
        assert_eq!(fs::read(&sock).unwrap(), b"keep-me");
        let _ = fs::remove_dir_all(&dir);
    }
}
