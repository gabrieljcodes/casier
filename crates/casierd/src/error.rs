use std::path::PathBuf;

use casier_core::CoreError;
use casier_protocol::ProtocolError;
use thiserror::Error;

/// Errors produced during `casierd` startup, socket binding, auth setup, or runtime.
#[derive(Debug, Error)]
pub enum DaemonError {
    /// Another live `casierd` instance is already listening on the Unix socket.
    #[error("casierd is already running at socket `{0}`")]
    AlreadyRunning(PathBuf),

    /// Configured socket path exists as a non-socket file or is otherwise invalid.
    #[error("invalid unix socket path `{path}`: {reason}")]
    SocketPathInvalid { path: PathBuf, reason: String },

    /// Configuration loading, expansion, or semantic error.
    #[error("configuration error: {0}")]
    Config(String),

    /// Storage, filesystem pipeline, or watcher error from `casier-core`.
    #[error("core error: {0}")]
    Core(#[from] CoreError),

    /// Protocol parsing or validation error from `casier-protocol`.
    #[error("protocol error: {0}")]
    Protocol(#[from] ProtocolError),

    /// Underlying OS/filesystem I/O error.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    /// Optional loopback HTTP listener was enabled without valid bearer auth token setup.
    #[error("http bearer authentication required: {0}")]
    HttpAuthRequired(String),
}
