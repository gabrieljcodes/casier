use casier_protocol::error::ProtocolError;
use thiserror::Error;

/// Error type returned by `casier-core` storage and repository operations.
#[derive(Debug, Error)]
pub enum CoreError {
    /// Underlying SQLite failure.
    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),

    /// Requested record was not found.
    #[error("not found: {0}")]
    NotFound(String),

    /// Uniqueness, state-transition, or concurrency conflict.
    #[error("conflict: {0}")]
    Conflict(String),

    /// Invalid input or corrupted persisted field.
    #[error("invalid input: {0}")]
    InvalidInput(String),

    /// JSON serialization or deserialization failure.
    #[error("serialization error: {0}")]
    Serialization(#[from] serde_json::Error),

    /// Error propagated from `casier-protocol`.
    #[error("protocol error: {0}")]
    Protocol(#[from] ProtocolError),

    /// Filesystem or directory creation failure.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

/// Convenience result alias for `casier-core`.
pub type CoreResult<T> = Result<T, CoreError>;
