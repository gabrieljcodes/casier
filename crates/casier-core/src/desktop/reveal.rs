//! Pure-Rust D-Bus file manager reveal (`org.freedesktop.FileManager1.ShowItems`).
//!
//! Gracefully returns [`RevealOutcome::Unavailable`] in headless environments
//! or when no `FileManager1` service is reachable on the session bus.

use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use crate::desktop::uri::path_to_file_uri;
use crate::error::CoreResult;

const FILE_MANAGER_DEST: &str = "org.freedesktop.FileManager1";
const FILE_MANAGER_PATH: &str = "/org/freedesktop/FileManager1";
const FILE_MANAGER_IFACE: &str = "org.freedesktop.FileManager1";

/// Outcome of attempting to highlight a file inside the desktop file manager.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RevealOutcome {
    /// `FileManager1.ShowItems` succeeded.
    Shown {
        /// Canonical or absolute path passed to the file manager.
        path: PathBuf,
        /// RFC 3986 `file://` URI sent over D-Bus.
        uri: String,
    },
    /// Session D-Bus or `FileManager1` service was unavailable.
    Unavailable {
        /// Absolute path that callers can print as fallback.
        path: PathBuf,
        /// Human-readable reason explaining why reveal was unavailable.
        reason: String,
    },
}

/// Boxed future returned by [`FileRevealer::reveal`].
pub type RevealFuture<'a> = Pin<Box<dyn Future<Output = CoreResult<RevealOutcome>> + Send + 'a>>;

/// Desktop file-manager reveal abstraction enabling headless offline testing.
pub trait FileRevealer: Send + Sync {
    /// Highlights `path` inside the user's file manager.
    fn reveal<'a>(&'a self, path: &'a Path) -> RevealFuture<'a>;
}

/// Production [`FileRevealer`] calling `org.freedesktop.FileManager1.ShowItems`
/// over the session bus via pure-Rust `zbus` 5.
#[derive(Debug, Default, Clone, Copy)]
pub struct ZbusFileRevealer;

impl ZbusFileRevealer {
    /// Creates a new `zbus`-backed file revealer.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl FileRevealer for ZbusFileRevealer {
    fn reveal<'a>(&'a self, path: &'a Path) -> RevealFuture<'a> {
        Box::pin(async move {
            let uri = path_to_file_uri(path)?;
            let conn = match zbus::Connection::session().await {
                Ok(conn) => conn,
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        path = %path.display(),
                        "FileManager1 reveal skipped: session D-Bus unavailable"
                    );
                    return Ok(RevealOutcome::Unavailable {
                        path: path.to_path_buf(),
                        reason: format!("session D-Bus unavailable: {err}"),
                    });
                }
            };

            let uris = vec![uri.as_str()];
            let startup_id = "";
            match conn
                .call_method(
                    Some(FILE_MANAGER_DEST),
                    FILE_MANAGER_PATH,
                    Some(FILE_MANAGER_IFACE),
                    "ShowItems",
                    &(uris, startup_id),
                )
                .await
            {
                Ok(_) => Ok(RevealOutcome::Shown {
                    path: path.to_path_buf(),
                    uri,
                }),
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        path = %path.display(),
                        "FileManager1 ShowItems call failed"
                    );
                    Ok(RevealOutcome::Unavailable {
                        path: path.to_path_buf(),
                        reason: format!("org.freedesktop.FileManager1.ShowItems failed: {err}"),
                    })
                }
            }
        })
    }
}

/// Deterministic in-memory [`FileRevealer`] for offline tests.
#[derive(Debug, Clone)]
pub struct MockFileRevealer {
    available: Arc<AtomicBool>,
    revealed: Arc<Mutex<Vec<(PathBuf, String)>>>,
    unavailable_reason: String,
}

impl Default for MockFileRevealer {
    fn default() -> Self {
        Self::new()
    }
}

impl MockFileRevealer {
    /// Creates a mock revealer that succeeds and records every `(path, uri)`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            available: Arc::new(AtomicBool::new(true)),
            revealed: Arc::new(Mutex::new(Vec::new())),
            unavailable_reason: "headless session bus unavailable".to_owned(),
        }
    }

    /// Creates a mock revealer simulating a headless environment.
    #[must_use]
    pub fn unavailable(reason: impl Into<String>) -> Self {
        Self {
            available: Arc::new(AtomicBool::new(false)),
            revealed: Arc::new(Mutex::new(Vec::new())),
            unavailable_reason: reason.into(),
        }
    }

    /// Toggles whether subsequent `reveal` calls succeed.
    pub fn set_available(&self, available: bool) {
        self.available.store(available, Ordering::SeqCst);
    }

    /// Returns all `(path, uri)` calls that returned [`RevealOutcome::Shown`].
    #[must_use]
    pub fn revealed(&self) -> Vec<(PathBuf, String)> {
        self.revealed
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl FileRevealer for MockFileRevealer {
    fn reveal<'a>(&'a self, path: &'a Path) -> RevealFuture<'a> {
        Box::pin(async move {
            let uri = path_to_file_uri(path)?;
            if !self.available.load(Ordering::SeqCst) {
                return Ok(RevealOutcome::Unavailable {
                    path: path.to_path_buf(),
                    reason: self.unavailable_reason.clone(),
                });
            }
            self.revealed
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push((path.to_path_buf(), uri.clone()));
            Ok(RevealOutcome::Shown {
                path: path.to_path_buf(),
                uri,
            })
        })
    }
}
