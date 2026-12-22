//! Thin-client desktop integration (`org.freedesktop.FileManager1.ShowItems` via `zbus 5`
//! and RFC 3986 `file://` URI encoding) with zero `casier-core` dependencies.
//!
//! Always executed on [`crate::bridge::DaemonBridge`]'s Tokio runtime so `zbus` never panics
//! with `no reactor running` on GPUI's executor.

use std::fmt::Write as _;
use std::future::Future;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use casier_protocol::ItemDetail;

const FILE_MANAGER_DEST: &str = "org.freedesktop.FileManager1";
const FILE_MANAGER_PATH: &str = "/org/freedesktop/FileManager1";
const FILE_MANAGER_IFACE: &str = "org.freedesktop.FileManager1";

/// Converts an absolute Unix filesystem path into an RFC 3986 `file://` URI,
/// percent-encoding spaces, UTF-8 bytes (`Referências Visuais`), `#`, `?`, `%`, etc.
pub fn path_to_file_uri(path: &Path) -> Result<String, String> {
    if !path.is_absolute() {
        return Err(format!(
            "cannot build file:// URI for relative path `{}`",
            path.display()
        ));
    }
    let bytes = path.as_os_str().as_bytes();
    let mut out = String::with_capacity(7 + bytes.len() * 2);
    out.push_str("file://");
    for &b in bytes {
        if b == b'/' || b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(char::from(b));
        } else {
            let _ = write!(out, "%{b:02X}");
        }
    }
    Ok(out)
}

/// Selects the best local path to reveal for an [`ItemDetail`]
/// (`file.current_path` → `item.mirror_md_path` → `event.ics_path`).
#[must_use]
pub fn select_reveal_path(detail: &ItemDetail) -> Option<PathBuf> {
    if let Some(ref file) = detail.file
        && !file.current_path.trim().is_empty()
    {
        return Some(PathBuf::from(&file.current_path));
    }
    if let Some(ref mirror) = detail.item.mirror_md_path
        && !mirror.trim().is_empty()
    {
        return Some(PathBuf::from(mirror));
    }
    if let Some(ref event) = detail.event
        && let Some(ref ics) = event.ics_path
        && !ics.trim().is_empty()
    {
        return Some(PathBuf::from(ics));
    }
    None
}

/// Outcome of requesting the desktop file manager to highlight a local file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RevealOutcome {
    /// `org.freedesktop.FileManager1.ShowItems` succeeded.
    Shown { path: PathBuf, uri: String },
    /// Session D-Bus or `FileManager1` was unavailable (graceful degradation).
    Unavailable { path: PathBuf, reason: String },
}

/// Boxed future returned by [`FileRevealer::reveal`].
pub type RevealFuture<'a> = Pin<Box<dyn Future<Output = Result<RevealOutcome, String>> + Send + 'a>>;

/// Mockable desktop file-manager reveal abstraction.
pub trait FileRevealer: Send + Sync {
    /// Highlights `path` inside the desktop file manager (e.g. Thunar).
    fn reveal<'a>(&'a self, path: &'a Path) -> RevealFuture<'a>;
}

/// Production [`FileRevealer`] invoking `org.freedesktop.FileManager1.ShowItems` via `zbus 5`.
#[derive(Debug, Default, Clone, Copy)]
pub struct ZbusFileRevealer;

impl FileRevealer for ZbusFileRevealer {
    fn reveal<'a>(&'a self, path: &'a Path) -> RevealFuture<'a> {
        Box::pin(async move {
            let uri = path_to_file_uri(path)?;
            let conn = match zbus::Connection::session().await {
                Ok(c) => c,
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        path = %path.display(),
                        "FileManager1 reveal unavailable: session D-Bus connection failed"
                    );
                    return Ok(RevealOutcome::Unavailable {
                        path: path.to_path_buf(),
                        reason: format!("D-Bus de sessão indisponível: {err}"),
                    });
                }
            };

            let uris = vec![uri.as_str()];
            match conn
                .call_method(
                    Some(FILE_MANAGER_DEST),
                    FILE_MANAGER_PATH,
                    Some(FILE_MANAGER_IFACE),
                    "ShowItems",
                    &(uris, ""),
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
                        "org.freedesktop.FileManager1.ShowItems call failed"
                    );
                    Ok(RevealOutcome::Unavailable {
                        path: path.to_path_buf(),
                        reason: format!("FileManager1.ShowItems falhou: {err}"),
                    })
                }
            }
        })
    }
}

/// Deterministic offline [`FileRevealer`] for unit and headless UI tests.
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
    /// Creates an available mock revealer that records every `(path, uri)` call.
    #[must_use]
    pub fn new() -> Self {
        Self {
            available: Arc::new(AtomicBool::new(true)),
            revealed: Arc::new(Mutex::new(Vec::new())),
            unavailable_reason: "headless session bus unavailable".to_owned(),
        }
    }

    /// Creates a mock revealer simulating a headless environment without D-Bus.
    #[must_use]
    pub fn unavailable(reason: impl Into<String>) -> Self {
        Self {
            available: Arc::new(AtomicBool::new(false)),
            revealed: Arc::new(Mutex::new(Vec::new())),
            unavailable_reason: reason.into(),
        }
    }

    /// Returns all recorded `(path, uri)` pairs that succeeded.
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn path_to_file_uri_encodes_rfc3986_spaces_utf8_and_reserved_chars() {
        let p = Path::new("/home/baka/Biblioteca/Referências Visuais/foto #1?v=100%.png");
        let uri = path_to_file_uri(p).expect("encode uri");
        assert_eq!(
            uri,
            "file:///home/baka/Biblioteca/Refer%C3%AAncias%20Visuais/foto%20%231%3Fv%3D100%25.png"
        );
        assert!(path_to_file_uri(Path::new("relative/file.png")).is_err());
    }

    #[test]
    fn mock_revealer_handles_shown_and_headless_unavailable() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let mock = MockFileRevealer::new();
        let path = Path::new("/home/baka/Biblioteca/Referências Visuais/ref.png");

        let shown = rt.block_on(mock.reveal(path)).expect("reveal");
        assert!(matches!(shown, RevealOutcome::Shown { .. }));
        assert_eq!(mock.revealed().len(), 1);
        assert!(mock.revealed()[0].1.contains("Refer%C3%AAncias%20Visuais"));

        let offline = MockFileRevealer::unavailable("no dbus");
        let res = rt.block_on(offline.reveal(path)).expect("reveal offline");
        assert_eq!(
            res,
            RevealOutcome::Unavailable {
                path: path.to_path_buf(),
                reason: "no dbus".to_owned()
            }
        );
    }
}
