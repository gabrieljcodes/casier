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

/// Returns whether `path` has a visual image extension accepted by `POST /v1/search/similar-file`.
#[must_use]
pub fn is_similar_file_compatible(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| {
            matches!(
                ext.to_ascii_lowercase().as_str(),
                "png" | "jpg" | "jpeg" | "webp" | "gif" | "bmp" | "tif" | "tiff" | "avif" | "ico"
            )
        })
}

/// Action plan computed for an inbound `ExternalPaths` drop onto Omni-Search or Grid.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DropPlan {
    /// Drop onto Omni-Search with a single compatible image -> `POST /v1/search/similar-file`.
    SearchSimilarFile(PathBuf),
    /// Drop onto Grid/window with one or more regular files -> `POST /v1/ingest`.
    IngestFiles {
        files: Vec<PathBuf>,
        ignored_dirs: usize,
    },
    /// Drop rejected with an explanatory PT-BR message for toast feedback.
    Ignored { reason: String },
}

/// Classifies an inbound drop onto the Omni-Search drop target.
#[must_use]
pub fn classify_search_drop(paths: &[PathBuf]) -> DropPlan {
    if paths.is_empty() {
        return DropPlan::Ignored {
            reason: "Nenhum arquivo detectado no drop.".to_owned(),
        };
    }
    if paths.len() > 1 {
        return DropPlan::Ignored {
            reason: "Arraste apenas 1 imagem sobre a busca para buscar similares.".to_owned(),
        };
    }
    let path = &paths[0];
    if !path.is_file() {
        return DropPlan::Ignored {
            reason: "Pastas não são aceitas na busca por similaridade.".to_owned(),
        };
    }
    if !is_similar_file_compatible(path) {
        return DropPlan::Ignored {
            reason: "Formato não suportado para busca visual por arquivo (use PNG/JPG/WebP)."
                .to_owned(),
        };
    }
    DropPlan::SearchSimilarFile(path.clone())
}

/// Classifies an inbound drop onto the main Grid/window ingest target.
#[must_use]
pub fn classify_grid_drop(paths: &[PathBuf]) -> DropPlan {
    if paths.is_empty() {
        return DropPlan::Ignored {
            reason: "Nenhum arquivo detectado no drop.".to_owned(),
        };
    }
    let mut files = Vec::new();
    let mut ignored_dirs = 0_usize;
    for path in paths {
        if path.is_file() {
            files.push(path.clone());
        } else {
            ignored_dirs += 1;
        }
    }
    if files.is_empty() {
        return DropPlan::Ignored {
            reason: format!(
                "Pastas ignoradas no drop ({ignored_dirs}): arraste arquivos regulares para ingerir."
            ),
        };
    }
    DropPlan::IngestFiles {
        files,
        ignored_dirs,
    }
}

/// Clipboard copy payload computed for `Ctrl+Shift+C`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClipboardSelection {
    /// Text placed in the system clipboard (`file://` RFC 3986 URI, URL, or fallback title).
    pub text: String,
    /// Human-readable toast confirmation label.
    pub label: &'static str,
}

/// Selects the best clipboard value for `Ctrl+Shift+C` (`file://` RFC 3986 URI for local files,
/// `origin_url` for links, `file://` URI for `mirror_md_path`, or fallback title).
#[must_use]
pub fn select_clipboard_value(
    file_path: Option<&str>,
    origin_url: Option<&str>,
    mirror_md_path: Option<&str>,
    title: &str,
) -> Option<ClipboardSelection> {
    if let Some(p) = file_path.map(str::trim).filter(|s| !s.is_empty()) {
        if let Ok(uri) = path_to_file_uri(Path::new(p)) {
            return Some(ClipboardSelection {
                text: uri,
                label: "URI file:// copiada",
            });
        }
        return Some(ClipboardSelection {
            text: p.to_owned(),
            label: "Caminho copiado",
        });
    }
    if let Some(url) = origin_url.map(str::trim).filter(|s| !s.is_empty()) {
        return Some(ClipboardSelection {
            text: url.to_owned(),
            label: "URL copiada",
        });
    }
    if let Some(mirror) = mirror_md_path.map(str::trim).filter(|s| !s.is_empty())
        && let Ok(uri) = path_to_file_uri(Path::new(mirror))
    {
        return Some(ClipboardSelection {
            text: uri,
            label: "URI file:// do espelho copiada",
        });
    }
    let trimmed = title.trim();
    if !trimmed.is_empty() {
        return Some(ClipboardSelection {
            text: trimmed.to_owned(),
            label: "Título copiado",
        });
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

    #[test]
    fn inbound_drop_classification_and_clipboard_selection_work() {
        let dir = std::env::temp_dir().join(format!("casier-drop-test-{}", uuid::Uuid::now_v7()));
        let sub = dir.join("subdir");
        std::fs::create_dir_all(&sub).unwrap();
        let img = dir.join("Ref Visual #1.png");
        let txt = dir.join("nota.txt");
        std::fs::write(&img, b"fake").unwrap();
        std::fs::write(&txt, b"hello").unwrap();

        // Omni-Search drop: 1 image -> SearchSimilarFile; text/multi/dir -> Ignored.
        assert_eq!(
            classify_search_drop(std::slice::from_ref(&img)),
            DropPlan::SearchSimilarFile(img.clone())
        );
        assert!(matches!(
            classify_search_drop(std::slice::from_ref(&txt)),
            DropPlan::Ignored { .. }
        ));
        assert!(matches!(
            classify_search_drop(&[img.clone(), txt.clone()]),
            DropPlan::Ignored { .. }
        ));
        assert!(matches!(
            classify_search_drop(std::slice::from_ref(&sub)),
            DropPlan::Ignored { .. }
        ));

        // Grid drop: mixes regular files and directories -> ingests regular files, reports ignored_dirs.
        assert_eq!(
            classify_grid_drop(&[img.clone(), sub.clone(), txt.clone()]),
            DropPlan::IngestFiles {
                files: vec![img.clone(), txt],
                ignored_dirs: 1,
            }
        );
        assert!(matches!(
            classify_grid_drop(std::slice::from_ref(&sub)),
            DropPlan::Ignored { .. }
        ));

        // Ctrl+Shift+C clipboard value prefers RFC 3986 file:// URI, then origin_url.
        let file_sel = select_clipboard_value(
            Some("/home/baka/Biblioteca/Referências Visuais/Ref #1.png"),
            Some("https://example.com"),
            None,
            "Ref",
        )
        .expect("file clipboard");
        assert_eq!(
            file_sel.text,
            "file:///home/baka/Biblioteca/Refer%C3%AAncias%20Visuais/Ref%20%231.png"
        );
        let link_sel = select_clipboard_value(None, Some("https://zed.dev"), None, "Zed")
            .expect("link clipboard");
        assert_eq!(link_sel.text, "https://zed.dev");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
