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

/// Selects the best target (local path or URL) to open via `xdg-open` for an [`ItemDetail`].
#[must_use]
pub fn select_open_target(detail: &ItemDetail) -> Option<String> {
    if let Some(ref file) = detail.file
        && !file.current_path.trim().is_empty()
    {
        return Some(file.current_path.clone());
    }
    if let Some(ref url) = detail.item.origin_url
        && !url.trim().is_empty()
    {
        return Some(url.clone());
    }
    if let Some(ref mirror) = detail.item.mirror_md_path
        && !mirror.trim().is_empty()
    {
        return Some(mirror.clone());
    }
    if let Some(ref event) = detail.event
        && let Some(ref ics) = event.ics_path
        && !ics.trim().is_empty()
    {
        return Some(ics.clone());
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

/// Outcome of opening a local file or URL in the user's default desktop application (`xdg-open`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OpenOutcome {
    /// Detached `xdg-open` process launched cleanly.
    Launched { target: String },
    /// `xdg-open` was unavailable or failed to spawn (graceful degradation).
    Unavailable { target: String, reason: String },
}

/// Boxed future returned by [`FileOpener::open`].
pub type OpenFuture<'a> = Pin<Box<dyn Future<Output = Result<OpenOutcome, String>> + Send + 'a>>;

/// Mockable desktop external-app launcher abstraction (`xdg-open`).
pub trait FileOpener: Send + Sync {
    /// Opens `target` (absolute file path or `http(s)://` URL) in the default desktop app.
    fn open<'a>(&'a self, target: &'a str) -> OpenFuture<'a>;
}

/// Production [`FileOpener`] spawning detached `xdg-open` with null stdio so players/browsers
/// never block `casier-ui`.
#[derive(Debug, Default, Clone, Copy)]
pub struct XdgFileOpener;

impl FileOpener for XdgFileOpener {
    fn open<'a>(&'a self, target: &'a str) -> OpenFuture<'a> {
        let target = target.trim().to_owned();
        Box::pin(async move {
            if target.is_empty() {
                return Err("destino vazio para abrir no app padrão".to_owned());
            }
            match std::process::Command::new("xdg-open")
                .arg(&target)
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .spawn()
            {
                Ok(_) => Ok(OpenOutcome::Launched { target }),
                Err(err) => {
                    tracing::warn!(error = %err, target = %target, "xdg-open failed");
                    Ok(OpenOutcome::Unavailable {
                        target,
                        reason: format!("xdg-open indisponível: {err}"),
                    })
                }
            }
        })
    }
}

/// Deterministic offline [`FileOpener`] for unit and headless UI tests.
#[derive(Debug, Clone)]
pub struct MockFileOpener {
    available: Arc<AtomicBool>,
    opened: Arc<Mutex<Vec<String>>>,
    unavailable_reason: String,
}

impl Default for MockFileOpener {
    fn default() -> Self {
        Self::new()
    }
}

impl MockFileOpener {
    /// Creates an available mock opener recording every launched target.
    #[must_use]
    pub fn new() -> Self {
        Self {
            available: Arc::new(AtomicBool::new(true)),
            opened: Arc::new(Mutex::new(Vec::new())),
            unavailable_reason: "xdg-open unavailable in headless test".to_owned(),
        }
    }

    /// Creates a mock opener simulating missing `xdg-open`.
    #[must_use]
    pub fn unavailable(reason: impl Into<String>) -> Self {
        Self {
            available: Arc::new(AtomicBool::new(false)),
            opened: Arc::new(Mutex::new(Vec::new())),
            unavailable_reason: reason.into(),
        }
    }

    /// Returns all recorded targets launched via [`FileOpener::open`].
    #[must_use]
    pub fn opened(&self) -> Vec<String> {
        self.opened
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl FileOpener for MockFileOpener {
    fn open<'a>(&'a self, target: &'a str) -> OpenFuture<'a> {
        let target = target.trim().to_owned();
        Box::pin(async move {
            if target.is_empty() {
                return Err("empty target".to_owned());
            }
            if !self.available.load(Ordering::SeqCst) {
                return Ok(OpenOutcome::Unavailable {
                    target,
                    reason: self.unavailable_reason.clone(),
                });
            }
            self.opened
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(target.clone());
            Ok(OpenOutcome::Launched { target })
        })
    }
}

/// Formats one or more local filesystem paths as an RFC 2483 `text/uri-list` payload (`\r\n`).
#[must_use]
pub fn paths_to_uri_list(paths: &[PathBuf]) -> Option<String> {
    let mut lines = Vec::with_capacity(paths.len());
    for p in paths {
        if let Ok(uri) = path_to_file_uri(p) {
            lines.push(uri);
        }
    }
    if lines.is_empty() {
        None
    } else {
        let mut payload = lines.join("\r\n");
        payload.push_str("\r\n");
        Some(payload)
    }
}

/// Outcome of copying real files to the Wayland clipboard as `text/uri-list`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UriCopyOutcome {
    /// `wl-copy --type text/uri-list` accepted the URI list cleanly.
    Copied { count: usize },
    /// `wl-copy` was unavailable (caller may fall back to plain GPUI text clipboard).
    Unavailable { reason: String },
}

/// Boxed future returned by [`UriClipboard::copy_files`].
pub type UriCopyFuture<'a> =
    Pin<Box<dyn Future<Output = Result<UriCopyOutcome, String>> + Send + 'a>>;

/// Mockable Wayland `text/uri-list` file clipboard abstraction (`Ctrl+C`).
pub trait UriClipboard: Send + Sync {
    /// Copies `paths` as a real `text/uri-list` clipboard entry so browsers/Discord/Thunar accept `Ctrl+V`.
    fn copy_files(&self, paths: Vec<PathBuf>) -> UriCopyFuture<'_>;
}

/// Production [`UriClipboard`] invoking non-blocking `wl-copy --type text/uri-list`.
///
/// Spawns `wl-copy`, writes the RFC 2483 `file://` URI list into its stdin, and closes stdin
/// without waiting for `wl-copy` to exit (since `wl-copy` stays resident in the background to
/// serve Wayland paste requests until another app owns the selection).
#[derive(Debug, Default, Clone, Copy)]
pub struct WlCopyUriClipboard;

impl UriClipboard for WlCopyUriClipboard {
    fn copy_files(&self, paths: Vec<PathBuf>) -> UriCopyFuture<'_> {
        Box::pin(async move {
            let count = paths.len();
            let Some(uri_list) = paths_to_uri_list(&paths) else {
                return Err("no valid local paths to copy".to_owned());
            };
            tokio::task::spawn_blocking(move || {
                use std::io::Write;
                let mut child = match std::process::Command::new("wl-copy")
                    .args(["--type", "text/uri-list"])
                    .stdin(std::process::Stdio::piped())
                    .stdout(std::process::Stdio::null())
                    .stderr(std::process::Stdio::null())
                    .spawn()
                {
                    Ok(c) => c,
                    Err(err) => {
                        tracing::warn!(error = %err, "wl-copy unavailable; falling back");
                        return Ok(UriCopyOutcome::Unavailable {
                            reason: format!("wl-copy unavailable: {err}"),
                        });
                    }
                };
                if let Some(mut stdin) = child.stdin.take()
                    && let Err(err) = stdin.write_all(uri_list.as_bytes())
                {
                    return Err(format!("failed writing uri-list to wl-copy: {err}"));
                }
                // Intentionally do NOT wait() on wl-copy: Wayland clipboard daemonizes / serves
                // paste requests in the background until selection ownership changes.
                Ok(UriCopyOutcome::Copied { count })
            })
            .await
            .map_err(|err| format!("wl-copy task panicked: {err}"))?
        })
    }
}

/// Deterministic offline [`UriClipboard`] for unit and headless UI tests.
#[derive(Debug, Clone)]
pub struct MockUriClipboard {
    available: Arc<AtomicBool>,
    copied: Arc<Mutex<Vec<Vec<PathBuf>>>>,
}

impl Default for MockUriClipboard {
    fn default() -> Self {
        Self::new()
    }
}

impl MockUriClipboard {
    /// Creates an available mock URI clipboard recording every copied batch.
    #[must_use]
    pub fn new() -> Self {
        Self {
            available: Arc::new(AtomicBool::new(true)),
            copied: Arc::new(Mutex::new(Vec::new())),
        }
    }

    /// Creates a mock URI clipboard simulating missing `wl-copy`.
    #[must_use]
    pub fn unavailable() -> Self {
        Self {
            available: Arc::new(AtomicBool::new(false)),
            copied: Arc::new(Mutex::new(Vec::new())),
        }
    }

    /// Returns all recorded batches copied via [`UriClipboard::copy_files`].
    #[must_use]
    pub fn copied(&self) -> Vec<Vec<PathBuf>> {
        self.copied
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl UriClipboard for MockUriClipboard {
    fn copy_files(&self, paths: Vec<PathBuf>) -> UriCopyFuture<'_> {
        Box::pin(async move {
            if paths.is_empty() {
                return Err("empty paths".to_owned());
            }
            if !self.available.load(Ordering::SeqCst) {
                return Ok(UriCopyOutcome::Unavailable {
                    reason: "wl-copy unavailable in test".to_owned(),
                });
            }
            let count = paths.len();
            self.copied
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(paths);
            Ok(UriCopyOutcome::Copied { count })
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

    #[test]
    fn mock_file_opener_records_launches_and_handles_unavailable() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let mock = MockFileOpener::new();
        let res = rt
            .block_on(mock.open("/home/baka/Biblioteca/Vídeos & Clipes/clip.mp4"))
            .expect("open");
        assert!(matches!(res, OpenOutcome::Launched { .. }));
        assert_eq!(
            mock.opened(),
            vec!["/home/baka/Biblioteca/Vídeos & Clipes/clip.mp4".to_owned()]
        );

        let offline = MockFileOpener::unavailable("no xdg-open");
        let res = rt.block_on(offline.open("https://zed.dev")).expect("offline");
        assert_eq!(
            res,
            OpenOutcome::Unavailable {
                target: "https://zed.dev".to_owned(),
                reason: "no xdg-open".to_owned(),
            }
        );
    }
}
