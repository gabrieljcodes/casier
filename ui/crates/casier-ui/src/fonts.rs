//! Runtime font discovery & registration for `casier-ui` without committing binary `.ttf` assets.
//!
//! Reads font directories from `CASIER_UI_FONTS_DIR` (colon-separated, populated by `flake.nix`
//! `devShells.ui` and `wrapProgram` in the packaged binary) and registers `.ttf`/`.otf` faces
//! with GPUI's text system, falling back gracefully to system `fontconfig` when unset.

use std::borrow::Cow;
use std::fs;
use std::path::{Path, PathBuf};

/// Environment variable pointing to Nix-provided font directories (`Inter`, `JetBrains Mono`).
pub const FONTS_DIR_ENV: &str = "CASIER_UI_FONTS_DIR";

/// Summary of runtime font loading.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FontLoadReport {
    /// Directories scanned from `CASIER_UI_FONTS_DIR`.
    pub scanned_dirs: Vec<PathBuf>,
    /// Number of font files successfully read and passed to GPUI.
    pub files_loaded: usize,
}

/// Discovers `.ttf` and `.otf` font files recursively under `roots`.
pub fn collect_font_files(roots: &[PathBuf]) -> Vec<PathBuf> {
    let mut files = Vec::new();
    for root in roots {
        walk_font_dir(root, &mut files);
    }
    files.sort();
    files
}

fn walk_font_dir(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(meta) = fs::metadata(&path) else {
            continue;
        };
        if meta.is_dir() {
            walk_font_dir(&path, out);
        } else if meta.is_file() && is_supported_font(&path) {
            out.push(path);
        }
    }
}

fn is_supported_font(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    ext.eq_ignore_ascii_case("ttf")
        || ext.eq_ignore_ascii_case("otf")
        || ext.eq_ignore_ascii_case("ttc")
}

/// Parses colon-separated directory paths from `CASIER_UI_FONTS_DIR`.
pub fn configured_font_dirs() -> Vec<PathBuf> {
    let Ok(raw) = std::env::var(FONTS_DIR_ENV) else {
        return Vec::new();
    };
    std::env::split_paths(&raw)
        .filter(|p| !p.as_os_str().is_empty())
        .collect()
}

/// Loads all font files from `CASIER_UI_FONTS_DIR` into GPUI's [`gpui::TextSystem`].
///
/// Never fails hard if the directory is unset or unreadable — falls back cleanly to system fonts.
pub fn register_runtime_fonts(cx: &gpui::App) -> FontLoadReport {
    let dirs = configured_font_dirs();
    if dirs.is_empty() {
        return FontLoadReport::default();
    }

    let font_paths = collect_font_files(&dirs);
    let mut payloads: Vec<Cow<'static, [u8]>> = Vec::with_capacity(font_paths.len());
    for path in &font_paths {
        match fs::read(path) {
            Ok(bytes) => payloads.push(Cow::Owned(bytes)),
            Err(err) => {
                tracing::warn!(path = %path.display(), error = %err, "failed to read font file");
            }
        }
    }

    let files_loaded = payloads.len();
    if !payloads.is_empty()
        && let Err(err) = cx.text_system().add_fonts(payloads)
    {
        tracing::warn!(error = %err, "gpui failed to register runtime fonts; falling back to system fontconfig");
        return FontLoadReport {
            scanned_dirs: dirs,
            files_loaded: 0,
        };
    }

    FontLoadReport {
        scanned_dirs: dirs,
        files_loaded,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collects_only_ttf_and_otf_recursively() {
        let dir = std::env::temp_dir().join(format!("casier-ui-fonts-test-{}", uuid::Uuid::now_v7()));
        let nested = dir.join("truetype/inter");
        fs::create_dir_all(&nested).expect("create temp dirs");
        fs::write(nested.join("Inter-Regular.ttf"), b"fake").unwrap();
        fs::write(nested.join("JetBrainsMono.otf"), b"fake").unwrap();
        fs::write(nested.join("README.txt"), b"ignore").unwrap();
        fs::write(nested.join("web.woff2"), b"ignore").unwrap();

        let found = collect_font_files(std::slice::from_ref(&dir));
        assert_eq!(found.len(), 2);
        assert!(found[0].ends_with("Inter-Regular.ttf"));
        assert!(found[1].ends_with("JetBrainsMono.otf"));

        let _ = fs::remove_dir_all(&dir);
    }
}
