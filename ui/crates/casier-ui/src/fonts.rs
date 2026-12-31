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

/// Discovers `.ttf`, `.otf`, and `.ttc` font files recursively under `roots`,
/// pruning redundant multi-face TTC collections, unused `JetBrainsMonoNL` variants,
/// duplicate `.otf` weights when `.ttf` exists, and unused `JetBrainsMono` weights.
pub fn collect_font_files(roots: &[PathBuf]) -> Vec<PathBuf> {
    let mut files = Vec::new();
    for root in roots {
        walk_font_dir(root, &mut files);
    }
    files.sort();
    prune_redundant_font_files(files)
}

fn prune_redundant_font_files(files: Vec<PathBuf>) -> Vec<PathBuf> {
    const KEEP_JETBRAINS_STEMS: &[&str] = &[
        "jetbrainsmono-regular",
        "jetbrainsmono-medium",
        "jetbrainsmono-semibold",
        "jetbrainsmono-bold",
        "jetbrainsmono-italic",
        "jetbrainsmono-bolditalic",
    ];

    let has_inter_variable = files.iter().any(|p| {
        p.file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.eq_ignore_ascii_case("intervariable.ttf"))
    });
    let has_standard_jetbrains = files.iter().any(|p| {
        p.file_stem()
            .and_then(|s| s.to_str())
            .is_some_and(|s| s.to_ascii_lowercase().starts_with("jetbrainsmono-"))
    });
    let has_jetbrains_regular = files.iter().any(|p| {
        p.file_stem()
            .and_then(|s| s.to_str())
            .is_some_and(|s| s.eq_ignore_ascii_case("jetbrainsmono-regular"))
    });

    let mut by_stem: std::collections::BTreeMap<String, PathBuf> =
        std::collections::BTreeMap::new();
    for path in files {
        let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        let name_lower = file_name.to_ascii_lowercase();
        let stem_lower = stem.to_ascii_lowercase();

        if has_inter_variable && (name_lower == "inter.ttc" || stem_lower.starts_with("inter-")) {
            continue;
        }
        if has_standard_jetbrains && stem_lower.starts_with("jetbrainsmononl-") {
            continue;
        }
        if has_jetbrains_regular
            && stem_lower.starts_with("jetbrainsmono-")
            && !KEEP_JETBRAINS_STEMS.contains(&stem_lower.as_str())
        {
            continue;
        }

        let is_ttf = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("ttf"));
        match by_stem.get(&stem_lower) {
            Some(existing) => {
                let existing_is_ttf = existing
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("ttf"));
                if is_ttf && !existing_is_ttf {
                    by_stem.insert(stem_lower, path);
                }
            }
            None => {
                by_stem.insert(stem_lower, path);
            }
        }
    }

    let mut out: Vec<PathBuf> = by_stem.into_values().collect();
    out.sort();
    out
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

    #[test]
    fn prunes_ttc_nl_otf_duplicates_and_unused_jetbrains_weights() {
        let dir =
            std::env::temp_dir().join(format!("casier-ui-fonts-prune-{}", uuid::Uuid::now_v7()));
        let ttf = dir.join("truetype");
        let otf = dir.join("opentype");
        fs::create_dir_all(&ttf).expect("create ttf dir");
        fs::create_dir_all(&otf).expect("create otf dir");
        for name in [
            "Inter.ttc",
            "InterVariable.ttf",
            "InterVariable-Italic.ttf",
            "JetBrainsMono-Regular.ttf",
            "JetBrainsMonoNL-Regular.ttf",
            "JetBrainsMono-Bold.ttf",
            "JetBrainsMono-Thin.ttf",
        ] {
            fs::write(ttf.join(name), b"fake").unwrap();
        }
        fs::write(otf.join("JetBrainsMono-Regular.otf"), b"fake").unwrap();

        let found = collect_font_files(std::slice::from_ref(&dir));
        let names: Vec<String> = found
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            names,
            vec![
                "InterVariable-Italic.ttf",
                "InterVariable.ttf",
                "JetBrainsMono-Bold.ttf",
                "JetBrainsMono-Regular.ttf",
            ]
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
