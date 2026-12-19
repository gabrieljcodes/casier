use std::path::{Path, PathBuf};

use crate::error::CoreResult;

/// Sidecar extensions that move and undo atomically with their primary file.
pub const SIDECAR_EXTS: &[&str] = &[
    "srt", "vtt", "ass", "ssa", "sub", "idx", "xmp", "lrc", "nfo",
];

/// Returns `true` if `ext` (with or without leading `.`) is a recognized sidecar extension.
#[must_use]
pub fn is_sidecar_ext(ext: &str) -> bool {
    let normalized = ext.trim().trim_start_matches('.').to_ascii_lowercase();
    SIDECAR_EXTS.contains(&normalized.as_str())
}

/// Returns `true` if `path` has a recognized sidecar extension.
#[must_use]
pub fn is_sidecar_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(is_sidecar_ext)
}

/// Finds sidecar files residing alongside `primary_path` in the same directory.
///
/// Matches `<stem>.<ext>`, `<stem>.<lang>.<ext>`, and `<filename>.<ext>`.
pub fn group_sidecars_in_dir(primary_path: &Path) -> CoreResult<Vec<PathBuf>> {
    let Some(parent) = primary_path.parent() else {
        return Ok(Vec::new());
    };
    if !parent.exists() {
        return Ok(Vec::new());
    }
    let Some(primary_name) = primary_path.file_name().and_then(|n| n.to_str()) else {
        return Ok(Vec::new());
    };
    let primary_stem = primary_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(primary_name);

    let mut matches = Vec::new();
    for entry in std::fs::read_dir(parent)? {
        let entry = entry?;
        let candidate = entry.path();
        if candidate == primary_path {
            continue;
        }
        let Ok(meta) = std::fs::symlink_metadata(&candidate) else {
            continue;
        };
        if !meta.file_type().is_file() || !is_sidecar_path(&candidate) {
            continue;
        }
        let Some(cand_name) = candidate.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if matches_sidecar_name(cand_name, primary_name, primary_stem) {
            matches.push(candidate);
        }
    }

    matches.sort();
    Ok(matches)
}

/// Finds the primary non-sidecar file matching `sidecar_path` in the same directory.
pub fn find_primary_for_sidecar(sidecar_path: &Path) -> CoreResult<Option<PathBuf>> {
    let Some(parent) = sidecar_path.parent() else {
        return Ok(None);
    };
    if !parent.exists() || !is_sidecar_path(sidecar_path) {
        return Ok(None);
    }
    let Some(sidecar_name) = sidecar_path.file_name().and_then(|n| n.to_str()) else {
        return Ok(None);
    };

    let mut exact_matches = Vec::new();
    let mut stem_matches = Vec::new();

    for entry in std::fs::read_dir(parent)? {
        let entry = entry?;
        let candidate = entry.path();
        if candidate == sidecar_path {
            continue;
        }
        let Ok(meta) = std::fs::symlink_metadata(&candidate) else {
            continue;
        };
        if !meta.file_type().is_file() || is_sidecar_path(&candidate) {
            continue;
        }
        let Some(primary_name) = candidate.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let primary_stem = candidate
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(primary_name);

        if sidecar_name
            .strip_prefix(primary_name)
            .is_some_and(|rest| rest.starts_with('.'))
        {
            exact_matches.push(candidate);
        } else if matches_sidecar_name(sidecar_name, primary_name, primary_stem) {
            stem_matches.push(candidate);
        }
    }

    exact_matches.sort();
    if let Some(first) = exact_matches.into_iter().next() {
        return Ok(Some(first));
    }
    stem_matches.sort();
    Ok(stem_matches.into_iter().next())
}

fn matches_sidecar_name(cand_name: &str, primary_name: &str, primary_stem: &str) -> bool {
    if cand_name
        .strip_prefix(primary_name)
        .is_some_and(|rest| rest.starts_with('.') && rest.len() > 1)
    {
        return true;
    }
    let Some(rest) = cand_name.strip_prefix(primary_stem) else {
        return false;
    };
    let Some(after_dot) = rest.strip_prefix('.') else {
        return false;
    };
    // Match `<stem>.<sidecar_ext>` or `<stem>.<lang_or_variant>.<sidecar_ext>`.
    let parts: Vec<&str> = after_dot.split('.').collect();
    match parts.as_slice() {
        [ext] => is_sidecar_ext(ext),
        [variant, ext] => {
            !variant.is_empty()
                && variant
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
                && is_sidecar_ext(ext)
        }
        _ => false,
    }
}
