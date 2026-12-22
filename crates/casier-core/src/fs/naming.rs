use std::path::{Component, Path, PathBuf};

use crate::error::{CoreError, CoreResult};

const MAX_STEM_BYTES: usize = 80;

const GENERIC_EXACT_STEMS: &[&str] = &[
    "image",
    "img",
    "photo",
    "picture",
    "pic",
    "download",
    "downloaded",
    "file",
    "document",
    "doc",
    "untitled",
    "scan",
    "audio",
    "video",
    "clip",
    "export",
    "output",
    "attachment",
    "media",
    "render",
    "temp",
    "tmp",
    "new",
    "copy",
    "screenshot",
    "captura",
    "captura de tela",
    "screen shot",
    "print",
    "pasted image",
    "clipboard",
    "paste",
    "sem titulo",
    "imagem",
    "arquivo",
    "documento",
];

const GENERIC_PREFIXES: &[&str] = &[
    "screenshot",
    "screen shot",
    "captura de tela",
    "pasted image",
    "whatsapp image",
    "whatsapp video",
    "signal-",
    "img_20",
    "vid_20",
    "pxl_",
    "dsc_",
    "dscn",
    "mvi_",
];

/// Returns `true` when `name` looks like a generic browser/OS download name or hash.
#[must_use]
pub fn is_generic_filename(name: &str) -> bool {
    let base = Path::new(name)
        .file_name()
        .map_or(name, |n| n.to_str().unwrap_or(name));
    let stem = Path::new(base)
        .file_stem()
        .map_or(base, |s| s.to_str().unwrap_or(base));
    let lower = stem.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return true;
    }

    if GENERIC_PREFIXES.iter().any(|p| lower.starts_with(p)) {
        return true;
    }

    let stripped = strip_copy_suffix(&lower);
    if GENERIC_EXACT_STEMS.contains(&stripped) {
        return true;
    }

    if is_uuid_like(&lower) || is_hex_hash(&lower) || is_random_token(&lower) {
        return true;
    }

    lower
        .bytes()
        .all(|b| b.is_ascii_digit() || b == b'-' || b == b'_')
        && lower.bytes().filter(u8::is_ascii_digit).count() >= 6
}

/// Sanitizes a filename stem to safe ASCII characters, capped at 80 bytes.
///
/// Strips directory traversal, control characters, and leading dots; falls back
/// to `"unnamed"` when empty.
#[must_use]
pub fn sanitize_stem(stem: &str) -> String {
    sanitize_stem_bounded(stem, MAX_STEM_BYTES)
}

fn sanitize_stem_bounded(stem: &str, max_bytes: usize) -> String {
    let limit = max_bytes.max(1);
    let stripped = stem
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(stem)
        .replace("..", "_");

    let mut out = String::with_capacity(stripped.len().min(limit));
    let mut pending_sep = false;

    for ch in stripped.chars() {
        if ch.is_control() {
            continue;
        }
        for lower in ch.to_lowercase() {
            if let Some(safe) = map_safe_stem_char(lower) {
                if pending_sep && !out.is_empty() {
                    if out.len() >= limit {
                        break;
                    }
                    out.push('_');
                }
                pending_sep = false;
                if out.len() >= limit {
                    break;
                }
                out.push(safe);
            } else if !out.is_empty() {
                pending_sep = true;
            }
        }
        if out.len() >= limit {
            break;
        }
    }

    let trimmed = out.trim_matches(['_', '-', '.']);
    if trimmed.is_empty() {
        "unnamed".to_owned()
    } else {
        trimmed.to_owned()
    }
}

/// Builds a safe filename `<sanitized_stem>[.<ext>]` with a lowercase alphanumeric extension.
#[must_use]
pub fn build_safe_filename(stem: &str, ext: Option<&str>) -> String {
    build_safe_filename_with_suffix(stem, "", ext)
}

/// Builds a safe filename reserving room inside `MAX_STEM_BYTES` for `suffix`
/// (e.g. `__<blake3_8>_2`) so collision disambiguators are NEVER truncated off long stems.
#[must_use]
pub fn build_safe_filename_with_suffix(stem: &str, suffix: &str, ext: Option<&str>) -> String {
    let safe_suffix: String = suffix
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
        .collect();
    let safe_stem = if safe_suffix.is_empty() {
        sanitize_stem_bounded(stem, MAX_STEM_BYTES)
    } else {
        let prefix_budget = MAX_STEM_BYTES.saturating_sub(safe_suffix.len()).max(8);
        let prefix = sanitize_stem_bounded(stem, prefix_budget);
        format!("{prefix}{safe_suffix}")
    };
    let clean_ext = ext
        .map(|e| e.trim().trim_start_matches('.').to_ascii_lowercase())
        .filter(|e| !e.is_empty() && e.bytes().all(|b| b.is_ascii_alphanumeric()));
    match clean_ext {
        Some(ext) => format!("{safe_stem}.{ext}"),
        None => safe_stem,
    }
}

/// Verifies zero-trust containment of `dest` strictly inside `allowed_root`.
///
/// Rejects `..` components and symlinks resolving outside `allowed_root`.
pub fn validate_within_root(dest: &Path, allowed_root: &Path) -> CoreResult<PathBuf> {
    if dest.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(CoreError::SecurityViolation(format!(
            "destination contains parent traversal: {}",
            dest.display()
        )));
    }
    if allowed_root
        .components()
        .any(|c| matches!(c, Component::ParentDir))
    {
        return Err(CoreError::SecurityViolation(format!(
            "allowed root contains parent traversal: {}",
            allowed_root.display()
        )));
    }

    let resolved_root = resolve_with_deepest_existing(allowed_root)?;
    let resolved_dest = resolve_with_deepest_existing(dest)?;

    if !resolved_dest.starts_with(&resolved_root) || resolved_dest == resolved_root {
        return Err(CoreError::SecurityViolation(format!(
            "destination {} escapes allowed root {}",
            resolved_dest.display(),
            resolved_root.display()
        )));
    }

    Ok(resolved_dest)
}

fn resolve_with_deepest_existing(path: &Path) -> CoreResult<PathBuf> {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };

    let mut suffix = Vec::new();
    let mut cursor = abs.as_path();

    loop {
        if cursor.exists() || std::fs::symlink_metadata(cursor).is_ok() {
            let mut canonical = std::fs::canonicalize(cursor)?;
            for part in suffix.into_iter().rev() {
                canonical.push(part);
            }
            return Ok(canonical);
        }
        let Some(name) = cursor.file_name() else {
            return Err(CoreError::SecurityViolation(format!(
                "cannot resolve path ancestor for {}",
                path.display()
            )));
        };
        suffix.push(name.to_os_string());
        let Some(parent) = cursor.parent() else {
            return Err(CoreError::SecurityViolation(format!(
                "cannot resolve path ancestor for {}",
                path.display()
            )));
        };
        cursor = parent;
    }
}

fn strip_copy_suffix(stem: &str) -> &str {
    let mut s = stem.trim();
    if let Some((head, num)) = s
        .strip_suffix(')')
        .and_then(|without_paren| without_paren.rsplit_once('('))
        && !num.is_empty()
        && num.bytes().all(|b| b.is_ascii_digit())
    {
        s = head.trim();
    }
    if let Some(without_copy) = s.strip_suffix("copy") {
        let candidate = without_copy.trim_end_matches([' ', '_', '-']);
        if !candidate.is_empty() {
            s = candidate;
        }
    }
    if let Some((head, tail)) = s.rsplit_once(['_', '-', ' '])
        && !tail.is_empty()
        && tail.bytes().all(|b| b.is_ascii_digit())
    {
        return head.trim();
    }
    s
}

fn is_uuid_like(s: &str) -> bool {
    let parts: Vec<&str> = s.split('-').collect();
    if parts.len() != 5 {
        return false;
    }
    let expected = [8, 4, 4, 4, 12];
    parts
        .iter()
        .zip(expected)
        .all(|(part, len)| part.len() == len && part.bytes().all(|b| b.is_ascii_hexdigit()))
}

fn is_hex_hash(s: &str) -> bool {
    let hex_only: String = s.chars().filter(|c| !matches!(c, '_' | '-')).collect();
    hex_only.len() >= 12 && hex_only.bytes().all(|b| b.is_ascii_hexdigit())
}

fn is_random_token(s: &str) -> bool {
    s.len() >= 24
        && s.bytes().all(|b| b.is_ascii_alphanumeric())
        && s.bytes().filter(u8::is_ascii_digit).count() >= 4
}

fn map_safe_stem_char(ch: char) -> Option<char> {
    if ch.is_ascii_lowercase() || ch.is_ascii_digit() || matches!(ch, '-' | '_') {
        return Some(ch);
    }
    match ch {
        'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' => Some('a'),
        'ç' => Some('c'),
        'è' | 'é' | 'ê' | 'ë' => Some('e'),
        'ì' | 'í' | 'î' | 'ï' => Some('i'),
        'ñ' => Some('n'),
        'ò' | 'ó' | 'ô' | 'õ' | 'ö' => Some('o'),
        'ù' | 'ú' | 'û' | 'ü' => Some('u'),
        'ý' | 'ÿ' => Some('y'),
        _ => None,
    }
}
