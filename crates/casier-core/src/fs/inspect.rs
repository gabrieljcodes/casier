use std::fs::{File, Metadata};
use std::io::Read;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

use crate::error::{CoreError, CoreResult};

const STREAM_BUF_BYTES: usize = 64 * 1024;
const MAGIC_SNIFF_BYTES: usize = 8 * 1024;

const XATTR_ORIGIN_URL: &str = "user.xdg.origin.url";
const XATTR_REFERRER_URL: &str = "user.xdg.referrer.url";

const SENSITIVE_QUERY_KEYS: &[&str] = &[
    "signature",
    "sig",
    "token",
    "auth",
    "key",
    "expires",
    "access_token",
    "id_token",
    "refresh_token",
    "api_key",
    "apikey",
    "awsaccesskeyid",
    "policy",
    "key-pair-id",
    "credential",
    "session_token",
];

const SENSITIVE_QUERY_PREFIXES: &[&str] = &["x-amz-", "x-goog-", "x-ms-"];

/// Result of deterministic CPU inspection of a regular file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileInspection {
    /// Inspected file path.
    pub path: PathBuf,
    /// Original filename component.
    pub original_filename: String,
    /// Lowercase extension without leading dot, if any.
    pub ext: Option<String>,
    /// Detected MIME type (magic-byte first, extension fallback).
    pub mime_type: Option<String>,
    /// File size in bytes.
    pub size_bytes: u64,
    /// Lowercase hex-encoded streaming `BLAKE3` digest.
    pub blake3: String,
    /// POSIX device ID (`st_dev`).
    pub dev_id: u64,
    /// POSIX inode (`st_ino`).
    pub inode: u64,
    /// Redacted `user.xdg.origin.url` extended attribute, when present.
    pub origin_url: Option<String>,
    /// Redacted `user.xdg.referrer.url` extended attribute, when present.
    pub referrer_url: Option<String>,
    /// Normalized domain derived from `origin_url` or `referrer_url`.
    pub origin_domain: Option<String>,
}

/// Extracts `(st_dev, st_ino)` from Unix metadata.
#[must_use]
pub fn file_dev_inode(meta: &Metadata) -> (u64, u64) {
    (meta.dev(), meta.ino())
}

/// Computes a streaming `BLAKE3` digest using a 64 KiB buffer.
pub fn hash_file_blake3(path: &Path) -> CoreResult<String> {
    let mut file = File::open(path)?;
    let mut hasher = blake3::Hasher::new();
    let mut buf = vec![0_u8; STREAM_BUF_BYTES];
    loop {
        let read = file.read(&mut buf)?;
        if read == 0 {
            break;
        }
        hasher.update(&buf[..read]);
    }
    Ok(hasher.finalize().to_hex().to_string())
}

/// Inspects a regular file: metadata, streaming `BLAKE3`, magic-byte MIME, and redacted `xattr`s.
pub fn inspect_file(path: &Path) -> CoreResult<FileInspection> {
    let meta = std::fs::symlink_metadata(path)?;
    if !meta.file_type().is_file() {
        return Err(CoreError::Validation(format!(
            "expected regular file for inspection: {}",
            path.display()
        )));
    }

    let original_filename = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .ok_or_else(|| {
            CoreError::InvalidInput(format!("path has no filename: {}", path.display()))
        })?;
    let ext = path
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .filter(|e| !e.is_empty());

    let mut file = File::open(path)?;
    let mut hasher = blake3::Hasher::new();
    let mut buf = vec![0_u8; STREAM_BUF_BYTES];
    let mut magic = Vec::with_capacity(MAGIC_SNIFF_BYTES);
    loop {
        let read = file.read(&mut buf)?;
        if read == 0 {
            break;
        }
        hasher.update(&buf[..read]);
        if magic.len() < MAGIC_SNIFF_BYTES {
            let take = (MAGIC_SNIFF_BYTES - magic.len()).min(read);
            magic.extend_from_slice(&buf[..take]);
        }
    }

    let mime_type = detect_mime(&magic, ext.as_deref());
    let (dev_id, inode) = file_dev_inode(&meta);
    let origin_url = read_xattr_utf8(path, XATTR_ORIGIN_URL).and_then(|raw| redact_url(&raw));
    let referrer_url = read_xattr_utf8(path, XATTR_REFERRER_URL).and_then(|raw| redact_url(&raw));
    let origin_domain = origin_url
        .as_deref()
        .and_then(extract_origin_domain)
        .or_else(|| referrer_url.as_deref().and_then(extract_origin_domain));

    Ok(FileInspection {
        path: path.to_path_buf(),
        original_filename,
        ext,
        mime_type,
        size_bytes: meta.len(),
        blake3: hasher.finalize().to_hex().to_string(),
        dev_id,
        inode,
        origin_url,
        referrer_url,
        origin_domain,
    })
}

/// Detects MIME type from file header bytes via `infer`, falling back to common text/code extensions.
#[must_use]
pub fn detect_mime(head: &[u8], ext: Option<&str>) -> Option<String> {
    if let Some(kind) = infer::get(head) {
        return Some(kind.mime_type().to_owned());
    }
    ext.and_then(fallback_mime_for_ext).map(str::to_owned)
}

/// Strips URL userinfo and sensitive signed query parameters from an origin/referrer URL.
#[must_use]
pub fn redact_url(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }

    let (without_frag, fragment) = match trimmed.split_once('#') {
        Some((before, frag)) => (before, Some(frag)),
        None => (trimmed, None),
    };
    let (base, query) = match without_frag.split_once('?') {
        Some((b, q)) => (b, Some(q)),
        None => (without_frag, None),
    };

    let clean_base = strip_userinfo(base);
    let mut out = clean_base;

    if let Some(q) = query {
        let kept: Vec<&str> = q
            .split('&')
            .filter(|pair| !pair.is_empty())
            .filter(|pair| {
                let key = pair.split_once('=').map_or(*pair, |(k, _)| k);
                !is_sensitive_query_key(key)
            })
            .collect();
        if !kept.is_empty() {
            out.push('?');
            out.push_str(&kept.join("&"));
        }
    }

    if let Some(frag) = fragment.filter(|f| !f.is_empty()) {
        out.push('#');
        out.push_str(frag);
    }

    Some(out)
}

/// Extracts the normalized lowercase domain (stripping leading `www.`) from an HTTP(S) URL.
#[must_use]
pub fn extract_origin_domain(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    let (_, rest) = trimmed.split_once("://")?;
    let authority = rest.split(['/', '?', '#']).next()?;
    let host_port = authority.rsplit_once('@').map_or(authority, |(_, hp)| hp);
    let host = if host_port.starts_with('[') {
        host_port.split_once(']')?.0.trim_start_matches('[')
    } else {
        host_port.split(':').next()?
    };
    let lower = host.to_ascii_lowercase();
    let normalized = lower.strip_prefix("www.").unwrap_or(&lower);
    if normalized.is_empty() {
        None
    } else {
        Some(normalized.to_owned())
    }
}

fn read_xattr_utf8(path: &Path, attr: &str) -> Option<String> {
    let bytes = xattr::get(path, attr).ok()??;
    let value = String::from_utf8(bytes).ok()?;
    let trimmed = value.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_owned())
    }
}

fn strip_userinfo(base: &str) -> String {
    let Some((scheme, rest)) = base.split_once("://") else {
        return base.to_owned();
    };
    let (authority, tail) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, ""),
    };
    let host_part = authority.rsplit_once('@').map_or(authority, |(_, h)| h);
    format!("{scheme}://{host_part}{tail}")
}

fn is_sensitive_query_key(key: &str) -> bool {
    let lower = key.to_ascii_lowercase();
    SENSITIVE_QUERY_KEYS.contains(&lower.as_str())
        || SENSITIVE_QUERY_PREFIXES
            .iter()
            .any(|prefix| lower.starts_with(prefix))
}

fn fallback_mime_for_ext(ext: &str) -> Option<&'static str> {
    match ext {
        "txt" | "log" | "nfo" | "ts" | "tsx" | "jsx" | "rs" | "py" | "go" | "c" | "cpp" | "h"
        | "hpp" | "nix" | "sh" | "sql" | "ass" | "ssa" | "lrc" => Some("text/plain"),
        "md" | "markdown" => Some("text/markdown"),
        "csv" => Some("text/csv"),
        "json" => Some("application/json"),
        "toml" => Some("application/toml"),
        "yaml" | "yml" => Some("application/yaml"),
        "svg" => Some("image/svg+xml"),
        "html" | "htm" => Some("text/html"),
        "css" => Some("text/css"),
        "js" | "mjs" | "cjs" => Some("text/javascript"),
        "srt" => Some("application/x-subrip"),
        "vtt" => Some("text/vtt"),
        "xmp" => Some("application/rdf+xml"),
        "ics" => Some("text/calendar"),
        _ => None,
    }
}
