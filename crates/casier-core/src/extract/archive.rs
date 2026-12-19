//! Header-only, entry-capped archive listing for `.zip`, `.tar`, `.tar.gz`,
//! and `.tgz` without extracting payloads to disk or memory.

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use flate2::read::GzDecoder;
use tar::Archive as TarArchive;
use zip::ZipArchive;

use crate::error::{CoreError, CoreResult};

/// Maximum length (Unicode scalar values) retained for a single archive entry.
pub const MAX_ARCHIVE_ENTRY_NAME_LEN: usize = 256;

/// Upper bound on decompressed bytes scanned when reading `.tar.gz` / `.tgz`
/// headers (guards against gzip bombs).
const MAX_GZIP_HEADER_SCAN_BYTES: u64 = 64 * 1024 * 1024;

/// Lists up to `max_entries` sanitized entry names from a `.zip`, `.tar`,
/// `.tar.gz`, or `.tgz` archive by reading metadata headers only.
pub fn list_archive_entries(path: &Path, max_entries: usize) -> CoreResult<Vec<String>> {
    if max_entries == 0 {
        return Ok(Vec::new());
    }

    let lower_name = path
        .file_name()
        .map(|n| n.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();

    let ext_path = Path::new(&lower_name);
    let is_ext = |target: &str| {
        ext_path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case(target))
    };

    if is_ext("zip") {
        list_zip_entries(path, max_entries)
    } else if lower_name.ends_with(".tar.gz") || is_ext("tgz") {
        list_tar_gz_entries(path, max_entries)
    } else if is_ext("tar") {
        list_tar_entries(File::open(path)?, max_entries)
    } else {
        Err(CoreError::InvalidInput(format!(
            "unsupported archive format: {}",
            path.display()
        )))
    }
}

fn list_zip_entries(path: &Path, max_entries: usize) -> CoreResult<Vec<String>> {
    let file = File::open(path)?;
    let archive = ZipArchive::new(file)
        .map_err(|err| CoreError::Validation(format!("invalid zip archive: {err}")))?;

    let mut out = Vec::with_capacity(archive.len().min(max_entries));
    for idx in 0..archive.len() {
        if out.len() >= max_entries {
            break;
        }
        if let Some(raw) = archive.name_for_index(idx)
            && let Some(clean) = sanitize_entry_name(raw)
        {
            out.push(clean);
        }
    }
    Ok(out)
}

fn list_tar_gz_entries(path: &Path, max_entries: usize) -> CoreResult<Vec<String>> {
    let file = File::open(path)?;
    let decoder = GzDecoder::new(BufReader::new(file)).take(MAX_GZIP_HEADER_SCAN_BYTES);
    list_tar_entries(decoder, max_entries)
}

fn list_tar_entries<R: Read>(reader: R, max_entries: usize) -> CoreResult<Vec<String>> {
    let mut archive = TarArchive::new(reader);
    let mut out = Vec::with_capacity(max_entries.min(64));

    let entries = archive
        .entries()
        .map_err(|err| CoreError::Validation(format!("invalid tar archive: {err}")))?;

    for entry_res in entries {
        if out.len() >= max_entries {
            break;
        }
        let entry = entry_res
            .map_err(|err| CoreError::Validation(format!("tar entry header error: {err}")))?;
        let raw_path = entry
            .path()
            .map_err(|err| CoreError::Validation(format!("tar entry path error: {err}")))?;
        let lossy = raw_path.to_string_lossy();
        if let Some(clean) = sanitize_entry_name(&lossy) {
            out.push(clean);
        }
    }

    Ok(out)
}

fn sanitize_entry_name(raw: &str) -> Option<String> {
    if raw.chars().any(char::is_control) {
        return None;
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    Some(trimmed.chars().take(MAX_ARCHIVE_ENTRY_NAME_LEN).collect())
}
