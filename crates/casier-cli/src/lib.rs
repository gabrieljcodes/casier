//! Library surface for the `casier` CLI binary and its integration tests.

pub mod cli;
pub mod client;
pub mod config_cmd;
pub mod format;

use std::fs;
use std::path::{Path, PathBuf};

use casier_protocol::{InboxRequest, ItemDetail, ItemKind};

use crate::cli::AddArgs;
use crate::client::CliError;

/// Builds an [`InboxRequest`] from `casier add` CLI arguments.
///
/// Bare single-token `http://` or `https://` inputs without `--kind` are sent as
/// `ItemKind::Link`; all other inputs default to `ItemKind::Note` so the daemon
/// can run deterministic PT-BR/EN event auto-detection without waiting on the GPU.
pub fn build_inbox_request(args: &AddArgs) -> InboxRequest {
    let trimmed = args.text_or_url.trim();
    let looks_like_url = !trimmed.contains(char::is_whitespace)
        && (trimmed.starts_with("http://") || trimmed.starts_with("https://"));

    let kind = args.kind.map_or(
        if looks_like_url {
            ItemKind::Link
        } else {
            ItemKind::Note
        },
        Into::into,
    );

    let (origin_url, body_text) = if kind == ItemKind::Link {
        (Some(trimmed.to_owned()), String::new())
    } else {
        (None, args.text_or_url.clone())
    };

    InboxRequest {
        kind,
        title: args.title.clone(),
        body_text,
        origin_url,
        tags: args.tags.clone(),
        category_slug: None,
        event: None,
    }
}

/// Resolves a user-supplied ingest path to a canonical or absolute UTF-8 string.
pub fn resolve_ingest_path(path: &Path) -> Result<String, CliError> {
    let resolved = match fs::canonicalize(path) {
        Ok(canonical) => canonical,
        Err(_) => std::path::absolute(path).map_err(|err| CliError::Io {
            context: format!("resolving path {}", path.display()),
            source: err,
        })?,
    };
    let raw = resolved.to_str().ok_or_else(|| CliError::InvalidPath {
        path: resolved.clone(),
        reason: "path is not valid UTF-8".to_owned(),
    })?;
    Ok(raw.to_owned())
}

/// Selects the best local path to reveal for an item detail.
///
/// Preference order: `file.current_path`, then `item.mirror_md_path`, then
/// `event.ics_path`.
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
