//! Library surface for the `casier` CLI binary and its integration tests.

pub mod cli;
pub mod client;
pub mod config_cmd;
pub mod format;

use std::fs;
use std::path::Path;

use crate::client::CliError;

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
