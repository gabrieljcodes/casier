//! Local TOML configuration path resolution, initialization, and loading helpers.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use casier_protocol::{
    CasierConfig, ProtocolError, default_config_path, default_uds_path, expand_path,
};
use uuid::Uuid;

use crate::client::CliError;

/// Resolves the active configuration file path, expanding `~` and `$VAR` if overridden.
pub fn resolve_config_path(override_path: Option<&Path>) -> Result<PathBuf, CliError> {
    match override_path {
        Some(path) => Ok(expand_path(path)?),
        None => Ok(default_config_path()),
    }
}

/// Loads and validates `config_path`, or returns defaults when the file does not exist yet.
///
/// Returns `(config, loaded_from_disk)`.
pub fn load_config_or_default(config_path: &Path) -> Result<(CasierConfig, bool), CliError> {
    match fs::read_to_string(config_path) {
        Ok(raw) => {
            let cfg = CasierConfig::from_toml_str(&raw)?;
            Ok((cfg, true))
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            Ok((CasierConfig::default(), false))
        }
        Err(err) => Err(CliError::Io {
            context: format!("reading config {}", config_path.display()),
            source: err,
        }),
    }
}

/// Writes the default TOML configuration to `config_path`, creating parent directories.
///
/// When `force` is `false`, refuses to overwrite an existing file atomically via `create_new`.
pub fn init_config(config_path: &Path, force: bool) -> Result<PathBuf, CliError> {
    let serialized = CasierConfig::default().to_toml_string()?;

    if let Some(parent) = config_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|err| CliError::Io {
                context: format!("creating config directory {}", parent.display()),
                source: err,
            })?;
        }
    }

    if !force {
        let mut file = match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(config_path)
        {
            Ok(file) => file,
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                return Err(CliError::ConfigExists {
                    path: config_path.to_path_buf(),
                });
            }
            Err(err) => {
                return Err(CliError::Io {
                    context: format!("creating config {}", config_path.display()),
                    source: err,
                });
            }
        };
        file.write_all(serialized.as_bytes())
            .and_then(|()| file.sync_all())
            .map_err(|err| {
                let _ = fs::remove_file(config_path);
                CliError::Io {
                    context: format!("writing config {}", config_path.display()),
                    source: err,
                }
            })?;
        return Ok(config_path.to_path_buf());
    }

    let parent = config_path.parent().unwrap_or_else(|| Path::new("."));
    let tmp_name = format!(".casier-config-tmp-{}", Uuid::now_v7());
    let tmp_path = parent.join(tmp_name);
    let write_res = (|| -> std::io::Result<()> {
        let mut tmp = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        tmp.write_all(serialized.as_bytes())?;
        tmp.sync_all()?;
        drop(tmp);
        fs::rename(&tmp_path, config_path)?;
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(CliError::Io {
            context: format!("overwriting config {}", config_path.display()),
            source: err,
        });
    }

    Ok(config_path.to_path_buf())
}

/// Resolves the daemon UDS path from `--socket`, `config.server.uds_path`, or runtime defaults.
pub fn resolve_socket_path(
    override_socket: Option<&Path>,
    config: &CasierConfig,
) -> Result<PathBuf, CliError> {
    if let Some(socket) = override_socket {
        return Ok(expand_path(socket)?);
    }

    match expand_path(&config.server.uds_path) {
        Ok(path) => Ok(path),
        Err(ProtocolError::MissingEnvVar { var, .. }) if var == "XDG_RUNTIME_DIR" => {
            Ok(default_uds_path())
        }
        Err(err) => Err(CliError::Protocol(err)),
    }
}
