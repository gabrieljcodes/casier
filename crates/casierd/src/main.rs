use std::path::PathBuf;
use std::process::ExitCode;

use casier_protocol::config::default_config_path;
use casierd::{load_raw_config, run_daemon_with_config_path};
use tracing_subscriber::EnvFilter;

#[tokio::main(worker_threads = 4)]
async fn main() -> ExitCode {
    let config_path = match parse_args(std::env::args_os().skip(1)) {
        Ok(Some(path)) => path,
        Ok(None) => return ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            eprintln!("usage: casierd [--config <PATH>]");
            return ExitCode::from(2);
        }
    };

    let config = match load_raw_config(&config_path) {
        Ok(cfg) => cfg,
        Err(err) => {
            eprintln!("casierd: {err}");
            return ExitCode::FAILURE;
        }
    };

    init_tracing(&config.general.log_level);

    if let Err(err) = run_daemon_with_config_path(config, Some(config_path)).await {
        tracing::error!(error = %err, "casierd exited with error");
        eprintln!("casierd: {err}");
        return ExitCode::FAILURE;
    }

    ExitCode::SUCCESS
}

fn parse_args(args: impl Iterator<Item = std::ffi::OsString>) -> Result<Option<PathBuf>, String> {
    let mut config_path = None;
    let mut iter = args;
    while let Some(arg) = iter.next() {
        let Some(flag) = arg.to_str() else {
            return Err("non-UTF-8 command-line argument".to_owned());
        };
        match flag {
            "--config" | "-c" => {
                let value = iter
                    .next()
                    .ok_or_else(|| format!("missing path after `{flag}`"))?;
                config_path = Some(PathBuf::from(value));
            }
            "--help" | "-h" => {
                println!(
                    "casierd {} — local-first daemon for casier",
                    env!("CARGO_PKG_VERSION")
                );
                println!("usage: casierd [--config <PATH>]");
                return Ok(None);
            }
            "--version" | "-V" => {
                println!("casierd {}", env!("CARGO_PKG_VERSION"));
                return Ok(None);
            }
            other => {
                return Err(format!("unknown argument `{other}`"));
            }
        }
    }
    Ok(Some(config_path.unwrap_or_else(default_config_path)))
}

fn init_tracing(default_level: &str) {
    let filter = EnvFilter::try_from_default_env()
        .or_else(|_| EnvFilter::try_new(default_level))
        .unwrap_or_else(|_| EnvFilter::new("info"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(true)
        .try_init();
}
