//! `casierd`: local-first background daemon serving Axum over Unix Domain Socket
//! (`0600`), Server-Sent Events, optional Bearer-authenticated loopback HTTP, and
//! filesystem/maintenance background workers.

pub mod audio_worker;
pub mod error;
pub mod gpu_worker;
pub mod routes;
pub mod state;
pub mod systemd;
pub mod uds;
pub mod worker;

use std::net::SocketAddr;
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use casier_core::db::Database;
use casier_core::db::repos::jobs;
use casier_core::fs::guard::SelfWriteGuard;
use casier_protocol::ProtocolError;
use casier_protocol::config::{CasierConfig, default_uds_path, expand_path};
use tokio::net::TcpListener;
use tokio::sync::watch;

pub use error::DaemonError;
pub use routes::{build_http_router, build_router};
pub use state::{AppState, default_api_token_path, load_or_create_api_token, now_unix_secs};
pub use uds::{UdsGuard, bind_uds_exclusively};
pub use worker::spawn_background_workers;

/// Loads raw TOML configuration from `path` (falling back to defaults if absent) without
/// expanding `~` placeholders, so atomic config saves preserve user path formatting.
pub fn load_raw_config(path: &Path) -> Result<CasierConfig, DaemonError> {
    let cfg = match std::fs::read_to_string(path) {
        Ok(raw) => CasierConfig::from_toml_str(&raw)?,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            let default_cfg = CasierConfig::default();
            default_cfg.validate()?;
            default_cfg
        }
        Err(err) => {
            return Err(DaemonError::Config(format!(
                "failed to read config `{}`: {err}",
                path.display()
            )));
        }
    };
    Ok(cfg)
}

/// Loads TOML configuration from `path` (falling back to defaults if absent),
/// validates it, and expands `~` and environment variables in all paths.
pub fn load_and_expand_config(path: &Path) -> Result<CasierConfig, DaemonError> {
    let cfg = load_raw_config(path)?;
    expand_config_paths(cfg)
}

/// Expands `~` and `$VAR` placeholders in `CasierConfig::paths` and `server.uds_path`.
///
/// Falls back to [`default_uds_path`] only when `server.uds_path` references an unset
/// `XDG_RUNTIME_DIR`.
pub fn expand_config_paths(mut cfg: CasierConfig) -> Result<CasierConfig, DaemonError> {
    cfg.paths = cfg.paths.expand_all()?;
    cfg.server.uds_path = match expand_path(&cfg.server.uds_path) {
        Ok(expanded) => expanded,
        Err(ProtocolError::MissingEnvVar { ref var, .. }) if var == "XDG_RUNTIME_DIR" => {
            let fallback = default_uds_path();
            tracing::warn!(
                fallback = %fallback.display(),
                "XDG_RUNTIME_DIR is unset; falling back to default socket path"
            );
            fallback
        }
        Err(err) => return Err(DaemonError::Protocol(err)),
    };
    Ok(cfg)
}

/// Starts `casierd` with the provided configuration and runs until interrupted
/// by SIGINT or SIGTERM.
pub async fn run_daemon(config: CasierConfig) -> Result<(), DaemonError> {
    run_daemon_with_config_path(config, None).await
}

/// Starts `casierd` with an optional on-disk `config_path` enabling atomic `/v1/config*` persistence.
pub async fn run_daemon_with_config_path(
    config: CasierConfig,
    config_path: Option<std::path::PathBuf>,
) -> Result<(), DaemonError> {
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let signal_task = tokio::spawn(async move {
        wait_for_shutdown_signal().await;
        let _ = shutdown_tx.send(true);
    });
    let res = run_daemon_with_shutdown_and_path(config, config_path, shutdown_rx).await;
    signal_task.abort();
    res
}

const WORKER_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(5);

/// Starts `casierd`, binding the Unix Domain Socket (`0600`), opening SQLite,
/// requeuing stale running jobs, optionally binding loopback HTTP with Bearer auth,
/// spawning background workers, and shutting down cleanly when `shutdown_rx` becomes `true`.
pub async fn run_daemon_with_shutdown(
    config: CasierConfig,
    shutdown_rx: watch::Receiver<bool>,
) -> Result<(), DaemonError> {
    run_daemon_with_shutdown_and_path(config, None, shutdown_rx).await
}

/// Variant of [`run_daemon_with_shutdown`] attaching the source `config_path` for `/v1/config` writes.
pub async fn run_daemon_with_shutdown_and_path(
    raw_config: CasierConfig,
    config_path: Option<std::path::PathBuf>,
    shutdown_rx: watch::Receiver<bool>,
) -> Result<(), DaemonError> {
    raw_config.validate()?;
    let config = expand_config_paths(raw_config.clone())?;

    // Acquire the exclusive UDS lock before opening resources or starting workers.
    let (uds_listener, uds_guard) = bind_uds_exclusively(&config.server.uds_path)?;
    tracing::info!(
        socket = %uds_guard.path().display(),
        "listening on owner-only Unix domain socket (0600)"
    );

    let db = Database::open(&config.paths.db_path)?;
    let requeued = jobs::requeue_running_on_boot(db.conn(), now_unix_secs())?;
    if requeued > 0 {
        tracing::info!(requeued, "requeued jobs left running from previous session");
    }

    let http_listener_and_token = if config.server.http_enabled {
        let token_path = default_api_token_path();
        let token = load_or_create_api_token(&token_path)?;
        let addr: SocketAddr = config.server.http_bind.parse().map_err(|err| {
            DaemonError::Config(format!(
                "invalid server.http_bind `{}`: {err}",
                config.server.http_bind
            ))
        })?;
        if !addr.ip().is_loopback() {
            tracing::warn!(
                bind = %addr,
                "optional HTTP listener is bound to a non-loopback address"
            );
        }
        let listener = TcpListener::bind(addr).await?;
        tracing::info!(
            bind = %listener.local_addr()?,
            token_file = %token_path.display(),
            "listening on Bearer-authenticated HTTP endpoint"
        );
        Some((listener, token))
    } else {
        None
    };

    let bearer_token = http_listener_and_token
        .as_ref()
        .map(|(_, token)| token.clone());
    let mut state = AppState::new(
        Arc::new(config),
        Arc::new(Mutex::new(db)),
        Arc::new(SelfWriteGuard::default()),
        bearer_token,
    )
    .with_shutdown(shutdown_rx.clone());
    if let Some(path) = config_path {
        state = state.with_config_file(path, raw_config);
    }

    match state.hydrate_arenas_from_db() {
        Ok((visual_count, text_count)) => {
            tracing::info!(
                visual_vectors = visual_count,
                text_vectors = text_count,
                "hydrated in-memory simsimd vector arenas from SQLite"
            );
        }
        Err(err) => {
            tracing::warn!(error = %err, "failed to hydrate vector arenas on boot");
        }
    }

    let uds_router = build_router(state.clone());
    let http_server = if let Some((listener, _)) = http_listener_and_token {
        let http_router = build_http_router(state.clone())?;
        let http_shutdown = shutdown_rx.clone();
        Some(tokio::spawn(async move {
            let res = axum::serve(listener, http_router)
                .with_graceful_shutdown(wait_watch_true(http_shutdown))
                .await;
            if let Err(err) = res {
                tracing::error!(error = %err, "optional HTTP server exited with error");
            }
        }))
    } else {
        None
    };

    let worker_handles = spawn_background_workers(&state, shutdown_rx.clone());
    systemd::notify_ready();
    systemd::notify_status("running");

    let uds_shutdown = shutdown_rx;
    let serve_result = axum::serve(uds_listener, uds_router)
        .with_graceful_shutdown(async move {
            wait_watch_true(uds_shutdown).await;
            systemd::notify_stopping();
        })
        .await;

    // Explicit shutdown order:
    // 1. STOPPING=1 already emitted when shutdown triggered.
    // 2. Join background workers with bounded timeout.
    state.set_watcher_active(false);
    join_tasks_with_timeout(worker_handles, "background worker").await;
    // 3. Evict managed llama-server subprocess to 0 MiB VRAM.
    state.shutdown_gpu_supervisor(None).await;
    if let Some(http_handle) = http_server {
        join_tasks_with_timeout(vec![http_handle], "HTTP server").await;
    }
    // 4. Truncate SQLite WAL checkpoint cleanly before releasing the socket.
    checkpoint_wal_on_shutdown(&state).await;
    // 5. Release inode-verified Unix domain socket guard.
    drop(uds_guard);

    serve_result.map_err(DaemonError::Io)
}

async fn join_tasks_with_timeout(handles: Vec<tokio::task::JoinHandle<()>>, label: &str) {
    let deadline = tokio::time::Instant::now() + WORKER_SHUTDOWN_TIMEOUT;
    for mut handle in handles {
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        if remaining.is_zero() {
            tracing::warn!(
                task = label,
                "aborting task after graceful shutdown timeout"
            );
            handle.abort();
            let _ = handle.await;
            continue;
        }
        if tokio::time::timeout(remaining, &mut handle).await.is_err() {
            tracing::warn!(
                task = label,
                "aborting task after graceful shutdown timeout"
            );
            handle.abort();
            let _ = handle.await;
        }
    }
}

async fn checkpoint_wal_on_shutdown(state: &AppState) {
    let db = state.db.clone();
    let res = tokio::task::spawn_blocking(move || {
        let guard = db.lock().unwrap_or_else(PoisonError::into_inner);
        guard.wal_checkpoint_truncate()
    })
    .await;
    match res {
        Ok(Ok((busy, log_frames, checkpointed))) => {
            if busy != 0 {
                tracing::warn!(
                    busy,
                    log_frames,
                    checkpointed,
                    "SQLite WAL checkpoint completed with busy pages"
                );
            } else {
                tracing::info!(
                    log_frames,
                    checkpointed,
                    "completed SQLite WAL truncate checkpoint on shutdown"
                );
            }
        }
        Ok(Err(err)) => {
            tracing::warn!(error = %err, "failed to run SQLite WAL checkpoint on shutdown");
        }
        Err(join_err) => {
            tracing::error!(error = %join_err, "SQLite WAL checkpoint task panicked");
        }
    }
}

async fn wait_watch_true(mut rx: watch::Receiver<bool>) {
    if *rx.borrow() {
        return;
    }
    while rx.changed().await.is_ok() {
        if *rx.borrow() {
            return;
        }
    }
}

async fn wait_for_shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        let mut sigterm = match signal(SignalKind::terminate()) {
            Ok(s) => Some(s),
            Err(err) => {
                tracing::warn!(error = %err, "failed to install SIGTERM handler");
                None
            }
        };
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {
                tracing::info!("received SIGINT; shutting down casierd");
            }
            () = async {
                if let Some(ref mut s) = sigterm {
                    s.recv().await;
                } else {
                    std::future::pending::<()>().await;
                }
            } => {
                tracing::info!("received SIGTERM; shutting down casierd");
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
        tracing::info!("received shutdown signal; shutting down casierd");
    }
}
