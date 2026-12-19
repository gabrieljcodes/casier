use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError, mpsc};
use std::time::{Duration, Instant};

use casier_core::db::repos::{files, items};
use casier_core::fs::pipeline::OrganizerService;
use casier_core::fs::symlinks::gc_recent_symlinks;
use casier_core::watch::{DownloadsWatcher, LibraryReconciler, ReconcileOutcome, WatchConfig};
use casier_protocol::api::SseEvent;
use casier_protocol::domain::ItemStatus;
use notify::Event;
use tokio::sync::{mpsc as tokio_mpsc, watch};
use tokio::task::JoinHandle;
use tokio::time::{Instant as TokioInstant, MissedTickBehavior, interval, interval_at};
use uuid::Uuid;

use crate::state::{AppState, now_unix_secs};

const NOTIFY_CHANNEL_BOUND: usize = 1024;
const WATCH_POLL_INTERVAL: Duration = Duration::from_millis(250);
const COOLING_TICK_INTERVAL: Duration = Duration::from_secs(5);
const RECENTS_GC_INTERVAL: Duration = Duration::from_secs(600);

/// Spawns the background downloads watcher, library reconciler, and periodic
/// maintenance tasks (cooling execution every 5s, `Recentes` symlink GC every 10m).
pub fn spawn_background_workers(
    state: &AppState,
    shutdown: watch::Receiver<bool>,
) -> Vec<JoinHandle<()>> {
    let watch_cfg = WatchConfig::from_casier_config(&state.config);
    ensure_watched_dirs(&watch_cfg, &state.config.paths.quarantine_dir);

    let (downloads_started, downloads_handle) =
        spawn_downloads_worker(state.clone(), &watch_cfg, shutdown.clone());
    let (reconciler_started, reconciler_handle) =
        spawn_reconciler_worker(state.clone(), &watch_cfg, shutdown.clone());
    let maintenance_handle = spawn_maintenance_worker(state.clone(), shutdown);

    state.set_watcher_active(downloads_started && reconciler_started);

    let mut handles = Vec::with_capacity(3);
    if let Some(h) = downloads_handle {
        handles.push(h);
    }
    if let Some(h) = reconciler_handle {
        handles.push(h);
    }
    handles.push(maintenance_handle);
    handles
}

fn ensure_watched_dirs(watch_cfg: &WatchConfig, quarantine_dir: &std::path::Path) {
    for dir in [
        &watch_cfg.downloads_dir,
        &watch_cfg.library_dir,
        &watch_cfg.recent_symlinks_dir,
        quarantine_dir,
    ] {
        if let Err(err) = std::fs::create_dir_all(dir) {
            tracing::warn!(
                path = %dir.display(),
                error = %err,
                "failed to create casier directory on startup"
            );
        }
    }
}

fn bridge_notify_channel(
    thread_name: &'static str,
) -> (
    mpsc::Sender<notify::Result<Event>>,
    tokio_mpsc::Receiver<notify::Result<Event>>,
) {
    let (std_tx, std_rx) = mpsc::channel::<notify::Result<Event>>();
    let (tokio_tx, tokio_rx) = tokio_mpsc::channel::<notify::Result<Event>>(NOTIFY_CHANNEL_BOUND);
    let spawned = std::thread::Builder::new()
        .name(thread_name.to_owned())
        .spawn(move || {
            for event in std_rx {
                if tokio_tx.blocking_send(event).is_err() {
                    break;
                }
            }
        });
    if let Err(err) = spawned {
        tracing::error!(thread = thread_name, error = %err, "failed to spawn notify bridge thread");
    }
    (std_tx, tokio_rx)
}

fn spawn_downloads_worker(
    state: AppState,
    watch_cfg: &WatchConfig,
    mut shutdown: watch::Receiver<bool>,
) -> (bool, Option<JoinHandle<()>>) {
    let mut watcher_sm = match DownloadsWatcher::new(watch_cfg) {
        Ok(w) => w,
        Err(err) => {
            tracing::error!(error = %err, "failed to initialize downloads watcher");
            return (false, None);
        }
    };

    if let Err(err) = watcher_sm.initial_scan(Instant::now()) {
        tracing::warn!(error = %err, "initial downloads scan failed");
    }

    let (std_tx, mut notify_rx) = bridge_notify_channel("casier-downloads-notify");
    let os_watcher = match watcher_sm.start_watcher(std_tx) {
        Ok(w) => w,
        Err(err) => {
            tracing::error!(error = %err, "failed to start downloads OS watcher");
            return (false, None);
        }
    };

    let handle = tokio::spawn(async move {
        let _os_watcher = os_watcher;
        let mut tick = interval(WATCH_POLL_INTERVAL);
        tick.set_missed_tick_behavior(MissedTickBehavior::Skip);

        loop {
            tokio::select! {
                _ = shutdown.changed() => {
                    if *shutdown.borrow() {
                        break;
                    }
                }
                maybe_ev = notify_rx.recv() => {
                    match maybe_ev {
                        Some(Ok(event)) => watcher_sm.handle_notify_event(&event, Instant::now()),
                        Some(Err(err)) => {
                            tracing::warn!(error = %err, "downloads watcher error event");
                        }
                        None => break,
                    }
                }
                _ = tick.tick() => {
                    let ready = watcher_sm.poll_stabilized(Instant::now());
                    for stabilized in ready {
                        ingest_stabilized_file(&state, stabilized.path).await;
                    }
                }
            }
        }
        state.set_watcher_active(false);
    });

    (true, Some(handle))
}

async fn ingest_stabilized_file(state: &AppState, path: PathBuf) {
    let db = state.db.clone();
    let config = state.config.clone();
    let guard = state.guard.clone();
    let path_for_log = path.clone();

    let result = tokio::task::spawn_blocking(move || {
        let mut db_guard = db.lock().unwrap_or_else(PoisonError::into_inner);
        let path_str = path.to_string_lossy();
        let existed = files::find_by_current_path(db_guard.conn(), &path_str)?.is_some();
        let resp =
            OrganizerService::ingest_path(&mut db_guard, &config, &guard, &path, false, false)?;
        Ok::<_, casier_core::CoreError>((existed, resp))
    })
    .await;

    match result {
        Ok(Ok((existed, resp))) => {
            if !resp.dry_run {
                let item_id = resp.item.item.id;
                if !existed {
                    state.publish_event(SseEvent::ItemCreated {
                        item_id,
                        kind: resp.item.item.kind,
                    });
                }
                state.publish_event(SseEvent::ItemUpdated {
                    item_id,
                    status: resp.item.item.status,
                });
            }
        }
        Ok(Err(err)) => {
            tracing::warn!(
                path = %path_for_log.display(),
                error = %err,
                "failed to ingest stabilized download"
            );
        }
        Err(join_err) => {
            tracing::error!(
                path = %path_for_log.display(),
                error = %join_err,
                "ingest worker task panicked"
            );
        }
    }
}

fn spawn_reconciler_worker(
    state: AppState,
    watch_cfg: &WatchConfig,
    mut shutdown: watch::Receiver<bool>,
) -> (bool, Option<JoinHandle<()>>) {
    let reconciler = Arc::new(Mutex::new(LibraryReconciler::new(
        watch_cfg,
        state.guard.clone(),
    )));
    let (std_tx, mut notify_rx) = bridge_notify_channel("casier-reconciler-notify");
    let os_watcher = {
        let guard = reconciler.lock().unwrap_or_else(PoisonError::into_inner);
        match guard.start_watcher(std_tx) {
            Ok(w) => w,
            Err(err) => {
                tracing::error!(error = %err, "failed to start library reconciler OS watcher");
                return (false, None);
            }
        }
    };

    let handle = tokio::spawn(async move {
        let _os_watcher = os_watcher;
        run_reconcile_full_scan(&state, &reconciler).await;

        let mut tick = interval(WATCH_POLL_INTERVAL);
        tick.set_missed_tick_behavior(MissedTickBehavior::Skip);

        loop {
            tokio::select! {
                _ = shutdown.changed() => {
                    if *shutdown.borrow() {
                        break;
                    }
                }
                maybe_ev = notify_rx.recv() => {
                    match maybe_ev {
                        Some(Ok(event)) => handle_reconciler_event(&state, &reconciler, event).await,
                        Some(Err(err)) => {
                            tracing::warn!(error = %err, "library reconciler error event");
                        }
                        None => break,
                    }
                }
                _ = tick.tick() => {
                    flush_reconciler_removals(&state, &reconciler).await;
                }
            }
        }
        state.set_watcher_active(false);
    });

    (true, Some(handle))
}

async fn run_reconcile_full_scan(state: &AppState, reconciler: &Arc<Mutex<LibraryReconciler>>) {
    let db = state.db.clone();
    let reconciler = reconciler.clone();
    let result = tokio::task::spawn_blocking(move || {
        let mut db_guard = db.lock().unwrap_or_else(PoisonError::into_inner);
        let mut rec = reconciler.lock().unwrap_or_else(PoisonError::into_inner);
        let outcomes = rec.reconcile_full_scan(&mut db_guard, now_unix_secs())?;
        resolve_outcome_events(&db_guard, outcomes)
    })
    .await;

    publish_reconcile_result(state, "full_scan", result);
}

async fn handle_reconciler_event(
    state: &AppState,
    reconciler: &Arc<Mutex<LibraryReconciler>>,
    event: Event,
) {
    let db = state.db.clone();
    let reconciler = reconciler.clone();
    let result = tokio::task::spawn_blocking(move || {
        let mut db_guard = db.lock().unwrap_or_else(PoisonError::into_inner);
        let mut rec = reconciler.lock().unwrap_or_else(PoisonError::into_inner);
        let outcomes = rec.handle_notify_event(&mut db_guard, &event, Instant::now())?;
        resolve_outcome_events(&db_guard, outcomes)
    })
    .await;

    publish_reconcile_result(state, "notify_event", result);
}

async fn flush_reconciler_removals(state: &AppState, reconciler: &Arc<Mutex<LibraryReconciler>>) {
    let has_pending = {
        let rec = reconciler.lock().unwrap_or_else(PoisonError::into_inner);
        rec.pending_removal_count() > 0
    };
    if !has_pending {
        return;
    }

    let db = state.db.clone();
    let reconciler = reconciler.clone();
    let result = tokio::task::spawn_blocking(move || {
        let mut db_guard = db.lock().unwrap_or_else(PoisonError::into_inner);
        let mut rec = reconciler.lock().unwrap_or_else(PoisonError::into_inner);
        let outcomes =
            rec.flush_pending_removals(&mut db_guard, Instant::now(), now_unix_secs())?;
        resolve_outcome_events(&db_guard, outcomes)
    })
    .await;

    publish_reconcile_result(state, "flush_removals", result);
}

fn resolve_outcome_events(
    conn: &casier_core::db::Database,
    outcomes: Vec<ReconcileOutcome>,
) -> casier_core::CoreResult<Vec<SseEvent>> {
    let mut events = Vec::new();
    for outcome in outcomes {
        match outcome {
            ReconcileOutcome::Relocated { item_id, .. } => {
                if let Some(item) = items::get(conn.conn(), item_id)? {
                    events.push(SseEvent::ItemUpdated {
                        item_id,
                        status: item.status,
                    });
                }
            }
            ReconcileOutcome::MarkedMissing { item_id, .. } => {
                events.push(SseEvent::ItemUpdated {
                    item_id,
                    status: ItemStatus::Missing,
                });
            }
            ReconcileOutcome::Ignored { .. } | ReconcileOutcome::RemovalQueued { .. } => {}
        }
    }
    Ok(events)
}

fn publish_reconcile_result(
    state: &AppState,
    op: &'static str,
    result: Result<casier_core::CoreResult<Vec<SseEvent>>, tokio::task::JoinError>,
) {
    match result {
        Ok(Ok(events)) => {
            for event in events {
                state.publish_event(event);
            }
        }
        Ok(Err(err)) => {
            tracing::warn!(op, error = %err, "library reconciler operation failed");
        }
        Err(join_err) => {
            tracing::error!(op, error = %join_err, "library reconciler task panicked");
        }
    }
}

fn spawn_maintenance_worker(
    state: AppState,
    mut shutdown: watch::Receiver<bool>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let mut cooling_tick = interval_at(
            TokioInstant::now() + COOLING_TICK_INTERVAL,
            COOLING_TICK_INTERVAL,
        );
        cooling_tick.set_missed_tick_behavior(MissedTickBehavior::Skip);

        let mut gc_tick = interval_at(
            TokioInstant::now() + RECENTS_GC_INTERVAL,
            RECENTS_GC_INTERVAL,
        );
        gc_tick.set_missed_tick_behavior(MissedTickBehavior::Skip);

        loop {
            tokio::select! {
                _ = shutdown.changed() => {
                    if *shutdown.borrow() {
                        break;
                    }
                }
                _ = cooling_tick.tick() => {
                    run_cooling_pass(&state).await;
                }
                _ = gc_tick.tick() => {
                    run_recents_gc(&state).await;
                }
            }
        }
    })
}

async fn run_cooling_pass(state: &AppState) {
    let db = state.db.clone();
    let config = state.config.clone();
    let guard = state.guard.clone();
    let now_secs = now_unix_secs();

    let result = tokio::task::spawn_blocking(move || {
        let mut db_guard = db.lock().unwrap_or_else(PoisonError::into_inner);
        OrganizerService::process_cooling_due(&mut db_guard, &config, &guard, now_secs)
    })
    .await;

    match result {
        Ok(Ok(moved)) => {
            for resp in moved {
                if let Ok(batch_id) = Uuid::parse_str(&resp.batch_id) {
                    state.publish_event(SseEvent::LedgerExecuted {
                        batch_id,
                        ops_count: resp.moved.len(),
                    });
                }
                state.publish_event(SseEvent::ItemUpdated {
                    item_id: resp.item.item.id,
                    status: resp.item.item.status,
                });
            }
        }
        Ok(Err(err)) => {
            tracing::warn!(error = %err, "cooling maintenance pass failed");
        }
        Err(join_err) => {
            tracing::error!(error = %join_err, "cooling maintenance task panicked");
        }
    }
}

async fn run_recents_gc(state: &AppState) {
    let recent_dir = state.config.paths.recent_symlinks_dir.clone();
    let ttl_days = state.config.organizer.recent_ttl_days;
    let max_symlinks = state.config.organizer.recent_max_symlinks;
    let guard = state.guard.clone();
    let now_secs = now_unix_secs();

    let result = tokio::task::spawn_blocking(move || {
        gc_recent_symlinks(&recent_dir, ttl_days, max_symlinks, now_secs, &guard)
    })
    .await;

    match result {
        Ok(Ok(gc_stats)) => {
            let total_removed =
                gc_stats.removed_broken + gc_stats.removed_expired + gc_stats.removed_overflow;
            if total_removed > 0 || gc_stats.skipped_non_symlinks > 0 {
                tracing::info!(
                    removed_broken = gc_stats.removed_broken,
                    removed_expired = gc_stats.removed_expired,
                    removed_overflow = gc_stats.removed_overflow,
                    skipped_non_symlinks = gc_stats.skipped_non_symlinks,
                    "completed recent symlinks GC sweep"
                );
            }
        }
        Ok(Err(err)) => {
            tracing::warn!(error = %err, "recent symlinks GC sweep failed");
        }
        Err(join_err) => {
            tracing::error!(error = %join_err, "recent symlinks GC task panicked");
        }
    }
}
