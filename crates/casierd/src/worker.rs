use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError, mpsc};
use std::time::{Duration, Instant};

use casier_core::ai::f32_to_f16_le_bytes;
use casier_core::db::repos::{events, files, items, jobs, tags, vectors};
use casier_core::extract::faces::{process_item_faces, should_skip_illustrated};
use casier_core::extract::pdf::render_pdf_cover;
use casier_core::extract::thumb::load_bounded_image;
use casier_core::extract::video::extract_video_keyframes;
use casier_core::fs::inspect::hash_file_blake3;
use casier_core::fs::pipeline::OrganizerService;
use casier_core::fs::symlinks::gc_recent_symlinks;
use casier_core::inbox::NotifyOutcome;
use casier_core::watch::{DownloadsWatcher, LibraryReconciler, ReconcileOutcome, WatchConfig};
use casier_protocol::api::SseEvent;
use casier_protocol::domain::{
    FileEntry, Item, ItemStatus, Job, JobKind, JobStatus, VectorRecord, VectorSpace,
};
use image::DynamicImage;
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
const CPU_JOB_POLL_INTERVAL: Duration = Duration::from_millis(500);
const IDLE_UNLOAD_CHECK_INTERVAL: Duration = Duration::from_secs(15);
pub(crate) const OCR_MARKER: &str = "\n\n[OCR]\n";

/// Spawns the background downloads watcher, library reconciler, Tier 1 CPU job
/// worker, Tier 2 GPU VLM scheduler, and periodic maintenance tasks (cooling
/// execution every 5s, idle ONNX unload every 30s, `Recentes` symlink GC every 10m).
pub fn spawn_background_workers(
    state: &AppState,
    shutdown: watch::Receiver<bool>,
) -> Vec<JoinHandle<()>> {
    let cfg = state.config();
    let watch_cfg = WatchConfig::from_casier_config(&cfg);
    ensure_watched_dirs(&watch_cfg, &cfg.paths.quarantine_dir);

    let (downloads_started, downloads_handle) =
        spawn_downloads_worker(state.clone(), &watch_cfg, shutdown.clone());
    let (reconciler_started, reconciler_handle) =
        spawn_reconciler_worker(state.clone(), &watch_cfg, shutdown.clone());
    let cpu_jobs_handle = spawn_cpu_jobs_worker(state.clone(), shutdown.clone());
    let gpu_vlm_handle = crate::gpu_worker::spawn_gpu_vlm_worker(state.clone(), shutdown.clone());
    let audio_handle =
        crate::audio_worker::spawn_audio_transcribe_worker(state.clone(), shutdown.clone());
    let reminder_handle = spawn_reminder_worker(state.clone(), shutdown.clone());
    let maintenance_handle = spawn_maintenance_worker(state.clone(), shutdown.clone());

    state.set_watcher_active(downloads_started && reconciler_started);

    let mut handles = Vec::with_capacity(7);
    if let Some(h) = downloads_handle {
        handles.push(h);
    }
    if let Some(h) = reconciler_handle {
        handles.push(h);
    }
    if cfg.mirror.notes_mode == casier_protocol::config::NotesMirrorMode::Bidirectional {
        let mirror_dir = casier_protocol::config::expand_path(&cfg.paths.notes_mirror_dir)
            .unwrap_or_else(|_| cfg.paths.notes_mirror_dir.clone());
        if let Some(h) = spawn_notes_mirror_worker(state.clone(), mirror_dir, shutdown.clone()) {
            handles.push(h);
        }
    }
    handles.push(cpu_jobs_handle);
    handles.push(gpu_vlm_handle);
    handles.push(audio_handle);
    handles.push(reminder_handle);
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

fn spawn_notes_mirror_worker(
    state: AppState,
    mirror_dir: PathBuf,
    mut shutdown: watch::Receiver<bool>,
) -> Option<JoinHandle<()>> {
    if let Err(err) = std::fs::create_dir_all(&mirror_dir) {
        tracing::warn!(path = %mirror_dir.display(), error = %err, "failed to create notes_mirror_dir");
        return None;
    }
    let mirror_watcher =
        casier_core::inbox::NotesMirrorWatcher::new(mirror_dir.clone(), state.guard.clone());
    let (std_tx, mut notify_rx) = bridge_notify_channel("casier-notes-mirror-notify");
    let os_watcher = match mirror_watcher.start_watcher(std_tx) {
        Ok(w) => w,
        Err(err) => {
            tracing::error!(path = %mirror_dir.display(), error = %err, "failed to start notes mirror watcher");
            return None;
        }
    };

    Some(tokio::spawn(async move {
        let _os_watcher = os_watcher;
        loop {
            tokio::select! {
                _ = shutdown.changed() => {
                    if *shutdown.borrow() {
                        break;
                    }
                }
                maybe_ev = notify_rx.recv() => {
                    match maybe_ev {
                        Some(Ok(event)) => {
                            let db = state.db.clone();
                            let watcher_ref = mirror_watcher.clone();
                            let updated = tokio::task::spawn_blocking(move || {
                                let mut db_guard = db.lock().unwrap_or_else(PoisonError::into_inner);
                                watcher_ref.handle_notify_event(&mut db_guard, &event)
                            })
                            .await;
                            match updated {
                                Ok(Ok(ids)) => {
                                    for item_id in ids {
                                        state.publish_event(SseEvent::ItemUpdated {
                                            item_id,
                                            status: ItemStatus::Archived,
                                        });
                                    }
                                }
                                Ok(Err(err)) => {
                                    tracing::warn!(error = %err, "failed to sync obsidian mirror edit");
                                }
                                Err(join_err) => {
                                    tracing::error!(error = %join_err, "notes mirror sync task panicked");
                                }
                            }
                        }
                        Some(Err(err)) => {
                            tracing::warn!(error = %err, "notes mirror watcher error event");
                        }
                        None => break,
                    }
                }
            }
        }
    }))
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
    let config = state.config();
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

        let mut idle_tick = interval_at(
            TokioInstant::now() + IDLE_UNLOAD_CHECK_INTERVAL,
            IDLE_UNLOAD_CHECK_INTERVAL,
        );
        idle_tick.set_missed_tick_behavior(MissedTickBehavior::Skip);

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
                _ = idle_tick.tick() => {
                    run_idle_unload_sweep(&state);
                }
                _ = gc_tick.tick() => {
                    run_recents_gc(&state).await;
                }
            }
        }
    })
}

fn spawn_cpu_jobs_worker(state: AppState, mut shutdown: watch::Receiver<bool>) -> JoinHandle<()> {
    tokio::spawn(async move {
        let mut poll_tick = interval(CPU_JOB_POLL_INTERVAL);
        poll_tick.set_missed_tick_behavior(MissedTickBehavior::Skip);

        loop {
            tokio::select! {
                _ = shutdown.changed() => {
                    if *shutdown.borrow() {
                        break;
                    }
                }
                _ = poll_tick.tick() => {
                    let mut processed_any = false;
                    while !*shutdown.borrow() {
                        let worked = process_next_cpu_job(&state).await;
                        if worked {
                            processed_any = true;
                        } else {
                            break;
                        }
                    }
                    if processed_any {
                        casier_core::ai::trim_process_heap();
                    }
                }
            }
        }
    })
}

/// Claims and executes at most one queued Tier 1 CPU job (`CpuExtract`, `CpuOcr`, `CpuEmbed`).
///
/// Returns `true` if a job was claimed and processed.
pub async fn process_next_cpu_job(state: &AppState) -> bool {
    let db = state.db.clone();
    let now_secs = now_unix_secs();
    let claimed = tokio::task::spawn_blocking(move || {
        let mut db_guard = db.lock().unwrap_or_else(PoisonError::into_inner);
        jobs::claim_next(
            db_guard.conn_mut(),
            &[
                JobKind::CpuExtract,
                JobKind::CpuOcr,
                JobKind::CpuEmbed,
                JobKind::CpuFaces,
            ],
            now_secs,
        )
    })
    .await;

    let job = match claimed {
        Ok(Ok(Some(job))) => job,
        Ok(Ok(None)) => return false,
        Ok(Err(err)) => {
            tracing::warn!(error = %err, "failed to claim Tier 1 CPU job");
            return false;
        }
        Err(join_err) => {
            tracing::error!(error = %join_err, "CPU job claim task panicked");
            return false;
        }
    };

    state.publish_event(SseEvent::JobUpdated {
        job_id: job.id,
        item_id: job.item_id,
        kind: job.kind,
        status: JobStatus::Running,
    });

    let outcome = match job.kind {
        JobKind::CpuExtract => execute_cpu_extract(state, job.item_id).await,
        JobKind::CpuOcr => execute_cpu_ocr(state, job.item_id).await,
        JobKind::CpuEmbed => execute_cpu_embed(state, job.item_id).await,
        JobKind::CpuFaces => execute_cpu_faces(state, job.item_id).await,
        JobKind::GpuVlm | JobKind::AudioTranscribe | JobKind::UrlFetch => Ok(None),
    };

    finalize_cpu_job(state, &job, outcome).await;
    true
}

async fn finalize_cpu_job(
    state: &AppState,
    job: &Job,
    outcome: casier_core::CoreResult<Option<ItemStatus>>,
) {
    let db = state.db.clone();
    let job_id = job.id;
    let item_id = job.item_id;
    let kind = job.kind;
    let attempts = job.attempts;
    let now_secs = now_unix_secs();

    match outcome {
        Ok(maybe_status) => {
            let res = tokio::task::spawn_blocking(move || {
                let db_guard = db.lock().unwrap_or_else(PoisonError::into_inner);
                jobs::complete(db_guard.conn(), job_id, now_secs)
            })
            .await;
            if let Ok(Ok(())) = res {
                state.publish_event(SseEvent::JobUpdated {
                    job_id,
                    item_id,
                    kind,
                    status: JobStatus::Done,
                });
                if let Some(status) = maybe_status {
                    state.publish_event(SseEvent::ItemUpdated { item_id, status });
                }
            } else {
                tracing::warn!(job_id, item_id = %item_id, "failed to mark CPU job done");
            }
        }
        Err(err) => {
            let err_msg = err.to_string();
            let shift = u32::try_from(attempts.clamp(0, 6)).unwrap_or(6);
            let backoff_secs = (1_i64 << shift).saturating_mul(5);
            tracing::warn!(
                job_id,
                item_id = %item_id,
                kind = %kind,
                error = %err_msg,
                backoff_secs,
                "Tier 1 CPU job failed"
            );
            let res = tokio::task::spawn_blocking(move || {
                let db_guard = db.lock().unwrap_or_else(PoisonError::into_inner);
                jobs::fail_with_backoff(db_guard.conn(), job_id, &err_msg, backoff_secs, now_secs)
            })
            .await;
            if let Ok(Ok(updated)) = res {
                state.publish_event(SseEvent::JobUpdated {
                    job_id,
                    item_id,
                    kind,
                    status: updated.status,
                });
            }
        }
    }
}

async fn load_item_and_file(
    state: &AppState,
    item_id: Uuid,
) -> casier_core::CoreResult<(Option<Item>, Option<FileEntry>)> {
    let db = state.db.clone();
    tokio::task::spawn_blocking(move || {
        let db_guard = db.lock().unwrap_or_else(PoisonError::into_inner);
        Ok((
            items::get(db_guard.conn(), item_id)?,
            files::get(db_guard.conn(), item_id)?,
        ))
    })
    .await
    .map_err(|err| casier_core::CoreError::Io(std::io::Error::other(err.to_string())))?
}

#[allow(clippy::too_many_lines)]
async fn execute_cpu_extract(
    state: &AppState,
    item_id: Uuid,
) -> casier_core::CoreResult<Option<ItemStatus>> {
    let (Some(item), Some(file)) = load_item_and_file(state, item_id).await? else {
        return Ok(None);
    };
    let path = PathBuf::from(&file.current_path);
    if item.kind == casier_protocol::domain::ItemKind::Bundle {
        if !path.is_dir() {
            return Ok(Some(item.status));
        }
        let cfg = state.config();
        let extracted = casier_core::extract::bundle::extract_bundle(&path, &cfg).await?;
        let thumb_key = extracted.thumb_key;
        let phash = extracted.phash;
        let manifest_text = extracted.manifest_text;
        let scan_meta = extracted.scan.map(|s| {
            (s.file_count, s.total_bytes, s.archetype, s.truncated, s.manifest_hash)
        });
        let db = state.db.clone();
        let now_secs = now_unix_secs();
        tokio::task::spawn_blocking(move || {
            let db_guard = db.lock().unwrap_or_else(PoisonError::into_inner);
            files::update_extraction_metadata(
                db_guard.conn(),
                item_id,
                thumb_key.as_deref(),
                phash.as_deref(),
            )?;
            if let Some(mut current) = items::get(db_guard.conn(), item_id)? {
                current.body_text = manifest_text;
                if let Some((fc, tb, arch, trunc, _)) = scan_meta {
                    let mut obj = current
                        .metadata_json
                        .as_object()
                        .cloned()
                        .unwrap_or_default();
                    obj.insert("bundle_file_count".to_owned(), serde_json::json!(fc));
                    obj.insert("bundle_total_bytes".to_owned(), serde_json::json!(tb));
                    obj.insert(
                        "bundle_archetype".to_owned(),
                        serde_json::json!(arch.as_str()),
                    );
                    obj.insert("bundle_truncated".to_owned(), serde_json::json!(trunc));
                    current.metadata_json = serde_json::Value::Object(obj);
                }
                current.updated_at = now_secs;
                items::update(db_guard.conn(), &current)?;
            }
            Ok::<_, casier_core::CoreError>(())
        })
        .await
        .map_err(|err| casier_core::CoreError::Io(std::io::Error::other(err.to_string())))??;

        if state.cpu_ai.visual_available()
            && let Some(collage) = extracted.collage_image
        {
            embed_single_visual_image(state, item_id, 0, collage).await?;
        }
        return Ok(Some(item.status));
    }
    if !path.is_file() {
        return Ok(Some(item.status));
    }

    let blake3 = if let Some(hash) = file.blake3 {
        hash
    } else {
        let p = path.clone();
        tokio::task::spawn_blocking(move || hash_file_blake3(&p))
            .await
            .map_err(|err| casier_core::CoreError::Io(std::io::Error::other(err.to_string())))??
    };
    let mime = file.mime_type.as_deref().unwrap_or("");
    let ext = file.ext.as_deref().unwrap_or("");
    let content = state
        .extractor
        .extract_file(&path, &blake3, mime, ext, &state.config())
        .await?;

    let thumb_key = content.thumb_key;
    let phash = content.phash;
    let text_content = content.text_content;
    let probed_duration = content.duration_secs;
    let db = state.db.clone();
    let now_secs = now_unix_secs();

    tokio::task::spawn_blocking(move || {
        let db_guard = db.lock().unwrap_or_else(PoisonError::into_inner);
        files::update_extraction_metadata(
            db_guard.conn(),
            item_id,
            thumb_key.as_deref(),
            phash.as_deref(),
        )?;
        if let Some(text) = text_content.as_deref().map(str::trim)
            && !text.is_empty()
            && let Some(current) = items::get(db_guard.conn(), item_id)?
        {
            let merged = merge_extracted_text(&current.body_text, text);
            if merged != current.body_text {
                items::update_body_text_and_sync_fts(db_guard.conn(), item_id, &merged, now_secs)?;
            }
        }
        Ok::<_, casier_core::CoreError>(())
    })
    .await
    .map_err(|err| casier_core::CoreError::Io(std::io::Error::other(err.to_string())))??;

    // Tier 1 zero-waste subtitle/audio cascade (sidecar -> embedded -> audio_transcribe).
    run_tier1_subtitle_cascade(state, item_id, &path, ext, probed_duration).await;

    // Opt-in low-priority CPU face detection job when enabled and models are ready.
    maybe_enqueue_cpu_faces(state, item_id, mime, ext).await;

    Ok(Some(item.status))
}

async fn maybe_enqueue_cpu_faces(state: &AppState, item_id: Uuid, mime: &str, ext: &str) {
    let cfg = state.config();
    if !cfg.ai_faces.enabled || !state.face_ai.is_ready(&cfg) {
        return;
    }
    let is_image = is_face_image_candidate(mime, ext);
    let is_video = cfg.ai_faces.include_video_keyframes && is_face_video_candidate(mime, ext);
    if !is_image && !is_video {
        return;
    }
    let db = state.db.clone();
    let now_secs = now_unix_secs();
    let _ = tokio::task::spawn_blocking(move || {
        let db_guard = db.lock().unwrap_or_else(PoisonError::into_inner);
        let _ = jobs::enqueue(
            db_guard.conn(),
            &jobs::EnqueueJob {
                item_id,
                kind: JobKind::CpuFaces,
                priority: -1,
                max_attempts: 3,
                run_after: now_secs,
            },
            now_secs,
        );
    })
    .await;
}

pub(crate) fn is_face_image_candidate(mime: &str, ext: &str) -> bool {
    let m = mime.trim().to_ascii_lowercase();
    let e = ext.trim().trim_start_matches('.').to_ascii_lowercase();
    m.starts_with("image/")
        || matches!(
            e.as_str(),
            "png" | "jpg" | "jpeg" | "webp" | "bmp" | "tif" | "tiff"
        )
}

pub(crate) fn is_face_video_candidate(mime: &str, ext: &str) -> bool {
    let m = mime.trim().to_ascii_lowercase();
    let e = ext.trim().trim_start_matches('.').to_ascii_lowercase();
    m.starts_with("video/")
        || matches!(e.as_str(), "mp4" | "mkv" | "webm" | "mov" | "avi" | "m4v")
}

async fn execute_cpu_faces(
    state: &AppState,
    item_id: Uuid,
) -> casier_core::CoreResult<Option<ItemStatus>> {
    let cfg = state.config();
    if !cfg.ai_faces.enabled {
        return Ok(None);
    }
    if !state.face_ai.is_ready(&cfg) {
        tracing::debug!(item_id = %item_id, "skipping cpu_faces job: face ONNX models missing");
        return Ok(None);
    }

    let (Some(item), Some(file)) = load_item_and_file(state, item_id).await? else {
        return Ok(None);
    };
    let path = PathBuf::from(&file.current_path);
    if !path.is_file() {
        return Ok(None);
    }

    // Check skip_illustrated before decoding media.
    let item_tags = {
        let db = state.db.clone();
        tokio::task::spawn_blocking(move || {
            let db_guard = db.lock().unwrap_or_else(PoisonError::into_inner);
            tags::list_for_item(db_guard.conn(), item_id)
                .map(|rows| rows.into_iter().map(|t| t.slug).collect::<Vec<_>>())
        })
        .await
        .map_err(|err| casier_core::CoreError::Io(std::io::Error::other(err.to_string())))??
    };
    if should_skip_illustrated(&cfg, item.category_slug.as_deref(), &item_tags) {
        return Ok(None);
    }

    let mime = file.mime_type.as_deref().unwrap_or("");
    let ext = file.ext.as_deref().unwrap_or("");
    let frames: Vec<(Option<u32>, DynamicImage)> = if is_face_image_candidate(mime, ext) {
        let p = path.clone();
        let img = tokio::task::spawn_blocking(move || load_bounded_image(&p))
            .await
            .map_err(|err| casier_core::CoreError::Io(std::io::Error::other(err.to_string())))??;
        vec![(None, img)]
    } else if cfg.ai_faces.include_video_keyframes && is_face_video_candidate(mime, ext) {
        let timeout = Duration::from_secs(cfg.ai_cpu.subprocess_timeout_secs.max(1));
        match extract_video_keyframes(&path, timeout).await {
            Ok(kf) => kf
                .into_iter()
                .enumerate()
                .map(|(idx, img)| (Some(u32::try_from(idx).unwrap_or(0)), img))
                .collect(),
            Err(err) => {
                tracing::debug!(item_id = %item_id, error = %err, "cpu_faces keyframe extract failed");
                Vec::new()
            }
        }
    } else {
        Vec::new()
    };

    if frames.is_empty() {
        return Ok(None);
    }

    let permit = state
        .cpu_ai
        .inference_semaphore()
        .acquire_owned()
        .await
        .map_err(|_| casier_core::CoreError::Conflict("cpu inference semaphore closed".to_owned()))?;
    let face_ai = state.face_ai.clone();
    let db = state.db.clone();
    let cfg_owned = (*cfg).clone();
    let now_secs = now_unix_secs();

    let detected = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let (detector, embedder) = face_ai.get_or_load(&cfg_owned)?;
        let mut db_guard = db.lock().unwrap_or_else(PoisonError::into_inner);
        process_item_faces(
            &mut db_guard,
            &cfg_owned,
            item_id,
            detector.as_ref(),
            embedder.as_ref(),
            &frames,
            now_secs,
        )
    })
    .await
    .map_err(|err| casier_core::CoreError::Io(std::io::Error::other(err.to_string())))??;

    if detected.is_empty() {
        Ok(None)
    } else {
        Ok(Some(item.status))
    }
}

#[allow(clippy::too_many_lines)]
async fn run_tier1_subtitle_cascade(
    state: &AppState,
    item_id: Uuid,
    path: &Path,
    ext: &str,
    probed_duration: Option<f64>,
) {
    use casier_core::extract::subtitles::{
        extract_embedded_subtitle, is_audio_only_ext, is_text_subtitle_ext, is_video_ext,
        parse_subtitle_file, probe_media_streams, should_enqueue_audio_transcribe,
    };
    use casier_core::extract::video::probe_video_duration_secs;
    use casier_core::fs::sidecar::group_sidecars_in_dir;
    use casier_protocol::domain::TranscriptSource;

    let is_video = is_video_ext(ext);
    let is_audio = is_audio_only_ext(ext);
    if !is_video && !is_audio {
        return;
    }

    let cfg = state.config();
    let timeout = Duration::from_secs(cfg.ai_cpu.subprocess_timeout_secs.max(1));

    // 1. Free sidecar subtitle already paired with this video (`.srt`, `.vtt`, `.ass`, `.ssa`).
    if is_video
        && let Ok(sidecars) = group_sidecars_in_dir(path)
    {
        for sc in sidecars {
            let sc_ext = sc.extension().and_then(|e| e.to_str()).unwrap_or("");
            if !is_text_subtitle_ext(sc_ext) {
                continue;
            }
            if let Ok(Some(parsed)) = parse_subtitle_file(&sc) {
                let db = state.db.clone();
                let now_secs = now_unix_secs();
                let _ = tokio::task::spawn_blocking(move || {
                    let db_guard = db.lock().unwrap_or_else(PoisonError::into_inner);
                    if let Some(current) = items::get(db_guard.conn(), item_id)? {
                        let merged = crate::audio_worker::merge_transcript_into_body(
                            &current.body_text,
                            &parsed.text,
                        );
                        items::update_transcript_and_sync_fts(
                            db_guard.conn(),
                            item_id,
                            &merged,
                            TranscriptSource::Sidecar,
                            parsed.lang_hint.as_deref(),
                            now_secs,
                        )?;
                    }
                    Ok::<_, casier_core::CoreError>(())
                })
                .await;
                // Sidecar subtitle is ready -> enqueue gpu_vlm immediately (no audio_transcribe needed).
                enqueue_gpu_vlm_for_media(state, item_id, is_video, is_audio, true).await;
                return;
            }
        }
    }

    // Check sidecar/embedded result helper: if we attached a subtitle above we already returned;
    // keep going below only when no sidecar subtitle was found.

    // 2. Probe streams for audio track + embedded textual subtitle track.
    let streams = probe_media_streams(path, timeout).await.unwrap_or_default();
    if let Some((stream_idx, lang)) = streams.text_subtitle
        && let Ok(Some(sub_text)) = extract_embedded_subtitle(path, stream_idx, timeout).await
    {
        let db = state.db.clone();
        let now_secs = now_unix_secs();
        let _ = tokio::task::spawn_blocking(move || {
            let db_guard = db.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(current) = items::get(db_guard.conn(), item_id)? {
                let merged =
                    crate::audio_worker::merge_transcript_into_body(&current.body_text, &sub_text);
                items::update_transcript_and_sync_fts(
                    db_guard.conn(),
                    item_id,
                    &merged,
                    TranscriptSource::Embedded,
                    lang.as_deref(),
                    now_secs,
                )?;
            }
            Ok::<_, casier_core::CoreError>(())
        })
        .await;
        // Subtitle is already ready -> enqueue gpu_vlm immediately (no audio_transcribe needed).
        enqueue_gpu_vlm_for_media(state, item_id, is_video, is_audio, true).await;
        return;
    }

    // 3. Only enqueue GPU `audio_transcribe` when no subtitle exists, audio is present,
    //    and duration <= `ai_audio.max_transcribe_secs`.
    //    When `audio_transcribe` IS queued, do NOT enqueue `gpu_vlm` yet — `audio_worker`
    //    chains `gpu_vlm` automatically once transcription finishes (avoids double VLM calls).
    let duration = match probed_duration {
        Some(d) => Some(d),
        None => probe_video_duration_secs(path, timeout).await.ok().flatten(),
    };
    if cfg.ai_audio.enabled
        && should_enqueue_audio_transcribe(
            duration,
            streams.has_audio,
            false,
            cfg.ai_audio.max_transcribe_secs,
        )
    {
        let db = state.db.clone();
        let now_secs = now_unix_secs();
        let _ = tokio::task::spawn_blocking(move || {
            let db_guard = db.lock().unwrap_or_else(PoisonError::into_inner);
            jobs::enqueue(
                db_guard.conn(),
                &jobs::EnqueueJob {
                    item_id,
                    kind: JobKind::AudioTranscribe,
                    priority: 5,
                    max_attempts: 3,
                    run_after: now_secs,
                },
                now_secs,
            )
        })
        .await;
        state.audio_notify.notify_one();
        return;
    }

    // No `audio_transcribe` queued (disabled, silent, or > max_transcribe_secs):
    // enqueue `gpu_vlm` directly so videos still get AI summary + tags from 3 keyframes.
    enqueue_gpu_vlm_for_media(state, item_id, is_video, is_audio, false).await;
}

/// Enqueues `gpu_vlm` for a video/audio item when enabled by `[ai_gpu]` enrichment toggles.
///
/// For pure audio items, requires either a transcript (`has_transcript == true`) to avoid
/// wasting VLM calls on silent/blank audio without visual frames.
pub(crate) async fn enqueue_gpu_vlm_for_media(
    state: &AppState,
    item_id: Uuid,
    is_video: bool,
    is_audio: bool,
    has_transcript: bool,
) {
    let cfg = state.config();
    if !cfg.ai_gpu.enabled {
        return;
    }
    let should_enrich = (is_video && cfg.ai_gpu.enrich_videos_with_vlm)
        || (is_audio && cfg.ai_gpu.enrich_audio_with_vlm && has_transcript);
    if !should_enrich {
        return;
    }

    let db = state.db.clone();
    let now_secs = now_unix_secs();
    let enqueued = tokio::task::spawn_blocking(move || {
        let db_guard = db.lock().unwrap_or_else(PoisonError::into_inner);
        jobs::enqueue(
            db_guard.conn(),
            &jobs::EnqueueJob {
                item_id,
                kind: JobKind::GpuVlm,
                priority: 0,
                max_attempts: 5,
                run_after: now_secs,
            },
            now_secs,
        )
    })
    .await;
    if enqueued.is_ok() {
        state.gpu_drain_notify.notify_one();
    }
}

async fn execute_cpu_ocr(
    state: &AppState,
    item_id: Uuid,
) -> casier_core::CoreResult<Option<ItemStatus>> {
    let cfg = state.config();
    if !cfg.ai_cpu.ocr.enabled {
        return Ok(None);
    }

    let (Some(item), Some(file)) = load_item_and_file(state, item_id).await? else {
        return Ok(None);
    };
    let path = PathBuf::from(&file.current_path);
    if !path.is_file() {
        return Ok(Some(item.status));
    }

    let timeout = Duration::from_secs(state.config().ai_cpu.subprocess_timeout_secs.max(1));
    let images = load_visual_images(
        &path,
        file.mime_type.as_deref().unwrap_or(""),
        file.ext.as_deref().unwrap_or(""),
        timeout,
        false,
    )
    .await?;
    if images.is_empty() {
        return Ok(Some(item.status));
    }

    let ocr_text = state
        .extractor
        .run_ocr_for_images(&images, &state.config())
        .await?;
    let trimmed = ocr_text.trim().to_owned();
    if trimmed.is_empty() {
        return Ok(Some(item.status));
    }

    let db = state.db.clone();
    let now_secs = now_unix_secs();
    tokio::task::spawn_blocking(move || {
        let db_guard = db.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(current) = items::get(db_guard.conn(), item_id)? {
            let merged = merge_ocr_text(&current.body_text, &trimmed);
            if merged != current.body_text {
                items::update_body_text_and_sync_fts(db_guard.conn(), item_id, &merged, now_secs)?;
            }
        }
        Ok::<_, casier_core::CoreError>(())
    })
    .await
    .map_err(|err| casier_core::CoreError::Io(std::io::Error::other(err.to_string())))??;

    Ok(Some(item.status))
}

async fn execute_cpu_embed(
    state: &AppState,
    item_id: Uuid,
) -> casier_core::CoreResult<Option<ItemStatus>> {
    let text_available = state.cpu_ai.text_available();
    let visual_available = state.cpu_ai.visual_available();
    if !text_available && !visual_available {
        tracing::debug!(item_id = %item_id, "no CPU embedding models available; skipping CpuEmbed");
        return Ok(None);
    }

    let db = state.db.clone();
    let (item_opt, file_opt, tag_slugs) = tokio::task::spawn_blocking(move || {
        let db_guard = db.lock().unwrap_or_else(PoisonError::into_inner);
        let item = items::get(db_guard.conn(), item_id)?;
        let file = files::get(db_guard.conn(), item_id)?;
        let tag_slugs: Vec<String> = tags::list_for_item(db_guard.conn(), item_id)?
            .into_iter()
            .map(|t| t.slug)
            .collect();
        Ok::<_, casier_core::CoreError>((item, file, tag_slugs))
    })
    .await
    .map_err(|err| casier_core::CoreError::Io(std::io::Error::other(err.to_string())))??;

    let Some(item) = item_opt else {
        return Ok(None);
    };

    if text_available {
        embed_text_for_item(state, &item, file_opt.as_ref(), &tag_slugs).await?;
    }
    if visual_available && let Some(ref file) = file_opt {
        if item.kind == casier_protocol::domain::ItemKind::Bundle {
            if let Some(ref tk) = file.thumb_key
                && !tk.trim().is_empty()
            {
                let cfg = state.config();
                let cache_dir = casier_protocol::expand_path(&cfg.paths.cache_dir)
                    .unwrap_or_else(|_| cfg.paths.cache_dir.clone());
                let thumb_path = cache_dir.join("thumbs").join(tk);
                if thumb_path.is_file()
                    && let Ok(Ok(img)) = tokio::task::spawn_blocking(move || {
                        casier_core::extract::thumb::load_bounded_image(&thumb_path)
                    })
                    .await
                {
                    embed_single_visual_image(state, item_id, 0, img).await?;
                }
            }
        } else {
            embed_visuals_for_item(state, item_id, file).await?;
        }
    }

    Ok(Some(item.status))
}

pub(crate) async fn embed_text_for_item(
    state: &AppState,
    item: &Item,
    file: Option<&FileEntry>,
    tag_slugs: &[String],
) -> casier_core::CoreResult<()> {
    let passage = build_embedding_passage(item, file, tag_slugs);
    if passage.is_empty() {
        return Ok(());
    }
    let permit = state
        .cpu_ai
        .inference_semaphore()
        .acquire_owned()
        .await
        .map_err(|_| casier_core::CoreError::Conflict("inference semaphore closed".to_owned()))?;
    let cpu_ai = state.cpu_ai.clone();
    let (model_id, dims, norm_f16) = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let embedder = cpu_ai.text_embedder()?;
        let vec = embedder.embed_passage(&passage)?;
        let dims = u32::try_from(vec.len()).unwrap_or(0);
        let bytes = f32_to_f16_le_bytes(&vec);
        Ok::<_, casier_core::CoreError>((embedder.model_id().to_owned(), dims, bytes))
    })
    .await
    .map_err(|err| casier_core::CoreError::Io(std::io::Error::other(err.to_string())))??;

    let record = VectorRecord {
        item_id: item.id,
        space: VectorSpace::TextE5,
        sub_index: 0,
        dims,
        norm_f16,
        model_id,
    };
    persist_and_index_vector(state, record).await
}

async fn embed_visuals_for_item(
    state: &AppState,
    item_id: Uuid,
    file: &FileEntry,
) -> casier_core::CoreResult<()> {
    let path = PathBuf::from(&file.current_path);
    if !path.is_file() {
        return Ok(());
    }
    let timeout = Duration::from_secs(state.config().ai_cpu.subprocess_timeout_secs.max(1));
    let images = load_visual_images(
        &path,
        file.mime_type.as_deref().unwrap_or(""),
        file.ext.as_deref().unwrap_or(""),
        timeout,
        true,
    )
    .await?;

    for (idx, img) in images.into_iter().enumerate() {
        let sub_index = u32::try_from(idx).unwrap_or(0);
        embed_single_visual_image(state, item_id, sub_index, img).await?;
    }
    Ok(())
}

async fn embed_single_visual_image(
    state: &AppState,
    item_id: Uuid,
    sub_index: u32,
    img: image::DynamicImage,
) -> casier_core::CoreResult<()> {
    let permit = state
        .cpu_ai
        .inference_semaphore()
        .acquire_owned()
        .await
        .map_err(|_| casier_core::CoreError::Conflict("inference semaphore closed".to_owned()))?;
    let cpu_ai = state.cpu_ai.clone();
    let (model_id, dims, norm_f16) = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let embedder = cpu_ai.visual_embedder()?;
        let vec = embedder.embed_image(&img)?;
        let dims = u32::try_from(vec.len()).unwrap_or(0);
        let bytes = f32_to_f16_le_bytes(&vec);
        Ok::<_, casier_core::CoreError>((embedder.model_id().to_owned(), dims, bytes))
    })
    .await
    .map_err(|err| casier_core::CoreError::Io(std::io::Error::other(err.to_string())))??;

    let record = VectorRecord {
        item_id,
        space: VectorSpace::VisualSiglip2,
        sub_index,
        dims,
        norm_f16,
        model_id,
    };
    persist_and_index_vector(state, record).await
}

async fn persist_and_index_vector(
    state: &AppState,
    record: VectorRecord,
) -> casier_core::CoreResult<()> {
    let db = state.db.clone();
    let space = record.space;
    let item_id = record.item_id;
    let sub_index = record.sub_index;
    let norm_copy = record.norm_f16.clone();

    tokio::task::spawn_blocking(move || {
        let db_guard = db.lock().unwrap_or_else(PoisonError::into_inner);
        vectors::upsert(db_guard.conn(), &record)
    })
    .await
    .map_err(|err| casier_core::CoreError::Io(std::io::Error::other(err.to_string())))??;

    state.upsert_arena_vector(space, item_id, sub_index, &norm_copy)
}

pub(crate) async fn load_visual_images(
    path: &Path,
    mime_type: &str,
    ext: &str,
    timeout: Duration,
    include_video: bool,
) -> casier_core::CoreResult<Vec<DynamicImage>> {
    let mime = mime_type.trim().to_ascii_lowercase();
    let ext_clean = ext.trim().trim_start_matches('.').to_ascii_lowercase();

    if mime.starts_with("image/")
        || matches!(
            ext_clean.as_str(),
            "png" | "jpg" | "jpeg" | "webp" | "gif" | "bmp" | "tif" | "tiff"
        )
    {
        let p = path.to_path_buf();
        let img = tokio::task::spawn_blocking(move || load_bounded_image(&p))
            .await
            .map_err(|err| casier_core::CoreError::Io(std::io::Error::other(err.to_string())))??;
        return Ok(vec![img]);
    }
    if mime == "application/pdf" || ext_clean == "pdf" {
        let cover = render_pdf_cover(path, timeout).await?;
        return Ok(vec![cover]);
    }
    if include_video
        && (mime.starts_with("video/")
            || matches!(
                ext_clean.as_str(),
                "mp4" | "mkv" | "webm" | "mov" | "avi" | "m4v"
            ))
    {
        return extract_video_keyframes(path, timeout).await;
    }
    Ok(Vec::new())
}

fn build_embedding_passage(item: &Item, file: Option<&FileEntry>, tag_slugs: &[String]) -> String {
    let mut parts = Vec::new();
    if !item.title.trim().is_empty() {
        parts.push(item.title.trim().to_owned());
    }
    if let Some(f) = file
        && !f.original_filename.trim().is_empty()
        && f.original_filename.trim() != item.title.trim()
    {
        parts.push(f.original_filename.trim().to_owned());
    }
    if !tag_slugs.is_empty() {
        parts.push(tag_slugs.join(" "));
    }
    if !item.summary.trim().is_empty() {
        parts.push(item.summary.trim().to_owned());
    }
    if !item.body_text.trim().is_empty() {
        parts.push(item.body_text.trim().to_owned());
    }
    parts.join("\n")
}

fn merge_extracted_text(existing_body: &str, extracted: &str) -> String {
    if existing_body.trim().is_empty() {
        return extracted.to_owned();
    }
    if let Some((_, ocr_tail)) = existing_body.split_once(OCR_MARKER) {
        return format!("{extracted}{OCR_MARKER}{ocr_tail}");
    }
    if existing_body.contains(extracted) {
        existing_body.to_owned()
    } else {
        extracted.to_owned()
    }
}

fn merge_ocr_text(existing_body: &str, ocr_text: &str) -> String {
    let base = existing_body
        .split_once(OCR_MARKER)
        .map_or(existing_body, |(head, _)| head)
        .trim_end();
    if base.is_empty() {
        ocr_text.to_owned()
    } else {
        format!("{base}{OCR_MARKER}{ocr_text}")
    }
}

fn run_idle_unload_sweep(state: &AppState) {
    let idle_secs = state.config().ai_cpu.idle_unload_secs;
    if idle_secs == 0 {
        return;
    }
    let now = Instant::now();
    let idle = Duration::from_secs(idle_secs);
    let _ = state.cpu_ai.unload_if_idle(now, idle);
    let _ = state.face_ai.unload_if_idle(now, idle);
}

fn spawn_reminder_worker(state: AppState, mut shutdown: watch::Receiver<bool>) -> JoinHandle<()> {
    tokio::spawn(async move {
        if !state.config().inbox.notifications_enabled {
            return;
        }
        let poll_secs = state.config().inbox.reminder_poll_secs.max(1);
        let mut tick = interval(Duration::from_secs(poll_secs));
        tick.set_missed_tick_behavior(MissedTickBehavior::Skip);

        loop {
            tokio::select! {
                _ = shutdown.changed() => {
                    if *shutdown.borrow() {
                        break;
                    }
                }
                _ = tick.tick() => {
                    let _ = process_due_reminders(&state).await;
                }
            }
        }
    })
}

/// Polls due unreminded events and emits desktop notifications via [`AppState::notifier`].
///
/// Marks `event_entries.reminded_at` ONLY when delivery returns [`NotifyOutcome::Sent`],
/// preventing duplicate notifications across restarts while safely retrying after
/// headless/no-D-Bus [`NotifyOutcome::Unavailable`] responses.
pub async fn process_due_reminders(state: &AppState) -> usize {
    if !state.config().inbox.notifications_enabled {
        return 0;
    }

    let now_secs = now_unix_secs();
    let db = state.db.clone();
    let due = match tokio::task::spawn_blocking(move || {
        let db_guard = db.lock().unwrap_or_else(PoisonError::into_inner);
        events::list_due_unreminded(db_guard.conn(), now_secs, 50)
    })
    .await
    {
        Ok(Ok(rows)) => rows,
        Ok(Err(err)) => {
            tracing::warn!(error = %err, "failed to query due event reminders");
            return 0;
        }
        Err(join_err) => {
            tracing::error!(error = %join_err, "reminder query task panicked");
            return 0;
        }
    };

    let mut sent_count = 0_usize;
    for (item, event) in due {
        let summary = item.title;
        let body = match event.location.as_deref().map(str::trim) {
            Some(loc) if !loc.is_empty() => format!("{} ({})", loc, event.timezone),
            _ => format!("Scheduled event ({})", event.timezone),
        };
        match state.notifier.notify(&summary, &body).await {
            Ok(NotifyOutcome::Sent) => {
                let db = state.db.clone();
                let item_id = item.id;
                let reminded_at = now_unix_secs();
                match tokio::task::spawn_blocking(move || {
                    let db_guard = db.lock().unwrap_or_else(PoisonError::into_inner);
                    events::mark_reminded(db_guard.conn(), item_id, reminded_at)
                })
                .await
                {
                    Ok(Ok(())) => sent_count += 1,
                    Ok(Err(err)) => {
                        tracing::warn!(item_id = %item.id, error = %err, "failed to persist reminded_at");
                    }
                    Err(join_err) => {
                        tracing::error!(item_id = %item.id, error = %join_err, "mark_reminded task panicked");
                    }
                }
            }
            Ok(NotifyOutcome::Unavailable) => {
                tracing::debug!(item_id = %item.id, "notification daemon unavailable; will retry");
            }
            Err(err) => {
                tracing::warn!(item_id = %item.id, error = %err, "failed to deliver reminder notification");
            }
        }
    }

    sent_count
}

async fn run_cooling_pass(state: &AppState) {
    let db = state.db.clone();
    let config = state.config();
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
    let cfg = state.config();
    let recent_dir = cfg.paths.recent_symlinks_dir.clone();
    let ttl_days = cfg.organizer.recent_ttl_days;
    let max_symlinks = cfg.organizer.recent_max_symlinks;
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
