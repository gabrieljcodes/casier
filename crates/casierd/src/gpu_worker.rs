use std::path::PathBuf;
use std::sync::PoisonError;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use casier_core::CoreError;
use casier_core::db::repos::{files, items, jobs, tags, vectors};
use casier_core::fs::pipeline::OrganizerService;
use casier_core::gpu::{
    GateDecision, GpuSnapshot, OpenAiVlmClient, PreemptionReason, TriageContext, VlmBackend,
    VlmRequest, build_classification_json_schema, build_triage_messages,
    encode_resized_image_data_url, external_vram_mib, sanitize_vlm_output,
    select_few_shot_examples,
};
use casier_core::models::list_model_status;
use casier_protocol::api::{ModelKind, SseEvent};
use casier_protocol::config::{CasierConfig, expand_path};
use casier_protocol::domain::{
    FileEntry, GpuState, ItemStatus, Job, JobKind, JobStatus, VectorSpace,
};
use tokio::sync::watch;
use tokio::task::JoinHandle;
use tokio::time::{MissedTickBehavior, interval};
use uuid::Uuid;

use crate::state::{AppState, OwnedLlamaSupervisor, now_unix_secs};
use crate::worker::{OCR_MARKER, embed_text_for_item, load_visual_images};

const GPU_SSE_THROTTLE: Duration = Duration::from_secs(3);
const WATCHDOG_POLL_INTERVAL: Duration = Duration::from_millis(200);
// Generous ceiling so reasoning-capable VLMs (which may emit reasoning_content before JSON)
// do not truncate mid-output and return empty content.
const VLM_MAX_TOKENS: u32 = 2048;

type RemoteCacheKey = (String, Option<String>, Option<String>);

struct CachedRemoteBackend {
    key: RemoteCacheKey,
    backend: std::sync::Arc<dyn VlmBackend>,
    label: String,
}

struct GpuLoopState {
    last_sse_emit: Option<Instant>,
    last_activity: Option<Instant>,
    baseline_external_vram_mib: Option<u64>,
    cached_remote: Option<CachedRemoteBackend>,
}

impl GpuLoopState {
    fn new() -> Self {
        Self {
            last_sse_emit: None,
            last_activity: None,
            baseline_external_vram_mib: None,
            cached_remote: None,
        }
    }
}

/// Spawns the Tier 2 preemptible GPU VLM scheduler and `NVML` watchdog loop.
pub fn spawn_gpu_vlm_worker(
    state: AppState,
    mut shutdown: watch::Receiver<bool>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let initial_cfg = state.config();
        if !initial_cfg.ai_gpu.enabled {
            let (telemetry, changed) = state.update_gpu_telemetry(|tel| {
                tel.state = GpuState::Disabled;
                tel.blocked_by_process = None;
                tel.child_pid = None;
                tel.loaded_model = None;
            });
            if changed {
                state.publish_event(SseEvent::GpuStateChanged { telemetry });
            }
            return;
        }

        let poll_ms = initial_cfg.ai_gpu.poll_interval_ms.max(200);
        let mut tick = interval(Duration::from_millis(poll_ms));
        tick.set_missed_tick_behavior(MissedTickBehavior::Skip);
        let mut loop_state = GpuLoopState::new();

        loop {
            tokio::select! {
                _ = shutdown.changed() => {
                    if *shutdown.borrow() {
                        break;
                    }
                }
                () = state.gpu_drain_notify.notified() => {
                    run_gpu_tick(&state, &mut loop_state, &mut shutdown).await;
                }
                _ = tick.tick() => {
                    run_gpu_tick(&state, &mut loop_state, &mut shutdown).await;
                }
            }
        }

        state.shutdown_gpu_supervisor(Some(GpuState::Idle)).await;
    })
}

async fn run_gpu_tick(
    state: &AppState,
    loop_state: &mut GpuLoopState,
    shutdown: &mut watch::Receiver<bool>,
) {
    if state.gpu_evict_requested.swap(false, Ordering::AcqRel) {
        loop_state.baseline_external_vram_mib = None;
        loop_state.last_activity = None;
        loop_state.cached_remote = None;
        state.shutdown_gpu_supervisor(Some(GpuState::Idle)).await;
        return;
    }

    let cfg = state.config();
    if state.vlm_backend_override.is_none()
        && let Some(remote_res) = build_remote_vlm_backend(&cfg, &mut loop_state.cached_remote)
    {
        run_remote_gpu_tick(state, loop_state, remote_res, shutdown).await;
        return;
    }
    loop_state.cached_remote = None;

    let snap = match probe_gpu_async(state).await {
        Ok(Some(snap)) => snap,
        Ok(None) => {
            publish_unavailable(state, loop_state);
            return;
        }
        Err(err) => {
            tracing::warn!(error = %err, "GPU probe failed");
            publish_unavailable(state, loop_state);
            return;
        }
    };

    let own_pid_pgid = current_supervisor_pid_pgid(state).await;
    let has_job = has_queued_gpu_vlm_job(state).await;

    if !has_job {
        handle_idle_tick(state, loop_state, &snap, own_pid_pgid).await;
        return;
    }

    let required_mib = match cfg.ai_gpu.effective_required_free_vram_mib() {
        Ok(mib) => mib,
        Err(err) => {
            tracing::warn!(error = %err, "invalid active VLM profile config");
            return;
        }
    };

    let (decision, avg_util) = {
        let mut gate = state
            .vram_gate
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let now = Instant::now();
        let dec = gate.evaluate_start(&snap, now, u64::from(required_mib), own_pid_pgid);
        let avg = gate.avg_util_pct(now);
        (dec, avg)
    };

    if decision != GateDecision::Allow {
        handle_gate_denied(state, loop_state, &snap, avg_util, &decision).await;
        return;
    }

    let Some(backend) = ensure_vlm_backend(state, loop_state, &snap, avg_util).await else {
        return;
    };
    let active_pid_pgid = current_supervisor_pid_pgid(state).await;
    if loop_state.baseline_external_vram_mib.is_none() {
        let baseline = match active_pid_pgid {
            Some((child_pid, child_group)) => external_vram_mib(&snap, child_pid, child_group),
            None => snap.used_vram_mib,
        };
        loop_state.baseline_external_vram_mib = Some(baseline);
    }

    let Some(job) = claim_next_gpu_vlm_job(state).await else {
        return;
    };
    state.publish_event(SseEvent::JobUpdated {
        job_id: job.id,
        item_id: job.item_id,
        kind: job.kind,
        status: JobStatus::Running,
    });

    let baseline = loop_state.baseline_external_vram_mib.unwrap_or(0);
    run_claimed_gpu_job(
        state,
        loop_state,
        &job,
        backend,
        active_pid_pgid,
        baseline,
        shutdown,
    )
    .await;
    if has_queued_gpu_vlm_job(state).await {
        state.gpu_drain_notify.notify_one();
    }
}

fn build_remote_vlm_backend(
    config: &CasierConfig,
    cache: &mut Option<CachedRemoteBackend>,
) -> Option<casier_core::CoreResult<(std::sync::Arc<dyn VlmBackend>, String)>> {
    let remote = config.ai_gpu.effective_remote_profile()?;

    let mut api_key = remote
        .api_key_env
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(|var| std::env::var(var).ok())
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());

    if api_key.is_none()
        && let Some(ref key_path) = remote.api_key_file
    {
        match expand_path(key_path)
            .map_err(CoreError::from)
            .and_then(|p| std::fs::read_to_string(p).map_err(CoreError::Io))
        {
            Ok(contents) => {
                let trimmed = contents.trim().to_owned();
                if !trimmed.is_empty() {
                    api_key = Some(trimmed);
                }
            }
            Err(err) => {
                *cache = None;
                return Some(Err(CoreError::Io(std::io::Error::other(format!(
                    "failed reading remote profile api_key_file: {err}"
                )))));
            }
        }
    }

    let cache_key: RemoteCacheKey = (remote.base_url.clone(), remote.model.clone(), api_key.clone());
    if let Some(cached) = cache.as_ref()
        && cached.key == cache_key
    {
        return Some(Ok((std::sync::Arc::clone(&cached.backend), cached.label.clone())));
    }

    let client = match OpenAiVlmClient::new_remote(&remote.base_url, remote.model, api_key) {
        Ok(c) => c,
        Err(err) => {
            *cache = None;
            return Some(Err(err));
        }
    };
    let label = client.display_label();
    let backend: std::sync::Arc<dyn VlmBackend> = std::sync::Arc::new(client);
    *cache = Some(CachedRemoteBackend {
        key: cache_key,
        backend: std::sync::Arc::clone(&backend),
        label: label.clone(),
    });
    Some(Ok((backend, label)))
}

#[allow(clippy::too_many_lines)]
async fn run_remote_gpu_tick(
    state: &AppState,
    loop_state: &mut GpuLoopState,
    remote_res: casier_core::CoreResult<(std::sync::Arc<dyn VlmBackend>, String)>,
    shutdown: &mut watch::Receiver<bool>,
) {
    let (backend, remote_label) = match remote_res {
        Ok(pair) => pair,
        Err(err) => {
            tracing::warn!(error = %err, "remote VLM backend configuration failed");
            publish_unavailable(state, loop_state);
            return;
        }
    };

    let snap = probe_gpu_async(state).await.ok().flatten();
    if !has_queued_gpu_vlm_job(state).await {
        let (telemetry, changed) = state.update_gpu_telemetry(|tel| {
            if let Some(ref s) = snap {
                apply_snapshot(tel, s, None);
            }
            tel.state = GpuState::Idle;
            tel.blocked_by_process = None;
            tel.child_pid = None;
            tel.loaded_model = Some(remote_label.clone());
        });
        maybe_publish_telemetry(state, loop_state, telemetry, changed);
        return;
    }

    let Some(job) = claim_next_gpu_vlm_job(state).await else {
        return;
    };
    let (telemetry, changed) = state.update_gpu_telemetry(|tel| {
        if let Some(ref s) = snap {
            apply_snapshot(tel, s, None);
        }
        tel.state = GpuState::ModelLoaded;
        tel.blocked_by_process = None;
        tel.child_pid = None;
        tel.loaded_model = Some(remote_label);
    });
    maybe_publish_telemetry(state, loop_state, telemetry, changed);
    state.publish_event(SseEvent::JobUpdated {
        job_id: job.id,
        item_id: job.item_id,
        kind: job.kind,
        status: JobStatus::Running,
    });

    let prepared = match prepare_vlm_request(state, job.item_id).await {
        Ok(Some(req)) => req,
        Ok(None) => {
            complete_gpu_job(state, &job, None).await;
            if has_queued_gpu_vlm_job(state).await {
                state.gpu_drain_notify.notify_one();
            }
            return;
        }
        Err(err) => {
            fail_gpu_job(state, &job, &err.to_string()).await;
            return;
        }
    };

    let req_for_task = prepared.request;
    let classify_handle = tokio::task::spawn_blocking(move || backend.classify(&req_for_task));
    tokio::pin!(classify_handle);

    let classify_res = loop {
        tokio::select! {
            res = &mut classify_handle => break Some(res),
            _ = shutdown.changed() => {
                if *shutdown.borrow() {
                    requeue_preempted_gpu_job(state, &job, "daemon shutting down", GpuState::Idle).await;
                    return;
                }
            }
            () = state.gpu_drain_notify.notified() => {
                if state.gpu_evict_requested.swap(false, Ordering::AcqRel) {
                    requeue_preempted_gpu_job(state, &job, "manual eviction requested", GpuState::Idle).await;
                    return;
                }
            }
        }
    };

    let raw_json = match classify_res {
        Some(Ok(Ok(json))) => json,
        Some(Ok(Err(err))) => {
            fail_gpu_job(state, &job, &err.to_string()).await;
            return;
        }
        Some(Err(join_err)) => {
            fail_gpu_job(
                state,
                &job,
                &format!("remote VLM classify task panicked: {join_err}"),
            )
            .await;
            return;
        }
        None => return,
    };

    finish_claimed_gpu_job(
        state,
        loop_state,
        &job,
        &prepared.file,
        &prepared.allowed_categories,
        &raw_json,
    )
    .await;

    if has_queued_gpu_vlm_job(state).await {
        state.gpu_drain_notify.notify_one();
    }
}

async fn handle_idle_tick(
    state: &AppState,
    loop_state: &mut GpuLoopState,
    snap: &GpuSnapshot,
    own_pid_pgid: Option<(u32, u32)>,
) {
    let avg_util = {
        let mut gate = state
            .vram_gate
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let now = Instant::now();
        gate.record_sample(snap, now);
        gate.avg_util_pct(now)
    };

    let idle_limit = Duration::from_secs(state.config().ai_gpu.idle_shutdown_secs);
    let next_state = if own_pid_pgid.is_some() {
        let timed_out = loop_state
            .last_activity
            .is_some_and(|ts| ts.elapsed() >= idle_limit);
        if timed_out {
            loop_state.baseline_external_vram_mib = None;
            loop_state.last_activity = None;
            state.shutdown_gpu_supervisor(Some(GpuState::Idle)).await;
            GpuState::Idle
        } else {
            GpuState::CoolingDown
        }
    } else {
        GpuState::Idle
    };

    update_and_maybe_publish(
        state,
        loop_state,
        snap,
        avg_util,
        next_state,
        None,
        own_pid_pgid.map(|(pid, _)| pid),
    );
}

async fn handle_gate_denied(
    state: &AppState,
    loop_state: &mut GpuLoopState,
    snap: &GpuSnapshot,
    avg_util: Option<f32>,
    decision: &GateDecision,
) {
    let blocked = match decision {
        GateDecision::DenyBlockedProcess(name) => Some(name.clone()),
        GateDecision::DenyInsufficientVram { .. }
        | GateDecision::DenySustainedUtil { .. }
        | GateDecision::Allow => None,
    };
    if matches!(decision, GateDecision::DenyBlockedProcess(_))
        || snap.free_vram_mib < u64::from(state.config().ai_gpu.emergency_floor_vram_mib)
    {
        loop_state.baseline_external_vram_mib = None;
        state
            .shutdown_gpu_supervisor(Some(GpuState::BusyExternal))
            .await;
    }
    let child_pid = current_supervisor_pid_pgid(state).await.map(|(pid, _)| pid);
    update_and_maybe_publish(
        state,
        loop_state,
        snap,
        avg_util,
        GpuState::BusyExternal,
        blocked,
        child_pid,
    );
}

async fn ensure_vlm_backend(
    state: &AppState,
    loop_state: &mut GpuLoopState,
    snap: &GpuSnapshot,
    avg_util: Option<f32>,
) -> Option<std::sync::Arc<dyn VlmBackend>> {
    let cfg = state.config();
    if let Some(ref override_backend) = state.vlm_backend_override {
        let model_name = cfg
            .ai_gpu
            .active_vlm_profile()
            .ok()
            .map(|p| p.model_id.clone());
        let (telemetry, changed) = state.update_gpu_telemetry(|tel| {
            apply_snapshot(tel, snap, avg_util);
            tel.state = GpuState::ModelLoaded;
            tel.blocked_by_process = None;
            tel.loaded_model = model_name;
        });
        maybe_publish_telemetry(state, loop_state, telemetry, changed);
        return Some(override_backend.clone());
    }

    let mut sup_guard = state.gpu_supervisor.lock().await;
    if let Some(ref sup) = *sup_guard {
        if sup.is_alive().await {
            let base = sup.base_url().to_owned();
            let pid = sup.child_pid();
            drop(sup_guard);
            if let Ok(client) = OpenAiVlmClient::new(&base) {
                update_and_maybe_publish(
                    state,
                    loop_state,
                    snap,
                    avg_util,
                    GpuState::ModelLoaded,
                    None,
                    Some(pid),
                );
                return Some(std::sync::Arc::new(client));
            }
            return None;
        }
        *sup_guard = None;
    }
    drop(sup_guard);

    let Some((model_path, mmproj_path)) = resolve_active_vlm_paths(&cfg) else {
        tracing::debug!("active VLM GGUF model not installed; keeping gpu_vlm jobs queued");
        publish_unavailable(state, loop_state);
        return None;
    };

    let Ok(profile) = cfg.ai_gpu.active_vlm_profile().cloned() else {
        publish_unavailable(state, loop_state);
        return None;
    };
    let bin_path = cfg.ai_gpu.llama_server_bin.clone();
    let bind_addr = cfg.ai_gpu.bind_addr.clone();
    let startup_timeout = Duration::from_secs(profile.startup_timeout_secs);
    let grace = Duration::from_secs(cfg.ai_gpu.shutdown_grace_secs);
    let model_label = profile.model_id.clone();

    let sup = match OwnedLlamaSupervisor::spawn(
        bin_path,
        profile,
        model_path,
        mmproj_path,
        bind_addr,
        startup_timeout,
        grace,
    )
    .await
    {
        Ok(sup) => sup,
        Err(err) => {
            tracing::warn!(error = %err, "failed to start llama-server supervisor");
            publish_unavailable(state, loop_state);
            return None;
        }
    };

    let base = sup.base_url().to_owned();
    let pid = sup.child_pid();
    *state.gpu_supervisor.lock().await = Some(sup);
    let (telemetry, changed) = state.update_gpu_telemetry(|tel| {
        apply_snapshot(tel, snap, avg_util);
        tel.state = GpuState::ModelLoaded;
        tel.blocked_by_process = None;
        tel.child_pid = Some(pid);
        tel.loaded_model = Some(model_label);
    });
    maybe_publish_telemetry(state, loop_state, telemetry, changed);

    OpenAiVlmClient::new(&base)
        .ok()
        .map(|c| std::sync::Arc::new(c) as std::sync::Arc<dyn VlmBackend>)
}

async fn run_claimed_gpu_job(
    state: &AppState,
    loop_state: &mut GpuLoopState,
    job: &Job,
    backend: std::sync::Arc<dyn VlmBackend>,
    own_pid_pgid: Option<(u32, u32)>,
    baseline_external_vram_mib: u64,
    shutdown: &mut watch::Receiver<bool>,
) {
    let prepared = match prepare_vlm_request(state, job.item_id).await {
        Ok(Some(req)) => req,
        Ok(None) => {
            complete_gpu_job(state, job, None).await;
            return;
        }
        Err(err) => {
            fail_gpu_job(state, job, &err.to_string()).await;
            return;
        }
    };

    let req_for_task = prepared.request;
    let classify_handle = tokio::task::spawn_blocking(move || backend.classify(&req_for_task));
    tokio::pin!(classify_handle);

    let mut watchdog_tick = interval(WATCHDOG_POLL_INTERVAL);
    watchdog_tick.set_missed_tick_behavior(MissedTickBehavior::Skip);
    // Consume the immediate first tick so preemption checks wait one watchdog interval.
    watchdog_tick.tick().await;

    let mut preemption_reason: Option<(String, GpuState)> = None;
    let classify_res = loop {
        tokio::select! {
            res = &mut classify_handle => break Some(res),
            _ = shutdown.changed() => {
                if *shutdown.borrow() {
                    preemption_reason = Some(("daemon shutting down".to_owned(), GpuState::Idle));
                    break None;
                }
            }
            () = state.gpu_drain_notify.notified() => {
                if state.gpu_evict_requested.swap(false, Ordering::AcqRel) {
                    preemption_reason = Some(("manual GPU eviction requested".to_owned(), GpuState::Idle));
                    break None;
                }
            }
            _ = watchdog_tick.tick() => {
                if state.gpu_evict_requested.swap(false, Ordering::AcqRel) {
                    preemption_reason = Some(("manual GPU eviction requested".to_owned(), GpuState::Idle));
                    break None;
                }
                if let Some(reason) = poll_mid_batch_preemption(
                    state,
                    own_pid_pgid,
                    baseline_external_vram_mib,
                ).await {
                    preemption_reason = Some((reason, GpuState::BusyExternal));
                    break None;
                }
            }
        }
    };

    if let Some((reason, next_state)) = preemption_reason {
        loop_state.baseline_external_vram_mib = None;
        loop_state.last_activity = None;
        state.shutdown_gpu_supervisor(Some(next_state)).await;
        requeue_preempted_gpu_job(state, job, &reason, next_state).await;
        return;
    }

    let raw_json = match classify_res {
        Some(Ok(Ok(json))) => json,
        Some(Ok(Err(err))) => {
            fail_gpu_job(state, job, &err.to_string()).await;
            return;
        }
        Some(Err(join_err)) => {
            fail_gpu_job(
                state,
                job,
                &format!("VLM classify task panicked: {join_err}"),
            )
            .await;
            return;
        }
        None => return,
    };

    finish_claimed_gpu_job(
        state,
        loop_state,
        job,
        &prepared.file,
        &prepared.allowed_categories,
        &raw_json,
    )
    .await;
}

async fn finish_claimed_gpu_job(
    state: &AppState,
    loop_state: &mut GpuLoopState,
    job: &Job,
    file: &FileEntry,
    allowed_categories: &[String],
    raw_json: &str,
) {
    let cfg = state.config();
    let sanitized = match sanitize_vlm_output(
        raw_json,
        &file.original_filename,
        file.ext.as_deref(),
        allowed_categories,
        cfg.organizer.rename_generic_only,
    ) {
        Ok(out) => out,
        Err(err) => {
            fail_gpu_job(state, job, &err.to_string()).await;
            return;
        }
    };

    let db = state.db.clone();
    let config = cfg;
    let item_id = job.item_id;
    let now_secs = now_unix_secs();
    let persist_res = tokio::task::spawn_blocking(move || {
        let mut db_guard = db.lock().unwrap_or_else(PoisonError::into_inner);
        OrganizerService::persist_vlm_triage(
            &mut db_guard,
            &config,
            item_id,
            &sanitized.category,
            sanitized.suggested_filename.as_deref(),
            &sanitized.summary,
            &sanitized.tags,
            sanitized.confidence,
            now_secs,
        )
    })
    .await;

    match persist_res {
        Ok(Ok(detail)) => {
            loop_state.last_activity = Some(Instant::now());
            if state.cpu_ai.text_available() {
                let tag_slugs: Vec<String> = detail.tags.iter().map(|t| t.slug.clone()).collect();
                if let Err(err) =
                    embed_text_for_item(state, &detail.item, detail.file.as_ref(), &tag_slugs).await
                {
                    tracing::warn!(item_id = %item_id, error = %err, "post-VLM text re-embed failed");
                }
            }
            complete_gpu_job(state, job, Some(detail.item.status)).await;
        }
        Ok(Err(err)) => fail_gpu_job(state, job, &err.to_string()).await,
        Err(join_err) => {
            fail_gpu_job(
                state,
                job,
                &format!("persist VLM task panicked: {join_err}"),
            )
            .await;
        }
    }
}

struct PreparedVlmRequest {
    request: VlmRequest,
    file: FileEntry,
    allowed_categories: Vec<String>,
}

async fn prepare_vlm_request(
    state: &AppState,
    item_id: Uuid,
) -> casier_core::CoreResult<Option<PreparedVlmRequest>> {
    let cfg = state.config();
    let config = cfg.clone();
    let db = state.db.clone();
    let loaded = tokio::task::spawn_blocking(move || {
        let db_guard = db.lock().unwrap_or_else(PoisonError::into_inner);
        let conn = db_guard.conn();
        let Some(item) = items::get(conn, item_id)? else {
            return Ok::<_, CoreError>(None);
        };
        let Some(file) = files::get(conn, item_id)? else {
            return Ok(None);
        };
        let canonical_tags: Vec<String> =
            tags::list_canonical_top(conn, config.ai_gpu.max_canonical_tags)?
                .into_iter()
                .map(|t| t.slug)
                .collect();
        let query_embed = vectors::get_by_item_space(conn, item_id, VectorSpace::TextE5)?
            .into_iter()
            .next()
            .map(|r| r.norm_f16);
        let few_shot = select_few_shot_examples(
            &db_guard,
            query_embed.as_deref(),
            config.ai_gpu.few_shot_examples,
        )?;
        Ok(Some((item, file, canonical_tags, few_shot)))
    })
    .await
    .map_err(|err| CoreError::Io(std::io::Error::other(err.to_string())))??;

    let Some((item, file, canonical_tags, few_shot)) = loaded else {
        return Ok(None);
    };

    let image_data_url = build_image_data_url_for_file(state, &file).await;
    let (extracted_text, ocr_text) = split_body_text(&item.body_text);
    let allowed_categories: Vec<String> = cfg
        .categories
        .iter()
        .map(|c| c.slug.clone())
        .collect();
    let category_descriptions: Vec<(String, String)> = cfg
        .categories
        .iter()
        .map(|c| (c.slug.clone(), c.description.clone()))
        .collect();

    let ctx = TriageContext {
        original_filename: file.original_filename.clone(),
        validated_ext: file.ext.clone(),
        origin_domain: item.origin_domain.clone(),
        mime_type: file.mime_type.clone(),
        ocr_text,
        extracted_text,
        allowed_categories: allowed_categories.clone(),
        category_descriptions,
        canonical_tags,
        few_shot_examples: few_shot,
        image_data_url,
    };

    let profile = cfg.ai_gpu.active_vlm_profile().ok();
    let reasoning_off = profile
        .and_then(|p| p.reasoning_mode.as_deref())
        .is_none_or(|m| m != "on");
    let timeout_secs = cfg
        .ai_gpu
        .effective_remote_profile()
        .map(|r| r.timeout_secs)
        .or_else(|| profile.map(|p| p.request_timeout_secs))
        .unwrap_or(60);
    let request = VlmRequest {
        messages: build_triage_messages(&ctx, &cfg.ai_gpu),
        json_schema: build_classification_json_schema(&allowed_categories),
        max_tokens: VLM_MAX_TOKENS,
        timeout: Duration::from_secs(timeout_secs),
        reasoning_off,
    };

    Ok(Some(PreparedVlmRequest {
        request,
        file,
        allowed_categories,
    }))
}

async fn build_image_data_url_for_file(state: &AppState, file: &FileEntry) -> Option<String> {
    let path = PathBuf::from(&file.current_path);
    if !path.is_file() {
        return None;
    }
    let cfg = state.config();
    let timeout = Duration::from_secs(cfg.ai_cpu.subprocess_timeout_secs.max(1));
    let mut images = load_visual_images(
        &path,
        file.mime_type.as_deref().unwrap_or(""),
        file.ext.as_deref().unwrap_or(""),
        timeout,
        true,
    )
    .await
    .ok()?;
    let img = images.drain(..).next()?;
    let max_edge = cfg.ai_gpu.max_image_edge_px;
    tokio::task::spawn_blocking(move || encode_resized_image_data_url(&img, max_edge))
        .await
        .ok()?
        .ok()
}

fn split_body_text(body: &str) -> (Option<String>, Option<String>) {
    if body.trim().is_empty() {
        return (None, None);
    }
    if let Some((head, tail)) = body.split_once(OCR_MARKER) {
        let extracted = (!head.trim().is_empty()).then(|| head.trim().to_owned());
        let ocr = (!tail.trim().is_empty()).then(|| tail.trim().to_owned());
        (extracted, ocr)
    } else {
        (Some(body.trim().to_owned()), None)
    }
}

async fn poll_mid_batch_preemption(
    state: &AppState,
    own_pid_pgid: Option<(u32, u32)>,
    baseline_external_vram_mib: u64,
) -> Option<String> {
    let Ok(Some(snap)) = probe_gpu_async(state).await else {
        return None;
    };
    let (child_pid, child_group) = own_pid_pgid.unwrap_or((0, 0));
    let reason = {
        let mut gate = state
            .vram_gate
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        gate.evaluate_mid_batch(
            &snap,
            Instant::now(),
            child_pid,
            child_group,
            baseline_external_vram_mib,
        )
    };
    reason.map(|r| match r {
        PreemptionReason::BlockedProcess(name) => format!("blocked GPU process detected: {name}"),
        PreemptionReason::EmergencyVramFloor {
            free_mib,
            floor_mib,
        } => format!("emergency VRAM floor hit ({free_mib} MiB < {floor_mib} MiB)"),
        PreemptionReason::ExternalVramSpike {
            external_mib,
            baseline_mib,
            delta_mib,
        } => format!(
            "external VRAM spike ({external_mib} MiB vs baseline {baseline_mib} MiB, +{delta_mib} MiB)"
        ),
    })
}

async fn requeue_preempted_gpu_job(
    state: &AppState,
    job: &Job,
    reason: &str,
    next_state: GpuState,
) {
    let backoff = i64::try_from(state.config().ai_gpu.preemption_backoff_secs).unwrap_or(15);
    let run_after = now_unix_secs().saturating_add(backoff);
    let job_id = job.id;
    let item_id = job.item_id;
    let kind = job.kind;
    let reason_owned = reason.to_owned();
    let db = state.db.clone();
    let res = tokio::task::spawn_blocking(move || {
        let db_guard = db.lock().unwrap_or_else(PoisonError::into_inner);
        jobs::requeue_preempted(db_guard.conn(), job_id, run_after, &reason_owned)
    })
    .await;
    if let Ok(Ok(_)) = res {
        let (telemetry, _) = state.update_gpu_telemetry(|tel| {
            tel.preemptions = tel.preemptions.saturating_add(1);
            tel.state = next_state;
            tel.child_pid = None;
            tel.loaded_model = None;
        });
        state.publish_event(SseEvent::GpuStateChanged { telemetry });
        state.publish_event(SseEvent::JobUpdated {
            job_id,
            item_id,
            kind,
            status: JobStatus::Queued,
        });
    } else {
        tracing::warn!(job_id, item_id = %item_id, "failed to requeue preempted gpu_vlm job");
    }
}

async fn complete_gpu_job(state: &AppState, job: &Job, maybe_status: Option<ItemStatus>) {
    let db = state.db.clone();
    let job_id = job.id;
    let item_id = job.item_id;
    let kind = job.kind;
    let now_secs = now_unix_secs();
    if let Ok(Ok(())) = tokio::task::spawn_blocking(move || {
        let db_guard = db.lock().unwrap_or_else(PoisonError::into_inner);
        jobs::complete(db_guard.conn(), job_id, now_secs)
    })
    .await
    {
        state.publish_event(SseEvent::JobUpdated {
            job_id,
            item_id,
            kind,
            status: JobStatus::Done,
        });
        if let Some(status) = maybe_status {
            state.publish_event(SseEvent::ItemUpdated { item_id, status });
        }
    }
}

async fn fail_gpu_job(state: &AppState, job: &Job, err_msg: &str) {
    let shift = u32::try_from(job.attempts.clamp(0, 6)).unwrap_or(6);
    let backoff_secs = (1_i64 << shift).saturating_mul(5);
    let db = state.db.clone();
    let job_id = job.id;
    let item_id = job.item_id;
    let kind = job.kind;
    let msg = err_msg.to_owned();
    let now_secs = now_unix_secs();
    tracing::warn!(job_id, item_id = %item_id, error = %msg, "gpu_vlm job failed");
    if let Ok(Ok(updated)) = tokio::task::spawn_blocking(move || {
        let db_guard = db.lock().unwrap_or_else(PoisonError::into_inner);
        jobs::fail_with_backoff(db_guard.conn(), job_id, &msg, backoff_secs, now_secs)
    })
    .await
    {
        state.publish_event(SseEvent::JobUpdated {
            job_id,
            item_id,
            kind,
            status: updated.status,
        });
    }
}

async fn probe_gpu_async(state: &AppState) -> casier_core::CoreResult<Option<GpuSnapshot>> {
    let probe = state.gpu_probe.clone();
    tokio::task::spawn_blocking(move || probe.probe())
        .await
        .map_err(|err| CoreError::Io(std::io::Error::other(err.to_string())))?
}

async fn current_supervisor_pid_pgid(state: &AppState) -> Option<(u32, u32)> {
    let mut guard = state.gpu_supervisor.lock().await;
    if let Some(ref sup) = *guard {
        if sup.is_alive().await {
            return Some((sup.child_pid(), sup.child_pgid()));
        }
        *guard = None;
    }
    None
}

async fn has_queued_gpu_vlm_job(state: &AppState) -> bool {
    let db = state.db.clone();
    let now_secs = now_unix_secs();
    tokio::task::spawn_blocking(move || {
        let db_guard = db.lock().unwrap_or_else(PoisonError::into_inner);
        let found: Option<i64> = db_guard
            .conn()
            .query_row(
                "SELECT 1 FROM jobs WHERE kind = ?1 AND status = ?2 AND run_after <= ?3 LIMIT 1",
                (
                    JobKind::GpuVlm.as_str(),
                    JobStatus::Queued.as_str(),
                    now_secs,
                ),
                |row| row.get(0),
            )
            .ok();
        found.is_some()
    })
    .await
    .unwrap_or(false)
}

async fn claim_next_gpu_vlm_job(state: &AppState) -> Option<Job> {
    let db = state.db.clone();
    let now_secs = now_unix_secs();
    tokio::task::spawn_blocking(move || {
        let mut db_guard = db.lock().unwrap_or_else(PoisonError::into_inner);
        jobs::claim_next(db_guard.conn_mut(), &[JobKind::GpuVlm], now_secs)
    })
    .await
    .ok()?
    .ok()?
}

fn resolve_active_vlm_paths(config: &CasierConfig) -> Option<(PathBuf, Option<PathBuf>)> {
    let profile = config.ai_gpu.active_vlm_profile().ok()?;
    let target_id = profile.model_id.to_ascii_lowercase();
    let statuses = list_model_status(config, false);
    let model_path = profile
        .model_path_override
        .as_deref()
        .and_then(|p| expand_path(p).ok())
        .or_else(|| {
            statuses
                .iter()
                .find(|s| {
                    s.kind == ModelKind::Vlm && s.id.eq_ignore_ascii_case(&target_id) && s.installed
                })
                .map(|s| s.path.clone())
        })?;
    if !model_path.is_file() {
        return None;
    }
    let mmproj_path = profile
        .mmproj_path_override
        .as_deref()
        .and_then(|p| expand_path(p).ok())
        .filter(|p| p.is_file())
        .or_else(|| {
            statuses
                .iter()
                .find(|s| {
                    s.kind == ModelKind::Mmproj
                        && s.id.eq_ignore_ascii_case(&target_id)
                        && s.installed
                })
                .map(|s| s.path.clone())
        });
    Some((model_path, mmproj_path))
}

fn apply_snapshot(
    tel: &mut casier_protocol::api::GpuTelemetry,
    snap: &GpuSnapshot,
    avg: Option<f32>,
) {
    tel.free_vram_mib = u32::try_from(snap.free_vram_mib).ok();
    tel.total_vram_mib = u32::try_from(snap.total_vram_mib).ok();
    tel.util_instant_pct = u8::try_from(snap.gpu_util_pct.min(100)).ok();
    tel.util_avg_pct = avg;
}

fn publish_unavailable(state: &AppState, loop_state: &mut GpuLoopState) {
    let (telemetry, changed) = state.update_gpu_telemetry(|tel| {
        tel.state = GpuState::Unavailable;
        tel.blocked_by_process = None;
        tel.child_pid = None;
        tel.loaded_model = None;
    });
    maybe_publish_telemetry(state, loop_state, telemetry, changed);
}

fn update_and_maybe_publish(
    state: &AppState,
    loop_state: &mut GpuLoopState,
    snap: &GpuSnapshot,
    avg_util: Option<f32>,
    next_state: GpuState,
    blocked_by_process: Option<String>,
    child_pid: Option<u32>,
) {
    let (telemetry, changed) = state.update_gpu_telemetry(|tel| {
        apply_snapshot(tel, snap, avg_util);
        tel.state = next_state;
        tel.blocked_by_process = blocked_by_process;
        tel.child_pid = child_pid;
    });
    maybe_publish_telemetry(state, loop_state, telemetry, changed);
}

fn maybe_publish_telemetry(
    state: &AppState,
    loop_state: &mut GpuLoopState,
    telemetry: casier_protocol::api::GpuTelemetry,
    changed: bool,
) {
    let now = Instant::now();
    let throttled_due = state.events_tx.receiver_count() > 0
        && loop_state
            .last_sse_emit
            .is_none_or(|ts| now.duration_since(ts) >= GPU_SSE_THROTTLE);
    if changed || throttled_due {
        loop_state.last_sse_emit = Some(now);
        state.publish_event(SseEvent::GpuStateChanged { telemetry });
    }
}
