//! One-shot GPU-gated `audio_transcribe` background worker (`whisper-cli`).
//!
//! Releases **100% of VRAM (`0 MiB`)** between jobs, passes through `VramGate` with
//! mid-job preemption (0 net increment to `attempts`), serializes with local `llama-server`
//! when the active VLM profile is local, and runs freely in parallel when VLM is remote.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, PoisonError};
use std::time::{Duration, Instant};

use casier_core::CoreError;
use casier_core::audio::TranscribeRequest;
use casier_core::db::repos::{files, items, jobs, tags};
use casier_core::gpu::{GateDecision, GpuSnapshot};
use casier_protocol::api::SseEvent;
use casier_protocol::config::{CasierConfig, expand_path};
use casier_protocol::domain::{
    ItemStatus, Job, JobKind, JobStatus, TranscriptSource,
};
use tokio::sync::watch;
use tokio::task::JoinHandle;
use tokio::time::{MissedTickBehavior, interval};

use crate::state::{AppState, now_unix_secs};
use crate::worker::embed_text_for_item;

const POLL_INTERVAL: Duration = Duration::from_secs(2);
const WATCHDOG_INTERVAL: Duration = Duration::from_millis(200);
const PREEMPTION_BACKOFF_SECS: i64 = 15;

/// Section marker separating transcribed speech inside `items.body_text` (FTS5 / E5).
pub const TRANSCRIPT_MARKER: &str = "\n\n[TRANSCRIPT]\n";

/// Spawns the Tier 2 GPU-gated `audio_transcribe` worker loop.
pub fn spawn_audio_transcribe_worker(
    state: AppState,
    mut shutdown: watch::Receiver<bool>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let mut tick = interval(POLL_INTERVAL);
        tick.set_missed_tick_behavior(MissedTickBehavior::Skip);

        loop {
            tokio::select! {
                _ = shutdown.changed() => {
                    if *shutdown.borrow() {
                        break;
                    }
                }
                () = state.audio_notify.notified() => {
                    run_audio_tick(&state, &mut shutdown).await;
                }
                _ = tick.tick() => {
                    run_audio_tick(&state, &mut shutdown).await;
                }
            }
        }
    })
}

/// Resolves the GGML Whisper model path and optional Silero VAD path inside `models_dir`.
#[must_use]
pub fn resolve_whisper_models(config: &CasierConfig) -> (PathBuf, Option<PathBuf>) {
    let models_dir = expand_path(&config.paths.models_dir)
        .unwrap_or_else(|_| config.paths.models_dir.clone());
    let model_name = match config.ai_audio.model_profile.as_str() {
        "whisper-large" => "ggml-large-v3-q5_0.bin",
        _ => "ggml-large-v3-turbo-q8_0.bin",
    };
    let model_path = models_dir.join("whisper").join(model_name);
    let vad_path = models_dir.join("whisper").join("ggml-silero-v5.1.2.bin");
    (model_path, vad_path.is_file().then_some(vad_path))
}

/// Merges a clean transcript into `existing_body` under [`TRANSCRIPT_MARKER`] without duplication.
#[must_use]
pub fn merge_transcript_into_body(existing_body: &str, transcript: &str) -> String {
    let clean = transcript.trim();
    if clean.is_empty() {
        return existing_body.to_owned();
    }
    if let Some(pos) = existing_body.find(TRANSCRIPT_MARKER) {
        let prefix = existing_body[..pos].trim_end();
        if prefix.is_empty() {
            format!("[TRANSCRIPT]\n{clean}")
        } else {
            format!("{prefix}{TRANSCRIPT_MARKER}{clean}")
        }
    } else if existing_body.trim().is_empty() {
        format!("[TRANSCRIPT]\n{clean}")
    } else {
        format!("{}{TRANSCRIPT_MARKER}{clean}", existing_body.trim_end())
    }
}

#[allow(clippy::too_many_lines)]
async fn run_audio_tick(state: &AppState, shutdown: &mut watch::Receiver<bool>) {
    let cfg = state.config();
    if !cfg.ai_audio.enabled {
        return;
    }

    let (model_path, vad_model_path) = resolve_whisper_models(&cfg);
    // Do not claim jobs if neither a mock override nor the downloaded model exists yet.
    if !state.audio_transcriber_is_mock && !model_path.is_file() {
        return;
    }

    if !has_queued_audio_job(state).await {
        return;
    }

    // Serialize with local llama-server ONLY when active VLM profile is local AND whisper uses GPU.
    let vlm_is_remote = cfg.ai_gpu.effective_remote_profile().is_some();
    let _local_gpu_guard = if cfg.ai_audio.use_gpu && !vlm_is_remote {
        let Ok(guard) = state.local_gpu_lock.try_lock() else {
            return;
        };
        Some(guard)
    } else {
        None
    };

    if cfg.ai_audio.use_gpu {
        // Confirm VramGate allows starting whisper-cli on RTX 4060.
        let Ok(Some(snap)) = probe_gpu_async(state).await else {
            return;
        };
        let decision = {
            let mut gate = state
                .vram_gate
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            gate.evaluate_start(
                &snap,
                Instant::now(),
                u64::from(cfg.ai_audio.required_free_vram_mib),
                None,
            )
        };
        if decision != GateDecision::Allow {
            return;
        }
    }

    let Some(job) = claim_next_audio_job(state).await else {
        return;
    };
    state.publish_event(SseEvent::JobUpdated {
        job_id: job.id,
        item_id: job.item_id,
        kind: job.kind,
        status: JobStatus::Running,
    });

    let loaded = {
        let db = state.db.clone();
        let item_id = job.item_id;
        tokio::task::spawn_blocking(move || {
            let db_guard = db.lock().unwrap_or_else(PoisonError::into_inner);
            Ok::<_, CoreError>((
                items::get(db_guard.conn(), item_id)?,
                files::get(db_guard.conn(), item_id)?,
            ))
        })
        .await
    };
    let Ok(Ok((maybe_item, maybe_file))) = loaded else {
        fail_audio_job(state, &job, "failed loading item/file for transcription").await;
        return;
    };
    let (Some(_item), Some(file)) = (maybe_item, maybe_file) else {
        complete_audio_job(state, &job, None).await;
        return;
    };

    let req = TranscribeRequest {
        media_path: PathBuf::from(&file.current_path),
        model_path,
        vad_model_path,
        whisper_bin: cfg.ai_audio.whisper_bin.clone(),
        use_gpu: cfg.ai_audio.use_gpu,
        language: cfg.ai_audio.language.clone(),
        no_speech_thold: cfg.ai_audio.no_speech_thold,
        timeout: Duration::from_secs(cfg.ai_audio.timeout_secs),
        write_srt_sidecar: cfg.ai_audio.write_srt_sidecar,
    };

    let transcriber = state.audio_transcriber.clone();
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let cancel_for_task = Arc::clone(&cancel_flag);
    let task_handle =
        tokio::task::spawn_blocking(move || transcriber.transcribe(&req, cancel_for_task));
    tokio::pin!(task_handle);

    let mut watchdog = interval(WATCHDOG_INTERVAL);
    watchdog.set_missed_tick_behavior(MissedTickBehavior::Skip);
    watchdog.tick().await;

    let mut preempted_reason: Option<String> = None;
    let res = loop {
        tokio::select! {
            out = &mut task_handle => break Some(out),
            _ = shutdown.changed() => {
                if *shutdown.borrow() {
                    cancel_flag.store(true, Ordering::Release);
                    preempted_reason = Some("daemon shutting down".to_owned());
                    let _ = task_handle.await;
                    break None;
                }
            }
            _ = watchdog.tick() => {
                if state.gpu_evict_requested.load(Ordering::Acquire) {
                    cancel_flag.store(true, Ordering::Release);
                    preempted_reason = Some("manual GPU eviction requested".to_owned());
                    let _ = task_handle.await;
                    break None;
                }
                if cfg.ai_audio.use_gpu
                    && let Ok(Some(snap)) = probe_gpu_async(state).await
                {
                    let reason = check_audio_preemption(state, &snap);
                    if let Some(r) = reason {
                        cancel_flag.store(true, Ordering::Release);
                        preempted_reason = Some(r);
                        let _ = task_handle.await;
                        break None;
                    }
                }
            }
        }
    };

    if let Some(reason) = preempted_reason {
        requeue_preempted_audio_job(state, &job, &reason).await;
        return;
    }

    match res {
        Some(Ok(Ok(output))) => {
            let transcript_text = output.text.trim().to_owned();
            let had_new_transcript = !transcript_text.is_empty();
            let lang = output.language.clone();
            let item_id = job.item_id;
            let now_secs = now_unix_secs();
            let db = state.db.clone();
            let updated_item = tokio::task::spawn_blocking(move || {
                let db_guard = db.lock().unwrap_or_else(PoisonError::into_inner);
                let Some(current) = items::get(db_guard.conn(), item_id)? else {
                    return Ok::<_, CoreError>(None);
                };
                if !transcript_text.is_empty() {
                    let merged = merge_transcript_into_body(&current.body_text, &transcript_text);
                    items::update_transcript_and_sync_fts(
                        db_guard.conn(),
                        item_id,
                        &merged,
                        TranscriptSource::Whisper,
                        lang.as_deref(),
                        now_secs,
                    )?;
                }
                let updated = items::get(db_guard.conn(), item_id)?;
                let tag_slugs = tags::list_for_item(db_guard.conn(), item_id)?
                    .into_iter()
                    .map(|t| t.slug)
                    .collect::<Vec<_>>();
                Ok(updated.map(|it| (it, tag_slugs)))
            })
            .await;

            match updated_item {
                Ok(Ok(Some((it, tag_slugs)))) => {
                    if state.cpu_ai.text_available()
                        && let Err(err) =
                            embed_text_for_item(state, &it, Some(&file), &tag_slugs).await
                    {
                        tracing::warn!(item_id = %item_id, error = %err, "post-transcript E5 re-embed failed");
                    }
                    complete_audio_job(state, &job, Some(it.status)).await;
                    let ext = file.ext.as_deref().unwrap_or("");
                    let is_video = casier_core::extract::subtitles::is_video_ext(ext);
                    let is_audio = casier_core::extract::subtitles::is_audio_only_ext(ext);
                    let has_transcript = had_new_transcript || it.transcript_source.is_some();
                    crate::worker::enqueue_gpu_vlm_for_media(
                        state,
                        item_id,
                        is_video,
                        is_audio,
                        has_transcript,
                    )
                    .await;
                }
                Ok(Ok(None)) => complete_audio_job(state, &job, None).await,
                Ok(Err(err)) => fail_audio_job(state, &job, &err.to_string()).await,
                Err(err) => fail_audio_job(state, &job, &err.to_string()).await,
            }
        }
        Some(Ok(Err(err))) => fail_audio_job(state, &job, &err.to_string()).await,
        Some(Err(join_err)) => {
            fail_audio_job(state, &job, &format!("transcribe task panicked: {join_err}")).await;
        }
        None => {}
    }

    if has_queued_audio_job(state).await {
        state.audio_notify.notify_one();
    }
}

fn check_audio_preemption(state: &AppState, snap: &GpuSnapshot) -> Option<String> {
    let mut gate = state
        .vram_gate
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    gate.evaluate_mid_batch(snap, Instant::now(), 0, 0, snap.used_vram_mib)
        .map(|r| match r {
            casier_core::gpu::PreemptionReason::BlockedProcess(name) => {
                format!("blocked GPU process active: {name}")
            }
            casier_core::gpu::PreemptionReason::EmergencyVramFloor {
                free_mib,
                floor_mib,
            } => format!("emergency VRAM floor breached: {free_mib} MiB < {floor_mib} MiB"),
            casier_core::gpu::PreemptionReason::ExternalVramSpike {
                external_mib,
                baseline_mib,
                delta_mib,
            } => format!(
                "external VRAM spike ({external_mib} MiB vs baseline {baseline_mib} MiB, +{delta_mib} MiB)"
            ),
        })
}

async fn has_queued_audio_job(state: &AppState) -> bool {
    let db = state.db.clone();
    let now_secs = now_unix_secs();
    tokio::task::spawn_blocking(move || {
        let db_guard = db.lock().unwrap_or_else(PoisonError::into_inner);
        let count: i64 = db_guard
            .conn()
            .query_row(
                "SELECT COUNT(*) FROM jobs WHERE kind = ?1 AND status = 'queued' AND run_after <= ?2",
                [JobKind::AudioTranscribe.as_str(), &now_secs.to_string()],
                |r| r.get(0),
            )
            .unwrap_or(0);
        count > 0
    })
    .await
    .unwrap_or(false)
}

async fn claim_next_audio_job(state: &AppState) -> Option<Job> {
    let db = state.db.clone();
    let now_secs = now_unix_secs();
    tokio::task::spawn_blocking(move || {
        let mut db_guard = db.lock().unwrap_or_else(PoisonError::into_inner);
        jobs::claim_next(db_guard.conn_mut(), &[JobKind::AudioTranscribe], now_secs).ok().flatten()
    })
    .await
    .ok()
    .flatten()
}

async fn requeue_preempted_audio_job(state: &AppState, job: &Job, reason: &str) {
    let run_after = now_unix_secs().saturating_add(PREEMPTION_BACKOFF_SECS);
    let db = state.db.clone();
    let job_id = job.id;
    let item_id = job.item_id;
    let kind = job.kind;
    let msg = reason.to_owned();
    if let Ok(Ok(_)) = tokio::task::spawn_blocking(move || {
        let db_guard = db.lock().unwrap_or_else(PoisonError::into_inner);
        jobs::requeue_preempted(db_guard.conn(), job_id, run_after, &msg)
    })
    .await
    {
        state.publish_event(SseEvent::JobUpdated {
            job_id,
            item_id,
            kind,
            status: JobStatus::Queued,
        });
    }
}

async fn complete_audio_job(state: &AppState, job: &Job, maybe_status: Option<ItemStatus>) {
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

async fn fail_audio_job(state: &AppState, job: &Job, err_msg: &str) {
    let shift = u32::try_from(job.attempts.clamp(0, 6)).unwrap_or(6);
    let backoff_secs = (1_i64 << shift).saturating_mul(5);
    let db = state.db.clone();
    let job_id = job.id;
    let item_id = job.item_id;
    let kind = job.kind;
    let msg = err_msg.to_owned();
    let now_secs = now_unix_secs();
    tracing::warn!(job_id, item_id = %item_id, error = %msg, "audio_transcribe job failed");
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
