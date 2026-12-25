use std::fs::{self, DirBuilder, OpenOptions};
use std::io::{ErrorKind, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError, RwLock, mpsc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use casier_core::CoreError;
use casier_core::CoreResult;
use casier_core::ai::{E5_DIMS, LazyCpuAiManager, SIGLIP2_DIMS};
use casier_core::audio::{AudioTranscriber, WhisperCliTranscriber};
use casier_core::db::Database;
use casier_core::extract::{CpuExtractor, FaceAiRuntime};
use casier_core::fs::guard::SelfWriteGuard;
use casier_core::gpu::{GpuProbe, LlamaServerSupervisor, NvmlProbe, VlmBackend, VramGate};
use casier_core::inbox::{Notifier, SafeUreqFetcher, UrlFetcher, ZbusNotifier};
use casier_core::search::VectorArena;
use casier_protocol::api::{CpuRuntimeStatus, GpuTelemetry, SseEvent};
use casier_protocol::config::{CasierConfig, VlmProfile};
use casier_protocol::domain::{GpuState, VectorSpace};
use tokio::sync::{Mutex as AsyncMutex, Notify, broadcast, oneshot, watch};
use uuid::Uuid;

use crate::error::DaemonError;

/// Default capacity of the daemon's live SSE broadcast channel.
pub const DEFAULT_EVENT_CHANNEL_CAPACITY: usize = 256;

/// Handle to a [`LlamaServerSupervisor`] pinned to a dedicated long-lived OS
/// thread so Linux `prctl(PR_SET_PDEATHSIG, SIGTERM)` is never triggered by
/// Tokio reaping an idle `spawn_blocking` pool thread.
pub struct OwnedLlamaSupervisor {
    cmd_tx: mpsc::Sender<SupervisorCmd>,
    join_handle: Option<std::thread::JoinHandle<()>>,
    child_pid: u32,
    child_pgid: u32,
    base_url: String,
}

enum SupervisorCmd {
    IsAlive(oneshot::Sender<bool>),
    Shutdown(Duration, oneshot::Sender<CoreResult<()>>),
}

impl OwnedLlamaSupervisor {
    /// Spawns `llama-server` and waits for `/health` on a dedicated owner thread.
    pub async fn spawn(
        bin_path: PathBuf,
        profile: VlmProfile,
        model_path: PathBuf,
        mmproj_path: Option<PathBuf>,
        bind_addr: String,
        startup_timeout: Duration,
        shutdown_grace: Duration,
    ) -> CoreResult<Self> {
        let (ready_tx, ready_rx) = oneshot::channel();
        let (cmd_tx, cmd_rx) = mpsc::channel::<SupervisorCmd>();

        let join_handle = std::thread::Builder::new()
            .name("casier-llama-owner".to_owned())
            .spawn(move || {
                let spawned = LlamaServerSupervisor::spawn(
                    &bin_path,
                    &profile,
                    &model_path,
                    mmproj_path.as_deref(),
                    &bind_addr,
                )
                .map(|sup| sup.with_shutdown_grace(shutdown_grace));

                let mut sup = match spawned {
                    Ok(sup) => sup,
                    Err(err) => {
                        let _ = ready_tx.send(Err(err));
                        return;
                    }
                };
                if let Err(err) = sup.wait_healthy(startup_timeout) {
                    let _ = sup.shutdown(shutdown_grace);
                    let _ = ready_tx.send(Err(err));
                    return;
                }

                let meta = (sup.child_pid(), sup.child_pgid(), sup.base_url().to_owned());
                if ready_tx.send(Ok(meta)).is_err() {
                    let _ = sup.shutdown(shutdown_grace);
                    return;
                }

                while let Ok(cmd) = cmd_rx.recv() {
                    match cmd {
                        SupervisorCmd::IsAlive(reply) => {
                            let _ = reply.send(sup.is_alive());
                        }
                        SupervisorCmd::Shutdown(grace, reply) => {
                            let _ = reply.send(sup.shutdown(grace));
                            break;
                        }
                    }
                }
            })
            .map_err(CoreError::Io)?;

        match ready_rx.await {
            Ok(Ok((child_pid, group_id, base_url))) => Ok(Self {
                cmd_tx,
                join_handle: Some(join_handle),
                child_pid,
                child_pgid: group_id,
                base_url,
            }),
            Ok(Err(err)) => {
                let _ = tokio::task::spawn_blocking(move || {
                    let _ = join_handle.join();
                })
                .await;
                Err(err)
            }
            Err(_) => {
                let _ = tokio::task::spawn_blocking(move || {
                    let _ = join_handle.join();
                })
                .await;
                Err(CoreError::Io(std::io::Error::other(
                    "llama-server owner thread terminated during startup",
                )))
            }
        }
    }

    /// PID of the managed `llama-server` child process.
    pub const fn child_pid(&self) -> u32 {
        self.child_pid
    }

    /// Process group ID (PGID) of the managed `llama-server` child process.
    pub const fn child_pgid(&self) -> u32 {
        self.child_pgid
    }

    /// Loopback HTTP base URL served by `llama-server`.
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Queries liveness on the owner thread (`false` if exited or owner died).
    pub async fn is_alive(&self) -> bool {
        let (tx, rx) = oneshot::channel();
        if self.cmd_tx.send(SupervisorCmd::IsAlive(tx)).is_err() {
            return false;
        }
        rx.await.unwrap_or(false)
    }

    /// Gracefully shuts down `llama-server` and joins the dedicated owner thread.
    pub async fn shutdown(mut self, grace: Duration) -> CoreResult<()> {
        let (tx, rx) = oneshot::channel();
        let send_ok = self.cmd_tx.send(SupervisorCmd::Shutdown(grace, tx)).is_ok();
        let result = if send_ok {
            rx.await.unwrap_or(Ok(()))
        } else {
            Ok(())
        };
        if let Some(handle) = self.join_handle.take() {
            let _ = tokio::task::spawn_blocking(move || {
                let _ = handle.join();
            })
            .await;
        }
        result
    }
}

/// Shared runtime state passed to Axum route handlers and background workers.
#[derive(Clone)]
pub struct AppState {
    /// Hot-swappable validated configuration with expanded filesystem paths.
    pub config_store: Arc<RwLock<Arc<CasierConfig>>>,
    /// Unexpanded configuration mirror used for clean atomic TOML persistence (preserving `~`).
    pub disk_config_store: Arc<RwLock<CasierConfig>>,
    /// Optional path to `config.toml` for atomic persistence via `/v1/config*`.
    pub config_path: Option<PathBuf>,
    /// Serializes config updates and atomic TOML writes.
    pub config_write_lock: Arc<AsyncMutex<()>>,
    /// SQLite handle guarded by a synchronous `Mutex`; always accessed inside `spawn_blocking`.
    pub db: Arc<Mutex<Database>>,
    /// Shared guard suppressing watcher feedback loops on daemon-initiated FS writes.
    pub guard: Arc<SelfWriteGuard>,
    /// Broadcast channel feeding `GET /v1/events` SSE clients.
    pub events_tx: broadcast::Sender<SseEvent>,
    /// Monotonic daemon startup instant for uptime reporting.
    pub started_at: Instant,
    /// Whether filesystem watchers are currently active.
    pub watcher_active: Arc<AtomicBool>,
    /// Optional Bearer token required exclusively on the loopback HTTP listener.
    pub http_bearer_token: Option<Arc<String>>,
    /// Shutdown signal observed by long-lived SSE streams so graceful shutdown never hangs.
    pub shutdown_rx: watch::Receiver<bool>,
    /// Contiguous `simsimd` `f16` arena holding `SigLIP` 2 (`768d`) visual vectors.
    pub visual_arena: Arc<RwLock<VectorArena>>,
    /// Contiguous `simsimd` `f16` arena holding `multilingual-e5-small` (`384d`) text vectors.
    pub text_arena: Arc<RwLock<VectorArena>>,
    /// Lazy-loaded CPU ONNX manager (supports offline mock injection in tests).
    pub cpu_ai: Arc<LazyCpuAiManager>,
    /// Lazy-loaded opt-in CPU ONNX face detection & recognition runtime (0 MiB VRAM).
    pub face_ai: Arc<FaceAiRuntime>,
    /// Shared semaphore-bounded Tier 1 CPU extractor coordinator.
    pub extractor: Arc<CpuExtractor>,
    /// Hardware or mock GPU telemetry probe for the Tier 2 VRAM gate.
    pub gpu_probe: Arc<dyn GpuProbe>,
    /// Moving-average utilization and VRAM preemption gate.
    pub vram_gate: Arc<Mutex<VramGate>>,
    /// Latest published GPU telemetry snapshot returned by `GET /v1/status`.
    pub gpu_telemetry: Arc<Mutex<GpuTelemetry>>,
    /// Managed loopback `llama-server` subprocess pinned to a dedicated owner thread.
    pub gpu_supervisor: Arc<AsyncMutex<Option<OwnedLlamaSupervisor>>>,
    /// Optional offline VLM backend override used in tests (skips spawning `llama-server`).
    pub vlm_backend_override: Option<Arc<dyn VlmBackend>>,
    /// Signal waking the Tier 2 GPU worker immediately (`POST /v1/gpu/drain`).
    pub gpu_drain_notify: Arc<Notify>,
    /// Flag requesting immediate eviction of `llama-server` (`POST /v1/gpu/evict`).
    pub gpu_evict_requested: Arc<AtomicBool>,
    /// Shared mutex serializing local `llama-server` and local GPU `whisper-cli` execution.
    pub local_gpu_lock: Arc<AsyncMutex<()>>,
    /// One-shot `whisper-cli` audio/video transcriber (mockable in offline tests).
    pub audio_transcriber: Arc<dyn AudioTranscriber>,
    /// `true` when `audio_transcriber` was overridden with a test mock (skips model file check).
    pub audio_transcriber_is_mock: bool,
    /// Signal waking the `audio_transcribe` worker immediately (`POST /v1/items/{id}/transcribe`).
    pub audio_notify: Arc<Notify>,
    /// SSRF-hardened HTTP fetcher used by `POST /v1/inbox` URL extractors.
    pub url_fetcher: Arc<dyn UrlFetcher>,
    /// Pure-Rust `zbus` desktop notifier for due event reminders.
    pub notifier: Arc<dyn Notifier>,
}

impl AppState {
    /// Constructs a new `AppState` with a fresh SSE broadcast channel, empty
    /// vector arenas, lazy CPU AI manager, config-sized CPU extractor, and `NVML` probe.
    pub fn new(
        config: Arc<CasierConfig>,
        db: Arc<Mutex<Database>>,
        guard: Arc<SelfWriteGuard>,
        http_bearer_token: Option<String>,
    ) -> Self {
        let (events_tx, _) = broadcast::channel(DEFAULT_EVENT_CHANNEL_CAPACITY);
        let (_shutdown_tx, shutdown_rx) = watch::channel(false);
        let cpu_ai = Arc::new(LazyCpuAiManager::from_config(&config));
        let face_ai = Arc::new(FaceAiRuntime::new(config.ai_cpu.intra_op_threads));
        let extractor = Arc::new(CpuExtractor::from_config(&config));
        let gpu_probe: Arc<dyn GpuProbe> = if config.ai_gpu.enabled {
            Arc::new(NvmlProbe::load())
        } else {
            Arc::new(casier_core::gpu::MockGpuProbe::unavailable())
        };
        let vram_gate = Arc::new(Mutex::new(VramGate::from_config(&config.ai_gpu)));
        let initial_gpu_state = if config.ai_gpu.enabled {
            GpuState::Unavailable
        } else {
            GpuState::Disabled
        };
        let initial_remote = config.ai_gpu.effective_remote_profile();
        let initial_is_remote = initial_remote.is_some();
        let initial_profile_label = config
            .ai_gpu
            .active_vlm_profile()
            .ok()
            .map(|p| p.display_label(&config.ai_gpu.active_profile))
            .or_else(|| initial_remote.as_ref().map(|r| r.label.clone()));
        let gpu_telemetry = Arc::new(Mutex::new(GpuTelemetry {
            state: initial_gpu_state,
            device_name: None,
            free_vram_mib: None,
            total_vram_mib: None,
            util_instant_pct: None,
            util_avg_pct: None,
            util_window_secs: config.ai_gpu.gpu_util_window_secs,
            active_profile: config.ai_gpu.active_profile.clone(),
            loaded_model: None,
            blocked_by_process: None,
            child_pid: None,
            preemptions: 0,
            is_remote: initial_is_remote,
            profile_label: initial_profile_label,
            active_job: None,
            recent_completions: Vec::new(),
            completed_session_count: 0,
            avg_secs_per_item: None,
            last_completed_filename: None,
            last_completed_category: None,
            last_completed_at: None,
            queue_pending: 0,
            cpu_queue_pending: 0,
        }));
        let disk_cfg = (*config).clone();
        Self {
            config_store: Arc::new(RwLock::new(config)),
            disk_config_store: Arc::new(RwLock::new(disk_cfg)),
            config_path: None,
            config_write_lock: Arc::new(AsyncMutex::new(())),
            db,
            guard,
            events_tx,
            started_at: Instant::now(),
            watcher_active: Arc::new(AtomicBool::new(false)),
            http_bearer_token: http_bearer_token.map(Arc::new),
            shutdown_rx,
            visual_arena: Arc::new(RwLock::new(VectorArena::new(SIGLIP2_DIMS))),
            text_arena: Arc::new(RwLock::new(VectorArena::new(E5_DIMS))),
            cpu_ai,
            face_ai,
            extractor,
            gpu_probe,
            vram_gate,
            gpu_telemetry,
            gpu_supervisor: Arc::new(AsyncMutex::new(None)),
            vlm_backend_override: None,
            gpu_drain_notify: Arc::new(Notify::new()),
            gpu_evict_requested: Arc::new(AtomicBool::new(false)),
            local_gpu_lock: Arc::new(AsyncMutex::new(())),
            audio_transcriber: Arc::new(WhisperCliTranscriber),
            audio_transcriber_is_mock: false,
            audio_notify: Arc::new(Notify::new()),
            url_fetcher: Arc::new(SafeUreqFetcher::default()),
            notifier: Arc::new(ZbusNotifier),
        }
    }

    /// Returns the latest hot-swappable expanded [`CasierConfig`].
    #[must_use]
    pub fn config(&self) -> Arc<CasierConfig> {
        self.config_store
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Returns a cloned snapshot of the unexpanded disk [`CasierConfig`] for mutations.
    #[must_use]
    pub fn disk_config(&self) -> CasierConfig {
        self.disk_config_store
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Attaches the on-disk `config.toml` path and raw unexpanded config for atomic persistence.
    #[must_use]
    pub fn with_config_file(mut self, path: PathBuf, raw_disk_config: CasierConfig) -> Self {
        self.config_path = Some(path);
        *self
            .disk_config_store
            .write()
            .unwrap_or_else(PoisonError::into_inner) = raw_disk_config;
        self
    }

    /// Resolves the owner-only `0700` directory used to store per-profile `0600` API keys.
    #[must_use]
    pub fn keys_dir(&self) -> PathBuf {
        if let Some(ref cfg_path) = self.config_path
            && let Some(parent) = cfg_path.parent()
        {
            return parent.join("keys");
        }
        casier_protocol::config::default_config_path()
            .parent()
            .map_or_else(|| PathBuf::from(".casier-keys"), |p| p.join("keys"))
    }

    /// Saves a profile's Bearer API key to `<keys_dir>/<profile_id>` with strict `0600`
    /// permissions (never logging the secret).
    pub fn save_profile_api_key(
        &self,
        profile_id: &str,
        raw_key: &str,
    ) -> Result<PathBuf, DaemonError> {
        let trimmed = raw_key.trim();
        if trimmed.is_empty() {
            return Err(DaemonError::Config("API key cannot be empty".to_owned()));
        }
        let dir = self.keys_dir();
        if !dir.exists() {
            DirBuilder::new()
                .recursive(true)
                .mode(0o700)
                .create(&dir)?;
        }
        let target = dir.join(profile_id);
        let tmp = dir.join(format!(".{profile_id}.tmp.{}", std::process::id()));
        {
            let mut f = OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .mode(0o600)
                .open(&tmp)?;
            writeln!(f, "{trimmed}")?;
            f.sync_all()?;
        }
        fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600))?;
        fs::rename(&tmp, &target)?;
        Ok(target)
    }

    /// Atomically persists `disk_cfg` to `self.config_path` (with timestamped backup) when configured.
    fn persist_config_atomically(&self, disk_cfg: &CasierConfig) -> Result<(), DaemonError> {
        let Some(ref path) = self.config_path else {
            return Ok(());
        };
        if let Some(parent) = path.parent()
            && !parent.exists()
        {
            fs::create_dir_all(parent)?;
        }
        if path.exists() {
            let backup = path.with_extension(format!("toml.bak.{}", now_unix_secs()));
            let _ = fs::copy(path, backup);
        }
        let serialized = disk_cfg.to_toml_string()?;
        let tmp = path.with_extension(format!("toml.tmp.{}", std::process::id()));
        {
            let mut f = OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .mode(0o600)
                .open(&tmp)?;
            f.write_all(serialized.as_bytes())?;
            f.sync_all()?;
        }
        fs::rename(&tmp, path)?;
        Ok(())
    }

    /// Validates, persists atomically, and hot-swaps configuration in runtime.
    ///
    /// When switching from `local` to `remote` or changing local profiles, cleanly evicts the
    /// managed `llama-server` subprocess (0 MiB VRAM) and updates `VramGate` + telemetry + SSE.
    pub async fn apply_config_update(
        &self,
        next_disk_cfg: CasierConfig,
    ) -> Result<Arc<CasierConfig>, DaemonError> {
        let _write_guard = self.config_write_lock.lock().await;
        next_disk_cfg.validate()?;
        let expanded = crate::expand_config_paths(next_disk_cfg.clone())?;
        self.persist_config_atomically(&next_disk_cfg)?;

        let prev = self.config();
        let prev_remote = prev.ai_gpu.effective_remote_profile();
        let next_remote = expanded.ai_gpu.effective_remote_profile();
        let profile_changed = prev.ai_gpu.active_profile != expanded.ai_gpu.active_profile
            || prev_remote != next_remote
            || prev.ai_gpu.active_vlm_profile().ok() != expanded.ai_gpu.active_vlm_profile().ok();

        // If switching away from local llama-server (local -> remote) or changing local profile,
        // evict the local subprocess cleanly to 0 MiB VRAM before exposing the new config.
        let should_evict_local =
            (prev_remote.is_none() && next_remote.is_some()) || (profile_changed && next_remote.is_none());
        if should_evict_local {
            self.shutdown_gpu_supervisor(Some(GpuState::Idle)).await;
        }

        let next_arc = Arc::new(expanded);
        *self
            .config_store
            .write()
            .unwrap_or_else(PoisonError::into_inner) = next_arc.clone();
        *self
            .disk_config_store
            .write()
            .unwrap_or_else(PoisonError::into_inner) = next_disk_cfg;

        {
            let mut gate = self
                .vram_gate
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            *gate = VramGate::from_config(&next_arc.ai_gpu);
        }

        let remote_label = next_remote
            .as_ref()
            .map(|r| format!("remote:{}", r.label));
        let next_profile_label = next_arc
            .ai_gpu
            .active_vlm_profile()
            .ok()
            .map(|p| p.display_label(&next_arc.ai_gpu.active_profile))
            .or_else(|| next_remote.as_ref().map(|r| r.label.clone()));
        let next_is_remote = next_remote.is_some();
        let (telemetry, _) = self.update_gpu_telemetry(|tel| {
            tel.active_profile.clone_from(&next_arc.ai_gpu.active_profile);
            tel.util_window_secs = next_arc.ai_gpu.gpu_util_window_secs;
            tel.is_remote = next_is_remote;
            tel.profile_label = next_profile_label;
            if let Some(ref lbl) = remote_label {
                tel.loaded_model = Some(lbl.clone());
                tel.blocked_by_process = None;
                tel.child_pid = None;
            } else if profile_changed {
                tel.loaded_model = None;
            }
        });

        self.publish_event(SseEvent::ConfigUpdated {
            active_profile: next_arc.ai_gpu.active_profile.clone(),
            dry_run: next_arc.general.dry_run,
            locale: Some(next_arc.general.locale),
        });
        self.publish_event(SseEvent::GpuStateChanged { telemetry });
        self.gpu_drain_notify.notify_one();

        Ok(next_arc)
    }

    /// Attaches an external shutdown receiver for long-lived SSE streams.
    #[must_use]
    pub fn with_shutdown(mut self, shutdown_rx: watch::Receiver<bool>) -> Self {
        self.shutdown_rx = shutdown_rx;
        self
    }

    /// Replaces the CPU AI manager (used for offline mock embedder injection in tests).
    #[must_use]
    pub fn with_cpu_ai(mut self, cpu_ai: Arc<LazyCpuAiManager>) -> Self {
        self.cpu_ai = cpu_ai;
        self
    }

    /// Replaces the CPU ONNX face runtime (used for offline mock detector/embedder injection).
    #[must_use]
    pub fn with_face_ai(mut self, face_ai: Arc<FaceAiRuntime>) -> Self {
        self.face_ai = face_ai;
        self
    }

    /// Replaces the CPU extractor coordinator.
    #[must_use]
    pub fn with_extractor(mut self, extractor: Arc<CpuExtractor>) -> Self {
        self.extractor = extractor;
        self
    }

    /// Replaces the GPU telemetry probe (used for offline `MockGpuProbe` tests).
    #[must_use]
    pub fn with_gpu_probe(mut self, gpu_probe: Arc<dyn GpuProbe>) -> Self {
        self.gpu_probe = gpu_probe;
        self
    }

    /// Replaces the VLM inference backend (used for offline `MockVlmBackend` tests).
    #[must_use]
    pub fn with_vlm_backend_override(mut self, backend: Arc<dyn VlmBackend>) -> Self {
        self.vlm_backend_override = Some(backend);
        self
    }

    /// Replaces the `whisper-cli` audio transcriber with an offline mock for tests.
    #[must_use]
    pub fn with_audio_transcriber(mut self, transcriber: Arc<dyn AudioTranscriber>) -> Self {
        self.audio_transcriber = transcriber;
        self.audio_transcriber_is_mock = true;
        self
    }

    /// Replaces the hysteresis VRAM gate.
    #[must_use]
    pub fn with_vram_gate(mut self, gate: VramGate) -> Self {
        self.vram_gate = Arc::new(Mutex::new(gate));
        self
    }

    /// Replaces the URL fetcher (used for offline `MockUrlFetcher` tests).
    #[must_use]
    pub fn with_url_fetcher(mut self, url_fetcher: Arc<dyn UrlFetcher>) -> Self {
        self.url_fetcher = url_fetcher;
        self
    }

    /// Replaces the desktop notifier (used for offline `MockNotifier` tests).
    #[must_use]
    pub fn with_notifier(mut self, notifier: Arc<dyn Notifier>) -> Self {
        self.notifier = notifier;
        self
    }

    /// Returns a cloned snapshot of the latest GPU telemetry.
    pub fn snapshot_gpu_telemetry(&self) -> GpuTelemetry {
        self.gpu_telemetry
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Mutates GPU telemetry and returns `(snapshot, state_changed)`.
    pub fn update_gpu_telemetry<F: FnOnce(&mut GpuTelemetry)>(&self, f: F) -> (GpuTelemetry, bool) {
        let mut guard = self
            .gpu_telemetry
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let prev_state = guard.state;
        let prev_blocked = guard.blocked_by_process.clone();
        let prev_pid = guard.child_pid;
        let prev_preemptions = guard.preemptions;
        let prev_profile = guard.active_profile.clone();
        let prev_model = guard.loaded_model.clone();
        f(&mut guard);
        let changed = guard.state != prev_state
            || guard.blocked_by_process != prev_blocked
            || guard.child_pid != prev_pid
            || guard.preemptions != prev_preemptions
            || guard.active_profile != prev_profile
            || guard.loaded_model != prev_model;
        (guard.clone(), changed)
    }

    /// Shuts down the managed `llama-server` subprocess (if any) and clears telemetry.
    pub async fn shutdown_gpu_supervisor(&self, next_state: Option<GpuState>) {
        let maybe_sup = self.gpu_supervisor.lock().await.take();
        if let Some(sup) = maybe_sup {
            let grace = Duration::from_secs(self.config().ai_gpu.shutdown_grace_secs);
            if let Err(err) = sup.shutdown(grace).await {
                tracing::warn!(error = %err, "error shutting down llama-server supervisor");
            }
        }
        let (telemetry, changed) = self.update_gpu_telemetry(|tel| {
            tel.child_pid = None;
            tel.loaded_model = None;
            if let Some(st) = next_state {
                tel.state = st;
            }
        });
        if changed {
            self.publish_event(SseEvent::GpuStateChanged { telemetry });
        }
    }

    /// Hydrates both visual and text `VectorArena`s from `item_vectors` in SQLite.
    ///
    /// Returns `(visual_vector_count, text_vector_count)`.
    pub fn hydrate_arenas_from_db(&self) -> CoreResult<(usize, usize)> {
        let db = self.db.lock().unwrap_or_else(PoisonError::into_inner);
        let visual_count = self
            .visual_arena
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .hydrate_from_db(&db, VectorSpace::VisualSiglip2)?;
        let text_count = self
            .text_arena
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .hydrate_from_db(&db, VectorSpace::TextE5)?;
        Ok((visual_count, text_count))
    }

    /// Returns a snapshot of loaded CPU embedder state and indexed vector counts.
    pub fn cpu_runtime_status(&self) -> CpuRuntimeStatus {
        let visual_vectors = self
            .visual_arena
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .len();
        let text_vectors = self
            .text_arena
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .len();
        CpuRuntimeStatus {
            visual_loaded: self.cpu_ai.is_visual_loaded(),
            text_loaded: self.cpu_ai.is_text_loaded(),
            visual_vectors,
            text_vectors,
        }
    }

    /// Incrementally inserts or overwrites a normalized `f16` vector in the matching arena.
    pub fn upsert_arena_vector(
        &self,
        space: VectorSpace,
        item_id: Uuid,
        sub_index: u32,
        norm_f16: &[u8],
    ) -> CoreResult<()> {
        let arena = match space {
            VectorSpace::VisualSiglip2 => &self.visual_arena,
            VectorSpace::TextE5 => &self.text_arena,
        };
        arena
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .upsert_f16_bytes(item_id, sub_index, norm_f16)
    }

    /// Removes all visual and text vectors for `item_id` from both in-memory arenas.
    pub fn remove_item_from_arenas(&self, item_id: Uuid) {
        self.visual_arena
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .remove_item(item_id);
        self.text_arena
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .remove_item(item_id);
    }

    /// Returns daemon uptime in whole seconds.
    pub fn uptime_secs(&self) -> u64 {
        self.started_at.elapsed().as_secs()
    }

    /// Records whether filesystem watchers are running.
    pub fn set_watcher_active(&self, active: bool) {
        self.watcher_active.store(active, Ordering::Release);
    }

    /// Returns whether filesystem watchers are currently marked active.
    pub fn is_watcher_active(&self) -> bool {
        self.watcher_active.load(Ordering::Acquire)
    }

    /// Publishes an event to all connected SSE subscribers, ignoring closed/no-subscriber cases.
    pub fn publish_event(&self, event: SseEvent) {
        let _ = self.events_tx.send(event);
    }
}

/// Returns the default `0600` bearer token file path for the optional loopback HTTP server.
pub fn default_api_token_path() -> PathBuf {
    if let Some(xdg) = std::env::var_os("XDG_DATA_HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(xdg).join("casier/api.token");
    }
    if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(home).join(".local/share/casier/api.token");
    }
    PathBuf::from(".local/share/casier/api.token")
}

/// Loads an existing HTTP bearer token from `path` or atomically generates a fresh
/// 256-bit CSPRNG hex token with mode `0600`.
pub fn load_or_create_api_token(path: &Path) -> Result<String, DaemonError> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        match fs::symlink_metadata(parent) {
            Ok(meta) => {
                if !meta.is_dir() {
                    return Err(DaemonError::HttpAuthRequired(format!(
                        "token parent `{}` is not a directory",
                        parent.display()
                    )));
                }
            }
            Err(err) if err.kind() == ErrorKind::NotFound => {
                DirBuilder::new()
                    .recursive(true)
                    .mode(0o700)
                    .create(parent)?;
            }
            Err(err) => return Err(DaemonError::Io(err)),
        }
    }

    match read_existing_token(path) {
        Ok(Some(token)) => return Ok(token),
        Ok(None) => {}
        Err(err) => return Err(err),
    }

    let token = generate_hex_token()?;
    match OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)
    {
        Ok(mut file) => {
            file.write_all(token.as_bytes())?;
            file.write_all(b"\n")?;
            file.sync_all()?;
            Ok(token)
        }
        Err(err) if err.kind() == ErrorKind::AlreadyExists => {
            // Another instance raced to create the token file; read and validate it.
            read_existing_token(path)?.ok_or_else(|| {
                DaemonError::HttpAuthRequired(format!(
                    "token file `{}` disappeared after creation race",
                    path.display()
                ))
            })
        }
        Err(err) => Err(DaemonError::Io(err)),
    }
}

fn read_existing_token(path: &Path) -> Result<Option<String>, DaemonError> {
    let meta = match fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(DaemonError::Io(err)),
    };
    if !meta.file_type().is_file() {
        return Err(DaemonError::HttpAuthRequired(format!(
            "token path `{}` must be a regular file",
            path.display()
        )));
    }
    let mode = meta.permissions().mode() & 0o777;
    if mode != 0o600 {
        tracing::warn!(
            path = %path.display(),
            mode = format_args!("{mode:04o}"),
            "tightening api.token permissions to 0600"
        );
        fs::set_permissions(path, fs::Permissions::from_mode(0o600))?;
    }
    let raw = fs::read_to_string(path)?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(DaemonError::HttpAuthRequired(format!(
            "token file `{}` is empty",
            path.display()
        )));
    }
    Ok(Some(trimmed.to_owned()))
}

fn generate_hex_token() -> Result<String, DaemonError> {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut bytes = [0u8; 32];
    getrandom::fill(&mut bytes).map_err(|err| {
        DaemonError::HttpAuthRequired(format!("failed to generate CSPRNG token: {err}"))
    })?;
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push(char::from(HEX[usize::from(byte >> 4)]));
        out.push(char::from(HEX[usize::from(byte & 0x0f)]));
    }
    Ok(out)
}

/// Constant-time byte slice equality check for bearer token verification.
pub(crate) fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = u8::from(a.len() != b.len());
    let max_len = a.len().max(b.len());
    for i in 0..max_len {
        let ab = a.get(i).copied().unwrap_or(0);
        let bb = b.get(i).copied().unwrap_or(0);
        diff |= ab ^ bb;
    }
    diff == 0
}

/// Returns current Unix timestamp in seconds (clamped to `0` if before epoch).
pub fn now_unix_secs() -> i64 {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    i64::try_from(secs).unwrap_or(i64::MAX)
}
