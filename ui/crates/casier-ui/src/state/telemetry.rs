//! Isolated daemon connectivity, job queue, and NVML GPU telemetry entity.
//!
//! Observed **exclusively** by `GpuPillView` (and its `GpuPopover`) and `StatusBarView`
//! so 2–3s `GpuStateChanged` SSE ticks never repaint the root shell, sidebar, or item grid.

use std::path::PathBuf;

use casier_protocol::{
    ConfigResponse, CpuRuntimeStatus, GpuState, GpuTelemetry, ProfileSummaryDto, StatusResponse,
};

/// Live UDS / SSE connectivity state to `casierd`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConnectionState {
    /// Initial handshake in progress.
    Connecting,
    /// Connected to `casierd` and receiving live SSE events.
    Connected {
        /// Daemon semantic version reported in `SseEvent::Connected`.
        version: String,
    },
    /// Stream dropped or daemon restarting; retrying with exponential backoff.
    Reconnecting {
        /// 1-based reconnect attempt counter.
        attempt: u32,
        /// Concise diagnostic message from the last attempt.
        last_error: String,
    },
    /// Daemon socket does not exist or refused connection.
    Offline {
        /// Configured Unix Domain Socket path.
        socket_path: PathBuf,
        /// Human-readable reason.
        reason: String,
    },
}

impl ConnectionState {
    /// Returns `true` when the live SSE stream is connected.
    #[must_use]
    pub const fn is_connected(&self) -> bool {
        matches!(self, Self::Connected { .. })
    }
}

/// GPU scheduler manual control operation triggered from `GpuPopover`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuControlAction {
    /// `POST /v1/gpu/drain`
    Drain,
    /// `POST /v1/gpu/evict`
    Evict,
}

impl GpuControlAction {
    /// Short display label for in-flight feedback.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Drain => "Drain fila",
            Self::Evict => "Evict VRAM",
        }
    }
}

/// Isolated GPUI entity holding live NVML, CPU AI, queue, and UDS connection telemetry.
#[derive(Debug, Clone)]
pub struct TelemetryEntity {
    pub socket_path: PathBuf,
    pub connection: ConnectionState,
    pub gpu: Option<GpuTelemetry>,
    pub cpu_ai: Option<CpuRuntimeStatus>,
    pub queued_jobs: u64,
    pub running_jobs: u64,
    pub failed_jobs: u64,
    pub total_items: u64,
    pub dry_run: bool,
    pub watcher_active: bool,
    pub gpu_action_in_flight: Option<GpuControlAction>,
    pub gpu_action_feedback: Option<Result<String, String>>,
    /// Registered VLM profiles hydrated from `GET /v1/config` (API keys redacted).
    pub profiles: Vec<ProfileSummaryDto>,
    /// Profile slug currently being hot-swapped via `PATCH /v1/config`, if any.
    pub profile_switch_in_flight: Option<String>,
    /// Monotonic counter incremented on each applied `GpuStateChanged` update (useful for tests).
    pub gpu_updates_received: u64,
}

impl TelemetryEntity {
    /// Creates an initial connecting telemetry state for `socket_path`.
    #[must_use]
    pub fn new(socket_path: PathBuf) -> Self {
        Self {
            socket_path,
            connection: ConnectionState::Connecting,
            gpu: None,
            cpu_ai: None,
            queued_jobs: 0,
            running_jobs: 0,
            failed_jobs: 0,
            total_items: 0,
            dry_run: false,
            watcher_active: false,
            gpu_action_in_flight: None,
            gpu_action_feedback: None,
            profiles: Vec::new(),
            profile_switch_in_flight: None,
            gpu_updates_received: 0,
        }
    }

    /// Applies redacted `GET /v1/config` profile list and `dry_run` status.
    pub fn apply_config(&mut self, cfg: &ConfigResponse) {
        self.dry_run = cfg.dry_run;
        self.profiles.clone_from(&cfg.profiles);
        if let Some(ref mut gpu) = self.gpu {
            gpu.active_profile.clone_from(&cfg.active_profile);
        }
    }

    /// Applies a live `SseEvent::ConfigUpdated` notification.
    pub fn apply_config_updated(&mut self, active_profile: String, dry_run: bool) {
        self.dry_run = dry_run;
        if let Some(ref mut gpu) = self.gpu {
            gpu.active_profile = active_profile;
        }
    }

    /// Updates UDS/SSE connection status.
    pub fn set_connection(&mut self, next: ConnectionState) {
        self.connection = next;
    }

    /// Applies a full `GET /v1/status` snapshot (e.g. during initial hydration or SSE reconnect).
    pub fn apply_status(&mut self, status: StatusResponse) {
        self.dry_run = status.dry_run;
        self.gpu = Some(status.gpu);
        self.cpu_ai = status.cpu_ai;
        self.queued_jobs = status.queued_jobs;
        self.running_jobs = status.running_jobs;
        self.failed_jobs = status.failed_jobs;
        self.total_items = status.total_items;
        self.watcher_active = status.watcher_active;
    }

    /// Applies a live `SseEvent::GpuStateChanged` snapshot.
    pub fn apply_gpu_telemetry(&mut self, telemetry: GpuTelemetry) {
        self.gpu = Some(telemetry);
        self.gpu_updates_received = self.gpu_updates_received.saturating_add(1);
    }

    /// Marks a manual GPU control action as in-flight and clears stale feedback.
    pub fn begin_gpu_action(&mut self, action: GpuControlAction) {
        self.gpu_action_in_flight = Some(action);
        self.gpu_action_feedback = None;
    }

    /// Completes the in-flight GPU control action, updating state/feedback inline.
    pub fn finish_gpu_action(
        &mut self,
        result: Result<(GpuState, String), String>,
    ) {
        self.gpu_action_in_flight = None;
        match result {
            Ok((next_state, message)) => {
                if let Some(ref mut gpu) = self.gpu {
                    gpu.state = next_state;
                }
                self.gpu_action_feedback = Some(Ok(message));
            }
            Err(err) => {
                self.gpu_action_feedback = Some(Err(err));
            }
        }
    }

    /// Formats a concise tabular VRAM label (e.g. `"0.0/8.0 GiB"` or `"--"`).
    #[must_use]
    pub fn vram_summary(&self) -> String {
        let Some(ref gpu) = self.gpu else {
            return "--".to_owned();
        };
        match (gpu.free_vram_mib, gpu.total_vram_mib) {
            (Some(free), Some(total)) if total > 0 => {
                let used = total.saturating_sub(free);
                let used_gib = f64::from(used) / 1024.0;
                let total_gib = f64::from(total) / 1024.0;
                format!("{used_gib:.1}/{total_gib:.1} GiB")
            }
            _ => "--".to_owned(),
        }
    }

    /// Short human-readable label for the current GPU scheduler state.
    #[must_use]
    pub fn gpu_state_label(&self) -> &'static str {
        let Some(ref gpu) = self.gpu else {
            return "NVML --";
        };
        match gpu.state {
            GpuState::Idle => "NVML Idle",
            GpuState::ModelLoaded => "VLM Ativa",
            GpuState::CoolingDown => "Cooldown",
            GpuState::BusyExternal => "GPU Ocupada",
            GpuState::Disabled => "GPU Deslig.",
            GpuState::Unavailable => "Sem NVML",
        }
    }
}
