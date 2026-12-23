//! Isolated daemon connectivity, job queue, and NVML GPU telemetry entity.
//!
//! Observed **exclusively** by `GpuPillView` (and its `GpuPopover`) and `StatusBarView`
//! so 2–3s `GpuStateChanged` SSE ticks never repaint the root shell, sidebar, or item grid.

use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use casier_protocol::{
    ConfigResponse, CpuRuntimeStatus, GpuState, GpuTelemetry, ProfileSummaryDto, StatusResponse,
    UiLocale,
};

use crate::i18n;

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
    /// Short localized display label for in-flight feedback.
    #[must_use]
    pub const fn label(self, locale: UiLocale) -> &'static str {
        let s = i18n::strings(locale);
        match self {
            Self::Drain => s.gpu_popover_drain,
            Self::Evict => s.gpu_popover_evict,
        }
    }
}

/// Isolated GPUI entity holding live NVML, CPU AI, queue, and UDS connection telemetry.
#[derive(Debug, Clone)]
pub struct TelemetryEntity {
    pub socket_path: PathBuf,
    pub locale: UiLocale,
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
    /// Monotonic 1s animation/elapsed tick incremented **only** while `active_job.is_some()`.
    pub spinner_tick: usize,
}

impl TelemetryEntity {
    /// Creates an initial connecting telemetry state for `socket_path`.
    #[must_use]
    pub fn new(socket_path: PathBuf) -> Self {
        Self {
            socket_path,
            locale: UiLocale::default(),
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
            spinner_tick: 0,
        }
    }

    /// Updates the UI locale for isolated telemetry views (`GpuPillView`, `GpuPopover`, `StatusBarView`).
    pub fn set_locale(&mut self, locale: UiLocale) {
        self.locale = locale;
    }

    /// Applies redacted `GET /v1/config` profile list, locale, and `dry_run` status.
    pub fn apply_config(&mut self, cfg: &ConfigResponse) {
        self.dry_run = cfg.dry_run;
        self.locale = cfg.locale;
        self.profiles.clone_from(&cfg.profiles);
        if let Some(ref mut gpu) = self.gpu {
            gpu.active_profile.clone_from(&cfg.active_profile);
        }
    }

    /// Applies a live `SseEvent::ConfigUpdated` notification.
    pub fn apply_config_updated(
        &mut self,
        active_profile: String,
        dry_run: bool,
        locale: Option<UiLocale>,
    ) {
        self.dry_run = dry_run;
        if let Some(loc) = locale {
            self.locale = loc;
        }
        if let Some(ref mut gpu) = self.gpu {
            gpu.active_profile = active_profile;
        }
    }

    /// Advances the compact live-activity spinner/elapsed tick (only called when `active_job.is_some()`).
    pub fn advance_spinner_tick(&mut self) {
        self.spinner_tick = self.spinner_tick.wrapping_add(1);
    }

    /// Returns `true` when `casierd` reports an actively executing `gpu_vlm` job.
    #[must_use]
    pub fn has_active_job(&self) -> bool {
        self.gpu
            .as_ref()
            .is_some_and(|g| g.active_job.is_some())
    }

    /// Returns `true` when the active VLM profile routes to a remote endpoint.
    #[must_use]
    pub fn is_remote_profile(&self) -> bool {
        if let Some(ref gpu) = self.gpu
            && gpu.is_remote
        {
            return true;
        }
        let active_id = self.gpu.as_ref().map(|g| g.active_profile.as_str());
        active_id.is_some_and(|id| {
            self.profiles
                .iter()
                .any(|p| p.id == id && p.kind == casier_protocol::VlmProfileKind::Remote)
        })
    }

    /// Returns the concise display name of the active VLM profile.
    #[must_use]
    pub fn active_profile_display(&self) -> String {
        if let Some(ref gpu) = self.gpu {
            if let Some(ref lbl) = gpu.profile_label
                && !lbl.trim().is_empty()
            {
                return lbl.clone();
            }
            if !gpu.active_profile.trim().is_empty() {
                return gpu.active_profile.clone();
            }
        }
        "—".to_owned()
    }

    /// Returns the live `gpu_vlm` pending queue count (falling back to aggregate `queued_jobs`).
    #[must_use]
    pub fn vlm_queue_count(&self) -> u64 {
        if let Some(ref gpu) = self.gpu
            && (gpu.queue_pending > 0 || gpu.cpu_queue_pending > 0 || gpu.active_job.is_some())
        {
            return gpu.queue_pending;
        }
        self.queued_jobs
    }

    /// Returns elapsed seconds for the currently running `gpu_vlm` job, if any.
    #[must_use]
    pub fn active_job_elapsed_secs(&self) -> Option<u64> {
        let started_at = self.gpu.as_ref()?.active_job.as_ref()?.started_at;
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .ok()
            .and_then(|d| i64::try_from(d.as_secs()).ok())?;
        u64::try_from(now.saturating_sub(started_at)).ok()
    }

    /// Estimates remaining seconds for the pending `gpu_vlm` queue from the rolling average.
    #[must_use]
    pub fn queue_eta_secs(&self) -> Option<u64> {
        let gpu = self.gpu.as_ref()?;
        let avg = gpu.avg_secs_per_item?;
        if !avg.is_finite() || avg <= 0.0 {
            return None;
        }
        let remaining = self
            .vlm_queue_count()
            .saturating_add(u64::from(gpu.active_job.is_some()));
        if remaining == 0 {
            return None;
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::cast_precision_loss)]
        Some((avg * remaining as f32).round() as u64)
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

    /// Short localized human-readable label for the current GPU scheduler state.
    #[must_use]
    pub fn gpu_state_label(&self) -> &'static str {
        let s = i18n::strings(self.locale);
        let Some(ref gpu) = self.gpu else {
            return s.gpu_state_unknown;
        };
        match gpu.state {
            GpuState::Idle => s.gpu_state_idle,
            GpuState::ModelLoaded => s.gpu_state_active,
            GpuState::CoolingDown => s.gpu_state_cooldown,
            GpuState::BusyExternal => s.gpu_state_busy,
            GpuState::Disabled => s.gpu_state_disabled,
            GpuState::Unavailable => s.gpu_state_unavailable,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use casier_protocol::ActiveVlmJob;
    use uuid::Uuid;

    #[test]
    fn telemetry_tracks_remote_eta_and_locale_updates() {
        let mut tel = TelemetryEntity::new(PathBuf::from("/tmp/casier-test.sock"));
        assert_eq!(tel.locale, UiLocale::En);
        assert_eq!(tel.gpu_state_label(), "NVML --");

        tel.apply_gpu_telemetry(GpuTelemetry {
            state: GpuState::ModelLoaded,
            device_name: Some("RTX 4060".to_owned()),
            free_vram_mib: Some(6400),
            total_vram_mib: Some(8188),
            util_instant_pct: Some(15),
            util_avg_pct: Some(12.0),
            util_window_secs: 8,
            active_profile: "nemochonk-95b".to_owned(),
            loaded_model: Some("remote:nemochonk-nano-95b".to_owned()),
            blocked_by_process: None,
            child_pid: None,
            preemptions: 0,
            is_remote: true,
            profile_label: Some("Nemochonk 95B".to_owned()),
            active_job: Some(ActiveVlmJob {
                item_id: Uuid::now_v7(),
                filename: "ref.png".to_owned(),
                started_at: 1_700_000_000,
                profile_label: "Nemochonk 95B".to_owned(),
                is_remote: true,
            }),
            recent_completions: Vec::new(),
            completed_session_count: 3,
            avg_secs_per_item: Some(15.0),
            last_completed_filename: Some("prev.jpg".to_owned()),
            last_completed_category: Some("ilustracao-anime".to_owned()),
            last_completed_at: Some(1_700_000_000),
            queue_pending: 10,
            cpu_queue_pending: 2,
        });

        assert!(tel.is_remote_profile());
        assert_eq!(tel.active_profile_display(), "Nemochonk 95B");
        assert_eq!(tel.vlm_queue_count(), 10);
        // 10 queued + 1 active = 11 * 15s = 165s
        assert_eq!(tel.queue_eta_secs(), Some(165));
        assert_eq!(tel.gpu_state_label(), "VLM Active");

        tel.apply_config_updated("nemochonk-95b".to_owned(), false, Some(UiLocale::PtBr));
        assert_eq!(tel.gpu_state_label(), "VLM Ativa");
    }
}
