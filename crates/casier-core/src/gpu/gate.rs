//! Hysteresis-backed VRAM gate and mid-batch preemption watchdog with strict
//! self-PID and self-PGID exclusion.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use casier_protocol::config::AiGpuConfig;

use crate::gpu::probe::{GpuProcessInfo, GpuSnapshot};

/// Result of evaluating whether a Tier 2 GPU batch may start.
#[derive(Debug, Clone, PartialEq)]
pub enum GateDecision {
    /// Safe to launch or reuse `llama-server`.
    Allow,
    /// An external blocked GPU application is active.
    DenyBlockedProcess(String),
    /// Available free VRAM is below the active profile's required floor.
    DenyInsufficientVram { free_mib: u64, required_mib: u64 },
    /// Sustained moving-average GPU utilization exceeds the configured ceiling.
    DenySustainedUtil { avg_pct: f32, max_pct: u8 },
}

/// Reason why an in-flight Tier 2 batch must be immediately preempted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PreemptionReason {
    /// An external blocked GPU process started during inference.
    BlockedProcess(String),
    /// Total free VRAM fell below the emergency safety floor (protects Wayland).
    EmergencyVramFloor { free_mib: u64, floor_mib: u64 },
    /// Non-self GPU processes grew beyond `external_vram_spike_mib`.
    ExternalVramSpike {
        external_mib: u64,
        baseline_mib: u64,
        delta_mib: u64,
    },
}

/// Sliding-window NVML gate enforcing hysteresis on start and zero self-preemption
/// during active `llama-server` inference.
#[derive(Debug, Clone)]
pub struct VramGate {
    window: Duration,
    max_gpu_util_avg_pct: u8,
    emergency_floor_vram_mib: u64,
    blocked_gpu_processes: Vec<String>,
    external_vram_spike_mib: u64,
    samples: VecDeque<(Instant, u32)>,
}

impl VramGate {
    /// Builds a gate directly from validated [`AiGpuConfig`] parameters.
    #[must_use]
    pub fn from_config(config: &AiGpuConfig) -> Self {
        Self::new(
            Duration::from_secs(config.gpu_util_window_secs),
            config.max_gpu_util_avg_pct,
            u64::from(config.emergency_floor_vram_mib),
            config.blocked_gpu_processes.clone(),
            config.external_vram_spike_mib,
        )
    }

    /// Constructs a gate with explicit threshold settings.
    #[must_use]
    pub fn new(
        window: Duration,
        max_gpu_util_avg_pct: u8,
        emergency_floor_vram_mib: u64,
        blocked_gpu_processes: Vec<String>,
        external_vram_spike_mib: u64,
    ) -> Self {
        let normalized_blocked = blocked_gpu_processes
            .into_iter()
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect();
        Self {
            window,
            max_gpu_util_avg_pct,
            emergency_floor_vram_mib,
            blocked_gpu_processes: normalized_blocked,
            external_vram_spike_mib,
            samples: VecDeque::new(),
        }
    }

    /// Records a utilization sample and evicts entries older than the window.
    pub fn record_sample(&mut self, snap: &GpuSnapshot, now: Instant) {
        self.prune_expired(now);
        self.samples.push_back((now, snap.gpu_util_pct));
    }

    /// Clears all buffered GPU utilization samples.
    pub fn reset_util_window(&mut self) {
        self.samples.clear();
    }

    /// Returns the moving-average GPU utilization inside `[now - window, now]`.
    #[must_use]
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    pub fn avg_util_pct(&self, now: Instant) -> Option<f32> {
        let mut sum = 0_f64;
        let mut count = 0_usize;
        for &(ts, pct) in &self.samples {
            if now.saturating_duration_since(ts) <= self.window {
                sum += f64::from(pct);
                count += 1;
            }
        }
        if count == 0 {
            None
        } else {
            Some((sum / count as f64) as f32)
        }
    }

    /// Evaluates whether a batch may start (or continue onto the next queued job).
    ///
    /// Records `snap.gpu_util_pct` into the hysteresis window, excludes `own_pid_pgid`
    /// from blocked-process matching, and allows brief spikes (e.g. Wayland 4K bursts)
    /// when the moving average remains at or below `max_gpu_util_avg_pct`.
    pub fn evaluate_start(
        &mut self,
        snap: &GpuSnapshot,
        now: Instant,
        required_free_mib: u64,
        own_pid_pgid: Option<(u32, u32)>,
    ) -> GateDecision {
        self.record_sample(snap, now);

        if let Some(blocked) = self.find_blocked_process(snap, own_pid_pgid) {
            return GateDecision::DenyBlockedProcess(blocked);
        }

        // On cold start (`own_pid_pgid == None`), require full `required_free_mib` to fit the VLM.
        // Once our own `llama-server` is already loaded in VRAM (`own_pid_pgid.is_some()`), do NOT
        // demand another `required_free_mib` on top of our own allocation — only enforce the
        // emergency compositor floor (mid-batch external spikes remain guarded separately).
        let effective_required_mib = if own_pid_pgid.is_some() {
            self.emergency_floor_vram_mib
        } else {
            required_free_mib
        };

        if snap.free_vram_mib < effective_required_mib {
            return GateDecision::DenyInsufficientVram {
                free_mib: snap.free_vram_mib,
                required_mib: effective_required_mib,
            };
        }

        if let Some(avg_pct) = self.avg_util_pct(now)
            && avg_pct > f32::from(self.max_gpu_util_avg_pct)
        {
            return GateDecision::DenySustainedUtil {
                avg_pct,
                max_pct: self.max_gpu_util_avg_pct,
            };
        }

        GateDecision::Allow
    }

    /// Checks whether an active inference batch must be preempted.
    ///
    /// Strictly excludes `proc.pid == own_pid || proc.pgid == Some(own_pgid)` when
    /// checking `blocked_gpu_processes` and computing external VRAM growth, and does
    /// not inject self-compute utilization into the start-gate moving average.
    /// Always preempts when total free VRAM drops below `emergency_floor_vram_mib`
    /// to protect the compositor (e.g. Wayland).
    #[allow(clippy::similar_names)]
    pub fn evaluate_mid_batch(
        &mut self,
        snap: &GpuSnapshot,
        now: Instant,
        own_pid: u32,
        own_pgid: u32,
        baseline_external_vram_mib: u64,
    ) -> Option<PreemptionReason> {
        self.prune_expired(now);

        if snap.free_vram_mib < self.emergency_floor_vram_mib {
            return Some(PreemptionReason::EmergencyVramFloor {
                free_mib: snap.free_vram_mib,
                floor_mib: self.emergency_floor_vram_mib,
            });
        }

        if let Some(blocked) = self.find_blocked_process(snap, Some((own_pid, own_pgid))) {
            return Some(PreemptionReason::BlockedProcess(blocked));
        }

        let current_external = external_vram_mib(snap, own_pid, own_pgid);
        let delta_mib = current_external.saturating_sub(baseline_external_vram_mib);
        if delta_mib >= self.external_vram_spike_mib {
            return Some(PreemptionReason::ExternalVramSpike {
                external_mib: current_external,
                baseline_mib: baseline_external_vram_mib,
                delta_mib,
            });
        }

        None
    }

    fn prune_expired(&mut self, now: Instant) {
        while let Some(&(ts, _)) = self.samples.front() {
            if now.saturating_duration_since(ts) > self.window {
                self.samples.pop_front();
            } else {
                break;
            }
        }
    }

    fn find_blocked_process(
        &self,
        snap: &GpuSnapshot,
        own_pid_pgid: Option<(u32, u32)>,
    ) -> Option<String> {
        for proc in &snap.processes {
            if is_own_process(proc, own_pid_pgid) {
                continue;
            }
            let name_lower = proc.name.to_ascii_lowercase();
            let cmd_lower = proc.cmdline.as_deref().map(str::to_ascii_lowercase);
            for pattern in &self.blocked_gpu_processes {
                if name_lower.contains(pattern)
                    || cmd_lower
                        .as_deref()
                        .is_some_and(|cmd| cmd.contains(pattern))
                {
                    return Some(pattern.clone());
                }
            }
        }
        None
    }
}

/// Returns `true` when `proc` matches our own managed `llama-server` PID or PGID.
#[must_use]
pub fn is_own_process(proc: &GpuProcessInfo, own_pid_pgid: Option<(u32, u32)>) -> bool {
    own_pid_pgid.is_some_and(|(own_pid, own_pgid)| {
        proc.pid == own_pid || (own_pgid > 0 && proc.pgid == Some(own_pgid))
    })
}

/// Computes total VRAM (MiB) attributed to GPU processes outside `(own_pid, own_pgid)`.
#[must_use]
#[allow(clippy::similar_names)]
pub fn external_vram_mib(snap: &GpuSnapshot, own_pid: u32, own_pgid: u32) -> u64 {
    snap.processes
        .iter()
        .filter(|proc| !is_own_process(proc, Some((own_pid, own_pgid))))
        .fold(0_u64, |acc, proc| acc.saturating_add(proc.used_vram_mib))
}
