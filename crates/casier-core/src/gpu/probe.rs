//! NVML GPU telemetry probing via runtime `libloading` with graceful degradation.

use std::collections::{HashMap, VecDeque};
use std::ffi::{c_uint, c_void};
use std::fs::File;
use std::io::Read;
use std::mem::size_of;
use std::ptr;
use std::sync::Mutex;

use libloading::{Library, Symbol};

use crate::error::{CoreError, CoreResult};

const NVML_CANDIDATE_PATHS: &[&str] = &[
    "/run/opengl-driver/lib/libnvidia-ml.so.1",
    "libnvidia-ml.so.1",
    "libnvidia-ml.so",
];

const NVML_SUCCESS: c_uint = 0;
const NVML_ERROR_NOT_SUPPORTED: c_uint = 3;
const NVML_ERROR_INSUFFICIENT_SIZE: c_uint = 7;
const NVML_VALUE_NOT_AVAILABLE: u64 = u64::MAX;

const INITIAL_PROCESS_CAP: usize = 32;
const MAX_PROCESS_CAP: usize = 4096;
const MAX_PROCESS_RETRIES: usize = 8;
const MAX_PROC_READ_BYTES: usize = 4096;
const MIB_BYTES: u64 = 1024 * 1024;

/// Single process currently holding a compute or graphics context on the GPU.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuProcessInfo {
    /// OS process ID reported by `NVML`.
    pub pid: u32,
    /// Process group ID parsed from `/proc/<pid>/stat`, when available.
    pub pgid: Option<u32>,
    /// Short process name from `/proc/<pid>/comm` (empty if unreadable).
    pub name: String,
    /// Bounded command line from `/proc/<pid>/cmdline`, when readable.
    pub cmdline: Option<String>,
    /// GPU memory attributed to this process in MiB (`0` if unavailable).
    pub used_vram_mib: u64,
}

/// Point-in-time GPU memory, utilization, and active process snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuSnapshot {
    /// Total device VRAM in MiB.
    pub total_vram_mib: u64,
    /// Used device VRAM in MiB.
    pub used_vram_mib: u64,
    /// Free device VRAM in MiB.
    pub free_vram_mib: u64,
    /// Instantaneous GPU compute utilization percentage (`0..=100`).
    pub gpu_util_pct: u32,
    /// Deduplicated list of active compute and graphics processes.
    pub processes: Vec<GpuProcessInfo>,
}

/// Abstraction over live `NVML` telemetry and offline test mocks.
pub trait GpuProbe: Send + Sync {
    /// Returns a GPU snapshot, or `Ok(None)` when `NVML` is unavailable.
    fn probe(&self) -> CoreResult<Option<GpuSnapshot>>;
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct NvmlMemoryV2 {
    version: c_uint,
    total: u64,
    reserved: u64,
    free: u64,
    used: u64,
}

#[allow(clippy::cast_possible_truncation)]
const NVML_MEMORY_V2_VERSION: c_uint = (size_of::<NvmlMemoryV2>() as c_uint) | (2_u32 << 24);

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct NvmlUtilization {
    gpu: c_uint,
    memory: c_uint,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct NvmlProcessInfoV3 {
    pid: c_uint,
    used_gpu_memory: u64,
    gpu_instance_id: c_uint,
    compute_instance_id: c_uint,
}

type FnNvmlInitV2 = unsafe extern "C" fn() -> c_uint;
type FnNvmlShutdown = unsafe extern "C" fn() -> c_uint;
type FnDeviceGetHandleByIndexV2 = unsafe extern "C" fn(c_uint, *mut *mut c_void) -> c_uint;
type FnDeviceGetMemoryInfoV2 = unsafe extern "C" fn(*mut c_void, *mut NvmlMemoryV2) -> c_uint;
type FnDeviceGetUtilizationRates =
    unsafe extern "C" fn(*mut c_void, *mut NvmlUtilization) -> c_uint;
type FnDeviceGetProcessesV3 =
    unsafe extern "C" fn(*mut c_void, *mut c_uint, *mut NvmlProcessInfoV3) -> c_uint;

struct NvmlState {
    // Keep `_lib` alive strictly after `Drop` calls `nvml_shutdown`.
    _lib: Library,
    device: *mut c_void,
    nvml_shutdown: FnNvmlShutdown,
    device_get_memory_info_v2: FnDeviceGetMemoryInfoV2,
    device_get_utilization_rates: FnDeviceGetUtilizationRates,
    device_get_compute_processes_v3: FnDeviceGetProcessesV3,
    device_get_graphics_processes_v3: FnDeviceGetProcessesV3,
}

// SAFETY: Access to `NvmlState` is strictly serialized by `Mutex<NvmlState>`,
// and `NVML` handles remain valid until `nvmlShutdown` runs inside `Drop`.
unsafe impl Send for NvmlState {}

impl Drop for NvmlState {
    fn drop(&mut self) {
        // SAFETY: `_lib` has not been dropped yet and `nvmlInit_v2` succeeded during construction.
        let rc = unsafe { (self.nvml_shutdown)() };
        if rc != NVML_SUCCESS {
            tracing::debug!(rc, "nvmlShutdown returned non-zero status");
        }
    }
}

/// Live `NVML` probe loaded dynamically at runtime via `libloading`.
///
/// Degrades gracefully to `Ok(None)` when `libnvidia-ml` is absent, fails to load,
/// or reports no initialized NVIDIA device.
pub struct NvmlProbe {
    state: Option<Mutex<NvmlState>>,
}

impl std::fmt::Debug for NvmlProbe {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NvmlProbe")
            .field("available", &self.state.is_some())
            .finish()
    }
}

impl NvmlProbe {
    /// Attempts to load `libnvidia-ml` and attach to GPU index `0`.
    #[must_use]
    pub fn load() -> Self {
        Self::load_device(0)
    }

    /// Attempts to load `libnvidia-ml` and attach to `device_index`.
    #[must_use]
    pub fn load_device(device_index: u32) -> Self {
        match init_nvml(device_index) {
            Ok(state) => Self {
                state: Some(Mutex::new(state)),
            },
            Err(err) => {
                tracing::debug!(reason = %err, "NVML unavailable; falling back to graceful degradation");
                Self { state: None }
            }
        }
    }

    /// Returns `true` when `NVML` loaded and bound to a GPU device handle.
    #[must_use]
    pub fn is_available(&self) -> bool {
        self.state.is_some()
    }
}

impl GpuProbe for NvmlProbe {
    fn probe(&self) -> CoreResult<Option<GpuSnapshot>> {
        let Some(mutex) = &self.state else {
            return Ok(None);
        };
        let state = mutex
            .lock()
            .map_err(|_| CoreError::Conflict("NVML probe mutex poisoned".to_owned()))?;
        let snapshot = query_nvml_snapshot(&state)?;
        Ok(Some(snapshot))
    }
}

fn init_nvml(device_index: u32) -> Result<NvmlState, String> {
    let mut last_err = String::new();
    let mut loaded = None;
    for candidate in NVML_CANDIDATE_PATHS {
        // SAFETY: Loading a standard system shared library (`libnvidia-ml.so`).
        match unsafe { Library::new(candidate) } {
            Ok(lib) => {
                loaded = Some((candidate, lib));
                break;
            }
            Err(err) => {
                last_err = format!("{candidate}: {err}");
            }
        }
    }
    let Some((loaded_path, lib)) = loaded else {
        return Err(format!("could not load libnvidia-ml ({last_err})"));
    };

    // SAFETY: Symbol names and C ABI signatures match verified NVML v2/v3 exports.
    let (
        nvml_init_v2,
        nvml_shutdown,
        get_handle_v2,
        device_get_memory_info_v2,
        device_get_utilization_rates,
        device_get_compute_processes_v3,
        device_get_graphics_processes_v3,
    ) = unsafe {
        let init: Symbol<'_, FnNvmlInitV2> = lib
            .get(b"nvmlInit_v2\0")
            .map_err(|e| format!("{loaded_path}: missing nvmlInit_v2: {e}"))?;
        let shutdown: Symbol<'_, FnNvmlShutdown> = lib
            .get(b"nvmlShutdown\0")
            .map_err(|e| format!("{loaded_path}: missing nvmlShutdown: {e}"))?;
        let handle: Symbol<'_, FnDeviceGetHandleByIndexV2> = lib
            .get(b"nvmlDeviceGetHandleByIndex_v2\0")
            .map_err(|e| format!("{loaded_path}: missing nvmlDeviceGetHandleByIndex_v2: {e}"))?;
        let mem: Symbol<'_, FnDeviceGetMemoryInfoV2> = lib
            .get(b"nvmlDeviceGetMemoryInfo_v2\0")
            .map_err(|e| format!("{loaded_path}: missing nvmlDeviceGetMemoryInfo_v2: {e}"))?;
        let util: Symbol<'_, FnDeviceGetUtilizationRates> = lib
            .get(b"nvmlDeviceGetUtilizationRates\0")
            .map_err(|e| format!("{loaded_path}: missing nvmlDeviceGetUtilizationRates: {e}"))?;
        let compute: Symbol<'_, FnDeviceGetProcessesV3> = lib
            .get(b"nvmlDeviceGetComputeRunningProcesses_v3\0")
            .map_err(|e| {
                format!("{loaded_path}: missing nvmlDeviceGetComputeRunningProcesses_v3: {e}")
            })?;
        let graphics: Symbol<'_, FnDeviceGetProcessesV3> = lib
            .get(b"nvmlDeviceGetGraphicsRunningProcesses_v3\0")
            .map_err(|e| {
                format!("{loaded_path}: missing nvmlDeviceGetGraphicsRunningProcesses_v3: {e}")
            })?;
        (*init, *shutdown, *handle, *mem, *util, *compute, *graphics)
    };

    // SAFETY: `nvml_init_v2` takes no pointers and initializes NVML global state.
    let init_rc = unsafe { nvml_init_v2() };
    if init_rc != NVML_SUCCESS {
        return Err(format!("nvmlInit_v2 failed with code {init_rc}"));
    }

    let mut device: *mut c_void = ptr::null_mut();
    // SAFETY: `nvmlInit_v2` succeeded and `device` is a valid out-pointer.
    let handle_rc = unsafe { get_handle_v2(device_index, &raw mut device) };
    if handle_rc != NVML_SUCCESS || device.is_null() {
        // SAFETY: `nvmlInit_v2` succeeded so we balance it before returning error.
        unsafe {
            let _ = nvml_shutdown();
        }
        return Err(format!(
            "nvmlDeviceGetHandleByIndex_v2({device_index}) failed with code {handle_rc}"
        ));
    }

    tracing::debug!(path = %loaded_path, device_index, "initialized NVML probe");
    Ok(NvmlState {
        _lib: lib,
        device,
        nvml_shutdown,
        device_get_memory_info_v2,
        device_get_utilization_rates,
        device_get_compute_processes_v3,
        device_get_graphics_processes_v3,
    })
}

fn query_nvml_snapshot(state: &NvmlState) -> CoreResult<GpuSnapshot> {
    let mut mem = NvmlMemoryV2 {
        version: NVML_MEMORY_V2_VERSION,
        ..NvmlMemoryV2::default()
    };
    // SAFETY: `state.device` is live and `mem.version` matches `nvmlMemory_v2_t` ABI.
    let mem_rc = unsafe { (state.device_get_memory_info_v2)(state.device, &raw mut mem) };
    if mem_rc != NVML_SUCCESS {
        return Err(CoreError::Io(std::io::Error::other(format!(
            "nvmlDeviceGetMemoryInfo_v2 failed with code {mem_rc}"
        ))));
    }

    let mut util = NvmlUtilization::default();
    // SAFETY: `state.device` is live and `util` is a valid out-pointer.
    let util_rc = unsafe { (state.device_get_utilization_rates)(state.device, &raw mut util) };
    if util_rc != NVML_SUCCESS {
        return Err(CoreError::Io(std::io::Error::other(format!(
            "nvmlDeviceGetUtilizationRates failed with code {util_rc}"
        ))));
    }

    let compute_procs = fetch_processes_v3(
        state.device,
        state.device_get_compute_processes_v3,
        "compute",
    )?;
    let graphics_procs = fetch_processes_v3(
        state.device,
        state.device_get_graphics_processes_v3,
        "graphics",
    )?;

    let mut merged: HashMap<u32, u64> = HashMap::new();
    for info in compute_procs.into_iter().chain(graphics_procs) {
        let used_bytes = if info.used_gpu_memory == NVML_VALUE_NOT_AVAILABLE {
            0
        } else {
            info.used_gpu_memory
        };
        merged
            .entry(info.pid)
            .and_modify(|existing| *existing = (*existing).max(used_bytes))
            .or_insert(used_bytes);
    }

    let mut processes = Vec::with_capacity(merged.len());
    for (pid, used_bytes) in merged {
        let (pgid, name, cmdline) = enrich_proc_info(pid);
        processes.push(GpuProcessInfo {
            pid,
            pgid,
            name,
            cmdline,
            used_vram_mib: used_bytes / MIB_BYTES,
        });
    }
    processes.sort_by_key(|p| p.pid);

    Ok(GpuSnapshot {
        total_vram_mib: mem.total / MIB_BYTES,
        used_vram_mib: mem.used / MIB_BYTES,
        free_vram_mib: mem.free / MIB_BYTES,
        gpu_util_pct: util.gpu,
        processes,
    })
}

fn fetch_processes_v3(
    device: *mut c_void,
    func: FnDeviceGetProcessesV3,
    label: &str,
) -> CoreResult<Vec<NvmlProcessInfoV3>> {
    let mut cap = INITIAL_PROCESS_CAP;
    for _ in 0..MAX_PROCESS_RETRIES {
        let mut buf = vec![NvmlProcessInfoV3::default(); cap];
        let mut count = c_uint::try_from(buf.len()).unwrap_or(c_uint::MAX);
        // SAFETY: `device` is valid, `buf` holds `count` writable elements.
        let rc = unsafe { func(device, &raw mut count, buf.as_mut_ptr()) };
        match rc {
            NVML_SUCCESS => {
                let len = (count as usize).min(buf.len());
                buf.truncate(len);
                return Ok(buf);
            }
            NVML_ERROR_NOT_SUPPORTED => {
                return Ok(Vec::new());
            }
            NVML_ERROR_INSUFFICIENT_SIZE => {
                let hinted = count as usize;
                let next = hinted.max(cap.saturating_mul(2)).min(MAX_PROCESS_CAP);
                if next <= cap {
                    return Err(CoreError::Io(std::io::Error::other(format!(
                        "NVML {label} process list exceeded max capacity {MAX_PROCESS_CAP}"
                    ))));
                }
                cap = next;
            }
            other => {
                return Err(CoreError::Io(std::io::Error::other(format!(
                    "NVML {label} process query failed with code {other}"
                ))));
            }
        }
    }
    Err(CoreError::Io(std::io::Error::other(format!(
        "NVML {label} process query exhausted retry loop"
    ))))
}

/// Reads bounded process metadata (`pgid`, `comm`, `cmdline`) from `/proc/<pid>`.
///
/// Missing or unreadable entries (e.g. a process that exited mid-probe) degrade
/// silently to `(None, "", None)`.
#[must_use]
pub fn enrich_proc_info(pid: u32) -> (Option<u32>, String, Option<String>) {
    let base = format!("/proc/{pid}");
    let group_id = read_bounded_proc_file(&format!("{base}/stat"))
        .as_deref()
        .and_then(parse_pgid_from_stat);
    let name = read_bounded_proc_file(&format!("{base}/comm"))
        .map(|raw| String::from_utf8_lossy(&raw).trim().to_owned())
        .unwrap_or_default();
    let cmdline = read_bounded_proc_file(&format!("{base}/cmdline")).and_then(|raw| {
        if raw.is_empty() {
            return None;
        }
        let cleaned = raw
            .into_iter()
            .map(|b| if b == 0 { b' ' } else { b })
            .collect::<Vec<u8>>();
        let text = String::from_utf8_lossy(&cleaned).trim().to_owned();
        (!text.is_empty()).then_some(text)
    });
    (group_id, name, cmdline)
}

/// Extracts the `pgrp` (process group ID) field from Linux `/proc/<pid>/stat`.
///
/// Uses `rsplit_once(')')` so process names containing spaces or parentheses
/// cannot shift field indices.
#[must_use]
pub fn parse_pgid_from_stat(raw: &[u8]) -> Option<u32> {
    let text = std::str::from_utf8(raw).ok()?;
    let (_, tail) = text.rsplit_once(')')?;
    // After ") ", fields are: state (0), ppid (1), pgrp (2).
    tail.split_whitespace().nth(2)?.parse::<u32>().ok()
}

fn read_bounded_proc_file(path: &str) -> Option<Vec<u8>> {
    let file = File::open(path).ok()?;
    let mut buf = Vec::new();
    file.take(MAX_PROC_READ_BYTES as u64)
        .read_to_end(&mut buf)
        .ok()?;
    Some(buf)
}

struct MockProbeState {
    queue: VecDeque<CoreResult<Option<GpuSnapshot>>>,
    last: Option<GpuSnapshot>,
    repeat_last: bool,
}

/// Thread-safe scripted [`GpuProbe`] for 100% offline/headless testing.
pub struct MockGpuProbe {
    state: Mutex<MockProbeState>,
}

impl std::fmt::Debug for MockGpuProbe {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MockGpuProbe").finish_non_exhaustive()
    }
}

impl MockGpuProbe {
    /// Creates a mock returning `snapshots` in FIFO order, repeating the final snapshot.
    #[must_use]
    pub fn from_snapshots(snapshots: impl IntoIterator<Item = GpuSnapshot>) -> Self {
        let queue: VecDeque<CoreResult<Option<GpuSnapshot>>> =
            snapshots.into_iter().map(|s| Ok(Some(s))).collect();
        let last = queue.back().and_then(|res| match res {
            Ok(Some(snap)) => Some(snap.clone()),
            _ => None,
        });
        Self {
            state: Mutex::new(MockProbeState {
                queue,
                last,
                repeat_last: true,
            }),
        }
    }

    /// Creates a mock yielding scripted `CoreResult<Option<GpuSnapshot>>` values in order.
    #[must_use]
    pub fn from_results(
        results: impl IntoIterator<Item = CoreResult<Option<GpuSnapshot>>>,
    ) -> Self {
        Self {
            state: Mutex::new(MockProbeState {
                queue: results.into_iter().collect(),
                last: None,
                repeat_last: false,
            }),
        }
    }

    /// Creates a mock that always returns `snap`.
    #[must_use]
    pub fn constant(snap: GpuSnapshot) -> Self {
        Self {
            state: Mutex::new(MockProbeState {
                queue: VecDeque::new(),
                last: Some(snap),
                repeat_last: true,
            }),
        }
    }

    /// Creates a mock simulating absent `NVML` (`Ok(None)`).
    #[must_use]
    pub fn unavailable() -> Self {
        Self {
            state: Mutex::new(MockProbeState {
                queue: VecDeque::new(),
                last: None,
                repeat_last: true,
            }),
        }
    }

    /// Appends another scripted result to the back of the queue.
    pub fn push_result(&self, result: CoreResult<Option<GpuSnapshot>>) {
        if let Ok(mut guard) = self.state.lock() {
            guard.queue.push_back(result);
        }
    }

    /// Appends a snapshot to the back of the queue.
    pub fn push_snapshot(&self, snapshot: GpuSnapshot) {
        self.push_result(Ok(Some(snapshot)));
    }
}

impl GpuProbe for MockGpuProbe {
    fn probe(&self) -> CoreResult<Option<GpuSnapshot>> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| CoreError::Conflict("MockGpuProbe mutex poisoned".to_owned()))?;
        if let Some(next) = guard.queue.pop_front() {
            if let Ok(Some(snap)) = &next {
                guard.last = Some(snap.clone());
            }
            return next;
        }
        if guard.repeat_last {
            return Ok(guard.last.clone());
        }
        Ok(None)
    }
}

#[cfg(test)]
mod abi_tests {
    use std::mem::size_of;

    use super::{NVML_MEMORY_V2_VERSION, NvmlMemoryV2, NvmlProcessInfoV3, NvmlUtilization};

    #[test]
    fn nvml_struct_layouts_match_c_abi() {
        assert_eq!(size_of::<NvmlMemoryV2>(), 40);
        assert_eq!(NVML_MEMORY_V2_VERSION, 0x0200_0028);
        assert_eq!(size_of::<NvmlUtilization>(), 8);
        assert_eq!(size_of::<NvmlProcessInfoV3>(), 24);
    }
}
