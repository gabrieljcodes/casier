//! Loopback-only `llama-server` subprocess supervisor with verified `0.9.0-dev`
//! flags, `PR_SET_PDEATHSIG`, bounded stderr capture, `/health` polling, and
//! zombie-free shutdown (`SIGTERM` -> grace -> `SIGKILL` -> `wait`).

use std::collections::VecDeque;
use std::io::Read;
use std::net::{IpAddr, SocketAddr};
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use casier_protocol::config::{VlmProfile, expand_path};

use crate::error::{CoreError, CoreResult};

const STDERR_RING_CAP_BYTES: usize = 16 * 1024;
const STDERR_READ_CHUNK_BYTES: usize = 4096;
const HEALTH_POLL_INTERVAL: Duration = Duration::from_millis(100);
const HEALTH_REQUEST_TIMEOUT: Duration = Duration::from_secs(2);
const SHUTDOWN_POLL_INTERVAL: Duration = Duration::from_millis(25);
const DEFAULT_SHUTDOWN_GRACE: Duration = Duration::from_secs(5);

/// Parses `bind_addr` strictly as a loopback IP socket (`127.0.0.1:<port>` or `[::1]:<port>`).
///
/// Rejects wildcards (`0.0.0.0`, `::`), LAN addresses, hostnames, and port `0`.
pub fn parse_loopback_bind_addr(bind_addr: &str) -> CoreResult<SocketAddr> {
    let addr: SocketAddr = bind_addr.parse().map_err(|err| {
        CoreError::SecurityViolation(format!(
            "bind address '{bind_addr}' must be a literal loopback IP:port ({err})"
        ))
    })?;
    if !addr.ip().is_loopback() {
        return Err(CoreError::SecurityViolation(format!(
            "refusing non-loopback llama-server bind address '{bind_addr}'"
        )));
    }
    if addr.port() == 0 {
        return Err(CoreError::InvalidInput(format!(
            "llama-server bind port must be non-zero in '{bind_addr}'"
        )));
    }
    Ok(addr)
}

/// Formats an HTTP loopback base URL from a validated [`SocketAddr`].
#[must_use]
pub fn format_base_url(addr: SocketAddr) -> String {
    match addr.ip() {
        IpAddr::V4(ip) => format!("http://{ip}:{}", addr.port()),
        IpAddr::V6(ip) => format!("http://[{ip}]:{}", addr.port()),
    }
}

/// Builds verified CLI arguments for `llama-server` `0.9.0-dev` (build 12189).
///
/// Always passes `-fa on` or `-fa off` (never bare `-fa`), enforces loopback
/// `--host`, enables `--no-webui`, and disables reasoning when configured.
pub fn build_llama_server_args(
    profile: &VlmProfile,
    model_path: &Path,
    mmproj_path: Option<&Path>,
    bind_addr: &str,
) -> CoreResult<Vec<String>> {
    let addr = parse_loopback_bind_addr(bind_addr)?;
    let model_str = path_to_utf8(model_path, "model_path")?;

    let mut args = vec!["-m".to_owned(), model_str.to_owned()];

    if let Some(mmproj) = mmproj_path {
        let mmproj_str = path_to_utf8(mmproj, "mmproj_path")?;
        args.push("-mm".to_owned());
        args.push(mmproj_str.to_owned());
    }

    let flash_arg = if profile.flash_attn { "on" } else { "off" };
    args.extend([
        "--host".to_owned(),
        addr.ip().to_string(),
        "--port".to_owned(),
        addr.port().to_string(),
        "-c".to_owned(),
        profile.ctx_size.to_string(),
        "-np".to_owned(),
        profile.parallel.to_string(),
        "-ngl".to_owned(),
        profile.gpu_layers.to_string(),
        "-fa".to_owned(),
        flash_arg.to_owned(),
        "-ctk".to_owned(),
        profile.cache_type_k.clone(),
        "-ctv".to_owned(),
        profile.cache_type_v.clone(),
        "--no-webui".to_owned(),
    ]);

    let reasoning_mode = profile
        .reasoning_mode
        .as_deref()
        .unwrap_or("off")
        .trim()
        .to_ascii_lowercase();
    match reasoning_mode.as_str() {
        "off" => {
            args.extend([
                "--reasoning".to_owned(),
                "off".to_owned(),
                "--reasoning-budget".to_owned(),
                "0".to_owned(),
            ]);
        }
        "on" => {
            args.extend(["--reasoning".to_owned(), "on".to_owned()]);
        }
        "auto" => {
            args.extend(["--reasoning".to_owned(), "auto".to_owned()]);
        }
        other => {
            return Err(CoreError::InvalidInput(format!(
                "unsupported reasoning_mode '{other}'; expected off, on, or auto"
            )));
        }
    }

    if let Some(max_tokens) = profile.image_max_tokens {
        args.extend(["--image-max-tokens".to_owned(), max_tokens.to_string()]);
    }

    Ok(args)
}

/// Lifecycle owner for a single loopback `llama-server` subprocess.
///
/// Places the child in its own process group (`process_group(0)`), installs
/// `PR_SET_PDEATHSIG(SIGTERM)` with a `getppid()` race check, drains stderr into
/// a bounded ring buffer, and guarantees process-group cleanup on [`Drop`].
///
/// Call [`Self::spawn`] from a long-lived thread (e.g. the daemon runtime
/// worker) rather than a short-lived ephemeral thread, because Linux delivers
/// `PR_SET_PDEATHSIG` when the spawning OS thread terminates.
pub struct LlamaServerSupervisor {
    child: Option<Child>,
    pid: u32,
    pgid: u32,
    base_url: String,
    stderr_tail: Arc<Mutex<VecDeque<u8>>>,
    _stderr_thread: Option<JoinHandle<()>>,
    shutdown_grace: Duration,
}

impl std::fmt::Debug for LlamaServerSupervisor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LlamaServerSupervisor")
            .field("pid", &self.pid)
            .field("pgid", &self.pgid)
            .field("base_url", &self.base_url)
            .field("running", &self.child.is_some())
            .finish_non_exhaustive()
    }
}

impl LlamaServerSupervisor {
    /// Spawns `llama-server` bound strictly to `bind_addr`.
    pub fn spawn(
        bin_path: &Path,
        profile: &VlmProfile,
        model_path: &Path,
        mmproj_path: Option<&Path>,
        bind_addr: &str,
    ) -> CoreResult<Self> {
        let addr = parse_loopback_bind_addr(bind_addr)?;
        let args = build_llama_server_args(profile, model_path, mmproj_path, bind_addr)?;
        let expanded_bin = expand_path(bin_path).unwrap_or_else(|_| bin_path.to_path_buf());
        let expected_ppid = libc::pid_t::try_from(std::process::id()).unwrap_or(0);

        let mut cmd = Command::new(&expanded_bin);
        cmd.args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .process_group(0);

        // SAFETY: `pre_exec` runs only async-signal-safe `prctl`, `getppid`, and `_exit`.
        unsafe {
            cmd.pre_exec(move || {
                let sig = libc::c_ulong::try_from(libc::SIGTERM).unwrap_or(15);
                if libc::prctl(libc::PR_SET_PDEATHSIG, sig, 0_usize, 0_usize, 0_usize) != 0 {
                    libc::_exit(1);
                }
                if expected_ppid > 0 && libc::getppid() != expected_ppid {
                    libc::_exit(1);
                }
                Ok(())
            });
        }

        let mut child = cmd.spawn().map_err(|err| {
            CoreError::Io(std::io::Error::new(
                err.kind(),
                format!("failed to spawn {}: {err}", expanded_bin.display()),
            ))
        })?;
        let pid = child.id();
        let group_id = pid;
        let stderr_tail = Arc::new(Mutex::new(VecDeque::with_capacity(STDERR_RING_CAP_BYTES)));
        let stderr_thread = child.stderr.take().and_then(|stderr| {
            let tail = Arc::clone(&stderr_tail);
            thread::Builder::new()
                .name("casier-llama-stderr".to_owned())
                .spawn(move || drain_stderr(stderr, &tail))
                .ok()
        });

        Ok(Self {
            child: Some(child),
            pid,
            pgid: group_id,
            base_url: format_base_url(addr),
            stderr_tail,
            _stderr_thread: stderr_thread,
            shutdown_grace: DEFAULT_SHUTDOWN_GRACE,
        })
    }

    /// Overrides the grace period used by [`Drop`] if explicit shutdown is not called.
    #[must_use]
    pub fn with_shutdown_grace(mut self, grace: Duration) -> Self {
        self.shutdown_grace = grace;
        self
    }

    /// Returns the spawned `llama-server` OS process ID.
    #[must_use]
    pub fn child_pid(&self) -> u32 {
        self.pid
    }

    /// Returns the spawned `llama-server` process group ID (equal to `child_pid`).
    #[must_use]
    pub fn child_pgid(&self) -> u32 {
        self.pgid
    }

    /// Returns the validated loopback HTTP base URL (e.g. `http://127.0.0.1:18432`).
    #[must_use]
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Returns the bounded tail of stderr captured from `llama-server`.
    #[must_use]
    pub fn stderr_tail(&self) -> String {
        let Ok(guard) = self.stderr_tail.lock() else {
            return String::new();
        };
        let bytes: Vec<u8> = guard.iter().copied().collect();
        String::from_utf8_lossy(&bytes).trim().to_owned()
    }

    /// Returns `true` if the child process is still running.
    pub fn is_alive(&mut self) -> bool {
        let Some(child) = self.child.as_mut() else {
            return false;
        };
        matches!(child.try_wait(), Ok(None))
    }

    /// Polls `GET <base_url>/health` until HTTP `200` is returned or `timeout` elapses.
    ///
    /// Treats HTTP `503` as still loading and checks `try_wait()` on every iteration
    /// so crashes fail fast with bounded stderr context.
    pub fn wait_healthy(&mut self, timeout: Duration) -> CoreResult<()> {
        let health_url = format!("{}/health", self.base_url);
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .timeout_global(Some(HEALTH_REQUEST_TIMEOUT))
            .build()
            .into();
        let deadline = Instant::now() + timeout;

        loop {
            if let Some(child) = self.child.as_mut() {
                if let Some(status) = child.try_wait()? {
                    return Err(CoreError::Io(std::io::Error::other(format!(
                        "llama-server exited prematurely with {status}: {}",
                        self.stderr_tail()
                    ))));
                }
            } else {
                return Err(CoreError::Conflict(
                    "llama-server supervisor is already shut down".to_owned(),
                ));
            }

            let last_detail = match agent.get(&health_url).call() {
                Ok(resp) => {
                    let code = resp.status().as_u16();
                    if (200..300).contains(&code) {
                        return Ok(());
                    }
                    if code == 503 {
                        "HTTP 503 (loading model)".to_owned()
                    } else {
                        format!("HTTP {code}")
                    }
                }
                Err(err) => err.to_string(),
            };

            let now = Instant::now();
            if now >= deadline {
                return Err(CoreError::Io(std::io::Error::new(
                    std::io::ErrorKind::TimedOut,
                    format!(
                        "llama-server failed health check within {timeout:?} ({last_detail}): {}",
                        self.stderr_tail()
                    ),
                )));
            }

            let remaining = deadline.saturating_duration_since(now);
            thread::sleep(remaining.min(HEALTH_POLL_INTERVAL));
        }
    }

    /// Terminates the process group cleanly (`SIGTERM` -> grace -> `SIGKILL` -> `wait`).
    ///
    /// Idempotent: calling `shutdown` more than once returns `Ok(())`.
    pub fn shutdown(&mut self, grace: Duration) -> CoreResult<()> {
        let Some(mut child) = self.child.take() else {
            return Ok(());
        };
        if child.try_wait()?.is_some() {
            return Ok(());
        }

        send_group_signal(self.pgid, libc::SIGTERM);
        let deadline = Instant::now() + grace;
        while Instant::now() < deadline {
            if child.try_wait()?.is_some() {
                return Ok(());
            }
            thread::sleep(SHUTDOWN_POLL_INTERVAL);
        }

        tracing::warn!(
            pid = self.pid,
            pgid = self.pgid,
            grace_ms = grace.as_millis(),
            "llama-server ignored SIGTERM; escalating to SIGKILL"
        );
        send_group_signal(self.pgid, libc::SIGKILL);
        let _ = child.wait()?;
        Ok(())
    }
}

impl Drop for LlamaServerSupervisor {
    fn drop(&mut self) {
        let _ = self.shutdown(self.shutdown_grace);
    }
}

fn send_group_signal(pgid: u32, signal: libc::c_int) {
    if let Ok(pgid_i32) = libc::pid_t::try_from(pgid)
        && pgid_i32 > 1
    {
        // SAFETY: Child was spawned with `process_group(0)`, `pgid > 1`, and this is
        // only called before `wait()` reaps the child so `-pgid` cannot hit a recycled group.
        unsafe {
            let _ = libc::kill(-pgid_i32, signal);
        }
    }
}

fn drain_stderr(mut reader: impl Read, ring: &Mutex<VecDeque<u8>>) {
    let mut buf = [0_u8; STDERR_READ_CHUNK_BYTES];
    while let Ok(read) = reader.read(&mut buf) {
        if read == 0 {
            break;
        }
        if let Ok(mut guard) = ring.lock() {
            for &byte in &buf[..read] {
                if guard.len() == STDERR_RING_CAP_BYTES {
                    guard.pop_front();
                }
                guard.push_back(byte);
            }
        }
    }
}

fn path_to_utf8<'a>(path: &'a Path, field: &str) -> CoreResult<&'a str> {
    path.to_str()
        .ok_or_else(|| CoreError::InvalidInput(format!("{field} is not valid UTF-8")))
}
