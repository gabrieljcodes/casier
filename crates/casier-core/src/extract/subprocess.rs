//! Bounded async subprocess execution with timeouts, process-group cleanup,
//! and strict stdout/stderr byte caps.

use std::ffi::OsStr;
use std::process::Stdio;
use std::time::Duration;

use thiserror::Error;
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::{Child, Command};

use crate::error::CoreError;

/// Default hard timeout for Tier 1 CPU extractor subprocesses.
pub const DEFAULT_SUBPROCESS_TIMEOUT_SECS: u64 = 25;

/// Default stdout byte cap (1 MiB) for general subprocesses.
pub const DEFAULT_MAX_STDOUT_BYTES: usize = 1024 * 1024;

/// Default stderr byte cap (64 KiB) for diagnostic output.
pub const DEFAULT_MAX_STDERR_BYTES: usize = 64 * 1024;

const READ_CHUNK_BYTES: usize = 8 * 1024;
const STDERR_SNIPPET_MAX_CHARS: usize = 512;

/// Captured stdout, stderr, and exit code from a completed bounded command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoundedOutput {
    /// Captured stdout bytes (strictly within the configured byte cap).
    pub stdout: Vec<u8>,
    /// Captured stderr bytes (strictly within the configured byte cap).
    pub stderr: Vec<u8>,
    /// Process exit code, or `None` if terminated by signal.
    pub status_code: Option<i32>,
    /// Whether stdout was truncated at `max_stdout_bytes` (only possible in
    /// truncate mode; always `false` from [`run_bounded_command`]).
    pub stdout_truncated: bool,
}

/// Typed failure returned by [`run_bounded_command`].
#[derive(Debug, Error)]
pub enum SubprocessError {
    /// Executable was not found in `PATH` or at the given path.
    #[error("subprocess binary not found: {program}")]
    NotFound { program: String },

    /// Subprocess exceeded the wall-clock timeout and was killed.
    #[error("subprocess `{program}` timed out after {timeout:?}")]
    Timeout { program: String, timeout: Duration },

    /// Subprocess emitted more bytes than allowed on stdout or stderr.
    #[error("subprocess `{program}` exceeded {stream} cap of {max_bytes} bytes")]
    OutputLimitExceeded {
        program: String,
        stream: &'static str,
        max_bytes: usize,
    },

    /// Subprocess exited with a non-zero status code.
    #[error("subprocess `{program}` exited with code {code:?}: {stderr}")]
    NonZeroExit {
        program: String,
        code: Option<i32>,
        stderr: String,
    },

    /// Underlying OS/Tokio I/O error spawning or reading pipes.
    #[error("subprocess `{program}` io error: {source}")]
    Io {
        program: String,
        #[source]
        source: std::io::Error,
    },
}

impl From<SubprocessError> for CoreError {
    fn from(err: SubprocessError) -> Self {
        match err {
            SubprocessError::NotFound { program } => Self::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("subprocess binary not found: {program}"),
            )),
            SubprocessError::Timeout { program, timeout } => Self::Io(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                format!("subprocess `{program}` timed out after {timeout:?}"),
            )),
            other @ (SubprocessError::OutputLimitExceeded { .. }
            | SubprocessError::NonZeroExit { .. }) => Self::Validation(other.to_string()),
            SubprocessError::Io { source, .. } => Self::Io(source),
        }
    }
}

/// Guards a spawned Unix process group so timeouts, cap breaches, or dropped
/// futures terminate descendants (e.g. shell children holding inherited pipes).
struct ProcessGroupGuard {
    pgid: Option<i32>,
}

impl ProcessGroupGuard {
    fn new(child: &Child) -> Self {
        let pgid = child
            .id()
            .and_then(|pid| i32::try_from(pid).ok())
            .filter(|&pid| pid > 1);
        Self { pgid }
    }

    fn kill_now(&self) {
        #[cfg(unix)]
        if let Some(pgid) = self.pgid {
            // SAFETY: The child was placed into its own process group (`process_group(0)`),
            // `pgid > 1`, and this guard is disarmed immediately once `wait()` reaps it,
            // so `-pgid` cannot target another process or a recycled PID.
            unsafe {
                let _ = libc::kill(-pgid, libc::SIGKILL);
            }
        }
    }

    fn disarm(&mut self) {
        self.pgid = None;
    }
}

impl Drop for ProcessGroupGuard {
    fn drop(&mut self) {
        self.kill_now();
    }
}

/// Executes `program` with `args`, enforcing a wall-clock timeout,
/// `kill_on_drop(true)`, stdin `/dev/null`, and strict stdout/stderr byte caps.
///
/// Returns [`SubprocessError::OutputLimitExceeded`] and kills the process group
/// immediately if either stream exceeds its cap.
pub async fn run_bounded_command<S, I>(
    program: &str,
    args: I,
    timeout: Duration,
    max_stdout_bytes: usize,
    max_stderr_bytes: usize,
) -> Result<BoundedOutput, SubprocessError>
where
    S: AsRef<OsStr>,
    I: IntoIterator<Item = S>,
{
    run_bounded_inner(
        program,
        args,
        timeout,
        max_stdout_bytes,
        max_stderr_bytes,
        false,
    )
    .await
}

/// Variant of [`run_bounded_command`] that kills the process group once stdout
/// hits `max_stdout_bytes` and returns the capped prefix instead of failing.
///
/// Used by text extraction (e.g. `pdftotext`) where large benign documents
/// should still index their leading pages within the configured byte budget.
pub(crate) async fn run_bounded_command_truncated<S, I>(
    program: &str,
    args: I,
    timeout: Duration,
    max_stdout_bytes: usize,
    max_stderr_bytes: usize,
) -> Result<BoundedOutput, SubprocessError>
where
    S: AsRef<OsStr>,
    I: IntoIterator<Item = S>,
{
    run_bounded_inner(
        program,
        args,
        timeout,
        max_stdout_bytes,
        max_stderr_bytes,
        true,
    )
    .await
}

async fn run_bounded_inner<S, I>(
    program: &str,
    args: I,
    timeout: Duration,
    max_stdout_bytes: usize,
    max_stderr_bytes: usize,
    truncate_stdout: bool,
) -> Result<BoundedOutput, SubprocessError>
where
    S: AsRef<OsStr>,
    I: IntoIterator<Item = S>,
{
    let mut cmd = Command::new(program);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    #[cfg(unix)]
    cmd.process_group(0);

    let mut child = cmd.spawn().map_err(|err| {
        if err.kind() == std::io::ErrorKind::NotFound {
            SubprocessError::NotFound {
                program: program.to_owned(),
            }
        } else {
            SubprocessError::Io {
                program: program.to_owned(),
                source: err,
            }
        }
    })?;
    let mut guard = ProcessGroupGuard::new(&child);

    let stdout = child.stdout.take().ok_or_else(|| SubprocessError::Io {
        program: program.to_owned(),
        source: std::io::Error::other("stdout pipe unavailable"),
    })?;
    let stderr = child.stderr.take().ok_or_else(|| SubprocessError::Io {
        program: program.to_owned(),
        source: std::io::Error::other("stderr pipe unavailable"),
    })?;

    let outcome = tokio::time::timeout(timeout, async {
        if truncate_stdout {
            run_with_truncated_stdout(
                program,
                &mut child,
                &mut guard,
                stdout,
                stderr,
                max_stdout_bytes,
                max_stderr_bytes,
            )
            .await
        } else {
            run_strict(
                program,
                &mut child,
                &mut guard,
                stdout,
                stderr,
                max_stdout_bytes,
                max_stderr_bytes,
            )
            .await
        }
    })
    .await;

    match outcome {
        Ok(Ok(output)) => Ok(output),
        Ok(Err(err)) => {
            terminate_and_reap(&mut child, &mut guard).await;
            Err(err)
        }
        Err(_) => {
            terminate_and_reap(&mut child, &mut guard).await;
            Err(SubprocessError::Timeout {
                program: program.to_owned(),
                timeout,
            })
        }
    }
}

async fn run_strict<R1, R2>(
    program: &str,
    child: &mut Child,
    guard: &mut ProcessGroupGuard,
    stdout: R1,
    stderr: R2,
    max_stdout_bytes: usize,
    max_stderr_bytes: usize,
) -> Result<BoundedOutput, SubprocessError>
where
    R1: AsyncRead + Unpin,
    R2: AsyncRead + Unpin,
{
    let stdout_fut = read_capped(stdout, max_stdout_bytes, program, "stdout", false);
    let stderr_fut = read_capped(stderr, max_stderr_bytes, program, "stderr", false);
    let wait_fut = async {
        child.wait().await.map_err(|source| SubprocessError::Io {
            program: program.to_owned(),
            source,
        })
    };

    let ((stdout_bytes, _), (stderr_bytes, _), status) =
        tokio::try_join!(stdout_fut, stderr_fut, wait_fut)?;
    guard.disarm();

    let code = status.code();
    if !status.success() {
        return Err(SubprocessError::NonZeroExit {
            program: program.to_owned(),
            code,
            stderr: format_stderr_snippet(&stderr_bytes),
        });
    }

    Ok(BoundedOutput {
        stdout: stdout_bytes,
        stderr: stderr_bytes,
        status_code: code,
        stdout_truncated: false,
    })
}

async fn run_with_truncated_stdout<R1, R2>(
    program: &str,
    child: &mut Child,
    guard: &mut ProcessGroupGuard,
    stdout: R1,
    stderr: R2,
    max_stdout_bytes: usize,
    max_stderr_bytes: usize,
) -> Result<BoundedOutput, SubprocessError>
where
    R1: AsyncRead + Unpin,
    R2: AsyncRead + Unpin,
{
    let mut stdout_fut = Box::pin(read_capped(
        stdout,
        max_stdout_bytes,
        program,
        "stdout",
        true,
    ));
    let mut stderr_fut = Box::pin(read_capped(
        stderr,
        max_stderr_bytes,
        program,
        "stderr",
        true,
    ));

    let mut stderr_done: Option<Vec<u8>> = None;
    let (stdout_bytes, stdout_truncated) = loop {
        if stderr_done.is_some() {
            break stdout_fut.await?;
        }
        tokio::select! {
            res = &mut stdout_fut => break res?,
            res = &mut stderr_fut => {
                let (bytes, _) = res?;
                stderr_done = Some(bytes);
            }
        }
    };

    if stdout_truncated {
        terminate_and_reap(child, guard).await;
        return Ok(BoundedOutput {
            stdout: stdout_bytes,
            stderr: stderr_done.unwrap_or_default(),
            status_code: None,
            stdout_truncated: true,
        });
    }

    let stderr_bytes = match stderr_done {
        Some(bytes) => bytes,
        None => stderr_fut.await?.0,
    };

    let status = child.wait().await.map_err(|source| SubprocessError::Io {
        program: program.to_owned(),
        source,
    })?;
    guard.disarm();

    let code = status.code();
    if !status.success() {
        return Err(SubprocessError::NonZeroExit {
            program: program.to_owned(),
            code,
            stderr: format_stderr_snippet(&stderr_bytes),
        });
    }

    Ok(BoundedOutput {
        stdout: stdout_bytes,
        stderr: stderr_bytes,
        status_code: code,
        stdout_truncated: false,
    })
}

async fn read_capped<R: AsyncRead + Unpin>(
    mut reader: R,
    max_bytes: usize,
    program: &str,
    stream: &'static str,
    truncate_on_cap: bool,
) -> Result<(Vec<u8>, bool), SubprocessError> {
    let mut out = Vec::new();
    let mut chunk = vec![0_u8; READ_CHUNK_BYTES];
    loop {
        let read = reader
            .read(&mut chunk)
            .await
            .map_err(|source| SubprocessError::Io {
                program: program.to_owned(),
                source,
            })?;
        if read == 0 {
            return Ok((out, false));
        }

        let remaining = max_bytes.saturating_sub(out.len());
        if read > remaining {
            if truncate_on_cap {
                out.extend_from_slice(&chunk[..remaining]);
                return Ok((out, true));
            }
            return Err(SubprocessError::OutputLimitExceeded {
                program: program.to_owned(),
                stream,
                max_bytes,
            });
        }
        out.extend_from_slice(&chunk[..read]);
    }
}

async fn terminate_and_reap(child: &mut Child, guard: &mut ProcessGroupGuard) {
    guard.kill_now();
    let _ = child.start_kill();
    let _ = tokio::time::timeout(Duration::from_millis(500), child.wait()).await;
    guard.disarm();
}

fn format_stderr_snippet(bytes: &[u8]) -> String {
    let text = String::from_utf8_lossy(bytes);
    let trimmed = text.trim();
    trimmed.chars().take(STDERR_SNIPPET_MAX_CHARS).collect()
}
