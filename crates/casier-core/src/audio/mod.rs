//! One-shot GPU-gated audio/video transcription (`whisper-cli`) with Silero VAD,
//! process-group preemption cleanup, anti-hallucination filtering, and offline test mocks.
//!
//! Zero C++ crates (`whisper-rs` / `bindgen`): `whisper-cli` executes as a short-lived
//! child process that releases **100% of VRAM (`0 MiB`)** immediately on exit.

use std::collections::VecDeque;
use std::ffi::OsString;
use std::fmt::Write as _;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::Value;
use tempfile::tempdir;

use crate::error::{CoreError, CoreResult};

const CANCEL_POLL_INTERVAL: Duration = Duration::from_millis(200);
const MAX_REPEATED_SEGMENT_RUN: usize = 2;

/// Classic Whisper silence/outro hallucination phrases (lowercased, stripped punctuation).
const HALLUCINATION_PHRASES: &[&str] = &[
    "thank you for watching",
    "thanks for watching",
    "please subscribe",
    "subscribe to the channel",
    "like and subscribe",
    "obrigado por assistir",
    "obrigada por assistir",
    "se inscreva no canal",
    "legendas pela comunidade",
    "amara org",
    "subtitles by",
    "transcribed by",
    "music",
    "applause",
    "laughter",
    "silence",
];

/// Single timestamped segment emitted by `whisper-cli --output-json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranscriptSegment {
    /// Start timestamp string (`"00:00:01,200"`).
    pub from: String,
    /// End timestamp string (`"00:00:03,400"`).
    pub to: String,
    /// Segment text.
    pub text: String,
}

/// Structured transcription result returned by [`AudioTranscriber::transcribe`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranscriptOutput {
    /// Cleaned, hallucination-filtered full transcript text.
    pub text: String,
    /// Detected or configured language code (e.g. `"pt"`, `"en"`), when reported.
    pub language: Option<String>,
    /// Raw kept timestamped segments (used for optional `.srt` sidecar output).
    pub segments: Vec<TranscriptSegment>,
}

/// Parameters for a single one-shot transcription job.
#[derive(Debug, Clone)]
pub struct TranscribeRequest {
    /// Absolute path to the source audio or video file.
    pub media_path: PathBuf,
    /// Path to the GGML Whisper model (`.bin`).
    pub model_path: PathBuf,
    /// Optional Silero VAD model path (`ggml-silero-v5.1.2.bin`).
    pub vad_model_path: Option<PathBuf>,
    /// `whisper-cli` binary name or absolute path.
    pub whisper_bin: String,
    /// `true` to run on GPU (Vulkan); `false` passes `-ng`.
    pub use_gpu: bool,
    /// Language hint passed to `-l` (`"auto"`, `"pt"`, `"en"`, ...).
    pub language: String,
    /// `--no-speech-thold` value (`0.0..=1.0`).
    pub no_speech_thold: f32,
    /// Wall-clock timeout budget for the whole transcription call.
    pub timeout: Duration,
    /// When `true`, writes `<media_stem>.srt` alongside the source file.
    pub write_srt_sidecar: bool,
}

/// Trait abstracting `whisper-cli` execution so daemon/unit tests stay 100% offline.
pub trait AudioTranscriber: Send + Sync {
    /// Runs a single transcription request, aborting cooperatively when `cancel_flag` flips `true`.
    fn transcribe(
        &self,
        req: &TranscribeRequest,
        cancel_flag: Arc<AtomicBool>,
    ) -> CoreResult<TranscriptOutput>;
}

/// Production one-shot [`AudioTranscriber`] invoking `ffmpeg` (16 kHz mono WAV) and
/// `whisper-cli` in an isolated process group (`process_group(0)`).
#[derive(Debug, Default, Clone)]
pub struct WhisperCliTranscriber;

impl AudioTranscriber for WhisperCliTranscriber {
    fn transcribe(
        &self,
        req: &TranscribeRequest,
        cancel_flag: Arc<AtomicBool>,
    ) -> CoreResult<TranscriptOutput> {
        if !req.media_path.is_file() {
            return Err(CoreError::NotFound(format!(
                "media file not found: {}",
                req.media_path.display()
            )));
        }
        if !req.model_path.is_file() {
            return Err(CoreError::NotFound(format!(
                "whisper model not found: {}",
                req.model_path.display()
            )));
        }

        let deadline = Instant::now() + req.timeout;
        let wav_file = tempfile::Builder::new().suffix(".wav").tempfile()?;
        let wav_path = wav_file.path().to_owned();

        // 1. Extract 16 kHz mono pcm_s16le WAV via ffmpeg (bounded & preemptible).
        let ffmpeg_args = vec![
            OsString::from("-v"),
            OsString::from("error"),
            OsString::from("-y"),
            OsString::from("-i"),
            req.media_path.as_os_str().to_owned(),
            OsString::from("-vn"),
            OsString::from("-ac"),
            OsString::from("1"),
            OsString::from("-ar"),
            OsString::from("16000"),
            OsString::from("-c:a"),
            OsString::from("pcm_s16le"),
            OsString::from("-f"),
            OsString::from("wav"),
            wav_path.as_os_str().to_owned(),
        ];
        run_preemptible_subprocess("ffmpeg", &ffmpeg_args, deadline, &cancel_flag)?;

        // 2. Invoke whisper-cli one-shot with --vad, -l auto, -oj, and -of prefix inside temp dir.
        let out_dir = tempdir()?;
        let out_prefix = out_dir.path().join("transcript");
        let whisper_args = build_whisper_args(req, &wav_path, &out_prefix);
        run_preemptible_subprocess(&req.whisper_bin, &whisper_args, deadline, &cancel_flag)?;

        // 3. Parse `<prefix>.json` produced by `-oj`.
        let json_path = out_dir.path().join("transcript.json");
        let raw_json = std::fs::read_to_string(&json_path).map_err(|err| {
            CoreError::Io(std::io::Error::other(format!(
                "failed reading whisper JSON output {}: {err}",
                json_path.display()
            )))
        })?;
        let output = parse_whisper_json(&raw_json)?;

        if req.write_srt_sidecar && !output.segments.is_empty() {
            let srt_path = req.media_path.with_extension("srt");
            if !srt_path.exists() {
                let srt_content = render_srt(&output.segments);
                let _ = std::fs::write(&srt_path, srt_content);
            }
        }

        // `wav_file` and `out_dir` delete temporary artifacts on drop.
        Ok(output)
    }
}

/// Builds the exact `whisper-cli` 1.9.5 argument list (unit-testable offline).
#[must_use]
pub fn build_whisper_args(
    req: &TranscribeRequest,
    wav_path: &Path,
    out_prefix: &Path,
) -> Vec<OsString> {
    let mut args = vec![
        OsString::from("-m"),
        req.model_path.as_os_str().to_owned(),
        OsString::from("-f"),
        wav_path.as_os_str().to_owned(),
        OsString::from("-l"),
        OsString::from(req.language.trim()),
        OsString::from("-oj"),
        OsString::from("-of"),
        out_prefix.as_os_str().to_owned(),
        OsString::from("-np"),
        OsString::from("-nth"),
        OsString::from(format!("{:.2}", req.no_speech_thold.clamp(0.0, 1.0))),
    ];
    if !req.use_gpu {
        args.push(OsString::from("-ng"));
    }
    if let Some(ref vad_path) = req.vad_model_path
        && vad_path.is_file()
    {
        args.push(OsString::from("--vad"));
        args.push(OsString::from("-vm"));
        args.push(vad_path.as_os_str().to_owned());
    }
    args
}

fn run_preemptible_subprocess(
    program: &str,
    args: &[OsString],
    deadline: Instant,
    cancel_flag: &AtomicBool,
) -> CoreResult<()> {
    let mut cmd = Command::new(program);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .process_group(0);

    let mut child = cmd.spawn().map_err(|err| {
        if err.kind() == std::io::ErrorKind::NotFound {
            CoreError::NotFound(format!("binary not found: {program}"))
        } else {
            CoreError::Io(err)
        }
    })?;
    let pgid = child.id();

    loop {
        if cancel_flag.load(Ordering::Acquire) {
            kill_process_group(pgid);
            let _ = child.wait();
            return Err(CoreError::Conflict("audio transcription preempted".to_owned()));
        }
        if Instant::now() >= deadline {
            kill_process_group(pgid);
            let _ = child.wait();
            return Err(CoreError::Io(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                format!("`{program}` timed out during audio transcription"),
            )));
        }
        match child.try_wait() {
            Ok(Some(status)) if status.success() => return Ok(()),
            Ok(Some(status)) => {
                return Err(CoreError::Validation(format!(
                    "`{program}` exited with status {status}"
                )));
            }
            Ok(None) => thread::sleep(CANCEL_POLL_INTERVAL),
            Err(err) => {
                kill_process_group(pgid);
                let _ = child.wait();
                return Err(CoreError::Io(err));
            }
        }
    }
}

fn kill_process_group(pgid: u32) {
    let Ok(pgid_i32) = i32::try_from(pgid) else {
        return;
    };
    if pgid_i32 > 0 {
        unsafe {
            let _ = libc::kill(-pgid_i32, libc::SIGKILL);
        }
    }
}

/// Parses `whisper-cli -oj` JSON output and applies anti-hallucination / repetition filtering.
pub fn parse_whisper_json(raw_json: &str) -> CoreResult<TranscriptOutput> {
    let parsed: Value = serde_json::from_str(raw_json)?;
    let language = parsed
        .get("result")
        .and_then(|r| r.get("language"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);

    let mut segments = Vec::new();
    let mut lines = Vec::new();
    let mut last_norm = String::new();
    let mut repeat_run = 0_usize;

    if let Some(arr) = parsed.get("transcription").and_then(Value::as_array) {
        for entry in arr {
            let raw_text = entry
                .get("text")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            if raw_text.is_empty() || is_hallucination_text(raw_text) {
                continue;
            }
            let norm = normalize_for_dedup(raw_text);
            if norm.is_empty() {
                continue;
            }
            if norm == last_norm {
                repeat_run = repeat_run.saturating_add(1);
                if repeat_run >= MAX_REPEATED_SEGMENT_RUN {
                    continue;
                }
            } else {
                last_norm = norm;
                repeat_run = 0;
            }
            let from = entry
                .get("timestamps")
                .and_then(|t| t.get("from"))
                .and_then(Value::as_str)
                .unwrap_or("00:00:00,000")
                .to_owned();
            let to = entry
                .get("timestamps")
                .and_then(|t| t.get("to"))
                .and_then(Value::as_str)
                .unwrap_or("00:00:00,000")
                .to_owned();
            segments.push(TranscriptSegment {
                from,
                to,
                text: raw_text.to_owned(),
            });
            lines.push(raw_text.to_owned());
        }
    }

    let text = collapse_repeating_phrase_loops(&lines.join(" "));
    Ok(TranscriptOutput {
        text,
        language,
        segments,
    })
}

/// Returns `true` when a segment looks like a Whisper silence/music hallucination.
#[must_use]
pub fn is_hallucination_text(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return true;
    }
    if (trimmed.starts_with('[') && trimmed.ends_with(']'))
        || (trimmed.starts_with('(') && trimmed.ends_with(')'))
        || (trimmed.starts_with('♪') && trimmed.ends_with('♪'))
    {
        return true;
    }
    let norm = normalize_for_dedup(trimmed);
    if norm.chars().count() < 2 {
        return true;
    }
    HALLUCINATION_PHRASES.iter().any(|phrase| norm == *phrase)
}

fn normalize_for_dedup(input: &str) -> String {
    input
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c.is_whitespace() {
                c.to_ascii_lowercase()
            } else {
                ' '
            }
        })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn collapse_repeating_phrase_loops(text: &str) -> String {
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.len() < 12 {
        return words.join(" ");
    }
    // Trim trailing 1-4 word loops repeated >= 4 times consecutively.
    let mut out = words;
    for unit in 1..=4 {
        loop {
            if out.len() < unit * 4 {
                break;
            }
            let tail = &out[out.len() - unit..];
            let mut count = 1_usize;
            while out.len() >= unit * (count + 1) {
                let start = out.len() - unit * (count + 1);
                let prev = &out[start..start + unit];
                if prev.iter().zip(tail).all(|(a, b)| a.eq_ignore_ascii_case(b)) {
                    count += 1;
                } else {
                    break;
                }
            }
            if count >= 4 {
                out.truncate(out.len() - unit * (count - 1));
            } else {
                break;
            }
        }
    }
    out.join(" ")
}

fn render_srt(segments: &[TranscriptSegment]) -> String {
    let mut out = String::new();
    for (idx, seg) in segments.iter().enumerate() {
        let _ = writeln!(out, "{}\n{} --> {}\n{}\n", idx + 1, seg.from, seg.to, seg.text);
    }
    out
}

/// Deterministic offline mock implementing [`AudioTranscriber`].
#[derive(Debug, Default)]
pub struct MockAudioTranscriber {
    responses: Mutex<VecDeque<CoreResult<TranscriptOutput>>>,
    delay: Duration,
}

impl MockAudioTranscriber {
    /// Creates a mock returning scripted results in FIFO order.
    #[must_use]
    pub fn from_responses(items: impl IntoIterator<Item = CoreResult<TranscriptOutput>>) -> Self {
        Self {
            responses: Mutex::new(items.into_iter().collect()),
            delay: Duration::ZERO,
        }
    }

    /// Adds simulated processing latency so tests can trigger mid-job preemption cleanly.
    #[must_use]
    pub const fn with_delay(mut self, delay: Duration) -> Self {
        self.delay = delay;
        self
    }
}

impl AudioTranscriber for MockAudioTranscriber {
    fn transcribe(
        &self,
        _req: &TranscribeRequest,
        cancel_flag: Arc<AtomicBool>,
    ) -> CoreResult<TranscriptOutput> {
        if !self.delay.is_zero() {
            let deadline = Instant::now() + self.delay;
            while Instant::now() < deadline {
                if cancel_flag.load(Ordering::Acquire) {
                    return Err(CoreError::Conflict("mock transcription preempted".to_owned()));
                }
                thread::sleep(Duration::from_millis(10));
            }
        } else if cancel_flag.load(Ordering::Acquire) {
            return Err(CoreError::Conflict("mock transcription preempted".to_owned()));
        }

        let mut guard = self
            .responses
            .lock()
            .map_err(|_| CoreError::Conflict("MockAudioTranscriber mutex poisoned".to_owned()))?;
        guard
            .pop_front()
            .unwrap_or_else(|| Err(CoreError::NotFound("no mock transcript queued".to_owned())))
    }
}

#[cfg(test)]
mod tests {
    use tempfile::NamedTempFile;

    use super::*;

    #[test]
    fn filters_whisper_hallucinations_and_repetition_loops() {
        let json = r#"{
            "result": { "language": "pt" },
            "transcription": [
                { "timestamps": { "from": "00:00:00,000", "to": "00:00:02,000" }, "text": "[MÚSICA]" },
                { "timestamps": { "from": "00:00:02,000", "to": "00:00:04,000" }, "text": "Olá pessoal, hoje vamos testar o casier." },
                { "timestamps": { "from": "00:00:04,000", "to": "00:00:05,000" }, "text": "Obrigado por assistir." },
                { "timestamps": { "from": "00:00:05,000", "to": "00:00:06,000" }, "text": "E funciona muito bem." },
                { "timestamps": { "from": "00:00:06,000", "to": "00:00:07,000" }, "text": "E funciona muito bem." },
                { "timestamps": { "from": "00:00:07,000", "to": "00:00:08,000" }, "text": "E funciona muito bem." },
                { "timestamps": { "from": "00:00:08,000", "to": "00:00:09,000" }, "text": "E funciona muito bem." }
            ]
        }"#;
        let out = parse_whisper_json(json).expect("parse whisper json");
        assert_eq!(out.language.as_deref(), Some("pt"));
        assert_eq!(out.segments.len(), 3);
        assert!(out.text.contains("Olá pessoal"));
        assert!(!out.text.contains("Obrigado por assistir"));
    }

    #[test]
    fn builds_whisper_cli_flags_with_vad_and_cpu_fallback() {
        let tmp_model = NamedTempFile::new().expect("tmp model");
        let tmp_vad = NamedTempFile::new().expect("tmp vad");
        let req = TranscribeRequest {
            media_path: PathBuf::from("/tmp/sample.mp4"),
            model_path: tmp_model.path().to_owned(),
            vad_model_path: Some(tmp_vad.path().to_owned()),
            whisper_bin: "whisper-cli".to_owned(),
            use_gpu: false,
            language: "auto".to_owned(),
            no_speech_thold: 0.60,
            timeout: Duration::from_secs(60),
            write_srt_sidecar: false,
        };
        let args: Vec<String> = build_whisper_args(&req, Path::new("/tmp/a.wav"), Path::new("/tmp/out"))
            .into_iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(args.contains(&"-l".to_owned()));
        assert!(args.contains(&"auto".to_owned()));
        assert!(args.contains(&"-oj".to_owned()));
        assert!(args.contains(&"-ng".to_owned()));
        assert!(args.contains(&"--vad".to_owned()));
        assert!(args.contains(&"-vm".to_owned()));
    }
}
