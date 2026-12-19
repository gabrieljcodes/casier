//! Loopback OpenAI-compatible VLM client (`ureq` + `rustls`) and offline test mock.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::error::{CoreError, CoreResult};
use crate::gpu::supervisor::parse_loopback_bind_addr;

const MAX_ERROR_BODY_CHARS: usize = 512;
const CANCEL_POLL_INTERVAL: Duration = Duration::from_millis(10);

/// Structured request issued to a [`VlmBackend`].
#[derive(Debug, Clone)]
pub struct VlmRequest {
    /// OpenAI-format chat messages (`system`, `user`).
    pub messages: Vec<Value>,
    /// Strict JSON Schema passed via `response_format`.
    pub json_schema: Value,
    /// Upper bound on generated tokens.
    pub max_tokens: u32,
    /// Wall-clock timeout for the completion call.
    pub timeout: Duration,
    /// When `true`, sends `chat_template_kwargs.enable_thinking = false`.
    pub reasoning_off: bool,
}

/// Abstraction over live loopback `llama-server` inference and offline test mocks.
pub trait VlmBackend: Send + Sync {
    /// Executes a single structured classification call and returns raw assistant JSON text.
    fn classify(&self, req: &VlmRequest) -> CoreResult<String>;
}

/// HTTP client speaking `OpenAI` `/v1/chat/completions` strictly over loopback.
#[derive(Debug, Clone)]
pub struct OpenAiVlmClient {
    base_url: String,
}

impl OpenAiVlmClient {
    /// Constructs a client after verifying `base_url` points strictly to loopback HTTP.
    pub fn new(base_url: &str) -> CoreResult<Self> {
        let trimmed = base_url.trim().trim_end_matches('/');
        let rest = trimmed.strip_prefix("http://").ok_or_else(|| {
            CoreError::SecurityViolation(format!(
                "VLM base_url must use plain loopback http://, got '{base_url}'"
            ))
        })?;
        let authority = rest.split('/').next().unwrap_or(rest);
        let _validated = parse_loopback_bind_addr(authority)?;
        if authority != rest {
            return Err(CoreError::InvalidInput(format!(
                "VLM base_url must not contain a path suffix, got '{base_url}'"
            )));
        }
        Ok(Self {
            base_url: format!("http://{authority}"),
        })
    }

    /// Returns the validated loopback base URL.
    #[must_use]
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Builds the OpenAI-compatible request JSON body for `/v1/chat/completions`.
    #[must_use]
    pub fn build_request_body(req: &VlmRequest) -> Value {
        let mut body = json!({
            "messages": req.messages,
            "temperature": 0.0,
            "max_tokens": req.max_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "casier_triage",
                    "strict": true,
                    "schema": req.json_schema,
                }
            }
        });
        if req.reasoning_off {
            body["chat_template_kwargs"] = json!({ "enable_thinking": false });
        }
        body
    }
}

impl VlmBackend for OpenAiVlmClient {
    fn classify(&self, req: &VlmRequest) -> CoreResult<String> {
        let endpoint = format!("{}/v1/chat/completions", self.base_url);
        let payload = serde_json::to_vec(&Self::build_request_body(req))?;
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .timeout_global(Some(req.timeout))
            .build()
            .into();

        let mut response = agent
            .post(&endpoint)
            .header("content-type", "application/json")
            .send(&payload[..])
            .map_err(|err| {
                CoreError::Io(std::io::Error::other(format!(
                    "VLM request to {endpoint} failed: {err}"
                )))
            })?;

        let status = response.status().as_u16();
        let body_text = response.body_mut().read_to_string().map_err(|err| {
            CoreError::Io(std::io::Error::other(format!(
                "failed reading VLM response body: {err}"
            )))
        })?;

        if !(200..300).contains(&status) {
            let snippet = truncate_snippet(&body_text, MAX_ERROR_BODY_CHARS);
            return Err(CoreError::Io(std::io::Error::other(format!(
                "VLM returned HTTP {status}: {snippet}"
            ))));
        }

        extract_assistant_content(&body_text)
    }
}

fn extract_assistant_content(body_text: &str) -> CoreResult<String> {
    let parsed: Value = serde_json::from_str(body_text)?;
    parsed
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .and_then(|choice| choice.get("message"))
        .and_then(|msg| msg.get("content"))
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| {
            CoreError::Validation(
                "VLM response missing choices[0].message.content string".to_owned(),
            )
        })
}

fn truncate_snippet(input: &str, max_chars: usize) -> String {
    match input.char_indices().nth(max_chars) {
        Some((idx, _)) => input[..idx].to_owned(),
        None => input.to_owned(),
    }
}

struct MockVlmState {
    queue: VecDeque<CoreResult<String>>,
    default_response: Option<String>,
    requests: Vec<VlmRequest>,
}

/// Deterministic offline [`VlmBackend`] supporting scripted JSON responses,
/// simulated inference latency, cooperative cancellation, and request capture.
pub struct MockVlmBackend {
    state: Mutex<MockVlmState>,
    delay: Duration,
    cancel_flag: Option<std::sync::Arc<AtomicBool>>,
}

impl std::fmt::Debug for MockVlmBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MockVlmBackend")
            .field("delay", &self.delay)
            .finish_non_exhaustive()
    }
}

impl MockVlmBackend {
    /// Creates a mock returning `responses` in FIFO order.
    #[must_use]
    pub fn from_responses(responses: impl IntoIterator<Item = CoreResult<String>>) -> Self {
        Self {
            state: Mutex::new(MockVlmState {
                queue: responses.into_iter().collect(),
                default_response: None,
                requests: Vec::new(),
            }),
            delay: Duration::ZERO,
            cancel_flag: None,
        }
    }

    /// Creates a mock that always returns the same JSON string.
    #[must_use]
    pub fn constant(json_response: impl Into<String>) -> Self {
        Self {
            state: Mutex::new(MockVlmState {
                queue: VecDeque::new(),
                default_response: Some(json_response.into()),
                requests: Vec::new(),
            }),
            delay: Duration::ZERO,
            cancel_flag: None,
        }
    }

    /// Simulates inference duration before returning a response.
    #[must_use]
    pub fn with_delay(mut self, delay: Duration) -> Self {
        self.delay = delay;
        self
    }

    /// Aborts simulated inference early when `flag` becomes `true`.
    #[must_use]
    pub fn with_cancel_flag(mut self, flag: std::sync::Arc<AtomicBool>) -> Self {
        self.cancel_flag = Some(flag);
        self
    }

    /// Returns a snapshot of every [`VlmRequest`] received so far.
    #[must_use]
    pub fn recorded_requests(&self) -> Vec<VlmRequest> {
        self.state
            .lock()
            .map(|g| g.requests.clone())
            .unwrap_or_default()
    }

    /// Returns how many classification requests were issued.
    #[must_use]
    pub fn request_count(&self) -> usize {
        self.state.lock().map_or(0, |g| g.requests.len())
    }
}

impl VlmBackend for MockVlmBackend {
    fn classify(&self, req: &VlmRequest) -> CoreResult<String> {
        if !self.delay.is_zero() {
            let deadline = Instant::now() + self.delay;
            while Instant::now() < deadline {
                if self
                    .cancel_flag
                    .as_ref()
                    .is_some_and(|f| f.load(Ordering::Acquire))
                {
                    return Err(CoreError::Conflict("mock VLM request cancelled".to_owned()));
                }
                let remaining = deadline.saturating_duration_since(Instant::now());
                thread::sleep(remaining.min(CANCEL_POLL_INTERVAL));
            }
        } else if self
            .cancel_flag
            .as_ref()
            .is_some_and(|f| f.load(Ordering::Acquire))
        {
            return Err(CoreError::Conflict("mock VLM request cancelled".to_owned()));
        }

        let mut guard = self
            .state
            .lock()
            .map_err(|_| CoreError::Conflict("MockVlmBackend mutex poisoned".to_owned()))?;
        guard.requests.push(req.clone());
        if let Some(next) = guard.queue.pop_front() {
            return next;
        }
        if let Some(default) = &guard.default_response {
            return Ok(default.clone());
        }
        Err(CoreError::NotFound(
            "MockVlmBackend has no remaining scripted responses".to_owned(),
        ))
    }
}
