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
const MAX_IDLE_CONNECTIONS: usize = 4;
const MAX_IDLE_CONNECTIONS_PER_HOST: usize = 2;
const MAX_IDLE_CONN_AGE: Duration = Duration::from_secs(120);

fn build_pooled_agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .http_status_as_error(false)
        .max_idle_connections(MAX_IDLE_CONNECTIONS)
        .max_idle_connections_per_host(MAX_IDLE_CONNECTIONS_PER_HOST)
        .max_idle_age(MAX_IDLE_CONN_AGE)
        .build()
        .into()
}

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

/// HTTP client speaking `OpenAI` `/v1/chat/completions` over loopback or an explicitly
/// configured remote HTTPS/HTTP endpoint.
///
/// Reuses a pooled [`ureq::Agent`] so consecutive requests keep TLS/TCP connections alive
/// (avoiding repeated DNS lookups and TLS handshakes).
#[derive(Clone)]
pub struct OpenAiVlmClient {
    base_url: String,
    model: Option<String>,
    api_key: Option<String>,
    agent: ureq::Agent,
}

impl std::fmt::Debug for OpenAiVlmClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpenAiVlmClient")
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field("has_api_key", &self.api_key.is_some())
            .finish_non_exhaustive()
    }
}

impl OpenAiVlmClient {
    /// Constructs a local client after verifying `base_url` points strictly to loopback HTTP.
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
            model: None,
            api_key: None,
            agent: build_pooled_agent(),
        })
    }

    /// Constructs a client targeting an explicitly configured remote OpenAI-compatible server
    /// (e.g. `https://llama.gabrieljcodes.online`) with optional model override and Bearer API key.
    pub fn new_remote(
        base_url: &str,
        model: Option<String>,
        api_key: Option<String>,
    ) -> CoreResult<Self> {
        let trimmed = base_url.trim().trim_end_matches('/');
        let parsed = url::Url::parse(trimmed).map_err(|err| {
            CoreError::InvalidInput(format!("invalid remote VLM URL '{base_url}': {err}"))
        })?;
        if !matches!(parsed.scheme(), "https" | "http") {
            return Err(CoreError::SecurityViolation(format!(
                "remote VLM URL must use https:// or http://, got '{base_url}'"
            )));
        }
        if parsed.host_str().is_none_or(str::is_empty) {
            return Err(CoreError::InvalidInput(format!(
                "remote VLM URL missing host: '{base_url}'"
            )));
        }
        if parsed.query().is_some() || parsed.fragment().is_some() {
            return Err(CoreError::InvalidInput(format!(
                "remote VLM URL must not include query or fragment: '{base_url}'"
            )));
        }
        let normalized = trimmed
            .strip_suffix("/v1/chat/completions")
            .or_else(|| trimmed.strip_suffix("/v1"))
            .unwrap_or(trimmed)
            .trim_end_matches('/')
            .to_owned();
        let model = model.and_then(|m| {
            let t = m.trim().to_owned();
            (!t.is_empty()).then_some(t)
        });
        let api_key = api_key.and_then(|k| {
            let t = k.trim().to_owned();
            (!t.is_empty()).then_some(t)
        });
        Ok(Self {
            base_url: normalized,
            model,
            api_key,
            agent: build_pooled_agent(),
        })
    }

    /// Returns the validated base URL.
    #[must_use]
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Returns a concise non-secret label for telemetry (e.g. `remote:llama.example.com`).
    #[must_use]
    pub fn display_label(&self) -> String {
        let host = url::Url::parse(&self.base_url)
            .ok()
            .and_then(|u| u.host_str().map(str::to_owned))
            .unwrap_or_else(|| self.base_url.clone());
        match &self.model {
            Some(m) => format!("remote:{m}@{host}"),
            None => format!("remote:{host}"),
        }
    }

    /// Builds the OpenAI-compatible request JSON body for `/v1/chat/completions`.
    #[must_use]
    pub fn build_request_body(req: &VlmRequest) -> Value {
        Self::build_request_body_with_model(req, None)
    }

    /// Probes `GET {base_url}/v1/models` to verify connectivity, API key auth, latency,
    /// and advertised model IDs (used by `POST /v1/config/profiles/test`).
    pub fn probe_models(&self, timeout: Duration) -> CoreResult<(u16, Vec<String>, u64)> {
        let endpoint = format!("{}/v1/models", self.base_url);
        let started = Instant::now();

        let mut request = self
            .agent
            .get(&endpoint)
            .config()
            .timeout_global(Some(timeout))
            .build();
        if let Some(ref key) = self.api_key {
            request = request.header("authorization", &format!("Bearer {key}"));
        }
        let mut response = request.call().map_err(|err| {
            CoreError::Io(std::io::Error::other(format!(
                "probe to {endpoint} failed: {err}"
            )))
        })?;

        let status = response.status().as_u16();
        let body_text = response.body_mut().read_to_string().unwrap_or_default();
        let latency_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        if !(200..300).contains(&status) {
            return Ok((status, Vec::new(), latency_ms));
        }

        let mut models = Vec::new();
        if let Ok(parsed) = serde_json::from_str::<Value>(&body_text) {
            if let Some(arr) = parsed.get("data").and_then(Value::as_array) {
                for item in arr {
                    if let Some(id) = item.get("id").and_then(Value::as_str) {
                        models.push(id.to_owned());
                    }
                }
            }
            if models.is_empty()
                && let Some(arr) = parsed.get("models").and_then(Value::as_array)
            {
                for item in arr {
                    if let Some(name) = item
                        .get("model")
                        .or_else(|| item.get("name"))
                        .and_then(Value::as_str)
                    {
                        models.push(name.to_owned());
                    }
                }
            }
        }
        Ok((status, models, latency_ms))
    }

    fn build_request_body_with_model(req: &VlmRequest, model: Option<&str>) -> Value {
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
        if let Some(m) = model {
            body["model"] = json!(m);
        }
        if req.reasoning_off {
            body["chat_template_kwargs"] = json!({ "enable_thinking": false });
        }
        body
    }
}

impl VlmBackend for OpenAiVlmClient {
    fn classify(&self, req: &VlmRequest) -> CoreResult<String> {
        let endpoint = format!("{}/v1/chat/completions", self.base_url);
        let payload =
            serde_json::to_vec(&Self::build_request_body_with_model(req, self.model.as_deref()))?;
        let mut request = self
            .agent
            .post(&endpoint)
            .config()
            .timeout_global(Some(req.timeout))
            .build()
            .header("content-type", "application/json");
        if let Some(ref key) = self.api_key {
            request = request.header("authorization", &format!("Bearer {key}"));
        }
        let mut response = request.send(&payload[..]).map_err(|err| {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remote_client_normalizes_https_url_and_populates_model_without_relaxing_local_new() {
        assert!(OpenAiVlmClient::new("https://llama.example.com").is_err());

        let c1 = OpenAiVlmClient::new_remote(
            "https://llama.gabrieljcodes.online/v1/",
            Some("qwen3-vl".to_owned()),
            Some("secret-token".to_owned()),
        )
        .expect("valid remote https url");
        assert_eq!(c1.base_url(), "https://llama.gabrieljcodes.online");
        assert_eq!(c1.display_label(), "remote:qwen3-vl@llama.gabrieljcodes.online");

        let c2 = OpenAiVlmClient::new_remote(
            "https://llama.gabrieljcodes.online/v1/chat/completions",
            None,
            None,
        )
        .expect("strip chat completions suffix");
        assert_eq!(c2.base_url(), "https://llama.gabrieljcodes.online");
        assert_eq!(c2.display_label(), "remote:llama.gabrieljcodes.online");

        assert!(OpenAiVlmClient::new_remote("ftp://llama.example.com", None, None).is_err());
        assert!(
            OpenAiVlmClient::new_remote("https://llama.example.com?foo=bar", None, None).is_err()
        );

        let req = VlmRequest {
            messages: vec![json!({"role": "user", "content": "hi"})],
            json_schema: json!({"type": "object"}),
            max_tokens: 256,
            timeout: Duration::from_secs(10),
            reasoning_off: true,
        };
        let body = OpenAiVlmClient::build_request_body_with_model(&req, Some("qwen3-vl"));
        assert_eq!(body["model"], "qwen3-vl");
    }

    #[test]
    fn reuses_keep_alive_connection_across_calls() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use std::sync::Arc;
        use std::sync::atomic::AtomicUsize;

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");
        let accepts = Arc::new(AtomicUsize::new(0));
        let accepts_srv = Arc::clone(&accepts);

        let handle = thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept client");
            accepts_srv.fetch_add(1, Ordering::SeqCst);
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .expect("set read timeout");

            let body = r#"{"choices":[{"message":{"content":"{\"ok\":true}"}}]}"#;
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{body}",
                body.len()
            );

            for _ in 0..2 {
                let mut buf = Vec::new();
                let mut chunk = [0_u8; 4096];
                let header_end = loop {
                    let n = stream.read(&mut chunk).expect("read request headers");
                    assert!(n > 0, "client closed connection prematurely");
                    buf.extend_from_slice(&chunk[..n]);
                    if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        break pos + 4;
                    }
                };
                let headers = String::from_utf8_lossy(&buf[..header_end]);
                let content_len: usize = headers
                    .lines()
                    .find_map(|line| {
                        let (k, v) = line.split_once(':')?;
                        k.eq_ignore_ascii_case("content-length")
                            .then(|| v.trim().parse().ok())
                            .flatten()
                    })
                    .unwrap_or(0);
                while buf.len() < header_end + content_len {
                    let n = stream.read(&mut chunk).expect("read request body");
                    assert!(n > 0, "client closed body prematurely");
                    buf.extend_from_slice(&chunk[..n]);
                }
                stream
                    .write_all(response.as_bytes())
                    .expect("write response");
                stream.flush().expect("flush response");
            }
        });

        let client = OpenAiVlmClient::new(&format!("http://{addr}")).expect("loopback client");
        let req = VlmRequest {
            messages: vec![json!({"role": "user", "content": "hi"})],
            json_schema: json!({"type": "object"}),
            max_tokens: 64,
            timeout: Duration::from_secs(5),
            reasoning_off: true,
        };
        assert_eq!(
            client.classify(&req).expect("first call"),
            r#"{"ok":true}"#
        );
        assert_eq!(
            client.classify(&req).expect("second call"),
            r#"{"ok":true}"#
        );
        drop(client);
        handle.join().expect("server thread joined");
        assert_eq!(
            accepts.load(Ordering::SeqCst),
            1,
            "expected both calls to share one keep-alive TCP connection"
        );
    }
}
