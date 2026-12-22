//! Hardened HTTP URL normalization, SSRF defense, redirect validation, and
//! bounded fetching built on `ureq` (pure Rust `rustls`, zero `reqwest`/`openssl`).

use std::collections::HashMap;
use std::io::Read;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, ToSocketAddrs};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use url::{Host, Url};

use crate::error::{CoreError, CoreResult};

/// Default `User-Agent` header sent by [`SafeUreqFetcher`].
pub const DEFAULT_USER_AGENT: &str = "casier/0.1 (+https://github.com/gabrieljcodes/casier)";

/// Default per-request HTTP timeout.
pub const DEFAULT_FETCH_TIMEOUT: Duration = Duration::from_secs(15);

/// Default maximum HTTP response body size (8 MiB).
pub const DEFAULT_MAX_RESPONSE_BYTES: usize = 8 * 1024 * 1024;

/// Default maximum manual redirect hops.
pub const DEFAULT_MAX_REDIRECTS: usize = 5;

const TRACKING_EXACT_PARAMS: &[&str] = &[
    "fbclid", "gclid", "mc_cid", "mc_eid", "igshid", "ref_src", "si",
];

/// Validates and normalizes an external URL for safe fetching and storage.
///
/// Allows **only** `http` and `https`, strips embedded userinfo, and removes
/// common tracking query parameters (`utm_*`, `fbclid`, `gclid`, `mc_cid`,
/// `mc_eid`, `igshid`, `ref_src`, `si`) while preserving meaningful query params.
pub fn clean_url(raw: &str) -> CoreResult<Url> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(CoreError::InvalidInput("URL cannot be empty".to_owned()));
    }

    let mut url = Url::parse(trimmed)
        .map_err(|err| CoreError::InvalidInput(format!("invalid URL: {err}")))?;

    ensure_http_scheme(&url)?;
    ensure_has_host(&url)?;
    strip_userinfo(&mut url);
    strip_tracking_params(&mut url);

    Ok(url)
}

/// Returns `true` if `ip` must never be contacted by outbound URL fetchers.
///
/// Blocks loopback, unspecified, RFC1918 private, link-local, **CGNAT (`100.64.0.0/10`)**,
/// multicast, broadcast, documentation/benchmarking/reserved ranges, unique-local IPv6,
/// and **IPv4-mapped IPv6 (`::ffff:x.y.z.w`)** pointing to any forbidden IPv4 range.
#[must_use]
pub fn is_forbidden_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_forbidden_ipv4(v4),
        IpAddr::V6(v6) => is_forbidden_ipv6(v6),
    }
}

fn is_forbidden_ipv4(v4: Ipv4Addr) -> bool {
    let o = v4.octets();
    v4.is_loopback()
        || v4.is_private()
        || v4.is_link_local()
        || v4.is_broadcast()
        || v4.is_multicast()
        || v4.is_unspecified()
        || o[0] == 0
        // CGNAT 100.64.0.0/10
        || (o[0] == 100 && (64..=127).contains(&o[1]))
        // IETF protocol assignments 192.0.0.0/24
        || (o[0] == 192 && o[1] == 0 && o[2] == 0)
        // TEST-NET-1 192.0.2.0/24
        || (o[0] == 192 && o[1] == 0 && o[2] == 2)
        // Deprecated 6to4 relay 192.88.99.0/24
        || (o[0] == 192 && o[1] == 88 && o[2] == 99)
        // Benchmarking 198.18.0.0/15
        || (o[0] == 198 && (o[1] == 18 || o[1] == 19))
        // TEST-NET-2 198.51.100.0/24
        || (o[0] == 198 && o[1] == 51 && o[2] == 100)
        // TEST-NET-3 203.0.113.0/24
        || (o[0] == 203 && o[1] == 0 && o[2] == 113)
        // Reserved 240.0.0.0/4
        || o[0] >= 240
}

fn is_forbidden_ipv6(v6: Ipv6Addr) -> bool {
    if let Some(v4) = v6.to_ipv4_mapped() {
        return is_forbidden_ipv4(v4);
    }

    let s = v6.segments();
    // Loopback, unspecified, multicast
    if v6.is_loopback() || v6.is_unspecified() || v6.is_multicast() {
        return true;
    }
    // Deprecated IPv4-compatible IPv6 ::a.b.c.d
    if s[0] == 0 && s[1] == 0 && s[2] == 0 && s[3] == 0 && s[4] == 0 && s[5] == 0 {
        return true;
    }
    // Unique local fc00::/7
    if (s[0] & 0xfe00) == 0xfc00 {
        return true;
    }
    // Link-local fe80::/10 and deprecated site-local fec0::/10
    if (s[0] & 0xffc0) == 0xfe80 || (s[0] & 0xffc0) == 0xfec0 {
        return true;
    }
    // Documentation 2001:db8::/32
    if s[0] == 0x2001 && s[1] == 0x0db8 {
        return true;
    }
    // Teredo 2001:0::/32
    if s[0] == 0x2001 && s[1] == 0x0000 {
        return true;
    }
    // Benchmarking 2001:2::/48
    if s[0] == 0x2001 && s[1] == 0x0002 && s[2] == 0 {
        return true;
    }
    // Discard-only 100::/64
    if s[0] == 0x0100 && s[1] == 0 && s[2] == 0 && s[3] == 0 {
        return true;
    }
    // NAT64 well-known 64:ff9b::/96 and local-use 64:ff9b:1::/48
    if s[0] == 0x0064
        && s[1] == 0xff9b
        && (s[2] == 0x0001 || (s[2] == 0 && s[3] == 0 && s[4] == 0 && s[5] == 0))
    {
        return true;
    }
    false
}

/// Validates URL scheme, resolves the host via DNS (or literal IP), and rejects
/// empty results or **any** resolved address failing [`is_forbidden_ip`].
pub fn resolve_and_validate_host(url: &Url) -> CoreResult<Vec<SocketAddr>> {
    ensure_http_scheme(url)?;
    let port = url.port_or_known_default().ok_or_else(|| {
        CoreError::SecurityViolation(format!("unsupported URL scheme '{}'", url.scheme()))
    })?;

    let addrs = match url.host() {
        Some(Host::Ipv4(v4)) => vec![SocketAddr::new(IpAddr::V4(v4), port)],
        Some(Host::Ipv6(v6)) => vec![SocketAddr::new(IpAddr::V6(v6), port)],
        Some(Host::Domain(domain)) => {
            if domain.is_empty() {
                return Err(CoreError::InvalidInput("URL host is empty".to_owned()));
            }
            if domain.eq_ignore_ascii_case("localhost")
                || domain.to_ascii_lowercase().ends_with(".localhost")
            {
                return Err(CoreError::SecurityViolation(format!(
                    "refusing loopback host '{domain}'"
                )));
            }
            let resolved: Vec<SocketAddr> = (domain, port)
                .to_socket_addrs()
                .map_err(|err| {
                    CoreError::Io(std::io::Error::new(
                        err.kind(),
                        format!("DNS resolution failed for '{domain}': {err}"),
                    ))
                })?
                .collect();
            if resolved.is_empty() {
                return Err(CoreError::Validation(format!(
                    "DNS returned no addresses for '{domain}'"
                )));
            }
            resolved
        }
        None => return Err(CoreError::InvalidInput("URL has no host".to_owned())),
    };

    for addr in &addrs {
        if is_forbidden_ip(addr.ip()) {
            return Err(CoreError::SecurityViolation(format!(
                "refusing forbidden IP {} for URL host",
                addr.ip()
            )));
        }
    }

    Ok(addrs)
}

/// Per-request configuration passed to [`UrlFetcher::fetch`].
#[derive(Clone)]
pub struct FetchRequestOptions {
    /// Optional `Accept` header value.
    pub accept: Option<String>,
    /// Optional bearer token (NEVER logged, formatted in `Debug`, or leaked into errors).
    pub bearer_token: Option<String>,
    /// Overall request timeout.
    pub timeout: Duration,
    /// Maximum allowed response body size in bytes.
    pub max_bytes: usize,
    /// Maximum number of manual HTTP redirect hops.
    pub max_redirects: usize,
}

impl std::fmt::Debug for FetchRequestOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FetchRequestOptions")
            .field("accept", &self.accept)
            .field(
                "bearer_token",
                &self.bearer_token.as_ref().map(|_| "[REDACTED]"),
            )
            .field("timeout", &self.timeout)
            .field("max_bytes", &self.max_bytes)
            .field("max_redirects", &self.max_redirects)
            .finish()
    }
}

impl Default for FetchRequestOptions {
    fn default() -> Self {
        Self {
            accept: None,
            bearer_token: None,
            timeout: DEFAULT_FETCH_TIMEOUT,
            max_bytes: DEFAULT_MAX_RESPONSE_BYTES,
            max_redirects: DEFAULT_MAX_REDIRECTS,
        }
    }
}

/// Response returned by [`UrlFetcher::fetch`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FetchedResponse {
    /// Final URL after following validated redirects.
    pub final_url: Url,
    /// HTTP status code.
    pub status: u16,
    /// Raw `Content-Type` header value, when present.
    pub content_type: Option<String>,
    /// Bounded response body bytes.
    pub body: Vec<u8>,
}

/// Outbound URL fetching abstraction enabling deterministic offline testing.
pub trait UrlFetcher: Send + Sync {
    /// Fetches `url` under SSRF, redirect, timeout, and byte-cap policies.
    fn fetch(&self, url: &Url, opts: &FetchRequestOptions) -> CoreResult<FetchedResponse>;
}

/// Production [`UrlFetcher`] backed by `ureq` with manual redirect verification
/// and strict per-hop DNS/IP SSRF blocking.
#[derive(Debug, Clone)]
pub struct SafeUreqFetcher {
    user_agent: String,
}

impl Default for SafeUreqFetcher {
    fn default() -> Self {
        Self {
            user_agent: DEFAULT_USER_AGENT.to_owned(),
        }
    }
}

impl SafeUreqFetcher {
    /// Creates a fetcher using a custom `User-Agent` header.
    #[must_use]
    pub fn with_user_agent(user_agent: impl Into<String>) -> Self {
        Self {
            user_agent: user_agent.into(),
        }
    }
}

impl UrlFetcher for SafeUreqFetcher {
    fn fetch(&self, url: &Url, opts: &FetchRequestOptions) -> CoreResult<FetchedResponse> {
        let mut current = url.clone();
        ensure_http_scheme(&current)?;
        strip_userinfo(&mut current);
        let initial_origin = url_origin_key(&current);

        let agent: ureq::Agent = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .max_redirects(0)
            .timeout_global(Some(opts.timeout))
            .user_agent(&self.user_agent)
            .build()
            .into();

        for hop in 0..=opts.max_redirects {
            ensure_http_scheme(&current)?;
            ensure_has_host(&current)?;
            strip_userinfo(&mut current);
            let _validated_addrs = resolve_and_validate_host(&current)?;

            let mut req = agent.get(current.as_str());
            if let Some(accept) = opts.accept.as_deref() {
                req = req.header("Accept", accept);
            }
            // Only send Authorization to the initial origin (never leak tokens on redirects).
            if url_origin_key(&current) == initial_origin
                && let Some(token) = opts.bearer_token.as_deref().filter(|t| !t.is_empty())
            {
                req = req.header("Authorization", &format!("Bearer {token}"));
            }

            let mut response = req.call().map_err(|err| {
                CoreError::Io(std::io::Error::other(scrub_secret(
                    &format!(
                        "HTTP fetch failed for {}: {err}",
                        current.host_str().unwrap_or("")
                    ),
                    opts.bearer_token.as_deref(),
                )))
            })?;

            let status = response.status().as_u16();
            if is_redirect_status(status) {
                if hop == opts.max_redirects {
                    return Err(CoreError::Validation(format!(
                        "exceeded maximum redirect limit ({})",
                        opts.max_redirects
                    )));
                }
                let location = response
                    .headers()
                    .get("location")
                    .and_then(|v| v.to_str().ok())
                    .ok_or_else(|| {
                        CoreError::Validation(format!("redirect HTTP {status} missing Location"))
                    })?;
                let mut next = current.join(location).map_err(|err| {
                    CoreError::InvalidInput(format!("invalid redirect URL: {err}"))
                })?;
                ensure_http_scheme(&next)?;
                strip_userinfo(&mut next);
                current = next;
                continue;
            }

            let content_type = response
                .headers()
                .get("content-type")
                .and_then(|v| v.to_str().ok())
                .map(str::to_owned);

            let cap = (opts.max_bytes as u64).saturating_add(1);
            let mut body = Vec::new();
            response
                .body_mut()
                .as_reader()
                .take(cap)
                .read_to_end(&mut body)
                .map_err(|err| {
                    CoreError::Io(std::io::Error::new(
                        err.kind(),
                        scrub_secret(
                            &format!("failed reading HTTP body: {err}"),
                            opts.bearer_token.as_deref(),
                        ),
                    ))
                })?;

            if body.len() > opts.max_bytes {
                return Err(CoreError::Validation(format!(
                    "response body exceeded cap of {} bytes",
                    opts.max_bytes
                )));
            }

            return Ok(FetchedResponse {
                final_url: current,
                status,
                content_type,
                body,
            });
        }

        Err(CoreError::Validation(format!(
            "exceeded maximum redirect limit ({})",
            opts.max_redirects
        )))
    }
}

/// Canned response registered in [`MockUrlFetcher`].
#[derive(Debug, Clone)]
pub enum MockResponse {
    /// Static HTTP response body.
    Body {
        /// HTTP status code.
        status: u16,
        /// Optional `Content-Type` header.
        content_type: Option<String>,
        /// Response body bytes.
        body: Vec<u8>,
    },
    /// Redirect hop pointing to `location`.
    Redirect {
        /// HTTP 3xx status code.
        status: u16,
        /// Target `Location` header value (absolute or relative).
        location: String,
    },
    /// Simulated transport error.
    Error(String),
}

impl MockResponse {
    /// Convenience constructor for a `200 OK` HTML response.
    #[must_use]
    pub fn html(body: impl Into<String>) -> Self {
        Self::Body {
            status: 200,
            content_type: Some("text/html; charset=utf-8".to_owned()),
            body: body.into().into_bytes(),
        }
    }

    /// Convenience constructor for a `200 OK` JSON response.
    #[must_use]
    pub fn json(body: impl Into<String>) -> Self {
        Self::Body {
            status: 200,
            content_type: Some("application/json; charset=utf-8".to_owned()),
            body: body.into().into_bytes(),
        }
    }

    /// Convenience constructor for an arbitrary HTTP status with plain body.
    #[must_use]
    pub fn status(status: u16, body: impl Into<String>) -> Self {
        Self::Body {
            status,
            content_type: Some("text/plain; charset=utf-8".to_owned()),
            body: body.into().into_bytes(),
        }
    }

    /// Convenience constructor for a `302 Found` redirect.
    #[must_use]
    pub fn redirect(location: impl Into<String>) -> Self {
        Self::Redirect {
            status: 302,
            location: location.into(),
        }
    }
}

/// Recorded request metadata captured by [`MockUrlFetcher`] (secret-safe).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordedFetch {
    /// Requested URL string.
    pub url: String,
    /// Whether a non-empty bearer token was attached for this hop.
    pub had_bearer_auth: bool,
}

/// Deterministic offline [`UrlFetcher`] fixture that enforces scheme checks,
/// literal-IP / `localhost` SSRF blocking, redirect limits, and byte caps.
#[derive(Debug, Default, Clone)]
pub struct MockUrlFetcher {
    fixtures: Arc<Mutex<HashMap<String, MockResponse>>>,
    requests: Arc<Mutex<Vec<RecordedFetch>>>,
}

impl MockUrlFetcher {
    /// Creates an empty mock fetcher.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a response fixture for an exact URL string.
    pub fn insert(&self, url: impl Into<String>, response: MockResponse) {
        self.fixtures
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(url.into(), response);
    }

    /// Returns all hops recorded so far (without storing secret token values).
    #[must_use]
    pub fn recorded_requests(&self) -> Vec<RecordedFetch> {
        self.requests
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl UrlFetcher for MockUrlFetcher {
    fn fetch(&self, url: &Url, opts: &FetchRequestOptions) -> CoreResult<FetchedResponse> {
        let mut current = url.clone();
        ensure_http_scheme(&current)?;
        strip_userinfo(&mut current);
        let initial_origin = url_origin_key(&current);

        for hop in 0..=opts.max_redirects {
            ensure_http_scheme(&current)?;
            ensure_has_host(&current)?;
            strip_userinfo(&mut current);
            validate_mock_host(&current)?;

            let had_bearer_auth = url_origin_key(&current) == initial_origin
                && opts.bearer_token.as_deref().is_some_and(|t| !t.is_empty());

            self.requests
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(RecordedFetch {
                    url: current.as_str().to_owned(),
                    had_bearer_auth,
                });

            let fixture = self
                .fixtures
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .get(current.as_str())
                .cloned()
                .ok_or_else(|| {
                    CoreError::NotFound(format!("no mock fixture for URL {}", current.as_str()))
                })?;

            match fixture {
                MockResponse::Redirect { status, location } => {
                    if !is_redirect_status(status) {
                        return Err(CoreError::InvalidInput(format!(
                            "mock redirect status {status} is not 3xx"
                        )));
                    }
                    if hop == opts.max_redirects {
                        return Err(CoreError::Validation(format!(
                            "exceeded maximum redirect limit ({})",
                            opts.max_redirects
                        )));
                    }
                    let mut next = current.join(&location).map_err(|err| {
                        CoreError::InvalidInput(format!("invalid redirect URL: {err}"))
                    })?;
                    ensure_http_scheme(&next)?;
                    strip_userinfo(&mut next);
                    current = next;
                }
                MockResponse::Error(msg) => {
                    return Err(CoreError::Io(std::io::Error::other(scrub_secret(
                        &msg,
                        opts.bearer_token.as_deref(),
                    ))));
                }
                MockResponse::Body {
                    status,
                    content_type,
                    body,
                } => {
                    if body.len() > opts.max_bytes {
                        return Err(CoreError::Validation(format!(
                            "response body exceeded cap of {} bytes",
                            opts.max_bytes
                        )));
                    }
                    return Ok(FetchedResponse {
                        final_url: current,
                        status,
                        content_type,
                        body,
                    });
                }
            }
        }

        Err(CoreError::Validation(format!(
            "exceeded maximum redirect limit ({})",
            opts.max_redirects
        )))
    }
}

fn validate_mock_host(url: &Url) -> CoreResult<()> {
    match url.host() {
        Some(Host::Ipv4(v4)) if is_forbidden_ipv4(v4) => Err(CoreError::SecurityViolation(
            format!("refusing forbidden IP {v4} for URL host"),
        )),
        Some(Host::Ipv6(v6)) if is_forbidden_ipv6(v6) => Err(CoreError::SecurityViolation(
            format!("refusing forbidden IP {v6} for URL host"),
        )),
        Some(Host::Domain(domain))
            if domain.eq_ignore_ascii_case("localhost")
                || domain.to_ascii_lowercase().ends_with(".localhost") =>
        {
            Err(CoreError::SecurityViolation(format!(
                "refusing loopback host '{domain}'"
            )))
        }
        Some(_) => Ok(()),
        None => Err(CoreError::InvalidInput("URL has no host".to_owned())),
    }
}

fn ensure_http_scheme(url: &Url) -> CoreResult<()> {
    match url.scheme() {
        "http" | "https" => Ok(()),
        other => Err(CoreError::SecurityViolation(format!(
            "unsupported URL scheme '{other}'; only http and https are allowed"
        ))),
    }
}

fn ensure_has_host(url: &Url) -> CoreResult<()> {
    if url.host().is_none() {
        return Err(CoreError::InvalidInput("URL has no host".to_owned()));
    }
    Ok(())
}

fn strip_userinfo(url: &mut Url) {
    if !url.username().is_empty() {
        let _ = url.set_username("");
    }
    if url.password().is_some() {
        let _ = url.set_password(None);
    }
}

fn strip_tracking_params(url: &mut Url) {
    let kept: Vec<(String, String)> = url
        .query_pairs()
        .filter(|(k, _)| {
            let lower = k.to_ascii_lowercase();
            !lower.starts_with("utm_") && !TRACKING_EXACT_PARAMS.contains(&lower.as_str())
        })
        .map(|(k, v)| (k.into_owned(), v.into_owned()))
        .collect();

    if kept.is_empty() {
        url.set_query(None);
    } else {
        let mut pairs = url.query_pairs_mut();
        pairs.clear();
        for (k, v) in kept {
            pairs.append_pair(&k, &v);
        }
    }
}

fn url_origin_key(url: &Url) -> (String, String, Option<u16>) {
    (
        url.scheme().to_ascii_lowercase(),
        url.host_str().unwrap_or_default().to_ascii_lowercase(),
        url.port_or_known_default(),
    )
}

const fn is_redirect_status(status: u16) -> bool {
    matches!(status, 301 | 302 | 303 | 307 | 308)
}

/// Replaces any accidental occurrence of a bearer secret in error text.
pub(crate) fn scrub_secret(message: &str, secret: Option<&str>) -> String {
    match secret.filter(|s| !s.is_empty()) {
        Some(tok) => message.replace(tok, "[REDACTED]"),
        None => message.to_owned(),
    }
}
