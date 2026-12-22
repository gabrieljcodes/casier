//! URL metadata and content extractors:
//! - GitHub repository API + README (optional `GITHUB_TOKEN`, never logged, OG fallback on `403`/`429`)
//! - `YouTube` / video (`yt-dlp` via M2 bounded subprocess runner -> oEmbed -> `OpenGraph`)
//! - General HTML articles (`dom_smoothie` Readability -> compact Markdown converter + OG fallback)

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::sync::Arc;
use std::time::Duration;

use base64::Engine as _;
use casier_protocol::config::CasierConfig;
use dom_smoothie::{Config as ReadabilityConfig, Readability};
use serde_json::{Value, json};
use url::Url;

use crate::db::repos::tags::normalize_slug;
use crate::error::{CoreError, CoreResult};
use crate::extract::subprocess::{DEFAULT_MAX_STDERR_BYTES, SubprocessError, run_bounded_command};
use crate::inbox::net::{FetchRequestOptions, FetchedResponse, UrlFetcher, scrub_secret};

const MAX_READABILITY_ELEMENTS: usize = 60_000;
const MAX_README_BYTES: usize = 16 * 1024;
const MAX_BODY_MARKDOWN_BYTES: usize = 64 * 1024;
const MAX_SUMMARY_CHARS: usize = 400;
const YTDLP_MAX_STDOUT_BYTES: usize = 2 * 1024 * 1024;
const GITHUB_ENV_TOKEN: &str = "GITHUB_TOKEN";

/// Normalized metadata and Markdown content extracted from an external URL.
#[derive(Debug, Clone, PartialEq)]
pub struct ExtractedUrl {
    /// Display title.
    pub title: String,
    /// Concise excerpt/summary.
    pub summary: String,
    /// Markdown body content (README, article body, video description, etc.).
    pub body_markdown: String,
    /// Normalized lowercase domain (leading `www.` stripped).
    pub domain: String,
    /// Normalized `[a-z0-9-]+` English tags derived from topics/language/source.
    pub tags: Vec<String>,
    /// Source-specific structured metadata (stars, language, channel, etc.).
    pub metadata: Value,
    /// Non-fatal extraction or fallback warnings (scrubbed of any secrets).
    pub warnings: Vec<String>,
}

/// Dispatches URL extraction across GitHub, `YouTube`/video, and general Readability HTML.
///
/// Blocking `fetcher.fetch(...)` calls are executed on Tokio's blocking pool so async
/// handlers stay responsive, and optional `yt-dlp` invocations run under
/// [`run_bounded_command`].
pub async fn extract_url(
    url: &Url,
    fetcher: Arc<dyn UrlFetcher>,
    config: &CasierConfig,
) -> CoreResult<ExtractedUrl> {
    let domain = normalized_domain(url);
    let base_opts = FetchRequestOptions {
        accept: None,
        bearer_token: None,
        timeout: Duration::from_secs(config.inbox.url_timeout_secs.max(1)),
        max_bytes: config.inbox.max_response_bytes.max(1024),
        max_redirects: config.inbox.max_redirects,
    };

    if let Some((owner, repo)) = parse_github_repo(url) {
        let token = std::env::var(GITHUB_ENV_TOKEN)
            .ok()
            .filter(|t| !t.trim().is_empty());
        let mut warnings = Vec::new();
        match extract_github_repo(
            &owner,
            &repo,
            &domain,
            Arc::clone(&fetcher),
            &base_opts,
            token,
        )
        .await
        {
            Ok(extracted) => return Ok(extracted),
            Err(warning) => warnings.push(warning),
        }
        let mut fallback = extract_html_article(url, &domain, fetcher, &base_opts).await?;
        fallback.warnings.splice(0..0, warnings);
        return Ok(fallback);
    }

    if is_video_url(url) {
        return extract_video_url(url, &domain, fetcher, &base_opts, config).await;
    }

    extract_html_article(url, &domain, fetcher, &base_opts).await
}

/// Extracts `("owner", "repo")` from `github.com/<owner>/<repo>` URLs,
/// ignoring non-repository paths such as `/explore` or `/settings`.
#[must_use]
pub fn parse_github_repo(url: &Url) -> Option<(String, String)> {
    let host = url.host_str()?.to_ascii_lowercase();
    if host != "github.com" && host != "www.github.com" {
        return None;
    }
    let segments: Vec<&str> = url.path_segments()?.filter(|s| !s.is_empty()).collect();
    if segments.len() < 2 {
        return None;
    }
    let owner = segments[0];
    let repo = segments[1].strip_suffix(".git").unwrap_or(segments[1]);
    if owner.is_empty() || repo.is_empty() {
        return None;
    }
    let lower_owner = owner.to_ascii_lowercase();
    if matches!(
        lower_owner.as_str(),
        "explore"
            | "features"
            | "topics"
            | "trending"
            | "collections"
            | "events"
            | "sponsors"
            | "settings"
            | "notifications"
            | "marketplace"
            | "pricing"
            | "login"
            | "signup"
            | "about"
            | "orgs"
            | "search"
    ) {
        return None;
    }
    if !is_safe_github_segment(owner) || !is_safe_github_segment(repo) {
        return None;
    }
    // Only treat root repo pages (or /tree, /blob excluded) as repo API targets.
    if segments.len() > 2 {
        return None;
    }
    Some((owner.to_owned(), repo.to_owned()))
}

fn is_safe_github_segment(seg: &str) -> bool {
    seg.bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
        && seg != "."
        && seg != ".."
}

/// Returns `true` for `YouTube` / Vimeo video URLs eligible for `yt-dlp` / oEmbed.
#[must_use]
pub fn is_video_url(url: &Url) -> bool {
    let Some(host) = url.host_str() else {
        return false;
    };
    let lower = host.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "youtube.com"
            | "www.youtube.com"
            | "m.youtube.com"
            | "music.youtube.com"
            | "youtu.be"
            | "vimeo.com"
            | "www.vimeo.com"
    )
}

async fn fetch_blocking(
    fetcher: Arc<dyn UrlFetcher>,
    url: Url,
    opts: FetchRequestOptions,
) -> CoreResult<FetchedResponse> {
    tokio::task::spawn_blocking(move || fetcher.fetch(&url, &opts))
        .await
        .map_err(|err| CoreError::Io(std::io::Error::other(format!("fetch task failed: {err}"))))?
}

async fn extract_github_repo(
    owner: &str,
    repo: &str,
    domain: &str,
    fetcher: Arc<dyn UrlFetcher>,
    base_opts: &FetchRequestOptions,
    token: Option<String>,
) -> Result<ExtractedUrl, String> {
    let repo_url = Url::parse(&format!("https://api.github.com/repos/{owner}/{repo}"))
        .map_err(|err| format!("invalid GitHub API URL: {err}"))?;
    let mut api_opts = base_opts.clone();
    api_opts.accept = Some("application/vnd.github+json".to_owned());
    api_opts.bearer_token.clone_from(&token);

    let resp = fetch_blocking(Arc::clone(&fetcher), repo_url, api_opts.clone())
        .await
        .map_err(|err| {
            format!(
                "GitHub API request failed; falling back to OpenGraph: {}",
                scrub_secret(&err.to_string(), token.as_deref())
            )
        })?;

    if matches!(resp.status, 403 | 429) {
        return Err(format!(
            "GitHub API returned HTTP {} (rate limited or forbidden); falling back to OpenGraph",
            resp.status
        ));
    }
    if !(200..300).contains(&resp.status) {
        return Err(format!(
            "GitHub API returned HTTP {}; falling back to OpenGraph",
            resp.status
        ));
    }

    let repo_json: Value = serde_json::from_slice(&resp.body)
        .map_err(|err| format!("GitHub API JSON parse failed; falling back to OpenGraph: {err}"))?;

    let (title, description, stars, language, license, tags) =
        parse_github_repo_json(&repo_json, owner, repo);

    let (readme_md, warnings) =
        fetch_github_readme(owner, repo, fetcher, api_opts, token.as_deref()).await;

    let body_markdown = if readme_md.is_empty() {
        description.clone()
    } else if description.is_empty() {
        readme_md
    } else {
        format!("{description}\n\n{readme_md}")
    };

    Ok(ExtractedUrl {
        title,
        summary: truncate_chars(&description, MAX_SUMMARY_CHARS),
        body_markdown: truncate_utf8_bytes(&body_markdown, MAX_BODY_MARKDOWN_BYTES),
        domain: domain.to_owned(),
        tags,
        metadata: json!({
            "source": "github_api",
            "owner": owner,
            "repo": repo,
            "stars": stars,
            "language": language,
            "license": license,
        }),
        warnings,
    })
}

fn parse_github_repo_json(
    repo_json: &Value,
    owner: &str,
    repo: &str,
) -> (
    String,
    String,
    u64,
    Option<String>,
    Option<String>,
    Vec<String>,
) {
    let full_name = repo_json
        .get("full_name")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map_or_else(|| format!("{owner}/{repo}"), str::to_owned);
    let description = repo_json
        .get("description")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or_default()
        .to_owned();
    let stars = repo_json
        .get("stargazers_count")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let language = repo_json
        .get("language")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let license = repo_json
        .get("license")
        .and_then(|l| l.get("spdx_id"))
        .and_then(Value::as_str)
        .map(str::to_owned);

    let mut tag_set = BTreeSet::new();
    push_norm_tag(&mut tag_set, "github");
    if let Some(lang) = language.as_deref() {
        push_norm_tag(&mut tag_set, lang);
    }
    if let Some(topics) = repo_json.get("topics").and_then(Value::as_array) {
        for topic in topics {
            if let Some(t) = topic.as_str() {
                push_norm_tag(&mut tag_set, t);
            }
        }
    }
    (
        full_name,
        description,
        stars,
        language,
        license,
        tag_set.into_iter().collect(),
    )
}

async fn fetch_github_readme(
    owner: &str,
    repo: &str,
    fetcher: Arc<dyn UrlFetcher>,
    api_opts: FetchRequestOptions,
    token: Option<&str>,
) -> (String, Vec<String>) {
    let mut warnings = Vec::new();
    let mut readme_md = String::new();
    if let Ok(readme_url) = Url::parse(&format!(
        "https://api.github.com/repos/{owner}/{repo}/readme"
    )) {
        match fetch_blocking(fetcher, readme_url, api_opts).await {
            Ok(readme_resp) if (200..300).contains(&readme_resp.status) => {
                if let Some(decoded) = decode_github_readme(&readme_resp.body) {
                    readme_md = truncate_utf8_bytes(&decoded, MAX_README_BYTES);
                }
            }
            Ok(readme_resp) if readme_resp.status != 404 => {
                warnings.push(format!(
                    "GitHub README fetch returned HTTP {}",
                    readme_resp.status
                ));
            }
            Err(err) => {
                warnings.push(format!(
                    "GitHub README fetch skipped: {}",
                    scrub_secret(&err.to_string(), token)
                ));
            }
            _ => {}
        }
    }
    (readme_md, warnings)
}

fn decode_github_readme(json_bytes: &[u8]) -> Option<String> {
    let val: Value = serde_json::from_slice(json_bytes).ok()?;
    let encoding = val.get("encoding").and_then(Value::as_str)?;
    if !encoding.eq_ignore_ascii_case("base64") {
        return None;
    }
    let content = val.get("content").and_then(Value::as_str)?;
    let compact: String = content.chars().filter(|c| !c.is_whitespace()).collect();
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(compact.as_bytes())
        .ok()?;
    Some(String::from_utf8_lossy(&bytes).trim().to_owned())
}

async fn extract_video_url(
    url: &Url,
    domain: &str,
    fetcher: Arc<dyn UrlFetcher>,
    base_opts: &FetchRequestOptions,
    config: &CasierConfig,
) -> CoreResult<ExtractedUrl> {
    let mut warnings = Vec::new();
    let ytdlp_bin = &config.inbox.ytdlp_bin;
    let ytdlp_timeout = Duration::from_secs(config.inbox.ytdlp_timeout_secs.max(1));
    let args = [
        "--no-playlist",
        "--skip-download",
        "--dump-single-json",
        "--no-exec",
        "--no-warnings",
        url.as_str(),
    ];

    match run_bounded_command(
        ytdlp_bin,
        args,
        ytdlp_timeout,
        YTDLP_MAX_STDOUT_BYTES,
        DEFAULT_MAX_STDERR_BYTES,
    )
    .await
    {
        Ok(output) => match parse_ytdlp_json(&output.stdout, domain) {
            Ok(mut extracted) => {
                extracted.warnings.splice(0..0, warnings);
                return Ok(extracted);
            }
            Err(err) => warnings.push(format!("yt-dlp JSON parse failed: {err}")),
        },
        Err(SubprocessError::NotFound { program }) => {
            warnings.push(format!(
                "yt-dlp binary '{program}' not found; falling back to oEmbed/OpenGraph"
            ));
        }
        Err(err) => {
            warnings.push(format!(
                "yt-dlp failed ({err}); falling back to oEmbed/OpenGraph"
            ));
        }
    }

    if is_youtube_host(url)
        && let Ok(oembed_url) = build_youtube_oembed_url(url)
    {
        let mut oembed_opts = base_opts.clone();
        oembed_opts.accept = Some("application/json".to_owned());
        match fetch_blocking(Arc::clone(&fetcher), oembed_url, oembed_opts).await {
            Ok(resp) if (200..300).contains(&resp.status) => {
                if let Some(mut extracted) = parse_youtube_oembed(&resp.body, domain) {
                    extracted.warnings.splice(0..0, warnings);
                    return Ok(extracted);
                }
                warnings.push("YouTube oEmbed response could not be parsed".to_owned());
            }
            Ok(resp) => warnings.push(format!(
                "YouTube oEmbed returned HTTP {}; falling back to OpenGraph",
                resp.status
            )),
            Err(err) => warnings.push(format!(
                "YouTube oEmbed failed ({err}); falling back to OpenGraph"
            )),
        }
    }

    let mut fallback = extract_html_article(url, domain, fetcher, base_opts).await?;
    fallback.warnings.splice(0..0, warnings);
    Ok(fallback)
}

fn parse_ytdlp_json(stdout: &[u8], domain: &str) -> CoreResult<ExtractedUrl> {
    let val: Value = serde_json::from_slice(stdout)?;
    let title = val
        .get("title")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(domain)
        .to_owned();
    let description = val
        .get("description")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or_default()
        .to_owned();
    let uploader = val
        .get("uploader")
        .or_else(|| val.get("channel"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let duration_secs = val.get("duration").and_then(Value::as_f64);

    let mut tag_set = BTreeSet::new();
    push_norm_tag(&mut tag_set, "video");
    if domain.contains("youtube") || domain == "youtu.be" {
        push_norm_tag(&mut tag_set, "youtube");
    }
    if let Some(tags) = val.get("tags").and_then(Value::as_array) {
        for tag in tags.iter().take(12) {
            if let Some(s) = tag.as_str() {
                push_norm_tag(&mut tag_set, s);
            }
        }
    }

    Ok(ExtractedUrl {
        title,
        summary: truncate_chars(&description, MAX_SUMMARY_CHARS),
        body_markdown: truncate_utf8_bytes(&description, MAX_BODY_MARKDOWN_BYTES),
        domain: domain.to_owned(),
        tags: tag_set.into_iter().collect(),
        metadata: json!({
            "source": "yt_dlp",
            "uploader": uploader,
            "duration_secs": duration_secs,
        }),
        warnings: Vec::new(),
    })
}

fn is_youtube_host(url: &Url) -> bool {
    url.host_str().is_some_and(|h| {
        let lower = h.to_ascii_lowercase();
        lower == "youtu.be" || lower == "youtube.com" || lower.ends_with(".youtube.com")
    })
}

fn build_youtube_oembed_url(video_url: &Url) -> CoreResult<Url> {
    let mut oembed = Url::parse("https://www.youtube.com/oembed")
        .map_err(|err| CoreError::InvalidInput(err.to_string()))?;
    oembed
        .query_pairs_mut()
        .append_pair("format", "json")
        .append_pair("url", video_url.as_str());
    Ok(oembed)
}

fn parse_youtube_oembed(bytes: &[u8], domain: &str) -> Option<ExtractedUrl> {
    let val: Value = serde_json::from_slice(bytes).ok()?;
    let title = val
        .get("title")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())?
        .to_owned();
    let author = val
        .get("author_name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let summary = author
        .as_deref()
        .map_or_else(|| title.clone(), |a| format!("{title} — {a}"));
    let mut tag_set = BTreeSet::new();
    push_norm_tag(&mut tag_set, "video");
    push_norm_tag(&mut tag_set, "youtube");
    Some(ExtractedUrl {
        title,
        summary: truncate_chars(&summary, MAX_SUMMARY_CHARS),
        body_markdown: summary,
        domain: domain.to_owned(),
        tags: tag_set.into_iter().collect(),
        metadata: json!({
            "source": "youtube_oembed",
            "author": author,
            "provider": val.get("provider_name").and_then(Value::as_str),
        }),
        warnings: Vec::new(),
    })
}

async fn extract_html_article(
    url: &Url,
    domain: &str,
    fetcher: Arc<dyn UrlFetcher>,
    base_opts: &FetchRequestOptions,
) -> CoreResult<ExtractedUrl> {
    let mut opts = base_opts.clone();
    opts.accept = Some("text/html,application/xhtml+xml,text/plain;q=0.8".to_owned());
    let resp = fetch_blocking(fetcher, url.clone(), opts).await?;
    let mut warnings = Vec::new();
    if !(200..300).contains(&resp.status) {
        warnings.push(format!("URL returned HTTP {}", resp.status));
        return Ok(ExtractedUrl {
            title: url.as_str().to_owned(),
            summary: String::new(),
            body_markdown: String::new(),
            domain: domain.to_owned(),
            tags: Vec::new(),
            metadata: json!({ "source": "http_error", "status": resp.status }),
            warnings,
        });
    }

    let final_domain = normalized_domain(&resp.final_url);
    let html = String::from_utf8_lossy(&resp.body);
    let is_plain_text = resp
        .content_type
        .as_deref()
        .is_some_and(|ct| ct.to_ascii_lowercase().starts_with("text/plain"));

    if is_plain_text {
        let trimmed = html.trim();
        let title = trimmed
            .lines()
            .find(|l| !l.trim().is_empty())
            .map_or_else(|| final_domain.clone(), |l| truncate_chars(l.trim(), 120));
        return Ok(ExtractedUrl {
            title,
            summary: truncate_chars(trimmed, MAX_SUMMARY_CHARS),
            body_markdown: truncate_utf8_bytes(trimmed, MAX_BODY_MARKDOWN_BYTES),
            domain: final_domain,
            tags: Vec::new(),
            metadata: json!({ "source": "plain_text" }),
            warnings,
        });
    }

    let mut extracted = extract_from_html_string(&html, resp.final_url.as_str(), &final_domain);
    extracted.warnings.splice(0..0, warnings);
    Ok(extracted)
}

/// Parses HTML using `dom_smoothie` Readability with `OpenGraph`/`<title>` fallback,
/// converting extracted article HTML into compact Markdown (never panics on malformed HTML).
#[must_use]
pub fn extract_from_html_string(html: &str, base_url: &str, domain: &str) -> ExtractedUrl {
    let og = extract_opengraph_meta(html);
    let mut warnings = Vec::new();
    let cfg = ReadabilityConfig {
        max_elements_to_parse: MAX_READABILITY_ELEMENTS,
        ..Default::default()
    };

    let parsed = Readability::new(html, Some(base_url), Some(cfg)).and_then(|mut r| r.parse());
    match parsed {
        Ok(article) => {
            let md = html_to_markdown(&article.content);
            let title = pick_first_non_empty(&[
                Some(article.title.as_str()),
                og.title.as_deref(),
                Some(domain),
            ]);
            let summary_src = pick_first_non_empty(&[
                article.excerpt.as_deref(),
                og.description.as_deref(),
                Some(article.text_content.as_ref()),
            ]);
            let body_markdown = if md.trim().is_empty() {
                article.text_content.trim().to_owned()
            } else {
                md
            };

            ExtractedUrl {
                title,
                summary: truncate_chars(&summary_src, MAX_SUMMARY_CHARS),
                body_markdown: truncate_utf8_bytes(&body_markdown, MAX_BODY_MARKDOWN_BYTES),
                domain: domain.to_owned(),
                tags: Vec::new(),
                metadata: json!({
                    "source": "dom_smoothie",
                    "byline": article.byline,
                    "site_name": article.site_name.or(og.site_name),
                    "lang": article.lang,
                }),
                warnings,
            }
        }
        Err(err) => {
            warnings.push(format!(
                "Readability parse failed ({err}); falling back to OpenGraph"
            ));
            let title = pick_first_non_empty(&[og.title.as_deref(), Some(domain)]);
            let summary = og.description.unwrap_or_default();
            ExtractedUrl {
                title,
                summary: truncate_chars(&summary, MAX_SUMMARY_CHARS),
                body_markdown: truncate_utf8_bytes(&summary, MAX_BODY_MARKDOWN_BYTES),
                domain: domain.to_owned(),
                tags: Vec::new(),
                metadata: json!({
                    "source": "opengraph_fallback",
                    "site_name": og.site_name,
                }),
                warnings,
            }
        }
    }
}

#[derive(Debug, Default)]
struct OpenGraphMeta {
    title: Option<String>,
    description: Option<String>,
    site_name: Option<String>,
}

fn extract_opengraph_meta(html: &str) -> OpenGraphMeta {
    let mut og = OpenGraphMeta::default();
    let lower = html.to_ascii_lowercase();

    let mut pos = 0_usize;
    while pos < lower.len() {
        let Some(rel) = lower[pos..].find("<meta") else {
            break;
        };
        let start = pos + rel;
        let Some(gt_rel) = lower[start..].find('>') else {
            break;
        };
        let tag_end = start + gt_rel + 1;
        pos = tag_end;
        if !html.is_char_boundary(start) || !html.is_char_boundary(tag_end) {
            continue;
        }
        let tag = &html[start..tag_end];
        let key = extract_attr(tag, "property")
            .or_else(|| extract_attr(tag, "name"))
            .map(|k| k.to_ascii_lowercase());
        let Some(val) = extract_attr(tag, "content").map(|v| decode_html_entities(&v)) else {
            continue;
        };
        let clean = val.trim();
        if clean.is_empty() {
            continue;
        }
        match key.as_deref() {
            Some("og:title" | "twitter:title") if og.title.is_none() => {
                og.title = Some(clean.to_owned());
            }
            Some("og:description" | "twitter:description" | "description")
                if og.description.is_none() =>
            {
                og.description = Some(clean.to_owned());
            }
            Some("og:site_name") if og.site_name.is_none() => {
                og.site_name = Some(clean.to_owned());
            }
            _ => {}
        }
    }

    if og.title.is_none()
        && let Some(t_start_rel) = lower.find("<title")
        && let Some(open_end_rel) = lower[t_start_rel..].find('>')
        && let Some(close_rel) = lower[t_start_rel + open_end_rel + 1..].find("</title")
    {
        let content_start = t_start_rel + open_end_rel + 1;
        let content_end = content_start + close_rel;
        if html.is_char_boundary(content_start) && html.is_char_boundary(content_end) {
            let decoded = decode_html_entities(&html[content_start..content_end]);
            let clean = decoded.trim();
            if !clean.is_empty() {
                og.title = Some(clean.to_owned());
            }
        }
    }

    og
}

#[derive(Default)]
struct MarkdownState {
    out: String,
    in_pre: bool,
    in_code: bool,
    list_stack: Vec<Option<usize>>,
    link_href_stack: Vec<String>,
}

/// Compact pure-Rust HTML -> Markdown converter (no `htmd` / secondary parser stack).
///
/// Supports `h1..h6`, `p`, `br`, `a`, `ul`/`ol`/`li`, `pre`/`code`, `blockquote`,
/// `strong`/`b`, `em`/`i`, and basic HTML entity decoding.
#[must_use]
pub fn html_to_markdown(html: &str) -> String {
    let mut state = MarkdownState {
        out: String::with_capacity(html.len() / 2 + 16),
        ..Default::default()
    };
    let mut chars = html.char_indices().peekable();

    while let Some((idx, ch)) = chars.next() {
        if ch == '<' {
            let Some(end_rel) = html[idx..].find('>') else {
                break;
            };
            let tag_end = idx + end_rel;
            let raw_tag = html[idx + 1..tag_end].trim();
            while chars.peek().is_some_and(|&(next_i, _)| next_i <= tag_end) {
                chars.next();
            }
            if let Some(skip_to) = handle_html_tag(raw_tag, html, tag_end, &mut state) {
                while chars.peek().is_some_and(|&(next_i, _)| next_i <= skip_to) {
                    chars.next();
                }
            }
            continue;
        }

        if ch == '&'
            && let Some(end) = decode_inline_entity(html, idx, &mut state.out)
        {
            while chars.peek().is_some_and(|&(next_i, _)| next_i < end) {
                chars.next();
            }
            continue;
        }

        push_markdown_char(&mut state, ch);
    }

    collapse_blank_lines(&state.out)
}

fn handle_html_tag(
    raw_tag: &str,
    html: &str,
    tag_end: usize,
    state: &mut MarkdownState,
) -> Option<usize> {
    let is_close = raw_tag.starts_with('/');
    let body = raw_tag
        .strip_prefix('/')
        .unwrap_or(raw_tag)
        .trim_end_matches('/')
        .trim();
    let name = body
        .split(|c: char| c.is_whitespace() || c == '/')
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();

    if matches!(name.as_str(), "script" | "style") && !is_close {
        let close_pat = format!("</{name}");
        let rest_lower = html[tag_end + 1..].to_ascii_lowercase();
        if let Some(c_rel) = rest_lower.find(&close_pat)
            && let Some(gt_rel) = rest_lower[c_rel..].find('>')
        {
            return Some(tag_end + 1 + c_rel + gt_rel);
        }
        return None;
    }

    apply_markdown_tag(&name, is_close, raw_tag, state);
    None
}

fn apply_markdown_tag(name: &str, is_close: bool, raw_tag: &str, state: &mut MarkdownState) {
    match (name, is_close) {
        ("h1" | "h2" | "h3" | "h4" | "h5" | "h6", false) => {
            ensure_blank_line(&mut state.out);
            let level = name[1..].parse::<usize>().unwrap_or(1);
            for _ in 0..level {
                state.out.push('#');
            }
            state.out.push(' ');
        }
        (
            "h1" | "h2" | "h3" | "h4" | "h5" | "h6" | "p" | "div" | "section" | "article"
            | "blockquote",
            true,
        )
        | ("p", false) => ensure_blank_line(&mut state.out),
        ("blockquote", false) => {
            ensure_blank_line(&mut state.out);
            state.out.push_str("> ");
        }
        ("br", false) => state.out.push('\n'),
        ("strong" | "b", _) => state.out.push_str("**"),
        ("em" | "i", _) => state.out.push('*'),
        ("ul", false) => {
            ensure_newline(&mut state.out);
            state.list_stack.push(None);
        }
        ("ol", false) => {
            ensure_newline(&mut state.out);
            state.list_stack.push(Some(1));
        }
        ("ul" | "ol", true) => {
            state.list_stack.pop();
            ensure_blank_line(&mut state.out);
        }
        ("li", false) => {
            ensure_newline(&mut state.out);
            if let Some(Some(n)) = state.list_stack.last_mut() {
                let _ = write!(state.out, "{n}. ");
                *n += 1;
            } else {
                state.out.push_str("- ");
            }
        }
        ("li", true) => ensure_newline(&mut state.out),
        ("pre", false) => {
            ensure_blank_line(&mut state.out);
            state.out.push_str("```\n");
            state.in_pre = true;
        }
        ("pre", true) => {
            ensure_newline(&mut state.out);
            state.out.push_str("```\n\n");
            state.in_pre = false;
        }
        ("code", false) if !state.in_pre => {
            state.out.push('`');
            state.in_code = true;
        }
        ("code", true) if !state.in_pre && state.in_code => {
            state.out.push('`');
            state.in_code = false;
        }
        ("a", false) => {
            if let Some(href) = extract_attr(raw_tag, "href")
                .map(|h| decode_html_entities(&h))
                .filter(|h| !h.is_empty())
            {
                state.out.push('[');
                state.link_href_stack.push(href);
            }
        }
        ("a", true) => {
            if let Some(href) = state.link_href_stack.pop() {
                state.out.push_str("](");
                state.out.push_str(&href);
                state.out.push(')');
            }
        }
        _ => {}
    }
}

fn decode_inline_entity(html: &str, idx: usize, out: &mut String) -> Option<usize> {
    let mut end = idx + 1;
    let limit = (idx + 12).min(html.len());
    while end < limit && html.is_char_boundary(end) {
        if html.as_bytes()[end] == b';' {
            end += 1;
            break;
        }
        end += 1;
    }
    if end <= html.len() && html.is_char_boundary(end) && html[idx..end].ends_with(';') {
        out.push_str(&decode_html_entities(&html[idx..end]));
        Some(end)
    } else {
        None
    }
}

fn push_markdown_char(state: &mut MarkdownState, ch: char) {
    if state.in_pre {
        state.out.push(ch);
    } else if ch.is_whitespace() {
        if !state.out.ends_with([' ', '\n']) && !state.out.is_empty() {
            state.out.push(' ');
        }
    } else {
        state.out.push(ch);
    }
}

fn ensure_newline(out: &mut String) {
    if !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }
}

fn ensure_blank_line(out: &mut String) {
    while out.ends_with(' ') {
        out.pop();
    }
    if out.is_empty() {
        return;
    }
    if out.ends_with("\n\n") {
        return;
    }
    if out.ends_with('\n') {
        out.push('\n');
    } else {
        out.push_str("\n\n");
    }
}

fn collapse_blank_lines(input: &str) -> String {
    let mut lines = Vec::new();
    let mut prev_blank = false;
    for line in input.lines() {
        let trimmed = line.trim_end();
        let is_blank = trimmed.is_empty();
        if is_blank && prev_blank {
            continue;
        }
        lines.push(trimmed);
        prev_blank = is_blank;
    }
    lines.join("\n").trim().to_owned()
}

fn extract_attr(tag: &str, attr_name: &str) -> Option<String> {
    let lower = tag.to_ascii_lowercase();
    let target = attr_name.to_ascii_lowercase();
    let mut search = 0_usize;

    while let Some(rel) = lower[search..].find(&target) {
        let pos = search + rel;
        search = pos + target.len();
        if pos > 0 {
            let prev = lower.as_bytes()[pos - 1];
            if prev.is_ascii_alphanumeric() || prev == b'-' || prev == b'_' {
                continue;
            }
        }
        if !tag.is_char_boundary(search) {
            continue;
        }
        let after = tag[search..].trim_start();
        let Some(val_part) = after.strip_prefix('=') else {
            continue;
        };
        let val_trimmed = val_part.trim_start();
        if let Some(rest) = val_trimmed.strip_prefix('"') {
            return rest.split('"').next().map(str::to_owned);
        }
        if let Some(rest) = val_trimmed.strip_prefix('\'') {
            return rest.split('\'').next().map(str::to_owned);
        }
        let end = val_trimmed
            .find(|c: char| c.is_whitespace() || c == '>' || c == '/')
            .unwrap_or(val_trimmed.len());
        return Some(val_trimmed[..end].to_owned());
    }
    None
}

fn decode_html_entities(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after = &rest[amp + 1..];
        if let Some(semi) = after.find(';').filter(|&i| i <= 10) {
            let entity = &after[..semi];
            if let Some(decoded) = decode_single_entity(entity) {
                out.push_str(&decoded);
                rest = &after[semi + 1..];
                continue;
            }
        }
        out.push('&');
        rest = after;
    }
    out.push_str(rest);
    out
}

fn decode_single_entity(entity: &str) -> Option<String> {
    match entity {
        "amp" => Some("&".to_owned()),
        "lt" => Some("<".to_owned()),
        "gt" => Some(">".to_owned()),
        "quot" => Some("\"".to_owned()),
        "apos" | "#39" => Some("'".to_owned()),
        "nbsp" => Some(" ".to_owned()),
        "mdash" => Some("—".to_owned()),
        "ndash" => Some("–".to_owned()),
        "hellip" => Some("…".to_owned()),
        _ => {
            if let Some(hex) = entity
                .strip_prefix("#x")
                .or_else(|| entity.strip_prefix("#X"))
            {
                let code = u32::from_str_radix(hex, 16).ok()?;
                char::from_u32(code).map(|c| c.to_string())
            } else if let Some(dec) = entity.strip_prefix('#') {
                let code = dec.parse::<u32>().ok()?;
                char::from_u32(code).map(|c| c.to_string())
            } else {
                None
            }
        }
    }
}

fn normalized_domain(url: &Url) -> String {
    let host = url.host_str().unwrap_or_default().to_ascii_lowercase();
    host.strip_prefix("www.").unwrap_or(&host).to_owned()
}

fn push_norm_tag(set: &mut BTreeSet<String>, raw: &str) {
    if let Ok(slug) = normalize_slug(raw) {
        set.insert(slug);
    }
}

fn pick_first_non_empty(candidates: &[Option<&str>]) -> String {
    for c in candidates {
        if let Some(s) = c.map(str::trim).filter(|s| !s.is_empty()) {
            return s.to_owned();
        }
    }
    String::new()
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut chars = s.chars();
    let out: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        out.trim_end().to_owned()
    } else {
        out
    }
}

fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_owned();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s[..end].trim_end().to_owned()
}
