//! Chat-Inbox capture core: SSRF-hardened URL fetchers, GitHub/YouTube/`dom_smoothie`
//! extractors, unidirectional YAML `.md` mirror, deterministic PT-BR/EN event parser
//! with strict RFC 5545 `.ics` export, `zbus` 5 desktop notifications, semantic
//! `item_relations`, and capture orchestrator.

pub mod events;
pub mod extractors;
pub mod mirror;
pub mod net;
pub mod notifier;
pub mod relations;
pub mod service;

pub use events::{
    ParsedEvent, detect_and_parse_event, escape_ics_text, fold_ics_line, local_timezone_name,
    render_ics, write_ics_atomic,
};
pub use extractors::{
    ExtractedUrl, extract_from_html_string, extract_url, html_to_markdown, is_video_url,
    parse_github_repo,
};
pub use mirror::{
    NotesMirrorWatcher, ParsedMirrorNote, mirror_filename_for_item, parse_markdown_mirror,
    render_markdown_mirror, sync_markdown_mirror_to_db, write_markdown_mirror_atomic,
    yaml_escape_scalar,
};
pub use net::{
    DEFAULT_FETCH_TIMEOUT, DEFAULT_MAX_REDIRECTS, DEFAULT_MAX_RESPONSE_BYTES, DEFAULT_USER_AGENT,
    FetchRequestOptions, FetchedResponse, MockResponse, MockUrlFetcher, RecordedFetch,
    SafeUreqFetcher, UrlFetcher, clean_url, is_forbidden_ip, resolve_and_validate_host,
};
pub use notifier::{MockNotifier, Notifier, NotifyFuture, NotifyOutcome, ZbusNotifier};
pub use relations::compute_and_persist_relations;
pub use service::{capture_inbox_item, persist_inbox_item, resolve_inbox_url};
