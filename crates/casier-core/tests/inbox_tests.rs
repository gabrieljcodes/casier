use std::net::IpAddr;
use std::sync::Arc;
use std::time::Duration;

use base64::Engine as _;
use casier_core::Database;
use casier_core::ai::{E5_DIMS, MockTextEmbedder};
use casier_core::db::repos::{events, files, items, relations};
use casier_core::fs::guard::SelfWriteGuard;
use casier_core::inbox::{
    FetchRequestOptions, MockNotifier, MockResponse, MockUrlFetcher, Notifier, NotifyOutcome,
    UrlFetcher, capture_inbox_item, clean_url, detect_and_parse_event, escape_ics_text,
    extract_from_html_string, extract_url, fold_ics_line, html_to_markdown, is_forbidden_ip,
    parse_github_repo, render_ics, render_markdown_mirror, resolve_and_validate_host,
    write_ics_atomic, write_markdown_mirror_atomic, yaml_escape_scalar,
};
use casier_core::search::VectorArena;
use casier_protocol::api::InboxRequest;
use casier_protocol::config::CasierConfig;
use casier_protocol::domain::{EventEntry, Item, ItemKind, ItemStatus, RelationKind};
use chrono::{DateTime, TimeZone, Timelike, Utc};
use serde_json::json;
use tempfile::tempdir;
use url::Url;
use uuid::Uuid;

fn test_config(tmp: &std::path::Path) -> CasierConfig {
    let mut cfg = CasierConfig::default();
    cfg.paths.library_dir = tmp.join("Biblioteca");
    cfg.paths.notes_mirror_dir = cfg.paths.library_dir.join("Notas & Links");
    cfg.paths.events_ics_dir = cfg.paths.library_dir.join("Compromissos");
    cfg.paths.quarantine_dir = tmp.join("quarantine");
    cfg.paths.db_path = tmp.join("casier.db");
    cfg.paths.cache_dir = tmp.join("cache");
    cfg.paths.models_dir = tmp.join("models");
    "casier-definitely-missing-yt-dlp-bin".clone_into(&mut cfg.inbox.ytdlp_bin);
    cfg.inbox.relation_min_score = 0.25;
    cfg.inbox.relation_max_count = 5;
    cfg
}

fn fixed_now() -> DateTime<Utc> {
    // Wednesday 2026-12-16 12:00:00 UTC (09:00 America/Sao_Paulo)
    Utc.with_ymd_and_hms(2026, 12, 16, 12, 0, 0).unwrap()
}

#[test]
fn clean_url_enforces_http_and_strips_tracking_and_userinfo() {
    let cleaned = clean_url(
        "https://alice:secret@example.com/post?utm_source=x&utm_medium=email&fbclid=1&gclid=2&mc_cid=3&mc_eid=4&igshid=5&ref_src=tw&si=abc&id=42&page=2#sec",
    )
    .expect("valid https url");
    assert_eq!(cleaned.username(), "");
    assert!(cleaned.password().is_none());
    assert_eq!(
        cleaned.as_str(),
        "https://example.com/post?id=42&page=2#sec"
    );

    for bad in [
        "file:///etc/passwd",
        "ftp://example.com/file",
        "javascript:alert(1)",
        "gopher://127.0.0.1:70/_",
        "",
    ] {
        assert!(clean_url(bad).is_err(), "expected rejection for '{bad}'");
    }
}

#[test]
fn ssrf_blocks_private_loopback_cgnat_link_local_and_ipv4_mapped_ipv6() {
    let forbidden = [
        "127.0.0.1",
        "127.255.255.254",
        "0.0.0.0",
        "0.1.2.3",
        "10.0.0.1",
        "172.16.0.1",
        "172.31.255.255",
        "192.168.1.10",
        "169.254.169.254",
        "100.64.0.1",
        "100.100.100.200",
        "100.127.255.254",
        "192.0.2.1",
        "198.18.0.1",
        "224.0.0.1",
        "240.0.0.1",
        "255.255.255.255",
        "::1",
        "::",
        "fe80::1",
        "fc00::1",
        "fd12:3456:789a::1",
        "2001:db8::1",
        "64:ff9b::127.0.0.1",
        "::ffff:127.0.0.1",
        "::ffff:10.0.0.1",
        "::ffff:100.64.0.1",
        "::ffff:169.254.169.254",
        "::ffff:192.168.0.1",
    ];
    for raw in forbidden {
        let ip: IpAddr = raw.parse().expect("valid IP");
        assert!(is_forbidden_ip(ip), "IP {raw} must be forbidden");
    }

    let allowed = [
        "93.184.216.34",
        "1.1.1.1",
        "8.8.8.8",
        "140.82.121.4",
        "100.63.255.254",
        "100.128.0.1",
        "2606:2800:220:1:248:1893:25c8:1946",
    ];
    for raw in allowed {
        let ip: IpAddr = raw.parse().expect("valid IP");
        assert!(!is_forbidden_ip(ip), "IP {raw} should be allowed");
    }

    let loopback_url = Url::parse("http://localhost/secret").unwrap();
    assert!(resolve_and_validate_host(&loopback_url).is_err());

    let mapped_url = Url::parse("http://[::ffff:127.0.0.1]/admin").unwrap();
    assert!(resolve_and_validate_host(&mapped_url).is_err());

    let cgnat_url = Url::parse("http://100.64.0.1/internal").unwrap();
    assert!(resolve_and_validate_host(&cgnat_url).is_err());
}

#[test]
fn mock_fetcher_blocks_redirects_to_ssrf_caps_bytes_and_protects_bearer_token() {
    let fetcher = MockUrlFetcher::new();
    let secret = "ghp_SUPER_SECRET_TEST_TOKEN_12345";

    fetcher.insert(
        "https://public.example/hop-loopback",
        MockResponse::redirect("http://127.0.0.1:8080/internal"),
    );
    fetcher.insert(
        "https://public.example/hop-cgnat",
        MockResponse::redirect("http://100.64.0.10/meta"),
    );
    fetcher.insert(
        "https://public.example/hop-file",
        MockResponse::redirect("file:///etc/passwd"),
    );
    fetcher.insert(
        "https://public.example/hop-cross-origin",
        MockResponse::redirect("https://cdn.other.example/final"),
    );
    fetcher.insert(
        "https://cdn.other.example/final",
        MockResponse::status(200, "ok"),
    );
    fetcher.insert(
        "https://public.example/huge",
        MockResponse::status(200, "x".repeat(2048)),
    );
    fetcher.insert(
        "https://public.example/err-leak",
        MockResponse::Error(format!("upstream failed with token {secret}")),
    );

    let opts = FetchRequestOptions {
        accept: None,
        bearer_token: Some(secret.to_owned()),
        timeout: Duration::from_secs(5),
        max_bytes: 1024,
        max_redirects: 3,
    };
    let dbg = format!("{opts:?}");
    assert!(!dbg.contains(secret), "Debug must redact bearer token");
    assert!(dbg.contains("[REDACTED]"));

    for bad in [
        "https://public.example/hop-loopback",
        "https://public.example/hop-cgnat",
        "https://public.example/hop-file",
        "https://public.example/huge",
    ] {
        let url = Url::parse(bad).unwrap();
        assert!(
            fetcher.fetch(&url, &opts).is_err(),
            "expected err for {bad}"
        );
    }

    let err = fetcher
        .fetch(
            &Url::parse("https://public.example/err-leak").unwrap(),
            &opts,
        )
        .unwrap_err()
        .to_string();
    assert!(!err.contains(secret), "error must not leak bearer token");
    assert!(err.contains("[REDACTED]"));

    let ok = fetcher
        .fetch(
            &Url::parse("https://public.example/hop-cross-origin").unwrap(),
            &opts,
        )
        .expect("cross-origin redirect allowed");
    assert_eq!(ok.final_url.as_str(), "https://cdn.other.example/final");

    let recorded = fetcher.recorded_requests();
    let cross_hop = recorded
        .iter()
        .find(|r| r.url == "https://cdn.other.example/final")
        .expect("cross-origin hop recorded");
    assert!(
        !cross_hop.had_bearer_auth,
        "bearer token must NOT cross origins on redirect"
    );
}

#[tokio::test]
async fn github_extractor_decodes_readme_and_falls_back_on_403_429() {
    let tmp = tempdir().unwrap();
    let cfg = test_config(tmp.path());
    let fetcher = Arc::new(MockUrlFetcher::new());

    let readme_b64 = base64::engine::general_purpose::STANDARD
        .encode("# casier\n\nLocal-first digital library daemon.\n");
    fetcher.insert(
        "https://api.github.com/repos/gabrieljcodes/casier",
        MockResponse::json(
            json!({
                "full_name": "gabrieljcodes/casier",
                "description": "Zero-bloat local library organizer in Rust",
                "stargazers_count": 420,
                "language": "Rust",
                "topics": ["Local First", "SQLite", "VLM"],
                "license": { "spdx_id": "AGPL-3.0" }
            })
            .to_string(),
        ),
    );
    fetcher.insert(
        "https://api.github.com/repos/gabrieljcodes/casier/readme",
        MockResponse::json(
            json!({
                "encoding": "base64",
                "content": format!("{readme_b64}\n"),
            })
            .to_string(),
        ),
    );

    let url = Url::parse("https://github.com/gabrieljcodes/casier").unwrap();
    assert_eq!(
        parse_github_repo(&url),
        Some(("gabrieljcodes".to_owned(), "casier".to_owned()))
    );
    assert_eq!(
        parse_github_repo(&Url::parse("https://github.com/explore").unwrap()),
        None
    );

    let extracted = extract_url(&url, fetcher.clone(), &cfg).await.unwrap();
    assert_eq!(extracted.title, "gabrieljcodes/casier");
    assert_eq!(extracted.domain, "github.com");
    assert!(extracted.body_markdown.contains("# casier"));
    assert!(extracted.tags.contains(&"rust".to_owned()));
    assert!(extracted.tags.contains(&"local-first".to_owned()));
    assert!(extracted.tags.contains(&"sqlite".to_owned()));
    assert_eq!(extracted.metadata["stars"], 420);

    for code in [403_u16, 429_u16] {
        let fb_fetcher = Arc::new(MockUrlFetcher::new());
        fb_fetcher.insert(
            "https://api.github.com/repos/acme/rate-limited",
            MockResponse::status(code, "rate limited"),
        );
        fb_fetcher.insert(
            "https://github.com/acme/rate-limited",
            MockResponse::html(
                r#"<html><head><meta property="og:title" content="acme/rate-limited OG"><meta property="og:description" content="Fallback description from OG"></head><body><p>Fallback description from OG</p></body></html>"#,
            ),
        );
        let fb_url = Url::parse("https://github.com/acme/rate-limited").unwrap();
        let fb = extract_url(&fb_url, fb_fetcher, &cfg).await.unwrap();
        assert_eq!(fb.title, "acme/rate-limited OG");
        assert!(fb.warnings.iter().any(|w| w.contains(&code.to_string())));
    }
}

#[test]
fn html_to_markdown_and_dom_smoothie_with_malformed_html_fallback() {
    let md = html_to_markdown(
        r#"<h1>Heading &amp; One</h1><p>Read <strong>this</strong> <a href="https://example.com/a?x=1&amp;y=2">link</a> and <code>code()</code>.</p><ul><li>First</li><li>Second</li></ul><pre>fn main() {}</pre><blockquote>Quote</blockquote><script>evil()</script>"#,
    );
    assert!(md.contains("# Heading & One"));
    assert!(md.contains("**this**"));
    assert!(md.contains("[link](https://example.com/a?x=1&y=2)"));
    assert!(md.contains("`code()`"));
    assert!(md.contains("- First\n- Second"));
    assert!(md.contains("```\nfn main() {}\n```"));
    assert!(md.contains("> Quote"));
    assert!(!md.contains("evil()"));

    let article_html = r#"
        <html>
          <head>
            <title>Deep Rust Async Notes</title>
            <meta property="og:description" content="Concise async guide">
          </head>
          <body>
            <nav><a href="/">Home</a> <a href="/about">About</a></nav>
            <article>
              <h1>Deep Rust Async Notes</h1>
              <p>Structured concurrency keeps Tokio tasks clean, bounded, and easy to cancel during daemon shutdown. Every subprocess should have explicit timeouts and strict memory bounds.</p>
              <p>Readability extracts the main body while discarding navigation noise, cookie banners, and inline scripts before converting HTML back into Markdown for offline indexing.</p>
            </article>
            <footer>Copyright 2026</footer>
          </body>
        </html>
    "#;
    let extracted = extract_from_html_string(
        article_html,
        "https://blog.example.com/async-notes",
        "blog.example.com",
    );
    assert_eq!(extracted.title, "Deep Rust Async Notes");
    assert!(extracted.body_markdown.contains("Structured concurrency"));
    assert!(!extracted.body_markdown.contains("Copyright 2026"));

    // Malformed / sparse HTML must never panic and falls back cleanly to OpenGraph.
    let broken_html = r#"<html><head><meta property="og:title" content="Broken Page Title"><meta name="description" content="OG summary survives"></head><body><div><<<unclosed"#;
    let broken = extract_from_html_string(broken_html, "https://broken.example/", "broken.example");
    assert_eq!(broken.title, "Broken Page Title");
    assert!(broken.summary.contains("OG summary survives"));
}

#[tokio::test]
async fn youtube_extractor_degrades_gracefully_from_missing_ytdlp_to_oembed_then_og() {
    let tmp = tempdir().unwrap();
    let cfg = test_config(tmp.path());
    let video_url = Url::parse("https://www.youtube.com/watch?v=dQw4w9WgXcQ").unwrap();

    // Case 1: yt-dlp missing -> oEmbed succeeds.
    let fetcher = Arc::new(MockUrlFetcher::new());
    fetcher.insert(
        "https://www.youtube.com/oembed?format=json&url=https%3A%2F%2Fwww.youtube.com%2Fwatch%3Fv%3DdQw4w9WgXcQ",
        MockResponse::json(
            json!({
                "title": "Rust Conf Keynote",
                "author_name": "Rust Foundation",
                "provider_name": "YouTube"
            })
            .to_string(),
        ),
    );
    let via_oembed = extract_url(&video_url, fetcher, &cfg).await.unwrap();
    assert_eq!(via_oembed.title, "Rust Conf Keynote");
    assert_eq!(via_oembed.metadata["source"], "youtube_oembed");
    assert!(via_oembed.tags.contains(&"youtube".to_owned()));
    assert!(via_oembed.warnings.iter().any(|w| w.contains("yt-dlp")));

    // Case 2: yt-dlp missing AND oEmbed 500 -> OpenGraph fallback.
    let fetcher_og = Arc::new(MockUrlFetcher::new());
    fetcher_og.insert(
        "https://www.youtube.com/oembed?format=json&url=https%3A%2F%2Fwww.youtube.com%2Fwatch%3Fv%3DdQw4w9WgXcQ",
        MockResponse::status(500, "down"),
    );
    fetcher_og.insert(
        video_url.as_str(),
        MockResponse::html(
            r#"<html><head><meta property="og:title" content="Fallback Video OG"><meta property="og:description" content="Video description"></head><body></body></html>"#,
        ),
    );
    let via_og = extract_url(&video_url, fetcher_og, &cfg).await.unwrap();
    assert_eq!(via_og.title, "Fallback Video OG");
    assert!(via_og.warnings.iter().any(|w| w.contains("oEmbed")));
}

#[test]
fn ptbr_and_en_event_parser_handles_dates_times_locations_and_conservatism() {
    let now = fixed_now(); // Wed 2026-12-16 12:00 UTC (09:00 BRT)

    let pt = detect_and_parse_event(
        "Reunião amanhã às 14h30 na Sala Azul",
        now,
        "America/Sao_Paulo",
        false,
    )
    .expect("should parse PT-BR event");
    assert!(!pt.all_day);
    assert_eq!(pt.location.as_deref(), Some("Sala Azul"));
    let pt_dt = DateTime::<Utc>::from_timestamp(pt.dtstart_utc, 0).unwrap();
    assert_eq!(pt_dt.format("%Y-%m-%d").to_string(), "2026-12-17");
    assert_eq!(pt_dt.hour(), 17); // 14:30 BRT (-03:00) == 17:30 UTC
    assert_eq!(pt_dt.minute(), 30);

    let en = detect_and_parse_event(
        "Dentist tomorrow at 2:30 pm at Central Clinic",
        now,
        "UTC",
        false,
    )
    .expect("should parse EN event");
    let en_dt = DateTime::<Utc>::from_timestamp(en.dtstart_utc, 0).unwrap();
    assert_eq!(
        en_dt.format("%Y-%m-%d %H:%M").to_string(),
        "2026-12-17 14:30"
    );
    assert_eq!(en.location.as_deref(), Some("Central Clinic"));

    let xmas_pt = detect_and_parse_event("Almoço 25 de dezembro 12h", now, "UTC", false).unwrap();
    let natal_dt = DateTime::<Utc>::from_timestamp(xmas_pt.dtstart_utc, 0).unwrap();
    assert_eq!(
        natal_dt.format("%Y-%m-%d %H:%M").to_string(),
        "2026-12-25 12:00"
    );

    let xmas_en = detect_and_parse_event("Call Dec 25 9:00am", now, "UTC", false).unwrap();
    let xmas_en_dt = DateTime::<Utc>::from_timestamp(xmas_en.dtstart_utc, 0).unwrap();
    assert_eq!(
        xmas_en_dt.format("%Y-%m-%d %H:%M").to_string(),
        "2026-12-25 09:00"
    );

    let next_fri =
        detect_and_parse_event("Reunião na próxima sexta às 18h", now, "UTC", false).unwrap();
    let fri_dt = DateTime::<Utc>::from_timestamp(next_fri.dtstart_utc, 0).unwrap();
    assert_eq!(
        fri_dt.format("%Y-%m-%d %H:%M").to_string(),
        "2026-12-18 18:00"
    );
    assert!(
        next_fri.location.is_none(),
        "weekday must not be mis-parsed as location"
    );

    let next_mon = detect_and_parse_event("Sync next monday at 9am", now, "UTC", false).unwrap();
    let mon_dt = DateTime::<Utc>::from_timestamp(next_mon.dtstart_utc, 0).unwrap();
    assert_eq!(
        mon_dt.format("%Y-%m-%d %H:%M").to_string(),
        "2026-12-21 09:00"
    );

    // Date without time: ignored on auto-detect, all-day when forced.
    assert!(detect_and_parse_event("Revisar relatório dia 25/12", now, "UTC", false).is_none());
    let forced = detect_and_parse_event("Revisar relatório dia 25/12", now, "UTC", true).unwrap();
    assert!(forced.all_day);

    let slash_year =
        detect_and_parse_event("Consulta 20/03/2027 16:15", now, "UTC", false).unwrap();
    let slash_dt = DateTime::<Utc>::from_timestamp(slash_year.dtstart_utc, 0).unwrap();
    assert_eq!(
        slash_dt.format("%Y-%m-%d %H:%M").to_string(),
        "2027-03-20 16:15"
    );
}

#[test]
fn rfc5545_ics_enforces_crlf_escaping_value_date_and_utf8_safe_folding() {
    let tmp = tempdir().unwrap();
    let now = fixed_now();
    let id = Uuid::now_v7();
    let long_title =
        "Reunião técnica de revisão: arquitetura, segurança; móduloação — café, pão & código 🚀✨";
    let item = Item {
        id,
        kind: ItemKind::Event,
        status: ItemStatus::Archived,
        title: long_title.to_owned(),
        summary: String::new(),
        body_text: "Linha 1; item, extra\\barra\nLinha 2".to_owned(),
        origin_url: None,
        referrer_url: None,
        origin_domain: None,
        category_slug: None,
        ai_confidence: None,
        pinned: false,
        metadata_json: json!({}),
        created_at: now.timestamp(),
        updated_at: now.timestamp(),
        mirror_md_path: None,
        transcript_source: None,
        transcript_lang: None,
    };
    let ev = EventEntry {
        item_id: id,
        dtstart_utc: now.timestamp() + 3600,
        dtend_utc: Some(now.timestamp() + 7200),
        timezone: "America/Sao_Paulo".to_owned(),
        all_day: false,
        location: Some("Auditório, Bloco A; Sala 2".to_owned()),
        rrule: None,
        ics_path: None,
        reminded_at: None,
    };

    let ics = render_ics(&ev, &item, now);
    assert!(ics.ends_with("\r\n"));
    assert!(ics.contains("DTSTAMP:20261216T120000Z\r\n"));
    assert!(ics.contains("Linha 1\\; item\\, extra\\\\barra\\nLinha 2"));

    for line in ics.split("\r\n") {
        assert!(!line.contains('\n'), "bare LF found in ICS");
        assert!(
            line.len() <= 75,
            "ICS line exceeded 75 octets ({} bytes): {line:?}",
            line.len()
        );
    }

    // Verify unfolding recovers exact escaped SUMMARY without splitting UTF-8.
    let unfolded = ics.replace("\r\n ", "");
    assert!(unfolded.contains(&format!("SUMMARY:{}", escape_ics_text(long_title))));
    let sample_folded = fold_ics_line(&format!("SUMMARY:{long_title}"));
    for seg in sample_folded.split("\r\n") {
        assert!(seg.len() <= 75);
    }

    // All-day event emits VALUE=DATE.
    let all_day_ev = EventEntry {
        all_day: true,
        dtend_utc: None,
        ..ev
    };
    let all_day_ics = render_ics(&all_day_ev, &item, now);
    assert!(all_day_ics.contains("DTSTART;VALUE=DATE:20261216\r\n"));
    assert!(all_day_ics.contains("DTEND;VALUE=DATE:20261217\r\n"));

    let guard = SelfWriteGuard::new(Duration::from_secs(10));
    let events_dir = tmp.path().join("events");
    let written = write_ics_atomic(&events_dir, id, &ics, &guard).unwrap();
    assert!(written.exists());
    assert!(guard.should_ignore_path(&written));
    assert_eq!(std::fs::read_to_string(&written).unwrap(), ics);
}

#[test]
fn yaml_escape_and_atomic_mirror_protect_frontmatter_and_guard() {
    for special in [
        "",
        "true",
        "false",
        "null",
        "yes",
        "no",
        "123",
        "3.14",
        "title: with colon",
        "# hash",
        "-dash",
        "@at",
        "*star",
        "!bang",
        "{brace}",
        "[bracket]",
        "&amp",
        "%pct",
        "line1\nline2",
        " padded ",
    ] {
        let escaped = yaml_escape_scalar(special);
        assert!(
            escaped.starts_with('"') && escaped.ends_with('"'),
            "expected YAML double quotes for {special:?}, got {escaped:?}"
        );
    }

    let tmp = tempdir().unwrap();
    let now = fixed_now();
    let item = Item {
        id: Uuid::now_v7(),
        kind: ItemKind::Note,
        status: ItemStatus::Archived,
        title: "Security: Notes #1\ninjected: true".to_owned(),
        summary: "Short summary".to_owned(),
        body_text: "Body text here.".to_owned(),
        origin_url: None,
        referrer_url: None,
        origin_domain: None,
        category_slug: None,
        ai_confidence: None,
        pinned: false,
        metadata_json: json!({}),
        created_at: now.timestamp(),
        updated_at: now.timestamp(),
        mirror_md_path: None,
        transcript_source: None,
        transcript_lang: None,
    };

    let md = render_markdown_mirror(&item, &["rust".to_owned(), "true".to_owned()], &[], None);
    assert!(md.starts_with("---\n"));
    assert!(md.contains("title: \"Security: Notes #1\\ninjected: true\"\n"));
    assert!(md.contains("  - \"true\"\n"));

    let guard = SelfWriteGuard::new(Duration::from_secs(10));
    let mirror_dir = tmp.path().join("mirror");
    let path = write_markdown_mirror_atomic(&mirror_dir, &item, &md, &guard).unwrap();
    assert!(path.exists());
    assert!(guard.should_ignore_path(&path));
    assert_eq!(std::fs::read_to_string(&path).unwrap(), md);
}

#[tokio::test]
async fn capture_inbox_item_end_to_end_relates_notes_writes_mirror_and_never_creates_file_entry() {
    let tmp = tempdir().unwrap();
    let cfg = test_config(tmp.path());
    let mut db = Database::in_memory().unwrap();
    let guard = SelfWriteGuard::new(Duration::from_secs(10));
    let embedder = MockTextEmbedder::new();
    let mut arena = VectorArena::new(E5_DIMS);
    let fetcher = Arc::new(MockUrlFetcher::new());
    let now = fixed_now();

    fetcher.insert(
        "https://blog.example.com/rust-sqlite",
        MockResponse::html(
            r"<html><head><title>Rust SQLite WAL Guide</title></head><body><article><h1>Rust SQLite WAL Guide</h1><p>SQLite WAL mode gives Rust local-first apps concurrent readers, crash safety, and fast FTS5 search indexes without external database servers.</p><p>Keep transactions small and use foreign keys to ensure clean relational integrity across notes and links.</p></article></body></html>",
        ),
    );

    let req1 = InboxRequest {
        kind: ItemKind::Link,
        title: None,
        body_text: String::new(),
        origin_url: Some("https://blog.example.com/rust-sqlite?utm_source=hn".to_owned()),
        tags: vec!["Database".to_owned()],
        category_slug: None,
        event: None,
    };
    let resp1 = capture_inbox_item(
        &mut db,
        &cfg,
        &guard,
        &req1,
        fetcher.clone(),
        Some(&embedder),
        Some(&mut arena),
        now,
    )
    .await
    .unwrap();
    assert_eq!(resp1.item.item.kind, ItemKind::Link);
    assert_eq!(
        resp1.item.item.origin_url.as_deref(),
        Some("https://blog.example.com/rust-sqlite")
    );
    assert_eq!(resp1.related, []);
    let mirror1 = resp1
        .item
        .item
        .mirror_md_path
        .as_deref()
        .expect("mirror_md_path set on items");
    assert!(std::path::Path::new(mirror1).exists());
    assert!(files::get(db.conn(), resp1.item.item.id).unwrap().is_none());

    let req2 = InboxRequest {
        kind: ItemKind::Note,
        title: Some("SQLite WAL checklist for Rust".to_owned()),
        body_text: "Enable SQLite WAL mode, FTS5 search indexes, and foreign keys in Rust local-first apps.".to_owned(),
        origin_url: None,
        tags: vec!["rust".to_owned()],
        category_slug: None,
        event: None,
    };
    let resp2 = capture_inbox_item(
        &mut db,
        &cfg,
        &guard,
        &req2,
        fetcher.clone(),
        Some(&embedder),
        Some(&mut arena),
        now,
    )
    .await
    .unwrap();
    assert_eq!(resp2.item.item.kind, ItemKind::Note);
    assert!(!resp2.related.is_empty(), "expected semantic relation hit");
    assert_eq!(resp2.related[0].item_id, resp1.item.item.id);
    assert_eq!(resp2.related[0].relation, RelationKind::Semantic);
    assert!(
        resp2
            .related
            .iter()
            .all(|r| r.item_id != resp2.item.item.id)
    );

    let db_rels = relations::list_for_item(db.conn(), resp2.item.item.id).unwrap();
    assert_eq!(db_rels.len(), resp2.related.len());
    assert!(files::get(db.conn(), resp2.item.item.id).unwrap().is_none());

    let mirror2 = std::fs::read_to_string(
        resp2
            .item
            .item
            .mirror_md_path
            .as_deref()
            .expect("mirror2 path"),
    )
    .unwrap();
    assert!(mirror2.contains("## Related"));
    assert!(mirror2.contains("Rust SQLite WAL Guide"));
}

#[tokio::test]
async fn capture_inbox_item_auto_detects_ptbr_event_and_writes_ics_without_file_entry() {
    let tmp = tempdir().unwrap();
    let cfg = test_config(tmp.path());
    let mut db = Database::in_memory().unwrap();
    let guard = SelfWriteGuard::new(Duration::from_secs(10));
    let embedder = MockTextEmbedder::new();
    let mut arena = VectorArena::new(E5_DIMS);
    let fetcher = Arc::new(MockUrlFetcher::new());
    let now = fixed_now();

    // Auto-detected PT-BR event note produces .ics + .md with zero file_entries row.
    let ev_req = InboxRequest {
        kind: ItemKind::Note,
        title: None,
        body_text: "Dentista amanhã às 10h30 na Clínica Central".to_owned(),
        origin_url: None,
        tags: vec![],
        category_slug: None,
        event: None,
    };
    let ev_resp = capture_inbox_item(
        &mut db,
        &cfg,
        &guard,
        &ev_req,
        fetcher,
        Some(&embedder),
        Some(&mut arena),
        now,
    )
    .await
    .unwrap();
    assert_eq!(ev_resp.item.item.kind, ItemKind::Event);
    let ics_path = ev_resp.event_exported.expect(".ics exported");
    assert!(ics_path.exists());
    let stored_ev = events::get(db.conn(), ev_resp.item.item.id)
        .unwrap()
        .expect("event persisted");
    assert_eq!(
        stored_ev.ics_path.as_deref(),
        Some(ics_path.to_string_lossy().as_ref())
    );
    assert!(
        files::get(db.conn(), ev_resp.item.item.id)
            .unwrap()
            .is_none()
    );
    assert!(
        items::get(db.conn(), ev_resp.item.item.id)
            .unwrap()
            .is_some()
    );
}

#[tokio::test]
async fn mock_notifier_records_when_available_and_reports_unavailable_when_headless() {
    let notifier = MockNotifier::new();
    let out = notifier.notify("Event", "Standup at 10:00").await.unwrap();
    assert_eq!(out, NotifyOutcome::Sent);
    assert_eq!(
        notifier.recorded(),
        vec![("Event".to_owned(), "Standup at 10:00".to_owned())]
    );

    notifier.set_available(false);
    let out2 = notifier.notify("Event 2", "Later").await.unwrap();
    assert_eq!(out2, NotifyOutcome::Unavailable);
    assert_eq!(notifier.recorded().len(), 1);
}

#[test]
fn obsidian_bidirectional_mirror_roundtrip_and_sync() {
    use casier_core::inbox::{
        NotesMirrorWatcher, parse_markdown_mirror, render_markdown_mirror,
        sync_markdown_mirror_to_db, write_markdown_mirror_atomic,
    };
    use casier_protocol::domain::{Item, ItemKind, ItemStatus, TagSource};
    use notify::Event;
    use notify::event::{CreateKind, EventKind};

    let tmp = tempfile::TempDir::new().expect("tempdir");
    let mirror_dir = tmp.path().join("mirror");
    std::fs::create_dir_all(&mirror_dir).expect("mkdir mirror");

    let mut db = Database::in_memory().expect("db");
    let item_id = uuid::Uuid::now_v7();
    let item = Item {
        id: item_id,
        kind: ItemKind::Note,
        status: ItemStatus::Archived,
        title: "Initial: Title".to_owned(),
        summary: String::new(),
        body_text: "Original body".to_owned(),
        origin_url: None,
        referrer_url: None,
        origin_domain: None,
        category_slug: None,
        ai_confidence: None,
        pinned: false,
        metadata_json: serde_json::json!({}),
        created_at: 1_700_000_000,
        updated_at: 1_700_000_000,
        mirror_md_path: None,
    };
    casier_core::db::repos::items::insert(db.conn(), &item).expect("insert item");
    casier_core::db::repos::tags::attach(db.conn(), item_id, "old-tag", TagSource::User)
        .expect("attach tag");

    let rendered = render_markdown_mirror(&item, &["old-tag".to_owned()], &[], None);
    let parsed = parse_markdown_mirror(&rendered).expect("parse rendered");
    assert_eq!(parsed.id, item_id);
    assert_eq!(parsed.title.as_deref(), Some("Initial: Title"));
    assert_eq!(parsed.tags, vec!["old-tag"]);
    assert_eq!(parsed.body_text, "Original body");

    let guard = std::sync::Arc::new(SelfWriteGuard::new(std::time::Duration::from_secs(30)));
    let md_path = write_markdown_mirror_atomic(&mirror_dir, &item, &rendered, &guard)
        .expect("write mirror");

    // SelfWriteGuard suppresses Casier's own write
    let watcher = NotesMirrorWatcher::new(mirror_dir.clone(), guard.clone());
    let ev = Event {
        kind: EventKind::Create(CreateKind::File),
        paths: vec![md_path.clone()],
        attrs: Default::default(),
    };
    let suppressed = watcher.handle_notify_event(&mut db, &ev).expect("suppressed");
    assert!(suppressed.is_empty());

    // Unrelated Obsidian note without Casier id is safely ignored
    let unrelated = mirror_dir.join("random-obsidian.md");
    std::fs::write(&unrelated, "# Random Note\nJust a note").expect("write unrelated");
    assert!(sync_markdown_mirror_to_db(&mut db, &unrelated).expect("sync unrelated").is_none());

    // Simulate Obsidian edit: update title, replace tag, add wikilinks and body text
    let edited = format!(
        "---\nid: {item_id}\nkind: note\ntitle: \"Updated Title\"\ntags:\n  - obsidian\n  - new-tag\n---\n\n# Updated Title\n\nEdited body referencing [[Architecture]] and [[Docs|My Docs]].\n"
    );
    std::fs::write(&md_path, edited).expect("write edited");

    let updated = sync_markdown_mirror_to_db(&mut db, &md_path).expect("sync edited");
    assert_eq!(updated, Some(item_id));

    let after = casier_core::db::repos::items::get(db.conn(), item_id)
        .expect("get item")
        .expect("exists");
    assert_eq!(after.title, "Updated Title");
    assert_eq!(
        after.body_text,
        "Edited body referencing [[Architecture]] and [[Docs|My Docs]]."
    );
    assert_eq!(
        after.metadata_json.get("obsidian_wikilinks"),
        Some(&serde_json::json!(["Architecture", "Docs"]))
    );
    let after_tags: Vec<String> = casier_core::db::repos::tags::list_for_item(db.conn(), item_id)
        .expect("list tags")
        .into_iter()
        .map(|t| t.slug)
        .collect();
    assert_eq!(after_tags, vec!["new-tag", "obsidian"]);

    // Second sync with no changes is idempotent
    assert!(sync_markdown_mirror_to_db(&mut db, &md_path).expect("resync").is_none());
}
