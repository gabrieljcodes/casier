use std::fs;
use std::os::unix::fs::{FileTypeExt, PermissionsExt};
use std::os::unix::net::UnixListener as StdUnixListener;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use bytes::Bytes;
use casier_core::ai::{LazyCpuAiManager, MockTextEmbedder, MockVisualEmbedder};
use casier_core::db::Database;
use casier_core::db::repos::events as event_repo;
use casier_core::db::repos::feedback as feedback_repo;
use casier_core::db::repos::files as file_repo;
use casier_core::db::repos::items as item_repo;
use casier_core::db::repos::jobs::{EnqueueJob, enqueue as enqueue_job, get_by_item_and_kind};
use casier_core::fs::guard::SelfWriteGuard;
use casier_core::gpu::{GpuProcessInfo, GpuSnapshot, MockGpuProbe, MockVlmBackend};
use casier_core::inbox::{MockNotifier, MockResponse, MockUrlFetcher};
use casier_core::watch::{LibraryReconciler, ReconcileEvent, ReconcileOutcome, WatchConfig};
use casier_protocol::api::{
    ApiError, DryRunResponse, EventInput, GpuActionResponse, InboxRequest, InboxResponse,
    IngestRequest, IngestResponse, ItemDetail, ListItemsResponse, ModelStatusResponse, MoveRequest,
    MoveResponse, PinRequest, PinResponse, SearchMatchSource, SearchResponse, SimilarFileRequest,
    SimilarQuery, StatusResponse, UndoRequest, UndoResponse,
};
use casier_protocol::config::CasierConfig;
use casier_protocol::domain::{
    GpuState, Item, ItemKind, ItemStatus, JobKind, JobStatus, LedgerOpKind, SearchMode,
};
use casierd::{
    AppState, DaemonError, bind_uds_exclusively, build_http_router, build_router,
    gpu_worker::spawn_gpu_vlm_worker,
    load_or_create_api_token, now_unix_secs, systemd,
    worker::{process_due_reminders, process_next_cpu_job},
};
use http::{Method, Request, StatusCode, header};
use http_body_util::{BodyExt, Full};
use hyper::client::conn::http1;
use hyper_util::rt::TokioIo;
use serde::de::DeserializeOwned;
use tempfile::TempDir;
use tokio::net::{TcpListener, UnixStream};
use tokio::sync::watch;

fn test_config(root: &Path) -> CasierConfig {
    let mut cfg = CasierConfig::default();
    cfg.paths.downloads_dir = root.join("downloads");
    cfg.paths.library_dir = root.join("library");
    cfg.paths.recent_symlinks_dir = root.join("downloads/Recentes");
    cfg.paths.quarantine_dir = root.join("quarantine");
    cfg.paths.notes_mirror_dir = root.join("library/Notas");
    cfg.paths.events_ics_dir = root.join("library/Eventos");
    cfg.paths.db_path = root.join("casier.db");
    cfg.paths.cache_dir = root.join("cache");
    cfg.paths.models_dir = root.join("models");
    cfg.server.uds_path = root.join("run/casier.sock");
    cfg.ai_gpu.enabled = false;
    fs::create_dir_all(&cfg.paths.downloads_dir).expect("create downloads dir");
    fs::create_dir_all(&cfg.paths.library_dir).expect("create library dir");
    fs::create_dir_all(&cfg.paths.recent_symlinks_dir).expect("create recents dir");
    fs::create_dir_all(&cfg.paths.quarantine_dir).expect("create quarantine dir");
    cfg
}

fn test_state(config: CasierConfig, token: Option<String>) -> (AppState, watch::Sender<bool>) {
    let db = Database::open(&config.paths.db_path).expect("open db");
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let state = AppState::new(
        Arc::new(config),
        Arc::new(Mutex::new(db)),
        Arc::new(SelfWriteGuard::default()),
        token,
    )
    .with_shutdown(shutdown_rx);
    (state, shutdown_tx)
}

async fn uds_request(
    sock_path: &Path,
    method: Method,
    uri: &str,
    body: Option<Bytes>,
) -> (StatusCode, Bytes) {
    let stream = UnixStream::connect(sock_path).await.expect("connect uds");
    let io = TokioIo::new(stream);
    let (mut sender, conn) = http1::handshake(io).await.expect("http1 handshake");
    tokio::spawn(async move {
        let _ = conn.await;
    });

    let mut builder = Request::builder()
        .method(method)
        .uri(uri)
        .header(header::HOST, "localhost");
    let payload = if let Some(b) = body {
        builder = builder.header(header::CONTENT_TYPE, "application/json");
        b
    } else {
        Bytes::new()
    };
    let req = builder.body(Full::new(payload)).expect("build request");
    let resp = sender.send_request(req).await.expect("send request");
    let status = resp.status();
    let collected = resp.into_body().collect().await.expect("collect body");
    (status, collected.to_bytes())
}

async fn tcp_request(
    addr: std::net::SocketAddr,
    uri: &str,
    auth_header: Option<&str>,
) -> (StatusCode, http::HeaderMap, Bytes) {
    let stream = tokio::net::TcpStream::connect(addr)
        .await
        .expect("connect tcp");
    let io = TokioIo::new(stream);
    let (mut sender, conn) = http1::handshake(io).await.expect("http1 handshake");
    tokio::spawn(async move {
        let _ = conn.await;
    });

    let mut builder = Request::builder()
        .method(Method::GET)
        .uri(uri)
        .header(header::HOST, "127.0.0.1");
    if let Some(val) = auth_header {
        builder = builder.header(header::AUTHORIZATION, val);
    }
    let req = builder
        .body(Full::new(Bytes::new()))
        .expect("build request");
    let resp = sender.send_request(req).await.expect("send request");
    let status = resp.status();
    let headers = resp.headers().clone();
    let collected = resp.into_body().collect().await.expect("collect body");
    (status, headers, collected.to_bytes())
}

fn parse_json<T: DeserializeOwned>(bytes: &[u8]) -> T {
    serde_json::from_slice(bytes).unwrap_or_else(|err| {
        panic!(
            "failed to decode JSON `{}`: {err}",
            String::from_utf8_lossy(bytes)
        )
    })
}

#[tokio::test]
async fn uds_creates_socket_with_0600_and_cleans_up_on_drop() {
    let dir = TempDir::new().expect("tempdir");
    let sock_path = dir.path().join("private/casier.sock");

    let (listener, guard) = bind_uds_exclusively(&sock_path).expect("bind uds");
    let meta = fs::symlink_metadata(&sock_path).expect("socket metadata");
    assert!(meta.file_type().is_socket());
    assert_eq!(meta.permissions().mode() & 0o777, 0o600);

    let parent_meta = fs::symlink_metadata(sock_path.parent().expect("parent")).expect("meta");
    assert_eq!(parent_meta.permissions().mode() & 0o777, 0o700);

    drop(listener);
    drop(guard);
    assert!(!sock_path.exists());
}

#[tokio::test]
async fn uds_refuses_live_daemon_with_already_running() {
    let dir = TempDir::new().expect("tempdir");
    let sock_path = dir.path().join("live/casier.sock");

    let (_listener, _guard) = bind_uds_exclusively(&sock_path).expect("first bind");
    let err = bind_uds_exclusively(&sock_path).expect_err("second bind must fail");
    assert!(
        matches!(err, DaemonError::AlreadyRunning(ref p) if p == &sock_path),
        "expected AlreadyRunning, got {err:?}"
    );
    assert!(sock_path.exists());
}

#[tokio::test]
async fn uds_cleans_stale_socket_and_rebinds() {
    let dir = TempDir::new().expect("tempdir");
    let sock_path = dir.path().join("stale/casier.sock");
    fs::create_dir_all(sock_path.parent().expect("parent")).expect("mkdir");
    fs::set_permissions(
        sock_path.parent().expect("parent"),
        fs::Permissions::from_mode(0o700),
    )
    .expect("chmod parent");

    // Dropping std UnixListener leaves an orphaned socket file returning ConnectionRefused.
    {
        let _orphaned = StdUnixListener::bind(&sock_path).expect("bind orphaned");
    }
    assert!(sock_path.exists());

    let (_listener, guard) = bind_uds_exclusively(&sock_path).expect("rebind stale socket");
    let meta = fs::symlink_metadata(&sock_path).expect("rebound metadata");
    assert!(meta.file_type().is_socket());
    assert_eq!(meta.permissions().mode() & 0o777, 0o600);
    drop(guard);
    assert!(!sock_path.exists());
}

#[tokio::test]
async fn uds_refuses_regular_file_without_deleting() {
    let dir = TempDir::new().expect("tempdir");
    let path = dir.path().join("not-a-socket");
    fs::write(&path, b"do not delete me").expect("write regular file");

    let err = bind_uds_exclusively(&path).expect_err("must refuse regular file");
    assert!(
        matches!(err, DaemonError::SocketPathInvalid { .. }),
        "expected SocketPathInvalid, got {err:?}"
    );
    assert_eq!(
        fs::read(&path).expect("file must remain"),
        b"do not delete me"
    );
}

#[tokio::test]
async fn uds_guard_preserves_replaced_socket_with_different_inode() {
    use std::os::unix::fs::MetadataExt;

    let dir = TempDir::new().expect("tempdir");
    let sock_path = dir.path().join("swap/casier.sock");
    let replacement_path = dir.path().join("swap/replacement.sock");

    let (listener, guard) = bind_uds_exclusively(&sock_path).expect("initial bind");
    let original_ino = fs::symlink_metadata(&sock_path)
        .expect("initial meta")
        .ino();
    // Bind replacement BEFORE removing original so the OS allocates a distinct inode.
    let replacement = StdUnixListener::bind(&replacement_path).expect("bind replacement");
    let replacement_ino = fs::symlink_metadata(&replacement_path)
        .expect("replacement meta")
        .ino();
    assert_ne!(original_ino, replacement_ino);

    drop(listener);
    fs::rename(&replacement_path, &sock_path).expect("atomically replace socket");

    drop(guard);
    assert!(
        sock_path.exists(),
        "guard must not unlink a socket whose inode no longer matches"
    );
    assert_eq!(
        fs::symlink_metadata(&sock_path).expect("meta").ino(),
        replacement_ino
    );
    drop(replacement);
    let _ = fs::remove_file(&sock_path);
}

fn spawn_sse_collector(sock_path: &Path) -> tokio::task::JoinHandle<String> {
    let sse_sock = sock_path.to_path_buf();
    tokio::spawn(async move {
        let stream = UnixStream::connect(&sse_sock).await.expect("connect sse");
        let io = TokioIo::new(stream);
        let (mut sender, conn) = http1::handshake(io).await.expect("sse handshake");
        tokio::spawn(async move {
            let _ = conn.await;
        });
        let req = Request::builder()
            .method(Method::GET)
            .uri("/v1/events")
            .header(header::HOST, "localhost")
            .body(Full::new(Bytes::new()))
            .expect("build sse req");
        let resp = sender.send_request(req).await.expect("send sse req");
        assert_eq!(resp.status(), StatusCode::OK);
        let mut body = resp.into_body();
        let mut collected = String::new();
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while tokio::time::Instant::now() < deadline {
            match tokio::time::timeout(Duration::from_millis(500), body.frame()).await {
                Ok(Some(Ok(frame))) => {
                    if let Some(chunk) = frame.data_ref() {
                        collected.push_str(&String::from_utf8_lossy(chunk));
                        if collected.contains("connected")
                            && collected.contains("item_created")
                            && collected.contains("ledger_executed")
                            && collected.contains("ledger_undone")
                        {
                            break;
                        }
                    }
                }
                Ok(None) => break,
                _ => {}
            }
        }
        collected
    })
}

async fn assert_status_and_error_envelopes(sock_path: &Path) {
    let (status, body) = uds_request(sock_path, Method::GET, "/v1/status", None).await;
    assert_eq!(status, StatusCode::OK);
    let status_resp: StatusResponse = parse_json(&body);
    assert_eq!(status_resp.total_items, 0);
    assert_eq!(status_resp.version, env!("CARGO_PKG_VERSION"));

    let (bad_status, bad_body) =
        uds_request(sock_path, Method::GET, "/v1/items/not-a-uuid", None).await;
    assert_eq!(bad_status, StatusCode::BAD_REQUEST);
    let _: ApiError = parse_json(&bad_body);

    let missing_id = uuid::Uuid::now_v7();
    let (nf_status, nf_body) = uds_request(
        sock_path,
        Method::GET,
        &format!("/v1/items/{missing_id}"),
        None,
    )
    .await;
    assert_eq!(nf_status, StatusCode::NOT_FOUND);
    let _: ApiError = parse_json(&nf_body);
}

async fn exercise_pin_move_undo(
    sock_path: &Path,
    item_id: uuid::Uuid,
    pdf_path: &Path,
    pdf_bytes: &[u8],
) {
    let (status, body) = uds_request(sock_path, Method::GET, "/v1/dry-run", None).await;
    assert_eq!(status, StatusCode::OK);
    let dry_run: DryRunResponse = parse_json(&body);
    assert_eq!(dry_run.actions.len(), 1);
    assert_eq!(dry_run.actions[0].action, LedgerOpKind::MoveRename);

    let pin_body = serde_json::to_vec(&PinRequest { pinned: true }).expect("serialize pin");
    let (status, body) = uds_request(
        sock_path,
        Method::POST,
        &format!("/v1/items/{item_id}/pin"),
        Some(Bytes::from(pin_body)),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let pin_resp: PinResponse = parse_json(&body);
    assert!(pin_resp.pinned);

    let (status, body) = uds_request(sock_path, Method::GET, "/v1/dry-run", None).await;
    assert_eq!(status, StatusCode::OK);
    let dry_run_pinned: DryRunResponse = parse_json(&body);
    assert_eq!(dry_run_pinned.actions.len(), 0);

    let unpin_body = serde_json::to_vec(&PinRequest { pinned: false }).expect("serialize unpin");
    let (status, body) = uds_request(
        sock_path,
        Method::POST,
        &format!("/v1/items/{item_id}/pin"),
        Some(Bytes::from(unpin_body)),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let unpin_resp: PinResponse = parse_json(&body);
    assert!(!unpin_resp.pinned);

    let move_body = serde_json::to_vec(&MoveRequest {
        category_slug: "documents-pdfs".to_owned(),
        new_filename: Some("quarterly-summary".to_owned()),
        reason: Some("organize".to_owned()),
    })
    .expect("serialize move");
    let (status, body) = uds_request(
        sock_path,
        Method::POST,
        &format!("/v1/items/{item_id}/move"),
        Some(Bytes::from(move_body)),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let move_resp: MoveResponse = parse_json(&body);
    assert_ne!(move_resp.moved.len(), 0);
    let moved_path = Path::new(
        &move_resp
            .item
            .file
            .as_ref()
            .expect("file entry")
            .current_path,
    );
    assert!(moved_path.exists());
    assert!(!pdf_path.exists());

    let undo_body = serde_json::to_vec(&UndoRequest {
        batch_id: None,
        item_id: None,
        last: true,
    })
    .expect("serialize undo");
    let (status, body) = uds_request(
        sock_path,
        Method::POST,
        "/v1/undo",
        Some(Bytes::from(undo_body)),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let undo_resp: UndoResponse = parse_json(&body);
    assert!(undo_resp.reverted_ops >= 1);
    assert!(undo_resp.affected_items.contains(&item_id));
    assert_eq!(fs::read(pdf_path).expect("restored file"), pdf_bytes);
    assert!(!moved_path.exists());
}

#[tokio::test]
async fn http_json_and_sse_roundtrip_over_uds() {
    let dir = TempDir::new().expect("tempdir");
    let config = test_config(dir.path());
    let sock_path = config.server.uds_path.clone();
    let pdf_path = config.paths.downloads_dir.join("annual-report-2026.pdf");
    let pdf_bytes = b"%PDF-1.7\n1 0 obj<<>>endobj\n%%EOF\n";
    fs::write(&pdf_path, pdf_bytes).expect("write pdf");

    let (state, shutdown_tx) = test_state(config, None);
    let (listener, _uds_guard) = bind_uds_exclusively(&sock_path).expect("bind uds");
    let router = build_router(state.clone());

    let mut serve_shutdown = state.shutdown_rx.clone();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, router)
            .with_graceful_shutdown(async move {
                let _ = serve_shutdown.wait_for(|v| *v).await;
            })
            .await;
    });

    let sse_task = spawn_sse_collector(&sock_path);
    // Brief yield so SSE subscription registers before first mutation.
    tokio::time::sleep(Duration::from_millis(100)).await;

    assert_status_and_error_envelopes(&sock_path).await;

    let ingest_payload = serde_json::to_vec(&IngestRequest {
        path: pdf_path.to_string_lossy().into_owned(),
        origin_url: Some("https://example.org/files/annual-report-2026.pdf".to_owned()),
        referrer_url: None,
        suggested_filename: None,
        tags: vec!["finance".to_owned()],
        category_slug: None,
        now: false,
        dry_run: false,
    })
    .expect("serialize ingest");
    let (status, body) = uds_request(
        &sock_path,
        Method::POST,
        "/v1/ingest",
        Some(Bytes::from(ingest_payload)),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let ingest_resp: IngestResponse = parse_json(&body);
    let item_id = ingest_resp.item.item.id;
    assert_eq!(ingest_resp.item.item.status, ItemStatus::Cooling);
    assert_eq!(
        ingest_resp.item.item.category_slug.as_deref(),
        Some("documents-pdfs")
    );
    assert!(!ingest_resp.dry_run);

    let (status, body) = uds_request(&sock_path, Method::GET, "/v1/items?limit=10", None).await;
    assert_eq!(status, StatusCode::OK);
    let list_resp: ListItemsResponse = parse_json(&body);
    assert_eq!(list_resp.items.len(), 1);
    assert_eq!(list_resp.items[0].item.id, item_id);

    let (status, body) = uds_request(
        &sock_path,
        Method::GET,
        &format!("/v1/items/{item_id}"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let detail: ItemDetail = parse_json(&body);
    assert_eq!(detail.item.id, item_id);
    assert!(detail.file.is_some());

    let (status, body) = uds_request(
        &sock_path,
        Method::GET,
        "/v1/search?q=annual&limit=10",
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let search_resp: SearchResponse = parse_json(&body);
    assert_eq!(search_resp.total_returned, 1);
    assert_eq!(search_resp.hits[0].item.id, item_id);

    exercise_pin_move_undo(&sock_path, item_id, &pdf_path, pdf_bytes).await;

    let sse_text = sse_task.await.expect("sse task");
    for expected in [
        "connected",
        "item_created",
        "ledger_executed",
        "ledger_undone",
    ] {
        assert!(
            sse_text.contains(expected),
            "missing {expected} event: {sse_text}"
        );
    }

    let _ = shutdown_tx.send(true);
    let _ = tokio::time::timeout(Duration::from_secs(3), server)
        .await
        .expect("server must shut down promptly even with SSE");
}

#[tokio::test]
async fn optional_http_bearer_auth_enforces_token() {
    let dir = TempDir::new().expect("tempdir");
    let token_path = dir.path().join("share/api.token");
    let token = load_or_create_api_token(&token_path).expect("generate token");
    assert_eq!(token.len(), 64);
    let token_meta = fs::symlink_metadata(&token_path).expect("token meta");
    assert_eq!(token_meta.permissions().mode() & 0o777, 0o600);
    let reloaded = load_or_create_api_token(&token_path).expect("reload token");
    assert_eq!(reloaded, token);

    let config = test_config(dir.path());
    let (no_token_state, _) = test_state(config.clone(), None);
    assert!(matches!(
        build_http_router(no_token_state),
        Err(DaemonError::HttpAuthRequired(_))
    ));

    let (state, shutdown_tx) = test_state(config, Some(token.clone()));
    let router = build_http_router(state.clone()).expect("build http router");
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind tcp");
    let addr = listener.local_addr().expect("local addr");

    let mut serve_shutdown = state.shutdown_rx.clone();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, router)
            .with_graceful_shutdown(async move {
                let _ = serve_shutdown.wait_for(|v| *v).await;
            })
            .await;
    });

    // Missing token -> 401
    let (status, headers, body) = tcp_request(addr, "/v1/status", None).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    assert!(headers.contains_key(header::WWW_AUTHENTICATE));
    let _: ApiError = parse_json(&body);

    // Wrong token -> 401
    let (status, _, body) = tcp_request(addr, "/v1/status", Some("Bearer wrong-token")).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    let _: ApiError = parse_json(&body);

    // Non-Bearer scheme -> 401
    let (status, _, _) = tcp_request(addr, "/v1/status", Some(&format!("Basic {token}"))).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);

    // Valid token -> 200
    let (status, _, body) = tcp_request(addr, "/v1/status", Some(&format!("Bearer {token}"))).await;
    assert_eq!(status, StatusCode::OK);
    let status_resp: StatusResponse = parse_json(&body);
    assert_eq!(status_resp.version, env!("CARGO_PKG_VERSION"));

    let _ = shutdown_tx.send(true);
    let _ = tokio::time::timeout(Duration::from_secs(3), server)
        .await
        .expect("http server shuts down");
}

fn write_solid_png(path: &Path, rgb: [u8; 3]) {
    let img = image::RgbImage::from_pixel(32, 32, image::Rgb(rgb));
    img.save(path).expect("save synthetic png");
}

fn seed_text_item(state: &AppState, kind: ItemKind, title: &str, body: &str) -> uuid::Uuid {
    let now = now_unix_secs();
    let id = uuid::Uuid::now_v7();
    let item = Item {
        id,
        kind,
        status: ItemStatus::Archived,
        title: title.to_owned(),
        summary: String::new(),
        body_text: body.to_owned(),
        origin_url: (kind == ItemKind::Link).then(|| "https://tokio.rs/docs".to_owned()),
        referrer_url: None,
        origin_domain: (kind == ItemKind::Link).then(|| "tokio.rs".to_owned()),
        category_slug: None,
        ai_confidence: None,
        pinned: false,
        mirror_md_path: None,
        transcript_source: None,
        transcript_lang: None,
        metadata_json: serde_json::json!({}),
        created_at: now,
        updated_at: now,
    };
    let db = state.db.lock().expect("lock db");
    item_repo::insert(db.conn(), &item).expect("insert item");
    enqueue_job(
        db.conn(),
        &EnqueueJob {
            item_id: id,
            kind: JobKind::CpuEmbed,
            priority: 2,
            max_attempts: 3,
            run_after: now,
        },
        now,
    )
    .expect("enqueue embed");
    id
}

async fn drain_cpu_jobs(state: &AppState) -> usize {
    let mut processed = 0_usize;
    while process_next_cpu_job(state).await {
        processed += 1;
        assert!(processed < 50, "CPU job loop did not terminate");
    }
    processed
}

async fn assert_hybrid_queries(
    sock_path: &Path,
    primary_red_id: uuid::Uuid,
    peer_red_id: uuid::Uuid,
    primary_red_path: &Path,
    note_id: uuid::Uuid,
    link_id: uuid::Uuid,
) {
    let (status, body) = uds_request(sock_path, Method::GET, "/v1/status", None).await;
    assert_eq!(status, StatusCode::OK);
    let status_resp: StatusResponse = parse_json(&body);
    let cpu_ai = status_resp.cpu_ai.expect("cpu_ai status populated");
    assert!(cpu_ai.visual_loaded);
    assert!(cpu_ai.text_loaded);
    assert_eq!(cpu_ai.visual_vectors, 2);
    assert_eq!(cpu_ai.text_vectors, 4);

    // mode=all
    let (status, body) = uds_request(
        sock_path,
        Method::GET,
        "/v1/search?q=red&mode=all&limit=10",
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let all_resp: SearchResponse = parse_json(&body);
    assert_ne!(all_resp.total_returned, 0);
    assert!(all_resp.hits.iter().any(|h| h.item.id == primary_red_id));

    // mode=visual
    let (status, body) = uds_request(
        sock_path,
        Method::GET,
        "/v1/search?q=red&mode=visual&limit=10",
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let vis_resp: SearchResponse = parse_json(&body);
    assert_ne!(vis_resp.total_returned, 0);
    assert!(
        vis_resp
            .hits
            .iter()
            .any(|h| h.sources.contains(&SearchMatchSource::Visual))
    );

    // mode=text
    let (status, body) = uds_request(
        sock_path,
        Method::GET,
        "/v1/search?q=ownership&mode=text&limit=10",
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let text_resp: SearchResponse = parse_json(&body);
    assert!(text_resp.hits.iter().any(|h| h.item.id == note_id));

    // mode=links
    let (status, body) = uds_request(
        sock_path,
        Method::GET,
        "/v1/search?q=tokio&mode=links&limit=10",
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let link_resp: SearchResponse = parse_json(&body);
    assert_ne!(link_resp.total_returned, 0);
    assert!(link_resp.hits.iter().all(|h| h.item.kind == ItemKind::Link));
    assert!(link_resp.hits.iter().any(|h| h.item.id == link_id));

    // POST /v1/search/similar/{id} excludes self
    let sim_payload = serde_json::to_vec(&SimilarQuery {
        mode: Some(SearchMode::Visual),
        limit: Some(5),
        category: None,
        tag: None,
    })
    .expect("serialize similar");
    let (status, body) = uds_request(
        sock_path,
        Method::POST,
        &format!("/v1/search/similar/{primary_red_id}"),
        Some(Bytes::from(sim_payload)),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let sim_resp: SearchResponse = parse_json(&body);
    assert!(sim_resp.hits.iter().all(|h| h.item.id != primary_red_id));
    assert!(sim_resp.hits.iter().any(|h| h.item.id == peer_red_id));

    // POST /v1/search/similar-file
    let sim_file_payload = serde_json::to_vec(&SimilarFileRequest {
        path: primary_red_path.to_path_buf(),
        limit: Some(5),
    })
    .expect("serialize similar-file");
    let (status, body) = uds_request(
        sock_path,
        Method::POST,
        "/v1/search/similar-file",
        Some(Bytes::from(sim_file_payload)),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let sim_file_resp: SearchResponse = parse_json(&body);
    assert_ne!(sim_file_resp.total_returned, 0);

    // GET /v1/models
    let (status, body) = uds_request(sock_path, Method::GET, "/v1/models", None).await;
    assert_eq!(status, StatusCode::OK);
    let models_resp: ModelStatusResponse = parse_json(&body);
    assert_ne!(models_resp.models.len(), 0);
}

#[tokio::test]
async fn hybrid_rrf_search_all_visual_text_links_and_similar() {
    let dir = TempDir::new().expect("tempdir");
    let mut config = test_config(dir.path());
    config.ai_cpu.ocr.enabled = false;
    config.ai_cpu.visual_min_score = 0.0;
    let sock_path = config.server.uds_path.clone();
    let red_a_path = config.paths.downloads_dir.join("crimson-poster-a.png");
    let red_b_path = config.paths.downloads_dir.join("crimson-poster-b.png");
    write_solid_png(&red_a_path, [235, 20, 20]);
    write_solid_png(&red_b_path, [225, 25, 25]);

    let mocks = Arc::new(LazyCpuAiManager::with_mocks(
        Some(Arc::new(MockVisualEmbedder::new())),
        Some(Arc::new(MockTextEmbedder::new())),
    ));
    let (base_state, shutdown_tx) = test_state(config, None);
    let state = base_state.with_cpu_ai(mocks);
    let (listener, _uds_guard) = bind_uds_exclusively(&sock_path).expect("bind uds");
    let router = build_router(state.clone());

    let mut serve_shutdown = state.shutdown_rx.clone();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, router)
            .with_graceful_shutdown(async move {
                let _ = serve_shutdown.wait_for(|v| *v).await;
            })
            .await;
    });

    let mut ingested_ids = Vec::new();
    for path in [&red_a_path, &red_b_path] {
        let payload = serde_json::to_vec(&IngestRequest {
            path: path.to_string_lossy().into_owned(),
            origin_url: None,
            referrer_url: None,
            suggested_filename: None,
            tags: Vec::new(),
            category_slug: None,
            now: false,
            dry_run: false,
        })
        .expect("serialize ingest");
        let (status, body) = uds_request(
            &sock_path,
            Method::POST,
            "/v1/ingest",
            Some(Bytes::from(payload)),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let resp: IngestResponse = parse_json(&body);
        ingested_ids.push(resp.item.item.id);
    }

    let note_id = seed_text_item(
        &state,
        ItemKind::Note,
        "Rust ownership notes",
        "Borrow checker guarantees memory safety without garbage collection.",
    );
    let link_id = seed_text_item(
        &state,
        ItemKind::Link,
        "Tokio async runtime docs",
        "Guide to tasks, channels, and select in Rust tokio.",
    );

    assert_ne!(drain_cpu_jobs(&state).await, 0);
    assert_hybrid_queries(
        &sock_path,
        ingested_ids[0],
        ingested_ids[1],
        &red_a_path,
        note_id,
        link_id,
    )
    .await;

    let _ = shutdown_tx.send(true);
    let _ = tokio::time::timeout(Duration::from_secs(3), server)
        .await
        .expect("server shuts down");
}

#[tokio::test]
async fn search_gracefully_falls_back_to_fts_when_models_missing() {
    let dir = TempDir::new().expect("tempdir");
    let mut config = test_config(dir.path());
    config.ai_cpu.ocr.enabled = false;
    let sock_path = config.server.uds_path.clone();
    let pdf_path = config.paths.downloads_dir.join("annual-budget-2026.pdf");
    fs::write(&pdf_path, b"%PDF-1.7\n1 0 obj<<>>endobj\n%%EOF\n").expect("write pdf");

    let (state, shutdown_tx) = test_state(config, None);
    let (listener, _uds_guard) = bind_uds_exclusively(&sock_path).expect("bind uds");
    let router = build_router(state.clone());

    let mut serve_shutdown = state.shutdown_rx.clone();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, router)
            .with_graceful_shutdown(async move {
                let _ = serve_shutdown.wait_for(|v| *v).await;
            })
            .await;
    });

    let ingest_payload = serde_json::to_vec(&IngestRequest {
        path: pdf_path.to_string_lossy().into_owned(),
        origin_url: None,
        referrer_url: None,
        suggested_filename: None,
        tags: Vec::new(),
        category_slug: None,
        now: false,
        dry_run: false,
    })
    .expect("serialize ingest");
    let (status, body) = uds_request(
        &sock_path,
        Method::POST,
        "/v1/ingest",
        Some(Bytes::from(ingest_payload)),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let ingest_resp: IngestResponse = parse_json(&body);
    let item_id = ingest_resp.item.item.id;

    // CPU jobs complete cleanly even when ONNX models are not installed.
    let _ = drain_cpu_jobs(&state).await;

    let (status, body) = uds_request(&sock_path, Method::GET, "/v1/status", None).await;
    assert_eq!(status, StatusCode::OK);
    let status_resp: StatusResponse = parse_json(&body);
    let cpu_ai = status_resp.cpu_ai.expect("cpu_ai present");
    assert!(!cpu_ai.visual_loaded);
    assert!(!cpu_ai.text_loaded);
    assert_eq!(cpu_ai.visual_vectors, 0);
    assert_eq!(cpu_ai.text_vectors, 0);

    let (status, body) = uds_request(
        &sock_path,
        Method::GET,
        "/v1/search?q=budget&mode=all&limit=10",
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let search_resp: SearchResponse = parse_json(&body);
    assert_eq!(search_resp.total_returned, 1);
    assert_eq!(search_resp.hits[0].item.id, item_id);
    assert_eq!(search_resp.hits[0].sources, vec![SearchMatchSource::Fts]);

    // similar-file returns 503 Unavailable when visual model is absent.
    let png_path = dir.path().join("probe.png");
    write_solid_png(&png_path, [10, 20, 200]);
    let sim_file_payload = serde_json::to_vec(&SimilarFileRequest {
        path: png_path,
        limit: Some(5),
    })
    .expect("serialize similar-file");
    let (status, body) = uds_request(
        &sock_path,
        Method::POST,
        "/v1/search/similar-file",
        Some(Bytes::from(sim_file_payload)),
    )
    .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    let _: ApiError = parse_json(&body);

    let _ = shutdown_tx.send(true);
    let _ = tokio::time::timeout(Duration::from_secs(3), server)
        .await
        .expect("server shuts down");
}

fn free_gpu_snapshot() -> GpuSnapshot {
    GpuSnapshot {
        total_vram_mib: 8192,
        used_vram_mib: 1000,
        free_vram_mib: 7192,
        gpu_util_pct: 5,
        processes: Vec::new(),
    }
}

fn blocked_gpu_snapshot() -> GpuSnapshot {
    GpuSnapshot {
        total_vram_mib: 8192,
        used_vram_mib: 4000,
        free_vram_mib: 4192,
        gpu_util_pct: 65,
        processes: vec![GpuProcessInfo {
            pid: 4242,
            pgid: Some(4242),
            name: "blender".to_owned(),
            cmdline: Some("/usr/bin/blender scene.blend".to_owned()),
            used_vram_mib: 3500,
        }],
    }
}

fn emergency_gpu_snapshot() -> GpuSnapshot {
    GpuSnapshot {
        total_vram_mib: 8192,
        used_vram_mib: 7992,
        free_vram_mib: 200,
        gpu_util_pct: 90,
        processes: vec![GpuProcessInfo {
            pid: 9999,
            pgid: Some(9999),
            name: "unknown-game".to_owned(),
            cmdline: None,
            used_vram_mib: 5000,
        }],
    }
}

fn enqueue_vlm_job(state: &AppState, item_id: uuid::Uuid) {
    let now = now_unix_secs();
    let db = state.db.lock().expect("lock db");
    enqueue_job(
        db.conn(),
        &EnqueueJob {
            item_id,
            kind: JobKind::GpuVlm,
            priority: 0,
            max_attempts: 5,
            run_after: now,
        },
        now,
    )
    .expect("enqueue gpu_vlm");
}

async fn ingest_via_uds(sock_path: &Path, path: &Path) -> IngestResponse {
    let payload = serde_json::to_vec(&IngestRequest {
        path: path.to_string_lossy().into_owned(),
        origin_url: None,
        referrer_url: None,
        suggested_filename: None,
        tags: Vec::new(),
        category_slug: None,
        now: false,
        dry_run: false,
    })
    .expect("serialize ingest");
    let (status, body) = uds_request(
        sock_path,
        Method::POST,
        "/v1/ingest",
        Some(Bytes::from(payload)),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    parse_json(&body)
}

#[tokio::test]
async fn gpu_blocked_process_keeps_vlm_job_queued() {
    let dir = TempDir::new().expect("tempdir");
    let mut config = test_config(dir.path());
    config.ai_gpu.enabled = true;
    config.ai_gpu.poll_interval_ms = 200;
    let sock_path = config.server.uds_path.clone();
    let img_path = config.paths.downloads_dir.join("image.png");
    write_solid_png(&img_path, [10, 120, 200]);

    let (base, shutdown_tx) = test_state(config, None);
    let state = base
        .with_gpu_probe(Arc::new(MockGpuProbe::constant(blocked_gpu_snapshot())))
        .with_vlm_backend_override(Arc::new(MockVlmBackend::constant(
            r#"{"category":"documents-pdfs","suggested_stem":"ignored","summary":"ignored","tags":["test"],"confidence":0.95}"#,
        )));
    let (listener, _uds_guard) = bind_uds_exclusively(&sock_path).expect("bind uds");
    let router = build_router(state.clone());
    let mut serve_shutdown = state.shutdown_rx.clone();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, router)
            .with_graceful_shutdown(async move {
                let _ = serve_shutdown.wait_for(|v| *v).await;
            })
            .await;
    });
    let worker = spawn_gpu_vlm_worker(state.clone(), state.shutdown_rx.clone());

    let item_id = ingest_via_uds(&sock_path, &img_path).await.item.item.id;
    enqueue_vlm_job(&state, item_id);

    let (status, body) = uds_request(&sock_path, Method::POST, "/v1/gpu/drain", None).await;
    assert_eq!(status, StatusCode::OK);
    let _: GpuActionResponse = parse_json(&body);

    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    loop {
        if state.snapshot_gpu_telemetry().state == GpuState::BusyExternal {
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "GPU did not report BusyExternal"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    let (status, body) = uds_request(&sock_path, Method::GET, "/v1/status", None).await;
    assert_eq!(status, StatusCode::OK);
    let status_resp: StatusResponse = parse_json(&body);
    assert_eq!(status_resp.gpu.state, GpuState::BusyExternal);
    assert_eq!(
        status_resp.gpu.blocked_by_process.as_deref(),
        Some("blender")
    );

    let job = {
        let db = state.db.lock().expect("lock db");
        get_by_item_and_kind(db.conn(), item_id, JobKind::GpuVlm)
            .expect("query job")
            .expect("job exists")
    };
    assert_eq!(job.status, JobStatus::Queued);
    assert_eq!(job.attempts, 0);

    let _ = shutdown_tx.send(true);
    let _ = worker.await;
    let _ = server.await;
}

#[tokio::test]
async fn gpu_free_processes_high_and_low_confidence_vlm_plus_evict() {
    let dir = TempDir::new().expect("tempdir");
    let mut config = test_config(dir.path());
    config.ai_gpu.enabled = true;
    config.ai_gpu.poll_interval_ms = 200;
    config.ai_cpu.ocr.enabled = false;
    let sock_path = config.server.uds_path.clone();
    let img_high = config.paths.downloads_dir.join("image.png");
    let img_low = config.paths.downloads_dir.join("download.png");
    write_solid_png(&img_high, [230, 30, 30]);
    write_solid_png(&img_low, [30, 230, 30]);

    let backend = Arc::new(MockVlmBackend::from_responses([
        Ok(r#"{"category":"documents-pdfs","suggested_stem":"tax-receipt-2026","summary":"Annual receipt","tags":["Finance","Tax 2026"],"confidence":0.92}"#.to_owned()),
        Ok(r#"{"category":"documents-pdfs","suggested_stem":"unclear-note","summary":"Blurry scan","tags":["Misc"],"confidence":0.40}"#.to_owned()),
    ]));
    let (base, shutdown_tx) = test_state(config, None);
    let state = base
        .with_gpu_probe(Arc::new(MockGpuProbe::constant(free_gpu_snapshot())))
        .with_vlm_backend_override(backend);
    let (listener, _uds_guard) = bind_uds_exclusively(&sock_path).expect("bind uds");
    let router = build_router(state.clone());
    let mut serve_shutdown = state.shutdown_rx.clone();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, router)
            .with_graceful_shutdown(async move {
                let _ = serve_shutdown.wait_for(|v| *v).await;
            })
            .await;
    });
    let worker = spawn_gpu_vlm_worker(state.clone(), state.shutdown_rx.clone());

    let high_id = ingest_via_uds(&sock_path, &img_high).await.item.item.id;
    let low_id = ingest_via_uds(&sock_path, &img_low).await.item.item.id;
    enqueue_vlm_job(&state, high_id);
    enqueue_vlm_job(&state, low_id);

    let (status, _) = uds_request(&sock_path, Method::POST, "/v1/gpu/drain", None).await;
    assert_eq!(status, StatusCode::OK);

    let deadline = tokio::time::Instant::now() + Duration::from_secs(4);
    loop {
        let done = {
            let db = state.db.lock().expect("lock db");
            let j1 = get_by_item_and_kind(db.conn(), high_id, JobKind::GpuVlm)
                .expect("j1")
                .expect("j1");
            let j2 = get_by_item_and_kind(db.conn(), low_id, JobKind::GpuVlm)
                .expect("j2")
                .expect("j2");
            j1.status == JobStatus::Done && j2.status == JobStatus::Done
        };
        if done {
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "VLM jobs did not complete in time"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    let (_, high_body) = uds_request(
        &sock_path,
        Method::GET,
        &format!("/v1/items/{high_id}"),
        None,
    )
    .await;
    let high_detail: ItemDetail = parse_json(&high_body);
    assert_eq!(high_detail.item.status, ItemStatus::Cooling);
    assert_eq!(
        high_detail.item.category_slug.as_deref(),
        Some("documents-pdfs")
    );
    assert_eq!(high_detail.item.summary, "Annual receipt");
    assert_eq!(
        high_detail
            .file
            .as_ref()
            .expect("file")
            .suggested_filename
            .as_deref(),
        Some("tax-receipt-2026.png")
    );
    assert!(high_detail.tags.iter().any(|t| t.slug == "finance"));
    assert!(high_detail.tags.iter().any(|t| t.slug == "tax-2026"));

    let (_, low_body) = uds_request(
        &sock_path,
        Method::GET,
        &format!("/v1/items/{low_id}"),
        None,
    )
    .await;
    let low_detail: ItemDetail = parse_json(&low_body);
    assert_eq!(low_detail.item.status, ItemStatus::NeedsReview);

    let (evict_status, evict_body) =
        uds_request(&sock_path, Method::POST, "/v1/gpu/evict", None).await;
    assert_eq!(evict_status, StatusCode::OK);
    let evict_resp: GpuActionResponse = parse_json(&evict_body);
    assert_eq!(evict_resp.state, GpuState::Idle);

    let _ = shutdown_tx.send(true);
    let _ = worker.await;
    let _ = server.await;
}

#[tokio::test]
async fn gpu_mid_batch_preemption_requeues_with_zero_net_attempts() {
    let dir = TempDir::new().expect("tempdir");
    let mut config = test_config(dir.path());
    config.ai_gpu.enabled = true;
    config.ai_gpu.poll_interval_ms = 200;
    config.ai_gpu.preemption_backoff_secs = 10;
    config.ai_cpu.ocr.enabled = false;
    let img_path = config.paths.downloads_dir.join("scene.png");
    write_solid_png(&img_path, [100, 100, 220]);

    let probe = Arc::new(MockGpuProbe::from_snapshots([
        free_gpu_snapshot(),
        emergency_gpu_snapshot(),
    ]));
    let backend = Arc::new(
        MockVlmBackend::constant(
            r#"{"category":"documents-pdfs","suggested_stem":"late","summary":"too late","tags":[],"confidence":0.9}"#,
        )
        .with_delay(Duration::from_millis(600)),
    );
    let (base, shutdown_tx) = test_state(config, None);
    let state = base
        .with_gpu_probe(probe)
        .with_vlm_backend_override(backend);
    let (listener, _uds_guard) =
        bind_uds_exclusively(&state.config().server.uds_path).expect("bind uds");
    let sock_path = state.config().server.uds_path.clone();
    let router = build_router(state.clone());
    let mut serve_shutdown = state.shutdown_rx.clone();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, router)
            .with_graceful_shutdown(async move {
                let _ = serve_shutdown.wait_for(|v| *v).await;
            })
            .await;
    });
    let worker = spawn_gpu_vlm_worker(state.clone(), state.shutdown_rx.clone());

    let item_id = ingest_via_uds(&sock_path, &img_path).await.item.item.id;
    enqueue_vlm_job(&state, item_id);
    state.gpu_drain_notify.notify_one();

    let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
    loop {
        if state.snapshot_gpu_telemetry().preemptions >= 1 {
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "mid-batch preemption did not occur"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    let job = {
        let db = state.db.lock().expect("lock db");
        get_by_item_and_kind(db.conn(), item_id, JobKind::GpuVlm)
            .expect("query job")
            .expect("job exists")
    };
    assert_eq!(job.status, JobStatus::Queued);
    assert_eq!(job.attempts, 0, "preemption must leave 0 net attempts");

    let (status, body) = uds_request(&sock_path, Method::GET, "/v1/status", None).await;
    assert_eq!(status, StatusCode::OK);
    let status_resp: StatusResponse = parse_json(&body);
    assert!(status_resp.gpu.preemptions >= 1);

    let _ = shutdown_tx.send(true);
    let _ = worker.await;
    let _ = server.await;
}

#[tokio::test]
async fn move_records_feedback_embed_and_vlm_receives_few_shot_example() {
    let dir = TempDir::new().expect("tempdir");
    let mut config = test_config(dir.path());
    config.ai_gpu.enabled = true;
    config.ai_gpu.poll_interval_ms = 200;
    config.ai_cpu.ocr.enabled = false;
    let sock_path = config.server.uds_path.clone();

    let pdf_path = config.paths.downloads_dir.join("finance-invoice.pdf");
    fs::write(&pdf_path, b"%PDF-1.7\n1 0 obj<<>>endobj\n%%EOF\n").expect("write pdf");
    let img_path = config.paths.downloads_dir.join("image.png");
    write_solid_png(&img_path, [50, 90, 200]);

    let backend = Arc::new(MockVlmBackend::constant(
        r#"{"category":"documents-pdfs","suggested_stem":"invoice-copy","summary":"Invoice screenshot","tags":["invoice"],"confidence":0.91}"#,
    ));
    let mocks = Arc::new(LazyCpuAiManager::with_mocks(
        Some(Arc::new(MockVisualEmbedder::new())),
        Some(Arc::new(MockTextEmbedder::new())),
    ));
    let (base, shutdown_tx) = test_state(config, None);
    let state = base
        .with_cpu_ai(mocks)
        .with_gpu_probe(Arc::new(MockGpuProbe::constant(free_gpu_snapshot())))
        .with_vlm_backend_override(backend.clone());
    let (listener, _uds_guard) = bind_uds_exclusively(&sock_path).expect("bind uds");
    let router = build_router(state.clone());
    let mut serve_shutdown = state.shutdown_rx.clone();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, router)
            .with_graceful_shutdown(async move {
                let _ = serve_shutdown.wait_for(|v| *v).await;
            })
            .await;
    });

    // Move item A -> records routing_feedback WITH embed_f16 from text_e5.
    let pdf_id = ingest_via_uds(&sock_path, &pdf_path).await.item.item.id;
    let move_body = serde_json::to_vec(&MoveRequest {
        category_slug: "documents-pdfs".to_owned(),
        new_filename: Some("finance-invoice-2026".to_owned()),
        reason: Some("correct folder".to_owned()),
    })
    .expect("serialize move");
    let (status, _) = uds_request(
        &sock_path,
        Method::POST,
        &format!("/v1/items/{pdf_id}/move"),
        Some(Bytes::from(move_body)),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let embedded_rows = {
        let db = state.db.lock().expect("lock db");
        feedback_repo::list_with_embeddings(db.conn(), 10).expect("list feedback")
    };
    assert_eq!(embedded_rows.len(), 1);
    assert!(embedded_rows[0].embed_f16.is_some());
    assert_eq!(embedded_rows[0].chosen_category, "documents-pdfs");

    // Ingest item B and run Tier 2 VLM worker -> few-shot example must appear in prompt!
    let worker = spawn_gpu_vlm_worker(state.clone(), state.shutdown_rx.clone());
    let img_id = ingest_via_uds(&sock_path, &img_path).await.item.item.id;
    enqueue_vlm_job(&state, img_id);
    let _ = drain_cpu_jobs(&state).await;
    state.gpu_drain_notify.notify_one();

    let deadline = tokio::time::Instant::now() + Duration::from_secs(4);
    loop {
        if backend.request_count() >= 1 {
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "VLM backend was not invoked"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    let recorded = backend.recorded_requests();
    let prompt_json = serde_json::to_string(&recorded[0].messages).expect("serialize messages");
    assert!(
        prompt_json.contains("finance-invoice.pdf") && prompt_json.contains("documents-pdfs"),
        "expected few-shot feedback example in VLM prompt: {prompt_json}"
    );

    let _ = shutdown_tx.send(true);
    let _ = worker.await;
    let _ = server.await;
}

async fn post_inbox_json(sock_path: &Path, req: &InboxRequest) -> InboxResponse {
    let payload = serde_json::to_vec(req).expect("serialize inbox request");
    let (status, body) = uds_request(
        sock_path,
        Method::POST,
        "/v1/inbox",
        Some(Bytes::from(payload)),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::OK,
        "unexpected /v1/inbox response: {}",
        String::from_utf8_lossy(&body)
    );
    parse_json(&body)
}

fn build_inbox_mock_fetcher() -> Arc<MockUrlFetcher> {
    let fetcher = Arc::new(MockUrlFetcher::new());
    fetcher.insert(
        "https://api.github.com/repos/rust-lang/rust",
        MockResponse::json(
            r#"{"full_name":"rust-lang/rust","description":"Empowering everyone to build reliable software","stargazers_count":100000,"language":"Rust","topics":["systems","compiler"]}"#,
        ),
    );
    fetcher.insert(
        "https://api.github.com/repos/rust-lang/rust/readme",
        MockResponse::json(
            r#"{"encoding":"base64","content":"IyBSdXN0IENvbXBpbGVyCkEgcmVsaWFibGUgc3lzdGVtcyBwcm9ncmFtbWluZyBsYW5ndWFnZS4="}"#,
        ),
    );
    fetcher.insert(
        "https://example.org/rust-ownership",
        MockResponse::html(
            "<html><head><title>Rust Ownership Guide</title></head><body><article><h1>Rust Ownership</h1><p>Rust guarantees memory safety with its borrow checker and reliable compiler.</p></article></body></html>",
        ),
    );
    fetcher
}

fn simple_link_req(url: &str, tags: Vec<String>) -> InboxRequest {
    InboxRequest {
        kind: ItemKind::Link,
        title: None,
        body_text: String::new(),
        origin_url: Some(url.to_owned()),
        tags,
        category_slug: None,
        event: None,
    }
}

#[tokio::test]
async fn inbox_captures_github_article_and_related_note_with_md_mirror() {
    let dir = TempDir::new().expect("tempdir");
    let mut config = test_config(dir.path());
    config.inbox.relation_min_score = 0.0;
    let sock_path = config.server.uds_path.clone();

    let mocks = Arc::new(LazyCpuAiManager::with_mocks(
        None,
        Some(Arc::new(MockTextEmbedder::new())),
    ));
    let (base, shutdown_tx) = test_state(config, None);
    let state = base
        .with_cpu_ai(mocks)
        .with_url_fetcher(build_inbox_mock_fetcher());
    let (listener, _uds_guard) = bind_uds_exclusively(&sock_path).expect("bind uds");
    let router = build_router(state.clone());
    let mut serve_shutdown = state.shutdown_rx.clone();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, router)
            .with_graceful_shutdown(async move {
                let _ = serve_shutdown.wait_for(|v| *v).await;
            })
            .await;
    });

    let mut sse_rx = state.events_tx.subscribe();

    let gh_resp = post_inbox_json(
        &sock_path,
        &simple_link_req(
            "https://github.com/rust-lang/rust?utm_source=test",
            vec!["bookmark".to_owned()],
        ),
    )
    .await;
    assert_eq!(gh_resp.item.item.kind, ItemKind::Link);
    assert!(gh_resp.item.file.is_none());
    let gh_md = gh_resp
        .item
        .item
        .mirror_md_path
        .as_deref()
        .expect("mirror_md_path set on item");
    assert!(Path::new(gh_md).is_file());
    assert!(
        fs::read_to_string(gh_md)
            .expect("read md")
            .starts_with("---\n")
    );

    let article_resp = post_inbox_json(
        &sock_path,
        &simple_link_req("https://example.org/rust-ownership", Vec::new()),
    )
    .await;
    assert!(article_resp.item.file.is_none());
    assert_ne!(article_resp.related.len(), 0);
    assert!(
        article_resp
            .related
            .iter()
            .any(|rel| rel.item_id == gh_resp.item.item.id)
    );

    let note_resp = post_inbox_json(
        &sock_path,
        &InboxRequest {
            kind: ItemKind::Note,
            title: Some("Rust compiler study".to_owned()),
            body_text: "Notes about Rust borrow checker and reliable compiler design.".to_owned(),
            origin_url: None,
            tags: vec!["study".to_owned()],
            category_slug: None,
            event: None,
        },
    )
    .await;
    assert!(note_resp.item.file.is_none());
    assert_ne!(note_resp.related.len(), 0);
    let note_md = note_resp
        .item
        .item
        .mirror_md_path
        .as_deref()
        .expect("note mirror_md_path");
    assert!(
        fs::read_to_string(note_md)
            .expect("read note md")
            .contains("## Related")
    );

    let mut saw_updated = false;
    while let Ok(ev) = sse_rx.try_recv() {
        if matches!(
            ev,
            casier_protocol::api::SseEvent::ItemUpdated { item_id, .. }
                if item_id == gh_resp.item.item.id
        ) {
            saw_updated = true;
        }
    }
    assert!(saw_updated, "expected ItemUpdated SSE event for inbox item");

    let _ = shutdown_tx.send(true);
    let _ = server.await;
}

#[tokio::test]
async fn inbox_event_exports_ics_and_reminder_dedups_and_retries_headless() {
    let dir = TempDir::new().expect("tempdir");
    let config = test_config(dir.path());
    let sock_path = config.server.uds_path.clone();
    let notifier = Arc::new(MockNotifier::unavailable());

    let (base, shutdown_tx) = test_state(config, None);
    let state = base.with_notifier(notifier.clone());
    let (listener, _uds_guard) = bind_uds_exclusively(&sock_path).expect("bind uds");
    let router = build_router(state.clone());
    let mut serve_shutdown = state.shutdown_rx.clone();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, router)
            .with_graceful_shutdown(async move {
                let _ = serve_shutdown.wait_for(|v| *v).await;
            })
            .await;
    });

    let due_ts = now_unix_secs().saturating_sub(60);
    let ev_resp = post_inbox_json(
        &sock_path,
        &InboxRequest {
            kind: ItemKind::Event,
            title: Some("Consulta odontologica".to_owned()),
            body_text: "Consulta odontologica na clinica central".to_owned(),
            origin_url: None,
            tags: vec!["saude".to_owned()],
            category_slug: None,
            event: Some(EventInput {
                dtstart_utc: due_ts,
                dtend_utc: Some(due_ts + 3600),
                timezone: "America/Sao_Paulo".to_owned(),
                all_day: false,
                location: Some("Clinica Central".to_owned()),
                rrule: None,
            }),
        },
    )
    .await;
    let ev_id = ev_resp.item.item.id;
    assert!(ev_resp.item.file.is_none());
    let ics_path = ev_resp.event_exported.expect("exported .ics path");
    assert!(ics_path.is_file());
    let ics_raw = fs::read_to_string(&ics_path).expect("read .ics");
    assert!(ics_raw.contains("BEGIN:VCALENDAR\r\n"));
    assert!(ics_raw.contains("BEGIN:VEVENT\r\n"));

    // Headless unavailable notifier MUST leave reminded_at = None for retry.
    assert_eq!(process_due_reminders(&state).await, 0);
    assert_eq!(notifier.recorded().len(), 0);
    let before = {
        let db = state.db.lock().expect("lock db");
        event_repo::get(db.conn(), ev_id)
            .expect("get event")
            .expect("event exists")
    };
    assert!(before.reminded_at.is_none());

    // Once notifier becomes available, first tick delivers & persists reminded_at; second tick sends 0.
    notifier.set_available(true);
    assert_eq!(process_due_reminders(&state).await, 1);
    assert_eq!(notifier.recorded().len(), 1);
    assert_eq!(process_due_reminders(&state).await, 0);
    assert_eq!(notifier.recorded().len(), 1);
    let after = {
        let db = state.db.lock().expect("lock db");
        event_repo::get(db.conn(), ev_id)
            .expect("get event")
            .expect("event exists")
    };
    assert!(after.reminded_at.is_some());

    let _ = shutdown_tx.send(true);
    let _ = server.await;
}

#[tokio::test]
async fn library_reconciler_ignores_notes_mirror_and_events_ics_subdirs() {
    let dir = TempDir::new().expect("tempdir");
    let config = test_config(dir.path());
    fs::create_dir_all(&config.paths.notes_mirror_dir).expect("mkdir notes");
    fs::create_dir_all(&config.paths.events_ics_dir).expect("mkdir events");
    let md_file = config.paths.notes_mirror_dir.join("note__12345678.md");
    let ics_file = config.paths.events_ics_dir.join("event.ics");
    fs::write(&md_file, "# mirrored note").expect("write md");
    fs::write(&ics_file, "BEGIN:VCALENDAR\r\nEND:VCALENDAR\r\n").expect("write ics");

    let watch_cfg = WatchConfig::from_casier_config(&config);
    assert!(
        watch_cfg
            .ignored_subdirs
            .contains(&config.paths.notes_mirror_dir)
    );
    assert!(
        watch_cfg
            .ignored_subdirs
            .contains(&config.paths.events_ics_dir)
    );

    let mut db = Database::open(&config.paths.db_path).expect("open db");
    let guard = Arc::new(SelfWriteGuard::default());
    let mut reconciler = LibraryReconciler::new(&watch_cfg, guard);
    let now = std::time::Instant::now();

    for path in [&md_file, &ics_file] {
        let outcome = reconciler
            .handle_event(&mut db, ReconcileEvent::Arrived(path.clone()), now)
            .expect("handle_event");
        assert!(matches!(
            outcome,
            ReconcileOutcome::Ignored {
                reason: "ignored_subdir",
                ..
            }
        ));
    }

    let scan_outcomes = reconciler
        .reconcile_full_scan(&mut db, now_unix_secs())
        .expect("full scan");
    assert_eq!(scan_outcomes, Vec::new());
}

async fn uds_request_full(
    sock_path: &Path,
    method: Method,
    uri: &str,
) -> (StatusCode, http::HeaderMap, Bytes) {
    let stream = UnixStream::connect(sock_path).await.expect("connect uds");
    let io = TokioIo::new(stream);
    let (mut sender, conn) = http1::handshake(io).await.expect("http1 handshake");
    tokio::spawn(async move {
        let _ = conn.await;
    });

    let req = Request::builder()
        .method(method)
        .uri(uri)
        .header(header::HOST, "localhost")
        .body(Full::new(Bytes::new()))
        .expect("build request");
    let resp = sender.send_request(req).await.expect("send request");
    let status = resp.status();
    let headers = resp.headers().clone();
    let collected = resp.into_body().collect().await.expect("collect body");
    (status, headers, collected.to_bytes())
}

#[tokio::test]
async fn thumbs_endpoint_serves_webp_and_rejects_traversal_and_missing() {
    let dir = TempDir::new().expect("tempdir");
    let config = test_config(dir.path());
    let sock_path = config.server.uds_path.clone();
    let thumbs_dir = config.paths.cache_dir.join("thumbs/ab");
    fs::create_dir_all(&thumbs_dir).expect("mkdir thumbs");
    let webp_bytes = b"RIFF\x1a\x00\x00\x00WEBPVP8 \x0e\x00\x00\x00dummy-webp";
    fs::write(thumbs_dir.join("abcdef.webp"), webp_bytes).expect("write webp");
    fs::write(dir.path().join("secret.txt"), b"top-secret").expect("write secret");
    #[cfg(unix)]
    std::os::unix::fs::symlink(
        dir.path().join("secret.txt"),
        thumbs_dir.join("escape.webp"),
    )
    .expect("create escape symlink");

    let sample_file = config.paths.downloads_dir.join("sample.pdf");
    fs::write(&sample_file, b"%PDF-1.7\n1 0 obj<<>>endobj\n%%EOF\n").expect("write pdf");

    let (state, shutdown_tx) = test_state(config, None);
    let (listener, _uds_guard) = bind_uds_exclusively(&sock_path).expect("bind uds");
    let router = build_router(state.clone());
    let mut serve_shutdown = state.shutdown_rx.clone();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, router)
            .with_graceful_shutdown(async move {
                let _ = serve_shutdown.wait_for(|v| *v).await;
            })
            .await;
    });

    let item_id = ingest_via_uds(&sock_path, &sample_file).await.item.item.id;
    let uri = format!("/v1/thumbs/{item_id}");

    // 1. Missing thumb_key -> 404
    let (status, _, _) = uds_request_full(&sock_path, Method::GET, &uri).await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    // 2. Valid thumb_key -> 200 image/webp with exact bytes
    {
        let db = state.db.lock().expect("lock db");
        file_repo::update_extraction_metadata(db.conn(), item_id, Some("ab/abcdef.webp"), None)
            .expect("set valid thumb_key");
    }
    let (status, headers, body) = uds_request_full(&sock_path, Method::GET, &uri).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        headers
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok()),
        Some("image/webp")
    );
    assert_eq!(
        headers
            .get(header::CACHE_CONTROL)
            .and_then(|v| v.to_str().ok()),
        Some("private, max-age=3600")
    );
    assert_eq!(&body[..], webp_bytes);

    // 3. Traversal and symlink escape keys -> 400
    for bad_key in [
        "../../secret.txt",
        "/etc/passwd",
        "ab\\abcdef.webp",
        "ab/escape.webp",
    ] {
        {
            let db = state.db.lock().expect("lock db");
            db.conn()
                .execute(
                    "UPDATE file_entries SET thumb_key = ?1 WHERE item_id = ?2",
                    (bad_key, item_id.to_string()),
                )
                .expect("set bad thumb_key");
        }
        let (bad_status, _, bad_body) = uds_request_full(&sock_path, Method::GET, &uri).await;
        assert_eq!(
            bad_status,
            StatusCode::BAD_REQUEST,
            "expected 400 for thumb_key `{bad_key}`"
        );
        let _: ApiError = parse_json(&bad_body);
    }

    // 4. Invalid UUID -> 400
    let (inv_status, _, _) =
        uds_request_full(&sock_path, Method::GET, "/v1/thumbs/not-a-uuid").await;
    assert_eq!(inv_status, StatusCode::BAD_REQUEST);

    let _ = shutdown_tx.send(true);
    let _ = server.await;
}

#[test]
fn systemd_notify_to_socket_sends_ready_and_stopping() {
    use std::os::unix::net::UnixDatagram;

    let dir = TempDir::new().expect("tempdir");
    let sock_path = dir.path().join("notify.sock");
    let receiver = UnixDatagram::bind(&sock_path).expect("bind notify datagram");
    receiver
        .set_read_timeout(Some(Duration::from_secs(2)))
        .expect("set timeout");

    let sock_str = sock_path.to_str().expect("utf8 socket path");
    systemd::notify_to_socket(sock_str, "READY=1").expect("send READY=1");
    systemd::notify_to_socket(sock_str, "STOPPING=1").expect("send STOPPING=1");

    let mut buf = [0_u8; 64];
    let n1 = receiver.recv(&mut buf).expect("recv READY=1");
    assert_eq!(&buf[..n1], b"READY=1");
    let n2 = receiver.recv(&mut buf).expect("recv STOPPING=1");
    assert_eq!(&buf[..n2], b"STOPPING=1");

    #[cfg(target_os = "linux")]
    {
        use std::os::linux::net::SocketAddrExt;
        use std::os::unix::net::SocketAddr;

        let abs_name = format!("casier-notify-test-{}", uuid::Uuid::now_v7());
        let abs_addr = SocketAddr::from_abstract_name(abs_name.as_bytes()).expect("abstract addr");
        let abs_rx = UnixDatagram::bind_addr(&abs_addr).expect("bind abstract socket");
        abs_rx
            .set_read_timeout(Some(Duration::from_secs(2)))
            .expect("set timeout");
        let spec = format!("@{abs_name}");
        systemd::notify_to_socket(&spec, "READY=1").expect("send abstract READY=1");
        let n3 = abs_rx.recv(&mut buf).expect("recv abstract READY=1");
        assert_eq!(&buf[..n3], b"READY=1");
    }
}

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn m6_meta_views_sidecars_and_keepalive_client_work_over_uds() {
    use casier_client::CasierClient;
    use casier_protocol::api::{ListItemsQuery, ListView};
    use casier_protocol::domain::FileEntry;

    let tmp = TempDir::new().expect("tempdir");
    let cfg = test_config(tmp.path());
    let sock_path = cfg.server.uds_path.clone();
    let cache_dir = cfg.paths.cache_dir.clone();
    let (state, shutdown_tx) = test_state(cfg, None);

    // Seed primary MP4 + SRT sidecar, a cooling item, a duplicate item, and an inbox link + event.
    let mp4_id = uuid::Uuid::now_v7();
    let srt_id = uuid::Uuid::now_v7();
    let cool_id = uuid::Uuid::now_v7();
    let dup_id = uuid::Uuid::now_v7();
    let link_id = uuid::Uuid::now_v7();
    let event_id = uuid::Uuid::now_v7();
    let shared_hash = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

    let thumb_dir = cache_dir.join("thumbs/aa");
    fs::create_dir_all(&thumb_dir).expect("create thumb dir");
    let thumb_payload = b"RIFF\x0c\x00\x00\x00WEBPVP8 ";
    fs::write(thumb_dir.join(format!("{shared_hash}.webp")), thumb_payload).expect("write thumb");

    {
        let db = state.db.lock().expect("lock db");
        let conn = db.conn();

        let make_item = |id, kind, status, cat: Option<&str>, pinned, ts| Item {
            id,
            kind,
            status,
            title: format!("Item {id}"),
            summary: String::new(),
            body_text: String::new(),
            origin_url: None,
            referrer_url: None,
            origin_domain: None,
            category_slug: cat.map(str::to_owned),
            ai_confidence: None,
            pinned,
            mirror_md_path: None,
            transcript_source: None,
            transcript_lang: None,
            metadata_json: serde_json::json!({}),
            created_at: ts,
            updated_at: ts,
        };

        item_repo::insert(
            conn,
            &make_item(
                mp4_id,
                ItemKind::File,
                ItemStatus::Archived,
                Some("videos-clips"),
                true,
                100,
            ),
        )
        .expect("insert mp4");
        casier_core::db::repos::tags::attach(
            conn,
            mp4_id,
            "nsfw",
            casier_protocol::TagSource::Vlm,
        )
        .expect("attach reserved tag nsfw");
        file_repo::upsert(
            conn,
            &FileEntry {
                item_id: mp4_id,
                group_id: None,
                is_sidecar_of: None,
                original_filename: "clip.mp4".to_owned(),
                suggested_filename: None,
                current_path: "/tmp/lib/clip.mp4".to_owned(),
                recent_symlink_path: None,
                mirror_md_path: None,
                mime_type: Some("video/mp4".to_owned()),
                ext: Some("mp4".to_owned()),
                size_bytes: 1024,
                blake3: Some(shared_hash.to_owned()),
                phash: None,
                dev_id: None,
                inode: None,
                thumb_key: Some(format!("aa/{shared_hash}.webp")),
                cooling_until: None,
                archived_at: Some(100),
            },
        )
        .expect("upsert mp4 file");

        item_repo::insert(
            conn,
            &make_item(
                srt_id,
                ItemKind::File,
                ItemStatus::Archived,
                Some("videos-clips"),
                false,
                101,
            ),
        )
        .expect("insert srt");
        file_repo::upsert(
            conn,
            &FileEntry {
                item_id: srt_id,
                group_id: None,
                is_sidecar_of: Some(mp4_id),
                original_filename: "clip.srt".to_owned(),
                suggested_filename: None,
                current_path: "/tmp/lib/clip.srt".to_owned(),
                recent_symlink_path: None,
                mirror_md_path: None,
                mime_type: Some("text/plain".to_owned()),
                ext: Some("srt".to_owned()),
                size_bytes: 64,
                blake3: None,
                phash: None,
                dev_id: None,
                inode: None,
                thumb_key: None,
                cooling_until: None,
                archived_at: Some(101),
            },
        )
        .expect("upsert srt file");

        item_repo::insert(
            conn,
            &make_item(
                cool_id,
                ItemKind::File,
                ItemStatus::Cooling,
                Some("documents-pdfs"),
                false,
                102,
            ),
        )
        .expect("insert cooling");

        item_repo::insert(
            conn,
            &make_item(
                dup_id,
                ItemKind::File,
                ItemStatus::Duplicate,
                None,
                false,
                103,
            ),
        )
        .expect("insert dup");
        file_repo::upsert(
            conn,
            &FileEntry {
                item_id: dup_id,
                group_id: None,
                is_sidecar_of: None,
                original_filename: "clip_copy.mp4".to_owned(),
                suggested_filename: None,
                current_path: "/tmp/quarantine/clip_copy.mp4".to_owned(),
                recent_symlink_path: None,
                mirror_md_path: None,
                mime_type: Some("video/mp4".to_owned()),
                ext: Some("mp4".to_owned()),
                size_bytes: 1024,
                blake3: Some(shared_hash.to_owned()),
                phash: None,
                dev_id: None,
                inode: None,
                thumb_key: None,
                cooling_until: None,
                archived_at: None,
            },
        )
        .expect("upsert dup file");

        item_repo::insert(
            conn,
            &make_item(link_id, ItemKind::Link, ItemStatus::Archived, None, false, 104),
        )
        .expect("insert link");
        item_repo::insert(
            conn,
            &make_item(
                event_id,
                ItemKind::Event,
                ItemStatus::Archived,
                None,
                false,
                105,
            ),
        )
        .expect("insert event");
    }

    let (listener, _uds_guard) = bind_uds_exclusively(&sock_path).expect("bind uds");
    let app = build_router(state);
    let mut rx = shutdown_tx.subscribe();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = rx.changed().await;
            })
            .await;
    });

    let client = CasierClient::new(&sock_path);

    // 1. GET /v1/meta excludes sidecars from counts and preserves category order.
    let meta = client.meta().await.expect("GET /v1/meta");
    assert_eq!(meta.counts.total, 5);
    assert_eq!(meta.counts.recent, 4);
    assert_eq!(meta.counts.cooling, 1);
    assert_eq!(meta.counts.needs_review, 0);
    assert_eq!(meta.counts.inbox, 2);
    assert_eq!(meta.counts.duplicates, 1);
    assert_eq!(meta.counts.events, 1);
    let videos_cat = meta
        .categories
        .iter()
        .find(|c| c.slug == "videos-clips")
        .expect("videos-clips category");
    assert_eq!(videos_cat.count, 1);
    assert!(
        meta.reserved_tags
            .iter()
            .any(|t| t.slug == "nsfw" && t.count == 1),
        "expected /v1/meta reserved_tags to include nsfw=1, got {:?}",
        meta.reserved_tags
    );

    // 2. View filters + exclude_sidecars + sidecar_exts badge.
    let recent = client
        .list_items(&ListItemsQuery {
            view: Some(ListView::Recent),
            exclude_sidecars: Some(true),
            ..ListItemsQuery::default()
        })
        .await
        .expect("list recent");
    assert_eq!(recent.items.len(), 4);
    assert!(!recent.items.iter().any(|s| s.item.id == srt_id));
    let mp4_summary = recent
        .items
        .iter()
        .find(|s| s.item.id == mp4_id)
        .expect("mp4 present");
    assert_eq!(mp4_summary.sidecar_exts, vec!["srt".to_owned()]);

    let inbox = client
        .list_items(&ListItemsQuery {
            view: Some(ListView::Inbox),
            ..ListItemsQuery::default()
        })
        .await
        .expect("list inbox");
    assert_eq!(inbox.items.len(), 2);

    let review = client
        .list_items(&ListItemsQuery {
            view: Some(ListView::Review),
            ..ListItemsQuery::default()
        })
        .await
        .expect("list review");
    assert_eq!(review.items.len(), 1);
    assert_eq!(review.items[0].item.id, cool_id);

    let pinned = client
        .list_items(&ListItemsQuery {
            pinned: Some(true),
            ..ListItemsQuery::default()
        })
        .await
        .expect("list pinned");
    assert_eq!(pinned.items.len(), 1);
    assert_eq!(pinned.items[0].item.id, mp4_id);

    let by_hash = client
        .list_items(&ListItemsQuery {
            blake3: Some(shared_hash.to_owned()),
            ..ListItemsQuery::default()
        })
        .await
        .expect("list by blake3");
    assert_eq!(by_hash.items.len(), 2);

    // 3. ItemDetail exposes sidecars list.
    let detail = client.get_item(mp4_id).await.expect("get_item mp4");
    assert_eq!(detail.sidecars.len(), 1);
    assert_eq!(detail.sidecars[0].item_id, srt_id);

    // 4. Thumbnail fetch burst reuses pooled HTTP/1.1 keep-alive connections.
    for _ in 0..8 {
        let bytes = client.thumb_bytes(mp4_id).await.expect("thumb_bytes");
        assert_eq!(bytes.as_ref(), thumb_payload);
    }
    assert!(
        client.idle_connections().await >= 1,
        "keep-alive pool should retain idle UDS connection after GET burst"
    );

    let _ = shutdown_tx.send(true);
    let _ = server.await;
}

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn config_api_redacts_api_keys_hotswaps_local_remote_and_retriages_safely() {
    use std::os::unix::fs::PermissionsExt;

    use casier_client::CasierClient;
    use casier_protocol::api::{
        PatchConfigRequest, RetriageRequest, UpsertProfileRequest,
    };
    use casier_protocol::config::VlmProfileKind;
    use casier_protocol::domain::{FileEntry, JobKind, TagSource};

    let tmp = TempDir::new().expect("tempdir");
    let cfg_path = tmp.path().join("config.toml");
    let cfg = test_config(tmp.path());
    let sock_path = cfg.server.uds_path.clone();
    let (mut state, shutdown_tx) = test_state(cfg.clone(), None);
    state = state.with_config_file(cfg_path.clone(), cfg);

    // Seed 2 images in references-visual: one normal (with user + vlm tags) and one pinned.
    let img_normal = uuid::Uuid::now_v7();
    let img_pinned = uuid::Uuid::now_v7();
    {
        let db = state.db.lock().expect("lock db");
        let conn = db.conn();
        for (id, pinned, ts) in [(img_normal, false, 100), (img_pinned, true, 101)] {
            item_repo::insert(
                conn,
                &Item {
                    id,
                    kind: ItemKind::File,
                    status: ItemStatus::Archived,
                    title: format!("img-{id}.png"),
                    summary: "old summary".to_owned(),
                    body_text: String::new(),
                    origin_url: None,
                    referrer_url: None,
                    origin_domain: None,
                    category_slug: Some("references-visual".to_owned()),
                    ai_confidence: Some(0.85),
                    pinned,
                    mirror_md_path: None,
                    transcript_source: None,
                    transcript_lang: None,
                    metadata_json: serde_json::json!({}),
                    created_at: ts,
                    updated_at: ts,
                },
            )
            .expect("insert image");
            file_repo::upsert(
                conn,
                &FileEntry {
                    item_id: id,
                    group_id: None,
                    is_sidecar_of: None,
                    original_filename: format!("img-{id}.png"),
                    suggested_filename: None,
                    current_path: format!("/tmp/lib/{id}.png"),
                    recent_symlink_path: None,
                    mirror_md_path: None,
                    mime_type: Some("image/png".to_owned()),
                    ext: Some("png".to_owned()),
                    size_bytes: 512,
                    blake3: None,
                    phash: None,
                    dev_id: None,
                    inode: None,
                    thumb_key: None,
                    cooling_until: None,
                    archived_at: Some(ts),
                },
            )
            .expect("upsert file");
        }
        casier_core::db::repos::tags::attach(conn, img_normal, "my-user-tag", TagSource::User)
            .expect("attach user tag");
        casier_core::db::repos::tags::attach(conn, img_normal, "stale-vlm-tag", TagSource::Vlm)
            .expect("attach vlm tag");
    }

    let (listener, _uds_guard) = bind_uds_exclusively(&sock_path).expect("bind uds");
    let app = build_router(state.clone());
    let mut rx = shutdown_tx.subscribe();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = rx.changed().await;
            })
            .await;
    });

    let client = CasierClient::new(&sock_path);
    let secret = "sk-super-secret-do-not-leak-12345";

    // 1. Create a remote profile with a write-only raw API key -> saved 0600, redacted in response!
    let created = client
        .create_profile(&UpsertProfileRequest {
            id: "nemochonk-95b".to_owned(),
            label: "Nemochonk 95B".to_owned(),
            kind: VlmProfileKind::Remote,
            model: "nemochonk-nano-95b".to_owned(),
            base_url: Some("https://llama.example.com".to_owned()),
            api_key: Some(secret.to_owned()),
            api_key_env: None,
            api_key_file: None,
            model_path: None,
            mmproj_path: None,
            context_size: None,
            gpu_layers: None,
            required_free_vram_mib: None,
            kv_cache_type: None,
            flash_attn: None,
            timeout_secs: Some(45),
            activate: true,
        })
        .await
        .expect("create remote profile");

    let serialized_resp = serde_json::to_string(&created).expect("serialize config resp");
    assert!(
        !serialized_resp.contains(secret),
        "GET/POST /v1/config MUST NEVER expose raw API keys!"
    );
    assert_eq!(created.active_profile, "nemochonk-95b");
    let remote_dto = created
        .profiles
        .iter()
        .find(|p| p.id == "nemochonk-95b")
        .expect("remote profile present");
    assert!(remote_dto.has_api_key);
    let key_file = std::path::PathBuf::from(remote_dto.api_key_file.as_ref().expect("key path"));
    let mode = fs::metadata(&key_file)
        .expect("key metadata")
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(mode, 0o600, "saved profile key file must have chmod 0600");

    // 2. Hot-swap active profile back to local `fast` and toggle dry_run -> persisted to config.toml!
    let swapped = client
        .patch_config(&PatchConfigRequest {
            active_profile: Some("fast".to_owned()),
            dry_run: Some(true),
            reserved_tags: Some(vec!["nsfw".to_owned(), "nude".to_owned()]),
            ..PatchConfigRequest::default()
        })
        .await
        .expect("patch config hot-swap");
    assert_eq!(swapped.active_profile, "fast");
    assert!(swapped.dry_run);
    assert_eq!(swapped.reserved_tags, vec!["nsfw", "nude"]);
    assert!(cfg_path.is_file(), "atomic config.toml write must succeed");
    assert_eq!(state.snapshot_gpu_telemetry().active_profile, "fast");

    // 3. Cannot delete currently active profile; CAN delete inactive remote profile.
    assert!(client.delete_profile("fast").await.is_err());
    let after_del = client
        .delete_profile("nemochonk-95b")
        .await
        .expect("delete inactive profile");
    assert!(!after_del.profiles.iter().any(|p| p.id == "nemochonk-95b"));

    // 4. POST /v1/retriage enqueues ONLY gpu_vlm for non-pinned image and skips pinned!
    let retriage = client
        .retriage(&RetriageRequest {
            category: Some("references-visual".to_owned()),
            kind: None,
            missing_summary: false,
            limit: Some(10),
        })
        .await
        .expect("POST /v1/retriage");
    assert_eq!(retriage.enqueued, 1);
    assert_eq!(retriage.skipped_pinned, 1);
    assert_eq!(retriage.item_ids, vec![img_normal]);

    // Verify ONLY a gpu_vlm job was created (zero Tier 1 CPU jobs).
    {
        let db = state.db.lock().expect("lock db");
        let kinds: Vec<String> = db
            .conn()
            .prepare("SELECT kind FROM jobs WHERE item_id = ?1")
            .unwrap()
            .query_map([img_normal.to_string()], |r| r.get(0))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(kinds, vec![JobKind::GpuVlm.as_str().to_owned()]);

        // Verify persist_vlm_triage preserves user tag while replacing stale VLM tag!
        drop(db);
        let mut db_mut = state.db.lock().expect("lock db");
        let cfg_now = state.config();
        let detail = casier_core::fs::pipeline::OrganizerService::persist_vlm_triage(
            &mut db_mut,
            &cfg_now,
            img_normal,
            "references-visual",
            None,
            "new summary",
            &["nsfw".to_owned(), "portrait".to_owned()],
            0.92,
            200,
        )
        .expect("persist retriage");
        let slugs: Vec<&str> = detail.tags.iter().map(|t| t.slug.as_str()).collect();
        assert!(slugs.contains(&"my-user-tag"), "user tag must be preserved");
        assert!(slugs.contains(&"nsfw"), "new VLM tag must be attached");
        assert!(
            !slugs.contains(&"stale-vlm-tag"),
            "stale automated VLM tag must be replaced on retriage"
        );
    }

    let _ = shutdown_tx.send(true);
    let _ = server.await;
}

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn explorer_sort_and_bundle_children_preview_enforce_strict_containment() {
    use casier_client::CasierClient;
    use casier_protocol::api::ListItemsQuery;
    use casier_protocol::domain::FileEntry;
    use uuid::Uuid;

    let dir = TempDir::new().unwrap();
    let cfg = test_config(dir.path());
    let sock_path = cfg.server.uds_path.clone();
    let (state, shutdown_tx) = test_state(cfg.clone(), None);
    let (listener, _uds_guard) = bind_uds_exclusively(&sock_path).expect("bind uds");
    let app = build_router(state.clone());
    let mut rx = shutdown_tx.subscribe();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = rx.changed().await;
            })
            .await;
    });

    let client = CasierClient::new(&sock_path);

    let bundle_dir = cfg.paths.library_dir.join("ArtPackAlpha");
    let sub_dir = bundle_dir.join("Extras");
    std::fs::create_dir_all(&sub_dir).unwrap();
    let secret = dir.path().join("outside-secret.png");
    let img = image::DynamicImage::ImageRgba8(image::RgbaImage::from_pixel(
        32,
        32,
        image::Rgba([245, 158, 11, 255]),
    ));
    img.save(&secret).unwrap();
    img.save(bundle_dir.join("01_cover.png")).unwrap();
    img.save(sub_dir.join("02_nested.png")).unwrap();
    std::fs::write(bundle_dir.join("notes.txt"), b"hello").unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(&secret, bundle_dir.join("escape.png")).unwrap();

    let bundle_id = Uuid::now_v7();
    let small_id = Uuid::now_v7();
    let big_id = Uuid::now_v7();
    {
        let db = state.db.lock().unwrap();
        let conn = db.conn();
        for (id, kind, title, path, ext, size, ts) in [
            (
                bundle_id,
                ItemKind::Bundle,
                "ArtPackAlpha",
                bundle_dir.to_string_lossy().into_owned(),
                None,
                5000_i64,
                100_i64,
            ),
            (
                small_id,
                ItemKind::File,
                "zeta.png",
                cfg.paths.library_dir.join("zeta.png").to_string_lossy().into_owned(),
                Some("png"),
                100_i64,
                200_i64,
            ),
            (
                big_id,
                ItemKind::File,
                "beta.mp4",
                cfg.paths.library_dir.join("beta.mp4").to_string_lossy().into_owned(),
                Some("mp4"),
                90_000_i64,
                150_i64,
            ),
        ] {
            let item = Item {
                id,
                kind,
                status: ItemStatus::Archived,
                title: title.to_owned(),
                summary: String::new(),
                body_text: String::new(),
                origin_url: None,
                referrer_url: None,
                origin_domain: None,
                category_slug: Some("references-visual".to_owned()),
                ai_confidence: Some(0.9),
                pinned: false,
                mirror_md_path: None,
                transcript_source: None,
                transcript_lang: None,
                metadata_json: serde_json::json!({}),
                created_at: ts,
                updated_at: ts,
            };
            casier_core::db::repos::items::insert(conn, &item).unwrap();
            casier_core::db::repos::files::upsert(
                conn,
                &FileEntry {
                    item_id: id,
                    group_id: None,
                    is_sidecar_of: None,
                    original_filename: title.to_owned(),
                    suggested_filename: None,
                    current_path: path,
                    recent_symlink_path: None,
                    mirror_md_path: None,
                    mime_type: Some(if kind == ItemKind::Bundle {
                        "inode/directory".to_owned()
                    } else {
                        "application/octet-stream".to_owned()
                    }),
                    ext: ext.map(str::to_owned),
                    size_bytes: size,
                    blake3: Some(format!("hash-{id}")),
                    phash: None,
                    dev_id: None,
                    inode: None,
                    thumb_key: None,
                    cooling_until: None,
                    archived_at: Some(ts),
                },
            )
            .unwrap();
        }
    }

    let by_name_p1 = client
        .list_items(&ListItemsQuery {
            sort: Some(casier_protocol::ItemSort::NameAsc),
            limit: Some(2),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(by_name_p1.items.len(), 2);
    assert_eq!(by_name_p1.items[0].item.title, "ArtPackAlpha");
    assert_eq!(by_name_p1.items[1].item.title, "beta.mp4");
    let by_name_p2 = client
        .list_items(&ListItemsQuery {
            sort: Some(casier_protocol::ItemSort::NameAsc),
            limit: Some(2),
            cursor: by_name_p1.next_cursor,
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(by_name_p2.items.len(), 1);
    assert_eq!(by_name_p2.items[0].item.title, "zeta.png");

    let by_size = client
        .list_items(&ListItemsQuery {
            sort: Some(casier_protocol::ItemSort::SizeDesc),
            ..Default::default()
        })
        .await
        .unwrap();
    let titles_by_size: Vec<&str> = by_size.items.iter().map(|s| s.item.title.as_str()).collect();
    assert_eq!(titles_by_size, vec!["beta.mp4", "ArtPackAlpha", "zeta.png"]);

    let direct = client.bundle_children(bundle_id, None, false).await.unwrap();
    assert_eq!(direct.bundle_title, "ArtPackAlpha");
    let direct_names: Vec<&str> = direct.children.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(direct_names, vec!["Extras", "01_cover.png", "notes.txt"]);
    assert!(direct.children[0].is_dir);

    let sub = client
        .bundle_children(bundle_id, Some("Extras"), false)
        .await
        .unwrap();
    assert_eq!(sub.subpath, "Extras");
    assert_eq!(sub.children.len(), 1);
    assert_eq!(sub.children[0].rel_path, "Extras/02_nested.png");

    let filmstrip = client.bundle_children(bundle_id, None, true).await.unwrap();
    let rels: Vec<&str> = filmstrip.children.iter().map(|c| c.rel_path.as_str()).collect();
    assert_eq!(rels, vec!["01_cover.png", "Extras/02_nested.png"]);

    let preview = client
        .bundle_child_preview_bytes(bundle_id, "Extras/02_nested.png", Some(256))
        .await
        .unwrap();
    assert!(preview.starts_with(b"RIFF"), "expected WebP RIFF header");

    for bad in [
        "../outside-secret.png",
        "Extras/../../outside-secret.png",
        "/etc/passwd",
        "escape.png",
    ] {
        assert!(
            client
                .bundle_child_preview_bytes(bundle_id, bad, Some(256))
                .await
                .is_err(),
            "child-preview must reject `{bad}`"
        );
    }
    assert!(
        client
            .bundle_children(bundle_id, Some("../"), false)
            .await
            .is_err(),
        "children must reject traversal subpath"
    );

    let _ = shutdown_tx.send(true);
    let _ = server.await;
}


#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn faces_scan_people_endpoints_crop_containment_and_config_toggle() {
    use casier_client::CasierClient;
    use casier_core::extract::faces::{FaceAiRuntime, MockFaceDetector, MockFaceEmbedder};
    use casier_protocol::api::{
        FacesScanRequest, ListItemsQuery, ListPeopleQuery, MergePeopleRequest, PatchConfigRequest,
        PatchPersonRequest,
    };
    use casier_protocol::domain::FileEntry;
    use uuid::Uuid;

    let tmp = TempDir::new().unwrap();
    let mut cfg = test_config(tmp.path());
    cfg.ai_faces.enabled = false;
    cfg.ai_faces.tag_prefix = "person-".to_owned();
    let cfg_path = tmp.path().join("config.toml");
    std::fs::write(&cfg_path, cfg.to_toml_string().unwrap()).unwrap();

    // Create two portrait PNGs on disk.
    let img_a = tmp.path().join("downloads/ana1.png");
    let img_b = tmp.path().join("downloads/bob1.png");
    std::fs::create_dir_all(img_a.parent().unwrap()).unwrap();
    let mut rgb_a = image::RgbImage::new(200, 200);
    for p in rgb_a.pixels_mut() {
        *p = image::Rgb([220, 40, 40]);
    }
    rgb_a.save(&img_a).unwrap();
    let mut rgb_b = image::RgbImage::new(200, 200);
    for p in rgb_b.pixels_mut() {
        *p = image::Rgb([30, 40, 230]);
    }
    rgb_b.save(&img_b).unwrap();

    let sock_path = cfg.server.uds_path.clone();
    let (base_state, shutdown_tx) = test_state(cfg.clone(), None);
    let face_ai = Arc::new(FaceAiRuntime::with_mocks(
        Arc::new(MockFaceDetector::single_centered()),
        Arc::new(MockFaceEmbedder::default()),
    ));
    let state = base_state
        .with_config_file(cfg_path, cfg.clone())
        .with_face_ai(face_ai);
    let db = state.db.clone();

    let (listener, _uds_guard) = bind_uds_exclusively(&sock_path).expect("bind uds");
    let app = build_router(state.clone());
    let mut rx = shutdown_tx.subscribe();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = rx.changed().await;
            })
            .await;
    });
    let client = CasierClient::new(&sock_path);

    // 1. Verify ai_faces is opt-in disabled by default, then enable via PATCH /v1/config.
    let initial_cfg = client.get_config().await.unwrap();
    assert!(!initial_cfg.faces_enabled);
    assert!(initial_cfg.faces_models_ready);

    let updated_cfg = client
        .patch_config(&PatchConfigRequest {
            faces_enabled: Some(true),
            faces_similarity_threshold: Some(0.90),
            ..PatchConfigRequest::default()
        })
        .await
        .unwrap();
    assert!(updated_cfg.faces_enabled);
    assert!((updated_cfg.faces_similarity_threshold - 0.90).abs() < 1e-4);

    // 2. Insert two archived photo items directly into DB and trigger POST /v1/faces/scan.
    let id_a = Uuid::now_v7();
    let id_b = Uuid::now_v7();
    {
        let db_guard = db.lock().unwrap();
        for (id, name, path) in [(id_a, "ana1", &img_a), (id_b, "bob1", &img_b)] {
            let item = Item {
                id,
                kind: ItemKind::File,
                status: ItemStatus::Archived,
                title: format!("{name}.png"),
                summary: String::new(),
                body_text: String::new(),
                origin_url: None,
                referrer_url: None,
                origin_domain: None,
                category_slug: Some("fotos-pessoas".to_owned()),
                ai_confidence: Some(0.9),
                pinned: false,
                mirror_md_path: None,
                transcript_source: None,
                transcript_lang: None,
                metadata_json: serde_json::json!({}),
                created_at: 1_700_000_000,
                updated_at: 1_700_000_000,
            };
            let fe = FileEntry {
                item_id: id,
                group_id: None,
                is_sidecar_of: None,
                original_filename: format!("{name}.png"),
                suggested_filename: None,
                current_path: path.to_string_lossy().into_owned(),
                recent_symlink_path: None,
                mirror_md_path: None,
                mime_type: Some("image/png".to_owned()),
                ext: Some("png".to_owned()),
                size_bytes: 512,
                blake3: Some(format!("{id:x}")),
                phash: None,
                dev_id: None,
                inode: None,
                thumb_key: None,
                cooling_until: None,
                archived_at: Some(1_700_000_000),
            };
            casier_core::db::repos::items::insert(db_guard.conn(), &item).unwrap();
            casier_core::db::repos::files::upsert(db_guard.conn(), &fe).unwrap();
        }
    }

    let scan = client
        .scan_faces(&FacesScanRequest { limit: Some(10) })
        .await
        .unwrap();
    assert_eq!(scan.enqueued, 2);

    // Run both queued cpu_faces jobs via process_next_cpu_job.
    assert!(casierd::worker::process_next_cpu_job(&state).await);
    assert!(casierd::worker::process_next_cpu_job(&state).await);

    // 3. Verify GET /v1/people returns 2 distinct unnamed clusters, crop serves WebP, and naming works.
    let listed = client
        .list_people(&ListPeopleQuery {
            include_unnamed: Some(true),
            include_ignored: Some(false),
            min_faces: Some(1),
            limit: Some(50),
        })
        .await
        .unwrap();
    assert_eq!(listed.people.len(), 2);
    let p1 = listed.people[0].id;
    let p2 = listed.people[1].id;
    let cover1 = listed.people[0].cover_face_id.expect("cover face id");

    let crop_bytes = client.face_crop_bytes(cover1).await.unwrap();
    assert!(crop_bytes.starts_with(b"RIFF"), "expected WebP face crop");

    // Corrupt a crop_key in DB to test traversal rejection on GET /v1/faces/{id}/crop.
    {
        let db_guard = db.lock().unwrap();
        db_guard
            .conn()
            .execute(
                "UPDATE faces SET crop_key = '../escape.webp' WHERE id = ?1",
                [cover1.to_string()],
            )
            .unwrap();
    }
    assert!(client.face_crop_bytes(cover1).await.is_err());

    let named = client
        .patch_person(
            p1,
            &PatchPersonRequest {
                name: Some("Ana".to_owned()),
                ignored: None,
            },
        )
        .await
        .unwrap();
    assert_eq!(named.tag_slug.as_deref(), Some("person-ana"));

    // Filter GET /v1/items?person_id=p1 returns exactly 1 item.
    let by_person = client
        .list_items(&ListItemsQuery {
            person_id: Some(p1),
            ..ListItemsQuery::default()
        })
        .await
        .unwrap();
    assert_eq!(by_person.items.len(), 1);

    // Merge p2 into p1 -> now 2 items belong to p1.
    let merged = client
        .merge_people(&MergePeopleRequest {
            source_id: p2,
            target_id: p1,
        })
        .await
        .unwrap();
    assert_eq!(merged.person.face_count, 2);

    let by_person_after = client
        .list_items(&ListItemsQuery {
            person_id: Some(p1),
            ..ListItemsQuery::default()
        })
        .await
        .unwrap();
    assert_eq!(by_person_after.items.len(), 2);

    let _ = shutdown_tx.send(true);
    let _ = server.await;
}
