use std::fs;
use std::os::unix::fs::{FileTypeExt, PermissionsExt};
use std::os::unix::net::UnixListener as StdUnixListener;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use bytes::Bytes;
use casier_core::db::Database;
use casier_core::fs::guard::SelfWriteGuard;
use casier_protocol::api::{
    ApiError, DryRunResponse, IngestRequest, IngestResponse, ItemDetail, ListItemsResponse,
    MoveRequest, MoveResponse, PinRequest, PinResponse, SearchResponse, StatusResponse,
    UndoRequest, UndoResponse,
};
use casier_protocol::config::CasierConfig;
use casier_protocol::domain::{ItemStatus, LedgerOpKind};
use casierd::{
    AppState, DaemonError, bind_uds_exclusively, build_http_router, build_router,
    load_or_create_api_token,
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
