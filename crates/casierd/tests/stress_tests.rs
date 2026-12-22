use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use bytes::Bytes;
use casier_core::ai::{LazyCpuAiManager, MockTextEmbedder, MockVisualEmbedder};
use casier_core::db::Database;
use casier_core::db::repos::items as item_repo;
use casier_core::fs::guard::SelfWriteGuard;
use casier_protocol::api::{IngestRequest, IngestResponse, SearchResponse};
use casier_protocol::config::CasierConfig;
use casier_protocol::domain::{ItemKind, ItemStatus};
use casierd::{
    AppState, bind_uds_exclusively, build_router, run_daemon_with_shutdown,
    spawn_background_workers,
};
use http::{Method, Request, StatusCode, header};
use http_body_util::{BodyExt, Full};
use hyper::client::conn::http1;
use hyper_util::rt::TokioIo;
use tempfile::TempDir;
use tokio::net::UnixStream;
use tokio::sync::watch;

const INGEST_COUNT: usize = 20;
const SEARCH_COUNT: usize = 20;
const SSE_CLIENTS: usize = 4;

fn make_config(root: &Path) -> CasierConfig {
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
    cfg.ai_cpu.ocr.enabled = false;
    cfg.inbox.notifications_enabled = false;
    for dir in [
        &cfg.paths.downloads_dir,
        &cfg.paths.library_dir,
        &cfg.paths.recent_symlinks_dir,
        &cfg.paths.quarantine_dir,
    ] {
        fs::create_dir_all(dir).expect("create dir");
    }
    cfg
}

fn create_sample_pdfs(dir: &Path, count: usize) -> Vec<PathBuf> {
    (0..count)
        .map(|idx| {
            let path = dir.join(format!("quarterly-report-{idx:02}.pdf"));
            let content = format!("%PDF-1.7\n% sample document {idx}\n%%EOF\n");
            fs::write(&path, content).expect("write pdf");
            path
        })
        .collect()
}

async fn send_uds(
    sock_path: &Path,
    method: Method,
    uri: &str,
    body: Option<Bytes>,
) -> (StatusCode, Bytes) {
    let stream = UnixStream::connect(sock_path).await.expect("connect uds");
    let io = TokioIo::new(stream);
    let (mut sender, conn) = http1::handshake(io).await.expect("handshake");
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

fn spawn_sse_client(
    sock_path: PathBuf,
    min_events: usize,
) -> tokio::task::JoinHandle<(usize, bool)> {
    tokio::spawn(async move {
        let stream = UnixStream::connect(&sock_path).await.expect("connect sse");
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
        let mut received = String::new();
        let deadline = tokio::time::Instant::now() + Duration::from_secs(6);
        while tokio::time::Instant::now() < deadline {
            match tokio::time::timeout(Duration::from_millis(500), body.frame()).await {
                Ok(Some(Ok(frame))) => {
                    if let Some(chunk) = frame.data_ref() {
                        received.push_str(&String::from_utf8_lossy(chunk));
                        let created = received.matches("event: item_created").count();
                        if received.contains("event: connected") && created >= min_events {
                            return (created, true);
                        }
                    }
                }
                Ok(None) => break,
                _ => {}
            }
        }
        let created = received.matches("event: item_created").count();
        (created, received.contains("event: connected"))
    })
}

async fn run_concurrent_ingest_and_search(sock_path: &Path, pdfs: Vec<PathBuf>) {
    let mut ingest_handles = Vec::with_capacity(pdfs.len());
    for pdf in pdfs {
        let sock = sock_path.to_path_buf();
        ingest_handles.push(tokio::spawn(async move {
            let payload = serde_json::to_vec(&IngestRequest {
                path: pdf.to_string_lossy().into_owned(),
                origin_url: None,
                referrer_url: None,
                suggested_filename: None,
                tags: vec!["finance".to_owned()],
                category_slug: None,
                now: false,
                dry_run: false,
            })
            .expect("serialize ingest");
            let (status, body) = send_uds(
                &sock,
                Method::POST,
                "/v1/ingest",
                Some(Bytes::from(payload)),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
            let parsed: IngestResponse = serde_json::from_slice(&body).expect("decode ingest");
            assert_eq!(parsed.item.item.kind, ItemKind::File);
            assert_eq!(parsed.item.item.status, ItemStatus::Cooling);
            parsed.item.item.id
        }));
    }

    let mut search_handles = Vec::with_capacity(SEARCH_COUNT);
    for _ in 0..SEARCH_COUNT {
        let sock = sock_path.to_path_buf();
        search_handles.push(tokio::spawn(async move {
            let (status, body) =
                send_uds(&sock, Method::GET, "/v1/search?q=quarterly&limit=25", None).await;
            assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
            let _: SearchResponse = serde_json::from_slice(&body).expect("decode search");
        }));
    }

    for h in ingest_handles {
        let _ = h.await.expect("ingest task completed");
    }
    for h in search_handles {
        h.await.expect("search task completed");
    }
}

#[tokio::test]
async fn stress_concurrent_ingest_search_sse_and_clean_shutdown() {
    let dir = TempDir::new().expect("tempdir");
    let config = make_config(dir.path());
    let sock_path = config.server.uds_path.clone();
    let db_path = config.paths.db_path.clone();
    let pdfs = create_sample_pdfs(&config.paths.downloads_dir, INGEST_COUNT);

    let db = Database::open(&db_path).expect("open db");
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let mocks = Arc::new(LazyCpuAiManager::with_mocks(
        Some(Arc::new(MockVisualEmbedder::new())),
        Some(Arc::new(MockTextEmbedder::new())),
    ));
    let state = AppState::new(
        Arc::new(config),
        Arc::new(Mutex::new(db)),
        Arc::new(SelfWriteGuard::default()),
        None,
    )
    .with_shutdown(shutdown_rx.clone())
    .with_cpu_ai(mocks);

    let (listener, uds_guard) = bind_uds_exclusively(&sock_path).expect("bind uds");
    let router = build_router(state.clone());
    let workers = spawn_background_workers(&state, shutdown_rx.clone());
    let mut serve_shutdown = shutdown_rx;
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, router)
            .with_graceful_shutdown(async move {
                let _ = serve_shutdown.wait_for(|v| *v).await;
            })
            .await;
    });

    let sse_tasks: Vec<_> = (0..SSE_CLIENTS)
        .map(|_| spawn_sse_client(sock_path.clone(), INGEST_COUNT))
        .collect();
    // Allow all SSE subscriptions to register before the burst begins.
    tokio::time::sleep(Duration::from_millis(120)).await;

    run_concurrent_ingest_and_search(&sock_path, pdfs).await;

    for task in sse_tasks {
        let (created_events, saw_connected) = task.await.expect("sse task completed");
        assert!(saw_connected, "SSE client missed connected event");
        assert!(
            created_events >= INGEST_COUNT,
            "SSE client saw {created_events}/{INGEST_COUNT} item_created events"
        );
    }

    let _ = shutdown_tx.send(true);
    let shutdown_elapsed = tokio::time::Instant::now();
    tokio::time::timeout(Duration::from_secs(5), server)
        .await
        .expect("server shutdown < 5s")
        .expect("server join");
    for handle in workers {
        tokio::time::timeout(Duration::from_secs(5), handle)
            .await
            .expect("worker shutdown < 5s")
            .expect("worker join");
    }
    let (busy, _, _) = state
        .db
        .lock()
        .expect("lock db")
        .wal_checkpoint_truncate()
        .expect("wal checkpoint truncate");
    assert_eq!(busy, 0, "WAL checkpoint reported busy pages");
    drop(uds_guard);
    assert!(shutdown_elapsed.elapsed() < Duration::from_secs(5));
    assert!(!sock_path.exists());

    // Confirm DB integrity and all 20 items persisted.
    let reopened = Database::open(&db_path).expect("reopen db");
    assert_eq!(reopened.quick_check().expect("quick_check"), "ok");
    let (items, _) = item_repo::list(
        reopened.conn(),
        &casier_core::db::repos::items::ItemListFilter {
            limit: 100,
            ..Default::default()
        },
    )
    .expect("list items");
    assert_eq!(items.len(), INGEST_COUNT);
}

#[tokio::test]
async fn run_daemon_with_shutdown_checkpoints_wal_and_removes_socket() {
    let dir = TempDir::new().expect("tempdir");
    let config = make_config(dir.path());
    let sock_path = config.server.uds_path.clone();
    let db_path = config.paths.db_path.clone();
    let wal_path = PathBuf::from(format!("{}-wal", db_path.display()));
    let (shutdown_tx, shutdown_rx) = watch::channel(false);

    let daemon_task =
        tokio::spawn(async move { run_daemon_with_shutdown(config, shutdown_rx).await });

    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while !sock_path.exists() {
        assert!(
            tokio::time::Instant::now() < deadline,
            "daemon socket did not appear"
        );
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    let (status, _) = send_uds(&sock_path, Method::GET, "/v1/status", None).await;
    assert_eq!(status, StatusCode::OK);

    let _ = shutdown_tx.send(true);
    let result = tokio::time::timeout(Duration::from_secs(5), daemon_task)
        .await
        .expect("daemon shutdown < 5s")
        .expect("daemon task join");
    assert!(result.is_ok(), "daemon exited with error: {result:?}");
    assert!(!sock_path.exists(), "socket must be unlinked on shutdown");

    let wal_size = fs::metadata(&wal_path).map_or(0, |meta| meta.len());
    assert_eq!(
        wal_size, 0,
        "WAL should be truncated to 0 bytes on shutdown"
    );
    let db = Database::open(&db_path).expect("reopen db");
    assert_eq!(db.quick_check().expect("quick_check"), "ok");
}
