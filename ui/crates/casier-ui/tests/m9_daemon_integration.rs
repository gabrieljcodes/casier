//! End-to-end Marco 9 integration tests against a temporary live `casierd` process over UDS:
//! - `capture (POST /v1/inbox) -> SSE (ItemCreated)`
//! - `ingest -> move (routing_feedback) -> SSE (LedgerExecuted) -> pin -> undo -> SSE (LedgerUndone)`
//! - Grouped `Duplicatas (BLAKE3)` deduplicated canonical lookup (zero N+1)
//! - `FileManager1.ShowItems` (`MockFileRevealer`) executed on `DaemonBridge`'s Tokio runtime

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

use casier_protocol::config::CasierConfig;
use casier_protocol::{
    InboxRequest, IngestRequest, ItemKind, ItemStatus, ListItemsQuery, ListView, MoveRequest,
    SseEvent, UndoRequest,
};
use casier_ui::bridge::{BridgeEvent, DaemonBridge};
use casier_ui::components::normalize_rename_preserving_ext;
use casier_ui::desktop::{MockFileRevealer, RevealOutcome};
use casier_ui::state::CatalogEntity;
use uuid::Uuid;

struct TempCasierd {
    child: Child,
    root: PathBuf,
    sock: PathBuf,
    downloads_dir: PathBuf,
}

impl Drop for TempCasierd {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn locate_casierd_bin() -> Option<PathBuf> {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir.parent()?.parent()?.parent()?;
    for profile in ["debug", "release"] {
        let candidate = repo_root.join("target").join(profile).join("casierd");
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn spawn_temp_casierd() -> Option<TempCasierd> {
    let bin = locate_casierd_bin()?;
    let root = std::env::temp_dir().join(format!("casier-ui-m9-{}", Uuid::now_v7()));
    let downloads_dir = root.join("downloads");
    let library_dir = root.join("library");
    let recent_symlinks_dir = root.join("recent");
    let quarantine_dir = root.join("quarantine");
    let notes_mirror_dir = root.join("notes");
    let events_ics_dir = root.join("events");
    let cache_dir = root.join("cache");
    let models_dir = root.join("models");
    let db_path = root.join("casier.db");
    let sock = root.join("casierd.sock");

    for dir in [
        &downloads_dir,
        &library_dir,
        &recent_symlinks_dir,
        &quarantine_dir,
        &notes_mirror_dir,
        &events_ics_dir,
        &cache_dir,
        &models_dir,
    ] {
        fs::create_dir_all(dir).expect("create temp daemon dirs");
    }

    let mut cfg = CasierConfig::default();
    cfg.general.dry_run = false;
    "warn".clone_into(&mut cfg.general.log_level);
    cfg.paths.downloads_dir.clone_from(&downloads_dir);
    cfg.paths.library_dir = library_dir;
    cfg.paths.recent_symlinks_dir = recent_symlinks_dir;
    cfg.paths.quarantine_dir = quarantine_dir;
    cfg.paths.notes_mirror_dir = notes_mirror_dir;
    cfg.paths.events_ics_dir = events_ics_dir;
    cfg.paths.db_path = db_path;
    cfg.paths.cache_dir = cache_dir;
    cfg.paths.models_dir = models_dir;
    cfg.ai_cpu.ocr.enabled = false;
    cfg.ai_gpu.enabled = false;
    cfg.inbox.notifications_enabled = false;
    cfg.server.uds_path.clone_from(&sock);
    cfg.server.http_enabled = false;

    let cfg_path = root.join("config.toml");
    let toml_text = cfg.to_toml_string().expect("serialize temp config");
    fs::write(&cfg_path, toml_text).expect("write temp config.toml");

    let child = Command::new(bin)
        .arg("--config")
        .arg(&cfg_path)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn temporary casierd");

    let daemon = TempCasierd {
        child,
        root,
        sock,
        downloads_dir,
    };

    let deadline = Instant::now() + Duration::from_secs(8);
    while Instant::now() < deadline {
        if daemon.sock.exists() {
            return Some(daemon);
        }
        std::thread::sleep(Duration::from_millis(40));
    }

    let sock_display = daemon.sock.display().to_string();
    drop(daemon);
    panic!("temporary casierd did not create UDS socket {sock_display} within 8s");
}

async fn wait_for_event<F>(
    rx: &async_channel::Receiver<BridgeEvent>,
    timeout: Duration,
    mut pred: F,
) -> bool
where
    F: FnMut(&BridgeEvent) -> bool,
{
    let deadline = tokio::time::Instant::now() + timeout;
    loop {
        let now = tokio::time::Instant::now();
        if now >= deadline {
            return false;
        }
        let rem = deadline - now;
        match tokio::time::timeout(rem, rx.recv()).await {
            Ok(Ok(ev)) => {
                if pred(&ev) {
                    return true;
                }
            }
            _ => return false,
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn live_casierd_capture_sse_move_routing_feedback_undo_and_reveal() {
    let Some(daemon) = spawn_temp_casierd() else {
        eprintln!("skipping live casierd integration test: target/debug/casierd not built");
        return;
    };

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("test tokio rt");

    let mock_revealer = Arc::new(MockFileRevealer::new());
    let (bridge, receivers) = DaemonBridge::start_with_revealer(&daemon.sock, mock_revealer.clone());

    rt.block_on(async {
        // 1) Wait for initial SSE connection + coalesced status+meta hydration.
        let hydrated = wait_for_event(&receivers.events, Duration::from_secs(6), |ev| {
            matches!(ev, BridgeEvent::Hydrated { meta, .. } if !meta.categories.is_empty())
        })
        .await;
        assert!(hydrated, "bridge must hydrate status+meta from live casierd");

        // 2) Capture a note via POST /v1/inbox and assert SSE ItemCreated arrives.
        let note_resp = bridge
            .inbox_add(InboxRequest {
                kind: ItemKind::Note,
                title: Some("Nota Marco 9".to_owned()),
                body_text: "Teste integração capture -> SSE -> move -> undo".to_owned(),
                origin_url: None,
                tags: vec!["marco9".to_owned()],
                category_slug: None,
                event: None,
            })
            .recv()
            .await
            .expect("inbox channel")
            .expect("inbox_add ok");
        let note_id = note_resp.item.item.id;

        let saw_created = wait_for_event(&receivers.events, Duration::from_secs(4), |ev| {
            matches!(
                ev,
                BridgeEvent::CatalogSignal(SseEvent::ItemCreated { item_id, .. })
                    if *item_id == note_id
            )
        })
        .await;
        assert!(saw_created, "SSE must emit ItemCreated for captured note");

        // 3) Ingest a real file, then Move it (recording routing_feedback + rename), Pin it, and Undo!
        let sample_file = daemon.downloads_dir.join("ref_shader.rs");
        fs::write(&sample_file, b"fn main() { println!(\"casier m9\"); }\n")
            .expect("write sample file");

        let ingested = bridge
            .client()
            .ingest(&IngestRequest {
                path: sample_file.to_string_lossy().into_owned(),
                origin_url: None,
                referrer_url: None,
                suggested_filename: None,
                tags: vec!["rust".to_owned()],
                category_slug: Some("code-assets".to_owned()),
                now: true,
                dry_run: false,
            })
            .await
            .expect("ingest sample file");
        let file_id = ingested.item.item.id;
        let path_before_move = ingested
            .item
            .file
            .as_ref()
            .expect("file entry")
            .current_path
            .clone();

        // Move to `references-visual` with rename -> records routing_feedback + ledger_ops.
        let normalized_stem =
            normalize_rename_preserving_ext("ref_shader_curated.rs", Some("rs"))
                .expect("valid rename stem");
        assert_eq!(normalized_stem.as_deref(), Some("ref_shader_curated"));
        let moved = bridge
            .move_item(
                file_id,
                MoveRequest {
                    category_slug: "references-visual".to_owned(),
                    new_filename: normalized_stem,
                    reason: Some("ui_move_picker".to_owned()),
                },
            )
            .recv()
            .await
            .expect("move channel")
            .expect("move_item ok");
        assert_eq!(
            moved.item.item.category_slug.as_deref(),
            Some("references-visual")
        );
        let moved_path = moved
            .item
            .file
            .as_ref()
            .expect("moved file")
            .current_path
            .clone();
        assert!(
            moved_path.ends_with("ref_shader_curated.rs"),
            "unexpected moved path: {moved_path}"
        );
        assert!(Path::new(&moved_path).exists());

        let saw_ledger_exec = wait_for_event(&receivers.events, Duration::from_secs(4), |ev| {
            matches!(ev, BridgeEvent::CatalogSignal(SseEvent::LedgerExecuted { .. }))
        })
        .await;
        assert!(saw_ledger_exec, "SSE must emit LedgerExecuted after move");

        // Pin & Unpin via bridge
        let pinned = bridge
            .set_pin(file_id, true)
            .recv()
            .await
            .expect("pin channel")
            .expect("set_pin ok");
        assert!(pinned.pinned);

        // Reveal via Tokio runtime + MockFileRevealer (RFC 3986 check on UTF-8 folder!)
        let reveal_outcome = bridge
            .reveal_path(PathBuf::from(&moved_path))
            .recv()
            .await
            .expect("reveal channel")
            .expect("reveal ok");
        match reveal_outcome {
            RevealOutcome::Shown { uri, .. } => {
                assert!(
                    uri.contains("Visual%20References"),
                    "RFC 3986 URI must encode space in English default folder: {uri}"
                );
            }
            RevealOutcome::Unavailable { reason, .. } => {
                panic!("mock revealer should succeed, got unavailable: {reason}");
            }
        }
        assert_eq!(mock_revealer.revealed().len(), 1);

        // Undo the move -> file must return to `path_before_move` and SSE emits LedgerUndone.
        let undone = bridge
            .undo(UndoRequest {
                batch_id: None,
                item_id: Some(file_id),
                last: false,
            })
            .recv()
            .await
            .expect("undo channel")
            .expect("undo ok");
        assert!(undone.reverted_ops >= 1);

        let saw_undone = wait_for_event(&receivers.events, Duration::from_secs(4), |ev| {
            matches!(ev, BridgeEvent::CatalogSignal(SseEvent::LedgerUndone { .. }))
        })
        .await;
        assert!(saw_undone, "SSE must emit LedgerUndone after undo");

        let detail_after_undo = bridge
            .fetch_item_detail(file_id)
            .1
            .recv()
            .await
            .expect("detail channel")
            .expect("get_item ok");
        assert_eq!(
            detail_after_undo
                .file
                .as_ref()
                .map(|f| f.current_path.as_str()),
            Some(path_before_move.as_str())
        );

        // 4) Ingest an exact BLAKE3 duplicate -> quarantined as Duplicate, canonical lookup resolves!
        let dup_file = daemon.downloads_dir.join("ref_shader_duplicate_copy.rs");
        fs::write(&dup_file, b"fn main() { println!(\"casier m9\"); }\n")
            .expect("write duplicate file");
        let dup_ingested = bridge
            .client()
            .ingest(&IngestRequest {
                path: dup_file.to_string_lossy().into_owned(),
                origin_url: None,
                referrer_url: None,
                suggested_filename: None,
                tags: Vec::new(),
                category_slug: Some("code-assets".to_owned()),
                now: true,
                dry_run: false,
            })
            .await
            .expect("ingest duplicate");
        assert_eq!(dup_ingested.item.item.status, ItemStatus::Duplicate);
        assert_eq!(dup_ingested.duplicate_of, Some(file_id));

        let dup_list = bridge
            .fetch_list(ListItemsQuery {
                view: Some(ListView::Duplicates),
                exclude_sidecars: Some(true),
                ..ListItemsQuery::default()
            })
            .1
            .recv()
            .await
            .expect("dup list channel")
            .expect("dup list ok");
        assert_eq!(dup_list.items.len(), 1);
        let blake3 = dup_list.items[0]
            .file
            .as_ref()
            .and_then(|f| f.blake3.clone())
            .expect("duplicate blake3 digest");

        let by_hash = bridge
            .fetch_list(ListItemsQuery {
                blake3: Some(blake3),
                exclude_sidecars: Some(true),
                ..ListItemsQuery::default()
            })
            .1
            .recv()
            .await
            .expect("blake3 lookup channel")
            .expect("blake3 lookup ok");
        let canonical = by_hash
            .items
            .iter()
            .find(|s| s.item.status != ItemStatus::Duplicate)
            .expect("canonical non-duplicate entry");
        assert_eq!(canonical.item.id, file_id);

        // 5) Thin-client `casier-ui --item <path>` resolution via `GET /v1/items?path=...`
        //    (works for both current_path AND a symlink pointing to current_path!).
        let resolved_direct = bridge
            .resolve_item_by_path(path_before_move.clone())
            .recv()
            .await
            .expect("resolve direct channel")
            .expect("resolve direct ok");
        assert_eq!(resolved_direct, Some(file_id));

        let recent_link = daemon.root.join("recent").join("recent_link_shader.rs");
        std::os::unix::fs::symlink(&path_before_move, &recent_link).expect("create symlink");
        let resolved_via_symlink = bridge
            .resolve_item_by_path(recent_link.to_string_lossy().into_owned())
            .recv()
            .await
            .expect("resolve symlink channel")
            .expect("resolve symlink ok");
        assert_eq!(resolved_via_symlink, Some(file_id));
    });

    drop(bridge);
}

#[test]
fn duplicates_view_deduplicates_blake3_canonical_lookups_without_n_plus_1() {
    let Some(daemon) = spawn_temp_casierd() else {
        return;
    };

    let (bridge, _rx) = DaemonBridge::start(&daemon.sock);

    // Ingest 1 canonical file + 2 identical duplicates sharing the exact same BLAKE3 digest.
    let payload = b"identical-blake3-payload-for-dedup-test\n";
    let p_canon = daemon.downloads_dir.join("canon.txt");
    let p_dup1 = daemon.downloads_dir.join("dup1.txt");
    let p_dup2 = daemon.downloads_dir.join("dup2.txt");
    fs::write(&p_canon, payload).unwrap();
    fs::write(&p_dup1, payload).unwrap();
    fs::write(&p_dup2, payload).unwrap();

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();

    rt.block_on(async {
        let client = bridge.client();
        let canon = client
            .ingest(&IngestRequest {
                path: p_canon.to_string_lossy().into_owned(),
                origin_url: None,
                referrer_url: None,
                suggested_filename: None,
                tags: Vec::new(),
                category_slug: Some("documents-pdfs".to_owned()),
                now: true,
                dry_run: false,
            })
            .await
            .unwrap();
        let canon_id = canon.item.item.id;

        for p in [&p_dup1, &p_dup2] {
            let _ = client
                .ingest(&IngestRequest {
                    path: p.to_string_lossy().into_owned(),
                    origin_url: None,
                    referrer_url: None,
                    suggested_filename: None,
                    tags: Vec::new(),
                    category_slug: Some("documents-pdfs".to_owned()),
                    now: true,
                    dry_run: false,
                })
                .await
                .unwrap();
        }

        let dup_resp = client
            .list_items(&ListItemsQuery {
                view: Some(ListView::Duplicates),
                exclude_sidecars: Some(true),
                ..ListItemsQuery::default()
            })
            .await
            .unwrap();
        assert_eq!(dup_resp.items.len(), 2);

        // CatalogEntity must deduplicate 2 duplicates sharing 1 BLAKE3 digest into EXACTLY 1 lookup!
        let mut catalog = CatalogEntity::new();
        let req_gen = catalog.bump_generation();
        assert!(catalog.apply_list_result(req_gen, false, Ok(dup_resp), false));

        let unique_hashes = catalog.collect_missing_blake3_hashes();
        assert_eq!(
            unique_hashes.len(),
            1,
            "2 duplicates with identical BLAKE3 must produce exactly 1 canonical lookup (zero N+1)"
        );
        // Calling again while in-flight produces 0 additional requests.
        assert_eq!(catalog.collect_missing_blake3_hashes(), Vec::<String>::new());

        let hash = &unique_hashes[0];
        let lookup = client
            .list_items(&ListItemsQuery {
                blake3: Some(hash.clone()),
                exclude_sidecars: Some(true),
                limit: Some(10),
                ..ListItemsQuery::default()
            })
            .await
            .unwrap();
        assert!(catalog.apply_canonical_lookup(req_gen, hash, lookup.items));
        assert_eq!(
            catalog.canonical_for_blake3(hash).map(|s| s.item.id),
            Some(canon_id)
        );
        // Already cached -> 0 further lookups.
        assert_eq!(catalog.collect_missing_blake3_hashes(), Vec::<String>::new());
    });

    drop(bridge);
}
