//! Offline tests for atomic directory bundles (`ItemKind::Bundle`).

use std::os::unix::fs::PermissionsExt;
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

use casier_core::db::Database;
use casier_core::db::repos::{files, items};
use casier_core::extract::bundle::{is_bundle_manifest_hash, scan_bundle_metadata};
use casier_core::fs::guard::SelfWriteGuard;
use casier_core::fs::pipeline::OrganizerService;
use casier_core::watch::{DownloadsWatcher, LibraryReconciler, ReconcileEvent, WatchConfig};
use casier_protocol::api::UndoRequest;
use casier_protocol::config::{CasierConfig, CategoryConfig};
use casier_protocol::domain::{BundleArchetype, ItemKind, ItemStatus};
use tempfile::tempdir;
use uuid::Uuid;

fn test_config(root: &std::path::Path) -> CasierConfig {
    let mut cfg = CasierConfig::default();
    cfg.general.dry_run = false;
    cfg.paths.downloads_dir = root.join("Downloads");
    cfg.paths.library_dir = root.join("Biblioteca");
    cfg.paths.recent_symlinks_dir = root.join("Downloads/Recentes");
    cfg.paths.quarantine_dir = root.join("quarantine");
    cfg.paths.notes_mirror_dir = root.join("Biblioteca/Notas & Links");
    cfg.paths.events_ics_dir = root.join("Biblioteca/Compromissos");
    cfg.paths.db_path = root.join("casier.db");
    cfg.paths.cache_dir = root.join("cache");
    cfg.paths.models_dir = root.join("models");
    cfg.ai_gpu.enabled = false;
    cfg.categories.push(CategoryConfig {
        slug: "art-packs-collections".to_owned(),
        folder: "Art Packs & Collections".to_owned(),
        description: "Art packs and visual collections".to_owned(),
        deterministic_exts: Vec::new(),
        path_override: None,
    });
    cfg.categories.push(CategoryConfig {
        slug: "apps-games".to_owned(),
        folder: "Apps & Games".to_owned(),
        description: "Extracted games and portable apps".to_owned(),
        deterministic_exts: Vec::new(),
        path_override: None,
    });
    cfg.categories.push(CategoryConfig {
        slug: "projects".to_owned(),
        folder: "Projects".to_owned(),
        description: "Code and creative projects".to_owned(),
        deterministic_exts: Vec::new(),
        path_override: None,
    });
    std::fs::create_dir_all(&cfg.paths.downloads_dir).unwrap();
    std::fs::create_dir_all(&cfg.paths.library_dir).unwrap();
    std::fs::create_dir_all(&cfg.paths.recent_symlinks_dir).unwrap();
    cfg
}

#[test]
fn migration_v4_upgrades_legacy_db_preserving_rows_and_foreign_keys() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("legacy.db");

    {
        let mut conn = rusqlite::Connection::open(&db_path).unwrap();
        conn.execute_batch("PRAGMA foreign_keys = ON;").unwrap();
        // Seed schema v1 explicitly (before v2/v3/v4).
        let v1_sql = include_str!("../src/db/schema.sql");
        conn.execute_batch(
            "CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY NOT NULL, name TEXT NOT NULL, applied_at INTEGER NOT NULL);",
        )
        .unwrap();
        conn.execute_batch(v1_sql).unwrap();
        conn.execute(
            "INSERT INTO schema_migrations (version, name, applied_at) VALUES (1, 'v1_initial_schema', 100)",
            [],
        )
        .unwrap();
        let id = Uuid::now_v7().to_string();
        conn.execute(
            "INSERT INTO items (id, kind, status, title, summary, body_text, pinned, metadata_json, created_at, updated_at)
             VALUES (?1, 'file', 'archived', 'keep.png', 'sum', 'body', 0, '{}', 100, 100)",
            [&id],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO file_entries (item_id, original_filename, current_path, size_bytes)
             VALUES (?1, 'keep.png', '/tmp/keep.png', 42)",
            [&id],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO jobs (item_id, kind, status, priority, attempts, max_attempts, run_after, created_at, updated_at)
             VALUES (?1, 'cpu_extract', 'done', 0, 1, 5, 100, 100, 100)",
            [&id],
        )
        .unwrap();
        let _ = casier_core::db::migrations::run_migrations(&mut conn).unwrap();
    }

    let db = Database::open(&db_path).unwrap();
    assert_eq!(db.schema_version().unwrap(), 4);
    let fk_errors: i64 = db
        .conn()
        .query_row("SELECT COUNT(*) FROM pragma_foreign_key_check", [], |r| {
            r.get(0)
        })
        .unwrap();
    assert_eq!(fk_errors, 0, "migration v4 must pass PRAGMA foreign_key_check");
    let qc: String = db
        .conn()
        .query_row("PRAGMA quick_check", [], |r| r.get(0))
        .unwrap();
    assert_eq!(qc, "ok");

    // Verify legacy row survived intact AND new 'bundle' kind is accepted by CHECK constraint.
    let kept: i64 = db
        .conn()
        .query_row("SELECT COUNT(*) FROM file_entries WHERE original_filename = 'keep.png'", [], |r| r.get(0))
        .unwrap();
    assert_eq!(kept, 1);

    let bundle_id = Uuid::now_v7();
    db.conn()
        .execute(
            "INSERT INTO items (id, kind, status, title, summary, body_text, pinned, metadata_json, created_at, updated_at)
             VALUES (?1, 'bundle', 'archived', 'MyPack', '', '', 0, '{}', 200, 200)",
            [bundle_id.to_string()],
        )
        .expect("items.kind CHECK must allow 'bundle'");
}

#[test]
fn downloads_watcher_waits_for_recursive_dir_quiescence_and_blocks_temp_files() {
    let root = tempdir().unwrap();
    let cfg = test_config(root.path());
    let pack = cfg.paths.downloads_dir.join("BlushySpicy_2026");
    std::fs::create_dir_all(&pack).unwrap();
    std::fs::write(pack.join("a.png"), b"1234").unwrap();
    std::fs::write(pack.join("b.part"), b"in-progress").unwrap();

    let wcfg = WatchConfig::from_casier_config(&cfg)
        .with_quiet_window(Duration::from_secs(2))
        .with_dir_quiet_window(Duration::from_secs(25));
    let mut watcher = DownloadsWatcher::new(&wcfg).unwrap();
    let t0 = Instant::now();
    assert_eq!(watcher.initial_scan(t0).unwrap(), 0, "dir with .part must not stabilize");

    // Remove .part and re-scan -> starts 25s quiescence clock.
    std::fs::remove_file(pack.join("b.part")).unwrap();
    assert_eq!(watcher.initial_scan(t0).unwrap(), 1);
    assert_eq!(watcher.poll_stabilized(t0 + Duration::from_secs(10)), []);
    let emitted = watcher.poll_stabilized(t0 + Duration::from_secs(26));
    assert_eq!(emitted.len(), 1);
    assert_eq!(emitted[0].path, pack);
    assert!(emitted[0].is_dir);
}

#[test]
fn bundle_ingest_move_proc_defer_undo_and_reconciler_isolation() {
    let root = tempdir().unwrap();
    let cfg = test_config(root.path());
    let mut db = Database::open(&cfg.paths.db_path).unwrap();
    let guard = Arc::new(SelfWriteGuard::default());

    let app_dir = cfg.paths.downloads_dir.join("calcite-linux-x64");
    std::fs::create_dir_all(&app_dir).unwrap();
    let bin = app_dir.join("calcite");
    std::fs::write(&bin, b"\x7fELF\x02\x01\x01\x00").unwrap();
    std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();

    let scan = scan_bundle_metadata(&app_dir).unwrap();
    assert_eq!(scan.archetype, BundleArchetype::AppGame);
    assert!(is_bundle_manifest_hash(&scan.manifest_hash));

    // Hold cwd inside app_dir with a child process -> Trava 2 (/proc) must DEFER move cleanly!
    let mut child = Command::new("sleep")
        .arg("5")
        .current_dir(&app_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    std::thread::sleep(Duration::from_millis(50));

    let resp = OrganizerService::ingest_path(&mut db, &cfg, &guard, &app_dir, true, false).unwrap();
    assert_eq!(resp.item.item.kind, ItemKind::Bundle);
    assert_eq!(resp.item.bundle_archetype, Some(BundleArchetype::AppGame));
    assert!(app_dir.is_dir(), "bundle must NOT move while held by active process");

    let _ = child.kill();
    let _ = child.wait();

    // Once process exits, moving proceeds atomically preserving exact folder name + Recentes symlink!
    let moved = OrganizerService::ingest_path(&mut db, &cfg, &guard, &app_dir, true, false).unwrap();
    let dst = cfg.paths.library_dir.join("Apps & Games/calcite-linux-x64");
    assert_eq!(moved.item.item.status, ItemStatus::Archived);
    assert!(!app_dir.exists());
    assert!(dst.is_dir());
    assert!(dst.join("calcite").is_file());
    let sym_path = moved
        .item
        .file
        .as_ref()
        .unwrap()
        .recent_symlink_path
        .clone()
        .expect("Recentes symlink for bundle");
    assert!(std::fs::symlink_metadata(&sym_path).unwrap().file_type().is_symlink());

    // Trava 4: LibraryReconciler must IGNORE files nested inside tracked bundle dir.
    let wcfg = WatchConfig::from_casier_config(&cfg);
    let mut reconciler = LibraryReconciler::new(&wcfg, guard.clone());
    let nested_outcome = reconciler
        .handle_event(&mut db, ReconcileEvent::Arrived(dst.join("calcite")), Instant::now())
        .unwrap();
    assert!(matches!(
        nested_outcome,
        casier_core::watch::ReconcileOutcome::Ignored { reason: "inside_bundle", .. }
    ));

    // Undo restores the entire folder intact back to Downloads and removes Recentes symlink!
    let undo = OrganizerService::undo(
        &mut db,
        &cfg,
        &guard,
        &UndoRequest {
            batch_id: None,
            item_id: Some(moved.item.item.id),
            last: false,
        },
    )
    .unwrap();
    assert!(undo.reverted_ops >= 1);
    assert!(app_dir.is_dir());
    assert!(app_dir.join("calcite").is_file());
    assert!(!dst.exists());
    assert!(std::fs::symlink_metadata(&sym_path).is_err());

    let restored = items::get(db.conn(), moved.item.item.id).unwrap().unwrap();
    assert_eq!(restored.status, ItemStatus::NeedsReview);
    let f = files::get(db.conn(), moved.item.item.id).unwrap().unwrap();
    assert_eq!(f.current_path, app_dir.to_string_lossy());
}

#[test]
fn retriage_supports_bundle_missing_summary_and_exposes_vlm_job_status() {
    use casier_protocol::domain::JobStatus;

    let dir = tempdir().unwrap();
    let mut cfg = test_config(dir.path());
    cfg.ai_gpu.enabled = false;
    let guard = SelfWriteGuard::new(Duration::from_secs(60));
    let mut db = Database::open(&cfg.paths.db_path).unwrap();

    let pack_dir = cfg.paths.downloads_dir.join("KittewTest");
    std::fs::create_dir_all(&pack_dir).unwrap();
    std::fs::write(pack_dir.join("a.png"), b"not-a-real-png").unwrap();
    std::fs::write(pack_dir.join("b.jpg"), b"not-a-real-jpg").unwrap();

    let ingested = OrganizerService::ingest_path(&mut db, &cfg, &guard, &pack_dir, true, false)
        .unwrap();
    let id = ingested.item.item.id;
    assert_eq!(ingested.item.item.kind, ItemKind::Bundle);
    assert_eq!(ingested.item.item.status, ItemStatus::Archived);
    assert_eq!(ingested.item.vlm_job_status, None);

    // Enqueue retriage restricted to bundles missing summary.
    let resp = OrganizerService::enqueue_retriage_filtered(
        &mut db,
        None,
        Some("bundle"),
        true,
        50,
        1_700_000_000,
    )
    .unwrap();
    assert_eq!(resp.enqueued, 1);
    assert_eq!(resp.item_ids, vec![id]);

    let detail_queued =
        casier_core::fs::pipeline::build_item_detail(db.conn(), id)
            .unwrap()
            .unwrap();
    assert_eq!(detail_queued.vlm_job_status, Some(JobStatus::Queued));

    // Persisting VLM triage keeps bundle archived and preserves original folder name.
    let triaged = OrganizerService::persist_vlm_triage(
        &mut db,
        &cfg,
        id,
        "art-packs-collections",
        Some("should-not-rename-bundle"),
        "Anime illustration pack with two images.",
        &["anime".to_owned(), "illustration".to_owned()],
        0.96,
        1_700_000_050,
    )
    .unwrap();
    assert_eq!(triaged.item.status, ItemStatus::Archived);
    assert_eq!(triaged.file.as_ref().unwrap().suggested_filename, None);
    assert_eq!(triaged.item.summary, "Anime illustration pack with two images.");
    assert_eq!(triaged.tags.len(), 2);

    // Once summary exists, `--kind bundle --missing-summary` skips it.
    let resp_after = OrganizerService::enqueue_retriage_filtered(
        &mut db,
        None,
        Some("bundle"),
        true,
        50,
        1_700_000_060,
    )
    .unwrap();
    assert_eq!(resp_after.enqueued, 0);
}

#[test]
fn retriage_on_archived_file_keeps_archived_and_clears_cooling_until() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let guard = SelfWriteGuard::new(Duration::from_secs(60));
    let mut db = Database::open(&cfg.paths.db_path).unwrap();

    let img_path = cfg.paths.downloads_dir.join("mirror-selfie.png");
    std::fs::write(&img_path, b"fake-png-bytes").unwrap();
    let ingested = OrganizerService::ingest_path(&mut db, &cfg, &guard, &img_path, false, false)
        .unwrap();
    let id = ingested.item.item.id;

    // Move into library so item is archived (status = Archived, archived_at = Some).
    let archived = OrganizerService::move_item(
        &mut db,
        &cfg,
        &guard,
        id,
        "art-packs-collections",
        None,
        false,
    )
    .unwrap();
    assert_eq!(archived.item.item.status, ItemStatus::Archived);
    assert!(archived.item.file.as_ref().unwrap().archived_at.is_some());

    // Simulate a VLM retriage on the already-archived image (both high and low confidence).
    let high = OrganizerService::persist_vlm_triage(
        &mut db,
        &cfg,
        id,
        "projects",
        Some("should-not-overwrite"),
        "Updated AI description.",
        &["portrait".to_owned(), "selfie".to_owned()],
        0.99,
        1_700_000_100,
    )
    .unwrap();
    assert_eq!(high.item.status, ItemStatus::Archived);
    assert_eq!(high.item.category_slug.as_deref(), Some("projects"));
    assert_eq!(high.item.summary, "Updated AI description.");
    assert_eq!(high.file.as_ref().unwrap().cooling_until, None);
    assert_eq!(high.file.as_ref().unwrap().suggested_filename, None);

    let low = OrganizerService::persist_vlm_triage(
        &mut db,
        &cfg,
        id,
        "apps-games",
        Some("still-no-rename"),
        "Low confidence retriage.",
        &["selfie".to_owned()],
        0.42,
        1_700_000_200,
    )
    .unwrap();
    assert_eq!(low.item.status, ItemStatus::Archived);
    assert_eq!(low.file.as_ref().unwrap().cooling_until, None);
    assert_eq!(low.file.as_ref().unwrap().suggested_filename, None);
}
