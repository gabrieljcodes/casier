use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use casier_core::Database;
use casier_core::db::repos::{files, items, tags};
use casier_core::fs::guard::SelfWriteGuard;
use casier_core::fs::inspect::inspect_file;
use casier_core::watch::{
    DownloadsWatcher, LibraryReconciler, ReconcileEvent, ReconcileOutcome, WatchConfig,
};
use casier_protocol::config::CasierConfig;
use casier_protocol::domain::{FileEntry, Item, ItemKind, ItemStatus, TagSource};
use notify::Event;
use notify::event::{CreateKind, ModifyKind, RemoveKind, RenameMode};
use tempfile::TempDir;
use uuid::Uuid;

struct TestDirs {
    root: TempDir,
    downloads: PathBuf,
    recent: PathBuf,
    library: PathBuf,
}

fn setup_dirs() -> TestDirs {
    let root = TempDir::new().expect("create temp dir");
    let downloads = root.path().join("Downloads");
    let recent = downloads.join("Recentes");
    let library = root.path().join("Biblioteca");
    std::fs::create_dir_all(&recent).expect("create Recentes dir");
    std::fs::create_dir_all(&library).expect("create library dir");
    TestDirs {
        root,
        downloads,
        recent,
        library,
    }
}

fn watch_config(dirs: &TestDirs, quiet_window: Duration, removal_grace: Duration) -> WatchConfig {
    WatchConfig {
        downloads_dir: dirs.downloads.clone(),
        watch_dirs: Vec::new(),
        library_dir: dirs.library.clone(),
        recent_symlinks_dir: dirs.recent.clone(),
        ignored_subdirs: Vec::new(),
        ignore_globs: vec![
            ".*".to_owned(),
            "*.part".to_owned(),
            "*.crdownload".to_owned(),
            "*.tmp".to_owned(),
            "*.partial".to_owned(),
            "*.download".to_owned(),
        ],
        quiet_window,
        removal_grace,
    }
}

fn seed_archived_file(
    db: &mut Database,
    file_path: &Path,
    recent_symlink: Option<&Path>,
    title: &str,
    summary: &str,
    tag_slugs: &[&str],
) -> (Uuid, FileEntry) {
    let inspected = inspect_file(file_path).expect("inspect file");
    let item_id = Uuid::now_v7();
    let now_unix = 1_700_000_000;

    let item = Item {
        id: item_id,
        kind: ItemKind::File,
        status: ItemStatus::Archived,
        title: title.to_owned(),
        summary: summary.to_owned(),
        body_text: "body text".to_owned(),
        origin_url: Some("https://example.org/paper.pdf".to_owned()),
        referrer_url: None,
        origin_domain: Some("example.org".to_owned()),
        category_slug: Some("documents-pdfs".to_owned()),
        ai_confidence: Some(0.93),
        pinned: false,
        mirror_md_path: None,
        metadata_json: serde_json::json!({ "source": "test" }),
        created_at: now_unix,
        updated_at: now_unix,
    };

    let entry = FileEntry {
        item_id,
        group_id: None,
        is_sidecar_of: None,
        original_filename: inspected.original_filename,
        suggested_filename: Some("renamed-paper.pdf".to_owned()),
        current_path: file_path.to_string_lossy().into_owned(),
        recent_symlink_path: recent_symlink.map(|p| p.to_string_lossy().into_owned()),
        mirror_md_path: None,
        mime_type: inspected.mime_type,
        ext: inspected.ext,
        size_bytes: i64::try_from(inspected.size_bytes).expect("size fits i64"),
        blake3: Some(inspected.blake3),
        phash: None,
        dev_id: i64::try_from(inspected.dev_id).ok(),
        inode: i64::try_from(inspected.inode).ok(),
        thumb_key: None,
        cooling_until: None,
        archived_at: Some(now_unix),
    };

    db.with_immediate_transaction(|tx| {
        items::insert(tx, &item)?;
        files::upsert(tx, &entry)?;
        for slug in tag_slugs {
            tags::attach(tx, item_id, slug, TagSource::Vlm)?;
        }
        Ok(())
    })
    .expect("seed archived file");

    (item_id, entry)
}

#[test]
fn part_file_ignored_then_renamed_to_pdf_emits_once_after_quiet_window() {
    let dirs = setup_dirs();
    let cfg = watch_config(&dirs, Duration::from_secs(3), Duration::from_millis(500));
    let mut watcher = DownloadsWatcher::new(&cfg).expect("create watcher");
    let t0 = Instant::now();

    let part_path = dirs.downloads.join("paper.pdf.part");
    let pdf_path = dirs.downloads.join("paper.pdf");
    std::fs::write(&part_path, b"partial-bytes").expect("write .part");

    let create_part =
        Event::new(notify::EventKind::Create(CreateKind::File)).add_path(part_path.clone());
    watcher.handle_notify_event(&create_part, t0);
    assert_eq!(watcher.pending_count(), 0);
    assert_eq!(
        watcher.poll_stabilized(t0 + Duration::from_secs(10)),
        Vec::new()
    );

    // Finalize download by renaming .part -> .pdf.
    std::fs::rename(&part_path, &pdf_path).expect("rename to .pdf");
    let t1 = t0 + Duration::from_secs(1);
    let rename_event = Event::new(notify::EventKind::Modify(ModifyKind::Name(
        RenameMode::Both,
    )))
    .add_path(part_path)
    .add_path(pdf_path.clone());
    watcher.handle_notify_event(&rename_event, t1);
    assert_eq!(watcher.pending_count(), 1);

    // Not stabilized before quiet_window elapses.
    assert_eq!(
        watcher.poll_stabilized(t1 + Duration::from_millis(2999)),
        Vec::new()
    );

    // Emits once at quiet_window.
    let emitted = watcher.poll_stabilized(t1 + Duration::from_secs(3));
    assert_eq!(emitted.len(), 1);
    assert_eq!(emitted[0].path, pdf_path);
    assert_eq!(watcher.pending_count(), 0);

    // Redundant notify events for the unchanged file must not re-emit it.
    let dup_event = Event::new(notify::EventKind::Create(CreateKind::File)).add_path(pdf_path);
    watcher.handle_notify_event(&dup_event, t1 + Duration::from_secs(4));
    assert_eq!(watcher.pending_count(), 0);
    assert_eq!(
        watcher.poll_stabilized(t1 + Duration::from_secs(10)),
        Vec::new()
    );
}

#[test]
fn subdirectories_recentes_symlinks_and_temp_files_are_strictly_ignored() {
    let dirs = setup_dirs();
    let cfg = watch_config(&dirs, Duration::from_secs(2), Duration::from_millis(500));
    let mut watcher = DownloadsWatcher::new(&cfg).expect("create watcher");
    let t0 = Instant::now();

    let subdir = dirs.downloads.join("nested");
    std::fs::create_dir_all(&subdir).expect("create subdir");
    let nested_file = subdir.join("secret.pdf");
    std::fs::write(&nested_file, b"nested").expect("write nested file");

    let recent_file = dirs.recent.join("recent.pdf");
    std::fs::write(&recent_file, b"recent").expect("write recent file");

    let dotfile = dirs.downloads.join(".hidden.pdf");
    std::fs::write(&dotfile, b"hidden").expect("write dotfile");

    for ext in ["crdownload", "tmp", "partial", "download"] {
        let p = dirs.downloads.join(format!("item.{ext}"));
        std::fs::write(&p, b"temp").expect("write temp file");
    }

    let target = dirs.library.join("real.pdf");
    std::fs::write(&target, b"real").expect("write target");
    let link_in_downloads = dirs.downloads.join("shortcut.pdf");
    symlink(&target, &link_in_downloads).expect("create symlink");

    // Also include one valid top-level file to verify selective acceptance.
    let valid_file = dirs.downloads.join("valid.pdf");
    std::fs::write(&valid_file, b"valid").expect("write valid file");

    let count = watcher.initial_scan(t0).expect("initial scan");
    assert_eq!(count, 1);

    // Direct notify events for nested/recent/symlink paths must still be ignored.
    for ignored in [
        &nested_file,
        &recent_file,
        &link_in_downloads,
        &subdir,
        &dotfile,
    ] {
        let ev = Event::new(notify::EventKind::Create(CreateKind::Any)).add_path(ignored.clone());
        watcher.handle_notify_event(&ev, t0);
    }
    assert_eq!(watcher.pending_count(), 1);

    let emitted = watcher.poll_stabilized(t0 + Duration::from_secs(5));
    assert_eq!(emitted.len(), 1);
    assert_eq!(emitted[0].path, valid_file);
}

#[test]
fn size_or_mtime_change_resets_stabilization_window() {
    let dirs = setup_dirs();
    let cfg = watch_config(&dirs, Duration::from_secs(3), Duration::from_millis(500));
    let mut watcher = DownloadsWatcher::new(&cfg).expect("create watcher");
    let t0 = Instant::now();

    let file_path = dirs.downloads.join("growing.bin");
    std::fs::write(&file_path, b"chunk-1").expect("write initial chunk");

    let create_ev =
        Event::new(notify::EventKind::Create(CreateKind::File)).add_path(file_path.clone());
    watcher.handle_notify_event(&create_ev, t0);

    // Mutate file size at t0 + 2s; polling detects signature change and resets deadline.
    let t2 = t0 + Duration::from_secs(2);
    std::fs::write(&file_path, b"chunk-1-chunk-2").expect("grow file");
    assert_eq!(watcher.poll_stabilized(t2), Vec::new());

    // Original deadline (t0 + 3s) and t2 + 2.9s must NOT emit yet.
    assert_eq!(
        watcher.poll_stabilized(t0 + Duration::from_secs(3)),
        Vec::new()
    );
    assert_eq!(
        watcher.poll_stabilized(t2 + Duration::from_millis(2999)),
        Vec::new()
    );

    // Stabilizes only after a full quiet_window from the last change (t2 + 3s).
    let emitted = watcher.poll_stabilized(t2 + Duration::from_secs(3));
    assert_eq!(emitted.len(), 1);
    assert_eq!(emitted[0].path, file_path);
}

#[test]
fn external_move_in_library_reconciled_by_dev_inode_and_retargets_symlink() {
    let dirs = setup_dirs();
    let mut db = Database::in_memory().expect("open memory db");
    let guard = Arc::new(SelfWriteGuard::new(Duration::from_secs(5)));
    let cfg = watch_config(&dirs, Duration::from_secs(3), Duration::from_millis(500));
    let mut reconciler = LibraryReconciler::new(&cfg, Arc::clone(&guard));

    let old_dir = dirs.library.join("PDFs");
    let new_dir = dirs.library.join("Research");
    std::fs::create_dir_all(&old_dir).expect("create old dir");
    std::fs::create_dir_all(&new_dir).expect("create new dir");

    let old_path = old_dir.join("paper.pdf");
    std::fs::write(&old_path, b"%PDF-1.7 unique inode test").expect("write pdf");
    let recent_link = dirs.recent.join("paper.pdf");
    symlink(&old_path, &recent_link).expect("create recent symlink");

    let (item_id, _entry) = seed_archived_file(
        &mut db,
        &old_path,
        Some(&recent_link),
        "Systems Paper",
        "AI-generated concise summary",
        &["systems", "paper"],
    );

    let new_path = new_dir.join("systems-paper.pdf");
    std::fs::rename(&old_path, &new_path).expect("external rename");

    let t0 = Instant::now();
    // Simulate Remove(old) arriving before Create(new) to ensure grace window prevents Missing.
    let remove_outcome = reconciler
        .handle_event(&mut db, ReconcileEvent::Removed(old_path.clone()), t0)
        .expect("handle remove");
    assert!(matches!(
        remove_outcome,
        ReconcileOutcome::RemovalQueued { .. }
    ));

    let outcome = reconciler
        .handle_event(
            &mut db,
            ReconcileEvent::Arrived(new_path.clone()),
            t0 + Duration::from_millis(50),
        )
        .expect("handle arrived");
    assert_eq!(
        outcome,
        ReconcileOutcome::Relocated {
            item_id,
            old_path,
            new_path: new_path.clone(),
            matched_by: "dev_inode",
            symlink_retargeted: true,
        }
    );

    // Pending removal was cancelled; flushing later must not mark the item Missing.
    let flushed = reconciler
        .flush_pending_removals(&mut db, t0 + Duration::from_secs(10), 1_700_000_050)
        .expect("flush removals");
    assert_eq!(flushed, Vec::new());

    let updated_entry = files::get(db.conn(), item_id)
        .expect("query file")
        .expect("file exists");
    assert_eq!(updated_entry.current_path, new_path.to_string_lossy());
    assert_eq!(
        std::fs::read_link(&recent_link).expect("read symlink"),
        new_path
    );

    // AI metadata, title, status, and tags are preserved untouched.
    let updated_item = items::get(db.conn(), item_id)
        .expect("query item")
        .expect("item exists");
    assert_eq!(updated_item.status, ItemStatus::Archived);
    assert_eq!(updated_item.title, "Systems Paper");
    assert_eq!(updated_item.summary, "AI-generated concise summary");
    assert_eq!(updated_item.ai_confidence, Some(0.93));
    let item_tags: Vec<String> = tags::list_for_item(db.conn(), item_id)
        .expect("list tags")
        .into_iter()
        .map(|t| t.slug)
        .collect();
    assert_eq!(item_tags, vec!["paper", "systems"]);
}

#[test]
fn external_cross_inode_copy_and_remove_reconciled_via_blake3_fallback() {
    let dirs = setup_dirs();
    let mut db = Database::in_memory().expect("open memory db");
    let guard = Arc::new(SelfWriteGuard::new(Duration::from_secs(5)));
    let cfg = watch_config(&dirs, Duration::from_secs(3), Duration::from_millis(500));
    let mut reconciler = LibraryReconciler::new(&cfg, Arc::clone(&guard));

    let old_path = dirs.library.join("report.pdf");
    let payload = b"%PDF-1.7 cross-inode payload for blake3 fallback";
    std::fs::write(&old_path, payload).expect("write original");
    let recent_link = dirs.recent.join("report.pdf");
    symlink(&old_path, &recent_link).expect("create symlink");

    let (item_id, original_entry) = seed_archived_file(
        &mut db,
        &old_path,
        Some(&recent_link),
        "Quarterly Report",
        "Preserved summary",
        &["finance"],
    );

    // Copy to a new file (distinct inode) while original still exists: must NOT steal record.
    let new_path = dirs.library.join("archive").join("report-copy.pdf");
    std::fs::create_dir_all(new_path.parent().expect("parent")).expect("create archive dir");
    std::fs::write(&new_path, payload).expect("write copy");
    let new_meta = inspect_file(&new_path).expect("inspect copy");
    assert_ne!(
        i64::try_from(new_meta.inode).ok(),
        original_entry.inode,
        "copy must have a distinct inode"
    );

    let t0 = Instant::now();
    let live_copy_outcome = reconciler
        .handle_event(&mut db, ReconcileEvent::Arrived(new_path.clone()), t0)
        .expect("handle live copy");
    assert!(matches!(
        live_copy_outcome,
        ReconcileOutcome::Ignored {
            reason: "untracked",
            ..
        }
    ));

    // Remove the old path to complete cross-FS move semantics, then notify arrival.
    std::fs::remove_file(&old_path).expect("remove original");
    let outcome = reconciler
        .handle_event(
            &mut db,
            ReconcileEvent::Arrived(new_path.clone()),
            t0 + Duration::from_millis(50),
        )
        .expect("handle cross-inode arrival");

    assert_eq!(
        outcome,
        ReconcileOutcome::Relocated {
            item_id,
            old_path,
            new_path: new_path.clone(),
            matched_by: "blake3",
            symlink_retargeted: true,
        }
    );

    let updated = files::get(db.conn(), item_id)
        .expect("query file")
        .expect("file exists");
    assert_eq!(updated.current_path, new_path.to_string_lossy());
    assert_eq!(updated.inode, i64::try_from(new_meta.inode).ok());
    assert_eq!(
        std::fs::read_link(&recent_link).expect("read symlink"),
        new_path
    );
    let item = items::get(db.conn(), item_id)
        .expect("query item")
        .expect("item exists");
    assert_eq!(item.status, ItemStatus::Archived);
    assert_eq!(item.summary, "Preserved summary");
}

#[test]
fn self_write_guard_suppresses_path_and_inode_events_during_and_after_op() {
    let dirs = setup_dirs();
    let mut db = Database::in_memory().expect("open memory db");
    let guard = Arc::new(SelfWriteGuard::new(Duration::from_secs(5)));
    let cfg = watch_config(&dirs, Duration::from_secs(3), Duration::from_millis(500));
    let mut reconciler = LibraryReconciler::new(&cfg, Arc::clone(&guard));

    let old_path = dirs.library.join("self-old.pdf");
    std::fs::write(&old_path, b"self-move content").expect("write original");
    let (item_id, _entry) = seed_archived_file(
        &mut db,
        &old_path,
        None,
        "Self Managed",
        "Managed by casierd",
        &[],
    );
    let inspected = inspect_file(&old_path).expect("inspect file");
    let new_path = dirs.library.join("self-new.pdf");

    // Register self-initiated move (both path and inode), execute move, then drop op guard.
    let op = guard.begin_op(
        [old_path.clone(), new_path.clone()],
        [(inspected.dev_id, inspected.inode)],
    );
    std::fs::rename(&old_path, &new_path).expect("rename file");
    let t0 = Instant::now();

    let during_active = reconciler
        .handle_event(
            &mut db,
            ReconcileEvent::Renamed {
                from: old_path.clone(),
                to: new_path.clone(),
            },
            t0,
        )
        .expect("handle active self-move");
    assert!(matches!(
        during_active,
        ReconcileOutcome::Ignored {
            reason: "self_write_path",
            ..
        }
    ));
    drop(op);

    // Even after op drops (within TTL), path and inode events stay suppressed.
    let after_drop_path = reconciler
        .handle_event(&mut db, ReconcileEvent::Arrived(new_path.clone()), t0)
        .expect("handle ttl path");
    assert!(matches!(
        after_drop_path,
        ReconcileOutcome::Ignored {
            reason: "self_write_path",
            ..
        }
    ));

    // Distinct unguarded path sharing the same suppressed inode (hardlink) is also ignored.
    let alias_path = dirs.library.join("self-alias.pdf");
    std::fs::hard_link(&new_path, &alias_path).expect("create hardlink");
    let after_drop_inode = reconciler
        .handle_event(&mut db, ReconcileEvent::Arrived(alias_path), t0)
        .expect("handle ttl inode");
    assert!(matches!(
        after_drop_inode,
        ReconcileOutcome::Ignored {
            reason: "self_write_inode",
            ..
        }
    ));

    // Self-remove is ignored as well.
    let remove_ev = reconciler
        .handle_event(&mut db, ReconcileEvent::Removed(old_path.clone()), t0)
        .expect("handle ttl remove");
    assert!(matches!(
        remove_ev,
        ReconcileOutcome::Ignored {
            reason: "self_write_path",
            ..
        }
    ));
    assert_eq!(reconciler.pending_removal_count(), 0);

    // DB remains untouched by the suppressed events.
    let stored = files::get(db.conn(), item_id)
        .expect("query file")
        .expect("file exists");
    assert_eq!(stored.current_path, old_path.to_string_lossy());
}

#[test]
fn external_deletion_marks_item_missing_only_after_grace_window() {
    let dirs = setup_dirs();
    let mut db = Database::in_memory().expect("open memory db");
    let guard = Arc::new(SelfWriteGuard::new(Duration::from_secs(5)));
    let cfg = watch_config(&dirs, Duration::from_secs(3), Duration::from_millis(500));
    let mut reconciler = LibraryReconciler::new(&cfg, Arc::clone(&guard));

    let file_path = dirs.library.join("deleted.pdf");
    std::fs::write(&file_path, b"to be deleted").expect("write file");
    let (item_id, _entry) = seed_archived_file(
        &mut db,
        &file_path,
        None,
        "Deleted File",
        "Will vanish",
        &[],
    );

    let t0 = Instant::now();
    std::fs::remove_file(&file_path).expect("delete file externally");

    let remove_ev =
        Event::new(notify::EventKind::Remove(RemoveKind::File)).add_path(file_path.clone());
    let outcomes = reconciler
        .handle_notify_event(&mut db, &remove_ev, t0)
        .expect("handle remove event");
    assert_eq!(
        outcomes,
        vec![ReconcileOutcome::RemovalQueued {
            path: file_path.clone()
        }]
    );

    // Before grace window expires: still Archived.
    let early = reconciler
        .flush_pending_removals(&mut db, t0 + Duration::from_millis(499), 1_700_000_010)
        .expect("early flush");
    assert_eq!(early, Vec::new());
    let item_early = items::get(db.conn(), item_id)
        .expect("query item")
        .expect("item exists");
    assert_eq!(item_early.status, ItemStatus::Archived);

    // Once grace window expires: marked Missing.
    let flushed = reconciler
        .flush_pending_removals(&mut db, t0 + Duration::from_millis(500), 1_700_000_011)
        .expect("grace flush");
    assert_eq!(
        flushed,
        vec![ReconcileOutcome::MarkedMissing {
            item_id,
            missing_path: file_path,
        }]
    );
    let item_missing = items::get(db.conn(), item_id)
        .expect("query item")
        .expect("item exists");
    assert_eq!(item_missing.status, ItemStatus::Missing);
}

#[test]
fn reconcile_full_scan_updates_moved_file_marks_deleted_and_skips_symlinks() {
    let dirs = setup_dirs();
    let mut db = Database::in_memory().expect("open memory db");
    let guard = Arc::new(SelfWriteGuard::new(Duration::from_secs(5)));
    let cfg = watch_config(&dirs, Duration::from_secs(3), Duration::from_millis(500));
    let mut reconciler = LibraryReconciler::new(&cfg, Arc::clone(&guard));

    let moved_old = dirs.library.join("moved-old.pdf");
    let moved_new = dirs.library.join("sub").join("moved-new.pdf");
    std::fs::create_dir_all(moved_new.parent().expect("parent")).expect("create sub");
    std::fs::write(&moved_old, b"moved file bytes").expect("write moved");
    let (moved_id, _) =
        seed_archived_file(&mut db, &moved_old, None, "Moved", "Moved summary", &[]);
    std::fs::rename(&moved_old, &moved_new).expect("move externally");

    let gone_path = dirs.library.join("gone.pdf");
    std::fs::write(&gone_path, b"gone file bytes").expect("write gone");
    let (gone_id, _) = seed_archived_file(&mut db, &gone_path, None, "Gone", "Gone summary", &[]);
    std::fs::remove_file(&gone_path).expect("remove gone");

    // Self-referential symlink directory inside library must not loop the scan.
    let loop_link = dirs.library.join("sub").join("loop");
    symlink(&dirs.library, &loop_link).expect("create symlink loop");

    let outcomes = reconciler
        .reconcile_full_scan(&mut db, 1_700_000_099)
        .expect("full scan");
    assert!(outcomes.contains(&ReconcileOutcome::Relocated {
        item_id: moved_id,
        old_path: moved_old,
        new_path: moved_new.clone(),
        matched_by: "dev_inode",
        symlink_retargeted: false,
    }));
    assert!(outcomes.contains(&ReconcileOutcome::MarkedMissing {
        item_id: gone_id,
        missing_path: gone_path,
    }));

    assert_eq!(
        files::get(db.conn(), moved_id)
            .expect("query moved")
            .expect("moved exists")
            .current_path,
        moved_new.to_string_lossy()
    );
    assert_eq!(
        items::get(db.conn(), gone_id)
            .expect("query gone")
            .expect("gone exists")
            .status,
        ItemStatus::Missing
    );
}

struct IgnoredSubdirFixture {
    dirs: TestDirs,
    library_alias: PathBuf,
    notes_dir: PathBuf,
    md_path: PathBuf,
    ics_path: PathBuf,
    mirror_payload: &'static [u8],
    reconciler: LibraryReconciler,
}

fn setup_ignored_subdirs_fixture() -> IgnoredSubdirFixture {
    let dirs = setup_dirs();
    let guard = Arc::new(SelfWriteGuard::new(Duration::from_secs(5)));

    // Nest both mirror directories inside `library_dir`, matching the default layout.
    let notes_dir = dirs.library.join("Notas & Links");
    let events_dir = dirs.library.join("Compromissos");
    let quarantine_dir = dirs.root.path().join("quarantine");
    let library_alias = dirs.root.path().join("library-alias");
    symlink(&dirs.library, &library_alias).expect("create symlink alias to library");

    // Deliberately build WatchConfig via from_casier_config BEFORE mirror dirs exist on disk
    // to verify canonical ancestor matching as well.
    let mut casier_cfg = CasierConfig::default();
    casier_cfg.paths.downloads_dir.clone_from(&dirs.downloads);
    casier_cfg.paths.library_dir.clone_from(&library_alias);
    casier_cfg
        .paths
        .recent_symlinks_dir
        .clone_from(&dirs.recent);
    casier_cfg.paths.notes_mirror_dir.clone_from(&notes_dir);
    casier_cfg.paths.events_ics_dir.clone_from(&events_dir);
    casier_cfg.paths.quarantine_dir.clone_from(&quarantine_dir);

    let cfg = WatchConfig::from_casier_config(&casier_cfg);
    assert_eq!(
        cfg.ignored_subdirs,
        vec![notes_dir.clone(), events_dir.clone(), quarantine_dir]
    );

    let reconciler = LibraryReconciler::new(&cfg, Arc::clone(&guard));

    // Create mirror directories and files inside them after constructing the reconciler.
    std::fs::create_dir_all(&notes_dir).expect("create notes mirror dir");
    std::fs::create_dir_all(&events_dir).expect("create events ics dir");
    let mirror_payload = b"---\nid: test\n---\n# Mirror Note\n";
    let md_path = notes_dir.join("note__abcd1234.md");
    let ics_path = events_dir.join("event.ics");
    std::fs::write(&md_path, mirror_payload).expect("write mirror md");
    std::fs::write(&ics_path, b"BEGIN:VCALENDAR\r\nEND:VCALENDAR\r\n").expect("write ics");

    IgnoredSubdirFixture {
        dirs,
        library_alias,
        notes_dir,
        md_path,
        ics_path,
        mirror_payload,
        reconciler,
    }
}

#[test]
fn ignored_subdirs_exclude_live_events_for_notes_mirror_and_events_ics() {
    let mut fix = setup_ignored_subdirs_fixture();
    let mut db = Database::in_memory().expect("open memory db");
    let md_renamed = fix.notes_dir.join("note__abcd1234-v2.md");
    let alias_md_path = fix
        .library_alias
        .join("Notas & Links")
        .join("note__abcd1234.md");
    let alias_ics_path = fix.library_alias.join("Compromissos").join("event.ics");

    // Seed a vanished library item sharing the exact BLAKE3 bytes of `md_path` so we prove
    // mirror files never falsely relocate tracked items.
    let ghost_path = fix.dirs.library.join("original-note.md");
    std::fs::write(&ghost_path, fix.mirror_payload).expect("write ghost");
    let (ghost_id, _) =
        seed_archived_file(&mut db, &ghost_path, None, "Ghost", "Ghost summary", &[]);
    std::fs::remove_file(&ghost_path).expect("remove ghost");

    let t0 = Instant::now();
    for ev in [
        ReconcileEvent::Arrived(fix.md_path.clone()),
        ReconcileEvent::Arrived(alias_md_path),
        ReconcileEvent::Renamed {
            from: fix.md_path.clone(),
            to: md_renamed.clone(),
        },
        ReconcileEvent::Removed(md_renamed),
        ReconcileEvent::Arrived(fix.ics_path.clone()),
        ReconcileEvent::Arrived(alias_ics_path.clone()),
        ReconcileEvent::Removed(alias_ics_path),
        ReconcileEvent::Renamed {
            from: fix.dirs.library.join("outside.pdf"),
            to: fix.md_path.clone(),
        },
    ] {
        let outcome = fix
            .reconciler
            .handle_event(&mut db, ev, t0)
            .expect("handle ignored subdir event");
        assert!(
            matches!(
                outcome,
                ReconcileOutcome::Ignored {
                    reason: "ignored_subdir",
                    ..
                }
            ),
            "expected ignored_subdir outcome, got {outcome:?}"
        );
    }

    let modify_ev = Event::new(notify::EventKind::Modify(ModifyKind::Data(
        notify::event::DataChange::Content,
    )))
    .add_path(fix.md_path.clone());
    assert_eq!(
        fix.reconciler
            .handle_notify_event(&mut db, &modify_ev, t0)
            .expect("handle modify event"),
        Vec::new()
    );
    assert_eq!(fix.reconciler.pending_removal_count(), 0);
    assert_eq!(
        files::get(db.conn(), ghost_id)
            .expect("query ghost")
            .expect("ghost exists")
            .current_path,
        ghost_path.to_string_lossy()
    );
}

#[test]
fn ignored_subdirs_are_excluded_from_reconcile_full_scan() {
    let mut fix = setup_ignored_subdirs_fixture();
    let mut db = Database::in_memory().expect("open memory db");

    let ghost_path = fix.dirs.library.join("original-note.md");
    std::fs::write(&ghost_path, fix.mirror_payload).expect("write ghost");
    let (ghost_id, _) =
        seed_archived_file(&mut db, &ghost_path, None, "Ghost", "Ghost summary", &[]);

    // Seed a vanished record directly inside notes_mirror_dir and confirm full_scan ignores it.
    let stale_mirror_file = fix.notes_dir.join("stale.md");
    std::fs::write(&stale_mirror_file, b"stale mirror").expect("write stale mirror");
    let (stale_mirror_id, _) = seed_archived_file(
        &mut db,
        &stale_mirror_file,
        None,
        "Stale Mirror",
        "Should be ignored",
        &[],
    );

    // Seed a normal library move alongside the ignored subdirs to ensure real work still runs.
    // Keep ghost_path and stale_mirror_file alive until moved_old is created so tmpfs cannot
    // reuse their inode numbers for moved_old.
    let moved_old = fix.dirs.library.join("normal-old.pdf");
    let moved_new = fix.dirs.library.join("Docs").join("normal-new.pdf");
    std::fs::create_dir_all(moved_new.parent().expect("parent")).expect("create Docs");
    std::fs::write(&moved_old, b"%PDF-1.7 normal file").expect("write normal");
    let (moved_id, _) =
        seed_archived_file(&mut db, &moved_old, None, "Normal", "Normal summary", &[]);

    std::fs::remove_file(&ghost_path).expect("remove ghost");
    std::fs::remove_file(&stale_mirror_file).expect("remove stale mirror");
    std::fs::rename(&moved_old, &moved_new).expect("move normal file");

    let outcomes = fix
        .reconciler
        .reconcile_full_scan(&mut db, 1_700_000_123)
        .expect("full scan with ignored subdirs");

    assert!(outcomes.iter().any(|o| matches!(
        o,
        ReconcileOutcome::Relocated { item_id, .. } if *item_id == moved_id
    )));
    assert!(outcomes.iter().any(|o| matches!(
        o,
        ReconcileOutcome::MarkedMissing { item_id, .. } if *item_id == ghost_id
    )));
    assert!(
        !outcomes.iter().any(|o| matches!(
            o,
            ReconcileOutcome::MarkedMissing { item_id, .. } if *item_id == stale_mirror_id
        )),
        "ignored_subdirs entry must never be marked missing: {outcomes:?}"
    );
    assert_eq!(
        items::get(db.conn(), stale_mirror_id)
            .expect("query stale mirror")
            .expect("stale mirror exists")
            .status,
        ItemStatus::Archived
    );
    assert_eq!(
        files::get(db.conn(), ghost_id)
            .expect("query ghost")
            .expect("ghost exists")
            .current_path,
        ghost_path.to_string_lossy()
    );
}

#[test]
fn multi_watch_dirs_respects_mode_and_safety_exclusions() {
    use casier_protocol::config::{WatchDirConfig, WatchMode};

    let dirs = setup_dirs();
    let code_dir = dirs.root.path().join("code");
    let nested_ok = code_dir.join("project");
    let nested_git = code_dir.join("project/.git");
    let nested_modules = code_dir.join("project/node_modules");
    let nested_venv = code_dir.join("project/.venv");
    let nested_dist = code_dir.join("project/dist");
    std::fs::create_dir_all(&nested_ok).expect("mkdir project");
    std::fs::create_dir_all(&nested_git).expect("mkdir .git");
    std::fs::create_dir_all(&nested_modules).expect("mkdir node_modules");
    std::fs::create_dir_all(&nested_venv).expect("mkdir .venv");
    std::fs::create_dir_all(&nested_dist).expect("mkdir dist");

    let dl_file = dirs.downloads.join("photo.png");
    let code_file = nested_ok.join("notes.md");
    let env_file = nested_ok.join(".env");
    let env_example = nested_ok.join(".env.example");
    let pem_file = nested_ok.join("cert.pem");
    let git_file = nested_git.join("config");
    let mod_file = nested_modules.join("pkg.js");
    let venv_file = nested_venv.join("pyvenv.cfg");
    let dist_file = nested_dist.join("bundle.js");
    let sym_file = nested_ok.join("link.md");

    for f in [
        &dl_file,
        &code_file,
        &env_file,
        &env_example,
        &pem_file,
        &git_file,
        &mod_file,
        &venv_file,
        &dist_file,
    ] {
        std::fs::write(f, b"hello").expect("write test file");
    }
    symlink(&code_file, &sym_file).expect("create symlink");

    let mut cfg = watch_config(&dirs, Duration::from_secs(2), Duration::from_secs(1));
    cfg.watch_dirs = vec![
        WatchDirConfig {
            path: dirs.downloads.clone(),
            mode: WatchMode::Organize,
            recursive: false,
            ignore_globs: Vec::new(),
        },
        WatchDirConfig {
            path: code_dir.clone(),
            mode: WatchMode::IndexOnly,
            recursive: true,
            ignore_globs: Vec::new(),
        },
    ];

    let mut watcher = DownloadsWatcher::new(&cfg).expect("create multi watcher");
    let t0 = Instant::now();
    let count = watcher.initial_scan(t0).expect("initial scan");
    assert_eq!(count, 2, "expected only photo.png and notes.md (got {count})");

    let ready = watcher.poll_stabilized(t0 + Duration::from_secs(3));
    assert_eq!(ready.len(), 2);

    let dl_ev = ready.iter().find(|r| r.path == dl_file).expect("dl file");
    assert_eq!(dl_ev.mode, WatchMode::Organize);

    let code_ev = ready.iter().find(|r| r.path == code_file).expect("code file");
    assert_eq!(code_ev.mode, WatchMode::IndexOnly);

    assert!(!ready.iter().any(|r| r.path == env_file));
    assert!(!ready.iter().any(|r| r.path == pem_file));
    assert!(!ready.iter().any(|r| r.path == git_file));
    assert!(!ready.iter().any(|r| r.path == mod_file));
    assert!(!ready.iter().any(|r| r.path == venv_file));
    assert!(!ready.iter().any(|r| r.path == dist_file));
    assert!(!ready.iter().any(|r| r.path == sym_file));
}
