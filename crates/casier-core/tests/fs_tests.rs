use std::os::unix::fs::symlink;
use std::path::Path;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use casier_core::db::repos::{files, items, ledger};
use casier_core::fs::{
    OrganizerService, SelfWriteGuard, atomic_move_no_replace, build_safe_filename,
    copy_cross_fs_no_replace, create_or_retarget_recent_symlink, extract_origin_domain,
    find_primary_for_sidecar, gc_recent_symlinks, group_sidecars_in_dir, hash_file_blake3,
    inspect_file, is_generic_filename, is_ignored_path, is_sidecar_ext, redact_url,
    resolve_non_colliding_path, retarget_existing_symlink, sanitize_stem, validate_within_root,
};
use casier_core::{CoreError, Database};
use casier_protocol::api::UndoRequest;
use casier_protocol::config::CasierConfig;
use casier_protocol::domain::{ItemStatus, LedgerOpKind};
use tempfile::tempdir;

fn test_config(root: &Path) -> CasierConfig {
    let mut cfg = CasierConfig::default();
    cfg.paths.downloads_dir = root.join("Downloads");
    cfg.paths.library_dir = root.join("Biblioteca");
    cfg.paths.recent_symlinks_dir = root.join("Downloads").join("Recentes");
    cfg.paths.quarantine_dir = root.join("quarantine");
    cfg.paths.notes_mirror_dir = root.join("Biblioteca").join("Notas");
    cfg.paths.events_ics_dir = root.join("Biblioteca").join("Compromissos");
    cfg.paths.db_path = root.join("casier.db");
    cfg.paths.cache_dir = root.join("cache");
    cfg.paths.models_dir = root.join("models");
    cfg.organizer.cooling_period_secs = 600;
    std::fs::create_dir_all(&cfg.paths.downloads_dir).unwrap();
    std::fs::create_dir_all(&cfg.paths.library_dir).unwrap();
    std::fs::create_dir_all(&cfg.paths.recent_symlinks_dir).unwrap();
    std::fs::create_dir_all(&cfg.paths.quarantine_dir).unwrap();
    cfg
}

#[test]
fn naming_detects_generics_sanitizes_stems_and_rejects_traversal() {
    for generic in [
        "image.png",
        "image (3).png",
        "download (4).pdf",
        "Screenshot_20261219_120000.png",
        "Pasted image 20261219.png",
        "Captura de tela 2026.png",
        "550e8400-e29b-41d4-a716-446655440000.jpg",
        "a3f9c2d1e4b567890123abcd.png",
        "1703001234567.png",
    ] {
        assert!(is_generic_filename(generic), "expected generic: {generic}");
    }

    for descriptive in [
        "rust-atomics-and-locks-mara-bos.pdf",
        "quarterly-report-2025.xlsx",
        "ref_woman_black_hair.png",
        "architecture_overview.md",
    ] {
        assert!(
            !is_generic_filename(descriptive),
            "expected descriptive: {descriptive}"
        );
    }

    assert_eq!(sanitize_stem("../../../etc/passwd"), "passwd");
    assert_eq!(sanitize_stem(".hidden..file\x07!"), "hidden_file");
    assert_eq!(sanitize_stem("..."), "unnamed");
    assert_eq!(sanitize_stem(&"a".repeat(120)).len(), 80);
    assert_eq!(
        build_safe_filename("Referência Final", Some(".PDF")),
        "referencia_final.pdf"
    );

    let dir = tempdir().unwrap();
    let root = dir.path().join("library");
    let outside = dir.path().join("outside");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::create_dir_all(&outside).unwrap();

    let ok = validate_within_root(&root.join("Videos/clip.mp4"), &root).unwrap();
    assert!(ok.starts_with(std::fs::canonicalize(&root).unwrap()));

    assert!(matches!(
        validate_within_root(&root.join("../outside/escape.txt"), &root),
        Err(CoreError::SecurityViolation(_))
    ));
    assert!(matches!(
        validate_within_root(&outside.join("escape.txt"), &root),
        Err(CoreError::SecurityViolation(_))
    ));

    // Symlink pointing outside root must be rejected.
    let link = root.join("sneaky_dir");
    symlink(&outside, &link).unwrap();
    assert!(matches!(
        validate_within_root(&link.join("escape.txt"), &root),
        Err(CoreError::SecurityViolation(_))
    ));
}

#[test]
fn inspect_detects_mime_blake3_and_redacts_xattr_urls() {
    let redacted = redact_url(
        "https://user:pass@www.example.com/file.pdf?page=2&X-Amz-Signature=deadbeef&token=abc&expires=999&Signature=xyz&auth=1&sig=2&key=3&access_token=4#top",
    )
    .unwrap();
    assert_eq!(redacted, "https://www.example.com/file.pdf?page=2#top");
    assert_eq!(
        extract_origin_domain(&redacted).as_deref(),
        Some("example.com")
    );
    assert_eq!(
        redact_url("https://cdn.example.org/a.png?X-Amz-Algorithm=AWS4&token=secret").as_deref(),
        Some("https://cdn.example.org/a.png")
    );

    let dir = tempdir().unwrap();
    let png_path = dir.path().join("sample.bin");
    // Valid PNG magic header + payload.
    let png_bytes = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01";
    std::fs::write(&png_path, png_bytes).unwrap();
    let _ = xattr::set(
        &png_path,
        "user.xdg.origin.url",
        b"https://www.artstation.com/assets/ref.png?X-Amz-Signature=secret&ok=1",
    );

    let insp = inspect_file(&png_path).unwrap();
    assert_eq!(insp.mime_type.as_deref(), Some("image/png"));
    assert_eq!(insp.size_bytes, u64::try_from(png_bytes.len()).unwrap());
    assert_eq!(insp.blake3, hash_file_blake3(&png_path).unwrap());
    if xattr::get(&png_path, "user.xdg.origin.url")
        .ok()
        .flatten()
        .is_some()
    {
        assert_eq!(
            insp.origin_url.as_deref(),
            Some("https://www.artstation.com/assets/ref.png?ok=1")
        );
        assert_eq!(insp.origin_domain.as_deref(), Some("artstation.com"));
    }

    // Extension fallback for plain-text/code files.
    let md_path = dir.path().join("notes.md");
    std::fs::write(&md_path, "# hello\n").unwrap();
    assert_eq!(
        inspect_file(&md_path).unwrap().mime_type.as_deref(),
        Some("text/markdown")
    );
}

#[test]
fn atomic_move_refuses_overwrite_and_cross_fs_copy_verifies_blake3() {
    let dir = tempdir().unwrap();
    let guard = SelfWriteGuard::new(Duration::from_millis(50));
    let root = dir.path().join("lib");
    std::fs::create_dir_all(&root).unwrap();

    let src = dir.path().join("a.txt");
    let dst = root.join("a.txt");
    std::fs::write(&src, b"source payload").unwrap();
    std::fs::write(&dst, b"existing target").unwrap();

    // renameat2(RENAME_NOREPLACE) must never silently overwrite.
    assert!(matches!(
        atomic_move_no_replace(&src, &dst, &root, None, &guard),
        Err(CoreError::AlreadyExists(_))
    ));
    assert_eq!(std::fs::read(&dst).unwrap(), b"existing target");
    assert_eq!(std::fs::read(&src).unwrap(), b"source payload");

    // Cross-FS copy rejects wrong expected BLAKE3 and cleans up temp file.
    let dst2 = root.join("b.txt");
    assert!(matches!(
        copy_cross_fs_no_replace(&src, &dst2, &root, Some("0000"), &guard),
        Err(CoreError::Validation(_))
    ));
    assert!(!dst2.exists());
    assert!(src.exists());
    let leftover_tmps: Vec<_> = std::fs::read_dir(&root)
        .unwrap()
        .filter_map(Result::ok)
        .filter(|e| e.file_name().to_string_lossy().starts_with(".casier-tmp-"))
        .collect();
    assert_eq!(leftover_tmps.len(), 0);

    // Cross-FS copy succeeds with valid expected BLAKE3.
    let expected = hash_file_blake3(&src).unwrap();
    let res = copy_cross_fs_no_replace(&src, &dst2, &root, Some(&expected), &guard).unwrap();
    assert!(res.used_cross_fs_copy);
    assert_eq!(res.blake3_verified, expected);
    assert!(!src.exists());
    assert_eq!(std::fs::read(&dst2).unwrap(), b"source payload");
    assert!(guard.should_ignore_path(&dst2));
}

#[test]
fn symlinks_resolve_collisions_and_gc_never_removes_regular_files() {
    let dir = tempdir().unwrap();
    let guard = SelfWriteGuard::default();
    let recent = dir.path().join("Recentes");
    let lib = dir.path().join("lib");
    std::fs::create_dir_all(&recent).unwrap();
    std::fs::create_dir_all(&lib).unwrap();

    let t1 = lib.join("file1.png");
    let t2 = lib.join("file2.png");
    let t3 = lib.join("file3.png");
    std::fs::write(&t1, b"one").unwrap();
    std::fs::write(&t2, b"two").unwrap();
    std::fs::write(&t3, b"three").unwrap();

    let s1 = create_or_retarget_recent_symlink(&recent, &t1, "poster.png", "abcdef123456", &guard)
        .unwrap();
    assert!(!s1.reused);
    assert_eq!(s1.symlink_path.file_name().unwrap(), "poster.png");

    // Same target reuses existing symlink.
    let s1_again =
        create_or_retarget_recent_symlink(&recent, &t1, "poster.png", "abcdef123456", &guard)
            .unwrap();
    assert!(s1_again.reused);
    assert_eq!(s1_again.symlink_path, s1.symlink_path);

    // Collision with different target appends __<blake3[..8]>.
    let s2 = create_or_retarget_recent_symlink(&recent, &t2, "poster.png", "deadbeef9999", &guard)
        .unwrap();
    assert!(!s2.reused);
    assert_eq!(s2.symlink_path.file_name().unwrap(), "poster__deadbeef.png");

    // Second collision with same hash prefix appends _2.
    let s3 = create_or_retarget_recent_symlink(&recent, &t3, "poster.png", "deadbeef9999", &guard)
        .unwrap();
    assert_eq!(
        s3.symlink_path.file_name().unwrap(),
        "poster__deadbeef_2.png"
    );

    // Retarget s1 -> t2.
    assert!(retarget_existing_symlink(&s1.symlink_path, &t2, &guard).unwrap());
    assert_eq!(std::fs::read_link(&s1.symlink_path).unwrap(), t2);

    // Drop a regular file and a broken symlink into Recentes.
    let regular = recent.join("keep-me.txt");
    std::fs::write(&regular, b"precious").unwrap();
    let broken = recent.join("dangling.png");
    symlink(lib.join("gone.png"), &broken).unwrap();

    let now_secs = i64::try_from(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs(),
    )
    .unwrap();

    // GC removes broken symlink and enforces max_symlinks=1, skipping regular file.
    let stats = gc_recent_symlinks(&recent, 7, 1, now_secs, &guard).unwrap();
    assert_eq!(stats.removed_broken, 1);
    assert_eq!(stats.removed_overflow, 2);
    assert_eq!(stats.skipped_non_symlinks, 1);
    assert!(regular.exists());
    assert!(!broken.exists());
    // Target files untouched.
    assert!(t1.exists() && t2.exists() && t3.exists());
    // Passing far future now removes remaining symlink by TTL, still keeping regular file.
    let ttl_stats = gc_recent_symlinks(&recent, 7, 10, now_secs + 10 * 86_400, &guard).unwrap();
    assert_eq!(ttl_stats.removed_expired, 1);
    assert!(regular.exists());
}

#[test]
fn sidecars_group_move_and_undo_in_single_batch() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let guard = SelfWriteGuard::default();
    let mut db = Database::in_memory().unwrap();

    assert!(is_sidecar_ext(".SRT"));
    assert!(!is_sidecar_ext(".mp4"));

    let video = cfg.paths.downloads_dir.join("demo.mp4");
    let srt = cfg.paths.downloads_dir.join("demo.en.srt");
    std::fs::write(&video, b"video bytes").unwrap();
    std::fs::write(&srt, b"1\n00:00:01,000 --> 00:00:02,000\nhello\n").unwrap();

    assert_eq!(group_sidecars_in_dir(&video).unwrap(), vec![srt.clone()]);
    assert_eq!(find_primary_for_sidecar(&srt).unwrap(), Some(video.clone()));
    assert!(is_ignored_path(
        &cfg.paths.downloads_dir.join("subdir/nested.mp4"),
        &cfg
    ));
    assert!(is_ignored_path(
        &cfg.paths.recent_symlinks_dir.join("demo.mp4"),
        &cfg
    ));

    let resp = OrganizerService::ingest_path(&mut db, &cfg, &guard, &video, true, false).unwrap();
    assert_eq!(resp.item.item.status, ItemStatus::Archived);
    let primary_id = resp.item.item.id;
    let moved_video = std::path::PathBuf::from(&resp.item.file.unwrap().current_path);
    let expected_srt = moved_video.with_file_name("demo.en.srt");
    assert!(moved_video.exists());
    assert!(expected_srt.exists());
    assert!(!video.exists() && !srt.exists());

    // Primary, sidecar, and Recentes symlink share one batch_id.
    let batch_id = ledger::last_active_batch(db.conn()).unwrap().unwrap();
    let ops = ledger::list_by_batch(db.conn(), batch_id).unwrap();
    assert_eq!(ops.len(), 3);

    // Undo restores both video and sidecar and removes symlink.
    let undone = OrganizerService::undo(
        &mut db,
        &cfg,
        &guard,
        &UndoRequest {
            batch_id: Some(batch_id),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(undone.reverted_ops, 3);
    assert!(video.exists() && srt.exists());
    assert!(!moved_video.exists() && !expected_srt.exists());
    assert_eq!(
        items::get(db.conn(), primary_id).unwrap().unwrap().status,
        ItemStatus::NeedsReview
    );
}

#[test]
fn duplicate_blake3_quarantines_points_recent_symlink_to_canonical_and_undoes() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let guard = SelfWriteGuard::default();
    let mut db = Database::in_memory().unwrap();

    let payload = b"%PDF-1.7 identical content bytes";
    let first = cfg.paths.downloads_dir.join("paper.pdf");
    std::fs::write(&first, payload).unwrap();
    let canon_resp =
        OrganizerService::ingest_path(&mut db, &cfg, &guard, &first, true, false).unwrap();
    let canon_id = canon_resp.item.item.id;
    let canon_path = std::path::PathBuf::from(&canon_resp.item.file.unwrap().current_path);
    assert!(canon_path.exists());

    // Second file with identical content is quarantined after cooling (immediate with now=true).
    let dup = cfg.paths.downloads_dir.join("paper-copy.pdf");
    std::fs::write(&dup, payload).unwrap();
    let dup_resp = OrganizerService::ingest_path(&mut db, &cfg, &guard, &dup, true, false).unwrap();
    assert_eq!(dup_resp.duplicate_of, Some(canon_id));
    assert_eq!(dup_resp.item.item.status, ItemStatus::Duplicate);
    assert!(!dup.exists());

    let dup_file = dup_resp.item.file.unwrap();
    let q_path = std::path::PathBuf::from(&dup_file.current_path);
    assert!(q_path.starts_with(&cfg.paths.quarantine_dir));
    assert_eq!(std::fs::read(&q_path).unwrap(), payload);

    // Recentes symlink for duplicate points to the CANONICAL file.
    let dup_symlink = std::path::PathBuf::from(dup_file.recent_symlink_path.unwrap());
    assert_eq!(std::fs::read_link(&dup_symlink).unwrap(), canon_path);

    let batch_id = ledger::last_active_batch(db.conn()).unwrap().unwrap();
    let ops = ledger::list_by_batch(db.conn(), batch_id).unwrap();
    assert!(
        ops.iter()
            .any(|op| op.op_kind == LedgerOpKind::QuarantineMove)
    );

    // Undo restores duplicate byte-for-byte without touching canonical file.
    OrganizerService::undo(
        &mut db,
        &cfg,
        &guard,
        &UndoRequest {
            last: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(dup.exists());
    assert_eq!(std::fs::read(&dup).unwrap(), payload);
    assert!(canon_path.exists());
    assert!(!q_path.exists());
    assert!(
        files::get(db.conn(), dup_resp.item.item.id)
            .unwrap()
            .unwrap()
            .recent_symlink_path
            .is_none()
    );
}

#[test]
fn dry_run_cooling_due_and_manual_move_record_feedback() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let guard = SelfWriteGuard::default();
    let mut db = Database::in_memory().unwrap();

    let doc = cfg.paths.downloads_dir.join("report.pdf");
    std::fs::write(&doc, b"%PDF-1.7 report").unwrap();
    let ingested =
        OrganizerService::ingest_path(&mut db, &cfg, &guard, &doc, false, false).unwrap();
    assert_eq!(ingested.item.item.status, ItemStatus::Cooling);
    assert!(doc.exists());

    // Dry-run plans move without touching disk.
    let plan = OrganizerService::plan_dry_run(&db, &cfg).unwrap();
    assert_eq!(plan.actions.len(), 1);
    assert_eq!(plan.actions[0].action, LedgerOpKind::MoveRename);
    assert!(doc.exists());

    // Not due yet at current time.
    let cooling_until = ingested.item.file.unwrap().cooling_until.unwrap();
    assert_eq!(
        OrganizerService::process_cooling_due(&mut db, &cfg, &guard, cooling_until - 1)
            .unwrap()
            .len(),
        0
    );

    // Due once cooling_until elapses.
    let moved =
        OrganizerService::process_cooling_due(&mut db, &cfg, &guard, cooling_until).unwrap();
    assert_eq!(moved.len(), 1);
    assert!(!doc.exists());
    let archived_path =
        std::path::PathBuf::from(&moved[0].item.file.as_ref().unwrap().current_path);
    assert!(archived_path.exists());

    // Manual override move logs UserOverride and routing_feedback.
    let overridden = OrganizerService::move_item(
        &mut db,
        &cfg,
        &guard,
        ingested.item.item.id,
        "code-assets",
        Some("renamed-report"),
        true,
    )
    .unwrap();
    assert!(
        overridden
            .moved
            .iter()
            .any(|op| op.op_kind == LedgerOpKind::UserOverride)
    );
    let new_path = std::path::PathBuf::from(&overridden.item.file.unwrap().current_path);
    assert_eq!(new_path.file_name().unwrap(), "renamed-report.pdf");
    assert!(new_path.exists());
    let fb = casier_core::db::repos::feedback::list_recent(db.conn(), 5).unwrap();
    assert_eq!(fb.len(), 1);
    assert_eq!(fb[0].chosen_category, "code-assets");
    assert_eq!(fb[0].predicted_category.as_deref(), Some("documents-pdfs"));
}

#[test]
fn ingest_enqueues_ocr_and_embed_only_for_eligible_non_duplicates() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let guard = SelfWriteGuard::default();
    let mut db = Database::in_memory().unwrap();

    // PDF gets CpuExtract + CpuOcr + CpuEmbed.
    let pdf = cfg.paths.downloads_dir.join("notes.pdf");
    std::fs::write(&pdf, b"%PDF-1.7 unique bytes").unwrap();
    let pdf_resp =
        OrganizerService::ingest_path(&mut db, &cfg, &guard, &pdf, false, false).unwrap();
    let pdf_id = pdf_resp.item.item.id;
    assert!(
        casier_core::db::repos::jobs::get_by_item_and_kind(
            db.conn(),
            pdf_id,
            casier_protocol::domain::JobKind::CpuExtract
        )
        .unwrap()
        .is_some()
    );
    assert!(
        casier_core::db::repos::jobs::get_by_item_and_kind(
            db.conn(),
            pdf_id,
            casier_protocol::domain::JobKind::CpuOcr
        )
        .unwrap()
        .is_some()
    );
    assert!(
        casier_core::db::repos::jobs::get_by_item_and_kind(
            db.conn(),
            pdf_id,
            casier_protocol::domain::JobKind::CpuEmbed
        )
        .unwrap()
        .is_some()
    );

    // Exact duplicate skips CpuOcr and CpuEmbed.
    let dup = cfg.paths.downloads_dir.join("notes-dup.pdf");
    std::fs::write(&dup, b"%PDF-1.7 unique bytes").unwrap();
    let dup_resp =
        OrganizerService::ingest_path(&mut db, &cfg, &guard, &dup, false, false).unwrap();
    let dup_id = dup_resp.item.item.id;
    assert!(
        casier_core::db::repos::jobs::get_by_item_and_kind(
            db.conn(),
            dup_id,
            casier_protocol::domain::JobKind::CpuExtract
        )
        .unwrap()
        .is_some()
    );
    assert!(
        casier_core::db::repos::jobs::get_by_item_and_kind(
            db.conn(),
            dup_id,
            casier_protocol::domain::JobKind::CpuOcr
        )
        .unwrap()
        .is_none()
    );
    assert!(
        casier_core::db::repos::jobs::get_by_item_and_kind(
            db.conn(),
            dup_id,
            casier_protocol::domain::JobKind::CpuEmbed
        )
        .unwrap()
        .is_none()
    );

    // Non-image, non-PDF (.rs) skips CpuOcr, gets CpuExtract + CpuEmbed.
    let code = cfg.paths.downloads_dir.join("lib.rs");
    std::fs::write(&code, b"pub fn hi() {}\n").unwrap();
    let code_resp =
        OrganizerService::ingest_path(&mut db, &cfg, &guard, &code, false, false).unwrap();
    let code_id = code_resp.item.item.id;
    assert!(
        casier_core::db::repos::jobs::get_by_item_and_kind(
            db.conn(),
            code_id,
            casier_protocol::domain::JobKind::CpuOcr
        )
        .unwrap()
        .is_none()
    );
    assert!(
        casier_core::db::repos::jobs::get_by_item_and_kind(
            db.conn(),
            code_id,
            casier_protocol::domain::JobKind::CpuEmbed
        )
        .unwrap()
        .is_some()
    );
}

#[test]
fn persist_vlm_triage_handles_confidence_thresholds_and_pins() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let guard = SelfWriteGuard::default();
    let mut db = Database::in_memory().unwrap();

    // Non-deterministic .png starts as QueuedVlm.
    let high_path = cfg.paths.downloads_dir.join("image.png");
    std::fs::write(&high_path, b"\x89PNG\r\n\x1a\nhigh").unwrap();
    let high =
        OrganizerService::ingest_path(&mut db, &cfg, &guard, &high_path, false, false).unwrap();
    let high_id = high.item.item.id;
    assert_eq!(high.item.item.status, ItemStatus::QueuedVlm);

    let triaged = OrganizerService::persist_vlm_triage(
        &mut db,
        &cfg,
        high_id,
        "references-visual",
        Some("ref_black_hair_portrait.png"),
        "Portrait lighting study",
        &["Black Hair".to_owned(), "concept-art".to_owned()],
        0.92,
        1_000,
    )
    .unwrap();
    assert_eq!(triaged.item.status, ItemStatus::Cooling);
    assert_eq!(
        triaged.item.category_slug.as_deref(),
        Some("references-visual")
    );
    assert_eq!(
        triaged.file.as_ref().unwrap().suggested_filename.as_deref(),
        Some("ref_black_hair_portrait.png")
    );
    assert_eq!(
        triaged.file.as_ref().unwrap().cooling_until,
        Some(1_000 + 600)
    );
    assert_eq!(triaged.tags.len(), 2);
    // VLM summary & tags are indexed into FTS5 immediately.
    let fts_hits = casier_core::search_fts(
        db.conn(),
        &casier_core::FtsSearchParams {
            query: "portrait concept art".to_owned(),
            limit: 5,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(fts_hits.len(), 1);
    assert_eq!(fts_hits[0].item_id, high_id);

    // Low confidence transitions to NeedsReview without cooling deadline.
    let low_path = cfg.paths.downloads_dir.join("unclear.png");
    std::fs::write(&low_path, b"\x89PNG\r\n\x1a\nlow").unwrap();
    let low =
        OrganizerService::ingest_path(&mut db, &cfg, &guard, &low_path, false, false).unwrap();
    let low_triaged = OrganizerService::persist_vlm_triage(
        &mut db,
        &cfg,
        low.item.item.id,
        "references-visual",
        None,
        "Ambiguous sketch",
        &[],
        0.35,
        1_000,
    )
    .unwrap();
    assert_eq!(low_triaged.item.status, ItemStatus::NeedsReview);
    assert_eq!(low_triaged.file.unwrap().cooling_until, None);

    // Pinned item preserves status while updating metadata/tags.
    items::set_pin(db.conn(), low.item.item.id, true, 1_010).unwrap();
    let pinned_triaged = OrganizerService::persist_vlm_triage(
        &mut db,
        &cfg,
        low.item.item.id,
        "code-assets",
        None,
        "Pinned override",
        &["pinned-tag".to_owned()],
        0.99,
        1_020,
    )
    .unwrap();
    assert!(pinned_triaged.item.pinned);
    assert_eq!(pinned_triaged.item.status, ItemStatus::NeedsReview);
    assert_eq!(pinned_triaged.item.summary, "Pinned override");
}

#[test]
fn move_item_with_feedback_embed_persists_vector() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let guard = SelfWriteGuard::default();
    let mut db = Database::in_memory().unwrap();

    let path = cfg.paths.downloads_dir.join("ref.png");
    std::fs::write(&path, b"\x89PNG\r\n\x1a\nref").unwrap();
    let ingested =
        OrganizerService::ingest_path(&mut db, &cfg, &guard, &path, false, false).unwrap();
    let item_id = ingested.item.item.id;
    OrganizerService::persist_vlm_triage(
        &mut db,
        &cfg,
        item_id,
        "references-visual",
        None,
        "Study",
        &[],
        0.9,
        1_000,
    )
    .unwrap();

    let emb = vec![1_u8, 2, 3, 4, 5, 6, 7, 8];
    OrganizerService::move_item_with_feedback_embed(
        &mut db,
        &cfg,
        &guard,
        item_id,
        "code-assets",
        Some("manual_override_stem"),
        true,
        Some(emb.clone()),
    )
    .unwrap();
    let fb = casier_core::db::repos::feedback::list_with_embeddings(db.conn(), 5).unwrap();
    assert_eq!(fb.len(), 1);
    assert_eq!(fb[0].embed_f16.as_deref(), Some(emb.as_slice()));
    assert_eq!(fb[0].chosen_category, "code-assets");
    assert_eq!(
        fb[0].predicted_category.as_deref(),
        Some("references-visual")
    );
}

#[test]
fn long_stems_over_80_bytes_resolve_collisions_without_infinite_loop() {
    let dir = tempdir().unwrap();
    let lib_dir = dir.path().join("lib");
    let recent_dir = dir.path().join("recent");
    std::fs::create_dir_all(&lib_dir).unwrap();
    let guard = SelfWriteGuard::default();

    // 140+ byte stem exceeding MAX_STEM_BYTES (80), simulating Instagram/Twitter story downloads.
    let long_stem = "marinaabtr-stories-4047282806319447023-20261207_223520_AQOLf0stuiIAv7OZLCKnN1vf6Ohjyln3P47vAS4rkP93SOULs5oC8bllHZDg4-85c8g1sSfvjS3djWBLq4GsgrO";
    let blake3 = "7a4e1ae361bb449ba527219d4dacdbbf";

    // 1) resolve_non_colliding_path: 3 collisions must terminate immediately with distinct paths.
    let p1 = resolve_non_colliding_path(&lib_dir, long_stem, Some("mp4"), blake3);
    std::fs::write(&p1, b"v1").unwrap();
    let p2 = resolve_non_colliding_path(&lib_dir, long_stem, Some("mp4"), blake3);
    assert_ne!(p2, p1);
    std::fs::write(&p2, b"v2").unwrap();
    let p3 = resolve_non_colliding_path(&lib_dir, long_stem, Some("mp4"), blake3);
    assert_ne!(p3, p1);
    assert_ne!(p3, p2);
    assert!(p3.file_name().unwrap().to_str().unwrap().contains("__7a4e1ae3_2.mp4"));

    // 2) create_or_retarget_recent_symlink: 3 collisions to distinct targets must terminate immediately.
    let long_name = format!("{long_stem}.mp4");
    let s1 = create_or_retarget_recent_symlink(&recent_dir, &p1, &long_name, blake3, &guard).unwrap();
    let s2 = create_or_retarget_recent_symlink(&recent_dir, &p2, &long_name, blake3, &guard).unwrap();
    let s3 = create_or_retarget_recent_symlink(&recent_dir, &p3, &long_name, blake3, &guard).unwrap();
    assert_ne!(s1.symlink_path, s2.symlink_path);
    assert_ne!(s2.symlink_path, s3.symlink_path);
    assert_ne!(s1.symlink_path, s3.symlink_path);
}

#[test]
fn cooling_due_marks_missing_source_and_continues_moving_valid_items() {
    let dir = tempdir().unwrap();
    let cfg = test_config(dir.path());
    let guard = SelfWriteGuard::default();
    let mut db = Database::in_memory().unwrap();

    let missing_path = cfg.paths.downloads_dir.join("vanished.pdf");
    let valid_path = cfg.paths.downloads_dir.join("kept.pdf");
    std::fs::write(&missing_path, b"%PDF-1.4 vanished").unwrap();
    std::fs::write(&valid_path, b"%PDF-1.4 kept").unwrap();

    let missing_item =
        OrganizerService::ingest_path(&mut db, &cfg, &guard, &missing_path, false, false)
            .unwrap()
            .item
            .item;
    let valid_item =
        OrganizerService::ingest_path(&mut db, &cfg, &guard, &valid_path, false, false)
            .unwrap()
            .item
            .item;

    // Make both items due immediately.
    let now = 2_000_000_000_i64;
    for id in [missing_item.id, valid_item.id] {
        let mut fe = casier_core::db::repos::files::get(db.conn(), id)
            .unwrap()
            .unwrap();
        fe.cooling_until = Some(now - 10);
        casier_core::db::repos::files::upsert(db.conn(), &fe).unwrap();
    }

    // Delete the first file out-of-band before cooling executes.
    std::fs::remove_file(&missing_path).unwrap();

    let moved = OrganizerService::process_cooling_due(&mut db, &cfg, &guard, now).unwrap();
    assert_eq!(moved.len(), 1);
    assert_eq!(moved[0].item.item.id, valid_item.id);
    assert_eq!(moved[0].item.item.status, ItemStatus::Archived);

    let refreshed_missing = casier_core::db::repos::items::get(db.conn(), missing_item.id)
        .unwrap()
        .unwrap();
    let refreshed_missing_file = casier_core::db::repos::files::get(db.conn(), missing_item.id)
        .unwrap()
        .unwrap();
    assert_eq!(refreshed_missing.status, ItemStatus::Missing);
    assert_eq!(refreshed_missing_file.cooling_until, None);
}
