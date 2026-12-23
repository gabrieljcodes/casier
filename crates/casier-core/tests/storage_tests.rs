use casier_core::db::repos::feedback::NewRoutingFeedback;
use casier_core::db::repos::items::ItemListFilter;
use casier_core::db::repos::jobs::EnqueueJob;
use casier_core::db::repos::ledger::NewLedgerOp;
use casier_core::db::repos::{
    events, feedback, files, items, jobs, ledger, relations, tags, vectors,
};
use casier_core::{CoreError, Database, FtsSearchParams, sanitize_fts_query, search_fts};
use casier_protocol::domain::{
    EventEntry, FileEntry, Item, ItemKind, ItemRelation, ItemStatus, JobKind, JobStatus,
    LedgerOpKind, RelationKind, TagSource, VectorRecord, VectorSpace,
};
use serde_json::json;
use tempfile::tempdir;
use uuid::Uuid;

fn make_item(kind: ItemKind, status: ItemStatus, title: &str, created_at: i64) -> Item {
    Item {
        id: Uuid::now_v7(),
        kind,
        status,
        title: title.to_owned(),
        summary: String::new(),
        body_text: String::new(),
        origin_url: None,
        referrer_url: None,
        origin_domain: None,
        category_slug: None,
        ai_confidence: None,
        pinned: false,
        metadata_json: json!({}),
        created_at,
        updated_at: created_at,
        mirror_md_path: None,
        transcript_source: None,
        transcript_lang: None,
    }
}

fn make_file_entry(item_id: Uuid, original_filename: &str, current_path: &str) -> FileEntry {
    FileEntry {
        item_id,
        group_id: None,
        is_sidecar_of: None,
        original_filename: original_filename.to_owned(),
        suggested_filename: None,
        current_path: current_path.to_owned(),
        recent_symlink_path: None,
        mirror_md_path: None,
        mime_type: Some("image/png".to_owned()),
        ext: Some("png".to_owned()),
        size_bytes: 1024,
        blake3: None,
        phash: None,
        dev_id: None,
        inode: None,
        thumb_key: None,
        cooling_until: None,
        archived_at: None,
    }
}

fn seed_cascade_graph(db: &mut Database, parent: &Item, sidecar: &Item, other: &Item) {
    db.with_transaction(|tx| {
        items::insert(tx, parent)?;
        items::insert(tx, sidecar)?;
        items::insert(tx, other)?;

        let parent_file = make_file_entry(parent.id, "parent.png", "/tmp/casier/parent.png");
        let mut sidecar_file = make_file_entry(sidecar.id, "parent.xmp", "/tmp/casier/parent.xmp");
        sidecar_file.is_sidecar_of = Some(parent.id);
        files::upsert(tx, &parent_file)?;
        files::upsert(tx, &sidecar_file)?;

        events::upsert(
            tx,
            &EventEntry {
                item_id: parent.id,
                dtstart_utc: 2_000,
                dtend_utc: Some(3_000),
                timezone: "America/Sao_Paulo".to_owned(),
                all_day: false,
                location: None,
                rrule: None,
                ics_path: None,
                reminded_at: None,
            },
        )?;

        tags::attach(tx, parent.id, "Concept Art", TagSource::Vlm)?;
        tags::attach(tx, other.id, "concept-art", TagSource::User)?;

        vectors::upsert(
            tx,
            &VectorRecord {
                item_id: parent.id,
                space: VectorSpace::VisualSiglip2,
                sub_index: 0,
                dims: 2,
                norm_f16: vec![1, 2, 3, 4],
                model_id: "siglip2-test".to_owned(),
            },
        )?;

        relations::upsert(
            tx,
            &ItemRelation {
                src_item_id: parent.id,
                dst_item_id: other.id,
                score: 0.91,
                relation: RelationKind::Semantic,
            },
        )?;

        jobs::enqueue(
            tx,
            &EnqueueJob {
                item_id: parent.id,
                kind: JobKind::GpuVlm,
                priority: 10,
                max_attempts: 3,
                run_after: 100,
            },
            100,
        )?;

        ledger::record(
            tx,
            &NewLedgerOp {
                batch_id: Uuid::now_v7(),
                item_id: parent.id,
                op_kind: LedgerOpKind::MoveRename,
                src_path: Some("/dl/parent.png".to_owned()),
                dst_path: Some("/lib/parent.png".to_owned()),
                symlink_path: None,
                blake3_verified: Some("abc123".to_owned()),
                created_at: 100,
            },
        )?;

        feedback::record(
            tx,
            &NewRoutingFeedback {
                item_id: Some(parent.id),
                original_filename: Some("parent.png".to_owned()),
                mime_type: Some("image/png".to_owned()),
                origin_domain: None,
                summary_snippet: None,
                predicted_category: Some("documents-pdfs".to_owned()),
                chosen_category: "references-visual".to_owned(),
                chosen_filename: Some("ref_parent.png".to_owned()),
                embed_f16: None,
                created_at: 100,
            },
        )?;

        items::delete(tx, parent.id)?;
        Ok(())
    })
    .expect("seed and delete");
}

#[test]
fn file_db_enables_wal_idempotent_migrations_and_cascade_delete() {
    let dir = tempdir().expect("tempdir");
    let db_path = dir.path().join("nested").join("casier.db");

    let mut db = Database::open(&db_path).expect("open db");
    assert_eq!(db.journal_mode().expect("journal mode"), "wal");
    assert!(db.foreign_keys_enabled().expect("foreign keys"));
    assert_eq!(db.schema_version().expect("schema version"), 3);

    // Re-running migrations and reopening is idempotent.
    assert_eq!(db.migrate().expect("re-migrate"), 3);
    drop(db);
    let mut db = Database::open(&db_path).expect("reopen db");
    assert_eq!(db.schema_version().expect("schema version after reopen"), 3);

    let parent = make_item(ItemKind::File, ItemStatus::Archived, "Parent Image", 100);
    let sidecar = make_item(ItemKind::File, ItemStatus::Archived, "Sidecar Notes", 101);
    let other = make_item(ItemKind::Note, ItemStatus::Archived, "Related Note", 102);
    seed_cascade_graph(&mut db, &parent, &sidecar, &other);

    assert!(items::get(db.conn(), parent.id).unwrap().is_none());
    assert!(files::get(db.conn(), parent.id).unwrap().is_none());
    assert!(events::get(db.conn(), parent.id).unwrap().is_none());
    assert_eq!(
        vectors::get_by_item_space(db.conn(), parent.id, VectorSpace::VisualSiglip2).unwrap(),
        [] as [VectorRecord; 0]
    );
    assert_eq!(
        relations::list_for_item(db.conn(), parent.id).unwrap(),
        [] as [ItemRelation; 0]
    );
    assert!(
        jobs::get_by_item_and_kind(db.conn(), parent.id, JobKind::GpuVlm)
            .unwrap()
            .is_none()
    );
    assert_eq!(
        ledger::list_by_item(db.conn(), parent.id).unwrap(),
        [] as [casier_protocol::domain::LedgerOp; 0]
    );

    // Sidecar remains with is_sidecar_of SET NULL.
    let kept_sidecar = files::get(db.conn(), sidecar.id).unwrap().unwrap();
    assert_eq!(kept_sidecar.is_sidecar_of, None);

    // Routing feedback remains with item_id SET NULL.
    let fb = feedback::list_recent(db.conn(), 10).unwrap();
    assert_eq!(fb.len(), 1);
    assert_eq!(fb[0].item_id, None);
    assert_eq!(fb[0].chosen_category, "references-visual");

    // Tag usage_count decremented from 2 to 1.
    let top_tags = tags::list_canonical_top(db.conn(), 10).unwrap();
    assert_eq!(top_tags.len(), 1);
    assert_eq!(top_tags[0].slug, "concept-art");
    assert_eq!(top_tags[0].usage_count, 1);

    // FTS row removed for deleted parent.
    let hits = search_fts(
        db.conn(),
        &FtsSearchParams {
            query: "Parent Image".to_owned(),
            limit: 10,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(hits, [] as [casier_core::FtsHit; 0]);

    // Deleting a non-existent item returns NotFound.
    assert!(matches!(
        items::delete(db.conn(), parent.id),
        Err(CoreError::NotFound(_))
    ));
}

fn seed_fts_fixture() -> (Database, Item, Item) {
    let mut db = Database::in_memory().expect("in_memory");

    let mut title_hit = make_item(
        ItemKind::File,
        ItemStatus::Archived,
        "Referência de Ilustração",
        100,
    );
    title_hit.category_slug = Some("references-visual".to_owned());
    title_hit.origin_domain = Some("behance.net".to_owned());
    "Estudo para personagem".clone_into(&mut title_hit.summary);

    let mut body_hit = make_item(ItemKind::Note, ItemStatus::Archived, "Anotação Geral", 101);
    body_hit.category_slug = Some("notes".to_owned());
    "Contém referencia de ilustracao apenas no corpo, além de foo:bar e c++ e video-code"
        .clone_into(&mut body_hit.body_text);

    db.with_transaction(|tx| {
        items::insert(tx, &title_hit)?;
        items::insert(tx, &body_hit)?;
        files::upsert(
            tx,
            &make_file_entry(
                title_hit.id,
                "video-code_ref.png",
                "/lib/video-code_ref.png",
            ),
        )?;
        tags::attach(tx, title_hit.id, "video-code", TagSource::Rule)?;
        Ok(())
    })
    .unwrap();

    (db, title_hit, body_hit)
}

#[test]
fn fts5_supports_ptbr_diacritics_weights_and_filters() {
    let (db, title_hit, body_hit) = seed_fts_fixture();

    // Diacritic-insensitive PT-BR search ranks title hit above body hit.
    let hits = search_fts(
        db.conn(),
        &FtsSearchParams {
            query: "referencia ilustracao".to_owned(),
            limit: 10,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].item_id, title_hit.id);
    assert_eq!(hits[1].item_id, body_hit.id);
    assert!(hits[0].score >= hits[1].score);

    // Filter by kind and tag.
    let filtered = search_fts(
        db.conn(),
        &FtsSearchParams {
            query: "referencia".to_owned(),
            kind: Some(ItemKind::File),
            status: Some(ItemStatus::Archived),
            category_slug: Some("references-visual".to_owned()),
            tag: Some("video-code".to_owned()),
            limit: 10,
        },
    )
    .unwrap();
    assert_eq!(filtered.len(), 1);
    assert_eq!(filtered[0].item_id, title_hit.id);
}

#[test]
fn fts5_sanitizes_tricky_queries_and_punctuation() {
    let (db, _title_hit, body_hit) = seed_fts_fixture();

    // Tricky FTS5 inputs must never fail to parse.
    for raw in [
        "video-code",
        "\"unclosed",
        "foo:bar",
        "c++",
        "AND OR NOT NEAR",
        "(parens) * ^title:secret",
    ] {
        let res = search_fts(
            db.conn(),
            &FtsSearchParams {
                query: raw.to_owned(),
                limit: 10,
                ..Default::default()
            },
        );
        assert!(res.is_ok(), "query {raw:?} failed: {res:?}");
    }

    // Punctuation-only query yields None and empty hits.
    assert_eq!(sanitize_fts_query("\"\" : () --- +++"), None);
    let empty_hits = search_fts(
        db.conn(),
        &FtsSearchParams {
            query: "--- !!! ???".to_owned(),
            limit: 10,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(empty_hits, [] as [casier_core::FtsHit; 0]);

    // Punctuated body tokens still locate matching records.
    let vc_hits = search_fts(
        db.conn(),
        &FtsSearchParams {
            query: "video-code".to_owned(),
            limit: 10,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(vc_hits.len(), 2);

    let foo_hits = search_fts(
        db.conn(),
        &FtsSearchParams {
            query: "foo:bar".to_owned(),
            limit: 10,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(foo_hits.len(), 1);
    assert_eq!(foo_hits[0].item_id, body_hit.id);
}

#[test]
fn tags_normalize_track_usage_count_and_sync_fts() {
    let mut db = Database::in_memory().unwrap();
    let item1 = make_item(ItemKind::Note, ItemStatus::Archived, "Note One", 10);
    let item2 = make_item(ItemKind::Note, ItemStatus::Archived, "Note Two", 20);

    db.with_transaction(|tx| {
        items::insert(tx, &item1)?;
        items::insert(tx, &item2)?;
        Ok(())
    })
    .unwrap();

    assert_eq!(
        tags::normalize_slug("Cabelo Preto!").unwrap(),
        "cabelo-preto"
    );
    assert_eq!(
        tags::normalize_slug("  Referência / Ilustração__01 ").unwrap(),
        "referencia-ilustracao-01"
    );
    assert!(matches!(
        tags::normalize_slug("!!!"),
        Err(CoreError::InvalidInput(_))
    ));

    let t1 = tags::attach(db.conn(), item1.id, "Black Hair", TagSource::Vlm).unwrap();
    assert_eq!(t1.slug, "black-hair");
    assert_eq!(t1.usage_count, 1);

    // Re-attaching with User source promotes provenance without double-counting.
    let t1_again = tags::attach(db.conn(), item1.id, "black_hair", TagSource::User).unwrap();
    assert_eq!(t1_again.usage_count, 1);
    let assigned = tags::list_for_item(db.conn(), item1.id).unwrap();
    assert_eq!(assigned.len(), 1);
    assert_eq!(assigned[0].source, TagSource::User);

    let t2 = tags::attach(db.conn(), item2.id, "black-hair", TagSource::Rule).unwrap();
    assert_eq!(t2.usage_count, 2);
    tags::attach(db.conn(), item2.id, "concept-art", TagSource::Vlm).unwrap();

    // Canonical top tags sorted by usage_count DESC, slug ASC.
    let top = tags::list_canonical_top(db.conn(), 10).unwrap();
    assert_eq!(top[0].slug, "black-hair");
    assert_eq!(top[0].usage_count, 2);
    assert_eq!(top[1].slug, "concept-art");
    assert_eq!(top[1].usage_count, 1);

    // Tag is searchable via FTS5 immediately after attach.
    let hits = search_fts(
        db.conn(),
        &FtsSearchParams {
            query: "concept art".to_owned(),
            limit: 10,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].item_id, item2.id);

    // Detaching updates usage_count and removes token from FTS5.
    assert!(tags::detach(db.conn(), item2.id, "concept-art").unwrap());
    assert!(!tags::detach(db.conn(), item2.id, "concept-art").unwrap());
    assert_eq!(
        tags::get_by_slug(db.conn(), "concept-art")
            .unwrap()
            .unwrap()
            .usage_count,
        0
    );
    assert_eq!(
        search_fts(
            db.conn(),
            &FtsSearchParams {
                query: "concept art".to_owned(),
                limit: 10,
                ..Default::default()
            },
        )
        .unwrap(),
        [] as [casier_core::FtsHit; 0]
    );
}

fn enqueue_cpu(
    db: &Database,
    item_id: Uuid,
    priority: i64,
    max_attempts: i64,
    run_after: i64,
    now: i64,
) -> casier_protocol::domain::Job {
    jobs::enqueue(
        db.conn(),
        &EnqueueJob {
            item_id,
            kind: JobKind::CpuExtract,
            priority,
            max_attempts,
            run_after,
        },
        now,
    )
    .unwrap()
}

#[test]
fn jobs_enqueue_idempotently_claim_by_priority_backoff_fail_and_requeue() {
    let mut db = Database::in_memory().unwrap();
    let item_low = make_item(ItemKind::File, ItemStatus::Stabilizing, "low.png", 10);
    let item_high = make_item(ItemKind::File, ItemStatus::Stabilizing, "high.png", 11);
    let item_future = make_item(ItemKind::File, ItemStatus::Stabilizing, "future.png", 12);
    db.with_transaction(|tx| {
        items::insert(tx, &item_low)?;
        items::insert(tx, &item_high)?;
        items::insert(tx, &item_future)?;
        Ok(())
    })
    .unwrap();

    let first = enqueue_cpu(&db, item_low.id, 1, 2, 100, 100);
    // Idempotent duplicate enqueue returns existing job without overwriting priority.
    let dup = enqueue_cpu(&db, item_low.id, 99, 9, 50, 105);
    assert_eq!(first.id, dup.id);
    assert_eq!(dup.priority, 1);
    assert_eq!(dup.max_attempts, 2);

    let high = enqueue_cpu(&db, item_high.id, 10, 2, 100, 100);
    let future_job = enqueue_cpu(&db, item_future.id, 100, 2, 500, 100);

    // Higher priority ready job is claimed before lower priority; future job skipped.
    let claimed = jobs::claim_next(db.conn_mut(), &[JobKind::CpuExtract], 100)
        .unwrap()
        .unwrap();
    assert_eq!(claimed.id, high.id);
    assert_eq!(claimed.status, JobStatus::Running);
    assert_eq!(claimed.attempts, 1);

    // First failure re-queues with backoff.
    let retried =
        jobs::fail_with_backoff(db.conn(), claimed.id, "transient error", 30, 110).unwrap();
    assert_eq!(retried.status, JobStatus::Queued);
    assert_eq!(retried.run_after, 140);
    assert_eq!(retried.last_error.as_deref(), Some("transient error"));

    // At t=120, only `first` is ready (retried waits until t=140).
    let claimed_low = jobs::claim_next(db.conn_mut(), &[JobKind::CpuExtract], 120)
        .unwrap()
        .unwrap();
    assert_eq!(claimed_low.id, first.id);

    // Simulate daemon restart while `first` is Running.
    assert_eq!(jobs::requeue_running_on_boot(db.conn(), 150).unwrap(), 1);
    assert_eq!(
        jobs::get(db.conn(), first.id).unwrap().unwrap().status,
        JobStatus::Queued
    );

    // At t=150, `high` claims again (attempt 2 == max_attempts 2) -> fails permanently.
    let claimed_high_2 = jobs::claim_next(db.conn_mut(), &[JobKind::CpuExtract], 150)
        .unwrap()
        .unwrap();
    assert_eq!(claimed_high_2.id, high.id);
    assert_eq!(claimed_high_2.attempts, 2);
    let failed = jobs::fail_with_backoff(db.conn(), high.id, "fatal error", 60, 155).unwrap();
    assert_eq!(failed.status, JobStatus::Failed);
    assert_eq!(failed.last_error.as_deref(), Some("fatal error"));

    // Complete `first` and verify cancelling a completed job yields Conflict.
    jobs::complete(db.conn(), first.id, 160).unwrap();
    assert_eq!(
        jobs::get(db.conn(), first.id).unwrap().unwrap().status,
        JobStatus::Done
    );
    assert!(matches!(
        jobs::cancel(db.conn(), first.id, 161),
        Err(CoreError::Conflict(_))
    ));

    // Future job can be cancelled before running.
    jobs::cancel(db.conn(), future_job.id, 162).unwrap();
    assert_eq!(
        jobs::get(db.conn(), future_job.id).unwrap().unwrap().status,
        JobStatus::Cancelled
    );
}

#[test]
fn ledger_records_batches_queries_last_active_and_marks_undone() {
    let mut db = Database::in_memory().unwrap();
    let item = make_item(ItemKind::File, ItemStatus::Archived, "doc.pdf", 100);
    db.with_transaction(|tx| items::insert(tx, &item)).unwrap();

    let batch1 = Uuid::now_v7();
    let batch2 = Uuid::now_v7();

    let op1 = ledger::record(
        db.conn(),
        &NewLedgerOp {
            batch_id: batch1,
            item_id: item.id,
            op_kind: LedgerOpKind::MoveRename,
            src_path: Some("/dl/a.pdf".to_owned()),
            dst_path: Some("/lib/a.pdf".to_owned()),
            symlink_path: None,
            blake3_verified: Some("deadbeef".to_owned()),
            created_at: 100,
        },
    )
    .unwrap();
    assert_eq!(op1.blake3_verified.as_deref(), Some("deadbeef"));

    ledger::record_batch(
        db.conn(),
        &[
            NewLedgerOp {
                batch_id: batch2,
                item_id: item.id,
                op_kind: LedgerOpKind::QuarantineMove,
                src_path: Some("/dl/dup.pdf".to_owned()),
                dst_path: Some("/quarantine/dup.pdf".to_owned()),
                symlink_path: None,
                blake3_verified: Some("cafebabe".to_owned()),
                created_at: 200,
            },
            NewLedgerOp {
                batch_id: batch2,
                item_id: item.id,
                op_kind: LedgerOpKind::SymlinkCreate,
                src_path: None,
                dst_path: Some("/lib/a.pdf".to_owned()),
                symlink_path: Some("/dl/Recentes/a.pdf".to_owned()),
                blake3_verified: None,
                created_at: 201,
            },
        ],
    )
    .unwrap();

    assert_eq!(ledger::last_active_batch(db.conn()).unwrap(), Some(batch2));
    assert_eq!(ledger::list_by_batch(db.conn(), batch2).unwrap().len(), 2);
    assert_eq!(ledger::list_by_item(db.conn(), item.id).unwrap().len(), 3);

    // Undo batch2 -> last active becomes batch1.
    assert_eq!(
        ledger::mark_batch_undone(db.conn(), batch2, 300).unwrap(),
        2
    );
    assert_eq!(ledger::last_active_batch(db.conn()).unwrap(), Some(batch1));
    assert!(
        ledger::list_by_batch(db.conn(), batch2)
            .unwrap()
            .iter()
            .all(|op| op.undone_at == Some(300))
    );

    // Undo batch1 -> no active batch left.
    assert_eq!(
        ledger::mark_batch_undone(db.conn(), batch1, 305).unwrap(),
        1
    );
    assert_eq!(ledger::last_active_batch(db.conn()).unwrap(), None);
}

#[test]
fn file_entries_lookup_by_blake3_dev_inode_group_and_cooling_until() {
    let mut db = Database::in_memory().unwrap();
    let group_id = Uuid::now_v7();

    let ready = make_item(ItemKind::File, ItemStatus::Cooling, "ready.png", 100);
    let waiting = make_item(ItemKind::File, ItemStatus::Cooling, "waiting.png", 101);
    let archived = make_item(ItemKind::File, ItemStatus::Archived, "archived.png", 102);

    db.with_transaction(|tx| {
        items::insert(tx, &ready)?;
        items::insert(tx, &waiting)?;
        items::insert(tx, &archived)?;

        let mut f1 = make_file_entry(ready.id, "ready.png", "/dl/ready.png");
        f1.group_id = Some(group_id);
        f1.blake3 = Some("hash_shared".to_owned());
        f1.dev_id = Some(42);
        f1.inode = Some(1001);
        f1.cooling_until = Some(500);

        let mut f2 = make_file_entry(waiting.id, "waiting.png", "/dl/waiting.png");
        f2.group_id = Some(group_id);
        f2.blake3 = Some("hash_shared".to_owned());
        f2.dev_id = Some(42);
        f2.inode = Some(1002);
        f2.cooling_until = Some(900);

        let mut f3 = make_file_entry(archived.id, "archived.png", "/lib/archived.png");
        f3.cooling_until = Some(100);
        f3.archived_at = Some(200);

        files::upsert(tx, &f1)?;
        files::upsert(tx, &f2)?;
        files::upsert(tx, &f3)?;
        Ok(())
    })
    .unwrap();

    // Duplicate current_path raises Conflict.
    let dup_path = make_file_entry(waiting.id, "dup.png", "/dl/ready.png");
    assert!(matches!(
        files::upsert(db.conn(), &dup_path),
        Err(CoreError::Conflict(_))
    ));

    assert_eq!(
        files::find_by_blake3(db.conn(), "hash_shared")
            .unwrap()
            .len(),
        2
    );
    assert_eq!(
        files::find_by_dev_inode(db.conn(), 42, 1001)
            .unwrap()
            .unwrap()
            .item_id,
        ready.id
    );
    assert!(
        files::find_by_dev_inode(db.conn(), 42, 9999)
            .unwrap()
            .is_none()
    );
    assert_eq!(files::list_by_group(db.conn(), group_id).unwrap().len(), 2);

    let ready_list = files::list_cooling_ready(db.conn(), 600).unwrap();
    assert_eq!(ready_list.len(), 1);
    assert_eq!(ready_list[0].item_id, ready.id);
}

#[test]
fn vectors_support_multi_keyframe_sub_indices_and_space_loads() {
    let mut db = Database::in_memory().unwrap();
    let video = make_item(ItemKind::File, ItemStatus::Archived, "clip.mp4", 100);
    db.with_transaction(|tx| items::insert(tx, &video)).unwrap();

    // Mismatched byte length is rejected.
    assert!(matches!(
        vectors::upsert(
            db.conn(),
            &VectorRecord {
                item_id: video.id,
                space: VectorSpace::VisualSiglip2,
                sub_index: 0,
                dims: 4,
                norm_f16: vec![0; 6],
                model_id: "siglip2".to_owned(),
            },
        ),
        Err(CoreError::InvalidInput(_))
    ));

    for idx in 0_u32..3 {
        let marker = u8::try_from(idx).unwrap();
        vectors::upsert(
            db.conn(),
            &VectorRecord {
                item_id: video.id,
                space: VectorSpace::VisualSiglip2,
                sub_index: idx,
                dims: 3,
                norm_f16: vec![marker, 1, marker, 2, marker, 3],
                model_id: "siglip2-base".to_owned(),
            },
        )
        .unwrap();
    }
    vectors::upsert(
        db.conn(),
        &VectorRecord {
            item_id: video.id,
            space: VectorSpace::TextE5,
            sub_index: 0,
            dims: 2,
            norm_f16: vec![9, 9, 8, 8],
            model_id: "e5-small".to_owned(),
        },
    )
    .unwrap();

    let keyframes =
        vectors::get_by_item_space(db.conn(), video.id, VectorSpace::VisualSiglip2).unwrap();
    assert_eq!(keyframes.len(), 3);
    assert_eq!(keyframes[0].sub_index, 0);
    assert_eq!(keyframes[2].sub_index, 2);
    assert_eq!(keyframes[2].norm_f16, vec![2, 1, 2, 2, 2, 3]);

    let all_visual = vectors::load_all_for_space(db.conn(), VectorSpace::VisualSiglip2).unwrap();
    assert_eq!(all_visual.len(), 3);
    let all_text = vectors::load_all_for_space(db.conn(), VectorSpace::TextE5).unwrap();
    assert_eq!(all_text.len(), 1);

    assert_eq!(
        vectors::delete_by_item_space(db.conn(), video.id, VectorSpace::VisualSiglip2).unwrap(),
        3
    );
    assert_eq!(
        vectors::load_all_for_space(db.conn(), VectorSpace::VisualSiglip2).unwrap(),
        [] as [VectorRecord; 0]
    );
    assert_eq!(vectors::delete_by_item(db.conn(), video.id).unwrap(), 1);
}

#[test]
fn items_pagination_pin_and_status_updates() {
    let mut db = Database::in_memory().unwrap();
    let mut a = make_item(ItemKind::Note, ItemStatus::NeedsReview, "Alpha", 100);
    a.ai_confidence = Some(0.65);
    a.metadata_json = json!({"source": "chat-inbox"});
    let b = make_item(ItemKind::Event, ItemStatus::Archived, "Beta Event", 100);
    let c = make_item(ItemKind::Link, ItemStatus::Archived, "Gamma Link", 200);

    db.with_transaction(|tx| {
        items::insert(tx, &a)?;
        items::insert(tx, &b)?;
        items::insert(tx, &c)?;
        Ok(())
    })
    .unwrap();

    // Pagination page 1 & page 2.
    let (page1, cursor1) = items::list(
        db.conn(),
        &ItemListFilter {
            limit: 2,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(page1.len(), 2);
    assert!(cursor1.is_some());
    assert_eq!(page1[0].id, c.id);

    let (page2, cursor2) = items::list(
        db.conn(),
        &ItemListFilter {
            limit: 2,
            cursor: cursor1,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(page2.len(), 1);
    assert!(cursor2.is_none());

    // Pin & status updates.
    items::set_pin(db.conn(), a.id, true, 250).unwrap();
    items::set_status(db.conn(), a.id, ItemStatus::Archived, 260).unwrap();
    let fetched_a = items::get(db.conn(), a.id).unwrap().unwrap();
    assert!(fetched_a.pinned);
    assert_eq!(fetched_a.status, ItemStatus::Archived);
    assert_eq!(fetched_a.updated_at, 260);
    assert_eq!(fetched_a.metadata_json, json!({"source": "chat-inbox"}));
    assert!((fetched_a.ai_confidence.unwrap() - 0.65).abs() < 1e-5);
}

#[test]
fn events_relations_and_feedback_round_trip() {
    let mut db = Database::in_memory().unwrap();
    let a = make_item(ItemKind::Note, ItemStatus::Archived, "Alpha", 100);
    let b = make_item(ItemKind::Event, ItemStatus::Archived, "Beta Event", 100);
    let c = make_item(ItemKind::Link, ItemStatus::Archived, "Gamma Link", 200);

    db.with_transaction(|tx| {
        items::insert(tx, &a)?;
        items::insert(tx, &b)?;
        items::insert(tx, &c)?;
        Ok(())
    })
    .unwrap();

    // Events round-trip & reminder tracking.
    let event_entry = EventEntry {
        item_id: b.id,
        dtstart_utc: 1_700_000_000,
        dtend_utc: Some(1_700_003_600),
        timezone: "America/Sao_Paulo".to_owned(),
        all_day: false,
        location: Some("Online".to_owned()),
        rrule: Some("FREQ=WEEKLY".to_owned()),
        ics_path: Some("/lib/Compromissos/beta.ics".to_owned()),
        reminded_at: None,
    };
    events::upsert(db.conn(), &event_entry).unwrap();
    assert_eq!(events::get(db.conn(), b.id).unwrap(), Some(event_entry));
    assert_eq!(
        events::list_unreminded(db.conn(), 1_700_000_100)
            .unwrap()
            .len(),
        1
    );
    assert_eq!(
        events::list_unreminded(db.conn(), 1_699_999_999).unwrap(),
        [] as [EventEntry; 0]
    );
    events::mark_reminded(db.conn(), b.id, 1_700_000_010).unwrap();
    assert_eq!(
        events::list_unreminded(db.conn(), 1_700_000_100).unwrap(),
        [] as [EventEntry; 0]
    );

    // Relations round-trip.
    relations::upsert(
        db.conn(),
        &ItemRelation {
            src_item_id: a.id,
            dst_item_id: c.id,
            score: 0.77,
            relation: RelationKind::Semantic,
        },
    )
    .unwrap();
    let rels = relations::list_for_item(db.conn(), a.id).unwrap();
    assert_eq!(rels.len(), 1);
    assert_eq!(rels[0].dst_item_id, c.id);
    assert!(relations::delete(db.conn(), a.id, c.id).unwrap());
    assert!(!relations::delete(db.conn(), a.id, c.id).unwrap());

    // Feedback round-trip including embedding filter.
    feedback::record(
        db.conn(),
        &NewRoutingFeedback {
            item_id: Some(a.id),
            original_filename: Some("img.png".to_owned()),
            mime_type: Some("image/png".to_owned()),
            origin_domain: Some("github.com".to_owned()),
            summary_snippet: Some("sketch".to_owned()),
            predicted_category: Some("documents-pdfs".to_owned()),
            chosen_category: "references-visual".to_owned(),
            chosen_filename: Some("ref_sketch.png".to_owned()),
            embed_f16: Some(vec![1, 2, 3, 4]),
            created_at: 300,
        },
    )
    .unwrap();
    feedback::record(
        db.conn(),
        &NewRoutingFeedback {
            item_id: None,
            original_filename: None,
            mime_type: None,
            origin_domain: None,
            summary_snippet: None,
            predicted_category: None,
            chosen_category: "code-assets".to_owned(),
            chosen_filename: None,
            embed_f16: None,
            created_at: 301,
        },
    )
    .unwrap();
    assert_eq!(feedback::list_recent(db.conn(), 10).unwrap().len(), 2);
    let with_emb = feedback::list_all_with_embeddings(db.conn()).unwrap();
    assert_eq!(with_emb.len(), 1);
    assert_eq!(with_emb[0].embed_f16.as_deref(), Some(&[1, 2, 3, 4][..]));
}

#[test]
fn map_sqlite_conflict_distinguishes_unique_and_pk_from_fk_and_check() {
    let db = Database::in_memory().unwrap();
    let item = make_item(ItemKind::File, ItemStatus::Cooling, "first.png", 100);
    let other = make_item(ItemKind::File, ItemStatus::Cooling, "second.png", 101);
    items::insert(db.conn(), &item).unwrap();
    items::insert(db.conn(), &other).unwrap();

    // PRIMARY KEY violation -> Conflict.
    assert!(matches!(
        items::insert(db.conn(), &item),
        Err(CoreError::Conflict(_))
    ));

    // UNIQUE constraint violation (file_entries.current_path) -> Conflict.
    let entry = make_file_entry(item.id, "first.png", "/dl/unique.png");
    files::upsert(db.conn(), &entry).unwrap();
    let dup_unique = make_file_entry(other.id, "second.png", "/dl/unique.png");
    assert!(matches!(
        files::upsert(db.conn(), &dup_unique),
        Err(CoreError::Conflict(_))
    ));

    // FOREIGN KEY violation (missing parent item_id) -> Sqlite, not Conflict.
    let orphan = make_file_entry(Uuid::now_v7(), "orphan.png", "/dl/orphan.png");
    assert!(matches!(
        files::upsert(db.conn(), &orphan),
        Err(CoreError::Sqlite(_))
    ));

    // CHECK constraint violation (size_bytes < 0) -> Sqlite, not Conflict.
    let mut negative_size = make_file_entry(other.id, "bad.png", "/dl/bad.png");
    negative_size.size_bytes = -1;
    assert!(matches!(
        files::upsert(db.conn(), &negative_size),
        Err(CoreError::Sqlite(_))
    ));
}

#[test]
fn jobs_requeue_preempted_keeps_zero_net_attempts_over_ten_cycles() {
    let mut db = Database::in_memory().unwrap();
    let item = make_item(ItemKind::File, ItemStatus::QueuedVlm, "render.png", 100);
    items::insert(db.conn(), &item).unwrap();

    let job = jobs::enqueue(
        db.conn(),
        &EnqueueJob {
            item_id: item.id,
            kind: JobKind::GpuVlm,
            priority: 5,
            max_attempts: 3,
            run_after: 100,
        },
        100,
    )
    .unwrap();
    assert_eq!(job.attempts, 0);

    for cycle in 0_i64..10 {
        let now = 100 + cycle * 20;
        let claimed = jobs::claim_next(db.conn_mut(), &[JobKind::GpuVlm], now)
            .unwrap()
            .expect("job should be claimable on every cycle");
        assert_eq!(claimed.id, job.id);
        assert_eq!(claimed.attempts, 1);

        let requeued =
            jobs::requeue_preempted(db.conn(), job.id, now + 15, "emergency VRAM floor").unwrap();
        assert_eq!(requeued.status, JobStatus::Queued);
        assert_eq!(requeued.attempts, 0);
        assert_eq!(requeued.run_after, now + 15);
        assert_eq!(requeued.last_error.as_deref(), Some("emergency VRAM floor"));

        // Calling requeue_preempted again on an already-queued job is idempotent.
        let idempotent =
            jobs::requeue_preempted(db.conn(), job.id, now + 15, "duplicate signal").unwrap();
        assert_eq!(idempotent.attempts, 0);
        assert_eq!(idempotent.status, JobStatus::Queued);
    }

    // Also verify list_with_embeddings respects limit.
    for i in 0_u8..3 {
        feedback::record(
            db.conn(),
            &NewRoutingFeedback {
                item_id: Some(item.id),
                original_filename: Some(format!("f{i}.png")),
                mime_type: Some("image/png".to_owned()),
                origin_domain: None,
                summary_snippet: None,
                predicted_category: None,
                chosen_category: "references-visual".to_owned(),
                chosen_filename: None,
                embed_f16: Some(vec![i, 0, 1, 0]),
                created_at: 500 + i64::from(i),
            },
        )
        .unwrap();
    }
    assert_eq!(
        feedback::list_with_embeddings(db.conn(), 2).unwrap().len(),
        2
    );
    assert_eq!(feedback::list_with_embeddings(db.conn(), 0).unwrap(), []);
}

#[test]
fn migration_v2_upgrades_v1_db_and_stores_mirror_md_path_without_file_entry() {
    let dir = tempdir().expect("tempdir");
    let db_path = dir.path().join("legacy_v1.db");
    let legacy_id = Uuid::now_v7();

    // Seed a genuine v1 database (without items.mirror_md_path).
    {
        let conn = rusqlite::Connection::open(&db_path).expect("open raw v1 db");
        conn.execute_batch(include_str!("../src/db/schema.sql"))
            .expect("apply v1 schema");
        conn.execute_batch(
            "CREATE TABLE schema_migrations (
                version INTEGER PRIMARY KEY NOT NULL,
                name TEXT NOT NULL,
                applied_at INTEGER NOT NULL
            );",
        )
        .expect("create schema_migrations");
        conn.execute(
            "INSERT INTO schema_migrations (version, name, applied_at) VALUES (1, 'v1_initial_schema', 100)",
            [],
        )
        .expect("mark v1 applied");
        conn.execute(
            "INSERT INTO items (id, kind, status, title, summary, body_text, pinned, metadata_json, created_at, updated_at)
             VALUES (?1, 'link', 'archived', 'Legacy Link', '', '', 0, '{}', 100, 100)",
            rusqlite::params![legacy_id.to_string()],
        )
        .expect("insert v1 link");
    }

    // Opening with Database::open runs migrations through v3 idempotently.
    let mut db = Database::open(&db_path).expect("upgrade to latest schema");
    assert_eq!(db.schema_version().unwrap(), 3);
    assert_eq!(db.migrate().unwrap(), 3);

    let upgraded = items::get(db.conn(), legacy_id).unwrap().unwrap();
    assert_eq!(upgraded.kind, ItemKind::Link);
    assert_eq!(upgraded.mirror_md_path, None);
    assert!(files::get(db.conn(), legacy_id).unwrap().is_none());

    // Persisting mirror_md_path on items keeps NO file_entries row.
    items::update_mirror_md_path(
        db.conn(),
        legacy_id,
        Some("/lib/Notas & Links/legacy-link__abcd1234.md"),
        200,
    )
    .unwrap();
    let updated = items::get(db.conn(), legacy_id).unwrap().unwrap();
    assert_eq!(
        updated.mirror_md_path.as_deref(),
        Some("/lib/Notas & Links/legacy-link__abcd1234.md")
    );
    assert_eq!(updated.updated_at, 200);
    assert!(files::get(db.conn(), legacy_id).unwrap().is_none());

    // Inserting a new note with mirror_md_path round-trips cleanly.
    let mut note = make_item(ItemKind::Note, ItemStatus::Archived, "Quick Note", 250);
    note.mirror_md_path = Some("/lib/Notas & Links/quick-note.md".to_owned());
    items::insert(db.conn(), &note).unwrap();
    assert_eq!(
        items::get(db.conn(), note.id)
            .unwrap()
            .unwrap()
            .mirror_md_path
            .as_deref(),
        Some("/lib/Notas & Links/quick-note.md")
    );
    assert!(files::get(db.conn(), note.id).unwrap().is_none());
}

#[test]
fn events_list_due_unreminded_and_mark_reminded_deduplicates() {
    let db = Database::in_memory().unwrap();
    let past = make_item(ItemKind::Event, ItemStatus::Archived, "Past Meeting", 100);
    let due_now = make_item(ItemKind::Event, ItemStatus::Archived, "Now Standup", 101);
    let future = make_item(ItemKind::Event, ItemStatus::Archived, "Next Week", 102);
    for item in [&past, &due_now, &future] {
        items::insert(db.conn(), item).unwrap();
    }

    for (id, start) in [(past.id, 900), (due_now.id, 1_000), (future.id, 2_000)] {
        events::upsert(
            db.conn(),
            &EventEntry {
                item_id: id,
                dtstart_utc: start,
                dtend_utc: None,
                timezone: "America/Sao_Paulo".to_owned(),
                all_day: false,
                location: None,
                rrule: None,
                ics_path: Some(format!("/lib/Compromissos/{id}.ics")),
                reminded_at: None,
            },
        )
        .unwrap();
    }

    // Respects limit and chronological ordering.
    let limited = events::list_due_unreminded(db.conn(), 1_000, 1).unwrap();
    assert_eq!(limited.len(), 1);
    assert_eq!(limited[0].0.id, past.id);
    assert_eq!(limited[0].1.dtstart_utc, 900);

    let due = events::list_due_unreminded(db.conn(), 1_000, 10).unwrap();
    assert_eq!(due.len(), 2);
    assert_eq!(due[0].0.id, past.id);
    assert_eq!(due[1].0.id, due_now.id);

    // Marking reminded removes from subsequent polls (zero duplicates).
    events::mark_reminded(db.conn(), past.id, 1_005).unwrap();
    let after = events::list_due_unreminded(db.conn(), 1_000, 10).unwrap();
    assert_eq!(after.len(), 1);
    assert_eq!(after[0].0.id, due_now.id);
    assert_eq!(
        events::list_due_unreminded(db.conn(), 1_000, 0).unwrap(),
        [] as [(Item, EventEntry); 0]
    );
}
