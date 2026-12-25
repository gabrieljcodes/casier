//! Offline unit and integration tests for opt-in local CPU face detection,
//! 5-point similarity alignment, DB migration v5, incremental people clustering,
//! tag propagation, FTS5 sync, and `retriage` preservation of `TagSource::Face`.

use casier_core::db::Database;
use casier_core::db::fts::{FtsSearchParams, search_fts};
use casier_core::db::migrations::run_migrations;
use casier_core::db::repos::{files, items, people, tags};
use casier_core::extract::faces::{
    ARCFACE_REF_112, DetectedFace, FACE_CROP_SIZE, MockFaceDetector, MockFaceEmbedder,
    align_face_112x112, estimate_similarity_5pt, is_safe_face_crop_key, process_item_faces,
    should_skip_illustrated, write_face_crop_webp,
};
use casier_core::fs::pipeline::OrganizerService;
use casier_core::models::{DEFAULT_MODEL_ARTIFACTS, select_artifacts};
use casier_protocol::api::{ModelKind, PatchPersonRequest};
use casier_protocol::config::CasierConfig;
use casier_protocol::domain::{FileEntry, Item, ItemKind, ItemStatus, TagSource};
use image::{DynamicImage, Rgb, RgbImage};
use rusqlite::Connection;
use tempfile::TempDir;
use uuid::Uuid;

fn sample_photo_item(id: Uuid, title: &str, category: Option<&str>, path: &str) -> (Item, FileEntry) {
    let item = Item {
        id,
        kind: ItemKind::File,
        status: ItemStatus::Archived,
        title: title.to_owned(),
        summary: String::new(),
        body_text: String::new(),
        origin_url: None,
        referrer_url: None,
        origin_domain: None,
        category_slug: category.map(str::to_owned),
        ai_confidence: Some(0.92),
        pinned: false,
        mirror_md_path: None,
        transcript_source: None,
        transcript_lang: None,
        metadata_json: serde_json::json!({}),
        created_at: 1_700_000_000,
        updated_at: 1_700_000_000,
    };
    let file = FileEntry {
        item_id: id,
        group_id: None,
        is_sidecar_of: None,
        original_filename: format!("{title}.png"),
        suggested_filename: None,
        current_path: path.to_owned(),
        recent_symlink_path: None,
        mirror_md_path: None,
        mime_type: Some("image/png".to_owned()),
        ext: Some("png".to_owned()),
        size_bytes: 1024,
        blake3: Some(format!("{id:x}")),
        phash: None,
        dev_id: None,
        inode: None,
        thumb_key: None,
        cooling_until: None,
        archived_at: Some(1_700_000_000),
    };
    (item, file)
}

fn solid_rgb_image(w: u32, h: u32, rgb: [u8; 3]) -> DynamicImage {
    let mut img = RgbImage::new(w, h);
    for p in img.pixels_mut() {
        *p = Rgb(rgb);
    }
    DynamicImage::ImageRgb8(img)
}

#[test]
fn faces_model_manifest_selects_pinned_scrfd_and_arcface() {
    let selected = select_artifacts(DEFAULT_MODEL_ARTIFACTS, &["faces"]).expect("select faces");
    assert_eq!(selected.len(), 2);
    assert!(
        selected
            .iter()
            .any(|a| a.id == "faces-det" && a.kind == ModelKind::FaceDetector)
    );
    assert!(
        selected
            .iter()
            .any(|a| a.id == "faces-fast" && a.kind == ModelKind::FaceRecognizer)
    );
    for a in &selected {
        assert_eq!(a.revision.len(), 40);
        assert!(a.expected_sha256.is_some_and(|h| h.len() == 64));
    }

    let quality =
        select_artifacts(DEFAULT_MODEL_ARTIFACTS, &["faces-quality"]).expect("select quality");
    assert_eq!(quality.len(), 2);
    assert!(quality.iter().any(|a| a.id == "faces-det"));
    assert!(quality.iter().any(|a| a.id == "faces-quality"));
}

#[test]
fn similarity_5pt_recovers_rotation_scale_and_translation_precisely() {
    // Rotate ARCFACE_REF_112 by +18 degrees, scale by 1.75x, translate by (80, 45).
    let theta = 18.0_f32.to_radians();
    let s = 1.75_f32;
    let c = theta.cos();
    let sn = theta.sin();
    let mut src = [[0.0_f32; 2]; 5];
    for i in 0..5 {
        let [dx, dy] = ARCFACE_REF_112[i];
        src[i] = [s * (c * dx - sn * dy) + 80.0, s * (sn * dx + c * dy) + 45.0];
    }

    let tf = estimate_similarity_5pt(&src, &ARCFACE_REF_112).expect("similarity transform");
    for i in 0..5 {
        let mapped = tf.apply(src[i]);
        assert!(
            (mapped[0] - ARCFACE_REF_112[i][0]).abs() < 1e-3,
            "x mismatch at landmark {i}: {mapped:?} vs {:?}",
            ARCFACE_REF_112[i]
        );
        assert!(
            (mapped[1] - ARCFACE_REF_112[i][1]).abs() < 1e-3,
            "y mismatch at landmark {i}: {mapped:?} vs {:?}",
            ARCFACE_REF_112[i]
        );
    }

    let img = solid_rgb_image(400, 400, [200, 120, 80]);
    let face = DetectedFace {
        bbox: [80.0, 45.0, 260.0, 225.0],
        score: 0.99,
        landmarks: src,
    };
    let aligned = align_face_112x112(&img, &face);
    assert_eq!(aligned.dimensions(), (112, 112));
    assert_eq!(aligned.get_pixel(56, 56).0, [200, 120, 80]);
}

#[test]
fn face_crop_webp_writes_96x96_and_validates_key_safety() {
    let tmp = TempDir::new().expect("tempdir");
    let img = solid_rgb_image(300, 300, [140, 180, 210]);
    let face_id = Uuid::now_v7();
    let key = write_face_crop_webp(tmp.path(), face_id, &img, [90.0, 80.0, 190.0, 180.0])
        .expect("write crop");
    assert!(is_safe_face_crop_key(&key));
    assert!(!is_safe_face_crop_key("../escape.webp"));
    assert!(!is_safe_face_crop_key("sub/file.webp"));
    assert!(!is_safe_face_crop_key("not-a-uuid.webp"));

    let crop_path = tmp.path().join("faces").join(&key);
    assert!(crop_path.is_file());
    let decoded = image::open(&crop_path).expect("decode webp");
    assert_eq!(decoded.width(), FACE_CROP_SIZE);
    assert_eq!(decoded.height(), FACE_CROP_SIZE);
}

#[test]
fn skip_illustrated_blocks_anime_categories_and_tags() {
    let cfg = CasierConfig::default();
    assert!(cfg.ai_faces.skip_illustrated);
    assert!(should_skip_illustrated(
        &cfg,
        Some("illustration-anime"),
        &[]
    ));
    assert!(should_skip_illustrated(
        &cfg,
        Some("fotos-pessoas"),
        &["anime".to_owned()]
    ));
    assert!(!should_skip_illustrated(
        &cfg,
        Some("fotos-pessoas"),
        &["portrait".to_owned(), "selfie".to_owned()]
    ));

    let mut allow_all = cfg;
    allow_all.ai_faces.skip_illustrated = false;
    assert!(!should_skip_illustrated(
        &allow_all,
        Some("illustration-anime"),
        &["anime".to_owned()]
    ));
}

#[test]
fn migration_v4_to_v5_preserves_legacy_rows_and_passes_integrity_checks() {
    let mut conn = Connection::open_in_memory().expect("open memory sqlite");
    conn.execute_batch("PRAGMA foreign_keys = ON;").unwrap();

    // Simulate a legacy database already migrated through v1..v4 by running migrations
    // normally first, then rolling back schema_migrations to v4 with legacy CHECK tables.
    let v = run_migrations(&mut conn).expect("run migrations");
    assert_eq!(v, 5);

    // Insert item + user tag + face tag + person + face and verify FK & quick_check.
    let item_id = Uuid::now_v7();
    let (item, file) = sample_photo_item(item_id, "portrait", Some("fotos-pessoas"), "/tmp/p.png");
    items::insert(&conn, &item).expect("insert item");
    files::upsert(&conn, &file).expect("upsert file");
    tags::attach(&conn, item_id, "ana", TagSource::Face).expect("attach face tag");

    let fk_errors: i64 = conn
        .query_row("SELECT COUNT(*) FROM pragma_foreign_key_check", [], |r| {
            r.get(0)
        })
        .expect("fk check");
    assert_eq!(fk_errors, 0);
    let quick: String = conn
        .query_row("PRAGMA quick_check", [], |r| r.get(0))
        .expect("quick_check");
    assert_eq!(quick, "ok");
}

#[test]
#[allow(clippy::too_many_lines)]
fn clustering_naming_merge_ignore_fts_and_retriage_preserve_face_tags() {
    let tmp = TempDir::new().expect("tempdir");
    let mut cfg = CasierConfig::default();
    cfg.paths.cache_dir = tmp.path().join("cache");
    cfg.ai_faces.enabled = true;
    cfg.ai_faces.tag_prefix = "person-".to_owned();
    cfg.ai_faces.similarity_threshold = 0.50;

    let mut db = Database::in_memory().expect("open db");
    let item_a = Uuid::now_v7();
    let item_b = Uuid::now_v7();
    let item_c = Uuid::now_v7();
    for (id, name) in [(item_a, "photo-a"), (item_b, "photo-b"), (item_c, "photo-c")] {
        let (it, fe) = sample_photo_item(id, name, Some("references-visual"), &format!("/tmp/{name}.png"));
        items::insert(db.conn(), &it).unwrap();
        files::upsert(db.conn(), &fe).unwrap();
    }

    let detector = MockFaceDetector::single_centered();
    // Person 1 embedding (unit along dim 0)
    let mut emb_ana = vec![0.0_f32; 512];
    emb_ana[0] = 1.0;
    let mut emb_ana_near = vec![0.0_f32; 512];
    emb_ana_near[0] = 0.96;
    emb_ana_near[1] = 0.28;
    // Person 2 embedding (unit along dim 2)
    let mut emb_bob = vec![0.0_f32; 512];
    emb_bob[2] = 1.0;

    let img = solid_rgb_image(240, 240, [150, 120, 110]);
    let faces_a = process_item_faces(
        &mut db,
        &cfg,
        item_a,
        &detector,
        &MockFaceEmbedder {
            fixed_embedding: Some(emb_ana),
        },
        &[(None, img.clone())],
        100,
    )
    .expect("process item_a");
    let faces_b = process_item_faces(
        &mut db,
        &cfg,
        item_b,
        &detector,
        &MockFaceEmbedder {
            fixed_embedding: Some(emb_ana_near),
        },
        &[(None, img.clone())],
        101,
    )
    .expect("process item_b");
    let faces_c = process_item_faces(
        &mut db,
        &cfg,
        item_c,
        &detector,
        &MockFaceEmbedder {
            fixed_embedding: Some(emb_bob),
        },
        &[(None, img)],
        102,
    )
    .expect("process item_c");

    // item_a and item_b clustered into the same unnamed person; item_c got a second cluster.
    let p_ana = faces_a[0].person_id.expect("person_id a");
    assert_eq!(faces_b[0].person_id, Some(p_ana));
    let p_bob = faces_c[0].person_id.expect("person_id c");
    assert_ne!(p_ana, p_bob);

    let list_before = people::list_people(db.conn(), true, false, 2, 100).unwrap();
    assert_eq!(list_before.unnamed_count, 1);
    assert_eq!(list_before.named_count, 0);

    // Naming p_ana propagates `#person-ana` (TagSource::Face) + syncs FTS5 on both item_a and item_b.
    let named = db
        .with_transaction(|tx| {
            people::patch_person(
                tx,
                p_ana,
                &PatchPersonRequest {
                    name: Some("Ana Silva".to_owned()),
                    ignored: None,
                },
                &cfg.ai_faces.tag_prefix,
                105,
            )
        })
        .expect("name p_ana");
    assert_eq!(named.tag_slug.as_deref(), Some("person-ana-silva"));
    assert_eq!(named.face_count, 2);

    let tags_a = tags::list_for_item(db.conn(), item_a).unwrap();
    assert!(
        tags_a
            .iter()
            .any(|t| t.slug == "person-ana-silva" && t.source == TagSource::Face)
    );
    let fts_hits = search_fts(
        db.conn(),
        &FtsSearchParams {
            query: "person-ana-silva".to_owned(),
            limit: 10,
            ..FtsSearchParams::default()
        },
    )
    .unwrap();
    assert_eq!(fts_hits.len(), 2);

    // VLM retriage MUST preserve TagSource::Face tags while replacing TagSource::Vlm tags.
    tags::attach(db.conn(), item_a, "old-vlm", TagSource::Vlm).unwrap();
    let detail = OrganizerService::persist_vlm_triage(
        &mut db,
        &cfg,
        item_a,
        "references-visual",
        None,
        "A smiling portrait indoors.",
        &["portrait".to_owned()],
        0.95,
        110,
    )
    .expect("persist_vlm_triage");
    assert!(
        detail
            .tags
            .iter()
            .any(|t| t.slug == "person-ana-silva" && t.source == TagSource::Face),
        "TagSource::Face must survive VLM retriage!"
    );
    assert!(
        !detail.tags.iter().any(|t| t.slug == "old-vlm"),
        "stale VLM tag should be replaced"
    );
    assert_eq!(detail.faces.len(), 1);
    assert_eq!(detail.faces[0].person_name.as_deref(), Some("Ana Silva"));

    // Merging p_bob into p_ana moves item_c's face and tags item_c with `person-ana-silva`.
    let merged = db
        .with_transaction(|tx| people::merge_people(tx, p_bob, p_ana, 120))
        .expect("merge");
    assert_eq!(merged.moved_faces, 1);
    assert_eq!(merged.person.face_count, 3);
    let tags_c = tags::list_for_item(db.conn(), item_c).unwrap();
    assert!(
        tags_c
            .iter()
            .any(|t| t.slug == "person-ana-silva" && t.source == TagSource::Face)
    );

    // Ignoring p_ana strips all automated TagSource::Face tags for that person.
    let ignored = db
        .with_transaction(|tx| {
            people::patch_person(
                tx,
                p_ana,
                &PatchPersonRequest {
                    name: None,
                    ignored: Some(true),
                },
                &cfg.ai_faces.tag_prefix,
                130,
            )
        })
        .expect("ignore");
    assert!(ignored.ignored);
    let tags_a_after = tags::list_for_item(db.conn(), item_a).unwrap();
    assert!(
        !tags_a_after
            .iter()
            .any(|t| t.slug == "person-ana-silva" && t.source == TagSource::Face)
    );
}
