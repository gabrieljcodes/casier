use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use casier_core::Database;
use casier_core::ai::{
    E5_DIMS, E5OrtEmbedder, LazyCpuAiManager, MockTextEmbedder, MockVisualEmbedder, SIGLIP2_DIMS,
    Siglip2OrtEmbedder, SiglipCalibration, TextEmbedder, VisualEmbedder, dot_f32,
    e5_format_passage, e5_format_query, f16_le_bytes_to_f32, f32_to_f16_le_bytes, l2_normalize,
    masked_mean_pool,
};
use casier_core::db::repos::{items, tags, vectors};
use casier_core::search::{VectorArena, find_similar, find_similar_to_image, hybrid_search};
use casier_protocol::api::{SearchMatchSource, SearchQuery};
use casier_protocol::domain::{
    Item, ItemKind, ItemStatus, SearchMode, TagSource, VectorRecord, VectorSpace,
};
use image::{DynamicImage, Rgb, RgbImage};
use simsimd::{SpatialSimilarity, f16 as SimdF16};
use uuid::Uuid;

#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn seeded_unit_vec(dims: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    let mut v = Vec::with_capacity(dims);
    for _ in 0..dims {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let raw = ((state >> 40) as f32 / (1_u32 << 24) as f32) * 2.0 - 1.0;
        v.push(raw);
    }
    l2_normalize(&mut v);
    v
}

fn solid_image(r: u8, g: u8, b: u8) -> DynamicImage {
    let mut img = RgbImage::new(64, 64);
    for px in img.pixels_mut() {
        *px = Rgb([r, g, b]);
    }
    DynamicImage::ImageRgb8(img)
}

fn insert_test_item(
    db: &Database,
    kind: ItemKind,
    title: &str,
    summary: &str,
    body_text: &str,
    category: Option<&str>,
    tag_slugs: &[&str],
) -> Uuid {
    let id = Uuid::now_v7();
    let item = Item {
        id,
        kind,
        status: ItemStatus::Archived,
        title: title.to_owned(),
        summary: summary.to_owned(),
        body_text: body_text.to_owned(),
        origin_url: None,
        referrer_url: None,
        origin_domain: None,
        category_slug: category.map(str::to_owned),
        ai_confidence: Some(0.9),
        pinned: false,
        metadata_json: serde_json::json!({}),
        mirror_md_path: None,
        transcript_source: None,
        transcript_lang: None,
        created_at: 1_700_000_000,
        updated_at: 1_700_000_000,
    };
    items::insert(db.conn(), &item).expect("insert item");
    for slug in tag_slugs {
        tags::attach(db.conn(), id, slug, TagSource::Rule).expect("attach tag");
    }
    id
}

fn store_vec(
    db: &Database,
    arena: &mut VectorArena,
    item_id: Uuid,
    space: VectorSpace,
    sub_index: u32,
    vec: &[f32],
    model_id: &str,
) {
    let norm_f16 = f32_to_f16_le_bytes(vec);
    let rec = VectorRecord {
        item_id,
        space,
        sub_index,
        dims: u32::try_from(vec.len()).expect("dims fit u32"),
        norm_f16: norm_f16.clone(),
        model_id: model_id.to_owned(),
    };
    vectors::upsert(db.conn(), &rec).expect("upsert vector");
    arena
        .upsert_f16_bytes(item_id, sub_index, &norm_f16)
        .expect("arena upsert");
}

#[test]
#[allow(clippy::cast_possible_truncation)]
fn simsimd_f16_dot_parity_384d_and_768d() {
    for &dims in &[E5_DIMS, SIGLIP2_DIMS] {
        let q = seeded_unit_vec(dims, 42 + dims as u64);
        let q_bytes = f32_to_f16_le_bytes(&q);
        let q_f16: Vec<SimdF16> = q_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&pair| SimdF16(u16::from_le_bytes(pair)))
            .collect();

        // Check exact sign (identical ~ +1.0, negated ~ -1.0) and accuracy across 20 vectors.
        let identical = SimdF16::dot(&q_f16, &q_f16).expect("dot identical") as f32;
        assert!(
            (identical - 1.0).abs() < 5e-3,
            "dims={dims} identical={identical}"
        );

        let neg: Vec<SimdF16> = q
            .iter()
            .map(|&x| SimdF16(half::f16::from_f32(-x).to_bits()))
            .collect();
        let opposite = SimdF16::dot(&q_f16, &neg).expect("dot opposite") as f32;
        assert!(
            (opposite + 1.0).abs() < 5e-3,
            "dims={dims} opposite={opposite}"
        );

        let mut arena = VectorArena::new(dims);
        let mut ref_scores = Vec::new();
        for i in 0_u64..20 {
            let v = seeded_unit_vec(dims, 1000 + dims as u64 * 10 + i);
            let id = Uuid::from_u128(u128::from(i + 1));
            arena.upsert_f32(id, 0, &v).expect("upsert");

            let v_bytes = f32_to_f16_le_bytes(&v);
            let v_f16: Vec<SimdF16> = v_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&pair| SimdF16(u16::from_le_bytes(pair)))
                .collect();
            let simd_dot = SimdF16::dot(&q_f16, &v_f16).expect("dot") as f32;
            let ref_dot = dot_f32(&q, &v);
            assert!(
                (simd_dot - ref_dot).abs() < 5e-3,
                "dims={dims} i={i} simd={simd_dot} ref={ref_dot}"
            );
            ref_scores.push((id, ref_dot));
        }

        ref_scores.sort_by(|a, b| b.1.total_cmp(&a.1));
        let hits = arena.search(&q, None, 20);
        assert_eq!(hits.len(), 20);
        let simd_ids: Vec<Uuid> = hits.iter().map(|h| h.item_id).collect();
        let ref_ids: Vec<Uuid> = ref_scores.iter().map(|(id, _)| *id).collect();
        assert_eq!(simd_ids, ref_ids, "dims={dims} ranking mismatch");
    }
}

#[test]
fn arena_incremental_ops_swap_remove_and_hydrate() {
    let db = Database::in_memory().expect("db");
    let id1 = insert_test_item(&db, ItemKind::File, "one", "", "", None, &[]);
    let id2 = insert_test_item(&db, ItemKind::File, "two", "", "", None, &[]);
    let id3 = insert_test_item(&db, ItemKind::File, "three", "", "", None, &[]);

    let v1 = seeded_unit_vec(E5_DIMS, 1);
    let v2 = seeded_unit_vec(E5_DIMS, 2);
    let v3 = seeded_unit_vec(E5_DIMS, 3);
    let v1_alt = seeded_unit_vec(E5_DIMS, 99);

    let mut arena = VectorArena::new(E5_DIMS);
    store_vec(&db, &mut arena, id1, VectorSpace::TextE5, 0, &v1, "m");
    store_vec(&db, &mut arena, id2, VectorSpace::TextE5, 0, &v2, "m");
    store_vec(&db, &mut arena, id3, VectorSpace::TextE5, 0, &v3, "m");
    assert_eq!(arena.len(), 3);
    assert_eq!(arena.item_count(), 3);

    // Overwrite id1 in place and verify query matches v1_alt instead of v1.
    store_vec(&db, &mut arena, id1, VectorSpace::TextE5, 0, &v1_alt, "m");
    assert_eq!(arena.len(), 3);
    assert_eq!(arena.search(&v1_alt, None, 1)[0].item_id, id1);

    // Remove middle slot (id2) so id3 swap-moves into slot 1; verify id3 stays searchable!
    assert!(arena.remove_vector(id2, 0));
    assert!(!arena.remove_vector(id2, 0));
    assert_eq!(arena.len(), 2);
    assert_eq!(arena.item_count(), 2);
    assert_eq!(arena.search(&v3, None, 1)[0].item_id, id3);

    // Remove all sub-vectors of id1.
    let v1_sub = seeded_unit_vec(E5_DIMS, 77);
    arena.upsert_f32(id1, 1, &v1_sub).expect("upsert sub 1");
    assert_eq!(arena.len(), 3);
    assert_eq!(arena.remove_item(id1), 2);
    assert!(!arena.contains_item(id1));
    assert_eq!(arena.len(), 1);
    assert_eq!(arena.search(&v3, None, 5)[0].item_id, id3);

    // Hydrate from DB recovers id1 (v1_alt), id2 (v2), id3 (v3).
    let mut fresh = VectorArena::new(E5_DIMS);
    let loaded = fresh
        .hydrate_from_db(&db, VectorSpace::TextE5)
        .expect("hydrate");
    assert_eq!(loaded, 3);
    assert_eq!(fresh.search(&v1_alt, None, 1)[0].item_id, id1);
    assert_eq!(fresh.search(&v2, None, 1)[0].item_id, id2);
    assert_eq!(fresh.search(&v3, None, 1)[0].item_id, id3);

    // Allowed filter works cleanly.
    let allowed: HashSet<Uuid> = [id2].into_iter().collect();
    let filtered = fresh.search(&v3, Some(&allowed), 5);
    assert_eq!(filtered.len(), 1);
    assert_eq!(filtered[0].item_id, id2);
}

#[test]
fn video_maxsim_outperforms_mean_vector() {
    // Orthogonal basis directions in 768d.
    let mut target = vec![0.0_f32; SIGLIP2_DIMS];
    target[0] = 1.0;
    let mut noise_a = vec![0.0_f32; SIGLIP2_DIMS];
    noise_a[1] = 1.0;
    let mut noise_b = vec![0.0_f32; SIGLIP2_DIMS];
    noise_b[2] = 1.0;

    let mut mean_vec = vec![0.0_f32; SIGLIP2_DIMS];
    mean_vec[0] = 1.0;
    mean_vec[1] = 1.0;
    mean_vec[2] = 1.0;
    l2_normalize(&mut mean_vec);

    let video_id = Uuid::now_v7();
    let mean_id = Uuid::now_v7();

    let mut arena = VectorArena::new(SIGLIP2_DIMS);
    arena.upsert_f32(video_id, 0, &noise_a).expect("f0");
    arena.upsert_f32(video_id, 1, &target).expect("f1");
    arena.upsert_f32(video_id, 2, &noise_b).expect("f2");
    arena.upsert_f32(mean_id, 0, &mean_vec).expect("mean");

    let hits = arena.search(&target, None, 2);
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].item_id, video_id);
    assert_eq!(hits[0].best_sub_index, 1);
    assert!((hits[0].score - 1.0).abs() < 5e-3);
    assert_eq!(hits[1].item_id, mean_id);
    assert!(hits[0].score > hits[1].score + 0.35);
}

#[test]
fn siglip_calibration_monotonic_over_compressed_range() {
    let cal = SiglipCalibration::default();
    let dots = [0.03_f32, 0.10, 0.15, 0.22];
    let scores: Vec<f32> = dots.iter().map(|&d| cal.calibrated_score(d)).collect();

    for &s in &scores {
        assert!((0.0..=1.0).contains(&s), "score out of [0,1]: {s}");
    }
    for pair in scores.windows(2) {
        assert!(
            pair[1] > pair[0],
            "calibration must be strictly monotonic: {scores:?}"
        );
    }
    assert!(scores[0] < 0.05);
    assert!(scores[3] > 0.95);
    assert!((cal.calibrated_score(f32::NAN)).abs() < f32::EPSILON);

    // Optional calibration.json loading from directory.
    let tmp = tempfile::tempdir().expect("tempdir");
    assert_eq!(SiglipCalibration::load_from_dir(tmp.path()), cal);
    std::fs::write(
        tmp.path().join("calibration.json"),
        r#"{"logit_scale": 100.0, "logit_bias": -10.0}"#,
    )
    .expect("write calibration");
    let custom = SiglipCalibration::load_from_dir(tmp.path());
    assert!((custom.logit_scale - 100.0).abs() < 1e-6);
    assert!((custom.logit_bias + 10.0).abs() < 1e-6);
}

#[test]
fn e5_prefixes_and_masked_mean_pool_ignore_padding() {
    assert_eq!(
        e5_format_query("  boleto energia "),
        "query: boleto energia"
    );
    assert_eq!(
        e5_format_passage("  fatura de luz março "),
        "passage: fatura de luz março"
    );

    let seq_len = 4;
    let hidden = 3;
    let tokens_a = vec![
        1.0_f32, 2.0, 3.0, // active
        3.0, 4.0, 5.0, // active
        999.0, -999.0, 500.0, // padded
        -100.0, 200.0, -300.0, // padded
    ];
    let tokens_b = vec![
        1.0_f32, 2.0, 3.0, // active
        3.0, 4.0, 5.0, // active
        0.0, 0.0, 0.0, // padded
        42.0, 42.0, 42.0, // padded
    ];
    let mask = vec![1_i64, 1, 0, 0];

    let pool_a = masked_mean_pool(&tokens_a, seq_len, hidden, &mask);
    let pool_b = masked_mean_pool(&tokens_b, seq_len, hidden, &mask);
    assert_eq!(pool_a, vec![2.0, 3.0, 4.0]);
    assert_eq!(pool_a, pool_b);

    // f16 roundtrip sanity.
    let bytes = f32_to_f16_le_bytes(&pool_a);
    assert_eq!(f16_le_bytes_to_f32(&bytes).expect("decode"), pool_a);
    assert!(f16_le_bytes_to_f32(&[0_u8]).is_err());
}

#[test]
fn mock_text_embedder_prefers_semantically_related_sentences() {
    let e5 = MockTextEmbedder::new();
    let q = e5.embed_query("fatura de energia").expect("q");
    let related = e5
        .embed_passage("monthly electricity invoice receipt pdf")
        .expect("related");
    let unrelated = e5
        .embed_passage("mountain sunset beach forest landscape")
        .expect("unrelated");

    let sim_rel = dot_f32(&q, &related);
    let sim_unrel = dot_f32(&q, &unrelated);
    assert!(
        sim_rel > sim_unrel,
        "expected related ({sim_rel}) > unrelated ({sim_unrel})"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn hybrid_rrf_modes_fallback_cutoff_and_find_similar() {
    let db = Database::in_memory().expect("db");
    let visual = MockVisualEmbedder::new();
    let text = MockTextEmbedder::new();
    let mut v_arena = VectorArena::new(SIGLIP2_DIMS);
    let mut t_arena = VectorArena::new(E5_DIMS);

    let id_red_img = insert_test_item(
        &db,
        ItemKind::File,
        "crimson_poster.png",
        "abstract red artwork",
        "",
        Some("references"),
        &["artwork"],
    );
    let id_blue_img = insert_test_item(
        &db,
        ItemKind::File,
        "ocean_backdrop.png",
        "deep blue gradient",
        "",
        Some("references"),
        &["wallpaper"],
    );
    let id_invoice = insert_test_item(
        &db,
        ItemKind::File,
        "energy_bill_2026.pdf",
        "fatura de energia eletrica",
        "invoice receipt payment due",
        Some("documents"),
        &["finance"],
    );
    let id_link = insert_test_item(
        &db,
        ItemKind::Link,
        "Rust ONNX Runtime guide",
        "rust api compiler guide",
        "https://example.com/rust-onnx",
        Some("references"),
        &["rust"],
    );

    let red_img = solid_image(230, 20, 20);
    let blue_img = solid_image(20, 40, 235);
    store_vec(
        &db,
        &mut v_arena,
        id_red_img,
        VectorSpace::VisualSiglip2,
        0,
        &visual.embed_image(&red_img).expect("red img"),
        visual.model_id(),
    );
    store_vec(
        &db,
        &mut v_arena,
        id_blue_img,
        VectorSpace::VisualSiglip2,
        0,
        &visual.embed_image(&blue_img).expect("blue img"),
        visual.model_id(),
    );

    store_vec(
        &db,
        &mut t_arena,
        id_red_img,
        VectorSpace::TextE5,
        0,
        &text
            .embed_passage("crimson poster abstract red artwork")
            .expect("t"),
        text.model_id(),
    );
    store_vec(
        &db,
        &mut t_arena,
        id_blue_img,
        VectorSpace::TextE5,
        0,
        &text
            .embed_passage("ocean backdrop deep blue gradient")
            .expect("t"),
        text.model_id(),
    );
    store_vec(
        &db,
        &mut t_arena,
        id_invoice,
        VectorSpace::TextE5,
        0,
        &text
            .embed_passage("fatura de energia eletrica invoice receipt")
            .expect("t"),
        text.model_id(),
    );
    store_vec(
        &db,
        &mut t_arena,
        id_link,
        VectorSpace::TextE5,
        0,
        &text
            .embed_passage("rust onnx runtime guide compiler api")
            .expect("t"),
        text.model_id(),
    );

    // SearchMode::All combines FTS + Text + Visual.
    let all_res = hybrid_search(
        &db,
        &SearchQuery {
            q: "vermelho".to_owned(),
            mode: SearchMode::All,
            kind: None,
            status: None,
            category_slug: None,
            tag: None,
            limit: 10,
            cursor: None,
        },
        &v_arena,
        &t_arena,
        Some(&visual),
        Some(&text),
        0.15,
    )
    .expect("all search");
    assert_eq!(all_res.hits[0].item.id, id_red_img);
    assert!(all_res.hits[0].sources.contains(&SearchMatchSource::Visual));

    // SearchMode::Visual returns only calibrated matches >= visual_min_score.
    let vis_res = hybrid_search(
        &db,
        &SearchQuery {
            q: "red".to_owned(),
            mode: SearchMode::Visual,
            kind: None,
            status: None,
            category_slug: None,
            tag: None,
            limit: 10,
            cursor: None,
        },
        &v_arena,
        &t_arena,
        Some(&visual),
        None,
        0.50,
    )
    .expect("visual search");
    assert_eq!(vis_res.hits.len(), 1);
    assert_eq!(vis_res.hits[0].item.id, id_red_img);

    // SearchMode::Visual with unrelated query and strict cutoff filters everything out.
    let vis_empty = hybrid_search(
        &db,
        &SearchQuery {
            q: "invoice".to_owned(),
            mode: SearchMode::Visual,
            kind: None,
            status: None,
            category_slug: None,
            tag: None,
            limit: 10,
            cursor: None,
        },
        &v_arena,
        &t_arena,
        Some(&visual),
        None,
        0.50,
    )
    .expect("visual empty");
    assert_eq!(vis_empty.hits, []);

    // SearchMode::Text matches bilingual semantic document.
    let txt_res = hybrid_search(
        &db,
        &SearchQuery {
            q: "boleto imposto".to_owned(),
            mode: SearchMode::Text,
            kind: None,
            status: None,
            category_slug: None,
            tag: None,
            limit: 10,
            cursor: None,
        },
        &v_arena,
        &t_arena,
        None,
        Some(&text),
        0.15,
    )
    .expect("text search");
    assert_eq!(txt_res.hits[0].item.id, id_invoice);
    assert!(txt_res.hits[0].sources.contains(&SearchMatchSource::Text));

    // SearchMode::Links restricts strictly to ItemKind::Link.
    let links_res = hybrid_search(
        &db,
        &SearchQuery {
            q: "rust".to_owned(),
            mode: SearchMode::Links,
            kind: None,
            status: None,
            category_slug: None,
            tag: None,
            limit: 10,
            cursor: None,
        },
        &v_arena,
        &t_arena,
        Some(&visual),
        Some(&text),
        0.15,
    )
    .expect("links search");
    assert_eq!(links_res.hits.len(), 1);
    assert_eq!(links_res.hits[0].item.id, id_link);

    // Graceful FTS-only fallback when embedders are absent.
    let fts_only = hybrid_search(
        &db,
        &SearchQuery {
            q: "energy_bill".to_owned(),
            mode: SearchMode::All,
            kind: None,
            status: None,
            category_slug: None,
            tag: None,
            limit: 10,
            cursor: None,
        },
        &v_arena,
        &t_arena,
        None,
        None,
        0.15,
    )
    .expect("fts fallback");
    assert_eq!(fts_only.hits.len(), 1);
    assert_eq!(fts_only.hits[0].item.id, id_invoice);
    assert_eq!(fts_only.hits[0].sources, vec![SearchMatchSource::Fts]);

    // find_similar excludes self.
    let sim_res = find_similar(
        &db,
        id_red_img,
        &v_arena,
        &t_arena,
        SearchMode::All,
        10,
        0.0,
    )
    .expect("find_similar");
    assert!(!sim_res.hits.iter().any(|h| h.item.id == id_red_img));
    assert_ne!(sim_res.hits, []);

    // find_similar_to_image finds the matching red image.
    let img_sim = find_similar_to_image(&db, &red_img, &v_arena, &visual, 5, 0.50)
        .expect("find_similar_to_image");
    assert_eq!(img_sim.hits.len(), 1);
    assert_eq!(img_sim.hits[0].item.id, id_red_img);
}

#[test]
fn lazy_cpu_ai_manager_idle_unload_lifecycle() {
    let visual: Arc<dyn VisualEmbedder> = Arc::new(MockVisualEmbedder::new());
    let text: Arc<dyn TextEmbedder> = Arc::new(MockTextEmbedder::new());
    let manager = LazyCpuAiManager::with_mocks(Some(visual), Some(text));

    assert!(manager.is_visual_loaded());
    assert!(manager.is_text_loaded());

    let now = Instant::now();
    let _ = manager.visual_embedder_at(now).expect("visual");
    let _ = manager.text_embedder_at(now).expect("text");

    assert_eq!(
        manager.unload_if_idle(now + Duration::from_secs(10), Duration::from_secs(60)),
        (false, false)
    );
    assert_eq!(
        manager.unload_if_idle(now + Duration::from_secs(61), Duration::from_secs(60)),
        (true, true)
    );
    assert!(!manager.is_visual_loaded());
    assert!(!manager.is_text_loaded());

    // Reloads lazily on next request.
    assert!(manager.visual_embedder().is_ok());
    assert!(manager.text_embedder().is_ok());
    assert!(manager.is_visual_loaded());
    assert!(manager.is_text_loaded());
}

#[test]
#[ignore = "requires downloaded ONNX models via `casier models pull`"]
fn real_onnx_siglip2_and_e5_smoke() {
    let home = std::env::var("HOME").expect("HOME env");
    let models_dir = PathBuf::from(home).join(".local/share/casier/models");

    let siglip = Siglip2OrtEmbedder::load_from_dir(
        &models_dir.join("siglip2-base-patch16-256"),
        "siglip2-base-patch16-256",
        2,
    )
    .expect("load SigLIP 2 ONNX");
    assert!(!siglip.is_vision_subsession_loaded());
    assert!(!siglip.is_text_subsession_loaded());
    let img_emb = siglip.embed_image(&solid_image(200, 40, 40)).expect("img");
    assert!(siglip.is_vision_subsession_loaded());
    assert!(!siglip.is_text_subsession_loaded());
    let txt_emb = siglip.embed_text_visual("red square").expect("txt");
    assert!(siglip.is_text_subsession_loaded());
    assert_eq!(img_emb.len(), SIGLIP2_DIMS);
    assert_eq!(txt_emb.len(), SIGLIP2_DIMS);

    let e5 = E5OrtEmbedder::load_from_dir(
        &models_dir.join("multilingual-e5-small"),
        "multilingual-e5-small",
        2,
    )
    .expect("load E5 ONNX");
    let q = e5.embed_query("nota fiscal energia").expect("q");
    let p = e5.embed_passage("electricity invoice receipt").expect("p");
    assert_eq!(q.len(), E5_DIMS);
    assert_eq!(p.len(), E5_DIMS);
    assert!(dot_f32(&q, &p).is_finite());
}
