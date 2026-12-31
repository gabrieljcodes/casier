//! Unit and round-trip tests for `casier-protocol`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use casier_protocol::{
    ApiError, BundleArchetype, CasierConfig, CpuRuntimeStatus, DoctorCheck, DoctorReport,
    DoctorStatus,
    DryRunAction, DryRunResponse, ErrorCode, EventEntry, EventInput, FileEntry, GpuActionResponse,
    GpuState, GpuTelemetry, InboxRequest, InboxResponse, IngestRequest, IngestResponse, Item,
    ItemDetail, ItemKind, ItemRelation, ItemStatus, ItemSummary, ItemTag, ItemVectorMeta, Job,
    JobKind, JobStatus, LedgerOp, LedgerOpKind, ListItemsQuery, ListItemsResponse, ModelKind,
    ModelStatusEntry, ModelStatusResponse, MoveRequest, MoveResponse, NotesMirrorMode, PinRequest,
    PinResponse, ProtocolError, RelatedItemSummary, RelationKind, RoutingFeedback, SearchHit,
    SearchMatchSource, SearchMode, SearchQuery, SearchResponse, SimilarFileRequest, SimilarQuery,
    SseEvent, StatusResponse, Tag, TagAssignment, TagSource, ThunarActionMode, ThunarActionResult,
    UndoRequest, UndoResponse, VectorRecord, VectorSpace, default_config_path_with_lookup,
    default_uds_path_with_lookup, expand_path_with_lookup,
};
use serde::Serialize;
use serde::de::DeserializeOwned;
use uuid::Uuid;

fn assert_enum_roundtrip<T>(variants: &[T], expected_strs: &[&str])
where
    T: Copy + Eq + std::fmt::Debug + std::fmt::Display + FromStr + Serialize + DeserializeOwned,
    T::Err: std::fmt::Debug,
{
    assert_eq!(variants.len(), expected_strs.len());
    for (&variant, &expected) in variants.iter().zip(expected_strs.iter()) {
        assert_eq!(variant.to_string(), expected);
        let parsed = T::from_str(expected).expect("valid string should parse");
        assert_eq!(parsed, variant);
        let json = serde_json::to_string(&variant).expect("serialize");
        assert_eq!(json, format!("\"{expected}\""));
        let decoded: T = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(decoded, variant);
    }
    assert!(T::from_str("definitely_invalid_value").is_err());
}

fn assert_json_roundtrip<T>(value: &T)
where
    T: PartialEq + std::fmt::Debug + Serialize + DeserializeOwned,
{
    let json = serde_json::to_string(value).expect("serialize");
    let decoded: T = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(&decoded, value);
}

#[test]
#[allow(clippy::too_many_lines)]
fn domain_enum_strings_match_sqlite_checks() {
    assert_enum_roundtrip(ItemKind::ALL, &["file", "link", "note", "event", "bundle"]);
    assert_enum_roundtrip(
        BundleArchetype::ALL,
        &[
            "media_pack",
            "app_game",
            "project",
            "doc_batch",
            "audio_batch",
            "mixed",
        ],
    );
    assert_enum_roundtrip(
        ItemStatus::ALL,
        &[
            "stabilizing",
            "queued_vlm",
            "cooling",
            "needs_review",
            "archived",
            "duplicate",
            "ignored",
            "missing",
        ],
    );
    assert_enum_roundtrip(TagSource::ALL, &["user", "rule", "vlm", "extractor", "face"]);
    assert_enum_roundtrip(VectorSpace::ALL, &["visual_siglip2", "text_e5"]);
    assert_enum_roundtrip(RelationKind::ALL, &["semantic", "duplicate_near", "user"]);
    assert_enum_roundtrip(
        JobKind::ALL,
        &[
            "cpu_extract",
            "cpu_ocr",
            "cpu_embed",
            "cpu_faces",
            "gpu_vlm",
            "audio_transcribe",
            "url_fetch",
        ],
    );
    assert_enum_roundtrip(
        JobStatus::ALL,
        &["queued", "running", "done", "failed", "cancelled"],
    );
    assert_enum_roundtrip(
        LedgerOpKind::ALL,
        &[
            "move_rename",
            "symlink_create",
            "quarantine_move",
            "user_override",
        ],
    );
    assert_enum_roundtrip(SearchMode::ALL, &["all", "visual", "text", "links"]);
    assert_enum_roundtrip(
        GpuState::ALL,
        &[
            "idle",
            "busy_external",
            "model_loaded",
            "cooling_down",
            "disabled",
            "unavailable",
        ],
    );
    assert_enum_roundtrip(
        &[
            ErrorCode::BadRequest,
            ErrorCode::ValidationFailed,
            ErrorCode::NotFound,
            ErrorCode::Conflict,
            ErrorCode::GpuBusy,
            ErrorCode::Unavailable,
            ErrorCode::Internal,
        ],
        &[
            "bad_request",
            "validation_failed",
            "not_found",
            "conflict",
            "gpu_busy",
            "unavailable",
            "internal",
        ],
    );
    assert_enum_roundtrip(
        &[
            SearchMatchSource::Fts,
            SearchMatchSource::Visual,
            SearchMatchSource::Text,
            SearchMatchSource::Exact,
            SearchMatchSource::Hybrid,
        ],
        &["fts", "visual", "text", "exact", "hybrid"],
    );
    assert_enum_roundtrip(
        ModelKind::ALL,
        &[
            "visual",
            "text",
            "vlm",
            "mmproj",
            "asr",
            "vad",
            "face_detector",
            "face_recognizer",
        ],
    );
    assert_enum_roundtrip(DoctorStatus::ALL, &["ok", "warn", "fail"]);
    assert_enum_roundtrip(ThunarActionMode::ALL, &["install", "uninstall"]);
}

#[test]
fn default_config_is_valid_and_reflects_approved_defaults() {
    let cfg = CasierConfig::default();
    cfg.validate().expect("default config must validate");

    assert_eq!(cfg.general.rename_language, "en");
    assert_eq!(cfg.general.tags_language, "en");
    assert_eq!(cfg.paths.library_dir, Path::new("~/Biblioteca"));
    assert_eq!(cfg.organizer.cooling_period_secs, 600);
    assert!(cfg.organizer.quarantine_ttl_days.is_none());
    assert!(cfg.ai_cpu.ocr.enabled);
    assert_eq!(cfg.ai_cpu.ocr.languages, vec!["eng", "por"]);
    assert_eq!(cfg.ai_cpu.visual_model, "siglip2-base-patch16-256");
    assert_eq!(cfg.ai_cpu.text_model, "multilingual-e5-small");
    assert_eq!(cfg.ai_cpu.idle_unload_secs, 60);
    assert_eq!(cfg.ai_cpu.max_concurrent_jobs, 2);
    assert_eq!(cfg.ai_cpu.subprocess_timeout_secs, 25);
    assert_eq!(cfg.ai_cpu.pdf_max_pages, 20);
    assert_eq!(cfg.ai_cpu.pdf_max_text_bytes, 262_144);
    assert_eq!(cfg.ai_cpu.archive_max_entries, 500);
    assert_eq!(cfg.ai_cpu.ocr_timeout_secs, 20);
    assert!((cfg.ai_cpu.visual_min_score - 0.15).abs() < f32::EPSILON);
    assert_eq!(cfg.ai_gpu.active_profile, "fast");
    assert_eq!(cfg.ai_gpu.max_gpu_util_avg_pct, 48);
    assert_eq!(cfg.ai_gpu.gpu_util_window_secs, 8);
    assert_eq!(cfg.ai_gpu.emergency_floor_vram_mib, 550);
    assert_eq!(cfg.mirror.notes_mode, NotesMirrorMode::Unidirectional);
    assert!(!cfg.server.http_enabled);

    let fast = &cfg.ai_gpu.profiles["fast"];
    assert_eq!(fast.model_id, "Qwen3-VL-4B");
    assert_eq!(fast.mmproj_quantization, "Q8_0");
    assert!(fast.flash_attn);
    assert_eq!(fast.cache_type_k, "q8_0");
    assert_eq!(fast.cache_type_v, "q8_0");
    assert_eq!(fast.ctx_size, 4096);
    assert_eq!(fast.parallel, 1);

    let quality = &cfg.ai_gpu.profiles["quality"];
    assert_eq!(quality.model_id, "Qwen3-VL-8B");
    assert_eq!(quality.mmproj_quantization, "Q8_0");
    assert_eq!(
        cfg.ai_gpu
            .effective_required_free_vram_mib()
            .expect("active profile"),
        fast.required_free_vram_mib
    );

    let slugs: Vec<&str> = cfg.categories.iter().map(|c| c.slug.as_str()).collect();
    assert_eq!(
        slugs,
        vec![
            "references-visual",
            "videos-clips",
            "documents-pdfs",
            "code-assets",
            "installers-archives",
        ]
    );
}

#[test]
fn config_toml_roundtrip_and_partial_override() {
    let cfg = CasierConfig::default();
    let encoded = cfg.to_toml_string().expect("serialize default config");
    let decoded = CasierConfig::from_toml_str(&encoded).expect("parse roundtrip config");
    assert_eq!(decoded, cfg);

    let partial = r#"
[general]
dry_run = true

[ai_gpu]
active_profile = "quality"
max_gpu_util_avg_pct = 50
"#;
    let parsed = CasierConfig::from_toml_str(partial).expect("partial TOML should fill defaults");
    assert!(parsed.general.dry_run);
    assert_eq!(parsed.ai_gpu.active_profile, "quality");
    assert_eq!(parsed.ai_gpu.max_gpu_util_avg_pct, 50);
    assert_eq!(
        parsed.ai_gpu.effective_required_free_vram_mib().unwrap(),
        6600
    );
    assert_eq!(parsed.categories.len(), 5);
}

#[test]
fn config_validation_rejects_invalid_values() {
    let mut dup = CasierConfig::default();
    let first = dup.categories[0].clone();
    dup.categories.push(first);
    assert!(matches!(
        dup.validate(),
        Err(ProtocolError::Validation { field, .. }) if field.contains("slug")
    ));

    let mut bad_slug = CasierConfig::default();
    bad_slug.categories[0].slug = "Bad_Slug!".to_owned();
    assert!(bad_slug.validate().is_err());

    let mut bad_folder = CasierConfig::default();
    bad_folder.categories[0].folder = "../escape".to_owned();
    assert!(bad_folder.validate().is_err());

    let mut bad_conf = CasierConfig::default();
    bad_conf.organizer.min_confidence_to_move = 1.5;
    assert!(bad_conf.validate().is_err());

    let mut zero_conf = CasierConfig::default();
    zero_conf.organizer.min_confidence_to_move = 0.0;
    assert!(zero_conf.validate().is_err());

    let mut nan_conf = CasierConfig::default();
    nan_conf.organizer.min_confidence_to_move = f32::NAN;
    assert!(nan_conf.validate().is_err());

    let mut bad_util = CasierConfig::default();
    bad_util.ai_gpu.max_gpu_util_avg_pct = 0;
    assert!(bad_util.validate().is_err());

    let mut bad_util_high = CasierConfig::default();
    bad_util_high.ai_gpu.max_gpu_util_avg_pct = 101;
    assert!(bad_util_high.validate().is_err());

    let mut unknown_profile = CasierConfig::default();
    unknown_profile.ai_gpu.active_profile = "nonexistent".to_owned();
    assert!(unknown_profile.validate().is_err());

    let mut empty_path = CasierConfig::default();
    empty_path.paths.downloads_dir = Path::new("").to_path_buf();
    assert!(empty_path.validate().is_err());

    let mut bad_glob = CasierConfig::default();
    bad_glob.organizer.ignore_globs.push("[unclosed".to_owned());
    assert!(bad_glob.validate().is_err());

    let mut trailing_escape = CasierConfig::default();
    trailing_escape
        .organizer
        .ignore_globs
        .push("foo\\".to_owned());
    assert!(trailing_escape.validate().is_err());

    let mut empty_ocr_langs = CasierConfig::default();
    empty_ocr_langs.ai_cpu.ocr.languages.clear();
    assert!(empty_ocr_langs.validate().is_err());
}

#[test]
fn path_expansion_handles_tilde_env_and_errors() {
    let mut env = HashMap::new();
    env.insert("HOME", "/home/alice");
    env.insert("XDG_RUNTIME_DIR", "/run/user/1000");
    env.insert("XDG_CONFIG_HOME", "/home/alice/.config");
    let lookup = |k: &str| env.get(k).map(|v| (*v).to_owned());

    assert_eq!(
        expand_path_with_lookup(Path::new("~"), lookup).unwrap(),
        Path::new("/home/alice")
    );
    assert_eq!(
        expand_path_with_lookup(Path::new("~/Biblioteca/Notas & Links"), lookup).unwrap(),
        Path::new("/home/alice/Biblioteca/Notas & Links")
    );
    assert_eq!(
        expand_path_with_lookup(Path::new("$XDG_RUNTIME_DIR/casier.sock"), lookup).unwrap(),
        Path::new("/run/user/1000/casier.sock")
    );
    assert_eq!(
        expand_path_with_lookup(Path::new("${HOME}/.cache/casier"), lookup).unwrap(),
        Path::new("/home/alice/.cache/casier")
    );
    assert!(matches!(
        expand_path_with_lookup(Path::new("$MISSING/file"), lookup),
        Err(ProtocolError::MissingEnvVar { var, .. }) if var == "MISSING"
    ));
    assert!(matches!(
        expand_path_with_lookup(Path::new("${UNCLOSED"), lookup),
        Err(ProtocolError::InvalidPath { .. })
    ));

    let expanded_paths = CasierConfig::default()
        .paths
        .expand_all_with_lookup(lookup)
        .unwrap();
    assert_eq!(
        expanded_paths.downloads_dir,
        Path::new("/home/alice/Downloads")
    );
    assert_eq!(
        default_config_path_with_lookup(lookup),
        Path::new("/home/alice/.config/casier/config.toml")
    );
    assert_eq!(
        default_uds_path_with_lookup(lookup),
        Path::new("/run/user/1000/casier.sock")
    );
}

fn sample_item(item_id: Uuid) -> Item {
    Item {
        id: item_id,
        kind: ItemKind::File,
        status: ItemStatus::Cooling,
        title: "Reference portrait".to_owned(),
        summary: "Dark hair lighting study".to_owned(),
        body_text: "OCR text".to_owned(),
        origin_url: Some("https://example.com/image.png".to_owned()),
        referrer_url: Some("https://example.com/gallery".to_owned()),
        origin_domain: Some("example.com".to_owned()),
        category_slug: Some("references-visual".to_owned()),
        ai_confidence: Some(0.91),
        pinned: false,
        mirror_md_path: None,
        transcript_source: None,
        transcript_lang: None,
        metadata_json: serde_json::json!({ "width": 1920, "height": 1080 }),
        created_at: 1_700_000_000,
        updated_at: 1_700_000_010,
    }
}

fn sample_file(item_id: Uuid, group_id: Uuid) -> FileEntry {
    FileEntry {
        item_id,
        group_id: Some(group_id),
        is_sidecar_of: None,
        original_filename: "image.png".to_owned(),
        suggested_filename: Some("ref_woman_black_hair.png".to_owned()),
        current_path: "/home/alice/Downloads/image.png".to_owned(),
        recent_symlink_path: Some("/home/alice/Downloads/Recentes/image.png".to_owned()),
        mirror_md_path: None,
        mime_type: Some("image/png".to_owned()),
        ext: Some("png".to_owned()),
        size_bytes: 123_456,
        blake3: Some("deadbeef".to_owned()),
        phash: Some("cafebabe".to_owned()),
        dev_id: Some(42),
        inode: Some(99),
        thumb_key: Some("thumb_1".to_owned()),
        cooling_until: Some(1_700_000_600),
        archived_at: None,
    }
}

fn sample_telemetry() -> GpuTelemetry {
    GpuTelemetry {
        state: GpuState::Idle,
        device_name: Some("NVIDIA GeForce RTX 4060".to_owned()),
        free_vram_mib: Some(7200),
        total_vram_mib: Some(8188),
        util_instant_pct: Some(12),
        util_avg_pct: Some(14.5),
        util_window_secs: 8,
        active_profile: "fast".to_owned(),
        loaded_model: None,
        blocked_by_process: None,
        child_pid: Some(4242),
        preemptions: 1,
        is_remote: false,
        profile_label: Some("Fast Local".to_owned()),
        active_job: None,
        recent_completions: Vec::new(),
        completed_session_count: 0,
        avg_secs_per_item: None,
        last_completed_filename: None,
        last_completed_category: None,
        last_completed_at: None,
        queue_pending: 0,
        cpu_queue_pending: 0,
    }
}

#[test]
fn domain_records_roundtrip_json() {
    let item_id = Uuid::now_v7();
    let batch_id = Uuid::now_v7();

    assert_json_roundtrip(&sample_item(item_id));
    assert_json_roundtrip(&sample_file(item_id, batch_id));
    assert_json_roundtrip(&EventEntry {
        item_id,
        dtstart_utc: 1_700_001_000,
        dtend_utc: Some(1_700_004_600),
        timezone: "America/Sao_Paulo".to_owned(),
        all_day: false,
        location: Some("Online".to_owned()),
        rrule: None,
        ics_path: Some("/home/alice/Biblioteca/Compromissos/a.ics".to_owned()),
        reminded_at: None,
    });
    let tag = Tag {
        id: 7,
        slug: "concept-art".to_owned(),
        usage_count: 12,
    };
    assert_json_roundtrip(&tag);
    assert_json_roundtrip(&ItemTag {
        item_id,
        tag_id: tag.id,
        source: TagSource::Vlm,
    });
    let vec_record = VectorRecord {
        item_id,
        space: VectorSpace::VisualSiglip2,
        sub_index: 0,
        dims: 2,
        norm_f16: vec![0, 1, 2, 3],
        model_id: "siglip2-base-patch16-256".to_owned(),
    };
    assert_json_roundtrip(&vec_record);
    assert_json_roundtrip(&vec_record.meta());
    assert_json_roundtrip(&ItemRelation {
        src_item_id: item_id,
        dst_item_id: batch_id,
        score: 0.87,
        relation: RelationKind::Semantic,
    });
    assert_json_roundtrip(&Job {
        id: 1,
        item_id,
        kind: JobKind::GpuVlm,
        status: JobStatus::Queued,
        priority: 10,
        attempts: 0,
        max_attempts: 5,
        run_after: 1_700_000_000,
        last_error: None,
        created_at: 1_700_000_000,
        updated_at: 1_700_000_000,
    });
    assert_json_roundtrip(&LedgerOp {
        id: 5,
        batch_id,
        item_id,
        op_kind: LedgerOpKind::MoveRename,
        src_path: Some("/a".to_owned()),
        dst_path: Some("/b".to_owned()),
        symlink_path: None,
        blake3_verified: Some("deadbeef".to_owned()),
        undone_at: None,
        created_at: 1_700_000_020,
    });
    assert_json_roundtrip(&RoutingFeedback {
        id: 9,
        item_id: Some(item_id),
        original_filename: Some("image.png".to_owned()),
        mime_type: Some("image/png".to_owned()),
        origin_domain: Some("example.com".to_owned()),
        summary_snippet: Some("portrait".to_owned()),
        predicted_category: Some("documents-pdfs".to_owned()),
        chosen_category: "references-visual".to_owned(),
        chosen_filename: Some("ref_woman_black_hair.png".to_owned()),
        embed_f16: Some(vec![0, 0]),
        created_at: 1_700_000_030,
    });
}

#[test]
fn status_search_and_detail_roundtrip_json() {
    let item_id = Uuid::now_v7();
    let batch_id = Uuid::now_v7();
    let item = sample_item(item_id);
    let file = sample_file(item_id, batch_id);
    let telemetry = sample_telemetry();

    assert_json_roundtrip(&StatusResponse {
        version: "0.1.0".to_owned(),
        dry_run: false,
        uptime_secs: 42,
        gpu: telemetry,
        queued_jobs: 2,
        running_jobs: 1,
        failed_jobs: 0,
        total_items: 100,
        cooling_items: 3,
        needs_review_items: 1,
        watcher_active: true,
        cpu_ai: Some(CpuRuntimeStatus {
            visual_loaded: true,
            text_loaded: false,
            visual_vectors: 42,
            text_vectors: 100,
        }),
    });

    let query: SearchQuery = serde_json::from_str(r#"{"q":"black hair"}"#).unwrap();
    assert_eq!(query.mode, SearchMode::All);
    assert_eq!(query.limit, 30);

    assert_json_roundtrip(&SearchResponse {
        query: query.q,
        mode: query.mode,
        hits: vec![SearchHit {
            item: item.clone(),
            file: Some(file.clone()),
            tags: vec!["concept-art".to_owned()],
            score: 0.94,
            sources: vec![SearchMatchSource::Fts, SearchMatchSource::Visual],
            snippet: Some("Dark hair lighting".to_owned()),
        }],
        total_returned: 1,
        next_cursor: None,
        took_ms: 4,
    });

    let vec_meta = ItemVectorMeta {
        item_id,
        space: VectorSpace::VisualSiglip2,
        sub_index: 0,
        dims: 2,
        model_id: "siglip2-base-patch16-256".to_owned(),
    };
    assert_json_roundtrip(&ItemDetail {
        transcript_source: None,
        transcript_lang: None,
        bundle_file_count: None,
        bundle_total_bytes: None,
        bundle_archetype: None,
        vlm_job_status: None,
        faces: vec![],
        item,
        file: Some(file),
        event: Some(EventEntry {
            item_id,
            dtstart_utc: 1_700_001_000,
            dtend_utc: None,
            timezone: "America/Sao_Paulo".to_owned(),
            all_day: false,
            location: None,
            rrule: None,
            ics_path: None,
            reminded_at: None,
        }),
        tags: vec![TagAssignment {
            tag_id: 7,
            slug: "concept-art".to_owned(),
            usage_count: 12,
            source: TagSource::Vlm,
        }],
        vectors: vec![vec_meta],
        relations: vec![],
        ledger_ops: vec![],
        sidecars: vec![],
    });
}

#[test]
fn mutation_and_event_dtos_roundtrip_json() {
    let item_id = Uuid::now_v7();
    let batch_id = Uuid::now_v7();
    let telemetry = sample_telemetry();

    assert_json_roundtrip(&InboxRequest {
        kind: ItemKind::Event,
        title: Some("Dentist".to_owned()),
        body_text: "Checkup".to_owned(),
        origin_url: None,
        tags: vec!["health".to_owned()],
        category_slug: None,
        event: Some(EventInput {
            dtstart_utc: 1_700_005_000,
            dtend_utc: None,
            timezone: "America/Sao_Paulo".to_owned(),
            all_day: false,
            location: None,
            rrule: None,
        }),
    });
    assert_json_roundtrip(&IngestRequest {
        path: "/home/alice/Downloads/image.png".to_owned(),
        origin_url: None,
        referrer_url: None,
        suggested_filename: None,
        tags: vec![],
        category_slug: None,
        now: true,
        dry_run: false,
    });
    assert_json_roundtrip(&MoveRequest {
        category_slug: "references-visual".to_owned(),
        new_filename: None,
        reason: Some("better match".to_owned()),
    });
    assert_json_roundtrip(&PinRequest { pinned: true });
    assert_json_roundtrip(&UndoRequest {
        batch_id: None,
        item_id: None,
        last: true,
    });
    assert_json_roundtrip(&UndoResponse {
        batch_id,
        reverted_ops: 2,
        affected_items: vec![item_id],
    });
    assert_json_roundtrip(&ApiError {
        code: ErrorCode::GpuBusy,
        message: "GPU occupied".to_owned(),
        details: Some(serde_json::json!({ "process": "blender" })),
    });
    assert_json_roundtrip(&SseEvent::GpuStateChanged { telemetry });
}

#[test]
fn marco1_dtos_roundtrip_json() {
    let item_id = Uuid::now_v7();
    let batch_id = Uuid::now_v7();
    let item = sample_item(item_id);
    let file = sample_file(item_id, batch_id);

    let list_q: ListItemsQuery = serde_json::from_str(r#"{"category":"videos-clips"}"#).unwrap();
    assert_eq!(list_q.category.as_deref(), Some("videos-clips"));
    assert!(list_q.limit.is_none());
    assert_json_roundtrip(&list_q);

    assert_json_roundtrip(&ListItemsResponse {
        items: vec![ItemSummary {
            item: item.clone(),
            file: Some(file.clone()),
            tags: vec!["video-code".to_owned()],
            sidecar_exts: vec!["srt".to_owned()],
            summary_snippet: Some("Code-driven video clip".to_owned()),
            bundle_file_count: None,
            bundle_total_bytes: None,
            bundle_archetype: None,
        }],
        next_cursor: Some("cursor_1".to_owned()),
    });

    assert_json_roundtrip(&DryRunResponse {
        actions: vec![DryRunAction {
            item_id: Some(item_id),
            src_path: PathBuf::from("/home/alice/Downloads/clip.mp4"),
            dst_path: PathBuf::from("/home/alice/Biblioteca/Vídeos & Clipes/clip.mp4"),
            action: LedgerOpKind::MoveRename,
            reason: "deterministic extension mp4".to_owned(),
            sidecars: vec![PathBuf::from("/home/alice/Downloads/clip.srt")],
        }],
    });

    let detail = ItemDetail {
        item,
        file: Some(file),
        event: None,
        tags: vec![],
        vectors: vec![],
        relations: vec![],
        ledger_ops: vec![],
        sidecars: vec![],
        transcript_source: None,
        transcript_lang: None,
        bundle_file_count: None,
        bundle_total_bytes: None,
        bundle_archetype: None,
        vlm_job_status: None,
        faces: vec![],
    };
    let op = LedgerOp {
        id: 1,
        batch_id,
        item_id,
        op_kind: LedgerOpKind::MoveRename,
        src_path: Some("/a".to_owned()),
        dst_path: Some("/b".to_owned()),
        symlink_path: None,
        blake3_verified: Some("deadbeef".to_owned()),
        undone_at: None,
        created_at: 1_700_000_020,
    };
    assert_json_roundtrip(&MoveResponse {
        batch_id: batch_id.to_string(),
        moved: vec![op],
        item: detail.clone(),
    });
    assert_json_roundtrip(&PinResponse {
        item_id,
        pinned: true,
    });
    assert_json_roundtrip(&IngestResponse {
        item: detail,
        duplicate_of: Some(batch_id),
        dry_run: true,
    });

    let empty_undo: UndoRequest = serde_json::from_str("{}").unwrap();
    assert_eq!(empty_undo, UndoRequest::default());
    assert_json_roundtrip(&UndoRequest {
        batch_id: None,
        item_id: Some(item_id),
        last: false,
    });

    assert_json_roundtrip(&SseEvent::Connected {
        version: "0.1.0".to_owned(),
    });
    assert_json_roundtrip(&SseEvent::LedgerExecuted {
        batch_id,
        ops_count: 2,
    });
}

#[test]
fn marco2_config_validation_and_dtos_roundtrip() {
    let legacy_m1_toml = r#"
[ai_cpu]
visual_model = "siglip2-base-patch16-256"
text_model = "multilingual-e5-small"
idle_unload_secs = 120
intra_op_threads = 2
"#;
    let cfg = CasierConfig::from_toml_str(legacy_m1_toml).expect("M1 TOML must load");
    assert_eq!(cfg.ai_cpu.max_concurrent_jobs, 2);
    assert_eq!(cfg.ai_cpu.subprocess_timeout_secs, 25);
    assert_eq!(cfg.ai_cpu.pdf_max_pages, 20);
    assert_eq!(cfg.ai_cpu.pdf_max_text_bytes, 262_144);
    assert_eq!(cfg.ai_cpu.archive_max_entries, 500);
    assert_eq!(cfg.ai_cpu.ocr_timeout_secs, 20);
    assert!((cfg.ai_cpu.visual_min_score - 0.15).abs() < f32::EPSILON);

    let mut bad = CasierConfig::default();
    bad.ai_cpu.max_concurrent_jobs = 0;
    assert!(bad.validate().is_err());

    let mut bad = CasierConfig::default();
    bad.ai_cpu.subprocess_timeout_secs = 0;
    assert!(bad.validate().is_err());

    let mut bad = CasierConfig::default();
    bad.ai_cpu.pdf_max_pages = 0;
    assert!(bad.validate().is_err());

    let mut bad = CasierConfig::default();
    bad.ai_cpu.pdf_max_text_bytes = 512;
    assert!(bad.validate().is_err());

    let mut bad = CasierConfig::default();
    bad.ai_cpu.archive_max_entries = 0;
    assert!(bad.validate().is_err());

    let mut bad = CasierConfig::default();
    bad.ai_cpu.ocr_timeout_secs = 0;
    assert!(bad.validate().is_err());

    for invalid_score in [-0.01_f32, 1.01, f32::NAN, f32::INFINITY] {
        let mut bad = CasierConfig::default();
        bad.ai_cpu.visual_min_score = invalid_score;
        assert!(bad.validate().is_err());
    }

    let mut boundary = CasierConfig::default();
    boundary.ai_cpu.visual_min_score = 0.0;
    assert!(boundary.validate().is_ok());
    boundary.ai_cpu.visual_min_score = 1.0;
    assert!(boundary.validate().is_ok());

    let sim_q: SimilarQuery = serde_json::from_str(r#"{"limit":5}"#).unwrap();
    assert!(sim_q.mode.is_none());
    assert_eq!(sim_q.limit, Some(5));
    assert_json_roundtrip(&sim_q);
    assert_json_roundtrip(&SimilarFileRequest {
        path: PathBuf::from("/home/alice/Downloads/ref.png"),
        limit: Some(10),
    });
    assert_json_roundtrip(&CpuRuntimeStatus::default());
    assert_json_roundtrip(&ModelStatusResponse {
        models: vec![ModelStatusEntry {
            id: "siglip2-base-patch16-256".to_owned(),
            kind: ModelKind::Visual,
            filename: "vision_model.onnx".to_owned(),
            path: PathBuf::from("/home/alice/.local/share/casier/models/vision_model.onnx"),
            revision: "main".to_owned(),
            expected_sha256: None,
            installed: false,
            verified: false,
            size_bytes: None,
            size_hint_mib: Some(350),
        }],
    });
}

#[test]
fn marco3_config_validation_and_dtos_roundtrip() {
    let legacy_m2_toml = r#"
[ai_gpu]
active_profile = "fast"

[ai_gpu.profiles.fast]
model_id = "Qwen3-VL-4B"
quantization = "Q4_K_M"
mmproj_quantization = "Q8_0"
required_free_vram_mib = 4200
ctx_size = 4096
flash_attn = true
cache_type_k = "q8_0"
cache_type_v = "q8_0"
parallel = 1
"#;
    let cfg = CasierConfig::from_toml_str(legacy_m2_toml).expect("M2 TOML must load");
    assert_eq!(cfg.ai_gpu.external_vram_spike_mib, 1024);
    assert_eq!(cfg.ai_gpu.max_untrusted_text_chars, 2400);
    assert_eq!(cfg.ai_gpu.max_canonical_tags, 64);
    assert_eq!(cfg.ai_gpu.few_shot_examples, 4);
    assert_eq!(cfg.ai_gpu.poll_interval_ms, 2000);
    assert_eq!(cfg.ai_gpu.preemption_backoff_secs, 15);
    assert_eq!(cfg.ai_gpu.shutdown_grace_secs, 5);
    let fast = &cfg.ai_gpu.profiles["fast"];
    assert_eq!(fast.reasoning_mode.as_deref(), Some("off"));
    assert_eq!(fast.image_max_tokens, Some(1024));
    assert_eq!(fast.startup_timeout_secs, 90);
    assert_eq!(fast.request_timeout_secs, 60);

    let mut bad = CasierConfig::default();
    bad.ai_gpu.profiles.get_mut("fast").unwrap().reasoning_mode = Some("invalid".to_owned());
    assert!(bad.validate().is_err());

    let mut bad = CasierConfig::default();
    bad.ai_gpu
        .profiles
        .get_mut("fast")
        .unwrap()
        .image_max_tokens = Some(32);
    assert!(bad.validate().is_err());

    let mut bad = CasierConfig::default();
    bad.ai_gpu
        .profiles
        .get_mut("fast")
        .unwrap()
        .startup_timeout_secs = 4;
    assert!(bad.validate().is_err());

    let mut bad = CasierConfig::default();
    bad.ai_gpu
        .profiles
        .get_mut("fast")
        .unwrap()
        .request_timeout_secs = 4;
    assert!(bad.validate().is_err());

    let mut bad = CasierConfig::default();
    bad.ai_gpu.external_vram_spike_mib = 32;
    assert!(bad.validate().is_err());

    let mut bad = CasierConfig::default();
    bad.ai_gpu.max_untrusted_text_chars = 128;
    assert!(bad.validate().is_err());

    let mut bad = CasierConfig::default();
    bad.ai_gpu.max_canonical_tags = 0;
    assert!(bad.validate().is_err());

    let mut bad = CasierConfig::default();
    bad.ai_gpu.few_shot_examples = 17;
    assert!(bad.validate().is_err());

    let mut bad = CasierConfig::default();
    bad.ai_gpu.poll_interval_ms = 100;
    assert!(bad.validate().is_err());

    let mut bad = CasierConfig::default();
    bad.ai_gpu.preemption_backoff_secs = 0;
    assert!(bad.validate().is_err());

    let mut bad = CasierConfig::default();
    bad.ai_gpu.shutdown_grace_secs = 0;
    assert!(bad.validate().is_err());

    // Ensure legacy M1/M2 GpuTelemetry JSON without child_pid/preemptions still deserializes.
    let legacy_telemetry: GpuTelemetry = serde_json::from_str(
        r#"{"state":"idle","device_name":null,"free_vram_mib":7000,"total_vram_mib":8188,"util_instant_pct":5,"util_avg_pct":6.5,"util_window_secs":8,"active_profile":"fast","loaded_model":null,"blocked_by_process":null}"#,
    )
    .unwrap();
    assert!(legacy_telemetry.child_pid.is_none());
    assert_eq!(legacy_telemetry.preemptions, 0);

    assert_json_roundtrip(&sample_telemetry());
    assert_json_roundtrip(&GpuActionResponse {
        state: GpuState::Idle,
        message: "evicted llama-server".to_owned(),
    });
}

#[test]
fn marco4_inbox_config_and_dtos_roundtrip() {
    let legacy_m3_toml = r"
[general]
dry_run = false
";
    let cfg = CasierConfig::from_toml_str(legacy_m3_toml).expect("M3 TOML must load");
    assert_eq!(cfg.inbox.url_timeout_secs, 15);
    assert_eq!(cfg.inbox.max_response_bytes, 8 * 1024 * 1024);
    assert_eq!(cfg.inbox.max_redirects, 5);
    assert_eq!(cfg.inbox.ytdlp_bin, "yt-dlp");
    assert_eq!(cfg.inbox.ytdlp_timeout_secs, 25);
    assert!((cfg.inbox.relation_min_score - 0.55).abs() < f32::EPSILON);
    assert_eq!(cfg.inbox.relation_max_count, 5);
    assert_eq!(cfg.inbox.reminder_poll_secs, 30);
    assert!(cfg.inbox.notifications_enabled);

    let mut bad = CasierConfig::default();
    bad.inbox.url_timeout_secs = 0;
    assert!(bad.validate().is_err());

    let mut bad = CasierConfig::default();
    bad.inbox.max_response_bytes = 512;
    assert!(bad.validate().is_err());

    let mut bad = CasierConfig::default();
    bad.inbox.max_redirects = 21;
    assert!(bad.validate().is_err());

    let mut bad = CasierConfig::default();
    bad.inbox.ytdlp_bin = "   ".to_owned();
    assert!(bad.validate().is_err());

    let mut bad = CasierConfig::default();
    bad.inbox.ytdlp_timeout_secs = 0;
    assert!(bad.validate().is_err());

    for invalid_score in [-0.01_f32, 1.01, f32::NAN, f32::INFINITY] {
        let mut bad = CasierConfig::default();
        bad.inbox.relation_min_score = invalid_score;
        assert!(bad.validate().is_err());
    }

    let mut bad = CasierConfig::default();
    bad.inbox.relation_max_count = 51;
    assert!(bad.validate().is_err());

    let mut bad = CasierConfig::default();
    bad.inbox.reminder_poll_secs = 0;
    assert!(bad.validate().is_err());

    let item_id = Uuid::now_v7();
    let related_id = Uuid::now_v7();
    let legacy_item: Item = serde_json::from_str(&format!(
        r#"{{"id":"{item_id}","kind":"note","status":"archived","title":"T","summary":"","body_text":"B","origin_url":null,"referrer_url":null,"origin_domain":null,"category_slug":null,"ai_confidence":null,"pinned":false,"metadata_json":{{}},"created_at":1,"updated_at":1}}"#
    ))
    .unwrap();
    assert!(legacy_item.mirror_md_path.is_none());

    let mut item = sample_item(item_id);
    item.mirror_md_path = Some("/home/alice/Biblioteca/Notas & Links/ref.md".to_owned());
    let detail = ItemDetail {
        item,
        file: None,
        event: None,
        tags: vec![],
        vectors: vec![],
        relations: vec![],
        ledger_ops: vec![],
        sidecars: vec![],
        transcript_source: None,
        transcript_lang: None,
        bundle_file_count: None,
        bundle_total_bytes: None,
        bundle_archetype: None,
        vlm_job_status: None,
        faces: vec![],
    };
    let related = RelatedItemSummary {
        item_id: related_id,
        kind: ItemKind::Link,
        title: "Related article".to_owned(),
        origin_domain: Some("example.com".to_owned()),
        score: 0.82,
        relation: RelationKind::Semantic,
    };
    assert_json_roundtrip(&related);
    assert_json_roundtrip(&InboxResponse {
        item: detail,
        related: vec![related],
        event_exported: Some(PathBuf::from("/home/alice/Biblioteca/Compromissos/ev.ics")),
        warnings: vec!["yt-dlp not found; fell back to OpenGraph".to_owned()],
    });
}

#[test]
fn marco5_doctor_and_thunar_dtos_roundtrip() {
    let ok_report = DoctorReport::from_checks(vec![DoctorCheck {
        name: "config".to_owned(),
        status: DoctorStatus::Ok,
        detail: "valid".to_owned(),
        hint: None,
    }]);
    assert_eq!(ok_report.ok_count, 1);
    assert_eq!(ok_report.warn_count, 0);
    assert_eq!(ok_report.fail_count, 0);
    assert_eq!(ok_report.exit_code, 0);
    assert_json_roundtrip(&ok_report);

    let warn_report = DoctorReport::from_checks(vec![
        DoctorCheck {
            name: "config".to_owned(),
            status: DoctorStatus::Ok,
            detail: "valid".to_owned(),
            hint: None,
        },
        DoctorCheck {
            name: "yt-dlp".to_owned(),
            status: DoctorStatus::Warn,
            detail: "missing".to_owned(),
            hint: Some("install yt-dlp".to_owned()),
        },
    ]);
    assert_eq!(warn_report.ok_count, 1);
    assert_eq!(warn_report.warn_count, 1);
    assert_eq!(warn_report.fail_count, 0);
    assert_eq!(warn_report.exit_code, 2);
    assert_json_roundtrip(&warn_report);

    let fail_report = DoctorReport::from_checks(vec![
        DoctorCheck {
            name: "yt-dlp".to_owned(),
            status: DoctorStatus::Warn,
            detail: "missing".to_owned(),
            hint: None,
        },
        DoctorCheck {
            name: "sqlite".to_owned(),
            status: DoctorStatus::Fail,
            detail: "corrupt".to_owned(),
            hint: Some("restore backup".to_owned()),
        },
    ]);
    assert_eq!(fail_report.ok_count, 0);
    assert_eq!(fail_report.warn_count, 1);
    assert_eq!(fail_report.fail_count, 1);
    assert_eq!(fail_report.exit_code, 1);
    assert_json_roundtrip(&fail_report);

    assert_json_roundtrip(&ThunarActionResult {
        mode: ThunarActionMode::Install,
        uca_path: PathBuf::from("/home/alice/.config/Thunar/uca.xml"),
        resolved_path: PathBuf::from("/home/alice/.dotfiles/config/Thunar/uca.xml"),
        followed_symlink: true,
        backup_path: Some(PathBuf::from(
            "/home/alice/.dotfiles/config/Thunar/uca.xml.bak.1700000000",
        )),
        actions_changed: 3,
        dry_run: true,
        xml_preview: Some("<actions/>".to_owned()),
    });
    assert_json_roundtrip(&ThunarActionResult {
        mode: ThunarActionMode::Uninstall,
        uca_path: PathBuf::from("/home/alice/.config/Thunar/uca.xml"),
        resolved_path: PathBuf::from("/home/alice/.config/Thunar/uca.xml"),
        followed_symlink: false,
        backup_path: None,
        actions_changed: 0,
        dry_run: false,
        xml_preview: None,
    });
}

#[test]
fn marco6_meta_views_and_backwards_compat_dtos() {
    use casier_protocol::{CategoryMeta, ListView, MetaResponse, ViewCounts};

    for view in ListView::ALL {
        let parsed: ListView = view.as_str().parse().expect("parse ListView");
        assert_eq!(parsed, *view);
        assert_json_roundtrip(view);
    }

    let meta = MetaResponse {
        categories: vec![CategoryMeta {
            slug: "videos-clips".to_owned(),
            folder: "Vídeos & Clipes".to_owned(),
            description: "Videos and clips".to_owned(),
            count: 7,
        }],
        counts: ViewCounts {
            total: 12,
            recent: 10,
            cooling: 2,
            needs_review: 1,
            inbox: 3,
            duplicates: 2,
            events: 1,
        },
        top_tags: vec![casier_protocol::api::TagMeta {
            slug: "video-code".to_owned(),
            count: 5,
        }],
        reserved_tags: vec![casier_protocol::api::TagMeta {
            slug: "nsfw".to_owned(),
            count: 2,
        }],
    };
    assert_json_roundtrip(&meta);

    // Backwards compatibility: legacy ItemSummary without sidecar_exts deserializes cleanly.
    let item_id = Uuid::now_v7();
    let item = sample_item(item_id);
    let legacy_summary_json = serde_json::json!({
        "item": item,
        "file": null,
        "tags": ["archival"]
    });
    let summary: ItemSummary = serde_json::from_value(legacy_summary_json).expect("legacy summary");
    assert_eq!(summary.sidecar_exts, Vec::<String>::new());

    // Backwards compatibility: legacy ItemDetail without sidecars deserializes cleanly.
    let legacy_detail_json = serde_json::json!({
        "item": summary.item,
        "file": null,
        "event": null,
        "tags": [],
        "vectors": [],
        "relations": [],
        "ledger_ops": []
    });
    let detail: ItemDetail = serde_json::from_value(legacy_detail_json).expect("legacy detail");
    assert_eq!(detail.sidecars, Vec::new());
}
