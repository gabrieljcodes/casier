//! Unit and integration tests for `casier-cli`.

use std::path::PathBuf;

use casier_cli::cli::{
    Cli, Command, ConfigCommand, GpuCommand, InboxKindArg, ModelsCommand, SearchModeArg,
    SimilarModeArg, ThunarCommand,
};
use casier_cli::client::{CliError, SseFrame, SseParser, decode_sse_event, encode_query_component};
use casier_cli::{
    build_inbox_request, config_cmd, format, resolve_ingest_path, select_reveal_path,
};
use casier_core::desktop::reveal::RevealOutcome;
use casier_core::desktop::thunar::{install_thunar_actions, uninstall_thunar_actions};
use casier_protocol::{
    CasierConfig, CpuRuntimeStatus, DoctorCheck, DoctorReport, DoctorStatus, DryRunAction,
    DryRunResponse, EventEntry, FileEntry, GpuActionResponse, GpuState, GpuTelemetry,
    InboxResponse, IngestResponse, Item, ItemDetail, ItemKind, ItemStatus, ItemSummary, LedgerOp,
    LedgerOpKind, ListItemsResponse, ModelKind, ModelStatusEntry, ModelStatusResponse,
    MoveResponse, PinResponse, RelatedItemSummary, RelationKind, SearchHit, SearchMatchSource,
    SearchMode, SearchResponse, SseEvent, StatusResponse, TagAssignment, TagSource,
    ThunarActionMode, ThunarActionResult, UndoResponse,
};
use clap::{CommandFactory, Parser};
use tempfile::TempDir;
use uuid::Uuid;

fn sample_item(id: Uuid, title: &str, status: ItemStatus) -> Item {
    Item {
        id,
        kind: ItemKind::File,
        status,
        title: title.to_owned(),
        summary: "Reference sheet for lighting.".to_owned(),
        body_text: "lighting study".to_owned(),
        origin_url: Some("https://example.org/ref.png".to_owned()),
        referrer_url: None,
        origin_domain: Some("example.org".to_owned()),
        category_slug: Some("references-visual".to_owned()),
        ai_confidence: Some(0.91),
        pinned: false,
        mirror_md_path: Some(
            "/home/user/Biblioteca/Notas & Links/lighting__01900000.md".to_owned(),
        ),
        transcript_source: None,
        transcript_lang: None,
        metadata_json: serde_json::json!({}),
        created_at: 1_700_000_000,
        updated_at: 1_700_000_010,
    }
}

fn sample_file(item_id: Uuid) -> FileEntry {
    FileEntry {
        item_id,
        group_id: None,
        is_sidecar_of: None,
        original_filename: "image.png".to_owned(),
        suggested_filename: Some("ref_lighting_study.png".to_owned()),
        current_path: "/home/user/Downloads/image.png".to_owned(),
        recent_symlink_path: Some("/home/user/Downloads/Recentes/image.png".to_owned()),
        mirror_md_path: None,
        mime_type: Some("image/png".to_owned()),
        ext: Some("png".to_owned()),
        size_bytes: 4096,
        blake3: Some("0123456789abcdef0123456789abcdef".to_owned()),
        phash: Some("deadbeef".to_owned()),
        dev_id: Some(1),
        inode: Some(42),
        thumb_key: None,
        cooling_until: Some(1_700_000_600),
        archived_at: None,
    }
}

fn sample_detail(id: Uuid) -> ItemDetail {
    ItemDetail {
        transcript_source: None,
        transcript_lang: None,
        bundle_file_count: None,
        bundle_total_bytes: None,
        bundle_archetype: None,
        vlm_job_status: None,
        faces: Vec::new(),
        item: sample_item(id, "Lighting Reference", ItemStatus::Archived),
        file: Some(sample_file(id)),
        event: None,
        tags: vec![TagAssignment {
            tag_id: 1,
            slug: "lighting".to_owned(),
            usage_count: 3,
            source: TagSource::Vlm,
        }],
        vectors: Vec::new(),
        relations: Vec::new(),
        ledger_ops: vec![LedgerOp {
            id: 7,
            batch_id: Uuid::from_u128(0x0190_0000_0000_7000_8000_0000_0000_0099),
            item_id: id,
            op_kind: LedgerOpKind::MoveRename,
            src_path: Some("/home/user/Downloads/image.png".to_owned()),
            dst_path: Some("/home/user/Biblioteca/Referências Visuais/ref.png".to_owned()),
            symlink_path: None,
            blake3_verified: Some("0123456789abcdef".to_owned()),
            undone_at: None,
            created_at: 1_700_000_020,
        }],
        sidecars: Vec::new(),
    }
}

#[test]
fn cli_definition_is_valid() {
    Cli::command().debug_assert();
}

#[test]
fn cli_parses_global_flags_and_subcommands() {
    let cli = Cli::try_parse_from([
        "casier",
        "--json",
        "--socket",
        "/tmp/custom.sock",
        "--config",
        "/tmp/casier.toml",
        "search",
        "lighting study",
        "--mode",
        "visual",
        "--category",
        "references-visual",
        "--tag",
        "concept-art",
        "--limit",
        "12",
    ])
    .expect("search should parse");
    assert!(cli.json);
    assert_eq!(cli.socket, Some(PathBuf::from("/tmp/custom.sock")));
    assert_eq!(cli.config, Some(PathBuf::from("/tmp/casier.toml")));
    match cli.command {
        Command::Search(args) => {
            assert_eq!(args.query, "lighting study");
            assert_eq!(args.mode, SearchModeArg::Visual);
            assert_eq!(args.category.as_deref(), Some("references-visual"));
            assert_eq!(args.tag.as_deref(), Some("concept-art"));
            assert_eq!(args.limit, 12);
        }
        other => panic!("unexpected command: {other:?}"),
    }

    let undo_default = Cli::try_parse_from(["casier", "undo"]).expect("undo default");
    match undo_default.command {
        Command::Undo { target } => assert_eq!(target, "last"),
        other => panic!("unexpected command: {other:?}"),
    }

    let ingest = Cli::try_parse_from(["casier", "ingest", "./doc.pdf", "--now", "--dry-run"])
        .expect("ingest should parse");
    match ingest.command {
        Command::Ingest(args) => {
            assert_eq!(args.path, PathBuf::from("./doc.pdf"));
            assert!(args.now);
            assert!(args.dry_run);
        }
        other => panic!("unexpected command: {other:?}"),
    }

    let id = Uuid::from_u128(0x0190_0000_0000_7000_8000_0000_0000_0001);
    let mv = Cli::try_parse_from([
        "casier",
        "move",
        &id.to_string(),
        "documents-pdfs",
        "--stem",
        "invoice-2026",
        "--json",
    ])
    .expect("move should parse with trailing --json");
    assert!(mv.json);
    match mv.command {
        Command::Move(args) => {
            assert_eq!(args.id, id);
            assert_eq!(args.category, "documents-pdfs");
            assert_eq!(args.stem.as_deref(), Some("invoice-2026"));
        }
        other => panic!("unexpected command: {other:?}"),
    }

    let cfg = Cli::try_parse_from(["casier", "config", "init", "--force"])
        .expect("config init should parse");
    match cfg.command {
        Command::Config(args) => match args.command {
            ConfigCommand::Init { force } => assert!(force),
            other => panic!("unexpected config subcommand: {other:?}"),
        },
        other => panic!("unexpected command: {other:?}"),
    }
}

#[test]
fn cli_parses_similar_and_models_subcommands() {
    let id = Uuid::from_u128(0x0190_0000_0000_7000_8000_0000_0000_0077);
    let sim_id = Cli::try_parse_from([
        "casier",
        "similar",
        &id.to_string(),
        "--mode",
        "visual",
        "--limit",
        "5",
    ])
    .expect("similar uuid should parse");
    match sim_id.command {
        Command::Similar(args) => {
            assert_eq!(args.target, id.to_string());
            assert_eq!(args.mode, SimilarModeArg::Visual);
            assert_eq!(args.limit, Some(5));
        }
        other => panic!("unexpected command: {other:?}"),
    }

    let sim_file = Cli::try_parse_from(["casier", "similar", "./shot.png", "--limit", "3"])
        .expect("similar file should parse");
    match sim_file.command {
        Command::Similar(args) => {
            assert_eq!(args.target, "./shot.png");
            assert_eq!(args.mode, SimilarModeArg::All);
            assert_eq!(args.limit, Some(3));
        }
        other => panic!("unexpected command: {other:?}"),
    }

    let models_list =
        Cli::try_parse_from(["casier", "models", "list", "--verify"]).expect("models list");
    match models_list.command {
        Command::Models(args) => match args.command {
            ModelsCommand::List { verify } => assert!(verify),
            other @ ModelsCommand::Pull { .. } => {
                panic!("unexpected models subcommand: {other:?}")
            }
        },
        other => panic!("unexpected command: {other:?}"),
    }

    let models_pull = Cli::try_parse_from([
        "casier",
        "models",
        "pull",
        "siglip2-base-patch16-256",
        "--verify",
    ])
    .expect("models pull ids");
    match models_pull.command {
        Command::Models(args) => match args.command {
            ModelsCommand::Pull {
                ids,
                all,
                verify,
                ..
            } => {
                assert_eq!(ids, vec!["siglip2-base-patch16-256"]);
                assert!(!all);
                assert!(verify);
            }
            other @ ModelsCommand::List { .. } => {
                panic!("unexpected models subcommand: {other:?}")
            }
        },
        other => panic!("unexpected command: {other:?}"),
    }

    let models_all =
        Cli::try_parse_from(["casier", "models", "pull", "--all"]).expect("models pull all");
    match models_all.command {
        Command::Models(args) => match args.command {
            ModelsCommand::Pull {
                ids,
                all,
                verify,
                ..
            } => {
                let empty: [String; 0] = [];
                assert_eq!(ids, empty);
                assert!(all);
                assert!(!verify);
            }
            other @ ModelsCommand::List { .. } => {
                panic!("unexpected models subcommand: {other:?}")
            }
        },
        other => panic!("unexpected command: {other:?}"),
    }
}

#[test]
fn cli_parses_gpu_subcommands() {
    for (arg, expected) in [
        ("status", GpuCommand::Status),
        ("drain", GpuCommand::Drain),
        ("evict", GpuCommand::Evict),
    ] {
        let parsed = Cli::try_parse_from(["casier", "gpu", arg]).expect("gpu subcommand");
        match parsed.command {
            Command::Gpu(args) => {
                assert_eq!(
                    std::mem::discriminant(&args.command),
                    std::mem::discriminant(&expected)
                );
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }
}

#[test]
fn format_gpu_status_and_action_render_cleanly() {
    let gpu = GpuTelemetry {
        state: GpuState::ModelLoaded,
        device_name: Some("RTX 4060".to_owned()),
        free_vram_mib: Some(2800),
        total_vram_mib: Some(8188),
        util_instant_pct: Some(62),
        util_avg_pct: Some(41.5),
        util_window_secs: 8,
        active_profile: "quality".to_owned(),
        loaded_model: Some("Qwen3-VL-8B".to_owned()),
        blocked_by_process: Some("blender".to_owned()),
        child_pid: Some(4242),
        preemptions: 3,
        is_remote: false,
        profile_label: None,
        active_job: None,
        recent_completions: Vec::new(),
        completed_session_count: 0,
        avg_secs_per_item: None,
        last_completed_filename: None,
        last_completed_category: None,
        last_completed_at: None,
        queue_pending: 0,
        cpu_queue_pending: 0,
    };
    let text = format::format_gpu_status(&gpu);
    assert!(text.contains("model_loaded"));
    assert!(text.contains("profile=quality"));
    assert!(text.contains("2800/8188 MiB free"));
    assert!(text.contains("41.5% avg (8s)"));
    assert!(text.contains("preemptions=3"));
    assert!(text.contains("pid      4242"));
    assert!(text.contains("blocked  blender"));

    let action = GpuActionResponse {
        state: GpuState::CoolingDown,
        message: "evicted llama-server".to_owned(),
    };
    assert_eq!(
        format::format_gpu_action(&action),
        "gpu      cooling_down  evicted llama-server"
    );
}

#[test]
fn cli_parses_add_subcommand_and_builds_request() {
    let url_cli = Cli::try_parse_from([
        "casier",
        "add",
        "https://github.com/rust-lang/rust",
        "--tag",
        "rust",
        "--tag",
        "compiler",
        "--title",
        "Rust Repo",
    ])
    .expect("add url");
    match url_cli.command {
        Command::Add(args) => {
            assert_eq!(args.kind, None);
            let req = build_inbox_request(&args);
            assert_eq!(req.kind, ItemKind::Link);
            assert_eq!(
                req.origin_url.as_deref(),
                Some("https://github.com/rust-lang/rust")
            );
            assert_eq!(req.body_text, "");
            assert_eq!(req.tags, vec!["rust", "compiler"]);
            assert_eq!(req.title.as_deref(), Some("Rust Repo"));
        }
        other => panic!("unexpected command: {other:?}"),
    }

    let event_cli = Cli::try_parse_from([
        "casier",
        "add",
        "Dentista amanhã às 14h30",
        "--kind",
        "event",
    ])
    .expect("add event");
    match event_cli.command {
        Command::Add(args) => {
            assert_eq!(args.kind, Some(InboxKindArg::Event));
            let req = build_inbox_request(&args);
            assert_eq!(req.kind, ItemKind::Event);
            assert_eq!(req.origin_url, None);
            assert_eq!(req.body_text, "Dentista amanhã às 14h30");
        }
        other => panic!("unexpected command: {other:?}"),
    }
}

#[test]
fn format_inbox_response_renders_mirror_ics_related_and_warnings() {
    let id = Uuid::from_u128(0x0190_0000_0000_7000_8000_0000_0000_0010);
    let rel_id = Uuid::from_u128(0x0190_0000_0000_7000_8000_0000_0000_0020);
    let resp = InboxResponse {
        item: sample_detail(id),
        related: vec![RelatedItemSummary {
            item_id: rel_id,
            kind: ItemKind::Link,
            title: "Rust Async Notes".to_owned(),
            origin_domain: Some("rust-lang.org".to_owned()),
            score: 0.742,
            relation: RelationKind::Semantic,
        }],
        event_exported: Some(PathBuf::from(
            "/home/user/Biblioteca/Compromissos/01900000.ics",
        )),
        warnings: vec!["yt-dlp missing; fell back to oEmbed".to_owned()],
    };
    let text = format::format_inbox_response(&resp);
    assert!(text.contains("added    id="));
    assert!(text.contains("tags     lighting"));
    assert!(text.contains("mirror   /home/user/Biblioteca/Notas & Links/lighting__01900000.md"));
    assert!(text.contains("ics      /home/user/Biblioteca/Compromissos/01900000.ics"));
    assert!(text.contains("related (1)"));
    assert!(text.contains("0.742"));
    assert!(text.contains("rust-lang.org"));
    assert!(text.contains("warnings (1)"));
    assert!(text.contains("yt-dlp missing; fell back to oEmbed"));
    assert!(serde_json::to_string(&resp).is_ok());
}

#[test]
fn formatters_core_views_produce_clean_output_and_valid_json() {
    let id = Uuid::from_u128(0x0190_0000_0000_7000_8000_0000_0000_0010);

    let status = StatusResponse {
        version: "0.1.0".to_owned(),
        dry_run: false,
        uptime_secs: 3_725,
        gpu: GpuTelemetry {
            state: GpuState::Idle,
            device_name: Some("RTX 4060".to_owned()),
            free_vram_mib: Some(7100),
            total_vram_mib: Some(8188),
            util_instant_pct: Some(5),
            util_avg_pct: Some(4.2),
            util_window_secs: 8,
            active_profile: "fast".to_owned(),
            loaded_model: None,
            blocked_by_process: None,
            child_pid: None,
            preemptions: 2,
            is_remote: false,
            profile_label: None,
            active_job: None,
            recent_completions: Vec::new(),
            completed_session_count: 0,
            avg_secs_per_item: None,
            last_completed_filename: None,
            last_completed_category: None,
            last_completed_at: None,
            queue_pending: 0,
            cpu_queue_pending: 0,
        },
        queued_jobs: 2,
        running_jobs: 1,
        failed_jobs: 0,
        total_items: 42,
        cooling_items: 3,
        needs_review_items: 1,
        watcher_active: true,
        cpu_ai: Some(CpuRuntimeStatus {
            visual_loaded: true,
            text_loaded: false,
            visual_vectors: 18,
            text_vectors: 42,
        }),
    };
    let status_text = format::format_status(&status);
    assert!(status_text.contains("casierd  0.1.0"));
    assert!(status_text.contains("watcher  active"));
    assert!(status_text.contains("cpu_ai   visual=loaded (18 vec)  text=unloaded (42 vec)"));
    assert!(status_text.contains("7100/8188 MiB free"));
    assert!(status_text.contains("preemptions=2"));
    assert!(serde_json::to_string(&status).is_ok());

    let detail = sample_detail(id);
    let detail_text = format::format_item_detail(&detail);
    assert!(detail_text.contains("Lighting Reference"));
    assert!(detail_text.contains("lighting(vlm)"));
    assert!(detail_text.contains("move_rename"));
    assert!(
        detail_text
            .contains("mirror     /home/user/Biblioteca/Notas & Links/lighting__01900000.md")
    );

    let search = SearchResponse {
        query: "lighting".to_owned(),
        mode: SearchMode::All,
        hits: vec![SearchHit {
            item: sample_item(id, "Lighting Reference", ItemStatus::Archived),
            file: Some(sample_file(id)),
            tags: vec!["lighting".to_owned()],
            score: 0.875,
            sources: vec![SearchMatchSource::Fts, SearchMatchSource::Visual],
            snippet: Some("warm rim lighting study".to_owned()),
        }],
        total_returned: 1,
        next_cursor: None,
        took_ms: 4,
    };
    let search_text = format::format_search(&search);
    assert!(search_text.contains("0.875"));
    assert!(search_text.contains("fts+visual"));
    assert!(search_text.contains("warm rim lighting study"));

    let list = ListItemsResponse {
        items: vec![ItemSummary {
            item: sample_item(id, "Lighting Reference", ItemStatus::Cooling),
            file: Some(sample_file(id)),
            tags: vec!["lighting".to_owned()],
            sidecar_exts: Vec::new(),
            summary_snippet: None,
            bundle_file_count: None,
            bundle_total_bytes: None,
            bundle_archetype: None,
        }],
        next_cursor: Some("cur1".to_owned()),
    };
    let list_text = format::format_item_list(&list);
    assert!(list_text.contains("cooling"));
    assert!(list_text.contains("next=cur1"));

    let review_text = format::format_review(&list.items, &[]);
    assert!(review_text.contains("cooling (1)"));
    assert_eq!(format::format_review(&[], &[]), "Review queue is empty.");
}

#[test]
fn formatters_mutations_and_events_produce_clean_output() {
    let id = Uuid::from_u128(0x0190_0000_0000_7000_8000_0000_0000_0010);
    let batch_id = Uuid::from_u128(0x0190_0000_0000_7000_8000_0000_0000_0099);
    let detail = sample_detail(id);

    let ingest_text = format::format_ingest(&IngestResponse {
        item: detail.clone(),
        duplicate_of: Some(id),
        dry_run: true,
    });
    assert!(ingest_text.contains("dry-run"));
    assert!(ingest_text.contains("duplicate of="));

    let dry_run = DryRunResponse {
        actions: vec![DryRunAction {
            item_id: Some(id),
            src_path: PathBuf::from("/tmp/video.mp4"),
            dst_path: PathBuf::from("/lib/video.mp4"),
            action: LedgerOpKind::MoveRename,
            reason: "deterministic ext".to_owned(),
            sidecars: vec![PathBuf::from("/tmp/video.srt")],
        }],
    };
    let dry_text = format::format_dry_run(&dry_run);
    assert!(dry_text.contains("move_rename"));
    assert!(dry_text.contains("video.srt"));

    let move_text = format::format_move(&MoveResponse {
        batch_id: batch_id.to_string(),
        moved: detail.ledger_ops.clone(),
        item: detail,
    });
    assert!(move_text.contains("ops=1"));

    assert_eq!(
        format::format_pin(&PinResponse {
            item_id: id,
            pinned: true
        }),
        format!("pinned  id={id}")
    );

    let undo_text = format::format_undo(&UndoResponse {
        batch_id,
        reverted_ops: 2,
        affected_items: vec![id],
    });
    assert!(undo_text.contains("reverted_ops=2"));

    let sse_text = format::format_sse_event(&SseEvent::LedgerExecuted {
        batch_id,
        ops_count: 3,
    });
    assert!(sse_text.contains("ledger_executed"));
    assert!(sse_text.contains("ops=3"));
}

#[test]
fn format_models_status_covers_all_states() {
    assert_eq!(
        format::format_models_status(&ModelStatusResponse { models: Vec::new() }),
        "No models configured."
    );
    let models = ModelStatusResponse {
        models: vec![
            ModelStatusEntry {
                id: "siglip2-base-patch16-256".to_owned(),
                kind: ModelKind::Visual,
                filename: "vision_model_quantized.onnx".to_owned(),
                path: PathBuf::from("/models/vision.onnx"),
                revision: "abc".to_owned(),
                expected_sha256: Some("deadbeef".to_owned()),
                installed: true,
                verified: true,
                size_bytes: Some(94_737_653),
                size_hint_mib: Some(90),
            },
            ModelStatusEntry {
                id: "qwen3-vl-4b".to_owned(),
                kind: ModelKind::Vlm,
                filename: "Qwen3VL-4B-Instruct-Q4_K_M.gguf".to_owned(),
                path: PathBuf::from("/models/qwen.gguf"),
                revision: "def".to_owned(),
                expected_sha256: Some("cafebabe".to_owned()),
                installed: true,
                verified: false,
                size_bytes: Some(4096),
                size_hint_mib: Some(2382),
            },
            ModelStatusEntry {
                id: "qwen3-vl-8b".to_owned(),
                kind: ModelKind::Vlm,
                filename: "Qwen3VL-8B-Instruct-Q4_K_M.gguf".to_owned(),
                path: PathBuf::from("/models/qwen8.gguf"),
                revision: "ghi".to_owned(),
                expected_sha256: None,
                installed: true,
                verified: false,
                size_bytes: Some(512),
                size_hint_mib: None,
            },
            ModelStatusEntry {
                id: "multilingual-e5-small".to_owned(),
                kind: ModelKind::Text,
                filename: "model.onnx".to_owned(),
                path: PathBuf::from("/models/model.onnx"),
                revision: "jkl".to_owned(),
                expected_sha256: Some("1234".to_owned()),
                installed: false,
                verified: false,
                size_bytes: None,
                size_hint_mib: Some(448),
            },
        ],
    };
    let models_text = format::format_models_status(&models);
    assert!(models_text.contains("siglip2-base-patch16-256"));
    assert!(models_text.contains("90.3 MiB"));
    assert!(models_text.contains("ok"));
    assert!(models_text.contains("unverified"));
    assert!(models_text.contains("unpinned"));
    assert!(models_text.contains("~448 MiB"));
    assert!(models_text.contains("3/4 model file(s) installed"));
}

#[test]
fn sse_parser_handles_split_chunks_multiline_data_and_comments() {
    let mut parser = SseParser::new();
    let empty: [SseFrame; 0] = [];

    assert_eq!(parser.push(b": keep-alive\n\n"), empty);
    assert_eq!(parser.push(b"event: item_up"), empty);
    assert_eq!(parser.push(b"dated\r\ndata: {\"a\":"), empty);
    let first = parser.push(b"1}\r\ndata: line2\r\n\r\n");
    assert_eq!(
        first,
        vec![SseFrame {
            event: Some("item_updated".to_owned()),
            data: "{\"a\":1}\nline2".to_owned(),
        }]
    );

    // Split CRLF directly at chunk boundary.
    assert_eq!(parser.push(b"data: hello\r"), empty);
    assert_eq!(parser.push(b"\n\r"), empty);
    let second = parser.push(b"\n");
    assert_eq!(
        second,
        vec![SseFrame {
            event: None,
            data: "hello".to_owned(),
        }]
    );

    // Tagged JSON payload decode.
    let tagged = SseEvent::Connected {
        version: "0.1.0".to_owned(),
    };
    let tagged_frame = SseFrame {
        event: None,
        data: serde_json::to_string(&tagged).expect("serialize SseEvent"),
    };
    assert_eq!(
        decode_sse_event(&tagged_frame).expect("decode tagged"),
        Some(tagged)
    );

    // Split Axum event/data payload decode.
    let item_id = Uuid::from_u128(0x0190_0000_0000_7000_8000_0000_0000_0042);
    let split_frame = SseFrame {
        event: Some("item_updated".to_owned()),
        data: format!("{{\"item_id\":\"{item_id}\",\"status\":\"archived\"}}"),
    };
    assert_eq!(
        decode_sse_event(&split_frame).expect("decode split"),
        Some(SseEvent::ItemUpdated {
            item_id,
            status: ItemStatus::Archived,
        })
    );
}

#[test]
fn config_init_load_and_path_helpers_work_in_tempdir() {
    let dir = TempDir::new().expect("tempdir");
    let cfg_path = dir.path().join("nested/casier/config.toml");

    let resolved = config_cmd::resolve_config_path(Some(&cfg_path)).expect("resolve");
    assert_eq!(resolved, cfg_path);

    let (default_cfg, existed) = config_cmd::load_config_or_default(&cfg_path).expect("default");
    assert!(!existed);
    assert_eq!(default_cfg, CasierConfig::default());

    let written = config_cmd::init_config(&cfg_path, false).expect("init config");
    assert_eq!(written, cfg_path);
    assert!(cfg_path.is_file());

    let err = config_cmd::init_config(&cfg_path, false).expect_err("refuse overwrite");
    assert!(matches!(err, CliError::ConfigExists { .. }));

    config_cmd::init_config(&cfg_path, true).expect("force overwrite");
    let (loaded, existed_after) = config_cmd::load_config_or_default(&cfg_path).expect("load");
    assert!(existed_after);
    assert_eq!(loaded, CasierConfig::default());

    let relative_file = dir.path().join("sample.txt");
    std::fs::write(&relative_file, b"ok").expect("write");
    let abs = resolve_ingest_path(&relative_file).expect("resolve ingest path");
    assert!(abs.starts_with('/'));

    assert_eq!(encode_query_component("a b/c+d"), "a%20b%2Fc%2Bd");
}

#[test]
fn cli_parses_reveal_thunar_and_doctor_subcommands() {
    let reveal = Cli::try_parse_from(["casier", "reveal", "./doc.pdf"]).expect("reveal");
    match reveal.command {
        Command::Reveal { target } => assert_eq!(target, "./doc.pdf"),
        other => panic!("unexpected command: {other:?}"),
    }

    let install = Cli::try_parse_from([
        "casier",
        "thunar",
        "install-actions",
        "--uca-path",
        "/tmp/uca.xml",
        "--bin",
        "/usr/local/bin/casier",
        "--with-ui",
        "--ui-bin",
        "/usr/local/bin/casier-ui",
        "--dry-run",
    ])
    .expect("thunar install-actions");
    match install.command {
        Command::Thunar(args) => match args.command {
            ThunarCommand::InstallActions {
                uca_path,
                bin,
                with_ui,
                ui_bin,
                dry_run,
            } => {
                assert_eq!(uca_path, Some(PathBuf::from("/tmp/uca.xml")));
                assert_eq!(bin, Some(PathBuf::from("/usr/local/bin/casier")));
                assert!(with_ui);
                assert_eq!(ui_bin, Some(PathBuf::from("/usr/local/bin/casier-ui")));
                assert!(dry_run);
            }
            other @ ThunarCommand::UninstallActions { .. } => {
                panic!("unexpected thunar subcommand: {other:?}")
            }
        },
        other => panic!("unexpected command: {other:?}"),
    }

    let uninstall = Cli::try_parse_from([
        "casier",
        "thunar",
        "uninstall-actions",
        "--uca-path",
        "/tmp/uca.xml",
        "--dry-run",
    ])
    .expect("thunar uninstall-actions");
    match uninstall.command {
        Command::Thunar(args) => match args.command {
            ThunarCommand::UninstallActions { uca_path, dry_run } => {
                assert_eq!(uca_path, Some(PathBuf::from("/tmp/uca.xml")));
                assert!(dry_run);
            }
            other @ ThunarCommand::InstallActions { .. } => {
                panic!("unexpected thunar subcommand: {other:?}")
            }
        },
        other => panic!("unexpected command: {other:?}"),
    }

    let doctor = Cli::try_parse_from(["casier", "--json", "doctor"]).expect("doctor");
    assert!(doctor.json);
    assert!(matches!(doctor.command, Command::Doctor));
}

#[test]
fn select_reveal_path_prefers_file_then_mirror_then_ics() {
    let id = Uuid::from_u128(0x0190_0000_0000_7000_8000_0000_0000_00aa);
    let mut detail = sample_detail(id);
    assert_eq!(
        select_reveal_path(&detail),
        Some(PathBuf::from("/home/user/Downloads/image.png"))
    );

    detail.file = None;
    assert_eq!(
        select_reveal_path(&detail),
        Some(PathBuf::from(
            "/home/user/Biblioteca/Notas & Links/lighting__01900000.md"
        ))
    );

    detail.item.mirror_md_path = None;
    detail.event = Some(EventEntry {
        item_id: id,
        dtstart_utc: 1_700_000_100,
        dtend_utc: None,
        timezone: "America/Sao_Paulo".to_owned(),
        all_day: false,
        location: None,
        rrule: None,
        ics_path: Some("/home/user/Biblioteca/Compromissos/ev.ics".to_owned()),
        reminded_at: None,
    });
    assert_eq!(
        select_reveal_path(&detail),
        Some(PathBuf::from("/home/user/Biblioteca/Compromissos/ev.ics"))
    );

    detail.event = None;
    assert_eq!(select_reveal_path(&detail), None);
}

#[test]
fn format_doctor_thunar_and_reveal_render_cleanly() {
    let report = DoctorReport::from_checks(vec![
        DoctorCheck {
            name: "sqlite".to_owned(),
            status: DoctorStatus::Ok,
            detail: "quick_check=ok, schema_version=2".to_owned(),
            hint: None,
        },
        DoctorCheck {
            name: "tesseract".to_owned(),
            status: DoctorStatus::Warn,
            detail: "missing language por".to_owned(),
            hint: Some("install por tessdata".to_owned()),
        },
        DoctorCheck {
            name: "ort_dylib".to_owned(),
            status: DoctorStatus::Fail,
            detail: "file not found".to_owned(),
            hint: Some("set ORT_DYLIB_PATH".to_owned()),
        },
    ]);
    assert_eq!(report.exit_code, 1);
    let doctor_text = format::format_doctor_report(&report);
    assert!(doctor_text.contains("OK      sqlite"));
    assert!(doctor_text.contains("WARN    tesseract"));
    assert!(doctor_text.contains("FAIL    ort_dylib"));
    assert!(doctor_text.contains("hint: set ORT_DYLIB_PATH"));
    assert!(doctor_text.contains("summary ok=1  warn=1  fail=1  exit=1"));
    let doctor_json = serde_json::to_string(&report).expect("doctor json");
    let roundtrip: DoctorReport = serde_json::from_str(&doctor_json).expect("doctor roundtrip");
    assert_eq!(roundtrip, report);

    let thunar = ThunarActionResult {
        mode: ThunarActionMode::Install,
        uca_path: PathBuf::from("/home/user/.config/Thunar/uca.xml"),
        resolved_path: PathBuf::from("/home/user/.dotfiles/Thunar/uca.xml"),
        followed_symlink: true,
        backup_path: Some(PathBuf::from("/home/user/.dotfiles/Thunar/uca.xml.bak.1")),
        actions_changed: 3,
        dry_run: true,
        xml_preview: Some("<actions>\n</actions>".to_owned()),
    };
    let thunar_text = format::format_thunar_result(&thunar);
    assert!(thunar_text.contains("dry-run install"));
    assert!(thunar_text.contains("(symlink)"));
    assert!(thunar_text.contains("backup   /home/user/.dotfiles/Thunar/uca.xml.bak.1"));
    assert!(thunar_text.contains("preview"));

    let shown = format::format_reveal_outcome(&RevealOutcome::Shown {
        path: PathBuf::from("/tmp/a b.png"),
        uri: "file:///tmp/a%20b.png".to_owned(),
    });
    assert!(shown.contains("revealed path=/tmp/a b.png"));
    assert!(shown.contains("uri=file:///tmp/a%20b.png"));

    let headless = format::format_reveal_outcome(&RevealOutcome::Unavailable {
        path: PathBuf::from("/tmp/a b.png"),
        reason: "no session bus".to_owned(),
    });
    assert!(headless.contains("/tmp/a b.png"));
    assert!(headless.contains("reveal unavailable: no session bus"));
}

#[test]
fn thunar_install_dry_run_and_uninstall_roundtrip_in_tempdir() {
    let dir = TempDir::new().expect("tempdir");
    let uca_path = dir.path().join("uca.xml");
    let bin = PathBuf::from("/usr/local/bin/casier");

    let dry_install = install_thunar_actions(&uca_path, &bin, true).expect("dry install");
    assert!(dry_install.dry_run);
    assert_eq!(dry_install.actions_changed, 3);
    assert!(dry_install.xml_preview.is_some());
    assert!(!uca_path.exists());

    let installed = install_thunar_actions(&uca_path, &bin, false).expect("install");
    assert_eq!(installed.actions_changed, 3);
    assert!(uca_path.is_file());
    let xml = std::fs::read_to_string(&uca_path).expect("read installed uca");
    assert!(xml.contains("casier-ingest"));
    assert!(xml.contains("casier-similar"));

    let dry_uninstall = uninstall_thunar_actions(&uca_path, true).expect("dry uninstall");
    assert!(dry_uninstall.dry_run);
    assert_eq!(dry_uninstall.actions_changed, 3);
    assert!(
        std::fs::read_to_string(&uca_path)
            .expect("read uca")
            .contains("casier-ingest")
    );

    let uninstalled = uninstall_thunar_actions(&uca_path, false).expect("uninstall");
    assert_eq!(uninstalled.actions_changed, 3);
    assert!(uninstalled.backup_path.is_some());
    let after = std::fs::read_to_string(&uca_path).expect("read after uninstall");
    assert!(!after.contains("casier-ingest"));
}
