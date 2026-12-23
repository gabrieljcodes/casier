//! Offline audio/subtitle tests + ignored real RTX 4060 Vulkan `whisper-cli` smoke test.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use casier_core::audio::{
    AudioTranscriber, MockAudioTranscriber, TranscribeRequest, TranscriptOutput,
    WhisperCliTranscriber,
};
use casier_core::db::repos::{items as item_repo, jobs as job_repo};
use casier_core::db::{Database, fts};
use casier_core::extract::subtitles::{
    parse_ffprobe_streams_json, parse_subtitle_text, should_enqueue_audio_transcribe,
};
use casier_core::extract::video::build_keyframe_contact_sheet;
use casier_core::models::DEFAULT_MODEL_ARTIFACTS;
use casier_protocol::domain::{Item, ItemKind, ItemStatus, JobKind, TranscriptSource};
use image::{DynamicImage, Rgba, RgbaImage};
use uuid::Uuid;

#[test]
fn migration_v3_stores_transcript_meta_fts_and_audio_transcribe_job() {
    let mut db = Database::in_memory().expect("open in-memory db");
    let item_id = Uuid::now_v7();
    let item = Item {
        id: item_id,
        kind: ItemKind::File,
        status: ItemStatus::Archived,
        title: "podcast_ep1.mp3".to_owned(),
        summary: String::new(),
        body_text: String::new(),
        origin_url: None,
        referrer_url: None,
        origin_domain: None,
        category_slug: Some("audio".to_owned()),
        ai_confidence: None,
        pinned: false,
        mirror_md_path: None,
        transcript_source: None,
        transcript_lang: None,
        metadata_json: serde_json::json!({}),
        created_at: 100,
        updated_at: 100,
    };
    item_repo::insert(db.conn(), &item).expect("insert item");

    let job = job_repo::enqueue(
        db.conn(),
        &job_repo::EnqueueJob {
            item_id,
            kind: JobKind::AudioTranscribe,
            priority: 5,
            max_attempts: 3,
            run_after: 100,
        },
        100,
    )
    .expect("enqueue audio_transcribe");
    assert_eq!(job.kind, JobKind::AudioTranscribe);

    // Claim and simulate VramGate preemption -> 0 net increment to attempts.
    let claimed = job_repo::claim_next(db.conn_mut(), &[JobKind::AudioTranscribe], 101)
        .expect("claim job")
        .expect("job present");
    assert_eq!(claimed.attempts, 1);
    let requeued = job_repo::requeue_preempted(db.conn(), claimed.id, 115, "gpu busy")
        .expect("requeue preempted");
    assert_eq!(requeued.attempts, 0);

    item_repo::update_transcript_and_sync_fts(
        db.conn(),
        item_id,
        "[TRANSCRIPT]\nArquitetura local com Vulkan na RTX 4060.",
        TranscriptSource::Whisper,
        Some("pt"),
        120,
    )
    .expect("update transcript");

    let loaded = item_repo::get(db.conn(), item_id)
        .expect("get item")
        .expect("item exists");
    assert_eq!(loaded.transcript_source, Some(TranscriptSource::Whisper));
    assert_eq!(loaded.transcript_lang.as_deref(), Some("pt"));

    let hits = fts::search_fts(
        db.conn(),
        &fts::FtsSearchParams {
            query: "Vulkan".to_owned(),
            kind: None,
            status: None,
            category_slug: None,
            tag: None,
            limit: 10,
        },
    )
    .expect("fts search");
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].item_id, item_id);
}

#[test]
fn mock_audio_transcriber_supports_preemption_cancel() {
    let mock = MockAudioTranscriber::from_responses([Ok(TranscriptOutput {
        text: "hello".to_owned(),
        language: Some("en".to_owned()),
        segments: Vec::new(),
    })])
    .with_delay(Duration::from_secs(2));

    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_trigger = Arc::clone(&cancel);
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(40));
        cancel_trigger.store(true, Ordering::Release);
    });

    let req = TranscribeRequest {
        media_path: PathBuf::from("/tmp/dummy.mp4"),
        model_path: PathBuf::from("/tmp/dummy.bin"),
        vad_model_path: None,
        whisper_bin: "whisper-cli".to_owned(),
        use_gpu: true,
        language: "auto".to_owned(),
        no_speech_thold: 0.6,
        timeout: Duration::from_secs(5),
        write_srt_sidecar: false,
    };
    let err = mock.transcribe(&req, cancel).expect_err("must cancel");
    assert!(err.to_string().contains("preempted"));
}

#[test]
fn subtitle_parsers_contact_sheet_and_manifest_entries_are_valid() {
    assert_eq!(
        parse_subtitle_text("1\n00:00:01,000 --> 00:00:02,000\n<b>Hi</b>\n", "srt"),
        "Hi"
    );
    assert!(should_enqueue_audio_transcribe(Some(60.0), true, false, 900));
    assert!(!should_enqueue_audio_transcribe(Some(901.0), true, false, 900));
    let info = parse_ffprobe_streams_json(&serde_json::json!({
        "streams": [{ "index": 0, "codec_type": "audio", "codec_name": "opus" }]
    }));
    assert!(info.has_audio);
    assert!(info.text_subtitle.is_none());

    let f1 = DynamicImage::ImageRgba8(RgbaImage::from_pixel(160, 90, Rgba([255, 0, 0, 255])));
    let f2 = DynamicImage::ImageRgba8(RgbaImage::from_pixel(160, 90, Rgba([0, 255, 0, 255])));
    let f3 = DynamicImage::ImageRgba8(RgbaImage::from_pixel(160, 90, Rgba([0, 0, 255, 255])));
    let sheet = build_keyframe_contact_sheet(&[f1, f2, f3]).expect("contact sheet");
    assert!(sheet.width() >= 480);
    assert_eq!(sheet.height(), 90);

    for id in ["whisper-turbo", "whisper-large", "whisper-vad"] {
        let art = DEFAULT_MODEL_ARTIFACTS
            .iter()
            .find(|a| a.id == id)
            .unwrap_or_else(|| panic!("missing manifest artifact {id}"));
        assert!(art.expected_sha256.is_some());
        assert_eq!(art.revision.len(), 40);
    }
}

/// Live RTX 4060 Vulkan hardware smoke test (`cargo test -p casier-core --test audio_tests -- --ignored --nocapture`).
/// Requires `whisper-cli` in PATH and `casier models pull whisper-turbo` completed.
#[test]
#[ignore = "requires local whisper-cli + downloaded whisper-turbo & whisper-vad models + NVIDIA GPU"]
fn real_whisper_gpu_smoke() {
    let media_path = std::env::var("CASIER_TEST_MEDIA")
        .map(PathBuf::from)
        .expect("set CASIER_TEST_MEDIA=/path/to/short.mp4_or_wav");
    let models_dir = casier_protocol::expand_path(&std::path::PathBuf::from(
        "~/.local/share/casier/models",
    ))
    .expect("expand models dir");
    let model_path = models_dir.join("whisper/ggml-large-v3-turbo-q8_0.bin");
    let vad_path = models_dir.join("whisper/ggml-silero-v5.1.2.bin");
    assert!(model_path.is_file(), "run `casier models pull whisper-turbo` first");

    let req = TranscribeRequest {
        media_path,
        model_path,
        vad_model_path: vad_path.is_file().then_some(vad_path),
        whisper_bin: "whisper-cli".to_owned(),
        use_gpu: true,
        language: "auto".to_owned(),
        no_speech_thold: 0.60,
        timeout: Duration::from_secs(120),
        write_srt_sidecar: false,
    };

    let started = Instant::now();
    let out = WhisperCliTranscriber
        .transcribe(&req, Arc::new(AtomicBool::new(false)))
        .expect("whisper-cli gpu transcribe");
    let elapsed = started.elapsed();
    println!(
        "real_whisper_gpu_smoke: elapsed={elapsed:?} lang={:?} segments={} text_len={}",
        out.language,
        out.segments.len(),
        out.text.len()
    );
    assert!(!out.text.is_empty(), "expected non-empty transcript");
}
