//! Reusable Swiss Brutalism GPUI components for `casier-ui`.

pub mod capture_modal;
pub mod gpu_popover;
pub mod item_card;
pub mod move_picker;
pub mod people_modal;
pub mod quick_look;
pub mod settings_modal;
pub mod text_input;

pub use capture_modal::{
    CaptureModal, CaptureModalEvent, CaptureTab, InboxComposerEvent, InboxInlineComposer,
};
pub use gpu_popover::{GpuPillEvent, GpuPillView};
pub use item_card::{
    BundleChildCallbacks, CARD_HEIGHT, CardCallbacks, DragPathsPayload, LIST_ROW_HEIGHT,
    WAYLAND_DRAG_PROMOTE_THRESHOLD_PX, exceeds_drag_threshold, format_bytes,
    maybe_promote_wayland_drag, render_bundle_child_card, render_bundle_child_list_row,
    render_item_card, render_item_list_row,
};
pub use move_picker::{
    MovePicker, MovePickerEvent, MovePickerTarget, infer_extension,
    normalize_rename_preserving_ext,
};
pub use people_modal::{PeopleModal, PeopleModalEvent, PeopleTab};
pub use quick_look::{QuickLookEvent, QuickLookModal};
pub use settings_modal::{SettingsModal, SettingsModalEvent, SettingsTab};
pub use text_input::{TextInput, TextInputEvent, register_text_input_keybindings};

/// Section marker emitted by `casierd::audio_worker` separating transcripts inside `body_text`.
pub const TRANSCRIPT_MARKER: &str = "\n\n[TRANSCRIPT]\n";

/// Splits `items.body_text` into `(ocr_prefix, optional_transcript_text)`.
#[must_use]
pub fn split_body_and_transcript(body: &str) -> (&str, Option<&str>) {
    let trimmed = body.trim();
    if let Some(pos) = trimmed.find(TRANSCRIPT_MARKER) {
        let prefix = trimmed[..pos].trim();
        let transcript = trimmed[pos + TRANSCRIPT_MARKER.len()..].trim();
        (prefix, (!transcript.is_empty()).then_some(transcript))
    } else if let Some(rest) = trimmed.strip_prefix("[TRANSCRIPT]\n") {
        let transcript = rest.trim();
        ("", (!transcript.is_empty()).then_some(transcript))
    } else {
        (trimmed, None)
    }
}

/// Returns `true` when `detail` represents a video or audio file eligible for transcription.
#[must_use]
pub fn is_audio_or_video(detail: &casier_protocol::ItemDetail) -> bool {
    let Some(file) = detail.file.as_ref() else {
        return false;
    };
    if let Some(mime) = file.mime_type.as_deref() {
        let lower = mime.to_ascii_lowercase();
        if lower.starts_with("video/") || lower.starts_with("audio/") {
            return true;
        }
    }
    file.ext.as_deref().is_some_and(|e| {
        matches!(
            e.trim()
                .trim_start_matches('.')
                .to_ascii_lowercase()
                .as_str(),
            "mp4"
                | "mkv"
                | "webm"
                | "mov"
                | "avi"
                | "m4v"
                | "flv"
                | "wmv"
                | "ogv"
                | "ts"
                | "mp3"
                | "wav"
                | "ogg"
                | "opus"
                | "m4a"
                | "flac"
                | "aac"
                | "wma"
        )
    })
}

/// Formats the compact header metadata line for [`InspectorView`] and [`QuickLookModal`].
///
/// Bundles render as `FOLDER · <N> files · <size>` (localized via `i18n`); regular files render
/// as `<EXT> · <size>`. When `category_label` is provided it is appended with ` · `.
#[must_use]
pub fn format_item_header_meta(
    detail: &casier_protocol::ItemDetail,
    category_label: Option<&str>,
    strings: &crate::i18n::Strings,
) -> String {
    let base = match detail.item.kind {
        casier_protocol::ItemKind::Bundle => {
            let count = detail.bundle_file_count.unwrap_or(0);
            let bytes = detail
                .bundle_total_bytes
                .or_else(|| detail.file.as_ref().map(|f| f.size_bytes.max(0).cast_unsigned()))
                .unwrap_or(0);
            format!(
                "{} · {count} {} · {}",
                strings.bundle_badge_prefix,
                strings.bundle_files_unit,
                format_bytes(i64::try_from(bytes).unwrap_or(i64::MAX))
            )
        }
        casier_protocol::ItemKind::File => detail.file.as_ref().map_or_else(
            || detail.item.kind.as_str().to_ascii_uppercase(),
            |f| {
                format!(
                    "{} · {}",
                    f.ext.as_deref().unwrap_or("file").to_ascii_uppercase(),
                    format_bytes(f.size_bytes)
                )
            },
        ),
        _ => detail.item.kind.as_str().to_ascii_uppercase(),
    };
    match category_label.map(str::trim).filter(|s| !s.is_empty()) {
        Some(cat) => format!("{base} · {cat}"),
        None => base,
    }
}

/// Returns `(placeholder_text, highlight_pending)` for an empty AI summary based on `vlm_job_status`.
#[must_use]
pub fn ai_description_placeholder(
    detail: &casier_protocol::ItemDetail,
    strings: &crate::i18n::Strings,
) -> (&'static str, bool) {
    match detail.vlm_job_status {
        Some(casier_protocol::JobStatus::Running) => (strings.insp_ai_desc_running, true),
        Some(casier_protocol::JobStatus::Queued) => (strings.insp_ai_desc_queued, true),
        _ => (strings.insp_no_ai_desc, false),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_bundle_header_and_vlm_pending_placeholders() {
        use casier_protocol::{
            BundleArchetype, FileEntry, Item, ItemDetail, ItemKind, ItemStatus, JobStatus,
            UiLocale,
        };
        use uuid::Uuid;

        let id = Uuid::now_v7();
        let mut detail = ItemDetail {
            item: Item {
                id,
                kind: ItemKind::Bundle,
                status: ItemStatus::Archived,
                title: "Kittew".to_owned(),
                summary: String::new(),
                body_text: String::new(),
                origin_url: None,
                referrer_url: None,
                origin_domain: None,
                category_slug: Some("art-packs-collections".to_owned()),
                ai_confidence: Some(0.9),
                pinned: false,
                mirror_md_path: None,
                transcript_source: None,
                transcript_lang: None,
                metadata_json: serde_json::json!({}),
                created_at: 1,
                updated_at: 1,
            },
            file: Some(FileEntry {
                item_id: id,
                group_id: None,
                is_sidecar_of: None,
                original_filename: "Kittew".to_owned(),
                suggested_filename: None,
                current_path: "/tmp/Kittew".to_owned(),
                recent_symlink_path: None,
                mirror_md_path: None,
                mime_type: Some("inode/directory".to_owned()),
                ext: None,
                size_bytes: 2048,
                blake3: Some("bundle:abc".to_owned()),
                phash: None,
                dev_id: None,
                inode: None,
                thumb_key: None,
                cooling_until: None,
                archived_at: None,
            }),
            event: None,
            tags: Vec::new(),
            vectors: Vec::new(),
            relations: Vec::new(),
            ledger_ops: Vec::new(),
            sidecars: Vec::new(),
            transcript_source: None,
            transcript_lang: None,
            bundle_file_count: Some(500),
            bundle_total_bytes: Some(2048),
            bundle_archetype: Some(BundleArchetype::MediaPack),
            vlm_job_status: None,
            faces: Vec::new(),
        };

        let en = crate::i18n::strings(UiLocale::En);
        let pt = crate::i18n::strings(UiLocale::PtBr);
        assert_eq!(
            format_item_header_meta(&detail, Some("Art Packs"), en),
            "FOLDER · 500 files · 2 KB · Art Packs"
        );
        assert_eq!(
            format_item_header_meta(&detail, Some("Coleções"), pt),
            "PASTA · 500 arquivos · 2 KB · Coleções"
        );

        assert_eq!(ai_description_placeholder(&detail, en), (en.insp_no_ai_desc, false));
        detail.vlm_job_status = Some(JobStatus::Queued);
        assert_eq!(ai_description_placeholder(&detail, en), (en.insp_ai_desc_queued, true));
        detail.vlm_job_status = Some(JobStatus::Running);
        assert_eq!(ai_description_placeholder(&detail, pt), (pt.insp_ai_desc_running, true));
    }

    #[test]
    fn drag_threshold_promotes_only_at_or_above_6px() {
        let origin = gpui::point(gpui::px(100.0), gpui::px(100.0));
        assert!(!exceeds_drag_threshold(
            origin,
            gpui::point(gpui::px(103.0), gpui::px(104.0)),
            WAYLAND_DRAG_PROMOTE_THRESHOLD_PX,
        ));
        assert!(exceeds_drag_threshold(
            origin,
            gpui::point(gpui::px(106.0), gpui::px(100.0)),
            WAYLAND_DRAG_PROMOTE_THRESHOLD_PX,
        ));
        assert!(exceeds_drag_threshold(
            origin,
            gpui::point(gpui::px(104.5), gpui::px(104.5)),
            WAYLAND_DRAG_PROMOTE_THRESHOLD_PX,
        ));
    }

    #[test]
    fn splits_body_and_transcript_cleanly() {
        let (ocr, tr) = split_body_and_transcript("OCR text\n\n[TRANSCRIPT]\nHello world");
        assert_eq!(ocr, "OCR text");
        assert_eq!(tr, Some("Hello world"));

        let (ocr2, tr2) = split_body_and_transcript("[TRANSCRIPT]\nOnly speech");
        assert_eq!(ocr2, "");
        assert_eq!(tr2, Some("Only speech"));

        let (ocr3, tr3) = split_body_and_transcript("Plain OCR without speech");
        assert_eq!(ocr3, "Plain OCR without speech");
        assert_eq!(tr3, None);
    }
}
