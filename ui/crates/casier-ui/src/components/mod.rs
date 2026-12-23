//! Reusable Swiss Brutalism GPUI components for `casier-ui`.

pub mod capture_modal;
pub mod gpu_popover;
pub mod item_card;
pub mod move_picker;
pub mod quick_look;
pub mod settings_modal;
pub mod text_input;

pub use capture_modal::{
    CaptureModal, CaptureModalEvent, CaptureTab, InboxComposerEvent, InboxInlineComposer,
};
pub use gpu_popover::{GpuPillEvent, GpuPillView};
pub use item_card::{
    CARD_HEIGHT, CardCallbacks, LIST_ROW_HEIGHT, format_bytes, render_item_card,
    render_item_list_row,
};
pub use move_picker::{
    MovePicker, MovePickerEvent, MovePickerTarget, infer_extension,
    normalize_rename_preserving_ext,
};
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

#[cfg(test)]
mod tests {
    use super::*;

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
