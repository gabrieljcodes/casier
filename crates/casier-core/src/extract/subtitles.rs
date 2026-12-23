//! Tier 1 zero-waste subtitle parsing (`.srt`, `.vtt`, `.ass`/`.ssa`),
//! container audio/subtitle stream probing (`ffprobe`), and embedded text
//! subtitle extraction (`ffmpeg`) prior to enqueueing GPU `audio_transcribe`.

use std::ffi::OsString;
use std::path::Path;
use std::time::Duration;

use serde_json::Value;

use crate::error::CoreResult;
use crate::extract::subprocess::{
    DEFAULT_MAX_STDERR_BYTES, DEFAULT_MAX_STDOUT_BYTES, run_bounded_command,
};

const PROBE_STREAMS_MAX_BYTES: usize = 64 * 1024;
const MAX_SUBTITLE_BYTES: usize = 2 * 1024 * 1024;

/// Audio-only file extensions eligible for `audio_transcribe` without video extraction.
pub const AUDIO_ONLY_EXTS: &[&str] = &["mp3", "wav", "ogg", "opus", "m4a", "flac", "aac", "wma"];

/// Video container extensions supported for subtitle probing and audio extraction.
pub const VIDEO_EXTS: &[&str] = &["mp4", "mkv", "webm", "mov", "avi", "m4v"];

/// Textual subtitle extensions accepted as sidecar transcripts.
pub const TEXT_SUBTITLE_EXTS: &[&str] = &["srt", "vtt", "ass", "ssa"];

/// Textual subtitle codecs extractable via `ffmpeg` into SRT/plain text.
const TEXT_SUBTITLE_CODECS: &[&str] = &["subrip", "srt", "ass", "ssa", "mov_text", "webvtt", "text"];

/// Returns `true` if `ext` is an audio-only media file extension.
#[must_use]
pub fn is_audio_only_ext(ext: &str) -> bool {
    let norm = ext.trim().trim_start_matches('.').to_ascii_lowercase();
    AUDIO_ONLY_EXTS.contains(&norm.as_str())
}

/// Returns `true` if `ext` is a video container extension.
#[must_use]
pub fn is_video_ext(ext: &str) -> bool {
    let norm = ext.trim().trim_start_matches('.').to_ascii_lowercase();
    VIDEO_EXTS.contains(&norm.as_str())
}

/// Returns `true` if `ext` is a supported textual subtitle extension.
#[must_use]
pub fn is_text_subtitle_ext(ext: &str) -> bool {
    let norm = ext.trim().trim_start_matches('.').to_ascii_lowercase();
    TEXT_SUBTITLE_EXTS.contains(&norm.as_str())
}

/// Pure eligibility predicate determining whether Tier 1 should enqueue `audio_transcribe`.
#[must_use]
pub fn should_enqueue_audio_transcribe(
    duration_secs: Option<f64>,
    has_audio: bool,
    has_subtitle: bool,
    max_transcribe_secs: u64,
) -> bool {
    if !has_audio || has_subtitle {
        return false;
    }
    let Some(dur) = duration_secs else {
        return false;
    };
    #[allow(clippy::cast_precision_loss)]
    let ok = dur.is_finite() && dur > 0.0 && dur <= max_transcribe_secs as f64;
    ok
}

/// Parsed clean text and optional detected language hint from a sidecar subtitle file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedSubtitle {
    /// Clean plain text without timestamps, cue headers, or styling markup.
    pub text: String,
    /// Optional language hint inferred from filename (e.g. `video.pt-BR.srt` -> `"pt-BR"`).
    pub lang_hint: Option<String>,
}

/// Extracts an optional language code hint from a sidecar filename like `clip.pt-BR.srt`.
#[must_use]
pub fn infer_subtitle_lang_from_filename(path: &Path) -> Option<String> {
    let name = path.file_name()?.to_str()?;
    let parts: Vec<&str> = name.split('.').collect();
    if parts.len() < 3 {
        return None;
    }
    let candidate = parts[parts.len() - 2].trim();
    let valid_len = (2..=8).contains(&candidate.len());
    let valid_chars = candidate
        .bytes()
        .all(|b| b.is_ascii_alphabetic() || b == b'-' || b == b'_');
    (valid_len && valid_chars).then(|| candidate.replace('_', "-"))
}

/// Reads and parses a sidecar subtitle file (`.srt`, `.vtt`, `.ass`, `.ssa`) up to `2 MiB`.
pub fn parse_subtitle_file(path: &Path) -> CoreResult<Option<ParsedSubtitle>> {
    let meta = std::fs::metadata(path)?;
    if meta.len() == 0 || meta.len() > MAX_SUBTITLE_BYTES as u64 {
        return Ok(None);
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let raw = std::fs::read_to_string(path)?;
    let cleaned = parse_subtitle_text(&raw, &ext);
    if cleaned.is_empty() {
        return Ok(None);
    }
    Ok(Some(ParsedSubtitle {
        text: cleaned,
        lang_hint: infer_subtitle_lang_from_filename(path),
    }))
}

/// Parses raw subtitle text for `srt`, `vtt`, `ass`, or `ssa` into clean searchable lines.
#[must_use]
pub fn parse_subtitle_text(raw: &str, ext: &str) -> String {
    let norm = ext.trim().trim_start_matches('.').to_ascii_lowercase();
    let text = raw.strip_prefix('\u{feff}').unwrap_or(raw);
    match norm.as_str() {
        "vtt" => parse_srt_or_vtt(text, true),
        "ass" | "ssa" => parse_ass(text),
        _ => parse_srt_or_vtt(text, false),
    }
}

fn parse_srt_or_vtt(raw: &str, is_vtt: bool) -> String {
    let mut lines_out: Vec<String> = Vec::new();
    let mut skip_vtt_block = false;

    for raw_line in raw.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            skip_vtt_block = false;
            continue;
        }
        if is_vtt {
            if line.starts_with("WEBVTT")
                || line.starts_with("NOTE")
                || line.starts_with("STYLE")
                || line.starts_with("REGION")
            {
                skip_vtt_block = true;
                continue;
            }
            if skip_vtt_block {
                continue;
            }
        }
        if line.contains("-->") {
            continue;
        }
        if line.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let stripped = strip_markup_tags(line);
        let collapsed = collapse_whitespace(&stripped);
        if collapsed.is_empty() {
            continue;
        }
        if lines_out.last().is_some_and(|prev| prev == &collapsed) {
            continue;
        }
        lines_out.push(collapsed);
    }

    lines_out.join("\n")
}

fn parse_ass(raw: &str) -> String {
    let mut lines_out: Vec<String> = Vec::new();
    let mut in_events = false;

    for raw_line in raw.lines() {
        let line = raw_line.trim();
        if line.starts_with('[') && line.ends_with(']') {
            in_events = line.eq_ignore_ascii_case("[Events]");
            continue;
        }
        if !in_events {
            continue;
        }
        let Some(rest) = line.strip_prefix("Dialogue:") else {
            continue;
        };
        // ASS Dialogue has 9 comma-separated metadata fields before Text.
        let mut parts = rest.splitn(10, ',');
        let Some(text_field) = parts.nth(9) else {
            continue;
        };
        let normalized_breaks = text_field
            .replace("\\N", "\n")
            .replace("\\n", "\n")
            .replace("\\h", " ");
        for sub in normalized_breaks.lines() {
            let stripped = strip_markup_tags(sub);
            let collapsed = collapse_whitespace(&stripped);
            if collapsed.is_empty() {
                continue;
            }
            if lines_out.last().is_some_and(|prev| prev == &collapsed) {
                continue;
            }
            lines_out.push(collapsed);
        }
    }

    lines_out.join("\n")
}

/// Strips ASS `{...}` override blocks and HTML/WebVTT `<...>` tags.
fn strip_markup_tags(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut in_brace = 0_usize;
    let mut in_angle = false;

    for ch in input.chars() {
        match ch {
            '{' => in_brace = in_brace.saturating_add(1),
            '}' => {
                in_brace = in_brace.saturating_sub(1);
            }
            '<' if in_brace == 0 => in_angle = true,
            '>' if in_angle => {
                in_angle = false;
                out.push(' ');
            }
            _ if in_brace == 0 && !in_angle => out.push(ch),
            _ => {}
        }
    }
    out
}

fn collapse_whitespace(input: &str) -> String {
    input.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Summary of audio & textual subtitle tracks reported by `ffprobe`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MediaStreamProbe {
    /// `true` if at least one `codec_type=audio` stream is present.
    pub has_audio: bool,
    /// Optional stream index + language code of the first embedded textual subtitle track.
    pub text_subtitle: Option<(usize, Option<String>)>,
}

/// Probes `path` via `ffprobe` for audio tracks and embedded textual subtitle streams.
pub async fn probe_media_streams(path: &Path, timeout: Duration) -> CoreResult<MediaStreamProbe> {
    let args = [
        OsString::from("-v"),
        OsString::from("error"),
        OsString::from("-show_entries"),
        OsString::from("stream=index,codec_type,codec_name:stream_tags=language"),
        OsString::from("-of"),
        OsString::from("json"),
        path.as_os_str().to_owned(),
    ];

    let output = run_bounded_command(
        "ffprobe",
        args,
        timeout,
        PROBE_STREAMS_MAX_BYTES,
        DEFAULT_MAX_STDERR_BYTES,
    )
    .await?;

    let parsed: Value = serde_json::from_slice(&output.stdout)?;
    Ok(parse_ffprobe_streams_json(&parsed))
}

/// Parses `ffprobe -show_entries stream=... -of json` output (unit-testable offline).
#[must_use]
pub fn parse_ffprobe_streams_json(parsed: &Value) -> MediaStreamProbe {
    let mut info = MediaStreamProbe::default();
    let Some(streams) = parsed.get("streams").and_then(Value::as_array) else {
        return info;
    };

    for stream in streams {
        let codec_type = stream
            .get("codec_type")
            .and_then(Value::as_str)
            .unwrap_or("");
        if codec_type == "audio" {
            info.has_audio = true;
        } else if codec_type == "subtitle" && info.text_subtitle.is_none() {
            let codec_name = stream
                .get("codec_name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_ascii_lowercase();
            if TEXT_SUBTITLE_CODECS.contains(&codec_name.as_str())
                && let Some(idx) = stream
                    .get("index")
                    .and_then(Value::as_u64)
                    .and_then(|v| usize::try_from(v).ok())
            {
                let lang = stream
                    .get("tags")
                    .and_then(|t| t.get("language"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("und"))
                    .map(str::to_owned);
                info.text_subtitle = Some((idx, lang));
            }
        }
    }
    info
}

/// Extracts an embedded textual subtitle stream to clean plain text via `ffmpeg`.
pub async fn extract_embedded_subtitle(
    path: &Path,
    stream_index: usize,
    timeout: Duration,
) -> CoreResult<Option<String>> {
    let args = [
        OsString::from("-v"),
        OsString::from("error"),
        OsString::from("-i"),
        path.as_os_str().to_owned(),
        OsString::from("-map"),
        OsString::from(format!("0:{stream_index}")),
        OsString::from("-f"),
        OsString::from("srt"),
        OsString::from("-"),
    ];

    let output = run_bounded_command(
        "ffmpeg",
        args,
        timeout,
        DEFAULT_MAX_STDOUT_BYTES,
        DEFAULT_MAX_STDERR_BYTES,
    )
    .await?;

    let raw = String::from_utf8_lossy(&output.stdout);
    let cleaned = parse_subtitle_text(&raw, "srt");
    Ok((!cleaned.is_empty()).then_some(cleaned))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_srt_vtt_and_ass_cleanly() {
        let srt = "\u{feff}1\n00:00:01,000 --> 00:00:03,000\n<i>Olá</i> mundo!\n\n2\n00:00:03,500 --> 00:00:05,000\nOlá mundo!\n\n3\n00:00:05,200 --> 00:00:07,000\nSecond line.\n";
        assert_eq!(parse_subtitle_text(srt, "srt"), "Olá mundo!\nSecond line.");

        let vtt = "WEBVTT\nKind: captions\n\nNOTE ignore this comment\n\n00:00:00.000 --> 00:00:02.000\n<c.yellow>First cue</c>\n\n00:00:02.000 --> 00:00:04.000\nSecond cue\n";
        assert_eq!(parse_subtitle_text(vtt, "vtt"), "First cue\nSecond cue");

        let ass = "[Script Info]\nTitle: Demo\n\n[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\nDialogue: 0,0:00:01.00,0:00:03.00,Default,,0,0,0,,{\\an8\\i1}Hello\\NWorld!\n";
        assert_eq!(parse_subtitle_text(ass, "ass"), "Hello\nWorld!");
    }

    #[test]
    fn infers_language_and_eligibility_properly() {
        assert_eq!(
            infer_subtitle_lang_from_filename(Path::new("/tmp/video.pt-BR.srt")).as_deref(),
            Some("pt-BR")
        );
        assert_eq!(
            infer_subtitle_lang_from_filename(Path::new("/tmp/video.srt")),
            None
        );

        assert!(should_enqueue_audio_transcribe(Some(120.0), true, false, 900));
        assert!(!should_enqueue_audio_transcribe(Some(901.0), true, false, 900));
        assert!(!should_enqueue_audio_transcribe(Some(120.0), false, false, 900));
        assert!(!should_enqueue_audio_transcribe(Some(120.0), true, true, 900));
        assert!(!should_enqueue_audio_transcribe(None, true, false, 900));
    }

    #[test]
    fn parses_ffprobe_streams_ignoring_bitmap_subtitles() {
        let json: Value = serde_json::json!({
            "streams": [
                { "index": 0, "codec_type": "video", "codec_name": "h264" },
                { "index": 1, "codec_type": "audio", "codec_name": "aac" },
                { "index": 2, "codec_type": "subtitle", "codec_name": "hdmv_pgs_subtitle" },
                { "index": 3, "codec_type": "subtitle", "codec_name": "subrip", "tags": { "language": "por" } }
            ]
        });
        let info = parse_ffprobe_streams_json(&json);
        assert!(info.has_audio);
        assert_eq!(info.text_subtitle, Some((3, Some("por".to_owned()))));
    }
}
