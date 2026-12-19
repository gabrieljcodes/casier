//! Bounded CPU OCR via `tesseract` with strict language-code validation.

use std::ffi::OsString;
use std::time::Duration;

use image::imageops::FilterType;
use image::{DynamicImage, ImageFormat};
use tempfile::tempdir;
use tracing::warn;

use crate::error::{CoreError, CoreResult};
use crate::extract::subprocess::{DEFAULT_MAX_STDERR_BYTES, SubprocessError, run_bounded_command};

/// Runs `tesseract` OCR on `img`, downscaling when larger than
/// `max_image_edge_px`.
///
/// Language tokens must strictly match `[a-z_]+`. Returns `Ok(None)` when
/// `tesseract` is missing from `PATH` or detects no text.
pub async fn run_tesseract_ocr(
    img: &DynamicImage,
    languages: &[String],
    max_image_edge_px: u32,
    timeout: Duration,
    max_bytes: usize,
) -> CoreResult<Option<String>> {
    let lang_arg = validate_tesseract_languages(languages)?;
    let max_edge = max_image_edge_px.max(64);

    let tmp = tempdir()?;
    let png_path = tmp.path().join("ocr_input.png");

    let prepared = if img.width() > max_edge || img.height() > max_edge {
        img.resize(max_edge, max_edge, FilterType::Triangle)
    } else {
        img.clone()
    };
    let png_for_write = png_path.clone();
    tokio::task::spawn_blocking(move || {
        prepared
            .save_with_format(&png_for_write, ImageFormat::Png)
            .map_err(|err| CoreError::Validation(format!("ocr png write failed: {err}")))
    })
    .await
    .map_err(|err| {
        CoreError::Io(std::io::Error::other(format!(
            "ocr prep task failed: {err}"
        )))
    })??;

    let args = [
        png_path.as_os_str().to_owned(),
        OsString::from("stdout"),
        OsString::from("-l"),
        OsString::from(lang_arg),
        OsString::from("--psm"),
        OsString::from("3"),
    ];

    let output = match run_bounded_command(
        "tesseract",
        args,
        timeout,
        max_bytes,
        DEFAULT_MAX_STDERR_BYTES,
    )
    .await
    {
        Ok(out) => out,
        Err(SubprocessError::NotFound { .. }) => {
            warn!("tesseract binary not found; skipping OCR");
            return Ok(None);
        }
        Err(err) => return Err(err.into()),
    };

    drop(tmp);

    let text = String::from_utf8_lossy(&output.stdout);
    let trimmed = text.trim();
    if trimmed.is_empty() {
        Ok(None)
    } else {
        Ok(Some(trimmed.to_owned()))
    }
}

fn validate_tesseract_languages(languages: &[String]) -> CoreResult<String> {
    if languages.is_empty() {
        return Err(CoreError::InvalidInput(
            "ocr languages list cannot be empty".to_owned(),
        ));
    }
    for lang in languages {
        if lang.is_empty() || !lang.bytes().all(|b| b.is_ascii_lowercase() || b == b'_') {
            return Err(CoreError::InvalidInput(format!(
                "invalid tesseract language token `{lang}`: expected [a-z_]+"
            )));
        }
    }
    Ok(languages.join("+"))
}
