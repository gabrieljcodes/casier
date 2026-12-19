//! Bounded PDF text extraction (`pdftotext`) and cover rendering (`pdftoppm`).

use std::ffi::OsString;
use std::path::Path;
use std::time::Duration;

use image::DynamicImage;
use tempfile::tempdir;

use crate::error::{CoreError, CoreResult};
use crate::extract::subprocess::{
    DEFAULT_MAX_STDERR_BYTES, DEFAULT_MAX_STDOUT_BYTES, run_bounded_command,
    run_bounded_command_truncated,
};
use crate::extract::thumb::{DEFAULT_THUMB_MAX_EDGE, load_bounded_image};

/// Extracts UTF-8 text from pages `1..=max_pages` of a PDF via `pdftotext`,
/// stopping and killing the subprocess as soon as `max_bytes` is reached.
pub async fn extract_pdf_text(
    path: &Path,
    max_pages: u32,
    max_bytes: usize,
    timeout: Duration,
) -> CoreResult<String> {
    if max_pages == 0 {
        return Err(CoreError::InvalidInput(
            "pdf max_pages must be at least 1".to_owned(),
        ));
    }
    if max_bytes == 0 {
        return Err(CoreError::InvalidInput(
            "pdf max_bytes must be at least 1".to_owned(),
        ));
    }

    let args = [
        OsString::from("-f"),
        OsString::from("1"),
        OsString::from("-l"),
        OsString::from(max_pages.to_string()),
        OsString::from("-enc"),
        OsString::from("UTF-8"),
        path.as_os_str().to_owned(),
        OsString::from("-"),
    ];

    let output = run_bounded_command_truncated(
        "pdftotext",
        args,
        timeout,
        max_bytes,
        DEFAULT_MAX_STDERR_BYTES,
    )
    .await?;

    let bytes = if output.stdout_truncated {
        trim_incomplete_utf8_tail(&output.stdout)
    } else {
        &output.stdout[..]
    };

    let text = String::from_utf8_lossy(bytes);
    Ok(text.trim().to_owned())
}

/// Renders page 1 of a PDF to PNG via `pdftoppm` inside an isolated `TempDir`
/// and decodes it through [`load_bounded_image`].
pub async fn render_pdf_cover(path: &Path, timeout: Duration) -> CoreResult<DynamicImage> {
    let tmp = tempdir()?;
    let prefix = tmp.path().join("cover");
    let png_path = tmp.path().join("cover.png");

    let args = [
        OsString::from("-f"),
        OsString::from("1"),
        OsString::from("-l"),
        OsString::from("1"),
        OsString::from("-scale-to"),
        OsString::from(DEFAULT_THUMB_MAX_EDGE.to_string()),
        OsString::from("-png"),
        OsString::from("-singlefile"),
        path.as_os_str().to_owned(),
        prefix.as_os_str().to_owned(),
    ];

    let _ = run_bounded_command(
        "pdftoppm",
        args,
        timeout,
        DEFAULT_MAX_STDOUT_BYTES,
        DEFAULT_MAX_STDERR_BYTES,
    )
    .await?;

    let path_for_decode = png_path.clone();
    let img = tokio::task::spawn_blocking(move || load_bounded_image(&path_for_decode))
        .await
        .map_err(|err| {
            CoreError::Io(std::io::Error::other(format!("decode task failed: {err}")))
        })??;

    // `tmp` stays alive until decoding completes, then cleans up on drop.
    drop(tmp);
    Ok(img)
}

fn trim_incomplete_utf8_tail(bytes: &[u8]) -> &[u8] {
    match std::str::from_utf8(bytes) {
        Ok(_) => bytes,
        Err(err) => {
            if err.error_len().is_none() {
                &bytes[..err.valid_up_to()]
            } else {
                bytes
            }
        }
    }
}
