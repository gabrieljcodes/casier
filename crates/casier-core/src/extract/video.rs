//! Bounded video duration probing (`ffprobe`) and multi-keyframe extraction
//! (`ffmpeg`) at 15%, 50%, and 85% of duration for `MaxSim` visual search.

use std::ffi::OsString;
use std::path::Path;
use std::time::{Duration, Instant};

use image::DynamicImage;
use tempfile::tempdir;
use tracing::warn;

use crate::error::{CoreError, CoreResult};
use crate::extract::subprocess::{
    DEFAULT_MAX_STDERR_BYTES, DEFAULT_MAX_STDOUT_BYTES, SubprocessError, run_bounded_command,
};
use crate::extract::thumb::{DEFAULT_THUMB_MAX_EDGE, load_bounded_image};

const PROBE_MAX_STDOUT_BYTES: usize = 4 * 1024;
const KEYFRAME_FRACTIONS: [f64; 3] = [0.15, 0.50, 0.85];

/// Probes the container duration in seconds via `ffprobe`.
///
/// Returns `Ok(None)` when the container does not report a valid positive
/// finite duration.
pub async fn probe_video_duration_secs(path: &Path, timeout: Duration) -> CoreResult<Option<f64>> {
    probe_video_duration_secs_raw(path, timeout)
        .await
        .map_err(Into::into)
}

/// Extracts up to 3 representative keyframes (15%, 50%, 85% of duration, or a
/// single frame at `0.0s` when duration is unknown or `<= 1.0s`), scaled to at
/// most `512px` on the longest edge and decoded through [`load_bounded_image`].
pub async fn extract_video_keyframes(
    path: &Path,
    timeout: Duration,
) -> CoreResult<Vec<DynamicImage>> {
    let deadline = Instant::now() + timeout;
    let duration = match probe_video_duration_secs_raw(path, remaining_budget(deadline)?).await {
        Ok(val) => val,
        Err(err @ (SubprocessError::NotFound { .. } | SubprocessError::Timeout { .. })) => {
            return Err(err.into());
        }
        Err(err) => {
            warn!(path = %path.display(), error = %err, "ffprobe duration failed; falling back to t=0");
            None
        }
    };

    let timestamps: Vec<f64> = match duration {
        Some(secs) if secs > 1.0 => KEYFRAME_FRACTIONS.iter().map(|frac| secs * frac).collect(),
        _ => vec![0.0],
    };

    let tmp = tempdir()?;
    let scale_filter = format!(
        "scale='min({DEFAULT_THUMB_MAX_EDGE},iw)':'min({DEFAULT_THUMB_MAX_EDGE},ih)':force_original_aspect_ratio=decrease"
    );
    let mut frames = Vec::with_capacity(timestamps.len());

    for (idx, ts) in timestamps.iter().enumerate() {
        let out_path = tmp.path().join(format!("kf_{idx}.png"));
        let args = [
            OsString::from("-v"),
            OsString::from("error"),
            OsString::from("-y"),
            OsString::from("-ss"),
            OsString::from(format!("{ts:.3}")),
            OsString::from("-i"),
            path.as_os_str().to_owned(),
            OsString::from("-frames:v"),
            OsString::from("1"),
            OsString::from("-vf"),
            OsString::from(&scale_filter),
            out_path.as_os_str().to_owned(),
        ];

        let budget = remaining_budget(deadline)?;
        match run_bounded_command(
            "ffmpeg",
            args,
            budget,
            DEFAULT_MAX_STDOUT_BYTES,
            DEFAULT_MAX_STDERR_BYTES,
        )
        .await
        {
            Ok(_) => {}
            Err(err @ (SubprocessError::NotFound { .. } | SubprocessError::Timeout { .. })) => {
                return Err(err.into());
            }
            Err(err) => {
                warn!(path = %path.display(), ts, error = %err, "ffmpeg keyframe extraction failed");
                continue;
            }
        }

        let exists_non_empty = std::fs::metadata(&out_path).is_ok_and(|m| m.len() > 0);
        if !exists_non_empty {
            warn!(path = %path.display(), ts, "ffmpeg produced no keyframe output");
            continue;
        }

        let path_for_decode = out_path.clone();
        let img = tokio::task::spawn_blocking(move || load_bounded_image(&path_for_decode))
            .await
            .map_err(|err| {
                CoreError::Io(std::io::Error::other(format!("decode task failed: {err}")))
            })??;
        frames.push(img);
    }

    if frames.is_empty() {
        return Err(CoreError::Validation(format!(
            "failed to extract any video keyframes from {}",
            path.display()
        )));
    }

    drop(tmp);
    Ok(frames)
}

async fn probe_video_duration_secs_raw(
    path: &Path,
    timeout: Duration,
) -> Result<Option<f64>, SubprocessError> {
    let args = [
        OsString::from("-v"),
        OsString::from("error"),
        OsString::from("-show_entries"),
        OsString::from("format=duration"),
        OsString::from("-of"),
        OsString::from("default=noprint_wrappers=1:nokey=1"),
        path.as_os_str().to_owned(),
    ];

    let output = run_bounded_command(
        "ffprobe",
        args,
        timeout,
        PROBE_MAX_STDOUT_BYTES,
        DEFAULT_MAX_STDERR_BYTES,
    )
    .await?;

    let raw = String::from_utf8_lossy(&output.stdout);
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("n/a") {
        return Ok(None);
    }
    Ok(trimmed
        .parse::<f64>()
        .ok()
        .filter(|d| d.is_finite() && *d > 0.0))
}

/// Composes up to 3 extracted keyframes horizontally into a single `1×3` contact sheet
/// (preserving aspect ratio per cell, dark `#09090B` background) for video VLM triage.
#[must_use]
pub fn build_keyframe_contact_sheet(frames: &[DynamicImage]) -> Option<DynamicImage> {
    if frames.is_empty() {
        return None;
    }
    if frames.len() == 1 {
        return Some(frames[0].clone());
    }
    let slice = &frames[..frames.len().min(3)];
    let gap = 4_u32;
    let cell_h = slice
        .iter()
        .map(DynamicImage::height)
        .max()
        .unwrap_or(256)
        .clamp(64, 512);
    let resized: Vec<image::RgbaImage> = slice
        .iter()
        .map(|img| {
            let scaled = img.resize(512, cell_h, image::imageops::FilterType::Triangle);
            scaled.to_rgba8()
        })
        .collect();
    let total_w: u32 = resized
        .iter()
        .map(image::RgbaImage::width)
        .sum::<u32>()
        .saturating_add(gap.saturating_mul(u32::try_from(resized.len().saturating_sub(1)).unwrap_or(0)));
    let mut canvas = image::RgbaImage::from_pixel(total_w, cell_h, image::Rgba([9, 9, 11, 255]));
    let mut cursor_x = 0_u32;
    for tile in resized {
        let offset_y = (cell_h.saturating_sub(tile.height())) / 2;
        image::imageops::overlay(&mut canvas, &tile, i64::from(cursor_x), i64::from(offset_y));
        cursor_x = cursor_x.saturating_add(tile.width()).saturating_add(gap);
    }
    Some(DynamicImage::ImageRgba8(canvas))
}

fn remaining_budget(deadline: Instant) -> CoreResult<Duration> {
    let now = Instant::now();
    if now >= deadline {
        return Err(CoreError::Io(std::io::Error::new(
            std::io::ErrorKind::TimedOut,
            "video extraction timeout budget exhausted",
        )));
    }
    Ok(deadline - now)
}
