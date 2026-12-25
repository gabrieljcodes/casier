//! Hardened Tier 1 CPU extractors: bounded subprocess execution, thumbnails,
//! perceptual hashing, `SigLIP` 2 tensor prep, PDF/video/archive inspection, and
//! optional `tesseract` OCR under a shared concurrency semaphore.

pub mod archive;
pub mod bundle;
pub mod faces;
pub mod ocr;
pub mod pdf;
pub mod subprocess;
pub mod subtitles;
pub mod thumb;
pub mod video;

use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use casier_protocol::config::CasierConfig;
use image::DynamicImage;
use tokio::sync::Semaphore;

use crate::error::{CoreError, CoreResult};

pub use archive::{MAX_ARCHIVE_ENTRY_NAME_LEN, list_archive_entries};
pub use bundle::{
    BUNDLE_HASH_PREFIX, BundleExtracted, BundleScanResult, MAX_BUNDLE_DEPTH, MAX_BUNDLE_ENTRIES,
    build_bundle_collage_2x2, build_bundle_manifest_text, default_category_for_archetype,
    extract_bundle, is_bundle_manifest_hash, scan_bundle_metadata, strip_bundle_hash_prefix,
};
pub use faces::{
    ALIGNED_FACE_SIZE, ARCFACE_REF_112, ArcFaceOrtEmbedder, DetectedFace, FACE_CROP_SIZE,
    FaceAiRuntime, FaceDetector, FaceEmbedder, MockFaceDetector, MockFaceEmbedder,
    ScrfdOrtDetector, Similarity2D, align_face_112x112, estimate_similarity_5pt,
    is_safe_face_crop_key, process_item_faces, should_skip_illustrated, write_face_crop_webp,
};
pub use ocr::run_tesseract_ocr;
pub use pdf::{extract_pdf_text, render_pdf_cover};
pub use subprocess::{
    BoundedOutput, DEFAULT_MAX_STDERR_BYTES, DEFAULT_MAX_STDOUT_BYTES,
    DEFAULT_SUBPROCESS_TIMEOUT_SECS, SubprocessError, run_bounded_command,
};
pub use subtitles::{
    AUDIO_ONLY_EXTS, MediaStreamProbe, ParsedSubtitle, TEXT_SUBTITLE_EXTS, VIDEO_EXTS,
    extract_embedded_subtitle, infer_subtitle_lang_from_filename, is_audio_only_ext,
    is_text_subtitle_ext, is_video_ext, parse_ffprobe_streams_json, parse_subtitle_file,
    parse_subtitle_text, probe_media_streams, should_enqueue_audio_transcribe,
};
pub use thumb::{
    DEFAULT_PREVIEW_MAX_EDGE, DEFAULT_THUMB_MAX_EDGE, MAX_IMAGE_ALLOC_BYTES, MAX_IMAGE_HEIGHT,
    MAX_IMAGE_WIDTH, MAX_PREVIEW_EDGE, SIGLIP_IMAGE_SIZE, apply_exif_orientation_code,
    compute_phash_hex, encode_webp_preview, load_bounded_image, phash_hamming_distance,
    prepare_siglip_image_tensor, write_webp_thumbnail,
};
pub use video::{
    build_keyframe_contact_sheet, extract_video_keyframes, probe_video_duration_secs,
};

/// Default maximum concurrent Tier 1 CPU extraction/OCR jobs.
pub const DEFAULT_MAX_CONCURRENT_JOBS: usize = 2;

/// Output produced by [`CpuExtractor::extract_file`].
#[derive(Debug, Default)]
pub struct ExtractedContent {
    /// Relative thumbnail key (`"<2>/<blake3>.webp"`) under `cache_dir/thumbs`.
    pub thumb_key: Option<String>,
    /// 64-bit DCT perceptual hash (`16`-char lowercase hex).
    pub phash: Option<String>,
    /// Extracted document/archive/plain text content.
    pub text_content: Option<String>,
    /// Extracted OCR text (populated separately via [`CpuExtractor::run_ocr_for_images`]).
    pub ocr_text: Option<String>,
    /// Representative decoded images (1 for image/PDF, up to 3 keyframes for video).
    pub visual_images: Vec<DynamicImage>,
    /// Probed video duration in seconds, when applicable.
    pub duration_secs: Option<f64>,
    /// Primary visual width in pixels, when known.
    pub width: Option<u32>,
    /// Primary visual height in pixels, when known.
    pub height: Option<u32>,
    /// Non-fatal extraction warnings captured during processing.
    pub warnings: Vec<String>,
}

/// Semaphore-bounded coordinator for Tier 1 CPU extraction and OCR work.
#[derive(Debug, Clone)]
pub struct CpuExtractor {
    semaphore: Arc<Semaphore>,
    max_concurrent_jobs: usize,
}

impl CpuExtractor {
    /// Creates an extractor capped at `max_concurrent_jobs` simultaneous jobs
    /// (clamped to at least `1`).
    #[must_use]
    pub fn new(max_concurrent_jobs: usize) -> Self {
        let permits = max_concurrent_jobs.max(1);
        Self {
            semaphore: Arc::new(Semaphore::new(permits)),
            max_concurrent_jobs: permits,
        }
    }

    /// Creates an extractor sized from `config.ai_cpu.max_concurrent_jobs`.
    #[must_use]
    pub fn from_config(config: &CasierConfig) -> Self {
        Self::new(config.ai_cpu.max_concurrent_jobs)
    }

    /// Returns the configured concurrency limit.
    #[must_use]
    pub fn max_concurrent_jobs(&self) -> usize {
        self.max_concurrent_jobs
    }

    /// Extracts metadata, thumbnail, `pHash`, text, and visual frames for `path`
    /// while holding a concurrency permit.
    pub async fn extract_file(
        &self,
        path: &Path,
        blake3: &str,
        mime_type: &str,
        ext: &str,
        config: &CasierConfig,
    ) -> CoreResult<ExtractedContent> {
        let _permit = self
            .semaphore
            .acquire()
            .await
            .map_err(|_| CoreError::Conflict("cpu extractor semaphore closed".to_owned()))?;

        let mime = mime_type.trim().to_ascii_lowercase();
        let ext_clean = ext.trim().trim_start_matches('.').to_ascii_lowercase();
        let file_name_lower = path
            .file_name()
            .map(|n| n.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();
        let timeout = Duration::from_secs(config.ai_cpu.subprocess_timeout_secs.max(1));

        let mut content = ExtractedContent::default();

        if is_image(&mime, &ext_clean) {
            extract_image_content(path, blake3, config, &mut content).await?;
        } else if is_pdf(&mime, &ext_clean) {
            extract_pdf_content(path, blake3, config, timeout, &mut content).await;
        } else if is_video(&mime, &ext_clean) {
            extract_video_content(path, blake3, config, timeout, &mut content).await;
        } else if is_archive(&mime, &ext_clean, &file_name_lower) {
            extract_archive_content(path, config, &mut content).await;
        } else if is_text(&mime, &ext_clean) {
            extract_text_content(path, config.ai_cpu.pdf_max_text_bytes, &mut content).await;
        }

        Ok(content)
    }

    /// Runs bounded `tesseract` OCR across `images` while holding a concurrency
    /// permit, joining non-empty text blocks with blank lines.
    pub async fn run_ocr_for_images(
        &self,
        images: &[DynamicImage],
        config: &CasierConfig,
    ) -> CoreResult<String> {
        if !config.ai_cpu.ocr.enabled || images.is_empty() {
            return Ok(String::new());
        }

        let _permit = self
            .semaphore
            .acquire()
            .await
            .map_err(|_| CoreError::Conflict("cpu extractor semaphore closed".to_owned()))?;

        let timeout = Duration::from_secs(config.ai_cpu.ocr_timeout_secs.max(1));
        let max_bytes = config.ai_cpu.pdf_max_text_bytes.max(1024);
        let mut parts = Vec::new();

        for img in images {
            if let Some(text) = run_tesseract_ocr(
                img,
                &config.ai_cpu.ocr.languages,
                config.ai_cpu.ocr.max_image_edge_px,
                timeout,
                max_bytes,
            )
            .await?
            {
                parts.push(text);
            }
        }

        Ok(parts.join("\n\n"))
    }
}

async fn extract_image_content(
    path: &Path,
    blake3: &str,
    config: &CasierConfig,
    out: &mut ExtractedContent,
) -> CoreResult<()> {
    let path_owned = path.to_path_buf();
    let cache_dir = config.paths.cache_dir.clone();
    let blake3_owned = blake3.to_owned();

    let (img, phash, thumb_key) = tokio::task::spawn_blocking(move || {
        let img = load_bounded_image(&path_owned)?;
        let phash = compute_phash_hex(&img);
        let thumb_key =
            write_webp_thumbnail(&cache_dir, &blake3_owned, &img, DEFAULT_THUMB_MAX_EDGE)?;
        Ok::<_, CoreError>((img, phash, thumb_key))
    })
    .await
    .map_err(|err| CoreError::Io(std::io::Error::other(format!("image task failed: {err}"))))??;

    out.width = Some(img.width());
    out.height = Some(img.height());
    out.phash = Some(phash);
    out.thumb_key = Some(thumb_key);
    out.visual_images.push(img);
    Ok(())
}

async fn extract_pdf_content(
    path: &Path,
    blake3: &str,
    config: &CasierConfig,
    timeout: Duration,
    out: &mut ExtractedContent,
) {
    match extract_pdf_text(
        path,
        config.ai_cpu.pdf_max_pages,
        config.ai_cpu.pdf_max_text_bytes,
        timeout,
    )
    .await
    {
        Ok(text) if !text.is_empty() => out.text_content = Some(text),
        Ok(_) => {}
        Err(err) => out
            .warnings
            .push(format!("pdf text extraction failed: {err}")),
    }

    match render_pdf_cover(path, timeout).await {
        Ok(cover) => {
            if let Err(err) = persist_primary_visual(cover, blake3, config, out).await {
                out.warnings
                    .push(format!("pdf cover thumbnail failed: {err}"));
            }
        }
        Err(err) => out.warnings.push(format!("pdf cover render failed: {err}")),
    }
}

async fn extract_video_content(
    path: &Path,
    blake3: &str,
    config: &CasierConfig,
    timeout: Duration,
    out: &mut ExtractedContent,
) {
    match probe_video_duration_secs(path, timeout).await {
        Ok(duration) => out.duration_secs = duration,
        Err(err) => out
            .warnings
            .push(format!("video duration probe failed: {err}")),
    }

    match extract_video_keyframes(path, timeout).await {
        Ok(frames) if !frames.is_empty() => {
            let mut iter = frames.into_iter();
            if let Some(first) = iter.next()
                && let Err(err) = persist_primary_visual(first, blake3, config, out).await
            {
                out.warnings.push(format!("video thumbnail failed: {err}"));
            }
            out.visual_images.extend(iter);
        }
        Ok(_) => {}
        Err(err) => out
            .warnings
            .push(format!("video keyframe extraction failed: {err}")),
    }
}

async fn extract_archive_content(path: &Path, config: &CasierConfig, out: &mut ExtractedContent) {
    let path_owned = path.to_path_buf();
    let max_entries = config.ai_cpu.archive_max_entries;
    match tokio::task::spawn_blocking(move || list_archive_entries(&path_owned, max_entries)).await
    {
        Ok(Ok(entries)) if !entries.is_empty() => out.text_content = Some(entries.join("\n")),
        Ok(Ok(_)) => {}
        Ok(Err(err)) => out.warnings.push(format!("archive listing failed: {err}")),
        Err(err) => out
            .warnings
            .push(format!("archive listing task failed: {err}")),
    }
}

async fn extract_text_content(path: &Path, max_bytes: usize, out: &mut ExtractedContent) {
    let path_owned = path.to_path_buf();
    let cap = max_bytes.max(1024);
    let result = tokio::task::spawn_blocking(move || read_bounded_utf8(&path_owned, cap)).await;
    match result {
        Ok(Ok(text)) if !text.is_empty() => out.text_content = Some(text),
        Ok(Ok(_)) => {}
        Ok(Err(err)) => out.warnings.push(format!("text read failed: {err}")),
        Err(err) => out.warnings.push(format!("text read task failed: {err}")),
    }
}

async fn persist_primary_visual(
    img: DynamicImage,
    blake3: &str,
    config: &CasierConfig,
    out: &mut ExtractedContent,
) -> CoreResult<()> {
    let cache_dir = config.paths.cache_dir.clone();
    let blake3_owned = blake3.to_owned();
    let (img, phash, thumb_key) = tokio::task::spawn_blocking(move || {
        let phash = compute_phash_hex(&img);
        let thumb_key =
            write_webp_thumbnail(&cache_dir, &blake3_owned, &img, DEFAULT_THUMB_MAX_EDGE)?;
        Ok::<_, CoreError>((img, phash, thumb_key))
    })
    .await
    .map_err(|err| CoreError::Io(std::io::Error::other(format!("thumb task failed: {err}"))))??;

    out.width = Some(img.width());
    out.height = Some(img.height());
    out.phash = Some(phash);
    out.thumb_key = Some(thumb_key);
    out.visual_images.push(img);
    Ok(())
}

fn read_bounded_utf8(path: &Path, max_bytes: usize) -> CoreResult<String> {
    let file = File::open(path)?;
    let mut buf = Vec::new();
    let limit = u64::try_from(max_bytes).unwrap_or(u64::MAX);
    let _ = file.take(limit).read_to_end(&mut buf)?;
    let valid_slice = match std::str::from_utf8(&buf) {
        Err(err) if err.error_len().is_none() => &buf[..err.valid_up_to()],
        Ok(_) | Err(_) => &buf[..],
    };
    Ok(String::from_utf8_lossy(valid_slice).trim().to_owned())
}

fn is_image(mime: &str, ext: &str) -> bool {
    mime.starts_with("image/")
        || matches!(
            ext,
            "png" | "jpg" | "jpeg" | "webp" | "gif" | "bmp" | "tif" | "tiff"
        )
}

fn is_pdf(mime: &str, ext: &str) -> bool {
    mime == "application/pdf" || ext == "pdf"
}

fn is_video(mime: &str, ext: &str) -> bool {
    mime.starts_with("video/") || matches!(ext, "mp4" | "mkv" | "webm" | "mov" | "avi" | "m4v")
}

fn is_archive(mime: &str, ext: &str, file_name_lower: &str) -> bool {
    matches!(
        mime,
        "application/zip"
            | "application/x-zip-compressed"
            | "application/x-tar"
            | "application/gzip"
    ) || matches!(ext, "zip" | "tar" | "tgz")
        || file_name_lower.ends_with(".tar.gz")
}

fn is_text(mime: &str, ext: &str) -> bool {
    mime.starts_with("text/")
        || matches!(
            ext,
            "txt"
                | "md"
                | "markdown"
                | "json"
                | "toml"
                | "yaml"
                | "yml"
                | "csv"
                | "log"
                | "xml"
                | "html"
                | "htm"
                | "rs"
                | "py"
                | "js"
                | "ts"
                | "sql"
        )
}
