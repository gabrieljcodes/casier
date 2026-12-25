//! Tier 1 CPU extractor for atomic directory bundles (`ItemKind::Bundle`).
//!
//! Performs a bounded, non-symlink-following walk (`max_entries = 500`, `max_depth = 4`),
//! computes a deterministic manifest digest (`bundle:<blake3_hex>` — never hashing
//! gigabytes of payload bytes), detects the bundle [`BundleArchetype`], generates a
//! **2x2 `.webp` contact sheet collage** for `media_pack` bundles (with EXIF orientation
//! applied via [`load_bounded_image`]), and extracts a compact tree + `README.md` excerpt
//! for FTS5, `multilingual-e5-small`, and single-shot VLM enrichment.

use std::collections::BTreeSet;
use std::fs::File;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::time::{Duration, UNIX_EPOCH};

use casier_protocol::api::{BundleChildEntry, BundleChildKind};
use casier_protocol::config::CasierConfig;
use casier_protocol::domain::BundleArchetype;
use image::imageops::{FilterType, overlay};
use image::{DynamicImage, Rgba, RgbaImage};

use crate::error::{CoreError, CoreResult};
use crate::extract::subtitles::{is_audio_only_ext, is_video_ext};
use crate::extract::thumb::{
    DEFAULT_THUMB_MAX_EDGE, compute_phash_hex, load_bounded_image, write_webp_thumbnail,
};
use crate::extract::video::extract_video_keyframes;

/// Hard entry limit for bounded bundle scanning.
pub const MAX_BUNDLE_ENTRIES: usize = 500;
/// Hard directory recursion depth limit for bounded bundle scanning.
pub const MAX_BUNDLE_DEPTH: usize = 4;
/// Prefix distinguishing deterministic bundle manifest digests from raw file BLAKE3 hashes.
pub const BUNDLE_HASH_PREFIX: &str = "bundle:";
/// Maximum UTF-8 characters extracted from a bundle `README*` file.
pub const MAX_README_CHARS: usize = 1600;
/// Maximum file lines included in the human-readable manifest tree.
pub const MAX_MANIFEST_TREE_LINES: usize = 60;
/// Single-cell size for the 2x2 `media_pack` collage.
const COLLAGE_CELL_PX: u32 = 256;
/// Dark Swiss Brutalism background for collage padding (`#09090B`).
const COLLAGE_BG: Rgba<u8> = Rgba([0x09, 0x09, 0x0B, 0xFF]);

/// Lightweight summary returned by [`scan_bundle_metadata`] (fast, no image decoding).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BundleScanResult {
    /// Deterministic manifest digest prefixed with `"bundle:"` (`71` chars total).
    pub manifest_hash: String,
    /// Raw `64`-char lowercase hex BLAKE3 digest (safe for thumbnail cache filenames).
    pub raw_hex: String,
    /// Regular files discovered within the bounded scan.
    pub file_count: u64,
    /// Total bytes across discovered regular files.
    pub total_bytes: u64,
    /// `true` when scan hit `MAX_BUNDLE_ENTRIES` or `MAX_BUNDLE_DEPTH`.
    pub truncated: bool,
    /// Deterministic structural archetype.
    pub archetype: BundleArchetype,
    /// Sorted relative paths of discovered entries (files).
    pub rel_files: Vec<String>,
    /// Candidate image paths (up to 4) for `media_pack` collage generation.
    pub sample_images: Vec<PathBuf>,
    /// Candidate video paths (up to 4) when a `media_pack` has no images.
    pub sample_videos: Vec<PathBuf>,
    /// Optional `README*` path discovered near the root.
    pub readme_path: Option<PathBuf>,
}

/// Full Tier 1 CPU output for a directory bundle.
#[derive(Debug, Default)]
pub struct BundleExtracted {
    /// Scan metadata (hash, counts, archetype).
    pub scan: Option<BundleScanResult>,
    /// Relative WebP thumbnail key (`"<2>/<hex>.webp"`) for `media_pack` 2x2 collage.
    pub thumb_key: Option<String>,
    /// Perceptual hash of the 2x2 collage, when produced.
    pub phash: Option<String>,
    /// Collage image ready for `SigLIP 2` embedding and VLM enrichment.
    pub collage_image: Option<DynamicImage>,
    /// Compact manifest tree + optional README excerpt for `body_text` / FTS5 / E5.
    pub manifest_text: String,
}

#[derive(Debug)]
struct ScannedEntry {
    rel_path: String,
    full_path: PathBuf,
    size_bytes: u64,
    mtime_secs: i64,
    ext_lower: String,
    file_name_lower: String,
}

/// Returns `true` when `hash` is a deterministic bundle manifest digest.
#[must_use]
pub fn is_bundle_manifest_hash(hash: &str) -> bool {
    hash.starts_with(BUNDLE_HASH_PREFIX)
}

/// Strips the `"bundle:"` prefix so the remaining 64-char hex is safe for cache filenames.
#[must_use]
pub fn strip_bundle_hash_prefix(hash: &str) -> &str {
    hash.strip_prefix(BUNDLE_HASH_PREFIX).unwrap_or(hash)
}

/// Scans `dir` without following symlinks (bounded to [`MAX_BUNDLE_ENTRIES`] and
/// [`MAX_BUNDLE_DEPTH`]), computes its deterministic manifest BLAKE3 digest, and detects
/// its [`BundleArchetype`].
pub fn scan_bundle_metadata(dir: &Path) -> CoreResult<BundleScanResult> {
    let meta = std::fs::symlink_metadata(dir)?;
    if !meta.file_type().is_dir() {
        return Err(CoreError::Validation(format!(
            "bundle path is not a directory: {}",
            dir.display()
        )));
    }

    let mut entries = Vec::new();
    let mut dir_names_lower = BTreeSet::new();
    let mut truncated = false;
    walk_bounded(
        dir,
        dir,
        0,
        &mut entries,
        &mut dir_names_lower,
        &mut truncated,
    );

    entries.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));

    let mut hasher = blake3::Hasher::new();
    hasher.update(b"casier:bundle-manifest:v1\n");
    let mut total_bytes = 0_u64;
    let mut rel_files = Vec::with_capacity(entries.len());
    let mut sample_images = Vec::new();
    let mut sample_videos = Vec::new();
    let mut readme_path: Option<PathBuf> = None;

    for e in &entries {
        total_bytes = total_bytes.saturating_add(e.size_bytes);
        let line = format!("{}\t{}\t{}\n", e.rel_path, e.size_bytes, e.mtime_secs);
        hasher.update(line.as_bytes());
        rel_files.push(e.rel_path.clone());

        if readme_path.is_none()
            && !e.rel_path.contains('/')
            && e.file_name_lower.starts_with("readme")
            && matches!(e.ext_lower.as_str(), "" | "md" | "txt" | "rst")
        {
            readme_path = Some(e.full_path.clone());
        }
        if is_image_ext(&e.ext_lower) && sample_images.len() < 8 {
            sample_images.push(e.full_path.clone());
        } else if is_video_ext(&e.ext_lower) && sample_videos.len() < 8 {
            sample_videos.push(e.full_path.clone());
        }
    }

    // Include root folder name hash suffix when empty so two empty folders stay distinguishable.
    if entries.is_empty()
        && let Some(name) = dir.file_name().and_then(|n| n.to_str())
    {
        hasher.update(b"empty:");
        hasher.update(name.as_bytes());
    }

    let raw_hex = hasher.finalize().to_hex().to_string();
    let manifest_hash = format!("{BUNDLE_HASH_PREFIX}{raw_hex}");
    let archetype = detect_bundle_archetype(&entries, &dir_names_lower);

    // Spread up to 4 sample picks evenly across the sorted list for representative collages.
    let sample_images = spread_pick(sample_images, 4);
    let sample_videos = spread_pick(sample_videos, 4);

    Ok(BundleScanResult {
        manifest_hash,
        raw_hex,
        file_count: u64::try_from(entries.len()).unwrap_or(u64::MAX),
        total_bytes,
        truncated,
        archetype,
        rel_files,
        sample_images,
        sample_videos,
        readme_path,
    })
}

/// Maps a [`BundleArchetype`] to the default configured category slug when present.
#[must_use]
pub fn default_category_for_archetype(
    archetype: BundleArchetype,
    config: &CasierConfig,
) -> Option<String> {
    let preferred = match archetype {
        BundleArchetype::MediaPack => "art-packs-collections",
        BundleArchetype::AppGame => "apps-games",
        BundleArchetype::Project => "projects",
        BundleArchetype::AudioBatch => "audio-musica",
        BundleArchetype::DocBatch => "documents-pdfs",
        BundleArchetype::Mixed => return None,
    };
    config
        .categories
        .iter()
        .find(|c| c.slug == preferred)
        .map(|c| c.slug.clone())
}

/// Full Tier 1 CPU extraction for a bundle directory: builds manifest text and, for
/// [`BundleArchetype::MediaPack`], creates a **2x2 `.webp` contact sheet collage**.
pub async fn extract_bundle(
    dir: &Path,
    config: &CasierConfig,
) -> CoreResult<BundleExtracted> {
    let dir_owned = dir.to_path_buf();
    let scan = tokio::task::spawn_blocking(move || scan_bundle_metadata(&dir_owned))
        .await
        .map_err(|err| CoreError::Io(std::io::Error::other(err.to_string())))??;

    let mut collage_image = None;
    let mut thumb_key = None;
    let mut phash = None;

    if scan.archetype == BundleArchetype::MediaPack {
        let mut frames = Vec::new();
        if !scan.sample_images.is_empty() {
            let paths = scan.sample_images.clone();
            let loaded = tokio::task::spawn_blocking(move || {
                let mut imgs = Vec::new();
                for p in paths {
                    if let Ok(img) = load_bounded_image(&p) {
                        imgs.push(img);
                    }
                }
                imgs
            })
            .await
            .unwrap_or_default();
            frames.extend(loaded);
        } else if !scan.sample_videos.is_empty() {
            let timeout = Duration::from_secs(config.ai_cpu.subprocess_timeout_secs.max(1));
            for vp in &scan.sample_videos {
                if frames.len() >= 4 {
                    break;
                }
                if let Ok(kfs) = extract_video_keyframes(vp, timeout).await
                    && let Some(first) = kfs.into_iter().next()
                {
                    frames.push(first);
                }
            }
        }

        if let Some(sheet) = build_bundle_collage_2x2(&frames) {
            let cache_dir = config.paths.cache_dir.clone();
            let key_hex = scan.raw_hex.clone();
            let sheet_clone = sheet.clone();
            if let Ok(Ok((computed_phash, computed_thumb_key))) = tokio::task::spawn_blocking(move || {
                let computed_phash = compute_phash_hex(&sheet_clone);
                let computed_thumb_key = write_webp_thumbnail(
                    &cache_dir,
                    &key_hex,
                    &sheet_clone,
                    DEFAULT_THUMB_MAX_EDGE,
                )?;
                Ok::<_, CoreError>((computed_phash, computed_thumb_key))
            })
            .await
            {
                phash = Some(computed_phash);
                thumb_key = Some(computed_thumb_key);
            }
            collage_image = Some(sheet);
        }
    }

    let manifest_text = build_bundle_manifest_text(&scan);
    Ok(BundleExtracted {
        scan: Some(scan),
        thumb_key,
        phash,
        collage_image,
        manifest_text,
    })
}

/// Composes up to 4 representative images into a clean 2x2 square collage (`512x512`).
///
/// For a single image returns it resized; for 2–4 images uses a dark `#09090B` canvas
/// and `cover`-cropped cells with a `2px` inner gap matching the Swiss Brutalism palette.
#[must_use]
pub fn build_bundle_collage_2x2(images: &[DynamicImage]) -> Option<DynamicImage> {
    if images.is_empty() {
        return None;
    }
    if images.len() == 1 {
        return Some(images[0].resize(
            COLLAGE_CELL_PX * 2,
            COLLAGE_CELL_PX * 2,
            FilterType::Lanczos3,
        ));
    }

    let gap: u32 = 2;
    let total = COLLAGE_CELL_PX * 2 + gap;
    let mut canvas = RgbaImage::from_pixel(total, total, COLLAGE_BG);
    let coords: [(i64, i64); 4] = [
        (0, 0),
        (i64::from(COLLAGE_CELL_PX + gap), 0),
        (0, i64::from(COLLAGE_CELL_PX + gap)),
        (
            i64::from(COLLAGE_CELL_PX + gap),
            i64::from(COLLAGE_CELL_PX + gap),
        ),
    ];

    for (idx, img) in images.iter().take(4).enumerate() {
        let cell = img
            .resize_to_fill(COLLAGE_CELL_PX, COLLAGE_CELL_PX, FilterType::Lanczos3)
            .to_rgba8();
        let (x, y) = coords[idx];
        overlay(&mut canvas, &cell, x, y);
    }

    Some(DynamicImage::ImageRgba8(canvas))
}

/// Formats a readable bounded manifest tree + optional `README.md` excerpt for indexing & VLM.
#[must_use]
pub fn build_bundle_manifest_text(scan: &BundleScanResult) -> String {
    let mut lines = vec![
        format!("archetype: {}", scan.archetype.as_str()),
        format!(
            "files: {}{}",
            scan.file_count,
            if scan.truncated { "+" } else { "" }
        ),
        format!("size_bytes: {}", scan.total_bytes),
        String::new(),
        "entries:".to_owned(),
    ];

    for rel in scan.rel_files.iter().take(MAX_MANIFEST_TREE_LINES) {
        lines.push(format!("  - {rel}"));
    }
    let remaining = scan.rel_files.len().saturating_sub(MAX_MANIFEST_TREE_LINES);
    if remaining > 0 {
        lines.push(format!("  ... (+{remaining} more files)"));
    }

    if let Some(ref readme_path) = scan.readme_path
        && let Some(excerpt) = read_readme_excerpt(readme_path, MAX_README_CHARS)
    {
        lines.push(String::new());
        lines.push("readme:".to_owned());
        lines.push(excerpt);
    }

    lines.join("\n")
}

fn read_readme_excerpt(path: &Path, max_chars: usize) -> Option<String> {
    let mut file = File::open(path).ok()?;
    let mut buf = vec![0_u8; max_chars.saturating_mul(4).min(16 * 1024)];
    let n = file.read(&mut buf).ok()?;
    if n == 0 {
        return None;
    }
    let text = String::from_utf8_lossy(&buf[..n]);
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    Some(crate::gpu::prompt::truncate_utf8_chars(trimmed, max_chars))
}

fn walk_bounded(
    root: &Path,
    current: &Path,
    depth: usize,
    out: &mut Vec<ScannedEntry>,
    dir_names_lower: &mut BTreeSet<String>,
    truncated: &mut bool,
) {
    if depth > MAX_BUNDLE_DEPTH || out.len() >= MAX_BUNDLE_ENTRIES {
        *truncated = true;
        return;
    }
    let Ok(iter) = std::fs::read_dir(current) else {
        return;
    };
    let mut children: Vec<PathBuf> = iter.filter_map(Result::ok).map(|e| e.path()).collect();
    children.sort();

    for path in children {
        if out.len() >= MAX_BUNDLE_ENTRIES {
            *truncated = true;
            return;
        }
        let Ok(meta) = std::fs::symlink_metadata(&path) else {
            continue;
        };
        // Never follow symlinks to prevent directory escape or infinite loops.
        if meta.file_type().is_symlink() {
            continue;
        }
        let rel = path
            .strip_prefix(root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        let file_name_lower = path
            .file_name()
            .map(|n| n.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();

        if meta.file_type().is_dir() {
            dir_names_lower.insert(file_name_lower.clone());
            // Still record `.git` marker without recursing into object stores.
            if file_name_lower == ".git" {
                continue;
            }
            walk_bounded(root, &path, depth + 1, out, dir_names_lower, truncated);
        } else if meta.file_type().is_file() {
            let ext_lower = path
                .extension()
                .map(|e| e.to_string_lossy().to_ascii_lowercase())
                .unwrap_or_default();
            let mtime_secs = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map_or(0, |d| i64::try_from(d.as_secs()).unwrap_or(i64::MAX));
            out.push(ScannedEntry {
                rel_path: rel,
                full_path: path,
                size_bytes: meta.len(),
                mtime_secs,
                ext_lower,
                file_name_lower,
            });
        }
    }
}

fn detect_bundle_archetype(
    entries: &[ScannedEntry],
    dir_names_lower: &BTreeSet<String>,
) -> BundleArchetype {
    if entries.is_empty() {
        return BundleArchetype::Mixed;
    }

    // 1. Project markers take precedence when present.
    let has_project_dir = dir_names_lower.contains(".git");
    let has_project_file = entries.iter().any(|e| {
        matches!(
            e.file_name_lower.as_str(),
            "cargo.toml"
                | "package.json"
                | "flake.nix"
                | "project.godot"
                | "cmakelists.txt"
                | "makefile"
        ) || matches!(e.ext_lower.as_str(), "blend" | "kdenlive")
    });
    if has_project_dir || has_project_file {
        return BundleArchetype::Project;
    }

    // 2. App / game / mod package markers.
    let has_app_dir = dir_names_lower
        .iter()
        .any(|d| d == "data" || d.contains("rtx-remix"));
    let has_app_file = entries.iter().any(|e| {
        matches!(e.ext_lower.as_str(), "exe" | "dll" | "so" | "appimage" | "pak")
            || e.file_name_lower.starts_with("steam_api")
            || e.rel_path.to_ascii_lowercase().contains("rtx-remix")
            || has_elf_magic(&e.full_path, e.size_bytes)
    });
    if has_app_dir || has_app_file {
        return BundleArchetype::AppGame;
    }

    // 3. Ratio-based classification (>= 75%).
    let total = entries.len();
    let media_count = entries
        .iter()
        .filter(|e| is_image_ext(&e.ext_lower) || is_video_ext(&e.ext_lower))
        .count();
    if media_count * 4 >= total * 3 {
        return BundleArchetype::MediaPack;
    }

    let audio_count = entries
        .iter()
        .filter(|e| is_audio_only_ext(&e.ext_lower))
        .count();
    if audio_count * 4 >= total * 3 {
        return BundleArchetype::AudioBatch;
    }

    let doc_count = entries
        .iter()
        .filter(|e| is_doc_ext(&e.ext_lower))
        .count();
    if doc_count * 4 >= total * 3 {
        return BundleArchetype::DocBatch;
    }

    BundleArchetype::Mixed
}

fn has_elf_magic(path: &Path, size_bytes: u64) -> bool {
    if size_bytes < 4 {
        return false;
    }
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let mut magic = [0_u8; 4];
    f.read_exact(&mut magic).is_ok() && magic == *b"\x7fELF"
}

fn is_image_ext(ext: &str) -> bool {
    matches!(
        ext,
        "png" | "jpg" | "jpeg" | "webp" | "gif" | "bmp" | "tif" | "tiff" | "avif"
    )
}

fn is_doc_ext(ext: &str) -> bool {
    matches!(
        ext,
        "pdf" | "doc" | "docx" | "odt" | "rtf" | "epub" | "pptx" | "xlsx" | "csv" | "txt" | "md"
    )
}

fn spread_pick<T>(mut items: Vec<T>, count: usize) -> Vec<T> {
    if items.len() <= count {
        return items;
    }
    let mut indices = BTreeSet::new();
    let max_idx = items.len() - 1;
    for i in 0..count {
        let pos = (i * max_idx) / (count - 1).max(1);
        indices.insert(pos);
    }
    let picked: Vec<Option<T>> = items.drain(..).map(Some).collect();
    let mut out = Vec::with_capacity(indices.len());
    for (i, slot) in picked.into_iter().enumerate() {
        if indices.contains(&i)
            && let Some(val) = slot
        {
            out.push(val);
        }
    }
    out
}

/// Maximum number of recursive image entries returned for Quick Look filmstrip gallery.
pub const MAX_FILMSTRIP_IMAGES: usize = 200;

/// Classifies a regular file extension into a coarse [`BundleChildKind`].
#[must_use]
pub fn classify_child_kind(ext_lower: &str) -> BundleChildKind {
    if is_image_ext(ext_lower) {
        BundleChildKind::Image
    } else if is_video_ext(ext_lower) {
        BundleChildKind::Video
    } else if is_audio_only_ext(ext_lower) {
        BundleChildKind::Audio
    } else if is_doc_ext(ext_lower) {
        BundleChildKind::Document
    } else {
        BundleChildKind::Other
    }
}

/// Validates and resolves `rel` strictly inside `bundle_root`, rejecting `..`, leading `/`,
/// backslashes, NUL bytes, and any symlink escaping `bundle_root`.
///
/// When `allow_empty` is `true`, an empty `rel` resolves to canonicalized `bundle_root`.
pub fn resolve_contained_bundle_child(
    bundle_root: &Path,
    rel: &str,
    allow_empty: bool,
) -> CoreResult<(PathBuf, String)> {
    if rel.contains('\0') || rel.contains('\\') {
        return Err(CoreError::SecurityViolation(
            "bundle child path contains forbidden characters".to_owned(),
        ));
    }
    let trimmed = rel.trim();
    if trimmed.is_empty() {
        if !allow_empty {
            return Err(CoreError::Validation(
                "bundle child relative path cannot be empty".to_owned(),
            ));
        }
        let canon_root = std::fs::canonicalize(bundle_root)?;
        return Ok((canon_root, String::new()));
    }
    if trimmed.starts_with('/') {
        return Err(CoreError::SecurityViolation(
            "absolute paths are forbidden inside bundle".to_owned(),
        ));
    }

    let mut clean_parts: Vec<String> = Vec::new();
    for comp in Path::new(trimmed).components() {
        match comp {
            Component::Normal(part) => {
                let s = part.to_str().ok_or_else(|| {
                    CoreError::Validation("non-UTF-8 path component inside bundle".to_owned())
                })?;
                if s.is_empty() {
                    continue;
                }
                clean_parts.push(s.to_owned());
            }
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(CoreError::SecurityViolation(format!(
                    "path traversal rejected inside bundle: `{rel}`"
                )));
            }
            Component::CurDir => {
                return Err(CoreError::SecurityViolation(format!(
                    "relative `.` component rejected inside bundle: `{rel}`"
                )));
            }
        }
    }

    if clean_parts.is_empty() {
        if !allow_empty {
            return Err(CoreError::Validation(
                "bundle child relative path cannot be empty".to_owned(),
            ));
        }
        let canon_root = std::fs::canonicalize(bundle_root)?;
        return Ok((canon_root, String::new()));
    }

    let canon_root = std::fs::canonicalize(bundle_root)?;
    let mut candidate = canon_root.clone();
    for part in &clean_parts {
        candidate.push(part);
    }

    if !candidate.exists() {
        return Err(CoreError::NotFound(format!(
            "bundle child `{}` not found",
            clean_parts.join("/")
        )));
    }

    let canon_target = std::fs::canonicalize(&candidate)?;
    if !canon_target.starts_with(&canon_root) {
        return Err(CoreError::SecurityViolation(format!(
            "bundle child symlink escapes bundle root: `{rel}`"
        )));
    }
    Ok((canon_target, clean_parts.join("/")))
}

/// Lists direct children of `bundle_root / subpath` (or bounded recursive images for filmstrip)
/// with strict canonical containment checks.
pub fn list_bundle_children(
    bundle_root: &Path,
    subpath: Option<&str>,
    recursive_images: bool,
) -> CoreResult<(String, Vec<BundleChildEntry>)> {
    let canon_root = std::fs::canonicalize(bundle_root)?;
    let (target_dir, norm_subpath) =
        resolve_contained_bundle_child(&canon_root, subpath.unwrap_or(""), true)?;
    if !target_dir.is_dir() {
        return Err(CoreError::Validation(format!(
            "bundle subpath `{norm_subpath}` is not a directory"
        )));
    }

    let mut children = Vec::new();
    if recursive_images {
        collect_recursive_bundle_images(&canon_root, &target_dir, &norm_subpath, 0, &mut children);
        children.sort_by(|a, b| {
            a.rel_path
                .to_ascii_lowercase()
                .cmp(&b.rel_path.to_ascii_lowercase())
                .then_with(|| a.rel_path.cmp(&b.rel_path))
        });
        return Ok((norm_subpath, children));
    }

    let Ok(rd) = std::fs::read_dir(&target_dir) else {
        return Ok((norm_subpath, children));
    };
    for entry in rd.flatten() {
        if children.len() >= MAX_BUNDLE_ENTRIES {
            break;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') {
            continue;
        }
        let path = entry.path();
        let Ok(meta) = std::fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            // Only allow symlinks that stay strictly inside the bundle root.
            let Ok(canon) = std::fs::canonicalize(&path) else {
                continue;
            };
            if !canon.starts_with(&canon_root) {
                continue;
            }
        }
        let Ok(canon) = std::fs::canonicalize(&path) else {
            continue;
        };
        if !canon.starts_with(&canon_root) {
            continue;
        }
        let Ok(real_meta) = std::fs::metadata(&canon) else {
            continue;
        };
        let is_dir = real_meta.is_dir();
        if !is_dir && !real_meta.is_file() {
            continue;
        }
        let rel_path = if norm_subpath.is_empty() {
            name.clone()
        } else {
            format!("{norm_subpath}/{name}")
        };
        let ext = if is_dir {
            None
        } else {
            canon
                .extension()
                .and_then(|e| e.to_str())
                .map(str::to_ascii_lowercase)
                .filter(|e| !e.is_empty())
        };
        let kind = if is_dir {
            BundleChildKind::Dir
        } else {
            classify_child_kind(ext.as_deref().unwrap_or(""))
        };
        let size_bytes = if is_dir { 0 } else { real_meta.len() };
        children.push(BundleChildEntry {
            name,
            rel_path,
            abs_path: canon,
            is_dir,
            size_bytes,
            ext,
            kind,
        });
    }

    children.sort_by(|a, b| {
        b.is_dir
            .cmp(&a.is_dir)
            .then_with(|| {
                a.name
                    .to_ascii_lowercase()
                    .cmp(&b.name.to_ascii_lowercase())
            })
            .then_with(|| a.name.cmp(&b.name))
    });
    Ok((norm_subpath, children))
}

fn collect_recursive_bundle_images(
    canon_root: &Path,
    dir: &Path,
    prefix: &str,
    depth: usize,
    out: &mut Vec<BundleChildEntry>,
) {
    if depth > MAX_BUNDLE_DEPTH || out.len() >= MAX_FILMSTRIP_IMAGES {
        return;
    }
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<_> = rd.flatten().collect();
    entries.sort_by_key(std::fs::DirEntry::file_name);

    for entry in entries {
        if out.len() >= MAX_FILMSTRIP_IMAGES {
            break;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') {
            continue;
        }
        let path = entry.path();
        let Ok(meta) = std::fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        let rel = if prefix.is_empty() {
            name.clone()
        } else {
            format!("{prefix}/{name}")
        };
        if meta.is_dir() {
            collect_recursive_bundle_images(canon_root, &path, &rel, depth + 1, out);
        } else if meta.is_file() {
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .map(str::to_ascii_lowercase)
                .filter(|e| !e.is_empty());
            if ext.as_deref().is_some_and(is_image_ext)
                && let Ok(canon) = std::fs::canonicalize(&path)
                && canon.starts_with(canon_root)
            {
                out.push(BundleChildEntry {
                    name,
                    rel_path: rel,
                    abs_path: canon,
                    is_dir: false,
                    size_bytes: meta.len(),
                    ext,
                    kind: BundleChildKind::Image,
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use tempfile::tempdir;

    use super::*;

    #[test]
    fn detects_project_app_media_audio_doc_archetypes() {
        let d_proj = tempdir().unwrap();
        std::fs::write(d_proj.path().join("Cargo.toml"), "[package]\nname = \"x\"").unwrap();
        assert_eq!(
            scan_bundle_metadata(d_proj.path()).unwrap().archetype,
            BundleArchetype::Project
        );

        let d_app = tempdir().unwrap();
        std::fs::write(d_app.path().join("game"), b"\x7fELF\x02\x01\x01\x00").unwrap();
        assert_eq!(
            scan_bundle_metadata(d_app.path()).unwrap().archetype,
            BundleArchetype::AppGame
        );

        let d_media = tempdir().unwrap();
        for i in 0..4 {
            std::fs::write(d_media.path().join(format!("img_{i}.png")), b"png").unwrap();
        }
        let scan = scan_bundle_metadata(d_media.path()).unwrap();
        assert_eq!(scan.archetype, BundleArchetype::MediaPack);
        assert!(is_bundle_manifest_hash(&scan.manifest_hash));
        assert_eq!(strip_bundle_hash_prefix(&scan.manifest_hash), scan.raw_hex);

        let d_audio = tempdir().unwrap();
        for i in 0..4 {
            std::fs::write(d_audio.path().join(format!("track_{i}.flac")), b"flac").unwrap();
        }
        assert_eq!(
            scan_bundle_metadata(d_audio.path()).unwrap().archetype,
            BundleArchetype::AudioBatch
        );

        let d_doc = tempdir().unwrap();
        for i in 0..4 {
            std::fs::write(d_doc.path().join(format!("inv_{i}.pdf")), b"pdf").unwrap();
        }
        assert_eq!(
            scan_bundle_metadata(d_doc.path()).unwrap().archetype,
            BundleArchetype::DocBatch
        );
    }

    #[test]
    fn builds_2x2_collage_from_four_images() {
        let imgs: Vec<DynamicImage> = [
            Rgba([255, 0, 0, 255]),
            Rgba([0, 255, 0, 255]),
            Rgba([0, 0, 255, 255]),
            Rgba([255, 255, 0, 255]),
        ]
        .into_iter()
        .map(|px| DynamicImage::ImageRgba8(RgbaImage::from_pixel(100, 150, px)))
        .collect();
        let sheet = build_bundle_collage_2x2(&imgs).expect("2x2 collage");
        assert_eq!(sheet.width(), COLLAGE_CELL_PX * 2 + 2);
        assert_eq!(sheet.height(), COLLAGE_CELL_PX * 2 + 2);
    }

    #[test]
    fn bundle_child_containment_rejects_traversal_and_escaping_symlinks() {
        let outer = tempdir().unwrap();
        let bundle = outer.path().join("pack");
        let sub = bundle.join("sub");
        std::fs::create_dir_all(&sub).unwrap();
        let secret = outer.path().join("secret.txt");
        std::fs::write(&secret, b"top-secret").unwrap();
        std::fs::write(bundle.join("a.png"), b"img-a").unwrap();
        std::fs::write(sub.join("b.jpg"), b"img-b").unwrap();

        #[cfg(unix)]
        std::os::unix::fs::symlink(&secret, bundle.join("escape.txt")).unwrap();

        // Direct traversal attempts must be rejected as SecurityViolation.
        for bad in ["../secret.txt", "sub/../../secret.txt", "/etc/passwd", "a\\b", "./a.png"] {
            assert!(
                matches!(
                    resolve_contained_bundle_child(&bundle, bad, false),
                    Err(CoreError::SecurityViolation(_))
                ),
                "expected SecurityViolation for `{bad}`"
            );
        }

        // Symlink escaping bundle root must also be rejected and hidden from listing.
        #[cfg(unix)]
        assert!(matches!(
            resolve_contained_bundle_child(&bundle, "escape.txt", false),
            Err(CoreError::SecurityViolation(_))
        ));

        let (subpath, entries) = list_bundle_children(&bundle, None, false).unwrap();
        assert_eq!(subpath, "");
        assert_eq!(entries.len(), 2);
        assert!(entries[0].is_dir);
        assert_eq!(entries[0].name, "sub");
        assert_eq!(entries[1].name, "a.png");
        assert_eq!(entries[1].kind, BundleChildKind::Image);

        let (_, recursive) = list_bundle_children(&bundle, None, true).unwrap();
        let rels: Vec<&str> = recursive.iter().map(|e| e.rel_path.as_str()).collect();
        assert_eq!(rels, vec!["a.png", "sub/b.jpg"]);
    }
}
