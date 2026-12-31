//! Opt-in local CPU ONNX face detection (`SCRFD`), 5-point similarity alignment (`112×112`),
//! `ArcFace` 512-d embedding extraction, `96×96` `.webp` crop writing, and incremental clustering.
//!
//! Runs 100% on CPU via `ort` + `simsimd` — zero GPU/VRAM usage and zero C++ FFI crates.

#![allow(clippy::cast_precision_loss)]

use std::borrow::Cow;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use casier_protocol::api::FaceSummary;
use casier_protocol::config::{CasierConfig, expand_path};
use image::imageops::FilterType;
use image::{DynamicImage, ImageFormat, Rgb, RgbImage};
use ort::session::{Session, SessionInputValue};
use ort::value::Tensor;
use tempfile::NamedTempFile;
use uuid::Uuid;

use crate::ai::onnx::build_cpu_session;
use crate::ai::traits::l2_normalize;
use crate::db::Database;
use crate::db::repos::people::{self, FACE_EMBEDDING_DIMS, NewFaceInput};
use crate::db::repos::tags;
use crate::error::{CoreError, CoreResult};
use crate::models::face_model_paths;

/// Standard `ArcFace` 112×112 canonical 5-point facial landmark template:
/// left eye, right eye, nose tip, left mouth corner, right mouth corner.
pub const ARCFACE_REF_112: [[f32; 2]; 5] = [
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
];

/// Edge length (pixels) of aligned `ArcFace` input crops.
pub const ALIGNED_FACE_SIZE: u32 = 112;

/// Edge length (pixels) of cached `.webp` avatar crops under `<cache_dir>/faces/`.
pub const FACE_CROP_SIZE: u32 = 96;

/// Input spatial dimension used by `InsightFace` SCRFD (`det_10g.onnx`).
const SCRFD_INPUT_SIZE: u32 = 640;

/// NMS `IoU` threshold for SCRFD face detections.
const SCRFD_NMS_IOU: f32 = 0.40;

/// Tags that indicate 2D illustration/anime artwork when `ai_faces.skip_illustrated` is `true`.
const ILLUSTRATED_TAGS: &[&str] = &[
    "anime",
    "illustration",
    "pixel-art",
    "comics",
    "character-design",
    "manga",
    "fanart",
    "hentai",
    "ecchi",
    "3d-render",
];

/// Category slugs (or substrings) considered illustrated/non-photographic artwork.
const ILLUSTRATED_CATEGORY_TOKENS: &[&str] = &[
    "illustration",
    "anime",
    "character-sheet",
    "art-pack",
    "comic",
    "pixel-art",
    "ui-design",
];

/// Single face detected in pixel coordinates of the EXIF-oriented source image.
#[derive(Debug, Clone, PartialEq)]
pub struct DetectedFace {
    /// Bounding box `[x1, y1, x2, y2]` in source image pixel coordinates.
    pub bbox: [f32; 4],
    /// Detection confidence score in `[0.0, 1.0]`.
    pub score: f32,
    /// Five facial landmarks `[x, y]` in source image pixel coordinates:
    /// left eye, right eye, nose tip, left mouth corner, right mouth corner.
    pub landmarks: [[f32; 2]; 5],
}

/// Pluggable face detector abstraction (real CPU ONNX `SCRFD` or deterministic offline mock).
pub trait FaceDetector: Send + Sync {
    /// Detects faces meeting `min_score` and `min_face_px` in an EXIF-oriented image.
    fn detect(
        &self,
        img: &DynamicImage,
        min_score: f32,
        min_face_px: u32,
    ) -> CoreResult<Vec<DetectedFace>>;
}

/// Pluggable face recognizer abstraction (real CPU ONNX `ArcFace` or deterministic offline mock).
pub trait FaceEmbedder: Send + Sync {
    /// Extracts an L2-normalized 512-d embedding from a 112×112 aligned RGB face crop.
    fn embed_aligned(&self, aligned_112: &RgbImage) -> CoreResult<Vec<f32>>;
}

/// Deterministic offline [`FaceDetector`] for unit and integration tests.
#[derive(Debug, Clone)]
pub struct MockFaceDetector {
    /// Preconfigured detections returned for every input image.
    pub detections: Vec<DetectedFace>,
}

impl MockFaceDetector {
    /// Creates a mock detector returning one centered frontal face.
    #[must_use]
    pub fn single_centered() -> Self {
        Self {
            detections: vec![DetectedFace {
                bbox: [40.0, 30.0, 160.0, 150.0],
                score: 0.95,
                landmarks: [
                    [78.0, 76.0],
                    [122.0, 76.0],
                    [100.0, 98.0],
                    [82.0, 122.0],
                    [118.0, 122.0],
                ],
            }],
        }
    }
}

impl FaceDetector for MockFaceDetector {
    fn detect(
        &self,
        _img: &DynamicImage,
        min_score: f32,
        min_face_px: u32,
    ) -> CoreResult<Vec<DetectedFace>> {
        let min_px = min_face_px as f32;
        Ok(self
            .detections
            .iter()
            .filter(|d| {
                d.score >= min_score
                    && (d.bbox[2] - d.bbox[0]) >= min_px
                    && (d.bbox[3] - d.bbox[1]) >= min_px
            })
            .cloned()
            .collect())
    }
}

/// Deterministic offline [`FaceEmbedder`] for unit and integration tests.
///
/// Derives a reproducible 512-d L2-normalized vector from mean RGB channel values of the
/// aligned crop (or returns a fixed vector when `fixed_embedding` is set).
#[derive(Debug, Clone, Default)]
pub struct MockFaceEmbedder {
    /// Optional fixed embedding returned for every crop.
    pub fixed_embedding: Option<Vec<f32>>,
}

impl FaceEmbedder for MockFaceEmbedder {
    fn embed_aligned(&self, aligned_112: &RgbImage) -> CoreResult<Vec<f32>> {
        if let Some(ref fixed) = self.fixed_embedding {
            let mut out = fixed.clone();
            l2_normalize(&mut out);
            return Ok(out);
        }
        let mut r_sum = 0.0_f64;
        let mut g_sum = 0.0_f64;
        let mut b_sum = 0.0_f64;
        let count = f64::from(aligned_112.width().saturating_mul(aligned_112.height()).max(1));
        for p in aligned_112.pixels() {
            r_sum += f64::from(p[0]);
            g_sum += f64::from(p[1]);
            b_sum += f64::from(p[2]);
        }
        #[allow(clippy::cast_possible_truncation)]
        let (r, g, b) = (
            (r_sum / count / 255.0) as f32,
            (g_sum / count / 255.0) as f32,
            (b_sum / count / 255.0) as f32,
        );
        let mut emb = vec![0.0_f32; FACE_EMBEDDING_DIMS];
        emb[0] = r + 0.05;
        emb[1] = g + 0.05;
        emb[2] = b + 0.05;
        l2_normalize(&mut emb);
        Ok(emb)
    }
}

/// 2D similarity transformation `x' = a*x - b*y + tx`, `y' = b*x + a*y + ty`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Similarity2D {
    /// `scale * cos(theta)`.
    pub a: f32,
    /// `scale * sin(theta)`.
    pub b: f32,
    /// Translation X.
    pub tx: f32,
    /// Translation Y.
    pub ty: f32,
}

impl Similarity2D {
    /// Applies the forward similarity transform to point `(x, y)`.
    #[must_use]
    pub fn apply(self, pt: [f32; 2]) -> [f32; 2] {
        [
            self.a * pt[0] - self.b * pt[1] + self.tx,
            self.b * pt[0] + self.a * pt[1] + self.ty,
        ]
    }

    /// Applies the inverse similarity transform from destination `(u, v)` back to source `(x, y)`.
    #[must_use]
    pub fn invert(self, pt: [f32; 2]) -> Option<[f32; 2]> {
        let det = self.a * self.a + self.b * self.b;
        if det < 1e-8 || !det.is_finite() {
            return None;
        }
        let u = pt[0] - self.tx;
        let v = pt[1] - self.ty;
        Some([(self.a * u + self.b * v) / det, (-self.b * u + self.a * v) / det])
    }
}

/// Computes the closed-form 2D Umeyama least-squares similarity transform mapping `src` landmarks
/// onto `dst` landmarks (typically [`ARCFACE_REF_112`]).
#[must_use]
#[allow(clippy::similar_names)]
pub fn estimate_similarity_5pt(src: &[[f32; 2]; 5], dst: &[[f32; 2]; 5]) -> Option<Similarity2D> {
    let mut sx_mean = 0.0_f64;
    let mut sy_mean = 0.0_f64;
    let mut dx_mean = 0.0_f64;
    let mut dy_mean = 0.0_f64;
    for i in 0..5 {
        sx_mean += f64::from(src[i][0]);
        sy_mean += f64::from(src[i][1]);
        dx_mean += f64::from(dst[i][0]);
        dy_mean += f64::from(dst[i][1]);
    }
    sx_mean /= 5.0;
    sy_mean /= 5.0;
    dx_mean /= 5.0;
    dy_mean /= 5.0;

    let mut denom = 0.0_f64;
    let mut num_a = 0.0_f64;
    let mut num_b = 0.0_f64;
    for i in 0..5 {
        let sx = f64::from(src[i][0]) - sx_mean;
        let sy = f64::from(src[i][1]) - sy_mean;
        let dx = f64::from(dst[i][0]) - dx_mean;
        let dy = f64::from(dst[i][1]) - dy_mean;
        denom += sx * sx + sy * sy;
        num_a += sx * dx + sy * dy;
        num_b += sx * dy - sy * dx;
    }

    if denom < 1e-6 || !denom.is_finite() {
        return None;
    }

    let a = num_a / denom;
    let b = num_b / denom;
    let tx = dx_mean - (a * sx_mean - b * sy_mean);
    let ty = dy_mean - (b * sx_mean + a * sy_mean);
    let det = a * a + b * b;
    if det < 1e-6 || !det.is_finite() {
        return None;
    }

    #[allow(clippy::cast_possible_truncation)]
    Some(Similarity2D {
        a: a as f32,
        b: b as f32,
        tx: tx as f32,
        ty: ty as f32,
    })
}

/// Warps a detected face into a canonical `112×112` RGB crop using the 5 facial landmarks
/// and bilinear interpolation (falling back to a square bbox crop if landmarks are degenerate).
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn align_face_112x112(img: &DynamicImage, face: &DetectedFace) -> RgbImage {
    let rgb = img.to_rgb8();
    let w = rgb.width();
    let h = rgb.height();
    if w == 0 || h == 0 {
        return RgbImage::new(ALIGNED_FACE_SIZE, ALIGNED_FACE_SIZE);
    }

    let Some(tf) = estimate_similarity_5pt(&face.landmarks, &ARCFACE_REF_112) else {
        return fallback_bbox_crop(&rgb, face.bbox, ALIGNED_FACE_SIZE);
    };

    let mut out = RgbImage::new(ALIGNED_FACE_SIZE, ALIGNED_FACE_SIZE);
    let max_x = (w - 1) as f32;
    let max_y = (h - 1) as f32;

    for v in 0..ALIGNED_FACE_SIZE {
        for u in 0..ALIGNED_FACE_SIZE {
            let Some([sx, sy]) = tf.invert([u as f32, v as f32]) else {
                continue;
            };
            let px = sample_bilinear_rgb(&rgb, sx.clamp(0.0, max_x), sy.clamp(0.0, max_y));
            out.put_pixel(u, v, px);
        }
    }
    out
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn sample_bilinear_rgb(rgb: &RgbImage, x: f32, y: f32) -> Rgb<u8> {
    let w = rgb.width();
    let h = rgb.height();
    let x0 = (x.floor() as u32).min(w.saturating_sub(1));
    let y0 = (y.floor() as u32).min(h.saturating_sub(1));
    let x1 = (x0 + 1).min(w.saturating_sub(1));
    let y1 = (y0 + 1).min(h.saturating_sub(1));
    let dx = x - x0 as f32;
    let dy = y - y0 as f32;

    let p00 = rgb.get_pixel(x0, y0).0;
    let p10 = rgb.get_pixel(x1, y0).0;
    let p01 = rgb.get_pixel(x0, y1).0;
    let p11 = rgb.get_pixel(x1, y1).0;

    let mut ch = [0_u8; 3];
    for c in 0..3 {
        let top = f32::from(p00[c]) * (1.0 - dx) + f32::from(p10[c]) * dx;
        let bot = f32::from(p01[c]) * (1.0 - dx) + f32::from(p11[c]) * dx;
        let val = (top * (1.0 - dy) + bot * dy).round().clamp(0.0, 255.0);
        ch[c] = val as u8;
    }
    Rgb(ch)
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn fallback_bbox_crop(rgb: &RgbImage, bbox: [f32; 4], out_size: u32) -> RgbImage {
    let w = rgb.width();
    let h = rgb.height();
    let x1 = bbox[0].clamp(0.0, w as f32) as u32;
    let y1 = bbox[1].clamp(0.0, h as f32) as u32;
    let x2 = bbox[2].clamp(0.0, w as f32) as u32;
    let y2 = bbox[3].clamp(0.0, h as f32) as u32;
    let cw = x2.saturating_sub(x1).max(1).min(w.saturating_sub(x1).max(1));
    let ch = y2.saturating_sub(y1).max(1).min(h.saturating_sub(y1).max(1));
    let cropped = image::imageops::crop_imm(rgb, x1.min(w - 1), y1.min(h - 1), cw, ch).to_image();
    image::imageops::resize(&cropped, out_size, out_size, FilterType::Triangle)
}

/// Validates that a face crop key is a strict `<uuid>.webp` basename (no traversal/slashes).
#[must_use]
pub fn is_safe_face_crop_key(key: &str) -> bool {
    if key.is_empty() || key.contains('/') || key.contains('\\') || key.contains('\0') || key.contains("..") {
        return false;
    }
    let Some(stem) = key.strip_suffix(".webp") else {
        return false;
    };
    Uuid::parse_str(stem).is_ok()
}

/// Writes an expanded square `96×96` `.webp` face avatar crop atomically to
/// `<cache_dir>/faces/<face_id>.webp` and returns its safe `crop_key`.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn write_face_crop_webp(
    cache_dir: &Path,
    face_id: Uuid,
    img: &DynamicImage,
    bbox: [f32; 4],
) -> CoreResult<String> {
    let faces_dir = cache_dir.join("faces");
    std::fs::create_dir_all(&faces_dir)?;

    let rgb = img.to_rgb8();
    let img_w = rgb.width() as f32;
    let img_h = rgb.height() as f32;
    let bw = (bbox[2] - bbox[0]).max(1.0);
    let bh = (bbox[3] - bbox[1]).max(1.0);
    let cx = f32::midpoint(bbox[0], bbox[2]);
    let cy = f32::midpoint(bbox[1], bbox[3]);
    // Expand by 30% on each side into a square avatar crop centered on the face.
    let side = bw.max(bh) * 1.60;
    let half = side * 0.5;

    let x1 = (cx - half).clamp(0.0, (img_w - 1.0).max(0.0)) as u32;
    let y1 = (cy - half).clamp(0.0, (img_h - 1.0).max(0.0)) as u32;
    let x2 = (cx + half).clamp(1.0, img_w.max(1.0)) as u32;
    let y2 = (cy + half).clamp(1.0, img_h.max(1.0)) as u32;

    let cw = x2.saturating_sub(x1).max(1).min(rgb.width().saturating_sub(x1).max(1));
    let ch = y2.saturating_sub(y1).max(1).min(rgb.height().saturating_sub(y1).max(1));
    let sub = image::imageops::crop_imm(&rgb, x1, y1, cw, ch).to_image();
    let resized = DynamicImage::ImageRgb8(image::imageops::resize(
        &sub,
        FACE_CROP_SIZE,
        FACE_CROP_SIZE,
        FilterType::Triangle,
    ));

    let mut encoded = std::io::Cursor::new(Vec::new());
    resized
        .write_to(&mut encoded, ImageFormat::WebP)
        .map_err(|err| CoreError::Validation(format!("face crop webp encode failed: {err}")))?;

    let crop_key = format!("{face_id}.webp");
    let final_path = faces_dir.join(&crop_key);
    let mut tmp = NamedTempFile::new_in(&faces_dir)?;
    tmp.write_all(&encoded.into_inner())?;
    tmp.as_file().sync_all()?;
    tmp.persist(&final_path).map_err(|e| CoreError::Io(e.error))?;

    Ok(crop_key)
}

/// Returns `true` when `ai_faces.skip_illustrated` is enabled and the item appears to be
/// 2D illustration/anime/artwork based on its category slug or attached tags.
#[must_use]
pub fn should_skip_illustrated(
    config: &CasierConfig,
    category_slug: Option<&str>,
    item_tags: &[String],
) -> bool {
    if !config.ai_faces.skip_illustrated {
        return false;
    }
    if let Some(slug) = category_slug {
        let lower = slug.to_ascii_lowercase();
        if ILLUSTRATED_CATEGORY_TOKENS
            .iter()
            .any(|tok| lower.contains(tok))
        {
            return true;
        }
    }
    item_tags.iter().any(|t| {
        let lower = t.to_ascii_lowercase();
        ILLUSTRATED_TAGS.contains(&lower.as_str())
    })
}

/// CPU-only `InsightFace` `SCRFD` ONNX face detector (`det_10g.onnx`, 640×640 letterbox,
/// strides 8/16/32, 2 anchors per grid cell, 5 landmarks + greedy `IoU` NMS).
pub struct ScrfdOrtDetector {
    session: Mutex<Session>,
}

impl std::fmt::Debug for ScrfdOrtDetector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScrfdOrtDetector").finish_non_exhaustive()
    }
}

impl ScrfdOrtDetector {
    /// Loads `det_10g.onnx` on CPU with the configured intra-op thread count.
    pub fn load(model_path: &Path, intra_op_threads: usize) -> CoreResult<Self> {
        let session = build_cpu_session(model_path, intra_op_threads)?;
        Ok(Self {
            session: Mutex::new(session),
        })
    }
}

impl FaceDetector for ScrfdOrtDetector {
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::too_many_lines
    )]
    fn detect(
        &self,
        img: &DynamicImage,
        min_score: f32,
        min_face_px: u32,
    ) -> CoreResult<Vec<DetectedFace>> {
        let orig_w = img.width();
        let orig_h = img.height();
        if orig_w == 0 || orig_h == 0 {
            return Ok(Vec::new());
        }

        // Top-left aspect-preserving resize onto a 640×640 black canvas (InsightFace standard).
        let scale = (SCRFD_INPUT_SIZE as f32) / (orig_w.max(orig_h) as f32);
        let new_w = ((orig_w as f32) * scale).round().clamp(1.0, SCRFD_INPUT_SIZE as f32) as u32;
        let new_h = ((orig_h as f32) * scale).round().clamp(1.0, SCRFD_INPUT_SIZE as f32) as u32;
        let resized = img.resize_exact(new_w, new_h, FilterType::Triangle).to_rgb8();

        let plane = (SCRFD_INPUT_SIZE * SCRFD_INPUT_SIZE) as usize;
        let mut input = vec![0.0_f32; 3 * plane];
        for y in 0..new_h {
            let row_off = (y * SCRFD_INPUT_SIZE) as usize;
            for x in 0..new_w {
                let p = resized.get_pixel(x, y).0;
                let idx = row_off + x as usize;
                input[idx] = (f32::from(p[0]) - 127.5) / 128.0;
                input[plane + idx] = (f32::from(p[1]) - 127.5) / 128.0;
                input[2 * plane + idx] = (f32::from(p[2]) - 127.5) / 128.0;
            }
        }

        let tensor = Tensor::from_array((
            [1_usize, 3, SCRFD_INPUT_SIZE as usize, SCRFD_INPUT_SIZE as usize],
            input,
        ))
        .map_err(|err| CoreError::Validation(format!("SCRFD input tensor failed: {err}")))?;

        let mut session = self
            .session
            .lock()
            .map_err(|_| CoreError::Conflict("SCRFD session lock poisoned".to_owned()))?;
        let input_name = session
            .inputs()
            .first()
            .map_or_else(|| "input.1".to_owned(), |o| o.name().to_owned());

        let outputs = session
            .run(vec![(
                Cow::Owned(input_name),
                SessionInputValue::from(tensor),
            )])
            .map_err(|err| CoreError::Validation(format!("SCRFD inference failed: {err}")))?;

        // Extract all float tensors grouped by (rows, cols): scores(N,1), bboxes(N,4), kps(N,10).
        let mut score_maps: Vec<(usize, Vec<f32>)> = Vec::new();
        let mut bbox_maps: Vec<(usize, Vec<f32>)> = Vec::new();
        let mut kps_maps: Vec<(usize, Vec<f32>)> = Vec::new();

        for i in 0..outputs.len() {
            let Ok((shape, data)) = outputs[i].try_extract_tensor::<f32>() else {
                continue;
            };
            let (rows, cols) = match shape.len() {
                2 => (
                    usize::try_from(shape[0]).unwrap_or(0),
                    usize::try_from(shape[1]).unwrap_or(0),
                ),
                3 => (
                    usize::try_from(shape[1]).unwrap_or(0),
                    usize::try_from(shape[2]).unwrap_or(0),
                ),
                _ => continue,
            };
            match cols {
                1 => score_maps.push((rows, data.to_vec())),
                4 => bbox_maps.push((rows, data.to_vec())),
                10 => kps_maps.push((rows, data.to_vec())),
                _ => {}
            }
        }

        let mut candidates = Vec::new();
        let min_px = min_face_px as f32;
        let max_w = orig_w as f32;
        let max_h = orig_h as f32;

        for stride in [8_usize, 16, 32] {
            let gw = (SCRFD_INPUT_SIZE as usize) / stride;
            let gh = (SCRFD_INPUT_SIZE as usize) / stride;
            let expected_n = gw * gh * 2;
            let Some((_, scores)) = score_maps.iter().find(|(n, _)| *n == expected_n) else {
                continue;
            };
            let Some((_, bboxes)) = bbox_maps.iter().find(|(n, _)| *n == expected_n) else {
                continue;
            };
            let kps_opt = kps_maps.iter().find(|(n, _)| *n == expected_n).map(|(_, d)| d);
            let s_f = stride as f32;

            for (idx, &score) in scores.iter().enumerate().take(expected_n) {
                if score < min_score {
                    continue;
                }
                let cell = idx / 2;
                let cx = ((cell % gw) as f32) * s_f;
                let cy = ((cell / gw) as f32) * s_f;

                let bo = idx * 4;
                let x1 = ((cx - bboxes[bo] * s_f) / scale).clamp(0.0, max_w);
                let y1 = ((cy - bboxes[bo + 1] * s_f) / scale).clamp(0.0, max_h);
                let x2 = ((cx + bboxes[bo + 2] * s_f) / scale).clamp(0.0, max_w);
                let y2 = ((cy + bboxes[bo + 3] * s_f) / scale).clamp(0.0, max_h);

                if (x2 - x1) < min_px || (y2 - y1) < min_px {
                    continue;
                }

                let mut landmarks = [[0.0_f32; 2]; 5];
                if let Some(kps) = kps_opt {
                    let ko = idx * 10;
                    for (k, lm) in landmarks.iter_mut().enumerate() {
                        lm[0] = ((cx + kps[ko + k * 2] * s_f) / scale).clamp(0.0, max_w);
                        lm[1] = ((cy + kps[ko + k * 2 + 1] * s_f) / scale).clamp(0.0, max_h);
                    }
                } else {
                    // Fallback synthetic landmarks from bbox if model omitted keypoints.
                    let bw = x2 - x1;
                    let bh = y2 - y1;
                    landmarks = [
                        [x1 + bw * 0.30, y1 + bh * 0.36],
                        [x1 + bw * 0.70, y1 + bh * 0.36],
                        [x1 + bw * 0.50, y1 + bh * 0.56],
                        [x1 + bw * 0.34, y1 + bh * 0.76],
                        [x1 + bw * 0.66, y1 + bh * 0.76],
                    ];
                }

                candidates.push(DetectedFace {
                    bbox: [x1, y1, x2, y2],
                    score,
                    landmarks,
                });
            }
        }

        Ok(apply_nms(candidates, SCRFD_NMS_IOU))
    }
}

fn apply_nms(mut detections: Vec<DetectedFace>, iou_threshold: f32) -> Vec<DetectedFace> {
    detections.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<DetectedFace> = Vec::new();
    for det in detections {
        if kept.iter().all(|k| bbox_iou(k.bbox, det.bbox) <= iou_threshold) {
            kept.push(det);
        }
    }
    kept
}

fn bbox_iou(a: [f32; 4], b: [f32; 4]) -> f32 {
    let xx1 = a[0].max(b[0]);
    let yy1 = a[1].max(b[1]);
    let xx2 = a[2].min(b[2]);
    let yy2 = a[3].min(b[3]);
    let inter_w = (xx2 - xx1).max(0.0);
    let inter_h = (yy2 - yy1).max(0.0);
    let inter = inter_w * inter_h;
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let union = area_a + area_b - inter;
    if union <= 0.0 { 0.0 } else { inter / union }
}

/// CPU-only `InsightFace` `ArcFace` ONNX face recognizer (`w600k_mbf.onnx` / `w600k_r50.onnx`,
/// `112×112` RGB NCHW `(px - 127.5) / 127.5` -> 512-d L2-normalized embedding).
pub struct ArcFaceOrtEmbedder {
    session: Mutex<Session>,
}

impl std::fmt::Debug for ArcFaceOrtEmbedder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ArcFaceOrtEmbedder").finish_non_exhaustive()
    }
}

impl ArcFaceOrtEmbedder {
    /// Loads the `ArcFace` ONNX recognition model on CPU.
    pub fn load(model_path: &Path, intra_op_threads: usize) -> CoreResult<Self> {
        let session = build_cpu_session(model_path, intra_op_threads)?;
        Ok(Self {
            session: Mutex::new(session),
        })
    }
}

impl FaceEmbedder for ArcFaceOrtEmbedder {
    fn embed_aligned(&self, aligned_112: &RgbImage) -> CoreResult<Vec<f32>> {
        let img = if aligned_112.width() == ALIGNED_FACE_SIZE
            && aligned_112.height() == ALIGNED_FACE_SIZE
        {
            Cow::Borrowed(aligned_112)
        } else {
            Cow::Owned(image::imageops::resize(
                aligned_112,
                ALIGNED_FACE_SIZE,
                ALIGNED_FACE_SIZE,
                FilterType::Triangle,
            ))
        };

        let plane = (ALIGNED_FACE_SIZE * ALIGNED_FACE_SIZE) as usize;
        let mut input = vec![0.0_f32; 3 * plane];
        for y in 0..ALIGNED_FACE_SIZE {
            let row_off = (y * ALIGNED_FACE_SIZE) as usize;
            for x in 0..ALIGNED_FACE_SIZE {
                let p = img.get_pixel(x, y).0;
                let idx = row_off + x as usize;
                input[idx] = (f32::from(p[0]) - 127.5) / 127.5;
                input[plane + idx] = (f32::from(p[1]) - 127.5) / 127.5;
                input[2 * plane + idx] = (f32::from(p[2]) - 127.5) / 127.5;
            }
        }

        let tensor = Tensor::from_array((
            [
                1_usize,
                3,
                ALIGNED_FACE_SIZE as usize,
                ALIGNED_FACE_SIZE as usize,
            ],
            input,
        ))
        .map_err(|err| CoreError::Validation(format!("ArcFace input tensor failed: {err}")))?;

        let mut session = self
            .session
            .lock()
            .map_err(|_| CoreError::Conflict("ArcFace session lock poisoned".to_owned()))?;
        let input_name = session
            .inputs()
            .first()
            .map_or_else(|| "input.1".to_owned(), |o| o.name().to_owned());

        let outputs = session
            .run(vec![(
                Cow::Owned(input_name),
                SessionInputValue::from(tensor),
            )])
            .map_err(|err| CoreError::Validation(format!("ArcFace inference failed: {err}")))?;

        if outputs.len() == 0 {
            return Err(CoreError::Validation(
                "ArcFace ONNX session produced no outputs".to_owned(),
            ));
        }
        let (_, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|err| CoreError::Validation(format!("ArcFace output extract failed: {err}")))?;
        let mut emb = data.to_vec();
        l2_normalize(&mut emb);
        Ok(emb)
    }
}

struct LoadedFaceRuntime {
    detector: Arc<dyn FaceDetector>,
    embedder: Arc<dyn FaceEmbedder>,
    det_path: PathBuf,
    rec_path: PathBuf,
    last_used: Instant,
}

/// Lazy-loading CPU-only runtime for SCRFD + `ArcFace` ONNX sessions with idle unloading
/// and deterministic test mock injection.
pub struct FaceAiRuntime {
    intra_op_threads: usize,
    slot: Mutex<Option<LoadedFaceRuntime>>,
    mock_override: Option<(Arc<dyn FaceDetector>, Arc<dyn FaceEmbedder>)>,
}

impl std::fmt::Debug for FaceAiRuntime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FaceAiRuntime")
            .field("intra_op_threads", &self.intra_op_threads)
            .field("has_mock_override", &self.mock_override.is_some())
            .finish_non_exhaustive()
    }
}

impl FaceAiRuntime {
    /// Creates a new lazy CPU face runtime configured with `intra_op_threads`.
    #[must_use]
    pub fn new(intra_op_threads: usize) -> Self {
        Self {
            intra_op_threads: intra_op_threads.max(1),
            slot: Mutex::new(None),
            mock_override: None,
        }
    }

    /// Creates a runtime backed by explicit mock detector/embedder implementations (for tests).
    #[must_use]
    pub fn with_mocks(
        detector: Arc<dyn FaceDetector>,
        embedder: Arc<dyn FaceEmbedder>,
    ) -> Self {
        Self {
            intra_op_threads: 1,
            slot: Mutex::new(None),
            mock_override: Some((detector, embedder)),
        }
    }

    /// Returns `true` if mocks are injected or both configured ONNX face models exist on disk.
    #[must_use]
    pub fn is_ready(&self, config: &CasierConfig) -> bool {
        if self.mock_override.is_some() {
            return true;
        }
        crate::models::face_models_ready(config)
    }

    /// Lazily loads (or returns cached) CPU SCRFD detector and `ArcFace` embedder.
    pub fn get_or_load(
        &self,
        config: &CasierConfig,
    ) -> CoreResult<(Arc<dyn FaceDetector>, Arc<dyn FaceEmbedder>)> {
        if let Some((ref det, ref emb)) = self.mock_override {
            return Ok((Arc::clone(det), Arc::clone(emb)));
        }

        let (det_path, rec_path) = face_model_paths(config);
        if !det_path.is_file() || !rec_path.is_file() {
            return Err(CoreError::NotFound(format!(
                "face ONNX models missing (expected {} and {}); run `casier models pull --faces`",
                det_path.display(),
                rec_path.display()
            )));
        }

        let mut guard = self
            .slot
            .lock()
            .map_err(|_| CoreError::Conflict("face AI runtime lock poisoned".to_owned()))?;
        if let Some(loaded) = guard.as_mut()
            && loaded.det_path == det_path
            && loaded.rec_path == rec_path
        {
            loaded.last_used = Instant::now();
            return Ok((Arc::clone(&loaded.detector), Arc::clone(&loaded.embedder)));
        }

        let detector: Arc<dyn FaceDetector> =
            Arc::new(ScrfdOrtDetector::load(&det_path, self.intra_op_threads)?);
        let embedder: Arc<dyn FaceEmbedder> =
            Arc::new(ArcFaceOrtEmbedder::load(&rec_path, self.intra_op_threads)?);
        *guard = Some(LoadedFaceRuntime {
            detector: Arc::clone(&detector),
            embedder: Arc::clone(&embedder),
            det_path,
            rec_path,
            last_used: Instant::now(),
        });
        Ok((detector, embedder))
    }

    /// Unloads idle SCRFD/`ArcFace` CPU sessions after `idle_unload` to keep idle RAM low.
    #[must_use]
    pub fn unload_if_idle(&self, now: Instant, idle_unload: Duration) -> bool {
        if let Ok(mut guard) = self.slot.lock()
            && let Some(loaded) = guard.as_ref()
            && now.saturating_duration_since(loaded.last_used) >= idle_unload
        {
            *guard = None;
            crate::ai::onnx::trim_process_heap();
            tracing::info!("unloaded idle CPU face ONNX sessions");
            return true;
        }
        false
    }
}

/// Runs end-to-end face detection, 5-point alignment, `ArcFace` embedding, `96×96` `.webp` avatar
/// crop writing, and incremental cosine clustering for one item across one or more EXIF-oriented
/// frames (`(None, image)` for photos, `(Some(idx), keyframe)` for videos).
pub fn process_item_faces(
    db: &mut Database,
    config: &CasierConfig,
    item_id: Uuid,
    detector: &dyn FaceDetector,
    embedder: &dyn FaceEmbedder,
    frames: &[(Option<u32>, DynamicImage)],
    now_secs: i64,
) -> CoreResult<Vec<FaceSummary>> {
    let (category_slug, existing_tags) = {
        let conn = db.conn();
        let Some(item) = crate::db::repos::items::get(conn, item_id)? else {
            return Ok(Vec::new());
        };
        let assigned = tags::list_for_item(conn, item_id)?
            .into_iter()
            .map(|t| t.slug)
            .collect::<Vec<_>>();
        (item.category_slug, assigned)
    };

    if should_skip_illustrated(config, category_slug.as_deref(), &existing_tags) {
        return Ok(Vec::new());
    }

    let cache_dir =
        expand_path(&config.paths.cache_dir).unwrap_or_else(|_| config.paths.cache_dir.clone());
    let mut prepared: Vec<NewFaceInput> = Vec::new();
    for (source_frame, img) in frames {
        let detections = detector.detect(
            img,
            config.ai_faces.min_det_score,
            config.ai_faces.min_face_px,
        )?;
        for det in detections {
            let aligned = align_face_112x112(img, &det);
            let embedding = embedder.embed_aligned(&aligned)?;
            let face_id = Uuid::now_v7();
            let crop_key = write_face_crop_webp(&cache_dir, face_id, img, det.bbox)?;
            prepared.push(NewFaceInput {
                id: face_id,
                item_id,
                bbox_x: det.bbox[0],
                bbox_y: det.bbox[1],
                bbox_w: (det.bbox[2] - det.bbox[0]).max(0.0),
                bbox_h: (det.bbox[3] - det.bbox[1]).max(0.0),
                det_score: det.score,
                embedding,
                crop_key,
                source_frame: *source_frame,
            });
        }
    }

    let threshold = config.ai_faces.similarity_threshold;
    let (persisted, stale_crops) = db.with_transaction(|tx| {
        let old_crops = people::clear_faces_for_item(tx, item_id, now_secs)?;
        let mut results = Vec::with_capacity(prepared.len());
        for input in &prepared {
            results.push(people::insert_face_and_cluster(
                tx, input, threshold, now_secs,
            )?);
        }
        Ok((results, old_crops))
    })?;

    // Best-effort cleanup of replaced crop files on disk.
    let faces_dir = cache_dir.join("faces");
    for old_key in stale_crops {
        if is_safe_face_crop_key(&old_key) {
            let _ = std::fs::remove_file(faces_dir.join(old_key));
        }
    }

    Ok(persisted)
}
