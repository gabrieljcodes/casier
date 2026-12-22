//! Bounded image decoding (anti-decompression bomb), atomic WebP thumbnails,
//! pure-Rust 64-bit DCT perceptual hashing (`pHash`), and `SigLIP` 2 tensor prep.

use std::io::{Cursor, Write};
use std::path::Path;

use image::imageops::FilterType;
use image::metadata::Orientation;
use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader, Limits};
use tempfile::NamedTempFile;

use crate::error::{CoreError, CoreResult};

/// Maximum accepted image width during decoding.
pub const MAX_IMAGE_WIDTH: u32 = 16_384;

/// Maximum accepted image height during decoding.
pub const MAX_IMAGE_HEIGHT: u32 = 16_384;

/// Maximum accepted image decode allocation (256 MiB).
pub const MAX_IMAGE_ALLOC_BYTES: u64 = 256 * 1024 * 1024;

/// Default longest edge for cached `.webp` thumbnails.
pub const DEFAULT_THUMB_MAX_EDGE: u32 = 512;

/// Default longest edge for high-resolution Quick Look previews.
pub const DEFAULT_PREVIEW_MAX_EDGE: u32 = 1600;

/// Maximum permitted longest edge for Quick Look previews.
pub const MAX_PREVIEW_EDGE: u32 = 1920;

/// Input spatial dimension expected by `SigLIP 2 Base Patch16 256`.
pub const SIGLIP_IMAGE_SIZE: u32 = 256;

const PHASH_INPUT_SIZE: u32 = 32;
const PHASH_DCT_SIZE: usize = 8;

/// Applies a raw EXIF orientation tag value (`1..=8`) to `img` in place.
///
/// Invalid or unknown tags (including `1`) leave the image unchanged.
pub fn apply_exif_orientation_code(img: &mut DynamicImage, exif_orientation: u16) {
    if let Ok(code) = u8::try_from(exif_orientation)
        && let Some(orient) = Orientation::from_exif(code)
    {
        img.apply_orientation(orient);
    }
}

/// Decodes an image from `path` with strict dimension and allocation limits
/// to guard against decompression bombs, automatically applying EXIF orientation (tags 2–8).
pub fn load_bounded_image(path: &Path) -> CoreResult<DynamicImage> {
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_IMAGE_WIDTH);
    limits.max_image_height = Some(MAX_IMAGE_HEIGHT);
    limits.max_alloc = Some(MAX_IMAGE_ALLOC_BYTES);

    let mut reader = ImageReader::open(path)?.with_guessed_format()?;
    reader.limits(limits);

    let mut decoder = reader.into_decoder().map_err(|err| {
        CoreError::Validation(format!(
            "bounded image decode failed for {}: {err}",
            path.display()
        ))
    })?;
    let orientation = decoder.orientation().unwrap_or(Orientation::NoTransforms);
    let mut img = DynamicImage::from_decoder(decoder).map_err(|err| {
        CoreError::Validation(format!(
            "bounded image decode failed for {}: {err}",
            path.display()
        ))
    })?;
    img.apply_orientation(orientation);
    Ok(img)
}

/// Encodes `img` to WebP resized to fit within `max_edge` (clamped to `64..=MAX_PREVIEW_EDGE`).
pub fn encode_webp_preview(img: &DynamicImage, max_edge: u32) -> CoreResult<Vec<u8>> {
    let clamped = max_edge.clamp(64, MAX_PREVIEW_EDGE);
    let resized = if img.width() > clamped || img.height() > clamped {
        img.resize(clamped, clamped, FilterType::Triangle)
    } else {
        img.clone()
    };

    let normalized = if resized.color().has_alpha() {
        DynamicImage::ImageRgba8(resized.to_rgba8())
    } else {
        DynamicImage::ImageRgb8(resized.to_rgb8())
    };

    let mut encoded = Cursor::new(Vec::new());
    normalized
        .write_to(&mut encoded, ImageFormat::WebP)
        .map_err(|err| CoreError::Validation(format!("webp preview encode failed: {err}")))?;
    Ok(encoded.into_inner())
}

/// Computes a pure-Rust 64-bit DCT perceptual hash (`16`-char lowercase hex).
///
/// Resizes to `32x32` grayscale, evaluates the top-left `8x8` orthonormal 2D
/// DCT-II block, thresholds the 63 AC coefficients against their median (leaving
/// the DC bit at `0` for brightness invariance), and encodes the bitmask as hex.
#[must_use]
pub fn compute_phash_hex(img: &DynamicImage) -> String {
    let gray = img
        .resize_exact(PHASH_INPUT_SIZE, PHASH_INPUT_SIZE, FilterType::Triangle)
        .to_luma8();

    let n = PHASH_INPUT_SIZE as usize;
    let n_f = f64::from(PHASH_INPUT_SIZE);
    let mut cos_table = [[0.0_f64; PHASH_INPUT_SIZE as usize]; PHASH_DCT_SIZE];
    for (k, row) in cos_table.iter_mut().enumerate() {
        let k_f = f64::from(u8::try_from(k).unwrap_or(0));
        for (i, cell) in row.iter_mut().enumerate() {
            let i_f = f64::from(u8::try_from(i).unwrap_or(0));
            let angle = std::f64::consts::PI * (2.0 * i_f + 1.0) * k_f / (2.0 * n_f);
            *cell = angle.cos();
        }
    }

    // Separable 1D DCT along rows for the first 8 frequencies.
    let mut row_dct = [[0.0_f64; PHASH_DCT_SIZE]; PHASH_INPUT_SIZE as usize];
    for (y, row_out) in row_dct.iter_mut().enumerate() {
        let y_u32 = u32::try_from(y).unwrap_or(0);
        for (u, out) in row_out.iter_mut().enumerate() {
            let mut sum = 0.0_f64;
            for (x, &cos_val) in cos_table[u].iter().enumerate().take(n) {
                let x_u32 = u32::try_from(x).unwrap_or(0);
                let pixel = f64::from(gray.get_pixel(x_u32, y_u32)[0]);
                sum += pixel * cos_val;
            }
            *out = sum * dct_alpha(u);
        }
    }

    // Complete 2D DCT along columns for the top-left 8x8 block.
    let mut dct = [0.0_f64; PHASH_DCT_SIZE * PHASH_DCT_SIZE];
    let mut ac_values = [0.0_f64; PHASH_DCT_SIZE * PHASH_DCT_SIZE - 1];
    let mut ac_idx = 0_usize;
    for v in 0..PHASH_DCT_SIZE {
        let alpha_v = dct_alpha(v);
        for u in 0..PHASH_DCT_SIZE {
            let mut sum = 0.0_f64;
            for (y, row) in row_dct.iter().enumerate() {
                sum += row[u] * cos_table[v][y];
            }
            let coeff = sum * alpha_v;
            dct[v * PHASH_DCT_SIZE + u] = coeff;
            if v != 0 || u != 0 {
                ac_values[ac_idx] = coeff;
                ac_idx += 1;
            }
        }
    }

    ac_values.sort_by(f64::total_cmp);
    // 63 AC elements -> index 31 is the exact median.
    let median = ac_values[ac_values.len() / 2];

    let mut bits = 0_u64;
    for (idx, &coeff) in dct.iter().enumerate().skip(1) {
        if coeff > median {
            bits |= 1_u64 << idx;
        }
    }

    format!("{bits:016x}")
}

/// Computes the Hamming distance between two 16-char lowercase/uppercase hex
/// `pHash` values, returning `None` if either string is malformed.
#[must_use]
pub fn phash_hamming_distance(a: &str, b: &str) -> Option<u32> {
    if a.len() != 16 || b.len() != 16 {
        return None;
    }
    let lhs = u64::from_str_radix(a, 16).ok()?;
    let rhs = u64::from_str_radix(b, 16).ok()?;
    Some((lhs ^ rhs).count_ones())
}

/// Encodes `img` to WebP (bounded by `max_edge`) and writes it atomically to
/// `<cache_dir>/thumbs/<blake3[..2]>/<blake3>.webp`.
///
/// Returns the relative `thumb_key` (`"<2>/<blake3>.webp"`).
pub fn write_webp_thumbnail(
    cache_dir: &Path,
    blake3: &str,
    img: &DynamicImage,
    max_edge: u32,
) -> CoreResult<String> {
    if blake3.len() < 2 || !blake3.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(CoreError::InvalidInput(format!(
            "invalid blake3 digest for thumbnail key: `{blake3}`"
        )));
    }
    let blake3_lower = blake3.to_ascii_lowercase();
    let shard = &blake3_lower[..2];
    let thumb_key = format!("{shard}/{blake3_lower}.webp");
    let shard_dir = cache_dir.join("thumbs").join(shard);
    let dest = shard_dir.join(format!("{blake3_lower}.webp"));

    let max_edge = max_edge.max(1);
    let resized = if img.width() > max_edge || img.height() > max_edge {
        img.resize(max_edge, max_edge, FilterType::Triangle)
    } else {
        img.clone()
    };

    let normalized = if resized.color().has_alpha() {
        DynamicImage::ImageRgba8(resized.to_rgba8())
    } else {
        DynamicImage::ImageRgb8(resized.to_rgb8())
    };

    let mut encoded = Cursor::new(Vec::new());
    normalized
        .write_to(&mut encoded, ImageFormat::WebP)
        .map_err(|err| CoreError::Validation(format!("webp thumbnail encode failed: {err}")))?;

    std::fs::create_dir_all(&shard_dir)?;
    let mut tmp = NamedTempFile::new_in(&shard_dir)?;
    tmp.write_all(&encoded.into_inner())?;
    tmp.as_file().sync_all()?;
    tmp.persist(&dest).map_err(|err| CoreError::Io(err.error))?;

    Ok(thumb_key)
}

/// Prepares an image tensor for `SigLIP 2 Base Patch16 256`.
///
/// Resizes to exact `256x256` (`FilterType::Triangle`), converts to RGB, packs
/// CHW layout `[3, 256, 256]`, and normalizes with `mean = 0.5, std = 0.5`:
/// `(pixel_u8 as f32 / 255.0 - 0.5) / 0.5` in `[-1.0, 1.0]`.
#[must_use]
pub fn prepare_siglip_image_tensor(img: &DynamicImage) -> Vec<f32> {
    let rgb = img
        .resize_exact(SIGLIP_IMAGE_SIZE, SIGLIP_IMAGE_SIZE, FilterType::Triangle)
        .to_rgb8();

    let plane = (SIGLIP_IMAGE_SIZE as usize) * (SIGLIP_IMAGE_SIZE as usize);
    let mut out = vec![0.0_f32; 3 * plane];
    for (idx, pixel) in rgb.pixels().enumerate() {
        out[idx] = (f32::from(pixel[0]) / 255.0 - 0.5) / 0.5;
        out[plane + idx] = (f32::from(pixel[1]) / 255.0 - 0.5) / 0.5;
        out[2 * plane + idx] = (f32::from(pixel[2]) / 255.0 - 0.5) / 0.5;
    }
    out
}

fn dct_alpha(k: usize) -> f64 {
    if k == 0 {
        std::f64::consts::FRAC_1_SQRT_2
    } else {
        1.0
    }
}
