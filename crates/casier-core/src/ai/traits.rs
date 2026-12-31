use std::path::Path;

use half::f16;
use image::DynamicImage;
use serde::{Deserialize, Serialize};

use crate::error::{CoreError, CoreResult};

/// Canonical model identifier for `SigLIP` 2 Base Patch16 256.
pub const SIGLIP2_MODEL_ID: &str = "siglip2-base-patch16-256";
/// Embedding dimensionality for `SigLIP` 2 Base Patch16 256.
pub const SIGLIP2_DIMS: usize = 768;
/// Fixed padded token length expected by `SigLIP` 2 Base Patch16 256 text encoder.
pub const SIGLIP2_MAX_TOKENS: usize = 64;

/// Canonical model identifier for `multilingual-e5-small`.
pub const E5_MODEL_ID: &str = "multilingual-e5-small";
/// Embedding dimensionality for `multilingual-e5-small`.
pub const E5_DIMS: usize = 384;
/// Maximum input token length for `multilingual-e5-small`.
pub const E5_MAX_TOKENS: usize = 512;

/// Optional JSON filename placed next to `SigLIP` 2 ONNX files to override calibration.
pub const CALIBRATION_FILENAME: &str = "calibration.json";

/// Sigmoid calibration parameters mapping raw `SigLIP` 2 cosine dot products
/// into `[0.0, 1.0]` probability-like relevance scores.
///
/// `SigLIP` models exhibit a compressed cosine similarity range (often `0.03..0.22`
/// for real text-image pairs). Raw cosine thresholds therefore behave poorly;
/// applying `sigmoid(dot * logit_scale + logit_bias)` aligns with the training loss.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SiglipCalibration {
    /// Multiplicative logit scale (linear scale, i.e. `exp(raw_logit_scale)`).
    pub logit_scale: f32,
    /// Additive logit bias.
    pub logit_bias: f32,
}

impl Default for SiglipCalibration {
    fn default() -> Self {
        Self {
            logit_scale: 112.0,
            logit_bias: -12.9,
        }
    }
}

impl SiglipCalibration {
    /// Validates that both calibration parameters are finite and `logit_scale > 0`.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.logit_scale.is_finite() && self.logit_scale > 0.0 && self.logit_bias.is_finite()
    }

    /// Loads calibration from `<model_dir>/calibration.json`, falling back to
    /// [`Self::default`] when the file is absent, unreadable, or invalid.
    #[must_use]
    pub fn load_from_dir(model_dir: &Path) -> Self {
        let path = model_dir.join(CALIBRATION_FILENAME);
        let Ok(raw) = std::fs::read_to_string(&path) else {
            return Self::default();
        };
        match serde_json::from_str::<Self>(&raw) {
            Ok(cal) if cal.is_valid() => cal,
            Ok(cal) => {
                tracing::warn!(
                    path = %path.display(),
                    logit_scale = cal.logit_scale,
                    logit_bias = cal.logit_bias,
                    "ignoring invalid siglip calibration values; using defaults"
                );
                Self::default()
            }
            Err(err) => {
                tracing::warn!(
                    path = %path.display(),
                    error = %err,
                    "failed to parse siglip calibration.json; using defaults"
                );
                Self::default()
            }
        }
    }

    /// Maps a raw dot product (cosine similarity of L2-normalized vectors)
    /// into a calibrated score in `[0.0, 1.0]`.
    #[must_use]
    pub fn calibrated_score(&self, dot: f32) -> f32 {
        if !dot.is_finite() || !self.is_valid() {
            return 0.0;
        }
        let logit = dot * self.logit_scale + self.logit_bias;
        let prob = 1.0_f32 / (1.0_f32 + (-logit).exp());
        if prob.is_finite() {
            prob.clamp(0.0, 1.0)
        } else {
            0.0
        }
    }
}

/// Visual-multimodal embedding provider (e.g. `SigLIP` 2 Base Patch16 256).
pub trait VisualEmbedder: Send + Sync {
    /// Model identifier recorded in `item_vectors.model_id`.
    fn model_id(&self) -> &str;

    /// Vector dimensionality (e.g. `768`).
    fn dims(&self) -> usize;

    /// Sigmoid calibration parameters for scoring raw dot products.
    fn calibration(&self) -> SiglipCalibration;

    /// Embeds an image into an L2-normalized float vector.
    fn embed_image(&self, img: &DynamicImage) -> CoreResult<Vec<f32>>;

    /// Embeds a text query into the shared visual space (L2-normalized).
    fn embed_text_visual(&self, text: &str) -> CoreResult<Vec<f32>>;

    /// Drops any internally cached sub-sessions idle for at least `idle_unload`.
    fn unload_idle_subsessions(
        &self,
        _now: std::time::Instant,
        _idle_unload: std::time::Duration,
    ) -> bool {
        false
    }
}

/// Semantic multilingual text embedding provider (e.g. `multilingual-e5-small`).
pub trait TextEmbedder: Send + Sync {
    /// Model identifier recorded in `item_vectors.model_id`.
    fn model_id(&self) -> &str;

    /// Vector dimensionality (e.g. `384`).
    fn dims(&self) -> usize;

    /// Embeds a search query using the mandatory `"query: "` prefix (L2-normalized).
    fn embed_query(&self, query: &str) -> CoreResult<Vec<f32>>;

    /// Embeds a document passage using the mandatory `"passage: "` prefix (L2-normalized).
    fn embed_passage(&self, passage: &str) -> CoreResult<Vec<f32>>;
}

/// Normalizes `vec` in place to unit L2 norm using `f64` accumulation.
///
/// Non-finite entries are replaced with `0.0`. Vectors with norm `<= 1e-12`
/// are left zeroed/unchanged to avoid NaN propagation.
pub fn l2_normalize(vec: &mut [f32]) {
    let mut sum_sq = 0.0_f64;
    for v in vec.iter_mut() {
        if v.is_finite() {
            let vf = f64::from(*v);
            sum_sq += vf * vf;
        } else {
            *v = 0.0;
        }
    }
    let norm = sum_sq.sqrt();
    if norm <= 1e-12 {
        return;
    }
    let inv = 1.0_f64 / norm;
    for v in vec.iter_mut() {
        #[allow(clippy::cast_possible_truncation)]
        {
            *v = (f64::from(*v) * inv) as f32;
        }
    }
}

/// Encodes an `f32` embedding slice as little-endian IEEE 754 `f16` bytes.
#[must_use]
pub fn f32_to_f16_le_bytes(values: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 2);
    for &v in values {
        bytes.extend_from_slice(&f16::from_f32(v).to_le_bytes());
    }
    bytes
}

/// Decodes little-endian IEEE 754 `f16` bytes into an `f32` vector.
pub fn f16_le_bytes_to_f32(bytes: &[u8]) -> CoreResult<Vec<f32>> {
    if !bytes.len().is_multiple_of(2) {
        return Err(CoreError::InvalidInput(format!(
            "f16 byte slice length {} must be even",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for &pair in bytes.as_chunks::<2>().0 {
        out.push(f16::from_le_bytes(pair).to_f32());
    }
    Ok(out)
}

/// Formats a search query with the mandatory E5 prefix (`"query: ..."`).
#[must_use]
pub fn e5_format_query(text: &str) -> String {
    format!("query: {}", text.trim())
}

/// Formats an indexed document passage with the mandatory E5 prefix (`"passage: ..."`).
#[must_use]
pub fn e5_format_passage(text: &str) -> String {
    format!("passage: {}", text.trim())
}

/// Computes masked mean pooling over flattened `[seq_len, hidden]` token embeddings,
/// strictly ignoring positions where `attention_mask[t] == 0`.
///
/// The returned vector has length `hidden` and is **not** L2-normalized; callers
/// should follow up with [`l2_normalize`] for E5 embeddings.
#[must_use]
pub fn masked_mean_pool(
    token_embeds: &[f32],
    seq_len: usize,
    hidden: usize,
    attention_mask: &[i64],
) -> Vec<f32> {
    if seq_len == 0 || hidden == 0 {
        return vec![0.0; hidden];
    }
    assert!(
        attention_mask.len() >= seq_len,
        "attention_mask length {} < seq_len {seq_len}",
        attention_mask.len()
    );
    let required = seq_len
        .checked_mul(hidden)
        .expect("token_embeds dimensions overflow");
    assert!(
        token_embeds.len() >= required,
        "token_embeds length {} < seq_len * hidden ({required})",
        token_embeds.len()
    );

    let mut acc = vec![0.0_f64; hidden];
    let mut active_tokens = 0_u64;

    for (t, &mask) in attention_mask.iter().take(seq_len).enumerate() {
        if mask == 0 {
            continue;
        }
        active_tokens += 1;
        let offset = t * hidden;
        let row = &token_embeds[offset..offset + hidden];
        for (dst, &val) in acc.iter_mut().zip(row.iter()) {
            if val.is_finite() {
                *dst += f64::from(val);
            }
        }
    }

    if active_tokens == 0 {
        return vec![0.0; hidden];
    }

    #[allow(clippy::cast_precision_loss)]
    let inv = 1.0_f64 / active_tokens as f64;
    acc.into_iter()
        .map(|sum| {
            #[allow(clippy::cast_possible_truncation)]
            {
                (sum * inv) as f32
            }
        })
        .collect()
}

/// Computes a scalar `f32` dot product reference value in `f64` precision.
#[must_use]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(
        a.len(),
        b.len(),
        "dot_f32 length mismatch: {} vs {}",
        a.len(),
        b.len()
    );
    let mut acc = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += f64::from(x) * f64::from(y);
    }
    #[allow(clippy::cast_possible_truncation)]
    {
        acc as f32
    }
}
