//! Tier 1 CPU-only AI embeddings (`SigLIP` 2 + `multilingual-e5-small`),
//! calibration helpers, lazy session management, and offline deterministic mocks.

pub mod mocks;
pub mod onnx;
pub mod traits;

pub use mocks::{MockTextEmbedder, MockVisualEmbedder};
pub use onnx::{E5OrtEmbedder, LazyCpuAiManager, Siglip2OrtEmbedder, trim_process_heap};
pub use traits::{
    CALIBRATION_FILENAME, E5_DIMS, E5_MAX_TOKENS, E5_MODEL_ID, SIGLIP2_DIMS, SIGLIP2_MAX_TOKENS,
    SIGLIP2_MODEL_ID, SiglipCalibration, TextEmbedder, VisualEmbedder, dot_f32, e5_format_passage,
    e5_format_query, f16_le_bytes_to_f32, f32_to_f16_le_bytes, l2_normalize, masked_mean_pool,
};
