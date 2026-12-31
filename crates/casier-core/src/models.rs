//! Standalone model manifest, status inspection, and atomic `HuggingFace` downloader.
//!
//! All revisions, filenames, byte sizes, and LFS SHA256 digests in
//! [`DEFAULT_MODEL_ARTIFACTS`] were verified live against the `HuggingFace` Hub API
//! (`https://huggingface.co/api/models/...?blobs=true`) on 2026-12-19.

use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};

use casier_protocol::api::{ModelKind, ModelStatusEntry};
use casier_protocol::config::{CasierConfig, expand_path};
use sha2::{Digest, Sha256};

use crate::error::{CoreError, CoreResult};
use crate::fs::naming::validate_within_root;

/// Default `HuggingFace` Hub base URL.
pub const DEFAULT_HF_BASE_URL: &str = "https://huggingface.co";

const DOWNLOAD_BUF_BYTES: usize = 64 * 1024;
const PROGRESS_EMIT_BYTES: u64 = 512 * 1024;

/// Static manifest entry describing a single downloadable model artifact.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelArtifact {
    /// Logical model group ID (e.g. `"siglip2-base-patch16-256"`, `"qwen3-vl-4b"`).
    pub id: &'static str,
    /// Unique artifact identifier within the manifest.
    pub artifact_id: &'static str,
    /// Artifact role (`Visual`, `Text`, `Vlm`, `Mmproj`).
    pub kind: ModelKind,
    /// `HuggingFace` repository ID (`owner/repo`).
    pub repo_id: &'static str,
    /// Pinned 40-character git commit SHA on `HuggingFace` Hub.
    pub revision: &'static str,
    /// Relative path inside the upstream repository.
    pub remote_path: &'static str,
    /// Safe relative path inside `config.paths.models_dir`.
    pub local_rel_path: &'static str,
    /// Pinned lowercase hex SHA256 digest from `HuggingFace` LFS metadata, when available.
    pub expected_sha256: Option<&'static str>,
    /// Exact upstream file size in bytes, when known.
    pub size_bytes: Option<u64>,
    /// Approximate size hint in MiB for CLI display.
    pub size_hint_mib: Option<u64>,
}

/// Lifecycle phase reported to [`pull_models`] progress callbacks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PullStatus {
    /// Existing local file was reused without downloading.
    Skipped,
    /// Streaming bytes into `<dest>.part`.
    Downloading,
    /// Verifying SHA256 digest of the downloaded `.part` file.
    Verifying,
    /// Verified and atomically moved into final path.
    Done,
}

/// Progress snapshot emitted during model downloads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PullProgress {
    /// Unique artifact identifier.
    pub artifact_id: String,
    /// Relative destination filename.
    pub filename: String,
    /// Bytes written so far.
    pub downloaded_bytes: u64,
    /// Total expected bytes, if known.
    pub total_bytes: Option<u64>,
    /// Current phase.
    pub status: PullStatus,
}

/// Final outcome returned for each requested artifact in [`pull_models`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PullOutcome {
    /// Unique artifact identifier.
    pub artifact_id: String,
    /// Resolved local destination path.
    pub path: PathBuf,
    /// `true` if an existing local file was kept without downloading.
    pub skipped: bool,
    /// `true` if SHA256 matched `expected_sha256`.
    pub verified: bool,
    /// Final file size in bytes.
    pub bytes: u64,
}

/// Default pinned model manifest for `casier` (all revisions & SHA256s live-verified
/// via `HuggingFace` Hub API on 2026-12-19).
pub const DEFAULT_MODEL_ARTIFACTS: &[ModelArtifact] = &[
    // SigLIP 2 Base Patch16 256 (ONNX split quantized vision + text + tokenizer)
    ModelArtifact {
        id: "siglip2-base-patch16-256",
        artifact_id: "siglip2-base-patch16-256/vision",
        kind: ModelKind::Visual,
        repo_id: "onnx-community/siglip2-base-patch16-256-ONNX",
        revision: "d1114256522a37ffa257a0a58017348ab0058db2",
        remote_path: "onnx/vision_model_quantized.onnx",
        local_rel_path: "siglip2-base-patch16-256/vision_model_quantized.onnx",
        expected_sha256: Some("f2eb8ccfa3dc0b3761d9ea9a39554fe0f2be71b247ad7f68a80720ec88895650"),
        size_bytes: Some(94_737_653),
        size_hint_mib: Some(90),
    },
    ModelArtifact {
        id: "siglip2-base-patch16-256",
        artifact_id: "siglip2-base-patch16-256/text",
        kind: ModelKind::Visual,
        repo_id: "onnx-community/siglip2-base-patch16-256-ONNX",
        revision: "d1114256522a37ffa257a0a58017348ab0058db2",
        remote_path: "onnx/text_model_quantized.onnx",
        local_rel_path: "siglip2-base-patch16-256/text_model_quantized.onnx",
        expected_sha256: Some("6f59b39d880c413042314b79302b74d0dd93b273caf8fbfdb1eb2df61a7fefd4"),
        size_bytes: Some(283_438_275),
        size_hint_mib: Some(270),
    },
    ModelArtifact {
        id: "siglip2-base-patch16-256",
        artifact_id: "siglip2-base-patch16-256/tokenizer",
        kind: ModelKind::Visual,
        repo_id: "onnx-community/siglip2-base-patch16-256-ONNX",
        revision: "d1114256522a37ffa257a0a58017348ab0058db2",
        remote_path: "tokenizer.json",
        local_rel_path: "siglip2-base-patch16-256/tokenizer.json",
        expected_sha256: Some("cb9140fae3ac5122c972d37adf83e1248471a38147ad76f8215c8872c6fd8322"),
        size_bytes: Some(34_363_039),
        size_hint_mib: Some(33),
    },
    // multilingual-e5-small (quantized INT8 ONNX + tokenizer)
    ModelArtifact {
        id: "multilingual-e5-small",
        artifact_id: "multilingual-e5-small/model",
        kind: ModelKind::Text,
        repo_id: "Xenova/multilingual-e5-small",
        revision: "761b726dd34fb83930e26aab4e9ac3899aa1fa78",
        remote_path: "onnx/model_quantized.onnx",
        local_rel_path: "multilingual-e5-small/model_quantized.onnx",
        expected_sha256: Some("f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193"),
        size_bytes: Some(118_308_185),
        size_hint_mib: Some(113),
    },
    ModelArtifact {
        id: "multilingual-e5-small",
        artifact_id: "multilingual-e5-small/tokenizer",
        kind: ModelKind::Text,
        repo_id: "intfloat/multilingual-e5-small",
        revision: "614241f622f53c4eeff9890bdc4f31cfecc418b3",
        remote_path: "onnx/tokenizer.json",
        local_rel_path: "multilingual-e5-small/tokenizer.json",
        expected_sha256: Some("0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39"),
        size_bytes: Some(17_082_730),
        size_hint_mib: Some(16),
    },
    // VLM `fast` profile: Qwen3-VL-4B-Instruct Q4_K_M + mmproj Q8_0
    ModelArtifact {
        id: "qwen3-vl-4b",
        artifact_id: "qwen3-vl-4b/model",
        kind: ModelKind::Vlm,
        repo_id: "Qwen/Qwen3-VL-4B-Instruct-GGUF",
        revision: "1cd86afb9a95c410a6038ab3b40d8b578c892266",
        remote_path: "Qwen3VL-4B-Instruct-Q4_K_M.gguf",
        local_rel_path: "qwen3-vl-4b/Qwen3VL-4B-Instruct-Q4_K_M.gguf",
        expected_sha256: Some("66358cb18bb6b3b1b6675aa412c7a88ef01d228f481184d13668e5201c730a0a"),
        size_bytes: Some(2_497_281_664),
        size_hint_mib: Some(2382),
    },
    ModelArtifact {
        id: "qwen3-vl-4b",
        artifact_id: "qwen3-vl-4b/mmproj",
        kind: ModelKind::Mmproj,
        repo_id: "Qwen/Qwen3-VL-4B-Instruct-GGUF",
        revision: "1cd86afb9a95c410a6038ab3b40d8b578c892266",
        remote_path: "mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf",
        local_rel_path: "qwen3-vl-4b/mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf",
        expected_sha256: Some("30ba2c7dd3127a4561b6cba9d13d0f711c91bdb38742e2f56d73c8cb596bd06d"),
        size_bytes: Some(453_974_304),
        size_hint_mib: Some(433),
    },
    // VLM `quality` profile: Qwen3-VL-8B-Instruct Q4_K_M + mmproj Q8_0
    ModelArtifact {
        id: "qwen3-vl-8b",
        artifact_id: "qwen3-vl-8b/model",
        kind: ModelKind::Vlm,
        repo_id: "Qwen/Qwen3-VL-8B-Instruct-GGUF",
        revision: "f982a07559d4a2f6c8744d840bf6fccab30eea96",
        remote_path: "Qwen3VL-8B-Instruct-Q4_K_M.gguf",
        local_rel_path: "qwen3-vl-8b/Qwen3VL-8B-Instruct-Q4_K_M.gguf",
        expected_sha256: Some("67d1659bfe71b89d50b45a4ad1a9e5b997e5bb16ce5da66a6a6167abd569e9e2"),
        size_bytes: Some(5_027_784_800),
        size_hint_mib: Some(4795),
    },
    ModelArtifact {
        id: "qwen3-vl-8b",
        artifact_id: "qwen3-vl-8b/mmproj",
        kind: ModelKind::Mmproj,
        repo_id: "Qwen/Qwen3-VL-8B-Instruct-GGUF",
        revision: "f982a07559d4a2f6c8744d840bf6fccab30eea96",
        remote_path: "mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf",
        local_rel_path: "qwen3-vl-8b/mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf",
        expected_sha256: Some("c6ba85508d82f42590e6eb77d5340369ab6fecf107a7561d809523d8aa5f3bfd"),
        size_bytes: Some(752_289_728),
        size_hint_mib: Some(717),
    },
    // ASR default profile (`whisper-turbo`): ggml-large-v3-turbo-q8_0.bin (verified 2026-12-23)
    ModelArtifact {
        id: "whisper-turbo",
        artifact_id: "whisper-turbo/model",
        kind: ModelKind::Asr,
        repo_id: "ggerganov/whisper.cpp",
        revision: "5359861c739e955e79d9a303bcbc70fb988958b1",
        remote_path: "ggml-large-v3-turbo-q8_0.bin",
        local_rel_path: "whisper/ggml-large-v3-turbo-q8_0.bin",
        expected_sha256: Some("317eb69c11673c9de1e1f0d459b253999804ec71ac4c23c17ecf5fbe24e259a1"),
        size_bytes: Some(874_188_075),
        size_hint_mib: Some(834),
    },
    // ASR optional profile (`whisper-large`): ggml-large-v3-q5_0.bin (verified 2026-12-23; no q8_0 published upstream)
    ModelArtifact {
        id: "whisper-large",
        artifact_id: "whisper-large/model",
        kind: ModelKind::Asr,
        repo_id: "ggerganov/whisper.cpp",
        revision: "5359861c739e955e79d9a303bcbc70fb988958b1",
        remote_path: "ggml-large-v3-q5_0.bin",
        local_rel_path: "whisper/ggml-large-v3-q5_0.bin",
        expected_sha256: Some("d75795ecff3f83b5faa89d1900604ad8c780abd5739fae406de19f23ecd98ad1"),
        size_bytes: Some(1_081_140_203),
        size_hint_mib: Some(1031),
    },
    // Silero VAD v5.1.2 for eliminating hallucinations on silence/music/game clips (verified 2026-12-23)
    ModelArtifact {
        id: "whisper-vad",
        artifact_id: "whisper-vad/silero",
        kind: ModelKind::Vad,
        repo_id: "ggml-org/whisper-vad",
        revision: "9ffd54a1e1ee413ddf265af9913beaf518d1639b",
        remote_path: "ggml-silero-v5.1.2.bin",
        local_rel_path: "whisper/ggml-silero-v5.1.2.bin",
        expected_sha256: Some("29940d98d42b91fbd05ce489f3ecf7c72f0a42f027e4875919a28fb4c04ea2cf"),
        size_bytes: Some(885_098),
        size_hint_mib: Some(1),
    },
    // Local CPU face detector: InsightFace SCRFD 10G with 5 landmarks (verified 2026-12-25)
    ModelArtifact {
        id: "faces-det",
        artifact_id: "faces/det_10g",
        kind: ModelKind::FaceDetector,
        repo_id: "immich-app/buffalo_l",
        revision: "d09715916a0778919a770c343533641e250b8699",
        remote_path: "detection/model.onnx",
        local_rel_path: "faces/det_10g.onnx",
        expected_sha256: Some("5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91"),
        size_bytes: Some(16_923_827),
        size_hint_mib: Some(16),
    },
    // Local CPU face recognizer (default fast): ArcFace MobileFaceNet w600k_mbf 512-d (verified 2026-12-25)
    ModelArtifact {
        id: "faces-fast",
        artifact_id: "faces/w600k_mbf",
        kind: ModelKind::FaceRecognizer,
        repo_id: "immich-app/buffalo_s",
        revision: "0ff1751885575e62e084dff70549ce24a11fa5dc",
        remote_path: "recognition/model.onnx",
        local_rel_path: "faces/w600k_mbf.onnx",
        expected_sha256: Some("9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f"),
        size_bytes: Some(13_616_099),
        size_hint_mib: Some(13),
    },
    // Local CPU face recognizer (optional quality): ArcFace ResNet50 w600k_r50 512-d (verified 2026-12-25)
    ModelArtifact {
        id: "faces-quality",
        artifact_id: "faces/w600k_r50",
        kind: ModelKind::FaceRecognizer,
        repo_id: "immich-app/buffalo_l",
        revision: "d09715916a0778919a770c343533641e250b8699",
        remote_path: "recognition/model.onnx",
        local_rel_path: "faces/w600k_r50.onnx",
        expected_sha256: Some("4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43"),
        size_bytes: Some(174_383_860),
        size_hint_mib: Some(166),
    },
];

/// Validates that a manifest relative path contains only safe normal components
/// (no leading `/`, `..`, `.`, `\`, or NUL bytes).
pub fn validate_safe_rel_path(rel: &str) -> CoreResult<PathBuf> {
    if rel.is_empty() || rel.contains('\0') || rel.contains('\\') {
        return Err(CoreError::SecurityViolation(format!(
            "unsafe model manifest path: {rel:?}"
        )));
    }
    let path = Path::new(rel);
    if path.is_absolute() {
        return Err(CoreError::SecurityViolation(format!(
            "absolute model manifest path forbidden: {rel:?}"
        )));
    }
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::Normal(seg) => out.push(seg),
            _ => {
                return Err(CoreError::SecurityViolation(format!(
                    "disallowed component in model manifest path: {rel:?}"
                )));
            }
        }
    }
    if out.as_os_str().is_empty() {
        return Err(CoreError::SecurityViolation(format!(
            "empty model manifest path: {rel:?}"
        )));
    }
    Ok(out)
}

/// Builds the pinned `HuggingFace` resolve URL for an artifact.
#[must_use]
pub fn resolve_artifact_url(base_url: &str, artifact: &ModelArtifact) -> String {
    format!(
        "{}/{}/resolve/{}/{}",
        base_url.trim_end_matches('/'),
        artifact.repo_id,
        artifact.revision,
        artifact.remote_path
    )
}

/// Computes the streaming lowercase hex SHA256 digest of a file using a 64 KiB buffer.
pub fn sha256_file_hex(path: &Path) -> CoreResult<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0_u8; DOWNLOAD_BUF_BYTES];
    loop {
        let read = file.read(&mut buf)?;
        if read == 0 {
            break;
        }
        hasher.update(&buf[..read]);
    }
    Ok(bytes_to_lower_hex(&hasher.finalize()))
}

/// Selects manifest artifacts matching `targets` (empty or `["all"]` selects all).
///
/// Supports logical model IDs, unique `artifact_id`s, and VLM profile aliases
/// (`"fast"` -> `"qwen3-vl-4b"`, `"quality"` -> `"qwen3-vl-8b"`).
pub fn select_artifacts<'a>(
    manifest: &'a [ModelArtifact],
    targets: &[&str],
) -> CoreResult<Vec<&'a ModelArtifact>> {
    if targets.is_empty() || targets.iter().any(|t| t.eq_ignore_ascii_case("all")) {
        return Ok(manifest.iter().collect());
    }

    let mut selected = Vec::new();
    for raw in targets {
        let needle = match raw.to_ascii_lowercase().as_str() {
            "fast" => "qwen3-vl-4b",
            "quality" => "qwen3-vl-8b",
            "faces" => "faces-fast",
            _ => *raw,
        };
        let mut matched_any = false;
        for artifact in manifest {
            if (artifact.id.eq_ignore_ascii_case(needle)
                || artifact.artifact_id.eq_ignore_ascii_case(needle))
                && !selected
                    .iter()
                    .any(|s: &&ModelArtifact| s.artifact_id == artifact.artifact_id)
            {
                selected.push(artifact);
                matched_any = true;
            }
        }
        if !matched_any {
            return Err(CoreError::InvalidInput(format!(
                "unknown model target: {raw}"
            )));
        }
        // Automatically bundle Silero VAD when pulling either Whisper ASR profile.
        if matches!(needle, "whisper-turbo" | "whisper-large") {
            for vad in manifest.iter().filter(|a| a.id == "whisper-vad") {
                if !selected
                    .iter()
                    .any(|s: &&ModelArtifact| s.artifact_id == vad.artifact_id)
                {
                    selected.push(vad);
                }
            }
        }
        // Automatically bundle SCRFD detector when pulling either Face recognizer profile.
        if matches!(needle, "faces-fast" | "faces-quality") {
            for det in manifest.iter().filter(|a| a.id == "faces-det") {
                if !selected
                    .iter()
                    .any(|s: &&ModelArtifact| s.artifact_id == det.artifact_id)
                {
                    selected.push(det);
                }
            }
        }
    }
    Ok(selected)
}

/// Resolves the local ONNX paths for the SCRFD face detector and active `ArcFace` recognizer.
#[must_use]
pub fn face_model_paths(config: &CasierConfig) -> (PathBuf, PathBuf) {
    let models_dir =
        expand_path(&config.paths.models_dir).unwrap_or_else(|_| config.paths.models_dir.clone());
    let det_path = models_dir.join("faces/det_10g.onnx");
    let rec_rel = if config.ai_faces.model_profile == "faces-quality" {
        "faces/w600k_r50.onnx"
    } else {
        "faces/w600k_mbf.onnx"
    };
    let rec_path = models_dir.join(rec_rel);
    (det_path, rec_path)
}

/// Returns `true` when both the SCRFD detector and configured `ArcFace` recognizer exist on disk.
#[must_use]
pub fn face_models_ready(config: &CasierConfig) -> bool {
    let (det_path, rec_path) = face_model_paths(config);
    det_path.is_file() && rec_path.is_file()
}

/// Standalone atomic downloader for [`DEFAULT_MODEL_ARTIFACTS`] (works without `casierd`).
pub fn pull_models(
    models_dir: &Path,
    targets: &[&str],
    verify_existing: bool,
    progress_cb: impl FnMut(&PullProgress),
) -> CoreResult<Vec<PullOutcome>> {
    let selected = select_artifacts(DEFAULT_MODEL_ARTIFACTS, targets)?;
    let owned: Vec<ModelArtifact> = selected.into_iter().copied().collect();
    pull_artifacts_with_base_url(
        models_dir,
        &owned,
        DEFAULT_HF_BASE_URL,
        verify_existing,
        progress_cb,
    )
}

/// Downloads `artifacts` from `base_url` into `models_dir` with atomic `.part -> rename`
/// and optional SHA256 verification. Exposed for deterministic local mock-HTTP tests.
pub fn pull_artifacts_with_base_url(
    models_dir: &Path,
    artifacts: &[ModelArtifact],
    base_url: &str,
    verify_existing: bool,
    mut progress_cb: impl FnMut(&PullProgress),
) -> CoreResult<Vec<PullOutcome>> {
    std::fs::create_dir_all(models_dir)?;
    let mut outcomes = Vec::with_capacity(artifacts.len());
    for artifact in artifacts {
        let outcome = pull_single_artifact(
            models_dir,
            artifact,
            base_url,
            verify_existing,
            &mut progress_cb,
        )?;
        outcomes.push(outcome);
    }
    Ok(outcomes)
}

/// Inspects local installation and optional SHA256 verification status for every
/// managed artifact, honoring `config.ai_gpu.profiles` local path overrides.
#[must_use]
pub fn list_model_status(config: &CasierConfig, verify_hashes: bool) -> Vec<ModelStatusEntry> {
    let models_dir =
        expand_path(&config.paths.models_dir).unwrap_or_else(|_| config.paths.models_dir.clone());

    DEFAULT_MODEL_ARTIFACTS
        .iter()
        .map(|artifact| {
            let resolved_path = resolve_configured_path(config, &models_dir, artifact);
            let filename = resolved_path.file_name().map_or_else(
                || artifact.local_rel_path.to_owned(),
                |n| n.to_string_lossy().into_owned(),
            );
            let meta = std::fs::metadata(&resolved_path).ok();
            let installed = meta.as_ref().is_some_and(std::fs::Metadata::is_file);
            let size_bytes = meta.filter(std::fs::Metadata::is_file).map(|m| m.len());
            let verified = installed
                && verify_hashes
                && artifact.expected_sha256.is_some_and(|expected| {
                    sha256_file_hex(&resolved_path)
                        .is_ok_and(|actual| actual.eq_ignore_ascii_case(expected))
                });

            ModelStatusEntry {
                id: artifact.id.to_owned(),
                kind: artifact.kind,
                filename,
                path: resolved_path,
                revision: artifact.revision.to_owned(),
                expected_sha256: artifact.expected_sha256.map(str::to_owned),
                installed,
                verified,
                size_bytes,
                size_hint_mib: artifact.size_hint_mib,
            }
        })
        .collect()
}

fn resolve_configured_path(
    config: &CasierConfig,
    models_dir: &Path,
    artifact: &ModelArtifact,
) -> PathBuf {
    let profile_key = match artifact.id {
        "qwen3-vl-4b" => Some("fast"),
        "qwen3-vl-8b" => Some("quality"),
        _ => None,
    };
    if let Some(key) = profile_key
        && let Some(profile) = config.ai_gpu.profiles.get(key)
    {
        let override_path = match artifact.kind {
            ModelKind::Vlm => profile.model_path_override.as_ref(),
            ModelKind::Mmproj => profile.mmproj_path_override.as_ref(),
            _ => None,
        };
        if let Some(path) = override_path {
            return expand_path(path).unwrap_or_else(|_| path.clone());
        }
    }
    models_dir.join(artifact.local_rel_path)
}

fn check_existing_artifact(
    dest: &Path,
    artifact: &ModelArtifact,
    verify_existing: bool,
    progress_cb: &mut impl FnMut(&PullProgress),
) -> Option<PullOutcome> {
    let meta = std::fs::symlink_metadata(dest).ok()?;
    if !meta.file_type().is_file() {
        return None;
    }
    let existing_bytes = meta.len();
    let Some(expected) = artifact.expected_sha256.filter(|_| verify_existing) else {
        emit_progress(
            progress_cb,
            artifact,
            existing_bytes,
            Some(existing_bytes),
            PullStatus::Skipped,
        );
        return Some(PullOutcome {
            artifact_id: artifact.artifact_id.to_owned(),
            path: dest.to_path_buf(),
            skipped: true,
            verified: false,
            bytes: existing_bytes,
        });
    };

    emit_progress(
        progress_cb,
        artifact,
        existing_bytes,
        Some(existing_bytes),
        PullStatus::Verifying,
    );
    if sha256_file_hex(dest).is_ok_and(|actual| actual.eq_ignore_ascii_case(expected)) {
        emit_progress(
            progress_cb,
            artifact,
            existing_bytes,
            Some(existing_bytes),
            PullStatus::Skipped,
        );
        return Some(PullOutcome {
            artifact_id: artifact.artifact_id.to_owned(),
            path: dest.to_path_buf(),
            skipped: true,
            verified: true,
            bytes: existing_bytes,
        });
    }
    None
}

fn download_and_verify_part(
    url: &str,
    part_path: &Path,
    dest: &Path,
    parent: &Path,
    artifact: &ModelArtifact,
    progress_cb: &mut impl FnMut(&PullProgress),
) -> CoreResult<(u64, bool)> {
    let mut response = ureq::get(url).call().map_err(|err| {
        CoreError::Io(std::io::Error::other(format!(
            "HTTP error for {url}: {err}"
        )))
    })?;
    let total_bytes = response
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok())
        .or(artifact.size_bytes);

    let mut reader = response.body_mut().as_reader();
    let mut part_file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(part_path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0_u8; DOWNLOAD_BUF_BYTES];
    let mut written = 0_u64;
    let mut last_emit = 0_u64;

    loop {
        let read = reader.read(&mut buf)?;
        if read == 0 {
            break;
        }
        part_file.write_all(&buf[..read])?;
        hasher.update(&buf[..read]);
        written = written.saturating_add(read as u64);
        if written.saturating_sub(last_emit) >= PROGRESS_EMIT_BYTES {
            emit_progress(
                progress_cb,
                artifact,
                written,
                total_bytes,
                PullStatus::Downloading,
            );
            last_emit = written;
        }
    }
    part_file.sync_all()?;
    drop(part_file);

    emit_progress(
        progress_cb,
        artifact,
        written,
        total_bytes,
        PullStatus::Verifying,
    );
    let digest = bytes_to_lower_hex(&hasher.finalize());
    let verified = if let Some(expected) = artifact.expected_sha256 {
        if !digest.eq_ignore_ascii_case(expected) {
            return Err(CoreError::Validation(format!(
                "sha256 mismatch for {}: expected {expected}, got {digest}",
                artifact.artifact_id
            )));
        }
        true
    } else {
        false
    };

    std::fs::rename(part_path, dest)?;
    if let Ok(dir) = File::open(parent) {
        let _ = dir.sync_all();
    }
    Ok((written, verified))
}

fn pull_single_artifact(
    models_dir: &Path,
    artifact: &ModelArtifact,
    base_url: &str,
    verify_existing: bool,
    progress_cb: &mut impl FnMut(&PullProgress),
) -> CoreResult<PullOutcome> {
    let rel = validate_safe_rel_path(artifact.local_rel_path)?;
    let raw_dest = models_dir.join(&rel);
    let dest = validate_within_root(&raw_dest, models_dir)?;

    if let Some(outcome) = check_existing_artifact(&dest, artifact, verify_existing, progress_cb) {
        return Ok(outcome);
    }

    let parent = dest.parent().ok_or_else(|| {
        CoreError::InvalidInput(format!("destination has no parent: {}", dest.display()))
    })?;
    std::fs::create_dir_all(parent)?;
    let part_path = dest.with_file_name(format!(
        "{}.part",
        dest.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("artifact")
    ));

    let url = resolve_artifact_url(base_url, artifact);
    let (bytes, verified) =
        match download_and_verify_part(&url, &part_path, &dest, parent, artifact, progress_cb) {
            Ok(res) => res,
            Err(err) => {
                let _ = std::fs::remove_file(&part_path);
                return Err(err);
            }
        };

    emit_progress(progress_cb, artifact, bytes, Some(bytes), PullStatus::Done);
    Ok(PullOutcome {
        artifact_id: artifact.artifact_id.to_owned(),
        path: dest,
        skipped: false,
        verified,
        bytes,
    })
}

fn emit_progress(
    cb: &mut impl FnMut(&PullProgress),
    artifact: &ModelArtifact,
    downloaded_bytes: u64,
    total_bytes: Option<u64>,
    status: PullStatus,
) {
    cb(&PullProgress {
        artifact_id: artifact.artifact_id.to_owned(),
        filename: artifact.local_rel_path.to_owned(),
        downloaded_bytes,
        total_bytes,
        status,
    });
}

fn bytes_to_lower_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(char::from(HEX[usize::from(b >> 4)]));
        out.push(char::from(HEX[usize::from(b & 0x0f)]));
    }
    out
}
