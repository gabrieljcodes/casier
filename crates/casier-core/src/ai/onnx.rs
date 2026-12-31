use std::borrow::Cow;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use casier_protocol::config::CasierConfig;
use image::DynamicImage;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::{Session, SessionInputValue};
use ort::value::Tensor;
use tokenizers::Tokenizer;
use tokio::sync::Semaphore;

use crate::ai::traits::{
    E5_DIMS, E5_MAX_TOKENS, E5_MODEL_ID, SIGLIP2_DIMS, SIGLIP2_MAX_TOKENS, SIGLIP2_MODEL_ID,
    SiglipCalibration, TextEmbedder, VisualEmbedder, e5_format_passage, e5_format_query,
    l2_normalize, masked_mean_pool,
};
use crate::error::{CoreError, CoreResult};
use crate::extract::thumb::prepare_siglip_image_tensor;

static ORT_INIT: OnceLock<Result<(), String>> = OnceLock::new();

/// Ensures ONNX Runtime is dynamically initialized exactly once on CPU.
///
/// Reads `ORT_DYLIB_PATH` when set; otherwise relies on `ort`'s default dynamic lookup.
/// Never links or requests CUDA execution providers.
fn ensure_ort_initialized() -> CoreResult<()> {
    let result = ORT_INIT.get_or_init(|| {
        if let Ok(dylib_path) = std::env::var("ORT_DYLIB_PATH")
            && !dylib_path.trim().is_empty()
        {
            match ort::init_from(dylib_path.trim()) {
                Ok(builder) => {
                    let _ = builder.with_name("casier").commit();
                    Ok(())
                }
                Err(err) => Err(format!(
                    "failed to load ORT_DYLIB_PATH `{dylib_path}`: {err}"
                )),
            }
        } else {
            let _ = ort::init().with_name("casier").commit();
            Ok(())
        }
    });

    match result {
        Ok(()) => Ok(()),
        Err(msg) => Err(CoreError::Validation(msg.clone())),
    }
}

/// Advises the OS allocator (`glibc` on Linux) to release free heap and mmap'd arena pages back to the kernel.
pub fn trim_process_heap() {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: `libc::malloc_trim(0)` is thread-safe in glibc and releases unused top-of-heap
        // and free arena chunks back to the OS without invalidating live allocations.
        unsafe {
            let _ = libc::malloc_trim(0);
        }
    }
}

pub(crate) fn build_cpu_session(model_path: &Path, intra_op_threads: usize) -> CoreResult<Session> {
    ensure_ort_initialized()?;
    let threads = intra_op_threads.max(1);
    Session::builder()
        .map_err(|err| CoreError::Validation(format!("ort Session::builder failed: {err}")))?
        .with_execution_providers([ort::ep::CPU::default().with_arena_allocator(false).build()])
        .map_err(|err| {
            CoreError::Validation(format!("ort CPU execution provider failed: {err}"))
        })?
        .with_memory_pattern(false)
        .map_err(|err| {
            CoreError::Validation(format!("ort disable memory_pattern failed: {err}"))
        })?
        .with_prepacking(false)
        .map_err(|err| CoreError::Validation(format!("ort disable prepacking failed: {err}")))?
        .with_device_allocated_initializers()
        .map_err(|err| {
            CoreError::Validation(format!("ort device_allocated_initializers failed: {err}"))
        })?
        .with_parallel_execution(false)
        .map_err(|err| CoreError::Validation(format!("ort sequential execution failed: {err}")))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|err| CoreError::Validation(format!("ort optimization level failed: {err}")))?
        .with_intra_threads(threads)
        .map_err(|err| CoreError::Validation(format!("ort intra_op_threads failed: {err}")))?
        .with_inter_threads(1)
        .map_err(|err| CoreError::Validation(format!("ort inter_op_threads failed: {err}")))?
        .with_intra_op_spinning(false)
        .map_err(|err| CoreError::Validation(format!("ort intra_op_spinning failed: {err}")))?
        .with_inter_op_spinning(false)
        .map_err(|err| CoreError::Validation(format!("ort inter_op_spinning failed: {err}")))?
        .commit_from_file(model_path)
        .map_err(|err| {
            CoreError::Validation(format!(
                "failed to load ONNX model `{}`: {err}",
                model_path.display()
            ))
        })
}

fn load_tokenizer(path: &Path) -> CoreResult<Tokenizer> {
    Tokenizer::from_file(path).map_err(|err| {
        CoreError::Validation(format!(
            "failed to load tokenizer `{}`: {err}",
            path.display()
        ))
    })
}

struct SiglipTextBundle {
    session: Session,
    tokenizer: Tokenizer,
    pad_token_id: u32,
    eos_token_id: u32,
    last_used: Instant,
}

/// CPU-only `SigLIP 2 Base Patch16 256` ONNX Runtime embedder (`vision_model` + `text_model`).
///
/// Vision (`~91 MiB`) and text (`~271 MiB` + `tokenizer.json`) sub-sessions are loaded
/// lazily and independently so background image indexing never loads the text encoder.
///
/// Enforces exact preprocessing:
/// - Text: `trim().to_lowercase()`, fixed padded length of `64` tokens.
/// - Image: `prepare_siglip_image_tensor` (`256x256`, `mean=0.5 / std=0.5`, CHW).
/// - Output: L2-normalized embedding + optional `calibration.json` override.
pub struct Siglip2OrtEmbedder {
    model_id: String,
    dims: usize,
    calibration: SiglipCalibration,
    vision_path: PathBuf,
    text_path: PathBuf,
    tokenizer_path: PathBuf,
    intra_op_threads: usize,
    vision_session: Mutex<Option<(Session, Instant)>>,
    text_session: Mutex<Option<SiglipTextBundle>>,
}

impl std::fmt::Debug for Siglip2OrtEmbedder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Siglip2OrtEmbedder")
            .field("model_id", &self.model_id)
            .field("dims", &self.dims)
            .field("calibration", &self.calibration)
            .field("vision_loaded", &self.is_vision_subsession_loaded())
            .field("text_loaded", &self.is_text_subsession_loaded())
            .finish_non_exhaustive()
    }
}

impl Siglip2OrtEmbedder {
    /// Validates split `SigLIP` 2 ONNX artifact paths in `model_dir` and defers
    /// loading the vision/text sessions until each modality is actually used.
    pub fn load_from_dir(
        model_dir: &Path,
        model_id: impl Into<String>,
        intra_op_threads: usize,
    ) -> CoreResult<Self> {
        let vision_path = find_first_existing(
            model_dir,
            &[
                "vision_model_quantized.onnx",
                "vision_model_int8.onnx",
                "vision_model_fp16.onnx",
                "vision_model.onnx",
                "onnx/vision_model_quantized.onnx",
                "onnx/vision_model.onnx",
            ],
        )
        .ok_or_else(|| {
            CoreError::NotFound(format!(
                "SigLIP 2 vision ONNX model not found in `{}`",
                model_dir.display()
            ))
        })?;

        let text_path = find_first_existing(
            model_dir,
            &[
                "text_model_quantized.onnx",
                "text_model_int8.onnx",
                "text_model_fp16.onnx",
                "text_model.onnx",
                "onnx/text_model_quantized.onnx",
                "onnx/text_model.onnx",
            ],
        )
        .ok_or_else(|| {
            CoreError::NotFound(format!(
                "SigLIP 2 text ONNX model not found in `{}`",
                model_dir.display()
            ))
        })?;

        let tokenizer_path =
            find_first_existing(model_dir, &["tokenizer.json"]).ok_or_else(|| {
                CoreError::NotFound(format!(
                    "SigLIP 2 tokenizer.json not found in `{}`",
                    model_dir.display()
                ))
            })?;

        let calibration = SiglipCalibration::load_from_dir(model_dir);

        Ok(Self {
            model_id: model_id.into(),
            dims: SIGLIP2_DIMS,
            calibration,
            vision_path,
            text_path,
            tokenizer_path,
            intra_op_threads: intra_op_threads.max(1),
            vision_session: Mutex::new(None),
            text_session: Mutex::new(None),
        })
    }

    /// Returns `true` when the vision ONNX sub-session is currently loaded in RAM.
    #[must_use]
    pub fn is_vision_subsession_loaded(&self) -> bool {
        self.vision_session.lock().is_ok_and(|g| g.is_some())
    }

    /// Returns `true` when the text ONNX sub-session and tokenizer are currently loaded in RAM.
    #[must_use]
    pub fn is_text_subsession_loaded(&self) -> bool {
        self.text_session.lock().is_ok_and(|g| g.is_some())
    }

    fn tokenize_fixed_64(
        tokenizer: &Tokenizer,
        pad_token_id: u32,
        eos_token_id: u32,
        text: &str,
    ) -> CoreResult<(Vec<i64>, Vec<i64>)> {
        let lower = text.trim().to_lowercase();
        let encoding = tokenizer
            .encode(lower, true)
            .map_err(|err| CoreError::Validation(format!("SigLIP 2 tokenization failed: {err}")))?;

        let mut ids = vec![i64::from(pad_token_id); SIGLIP2_MAX_TOKENS];
        let mut mask = vec![0_i64; SIGLIP2_MAX_TOKENS];

        let raw_ids = encoding.get_ids();
        let raw_mask = encoding.get_attention_mask();
        let copy_len = raw_ids.len().min(SIGLIP2_MAX_TOKENS);
        for i in 0..copy_len {
            ids[i] = i64::from(raw_ids[i]);
            mask[i] = i64::from(*raw_mask.get(i).unwrap_or(&1));
        }

        // Preserve trailing EOS when truncating longer prompts.
        if raw_ids.len() > SIGLIP2_MAX_TOKENS {
            ids[SIGLIP2_MAX_TOKENS - 1] = i64::from(eos_token_id);
            mask[SIGLIP2_MAX_TOKENS - 1] = 1;
        }

        Ok((ids, mask))
    }
}

impl VisualEmbedder for Siglip2OrtEmbedder {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn dims(&self) -> usize {
        self.dims
    }

    fn calibration(&self) -> SiglipCalibration {
        self.calibration
    }

    fn embed_image(&self, img: &DynamicImage) -> CoreResult<Vec<f32>> {
        let pixels = prepare_siglip_image_tensor(img);
        let tensor = Tensor::from_array(([1_usize, 3, 256, 256], pixels)).map_err(|err| {
            CoreError::Validation(format!("SigLIP 2 pixel tensor build failed: {err}"))
        })?;

        let mut guard = self
            .vision_session
            .lock()
            .map_err(|_| CoreError::Conflict("SigLIP 2 vision session lock poisoned".to_owned()))?;
        if guard.is_none() {
            let session = build_cpu_session(&self.vision_path, self.intra_op_threads)?;
            *guard = Some((session, Instant::now()));
        }
        let (session, last_used) = guard.as_mut().expect("vision session just initialized");
        *last_used = Instant::now();

        let input_name = find_session_input(session, &["pixel_values", "image"])
            .unwrap_or_else(|| session_first_input(session));
        let outputs = session
            .run(vec![(
                Cow::Owned(input_name),
                SessionInputValue::from(tensor),
            )])
            .map_err(|err| CoreError::Validation(format!("SigLIP 2 vision run failed: {err}")))?;

        let mut vec = extract_embedding_output(
            &outputs,
            &["image_embeds", "pooler_output", "last_hidden_state"],
            None,
        )?;
        l2_normalize(&mut vec);
        Ok(vec)
    }

    fn embed_text_visual(&self, text: &str) -> CoreResult<Vec<f32>> {
        let mut guard = self
            .text_session
            .lock()
            .map_err(|_| CoreError::Conflict("SigLIP 2 text session lock poisoned".to_owned()))?;
        if guard.is_none() {
            let tokenizer = load_tokenizer(&self.tokenizer_path)?;
            let pad_token_id = tokenizer
                .get_padding()
                .map(|p| p.pad_id)
                .or_else(|| tokenizer.token_to_id("<pad>"))
                .or_else(|| tokenizer.token_to_id("[PAD]"))
                .unwrap_or(0);
            let eos_token_id = tokenizer
                .token_to_id("</s>")
                .or_else(|| tokenizer.token_to_id("<eos>"))
                .unwrap_or(1);
            let session = build_cpu_session(&self.text_path, self.intra_op_threads)?;
            *guard = Some(SiglipTextBundle {
                session,
                tokenizer,
                pad_token_id,
                eos_token_id,
                last_used: Instant::now(),
            });
        }
        let bundle = guard.as_mut().expect("text bundle just initialized");
        bundle.last_used = Instant::now();

        let (ids, mask) =
            Self::tokenize_fixed_64(&bundle.tokenizer, bundle.pad_token_id, bundle.eos_token_id, text)?;
        let session = &mut bundle.session;

        let input_names: Vec<String> = session
            .inputs()
            .iter()
            .map(|o| o.name().to_owned())
            .collect();

        let mut run_inputs: Vec<(Cow<'_, str>, SessionInputValue<'_>)> = Vec::new();
        let ids_name = input_names
            .iter()
            .find(|n| n.as_str() == "input_ids")
            .or_else(|| input_names.first())
            .cloned()
            .unwrap_or_else(|| "input_ids".to_owned());
        let ids_tensor =
            Tensor::from_array(([1_usize, SIGLIP2_MAX_TOKENS], ids)).map_err(|err| {
                CoreError::Validation(format!("SigLIP 2 input_ids tensor build failed: {err}"))
            })?;
        run_inputs.push((Cow::Owned(ids_name), SessionInputValue::from(ids_tensor)));

        if input_names.iter().any(|n| n == "attention_mask") {
            let mask_tensor = Tensor::from_array(([1_usize, SIGLIP2_MAX_TOKENS], mask.clone()))
                .map_err(|err| {
                    CoreError::Validation(format!(
                        "SigLIP 2 attention_mask tensor build failed: {err}"
                    ))
                })?;
            run_inputs.push((
                Cow::Borrowed("attention_mask"),
                SessionInputValue::from(mask_tensor),
            ));
        }

        let outputs = session
            .run(run_inputs)
            .map_err(|err| CoreError::Validation(format!("SigLIP 2 text run failed: {err}")))?;

        let mut vec = extract_embedding_output(
            &outputs,
            &["text_embeds", "pooler_output", "last_hidden_state"],
            Some(&mask),
        )?;
        l2_normalize(&mut vec);
        Ok(vec)
    }

    fn unload_idle_subsessions(&self, now: Instant, idle_unload: Duration) -> bool {
        let mut unloaded = false;
        if let Ok(mut guard) = self.vision_session.lock()
            && let Some((_, last_used)) = guard.as_ref()
            && now.saturating_duration_since(*last_used) >= idle_unload
        {
            *guard = None;
            unloaded = true;
            tracing::info!(model = %self.model_id, "unloaded idle SigLIP 2 vision ONNX sub-session");
        }
        if let Ok(mut guard) = self.text_session.lock()
            && let Some(bundle) = guard.as_ref()
            && now.saturating_duration_since(bundle.last_used) >= idle_unload
        {
            *guard = None;
            unloaded = true;
            tracing::info!(model = %self.model_id, "unloaded idle SigLIP 2 text ONNX sub-session");
        }
        unloaded
    }
}

/// CPU-only `multilingual-e5-small` ONNX Runtime text embedder (`384d`).
///
/// Always applies mandatory `"query: "` and `"passage: "` prefixes, truncates
/// to `512` tokens, applies masked mean pooling respecting `attention_mask`,
/// and L2-normalizes the output embedding.
pub struct E5OrtEmbedder {
    model_id: String,
    dims: usize,
    session: Mutex<Session>,
    tokenizer: Tokenizer,
}

impl std::fmt::Debug for E5OrtEmbedder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("E5OrtEmbedder")
            .field("model_id", &self.model_id)
            .field("dims", &self.dims)
            .finish_non_exhaustive()
    }
}

impl E5OrtEmbedder {
    /// Loads the `multilingual-e5-small` ONNX model and tokenizer from `model_dir`.
    pub fn load_from_dir(
        model_dir: &Path,
        model_id: impl Into<String>,
        intra_op_threads: usize,
    ) -> CoreResult<Self> {
        let model_path = find_first_existing(
            model_dir,
            &[
                "model_quantized.onnx",
                "model_int8.onnx",
                "model_O4.onnx",
                "model.onnx",
                "onnx/model_quantized.onnx",
                "onnx/model_int8.onnx",
                "onnx/model.onnx",
            ],
        )
        .ok_or_else(|| {
            CoreError::NotFound(format!(
                "E5 ONNX model not found in `{}`",
                model_dir.display()
            ))
        })?;

        let tokenizer_path =
            find_first_existing(model_dir, &["tokenizer.json", "onnx/tokenizer.json"]).ok_or_else(
                || {
                    CoreError::NotFound(format!(
                        "E5 tokenizer.json not found in `{}`",
                        model_dir.display()
                    ))
                },
            )?;

        let tokenizer = load_tokenizer(&tokenizer_path)?;
        let session = build_cpu_session(&model_path, intra_op_threads)?;

        Ok(Self {
            model_id: model_id.into(),
            dims: E5_DIMS,
            session: Mutex::new(session),
            tokenizer,
        })
    }

    fn embed_prefixed(&self, formatted: &str) -> CoreResult<Vec<f32>> {
        let encoding = self
            .tokenizer
            .encode(formatted, true)
            .map_err(|err| CoreError::Validation(format!("E5 tokenization failed: {err}")))?;

        let seq_len = encoding.get_ids().len().min(E5_MAX_TOKENS);
        if seq_len == 0 {
            return Ok(vec![0.0_f32; self.dims]);
        }

        let ids: Vec<i64> = encoding.get_ids()[..seq_len]
            .iter()
            .map(|&v| i64::from(v))
            .collect();
        let mask: Vec<i64> = encoding.get_attention_mask()[..seq_len]
            .iter()
            .map(|&v| i64::from(v))
            .collect();
        let type_ids: Vec<i64> = if encoding.get_type_ids().len() >= seq_len {
            encoding.get_type_ids()[..seq_len]
                .iter()
                .map(|&v| i64::from(v))
                .collect()
        } else {
            vec![0_i64; seq_len]
        };

        let mut session = self
            .session
            .lock()
            .map_err(|_| CoreError::Conflict("E5 session lock poisoned".to_owned()))?;
        let input_names: Vec<String> = session
            .inputs()
            .iter()
            .map(|o| o.name().to_owned())
            .collect();

        let ids_tensor = Tensor::from_array(([1_usize, seq_len], ids)).map_err(|err| {
            CoreError::Validation(format!("E5 input_ids tensor build failed: {err}"))
        })?;
        let mask_tensor =
            Tensor::from_array(([1_usize, seq_len], mask.clone())).map_err(|err| {
                CoreError::Validation(format!("E5 attention_mask tensor build failed: {err}"))
            })?;

        let mut run_inputs: Vec<(Cow<'_, str>, SessionInputValue<'_>)> = vec![
            (
                Cow::Borrowed("input_ids"),
                SessionInputValue::from(ids_tensor),
            ),
            (
                Cow::Borrowed("attention_mask"),
                SessionInputValue::from(mask_tensor),
            ),
        ];

        if input_names.iter().any(|n| n == "token_type_ids") {
            let type_tensor =
                Tensor::from_array(([1_usize, seq_len], type_ids)).map_err(|err| {
                    CoreError::Validation(format!("E5 token_type_ids tensor build failed: {err}"))
                })?;
            run_inputs.push((
                Cow::Borrowed("token_type_ids"),
                SessionInputValue::from(type_tensor),
            ));
        }

        let outputs = session
            .run(run_inputs)
            .map_err(|err| CoreError::Validation(format!("E5 inference run failed: {err}")))?;

        let mut vec = extract_embedding_output(
            &outputs,
            &[
                "last_hidden_state",
                "sentence_embedding",
                "token_embeddings",
            ],
            Some(&mask),
        )?;
        l2_normalize(&mut vec);
        Ok(vec)
    }
}

impl TextEmbedder for E5OrtEmbedder {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn dims(&self) -> usize {
        self.dims
    }

    fn embed_query(&self, query: &str) -> CoreResult<Vec<f32>> {
        let formatted = e5_format_query(query);
        self.embed_prefixed(&formatted)
    }

    fn embed_passage(&self, passage: &str) -> CoreResult<Vec<f32>> {
        let formatted = e5_format_passage(passage);
        self.embed_prefixed(&formatted)
    }
}

type VisualLoader = Arc<dyn Fn() -> CoreResult<Arc<dyn VisualEmbedder>> + Send + Sync>;
type TextLoader = Arc<dyn Fn() -> CoreResult<Arc<dyn TextEmbedder>> + Send + Sync>;

struct LoadedSlot<T: ?Sized> {
    embedder: Arc<T>,
    last_used: Instant,
}

/// Lazy-loading, idle-unloading CPU AI session manager guarding ONNX Runtime
/// concurrency with a Tokio [`Semaphore`].
///
/// Supports both real ONNX sessions from `models_dir` and injected offline mock
/// embedders for deterministic unit/integration tests.
pub struct LazyCpuAiManager {
    models_dir: PathBuf,
    visual_model_id: String,
    text_model_id: String,
    intra_op_threads: usize,
    visual_loader: Option<VisualLoader>,
    text_loader: Option<TextLoader>,
    visual_slot: Mutex<Option<LoadedSlot<dyn VisualEmbedder>>>,
    text_slot: Mutex<Option<LoadedSlot<dyn TextEmbedder>>>,
    inference_semaphore: Arc<Semaphore>,
}

impl std::fmt::Debug for LazyCpuAiManager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LazyCpuAiManager")
            .field("models_dir", &self.models_dir)
            .field("visual_model_id", &self.visual_model_id)
            .field("text_model_id", &self.text_model_id)
            .field("intra_op_threads", &self.intra_op_threads)
            .field("visual_loaded", &self.is_visual_loaded())
            .field("text_loaded", &self.is_text_loaded())
            .finish_non_exhaustive()
    }
}

impl LazyCpuAiManager {
    /// Creates a lazy CPU manager backed by ONNX model folders under `config.paths.models_dir`.
    #[must_use]
    pub fn from_config(config: &CasierConfig) -> Self {
        let models_dir = casier_protocol::config::expand_path(&config.paths.models_dir)
            .unwrap_or_else(|_| config.paths.models_dir.clone());
        Self::with_models_dir(
            models_dir,
            config.ai_cpu.visual_model.clone(),
            config.ai_cpu.text_model.clone(),
            config.ai_cpu.intra_op_threads,
            config.ai_cpu.max_concurrent_jobs,
        )
    }

    /// Creates a lazy CPU manager pointing at an explicit `models_dir`.
    #[must_use]
    pub fn with_models_dir(
        models_dir: PathBuf,
        visual_model_id: impl Into<String>,
        text_model_id: impl Into<String>,
        intra_op_threads: usize,
        max_concurrent_jobs: usize,
    ) -> Self {
        Self {
            models_dir,
            visual_model_id: visual_model_id.into(),
            text_model_id: text_model_id.into(),
            intra_op_threads: intra_op_threads.max(1),
            visual_loader: None,
            text_loader: None,
            visual_slot: Mutex::new(None),
            text_slot: Mutex::new(None),
            inference_semaphore: Arc::new(Semaphore::new(max_concurrent_jobs.max(1))),
        }
    }

    /// Creates a manager pre-wired with optional injected/mock embedders.
    ///
    /// Injected embedders can still be dropped by [`Self::unload_if_idle`] and
    /// reloaded on next access so tests can verify lifecycle behavior offline.
    #[must_use]
    pub fn with_mocks(
        visual: Option<Arc<dyn VisualEmbedder>>,
        text: Option<Arc<dyn TextEmbedder>>,
    ) -> Self {
        let visual_loader: Option<VisualLoader> = visual.clone().map(|v| {
            let loader: VisualLoader = Arc::new(move || Ok(Arc::clone(&v)));
            loader
        });
        let text_loader: Option<TextLoader> = text.clone().map(|t| {
            let loader: TextLoader = Arc::new(move || Ok(Arc::clone(&t)));
            loader
        });

        let now = Instant::now();
        Self {
            models_dir: PathBuf::new(),
            visual_model_id: visual
                .as_ref()
                .map_or_else(|| SIGLIP2_MODEL_ID.to_owned(), |v| v.model_id().to_owned()),
            text_model_id: text
                .as_ref()
                .map_or_else(|| E5_MODEL_ID.to_owned(), |t| t.model_id().to_owned()),
            intra_op_threads: 1,
            visual_loader,
            text_loader,
            visual_slot: Mutex::new(visual.map(|embedder| LoadedSlot {
                embedder,
                last_used: now,
            })),
            text_slot: Mutex::new(text.map(|embedder| LoadedSlot {
                embedder,
                last_used: now,
            })),
            inference_semaphore: Arc::new(Semaphore::new(2)),
        }
    }

    /// Shared semaphore limiting concurrent CPU ONNX inference calls.
    #[must_use]
    pub fn inference_semaphore(&self) -> Arc<Semaphore> {
        Arc::clone(&self.inference_semaphore)
    }

    /// Returns `true` when a visual embedder session is currently loaded in memory.
    #[must_use]
    pub fn is_visual_loaded(&self) -> bool {
        self.visual_slot.lock().is_ok_and(|guard| guard.is_some())
    }

    /// Returns `true` when a text embedder session is currently loaded in memory.
    #[must_use]
    pub fn is_text_loaded(&self) -> bool {
        self.text_slot.lock().is_ok_and(|guard| guard.is_some())
    }

    /// Returns `true` when a visual embedder is injected or present on disk.
    #[must_use]
    pub fn visual_available(&self) -> bool {
        if self.visual_loader.is_some() || self.is_visual_loaded() {
            return true;
        }
        let dir = self.models_dir.join(&self.visual_model_id);
        find_first_existing(
            &dir,
            &[
                "vision_model_quantized.onnx",
                "vision_model_int8.onnx",
                "vision_model_fp16.onnx",
                "vision_model.onnx",
                "onnx/vision_model_quantized.onnx",
                "onnx/vision_model.onnx",
            ],
        )
        .is_some()
            && find_first_existing(
                &dir,
                &[
                    "text_model_quantized.onnx",
                    "text_model_int8.onnx",
                    "text_model_fp16.onnx",
                    "text_model.onnx",
                    "onnx/text_model_quantized.onnx",
                    "onnx/text_model.onnx",
                ],
            )
            .is_some()
            && find_first_existing(&dir, &["tokenizer.json"]).is_some()
    }

    /// Returns `true` when a text embedder is injected or present on disk.
    #[must_use]
    pub fn text_available(&self) -> bool {
        if self.text_loader.is_some() || self.is_text_loaded() {
            return true;
        }
        let dir = self.models_dir.join(&self.text_model_id);
        find_first_existing(
            &dir,
            &[
                "model_quantized.onnx",
                "model_int8.onnx",
                "model_O4.onnx",
                "model.onnx",
                "onnx/model_quantized.onnx",
                "onnx/model_int8.onnx",
                "onnx/model.onnx",
            ],
        )
        .is_some()
            && find_first_existing(&dir, &["tokenizer.json", "onnx/tokenizer.json"]).is_some()
    }

    /// Lazily loads (if needed) and returns the visual embedder, refreshing `last_used`.
    pub fn visual_embedder(&self) -> CoreResult<Arc<dyn VisualEmbedder>> {
        self.visual_embedder_at(Instant::now())
    }

    /// Lazily loads (if needed) and returns the visual embedder using an explicit timestamp.
    pub fn visual_embedder_at(&self, now: Instant) -> CoreResult<Arc<dyn VisualEmbedder>> {
        let mut guard = self
            .visual_slot
            .lock()
            .map_err(|_| CoreError::Conflict("visual embedder slot lock poisoned".to_owned()))?;
        if let Some(slot) = guard.as_mut() {
            slot.last_used = now;
            return Ok(Arc::clone(&slot.embedder));
        }

        let embedder: Arc<dyn VisualEmbedder> = if let Some(loader) = &self.visual_loader {
            loader()?
        } else {
            let dir = self.models_dir.join(&self.visual_model_id);
            Arc::new(Siglip2OrtEmbedder::load_from_dir(
                &dir,
                self.visual_model_id.clone(),
                self.intra_op_threads,
            )?)
        };

        *guard = Some(LoadedSlot {
            embedder: Arc::clone(&embedder),
            last_used: now,
        });
        Ok(embedder)
    }

    /// Lazily loads (if needed) and returns the text embedder, refreshing `last_used`.
    pub fn text_embedder(&self) -> CoreResult<Arc<dyn TextEmbedder>> {
        self.text_embedder_at(Instant::now())
    }

    /// Lazily loads (if needed) and returns the text embedder using an explicit timestamp.
    pub fn text_embedder_at(&self, now: Instant) -> CoreResult<Arc<dyn TextEmbedder>> {
        let mut guard = self
            .text_slot
            .lock()
            .map_err(|_| CoreError::Conflict("text embedder slot lock poisoned".to_owned()))?;
        if let Some(slot) = guard.as_mut() {
            slot.last_used = now;
            return Ok(Arc::clone(&slot.embedder));
        }

        let embedder: Arc<dyn TextEmbedder> = if let Some(loader) = &self.text_loader {
            loader()?
        } else {
            let dir = self.models_dir.join(&self.text_model_id);
            Arc::new(E5OrtEmbedder::load_from_dir(
                &dir,
                self.text_model_id.clone(),
                self.intra_op_threads,
            )?)
        };

        *guard = Some(LoadedSlot {
            embedder: Arc::clone(&embedder),
            last_used: now,
        });
        Ok(embedder)
    }

    /// Best-effort accessor returning `None` if the visual model is absent or fails to load.
    #[must_use]
    pub fn try_visual_embedder(&self) -> Option<Arc<dyn VisualEmbedder>> {
        match self.visual_embedder() {
            Ok(e) => Some(e),
            Err(err) => {
                tracing::debug!(error = %err, "visual embedder unavailable; degrading channel");
                None
            }
        }
    }

    /// Best-effort accessor returning `None` if the text model is absent or fails to load.
    #[must_use]
    pub fn try_text_embedder(&self) -> Option<Arc<dyn TextEmbedder>> {
        match self.text_embedder() {
            Ok(e) => Some(e),
            Err(err) => {
                tracing::debug!(error = %err, "text embedder unavailable; degrading channel");
                None
            }
        }
    }

    /// Drops idle visual and/or text sessions whose `last_used` elapsed `>= idle_unload`.
    ///
    /// Returns `(visual_unloaded, text_unloaded)`.
    #[must_use]
    pub fn unload_if_idle(&self, now: Instant, idle_unload: Duration) -> (bool, bool) {
        let mut visual_unloaded = false;
        let mut text_unloaded = false;
        let mut sub_unloaded = false;

        if let Ok(mut guard) = self.visual_slot.lock()
            && let Some(slot) = guard.as_ref()
        {
            if now.saturating_duration_since(slot.last_used) >= idle_unload {
                *guard = None;
                visual_unloaded = true;
                tracing::info!(model = %self.visual_model_id, "unloaded idle visual ONNX session");
            } else {
                sub_unloaded = slot.embedder.unload_idle_subsessions(now, idle_unload);
            }
        }

        if let Ok(mut guard) = self.text_slot.lock()
            && let Some(slot) = guard.as_ref()
            && now.saturating_duration_since(slot.last_used) >= idle_unload
        {
            *guard = None;
            text_unloaded = true;
            tracing::info!(model = %self.text_model_id, "unloaded idle text ONNX session");
        }

        if visual_unloaded || text_unloaded || sub_unloaded {
            trim_process_heap();
        }

        (visual_unloaded, text_unloaded)
    }
}

fn find_first_existing(base: &Path, candidates: &[&str]) -> Option<PathBuf> {
    candidates
        .iter()
        .map(|rel| base.join(rel))
        .find(|p| p.is_file())
}

fn find_session_input(session: &Session, preferred: &[&str]) -> Option<String> {
    for target in preferred {
        if let Some(found) = session.inputs().iter().find(|o| o.name() == *target) {
            return Some(found.name().to_owned());
        }
    }
    None
}

fn session_first_input(session: &Session) -> String {
    session
        .inputs()
        .first()
        .map_or_else(|| "pixel_values".to_owned(), |o| o.name().to_owned())
}

fn extract_embedding_output(
    outputs: &ort::session::SessionOutputs<'_>,
    preferred_names: &[&str],
    attention_mask: Option<&[i64]>,
) -> CoreResult<Vec<f32>> {
    let value = preferred_names
        .iter()
        .find_map(|name| outputs.get(name))
        .or_else(|| (outputs.len() != 0).then(|| &outputs[0]))
        .ok_or_else(|| CoreError::Validation("ONNX session produced no outputs".to_owned()))?;

    let (shape, data) = value
        .try_extract_tensor::<f32>()
        .map_err(|err| CoreError::Validation(format!("ONNX output extraction failed: {err}")))?;

    match shape.len() {
        1 => Ok(data.to_vec()),
        2 => {
            let hidden = usize::try_from(shape[1])
                .map_err(|_| CoreError::Validation(format!("invalid 2D output shape {shape:?}")))?;
            if data.len() < hidden {
                return Err(CoreError::Validation(format!(
                    "2D ONNX output buffer too short: {} < {hidden}",
                    data.len()
                )));
            }
            Ok(data[..hidden].to_vec())
        }
        3 => {
            let seq_len = usize::try_from(shape[1])
                .map_err(|_| CoreError::Validation(format!("invalid 3D seq_len {shape:?}")))?;
            let hidden = usize::try_from(shape[2])
                .map_err(|_| CoreError::Validation(format!("invalid 3D hidden {shape:?}")))?;
            let mask_owned;
            let mask = match attention_mask {
                Some(m) if m.len() >= seq_len => m,
                _ => {
                    mask_owned = vec![1_i64; seq_len];
                    &mask_owned
                }
            };
            Ok(masked_mean_pool(data, seq_len, hidden, mask))
        }
        other => Err(CoreError::Validation(format!(
            "unsupported ONNX embedding output rank {other}: {shape:?}"
        ))),
    }
}
