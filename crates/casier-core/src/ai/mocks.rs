use image::{DynamicImage, GenericImageView};

use crate::ai::traits::{
    E5_DIMS, SIGLIP2_DIMS, SiglipCalibration, TextEmbedder, VisualEmbedder, e5_format_passage,
    e5_format_query, l2_normalize,
};
use crate::error::CoreResult;

const CONCEPT_SLOTS: usize = 16;

const CONCEPT_CAT: usize = 0;
const CONCEPT_DOG: usize = 1;
const CONCEPT_DOCUMENT: usize = 2;
const CONCEPT_CODE: usize = 3;
const CONCEPT_PORTRAIT: usize = 4;
const CONCEPT_LANDSCAPE: usize = 5;
const CONCEPT_DESIGN: usize = 6;
const CONCEPT_URBAN: usize = 7;
const CONCEPT_RED: usize = 8;
const CONCEPT_BLUE: usize = 9;
const CONCEPT_GREEN: usize = 10;
const CONCEPT_AMBER: usize = 11;
const CONCEPT_DARK: usize = 12;
const CONCEPT_LIGHT: usize = 13;
const CONCEPT_VIDEO: usize = 14;
const CONCEPT_AUDIO: usize = 15;

/// Deterministic offline mock implementation of [`VisualEmbedder`] (`768d`).
///
/// Maps PT-BR and EN keywords plus basic image color/luminance statistics into
/// shared concept axes with hashed residuals so tests remain reproducible with
/// zero model downloads or GPU dependencies.
#[derive(Debug, Clone)]
pub struct MockVisualEmbedder {
    model_id: String,
    calibration: SiglipCalibration,
}

impl Default for MockVisualEmbedder {
    fn default() -> Self {
        Self::new()
    }
}

impl MockVisualEmbedder {
    /// Creates a new `768d` mock visual embedder using default `SigLIP` 2 calibration.
    #[must_use]
    pub fn new() -> Self {
        Self {
            model_id: "mock-siglip2-base-patch16-256".to_owned(),
            calibration: SiglipCalibration::default(),
        }
    }

    /// Overrides the sigmoid calibration returned by this mock.
    #[must_use]
    pub const fn with_calibration(mut self, calibration: SiglipCalibration) -> Self {
        self.calibration = calibration;
        self
    }
}

impl VisualEmbedder for MockVisualEmbedder {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn dims(&self) -> usize {
        SIGLIP2_DIMS
    }

    fn calibration(&self) -> SiglipCalibration {
        self.calibration
    }

    fn embed_image(&self, img: &DynamicImage) -> CoreResult<Vec<f32>> {
        let mut vec = vec![0.0_f32; SIGLIP2_DIMS];
        let (width, height) = img.dimensions();
        if width == 0 || height == 0 {
            return Ok(vec);
        }

        let sample = img.thumbnail(32, 32).to_rgb8();
        let mut sum_r = 0.0_f64;
        let mut sum_g = 0.0_f64;
        let mut sum_b = 0.0_f64;
        let mut count = 0_u64;

        for (x, y, px) in sample.enumerate_pixels() {
            let red = f64::from(px[0]) / 255.0;
            let green = f64::from(px[1]) / 255.0;
            let blue = f64::from(px[2]) / 255.0;
            sum_r += red;
            sum_g += green;
            sum_b += blue;
            count += 1;

            // Small deterministic spatial color fingerprint so distinct images separate cleanly.
            let cell = u64::from((x / 8) * 4 + (y / 8));
            let color_bin =
                (u64::from(px[0] >> 5) << 6) | (u64::from(px[1] >> 5) << 3) | u64::from(px[2] >> 5);
            let hash = mix_u64((cell << 16) ^ color_bin ^ 0x9E37_79B9);
            let bucket = hash_slot(hash, CONCEPT_SLOTS, SIGLIP2_DIMS - CONCEPT_SLOTS);
            vec[bucket] += 0.002;
        }

        #[allow(clippy::cast_precision_loss)]
        let inv = if count > 0 { 1.0 / count as f64 } else { 0.0 };
        let mean_r = sum_r * inv;
        let mean_g = sum_g * inv;
        let mean_b = sum_b * inv;
        let luma = mean_r * 0.299 + mean_g * 0.587 + mean_b * 0.114;

        // Emphasize dominant color / brightness axes aligned with text concepts.
        let max_c = mean_r.max(mean_g).max(mean_b);
        let min_c = mean_r.min(mean_g).min(mean_b);
        let sat = max_c - min_c;

        if sat > 0.12 {
            if mean_r > 0.6 && mean_g > 0.35 && mean_b < 0.35 {
                add_concept(&mut vec, CONCEPT_AMBER, 1.0);
            } else if mean_r > mean_g + 0.15 && mean_r > mean_b + 0.15 {
                add_concept(&mut vec, CONCEPT_RED, 1.0);
            } else if mean_b > mean_r + 0.15 && mean_b > mean_g + 0.12 {
                add_concept(&mut vec, CONCEPT_BLUE, 1.0);
            } else if mean_g > mean_r + 0.12 && mean_g > mean_b + 0.12 {
                add_concept(&mut vec, CONCEPT_GREEN, 1.0);
            }
        }

        if luma < 0.28 {
            add_concept(&mut vec, CONCEPT_DARK, 0.85);
        } else if luma > 0.78 {
            add_concept(&mut vec, CONCEPT_LIGHT, 0.85);
        }

        l2_normalize(&mut vec);
        Ok(vec)
    }

    fn embed_text_visual(&self, text: &str) -> CoreResult<Vec<f32>> {
        let mut vec = vec![0.0_f32; SIGLIP2_DIMS];
        let normalized = fold_ascii_lowercase(text);
        let tokens = tokenize(&normalized);

        let any_concept = tokens.iter().any(|tok| map_concept(tok).is_some());
        let hash_weight = if any_concept { 0.08 } else { 1.0 };
        for tok in &tokens {
            if let Some(concept) = map_concept(tok) {
                add_concept(&mut vec, concept, 1.0);
            }
            add_hashed_feature(&mut vec, CONCEPT_SLOTS, tok, hash_weight, 0x51A7_1F01);
        }

        l2_normalize(&mut vec);
        Ok(vec)
    }
}

/// Deterministic offline mock implementation of [`TextEmbedder`] (`384d`).
///
/// Formats inputs via [`e5_format_query`] / [`e5_format_passage`], projects
/// hashed word and character 3-gram features plus lightweight PT-BR/EN concept
/// axes into `384d`, and L2-normalizes the output.
#[derive(Debug, Clone)]
pub struct MockTextEmbedder {
    model_id: String,
}

impl Default for MockTextEmbedder {
    fn default() -> Self {
        Self::new()
    }
}

impl MockTextEmbedder {
    /// Creates a new `384d` mock multilingual E5 text embedder.
    #[must_use]
    pub fn new() -> Self {
        Self {
            model_id: "mock-multilingual-e5-small".to_owned(),
        }
    }

    fn embed_prefixed(formatted: &str) -> Vec<f32> {
        let body = formatted
            .strip_prefix("query: ")
            .or_else(|| formatted.strip_prefix("passage: "))
            .unwrap_or(formatted);

        let mut vec = vec![0.0_f32; E5_DIMS];
        let normalized = fold_ascii_lowercase(body);
        let tokens = tokenize(&normalized);

        for tok in &tokens {
            add_hashed_feature(&mut vec, CONCEPT_SLOTS, tok, 1.0, 0xE511_A201);

            if let Some(concept) = map_concept(tok) {
                add_concept(&mut vec, concept, 1.35);
            }

            let chars: Vec<char> = tok.chars().collect();
            if chars.len() >= 3 {
                for win in chars.windows(3) {
                    let gram: String = win.iter().collect();
                    add_hashed_feature(&mut vec, CONCEPT_SLOTS, &gram, 0.35, 0xC03A_7713);
                }
            }
        }

        l2_normalize(&mut vec);
        vec
    }
}

impl TextEmbedder for MockTextEmbedder {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn dims(&self) -> usize {
        E5_DIMS
    }

    fn embed_query(&self, query: &str) -> CoreResult<Vec<f32>> {
        let formatted = e5_format_query(query);
        Ok(Self::embed_prefixed(&formatted))
    }

    fn embed_passage(&self, passage: &str) -> CoreResult<Vec<f32>> {
        let formatted = e5_format_passage(passage);
        Ok(Self::embed_prefixed(&formatted))
    }
}

fn add_concept(vec: &mut [f32], concept: usize, weight: f32) {
    // Spread each concept across a dedicated pair of orthogonal slots for clean separation.
    let idx = concept % CONCEPT_SLOTS;
    if idx < vec.len() {
        vec[idx] += weight;
    }
}

fn map_concept(token: &str) -> Option<usize> {
    match token {
        "cat" | "cats" | "kitten" | "feline" | "gato" | "gatos" | "gatinho" | "felino" => {
            Some(CONCEPT_CAT)
        }
        "dog" | "dogs" | "puppy" | "canine" | "cachorro" | "cao" | "caes" | "filhote" => {
            Some(CONCEPT_DOG)
        }
        "invoice" | "receipt" | "bill" | "tax" | "taxes" | "pdf" | "document" | "doc"
        | "report" | "contract" | "nota" | "fiscal" | "boleto" | "recibo" | "fatura"
        | "imposto" | "documento" | "relatorio" | "contrato" | "energia" | "pagamento" => {
            Some(CONCEPT_DOCUMENT)
        }
        "code" | "coding" | "rust" | "python" | "script" | "terminal" | "error" | "bug"
        | "stacktrace" | "compiler" | "programming" | "codigo" | "programacao" | "erro"
        | "compilador" | "snippet" | "repo" | "git" | "api" => Some(CONCEPT_CODE),
        "portrait" | "woman" | "man" | "person" | "face" | "hair" | "avatar" | "character"
        | "anime" | "mulher" | "homem" | "pessoa" | "rosto" | "cabelo" | "personagem"
        | "retrato" => Some(CONCEPT_PORTRAIT),
        "landscape" | "mountain" | "mountains" | "nature" | "sunset" | "beach" | "forest"
        | "tree" | "sky" | "paisagem" | "montanha" | "natureza" | "praia" | "floresta"
        | "arvore" | "ceu" | "sol" => Some(CONCEPT_LANDSCAPE),
        "ui" | "ux" | "design" | "wireframe" | "mockup" | "layout" | "dashboard" | "figma"
        | "interface" | "diagram" | "chart" | "grafico" | "diagrama" | "swiss" => {
            Some(CONCEPT_DESIGN)
        }
        "car" | "vehicle" | "street" | "city" | "road" | "building" | "architecture" | "carro"
        | "veiculo" | "rua" | "cidade" | "estrada" | "predio" | "arquitetura" => {
            Some(CONCEPT_URBAN)
        }
        "red" | "crimson" | "scarlet" | "vermelho" | "vermelha" | "rubi" => Some(CONCEPT_RED),
        "blue" | "cyan" | "navy" | "azul" | "ciano" => Some(CONCEPT_BLUE),
        "green" | "emerald" | "verde" | "esmeralda" => Some(CONCEPT_GREEN),
        "amber" | "yellow" | "gold" | "brass" | "amarelo" | "amarela" | "dourado" | "ambar" => {
            Some(CONCEPT_AMBER)
        }
        "dark" | "black" | "night" | "shadow" | "escuro" | "escura" | "preto" | "preta"
        | "noite" => Some(CONCEPT_DARK),
        "light" | "white" | "bright" | "claro" | "clara" | "branco" | "branca" => {
            Some(CONCEPT_LIGHT)
        }
        "video" | "clip" | "movie" | "film" | "animation" | "frame" | "clipe" | "filme"
        | "animacao" => Some(CONCEPT_VIDEO),
        "audio" | "music" | "song" | "podcast" | "sound" | "musica" | "som" | "voz" => {
            Some(CONCEPT_AUDIO)
        }
        _ => None,
    }
}

fn add_hashed_feature(vec: &mut [f32], start_slot: usize, feature: &str, weight: f32, seed: u64) {
    let available = vec.len().saturating_sub(start_slot);
    if available == 0 {
        return;
    }
    let h1 = fnv1a_64(feature.as_bytes(), seed);
    let h2 = fnv1a_64(feature.as_bytes(), seed ^ 0xA5A5_5A5A_1234_5678);
    let idx = hash_slot(h1, start_slot, available);
    let sign = if (h2 & 1) == 0 { 1.0_f32 } else { -1.0_f32 };
    vec[idx] += sign * weight;
}

fn hash_slot(hash: u64, start_slot: usize, available: usize) -> usize {
    let offset = usize::try_from(hash % (available as u64)).unwrap_or(0);
    start_slot + offset
}

fn tokenize(normalized: &str) -> Vec<&str> {
    normalized
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|s| !s.is_empty())
        .collect()
}

fn fold_ascii_lowercase(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        for lower in ch.to_lowercase() {
            let mapped = match lower {
                'á' | 'à' | 'â' | 'ã' | 'ä' | 'å' => 'a',
                'é' | 'è' | 'ê' | 'ë' => 'e',
                'í' | 'ì' | 'î' | 'ï' => 'i',
                'ó' | 'ò' | 'ô' | 'õ' | 'ö' => 'o',
                'ú' | 'ù' | 'û' | 'ü' => 'u',
                'ç' => 'c',
                'ñ' => 'n',
                other => other,
            };
            out.push(mapped);
        }
    }
    out
}

fn fnv1a_64(bytes: &[u8], seed: u64) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64 ^ seed;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    mix_u64(hash)
}

fn mix_u64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}
