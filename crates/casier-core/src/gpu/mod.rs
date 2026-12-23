//! Tier 2 preemptible local GPU VLM orchestration primitives: dynamic `NVML`
//! telemetry, hysteresis VRAM gate, loopback `llama-server` supervisor,
//! Zero-Trust JSON Schema prompting, OpenAI-compatible client, and `simsimd`
//! few-shot `routing_feedback` selection.

pub mod client;
pub mod feedback;
pub mod gate;
pub mod probe;
pub mod prompt;
pub mod supervisor;

pub use client::{MockVlmBackend, OpenAiVlmClient, VlmBackend, VlmRequest};
pub use feedback::select_few_shot_examples;
pub use gate::{GateDecision, PreemptionReason, VramGate, external_vram_mib, is_own_process};
pub use probe::{
    GpuProbe, GpuProcessInfo, GpuSnapshot, MockGpuProbe, NvmlProbe, enrich_proc_info,
    parse_pgid_from_stat,
};
pub use prompt::{
    ContentRating, SanitizedTriage, TriageContext, UNTRUSTED_CLOSE_TAG, UNTRUSTED_OPEN_TAG,
    build_classification_json_schema, build_triage_messages, encode_resized_image_data_url,
    escape_untrusted_delimiters, sanitize_vlm_output, truncate_utf8_chars,
};
pub use supervisor::{
    LlamaServerSupervisor, build_llama_server_args, format_base_url, parse_loopback_bind_addr,
};
