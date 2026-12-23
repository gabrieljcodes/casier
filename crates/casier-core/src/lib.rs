//! Domain storage core, safe filesystem organizer, watchers, Tier 1 CPU
//! extractors, ONNX embeddings, `simsimd` vector arena, hybrid RRF search,
//! Tier 2 GPU VLM gate/supervisor, Chat-Inbox extractors/mirrors/events,
//! desktop integration (`FileManager1`, Thunar `uca.xml`), standalone doctor,
//! and model manifest/downloader for `casier`.

pub mod ai;
pub mod audio;
pub mod db;
pub mod desktop;
pub mod doctor;
pub mod error;
pub mod extract;
pub mod fs;
pub mod gpu;
pub mod inbox;
pub mod models;
pub mod search;
pub mod watch;

pub use db::Database;
pub use db::fts::{FtsHit, FtsSearchParams, sanitize_fts_query, search_fts, sync_item_fts};
pub use db::migrations::run_migrations;
pub use error::{CoreError, CoreResult};
pub use fs::guard::SelfWriteGuard;
pub use fs::pipeline::OrganizerService;
