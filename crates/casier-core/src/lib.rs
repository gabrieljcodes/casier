//! Domain storage core, safe filesystem organizer, and watchers for `casier`.

pub mod db;
pub mod error;
pub mod fs;
pub mod watch;

pub use db::Database;
pub use db::fts::{FtsHit, FtsSearchParams, sanitize_fts_query, search_fts, sync_item_fts};
pub use db::migrations::run_migrations;
pub use error::{CoreError, CoreResult};
pub use fs::guard::SelfWriteGuard;
pub use fs::pipeline::OrganizerService;
