//! Domain storage core for `casier`: SQLite WAL, FTS5, migrations, and
//! transactional repositories.

pub mod db;
pub mod error;

pub use db::Database;
pub use db::fts::{FtsHit, FtsSearchParams, sanitize_fts_query, search_fts, sync_item_fts};
pub use db::migrations::run_migrations;
pub use error::{CoreError, CoreResult};
