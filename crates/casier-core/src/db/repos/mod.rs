pub mod events;
pub mod feedback;
pub mod files;
pub mod items;
pub mod jobs;
pub mod ledger;
pub mod people;
pub mod relations;
pub mod tags;
pub mod vectors;

use rusqlite::{Error as SqliteError, ffi};

use crate::error::CoreError;

/// Maps SQLite `UNIQUE` and `PRIMARY KEY` constraint violations into `CoreError::Conflict`,
/// leaving `FOREIGN KEY`, `CHECK`, `NOT NULL`, and other failures as `CoreError::Sqlite`.
pub(crate) fn map_sqlite_conflict(err: SqliteError, context: &str) -> CoreError {
    if matches!(
        &err,
        SqliteError::SqliteFailure(ffi_err, _)
            if ffi_err.extended_code == ffi::SQLITE_CONSTRAINT_UNIQUE
                || ffi_err.extended_code == ffi::SQLITE_CONSTRAINT_PRIMARYKEY
    ) {
        return CoreError::Conflict(format!("{context}: {err}"));
    }
    CoreError::Sqlite(err)
}

/// Converts SQLite `REAL` (`f64`) to `f32`.
#[allow(clippy::cast_possible_truncation)]
pub(crate) fn f64_to_f32(value: f64) -> f32 {
    value as f32
}

/// Converts `Option<f64>` from SQLite `REAL` to `Option<f32>`.
pub(crate) fn opt_f64_to_f32(value: Option<f64>) -> Option<f32> {
    value.map(f64_to_f32)
}
