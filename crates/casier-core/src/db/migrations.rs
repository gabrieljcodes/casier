use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, params};

use crate::error::CoreResult;

const SCHEMA_V1_SQL: &str = include_str!("schema.sql");
const MIGRATION_V2_SQL: &str = "ALTER TABLE items ADD COLUMN mirror_md_path TEXT;";

struct Migration {
    version: i64,
    name: &'static str,
    sql: &'static str,
}

const MIGRATIONS: &[Migration] = &[
    Migration {
        version: 1,
        name: "v1_initial_schema",
        sql: SCHEMA_V1_SQL,
    },
    Migration {
        version: 2,
        name: "v2_items_mirror_md_path",
        sql: MIGRATION_V2_SQL,
    },
];

/// Current UNIX timestamp in seconds.
pub(crate) fn now_unix_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_secs()).unwrap_or(i64::MAX))
}

/// Applies all pending database migrations idempotently.
///
/// # Errors
/// Returns `CoreError::Sqlite` if creating the migration ledger or executing
/// any pending migration fails.
pub fn run_migrations(conn: &mut Connection) -> CoreResult<i64> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY NOT NULL,
            name TEXT NOT NULL,
            applied_at INTEGER NOT NULL
        );",
    )?;

    let mut current_version: i64 = conn.query_row(
        "SELECT COALESCE(MAX(version), 0) FROM schema_migrations",
        [],
        |row| row.get(0),
    )?;

    for migration in MIGRATIONS {
        if migration.version <= current_version {
            continue;
        }
        let tx = conn.transaction()?;
        tx.execute_batch(migration.sql)?;
        tx.execute(
            "INSERT INTO schema_migrations (version, name, applied_at) VALUES (?1, ?2, ?3)",
            params![migration.version, migration.name, now_unix_secs()],
        )?;
        tx.commit()?;
        current_version = migration.version;
    }

    Ok(current_version)
}
