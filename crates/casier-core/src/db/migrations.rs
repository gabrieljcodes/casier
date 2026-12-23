use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, params};

use crate::error::CoreResult;

const SCHEMA_V1_SQL: &str = include_str!("schema.sql");
const MIGRATION_V2_SQL: &str = "ALTER TABLE items ADD COLUMN mirror_md_path TEXT;";
const MIGRATION_V3_SQL: &str = "
ALTER TABLE items ADD COLUMN transcript_source TEXT;
ALTER TABLE items ADD COLUMN transcript_lang TEXT;
ALTER TABLE jobs RENAME TO jobs_old;
CREATE TABLE jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    item_id TEXT NOT NULL REFERENCES items (id) ON DELETE CASCADE,
    kind TEXT NOT NULL CHECK (
        kind IN ('cpu_extract', 'cpu_ocr', 'cpu_embed', 'gpu_vlm', 'audio_transcribe', 'url_fetch')
    ),
    status TEXT NOT NULL CHECK (
        status IN ('queued', 'running', 'done', 'failed', 'cancelled')
    ),
    priority INTEGER NOT NULL DEFAULT 0,
    attempts INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
    max_attempts INTEGER NOT NULL DEFAULT 5 CHECK (max_attempts > 0),
    run_after INTEGER NOT NULL,
    last_error TEXT,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    UNIQUE (item_id, kind)
);
INSERT INTO jobs (
    id, item_id, kind, status, priority, attempts, max_attempts,
    run_after, last_error, created_at, updated_at
)
SELECT
    id, item_id, kind, status, priority, attempts, max_attempts,
    run_after, last_error, created_at, updated_at
FROM jobs_old;
DROP TABLE jobs_old;
CREATE INDEX IF NOT EXISTS idx_jobs_poll
    ON jobs (status, run_after, priority DESC, id ASC);
";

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
    Migration {
        version: 3,
        name: "v3_audio_transcribe_and_transcript_meta",
        sql: MIGRATION_V3_SQL,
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
