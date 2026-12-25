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

const MIGRATION_V4_SQL: &str = "
ALTER TABLE items RENAME TO items_old;
CREATE TABLE items (
    id TEXT PRIMARY KEY NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('file', 'link', 'note', 'event', 'bundle')),
    status TEXT NOT NULL CHECK (
        status IN (
            'stabilizing',
            'queued_vlm',
            'cooling',
            'needs_review',
            'archived',
            'duplicate',
            'ignored',
            'missing'
        )
    ),
    title TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    body_text TEXT NOT NULL DEFAULT '',
    origin_url TEXT,
    referrer_url TEXT,
    origin_domain TEXT,
    category_slug TEXT,
    ai_confidence REAL,
    pinned INTEGER NOT NULL DEFAULT 0 CHECK (pinned IN (0, 1)),
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    mirror_md_path TEXT,
    transcript_source TEXT,
    transcript_lang TEXT
);
INSERT INTO items (
    id, kind, status, title, summary, body_text, origin_url, referrer_url,
    origin_domain, category_slug, ai_confidence, pinned, metadata_json,
    created_at, updated_at, mirror_md_path, transcript_source, transcript_lang
)
SELECT
    id, kind, status, title, summary, body_text, origin_url, referrer_url,
    origin_domain, category_slug, ai_confidence, pinned, metadata_json,
    created_at, updated_at, mirror_md_path, transcript_source, transcript_lang
FROM items_old;
DROP TABLE items_old;
CREATE INDEX IF NOT EXISTS idx_items_kind_status
    ON items (kind, status);
CREATE INDEX IF NOT EXISTS idx_items_category_slug
    ON items (category_slug);
CREATE INDEX IF NOT EXISTS idx_items_origin_domain
    ON items (origin_domain);
CREATE INDEX IF NOT EXISTS idx_items_created_at
    ON items (created_at DESC);
";

const MIGRATION_V5_SQL: &str = "
ALTER TABLE item_tags RENAME TO item_tags_old;
CREATE TABLE item_tags (
    item_id TEXT NOT NULL REFERENCES items (id) ON DELETE CASCADE,
    tag_id INTEGER NOT NULL REFERENCES tags (id) ON DELETE CASCADE,
    source TEXT NOT NULL CHECK (source IN ('user', 'rule', 'vlm', 'extractor', 'face')),
    PRIMARY KEY (item_id, tag_id)
);
INSERT INTO item_tags (item_id, tag_id, source)
SELECT item_id, tag_id, source FROM item_tags_old;
DROP TABLE item_tags_old;
CREATE INDEX IF NOT EXISTS idx_item_tags_tag_id
    ON item_tags (tag_id);

ALTER TABLE jobs RENAME TO jobs_old;
CREATE TABLE jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    item_id TEXT NOT NULL REFERENCES items (id) ON DELETE CASCADE,
    kind TEXT NOT NULL CHECK (
        kind IN ('cpu_extract', 'cpu_ocr', 'cpu_embed', 'cpu_faces', 'gpu_vlm', 'audio_transcribe', 'url_fetch')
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

CREATE TABLE IF NOT EXISTS people (
    id TEXT PRIMARY KEY NOT NULL,
    name TEXT,
    tag_slug TEXT,
    centroid_blob BLOB,
    cover_face_id TEXT,
    face_count INTEGER NOT NULL DEFAULT 0 CHECK (face_count >= 0),
    ignored INTEGER NOT NULL DEFAULT 0 CHECK (ignored IN (0, 1)),
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_people_named_count
    ON people (ignored, name, face_count DESC);

CREATE TABLE IF NOT EXISTS faces (
    id TEXT PRIMARY KEY NOT NULL,
    item_id TEXT NOT NULL REFERENCES items (id) ON DELETE CASCADE,
    person_id TEXT REFERENCES people (id) ON DELETE SET NULL,
    bbox_x REAL NOT NULL,
    bbox_y REAL NOT NULL,
    bbox_w REAL NOT NULL,
    bbox_h REAL NOT NULL,
    det_score REAL NOT NULL,
    embedding_blob BLOB NOT NULL,
    crop_key TEXT NOT NULL,
    source_frame INTEGER,
    created_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_faces_item_id
    ON faces (item_id);
CREATE INDEX IF NOT EXISTS idx_faces_person_id
    ON faces (person_id);
";

struct Migration {
    version: i64,
    name: &'static str,
    sql: &'static str,
    disable_foreign_keys: bool,
}

const MIGRATIONS: &[Migration] = &[
    Migration {
        version: 1,
        name: "v1_initial_schema",
        sql: SCHEMA_V1_SQL,
        disable_foreign_keys: false,
    },
    Migration {
        version: 2,
        name: "v2_items_mirror_md_path",
        sql: MIGRATION_V2_SQL,
        disable_foreign_keys: false,
    },
    Migration {
        version: 3,
        name: "v3_audio_transcribe_and_transcript_meta",
        sql: MIGRATION_V3_SQL,
        disable_foreign_keys: true,
    },
    Migration {
        version: 4,
        name: "v4_items_bundle_kind",
        sql: MIGRATION_V4_SQL,
        disable_foreign_keys: true,
    },
    Migration {
        version: 5,
        name: "v5_people_faces_and_face_tags",
        sql: MIGRATION_V5_SQL,
        disable_foreign_keys: true,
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
        // SQLite ignores `PRAGMA foreign_keys = OFF` inside a transaction; toggle it
        // (along with `legacy_alter_table = ON` so `RENAME TO *_old` does NOT rewrite child
        // table FK clauses to `items_old` / `jobs_old`!) outside the transaction.
        let prev_fk: i64 = if migration.disable_foreign_keys {
            conn.query_row("PRAGMA foreign_keys", [], |row| row.get(0))
                .unwrap_or(1)
        } else {
            1
        };
        if migration.disable_foreign_keys {
            conn.execute_batch("PRAGMA legacy_alter_table = ON;")?;
            if prev_fk != 0 {
                conn.execute_batch("PRAGMA foreign_keys = OFF;")?;
            }
        }
        let apply_res = (|| -> CoreResult<()> {
            let tx = conn.transaction()?;
            tx.execute_batch(migration.sql)?;
            tx.execute(
                "INSERT INTO schema_migrations (version, name, applied_at) VALUES (?1, ?2, ?3)",
                params![migration.version, migration.name, now_unix_secs()],
            )?;
            tx.commit()?;
            Ok(())
        })();
        if migration.disable_foreign_keys {
            let _ = conn.execute_batch("PRAGMA legacy_alter_table = OFF;");
            if prev_fk != 0 {
                let _ = conn.execute_batch("PRAGMA foreign_keys = ON;");
            }
        }
        apply_res?;
        current_version = migration.version;
    }

    Ok(current_version)
}
