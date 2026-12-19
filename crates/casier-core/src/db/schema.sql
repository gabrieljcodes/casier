-- casier SQLite v1 schema
-- Requires PRAGMA foreign_keys = ON on every connection.

CREATE TABLE IF NOT EXISTS items (
    id TEXT PRIMARY KEY NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('file', 'link', 'note', 'event')),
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
    updated_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_items_kind_status
    ON items (kind, status);
CREATE INDEX IF NOT EXISTS idx_items_category_slug
    ON items (category_slug);
CREATE INDEX IF NOT EXISTS idx_items_origin_domain
    ON items (origin_domain);
CREATE INDEX IF NOT EXISTS idx_items_created_at
    ON items (created_at DESC);

CREATE TABLE IF NOT EXISTS file_entries (
    item_id TEXT PRIMARY KEY NOT NULL REFERENCES items (id) ON DELETE CASCADE,
    group_id TEXT,
    is_sidecar_of TEXT REFERENCES items (id) ON DELETE SET NULL,
    original_filename TEXT NOT NULL,
    suggested_filename TEXT,
    current_path TEXT NOT NULL UNIQUE,
    recent_symlink_path TEXT,
    mirror_md_path TEXT,
    mime_type TEXT,
    ext TEXT,
    size_bytes INTEGER NOT NULL CHECK (size_bytes >= 0),
    blake3 TEXT,
    phash TEXT,
    dev_id INTEGER,
    inode INTEGER,
    thumb_key TEXT,
    cooling_until INTEGER,
    archived_at INTEGER
);

CREATE INDEX IF NOT EXISTS idx_file_entries_blake3
    ON file_entries (blake3);
CREATE INDEX IF NOT EXISTS idx_file_entries_dev_inode
    ON file_entries (dev_id, inode);
CREATE INDEX IF NOT EXISTS idx_file_entries_group_id
    ON file_entries (group_id) WHERE group_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_file_entries_cooling_until
    ON file_entries (cooling_until) WHERE cooling_until IS NOT NULL;

CREATE TABLE IF NOT EXISTS event_entries (
    item_id TEXT PRIMARY KEY NOT NULL REFERENCES items (id) ON DELETE CASCADE,
    dtstart_utc INTEGER NOT NULL,
    dtend_utc INTEGER,
    timezone TEXT NOT NULL DEFAULT 'UTC',
    all_day INTEGER NOT NULL DEFAULT 0 CHECK (all_day IN (0, 1)),
    location TEXT,
    rrule TEXT,
    ics_path TEXT,
    reminded_at INTEGER
);

CREATE INDEX IF NOT EXISTS idx_event_entries_unreminded
    ON event_entries (dtstart_utc) WHERE reminded_at IS NULL;

CREATE TABLE IF NOT EXISTS tags (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    slug TEXT NOT NULL UNIQUE,
    usage_count INTEGER NOT NULL DEFAULT 0 CHECK (usage_count >= 0)
);

CREATE TABLE IF NOT EXISTS item_tags (
    item_id TEXT NOT NULL REFERENCES items (id) ON DELETE CASCADE,
    tag_id INTEGER NOT NULL REFERENCES tags (id) ON DELETE CASCADE,
    source TEXT NOT NULL CHECK (source IN ('user', 'rule', 'vlm', 'extractor')),
    PRIMARY KEY (item_id, tag_id)
);

CREATE INDEX IF NOT EXISTS idx_item_tags_tag_id
    ON item_tags (tag_id);

CREATE VIRTUAL TABLE IF NOT EXISTS items_fts USING fts5(
    item_id UNINDEXED,
    title,
    original_filename,
    tags_flat,
    origin_domain,
    summary,
    body_text,
    tokenize = 'unicode61 remove_diacritics 2'
);

CREATE TABLE IF NOT EXISTS item_vectors (
    item_id TEXT NOT NULL REFERENCES items (id) ON DELETE CASCADE,
    space TEXT NOT NULL CHECK (space IN ('visual_siglip2', 'text_e5')),
    sub_index INTEGER NOT NULL DEFAULT 0,
    dims INTEGER NOT NULL CHECK (dims > 0),
    norm_f16 BLOB NOT NULL,
    model_id TEXT NOT NULL,
    PRIMARY KEY (item_id, space, sub_index)
);

CREATE INDEX IF NOT EXISTS idx_item_vectors_space
    ON item_vectors (space, item_id, sub_index);

CREATE TABLE IF NOT EXISTS item_relations (
    src_item_id TEXT NOT NULL REFERENCES items (id) ON DELETE CASCADE,
    dst_item_id TEXT NOT NULL REFERENCES items (id) ON DELETE CASCADE,
    score REAL NOT NULL,
    relation TEXT NOT NULL CHECK (relation IN ('semantic', 'duplicate_near', 'user')),
    PRIMARY KEY (src_item_id, dst_item_id)
);

CREATE INDEX IF NOT EXISTS idx_item_relations_dst
    ON item_relations (dst_item_id);

CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    item_id TEXT NOT NULL REFERENCES items (id) ON DELETE CASCADE,
    kind TEXT NOT NULL CHECK (
        kind IN ('cpu_extract', 'cpu_ocr', 'cpu_embed', 'gpu_vlm', 'url_fetch')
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

CREATE INDEX IF NOT EXISTS idx_jobs_poll
    ON jobs (status, run_after, priority DESC, id ASC);

CREATE TABLE IF NOT EXISTS ledger_ops (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    batch_id TEXT NOT NULL,
    item_id TEXT NOT NULL REFERENCES items (id) ON DELETE CASCADE,
    op_kind TEXT NOT NULL CHECK (
        op_kind IN ('move_rename', 'symlink_create', 'quarantine_move', 'user_override')
    ),
    src_path TEXT,
    dst_path TEXT,
    symlink_path TEXT,
    blake3_verified TEXT,
    undone_at INTEGER,
    created_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_ledger_ops_batch_id
    ON ledger_ops (batch_id);
CREATE INDEX IF NOT EXISTS idx_ledger_ops_item_id
    ON ledger_ops (item_id);
CREATE INDEX IF NOT EXISTS idx_ledger_ops_active
    ON ledger_ops (id DESC) WHERE undone_at IS NULL;

CREATE TABLE IF NOT EXISTS routing_feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    item_id TEXT REFERENCES items (id) ON DELETE SET NULL,
    original_filename TEXT,
    mime_type TEXT,
    origin_domain TEXT,
    summary_snippet TEXT,
    predicted_category TEXT,
    chosen_category TEXT NOT NULL,
    chosen_filename TEXT,
    embed_f16 BLOB,
    created_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_routing_feedback_created_at
    ON routing_feedback (created_at DESC);
