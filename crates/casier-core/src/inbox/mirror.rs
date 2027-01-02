//! Strictly unidirectional (`SQLite -> .md`) YAML frontmatter mirror writer.
//!
//! Files written here are generated views of SQLite rows; `LibraryReconciler`
//! ignores `notes_mirror_dir` so edits on disk never flow back into SQLite.

use std::fmt::Write as _;
use std::fs::File;
use std::io::Write;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

use casier_protocol::api::RelatedItemSummary;
use casier_protocol::domain::Item;
use chrono::{DateTime, SecondsFormat, Utc};
use tempfile::NamedTempFile;

use crate::error::CoreResult;
use crate::fs::guard::SelfWriteGuard;
use crate::fs::naming::{sanitize_stem, validate_within_root};

const YAML_RESERVED_WORDS: &[&str] = &[
    "true", "false", "null", "~", "yes", "no", "on", "off", "y", "n", ".inf", "-.inf", "+.inf",
    ".nan",
];

/// Safely formats a string as a YAML scalar, double-quoting and escaping any
/// value that could alter YAML structure, trigger type coercion, or inject new keys.
#[must_use]
pub fn yaml_escape_scalar(s: &str) -> String {
    if needs_yaml_quoting(s) {
        quote_yaml_double(s)
    } else {
        s.to_owned()
    }
}

fn needs_yaml_quoting(s: &str) -> bool {
    if s.is_empty() {
        return true;
    }
    if s.starts_with(char::is_whitespace) || s.ends_with(char::is_whitespace) {
        return true;
    }
    let lower = s.to_ascii_lowercase();
    if YAML_RESERVED_WORDS.contains(&lower.as_str()) {
        return true;
    }
    if s.parse::<i64>().is_ok() || s.parse::<f64>().is_ok() {
        return true;
    }
    if let Some(first) = s.chars().next()
        && (matches!(
            first,
            '-' | '?'
                | ':'
                | ','
                | '['
                | ']'
                | '{'
                | '}'
                | '#'
                | '&'
                | '*'
                | '!'
                | '|'
                | '>'
                | '\''
                | '"'
                | '%'
                | '@'
                | '`'
                | '+'
                | '.'
        ) || first.is_ascii_digit())
    {
        return true;
    }
    if s.starts_with("0x") || s.starts_with("0X") || s.starts_with("0o") || s.starts_with("0O") {
        return true;
    }

    s.chars().any(|ch| {
        ch.is_control()
            || matches!(
                ch,
                ':' | '#'
                    | '\''
                    | '"'
                    | '\\'
                    | '['
                    | ']'
                    | '{'
                    | '}'
                    | ','
                    | '&'
                    | '*'
                    | '!'
                    | '|'
                    | '>'
                    | '<'
                    | '='
                    | '%'
                    | '@'
                    | '`'
            )
    })
}

fn quote_yaml_double(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\0' => out.push_str("\\0"),
            c if c.is_control() => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Renders a unidirectional Markdown document with safe YAML frontmatter,
/// cleaned item body, and an optional `## Related` section.
#[must_use]
pub fn render_markdown_mirror(
    item: &Item,
    tags: &[String],
    related: &[RelatedItemSummary],
    event_ics_path: Option<&str>,
) -> String {
    let created_rfc3339 = DateTime::<Utc>::from_timestamp(item.created_at, 0)
        .unwrap_or(DateTime::UNIX_EPOCH)
        .to_rfc3339_opts(SecondsFormat::Secs, true);

    let mut out = String::new();
    out.push_str("---\n");
    let _ = writeln!(out, "id: {}", yaml_escape_scalar(&item.id.to_string()));
    let _ = writeln!(out, "kind: {}", yaml_escape_scalar(item.kind.as_str()));
    let _ = writeln!(out, "title: {}", yaml_escape_scalar(&item.title));
    let _ = writeln!(out, "created_at: {}", yaml_escape_scalar(&created_rfc3339));

    if let Some(origin_url) = item.origin_url.as_deref().filter(|s| !s.is_empty()) {
        let _ = writeln!(out, "origin_url: {}", yaml_escape_scalar(origin_url));
    }
    if let Some(origin_domain) = item.origin_domain.as_deref().filter(|s| !s.is_empty()) {
        let _ = writeln!(out, "origin_domain: {}", yaml_escape_scalar(origin_domain));
    }

    if tags.is_empty() {
        out.push_str("tags: []\n");
    } else {
        out.push_str("tags:\n");
        for tag in tags {
            let _ = writeln!(out, "  - {}", yaml_escape_scalar(tag));
        }
    }

    if let Some(ics) = event_ics_path.filter(|s| !s.is_empty()) {
        let _ = writeln!(out, "event_ics: {}", yaml_escape_scalar(ics));
    }

    if related.is_empty() {
        out.push_str("related: []\n");
    } else {
        out.push_str("related:\n");
        for rel in related {
            let _ = writeln!(
                out,
                "  - id: {}",
                yaml_escape_scalar(&rel.item_id.to_string())
            );
            let _ = writeln!(out, "    kind: {}", yaml_escape_scalar(rel.kind.as_str()));
            let _ = writeln!(out, "    title: {}", yaml_escape_scalar(&rel.title));
            let _ = writeln!(out, "    score: {:.4}", rel.score);
        }
    }
    out.push_str("---\n\n");

    let _ = writeln!(out, "# {}", item.title.trim());
    let summary = item.summary.trim();
    let body = item.body_text.trim();
    if !summary.is_empty() && summary != body {
        out.push('\n');
        out.push_str(summary);
        out.push('\n');
    }
    if !body.is_empty() {
        out.push('\n');
        out.push_str(body);
        out.push('\n');
    }

    if !related.is_empty() {
        out.push_str("\n## Related\n\n");
        for rel in related {
            let _ = writeln!(
                out,
                "- {} ({}, score {:.2}) — `{}`",
                rel.title.trim(),
                rel.kind.as_str(),
                rel.score,
                rel.item_id
            );
        }
    }

    out
}

/// Computes the deterministic mirror filename `<slug>__<id8>.md`.
#[must_use]
pub fn mirror_filename_for_item(item: &Item) -> String {
    let slug = sanitize_stem(&item.title);
    let simple = item.id.simple().to_string();
    let id8 = &simple[..8];
    format!("{slug}__{id8}.md")
}

/// Atomically writes `content` into `<mirror_dir>/<slug>__<id8>.md` using
/// `NamedTempFile` -> `sync_all()` -> `persist()` -> parent dir `sync_all()`,
/// validating root containment and suppressing watcher feedback via `SelfWriteGuard`.
pub fn write_markdown_mirror_atomic(
    mirror_dir: &Path,
    item: &Item,
    content: &str,
    guard: &SelfWriteGuard,
) -> CoreResult<PathBuf> {
    std::fs::create_dir_all(mirror_dir)?;
    let filename = mirror_filename_for_item(item);
    let dest = mirror_dir.join(filename);
    let safe_dest = validate_within_root(&dest, mirror_dir)?;

    let mut op = guard.begin_op([safe_dest.clone()], []);
    let mut tmp = NamedTempFile::new_in(mirror_dir)?;
    op.add_path(tmp.path());
    if let Ok(meta) = tmp.as_file().metadata() {
        op.add_dev_inode(meta.dev(), meta.ino());
    }

    tmp.write_all(content.as_bytes())?;
    tmp.as_file().sync_all()?;

    let persisted = tmp.persist(&safe_dest).map_err(|err| err.error)?;
    if let Ok(meta) = persisted.metadata() {
        op.add_dev_inode(meta.dev(), meta.ino());
    }
    drop(persisted);
    sync_dir(mirror_dir)?;

    Ok(safe_dest)
}

pub(crate) fn sync_dir(dir: &Path) -> CoreResult<()> {
    let dir_file = File::open(dir)?;
    dir_file.sync_all()?;
    Ok(())
}

use std::collections::BTreeSet;
use std::sync::{Arc, mpsc};

use casier_protocol::domain::TagSource;
use notify::event::{AccessKind, AccessMode};
use notify::{Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use uuid::Uuid;

use crate::db::Database;
use crate::db::migrations::now_unix_secs;
use crate::db::repos::{items, tags};
use crate::error::CoreError;

/// Parsed representation of a Casier-managed Markdown mirror note.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedMirrorNote {
    /// Casier item UUID from frontmatter `id:`.
    pub id: Uuid,
    /// Optional edited title from frontmatter `title:`.
    pub title: Option<String>,
    /// Tags parsed from frontmatter `tags:`.
    pub tags: Vec<String>,
    /// Body text with generated leading `# <title>` and trailing `## Related` stripped.
    pub body_text: String,
    /// Deduplicated Obsidian wikilink targets (`[[target]]` / `[[target|alias]]`).
    pub wikilinks: Vec<String>,
}

/// Parses a Casier Markdown mirror note with YAML frontmatter.
///
/// Returns an error if the document lacks valid frontmatter delimiters or a valid `id:` UUID.
pub fn parse_markdown_mirror(content: &str) -> CoreResult<ParsedMirrorNote> {
    let trimmed = content.strip_prefix('\u{feff}').unwrap_or(content);
    let after_open = trimmed
        .strip_prefix("---\n")
        .or_else(|| trimmed.strip_prefix("---\r\n"))
        .ok_or_else(|| CoreError::InvalidInput("missing opening YAML frontmatter".to_owned()))?;

    let (frontmatter, raw_body) = split_frontmatter_and_body(after_open).ok_or_else(|| {
        CoreError::InvalidInput("missing closing YAML frontmatter delimiter".to_owned())
    })?;

    let mut id: Option<Uuid> = None;
    let mut title: Option<String> = None;
    let mut parsed_tags: Vec<String> = Vec::new();
    let mut in_tags_list = false;

    for raw_line in frontmatter.lines() {
        let line = raw_line.trim_end_matches('\r');
        if in_tags_list {
            let trimmed_start = line.trim_start();
            if let Some(rest) = trimmed_start.strip_prefix("- ") {
                let tag = unquote_yaml_scalar(rest.trim());
                if !tag.is_empty() {
                    parsed_tags.push(tag);
                }
                continue;
            }
            if !trimmed_start.is_empty() {
                in_tags_list = false;
            }
        }

        if let Some(rest) = line.strip_prefix("id:") {
            let raw_id = unquote_yaml_scalar(rest.trim());
            id = Some(
                Uuid::parse_str(&raw_id)
                    .map_err(|err| CoreError::InvalidInput(format!("invalid mirror id: {err}")))?,
            );
        } else if let Some(rest) = line.strip_prefix("title:") {
            let raw_title = unquote_yaml_scalar(rest.trim());
            if !raw_title.is_empty() {
                title = Some(raw_title);
            }
        } else if let Some(rest) = line.strip_prefix("tags:") {
            let val = rest.trim();
            if val.is_empty() {
                in_tags_list = true;
            } else if val == "[]" {
                in_tags_list = false;
            } else if let Some(inner) = val.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
                for piece in inner.split(',') {
                    let tag = unquote_yaml_scalar(piece.trim());
                    if !tag.is_empty() {
                        parsed_tags.push(tag);
                    }
                }
                in_tags_list = false;
            }
        }
    }

    let id = id.ok_or_else(|| CoreError::InvalidInput("mirror frontmatter missing id".to_owned()))?;
    let body_text = normalize_mirror_body(raw_body, title.as_deref());
    let wikilinks = extract_wikilinks(&body_text);

    Ok(ParsedMirrorNote {
        id,
        title,
        tags: parsed_tags,
        body_text,
        wikilinks,
    })
}

fn split_frontmatter_and_body(after_open: &str) -> Option<(&str, &str)> {
    let mut offset = 0usize;
    for chunk in after_open.split_inclusive('\n') {
        let line = chunk.trim_end_matches(['\r', '\n']);
        if line == "---" {
            return Some((&after_open[..offset], &after_open[offset + chunk.len()..]));
        }
        offset += chunk.len();
    }
    None
}

fn unquote_yaml_scalar(raw: &str) -> String {
    if let Some(inner) = raw.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
        let mut out = String::with_capacity(inner.len());
        let mut chars = inner.chars();
        while let Some(ch) = chars.next() {
            if ch == '\\' {
                match chars.next() {
                    Some('\\') => out.push('\\'),
                    Some('"') => out.push('"'),
                    Some('n') => out.push('\n'),
                    Some('r') => out.push('\r'),
                    Some('t') => out.push('\t'),
                    Some('0') => out.push('\0'),
                    Some(other) => {
                        out.push('\\');
                        out.push(other);
                    }
                    None => out.push('\\'),
                }
            } else {
                out.push(ch);
            }
        }
        return out;
    }
    if let Some(inner) = raw.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')) {
        return inner.replace("''", "'");
    }
    raw.to_owned()
}

fn normalize_mirror_body(raw_body: &str, title: Option<&str>) -> String {
    let body = raw_body.trim_start_matches(['\r', '\n']);
    let body = if let Some((head, rest)) = body.split_once('\n') {
        let is_matching_heading = head.starts_with("# ")
            && title.is_some_and(|t| head[2..].trim() == t.trim());
        if is_matching_heading {
            rest.trim_start_matches(['\r', '\n'])
        } else {
            body
        }
    } else if title.is_some_and(|t| body.starts_with("# ") && body[2..].trim() == t.trim()) {
        ""
    } else {
        body
    };

    let body = if let Some(idx) = body.find("\n## Related") {
        &body[..idx]
    } else {
        body
    };
    body.trim().to_owned()
}

fn extract_wikilinks(body: &str) -> Vec<String> {
    let mut links = Vec::new();
    let mut seen = BTreeSet::new();
    let mut rest = body;
    while let Some(start) = rest.find("[[") {
        let after_open = &rest[start + 2..];
        let Some(end) = after_open.find("]]") else {
            break;
        };
        let inside = &after_open[..end];
        let target = inside.split('|').next().unwrap_or("").trim();
        if !target.is_empty() && seen.insert(target.to_owned()) {
            links.push(target.to_owned());
        }
        rest = &after_open[end + 2..];
    }
    links
}

/// Synchronizes edits from an Obsidian Markdown mirror file back into SQLite.
///
/// Returns `Ok(None)` when the file is not a valid Casier mirror note, the item ID
/// does not exist in SQLite, or no fields changed (idempotent).
pub fn sync_markdown_mirror_to_db(db: &mut Database, path: &Path) -> CoreResult<Option<Uuid>> {
    let content = match std::fs::read_to_string(path) {
        Ok(c) => c,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(CoreError::Io(err)),
    };

    let Ok(parsed) = parse_markdown_mirror(&content) else {
        return Ok(None);
    };

    let Some(mut item) = items::get(db.conn(), parsed.id)? else {
        return Ok(None);
    };

    let existing_tags: BTreeSet<String> = tags::list_for_item(db.conn(), item.id)?
        .into_iter()
        .map(|t| t.slug)
        .collect();
    let mut desired_tags = BTreeSet::new();
    for raw_tag in &parsed.tags {
        if let Ok(slug) = tags::normalize_slug(raw_tag) {
            desired_tags.insert(slug);
        }
    }

    let mut changed = false;
    if let Some(new_title) = parsed.title.as_deref()
        && new_title != item.title
    {
        item.title = new_title.to_owned();
        changed = true;
    }

    if parsed.body_text != item.body_text.trim() {
        item.body_text = parsed.body_text;
        changed = true;
    }

    let existing_wikilinks: Vec<String> = item
        .metadata_json
        .get("obsidian_wikilinks")
        .and_then(serde_json::Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(serde_json::Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();

    if parsed.wikilinks != existing_wikilinks {
        if let Some(obj) = item.metadata_json.as_object_mut() {
            if parsed.wikilinks.is_empty() {
                obj.remove("obsidian_wikilinks");
            } else {
                obj.insert(
                    "obsidian_wikilinks".to_owned(),
                    serde_json::json!(parsed.wikilinks),
                );
            }
            changed = true;
        }
    }

    let tags_changed = existing_tags != desired_tags;
    if !changed && !tags_changed {
        return Ok(None);
    }

    let now_secs = now_unix_secs();
    let item_id = item.id;
    db.with_transaction(|tx| {
        if changed {
            item.updated_at = now_secs;
            items::update(tx, &item)?;
        }
        if tags_changed {
            for removed in existing_tags.difference(&desired_tags) {
                tags::detach(tx, item_id, removed)?;
            }
            for added in desired_tags.difference(&existing_tags) {
                tags::attach(tx, item_id, added, TagSource::User)?;
            }
        }
        Ok(())
    })?;

    Ok(Some(item_id))
}

/// Non-recursive watcher for `notes_mirror_dir` syncing external Obsidian edits back to SQLite.
#[derive(Clone)]
pub struct NotesMirrorWatcher {
    mirror_dir: PathBuf,
    guard: Arc<SelfWriteGuard>,
}

impl NotesMirrorWatcher {
    /// Creates a new `NotesMirrorWatcher` sharing `guard` to suppress Casier's own mirror writes.
    #[must_use]
    pub fn new(mirror_dir: PathBuf, guard: Arc<SelfWriteGuard>) -> Self {
        Self { mirror_dir, guard }
    }

    /// Starts watching `mirror_dir` non-recursively for `.md` updates.
    pub fn start_watcher(
        &self,
        tx: mpsc::Sender<notify::Result<Event>>,
    ) -> CoreResult<RecommendedWatcher> {
        let mut watcher = notify::recommended_watcher(move |res| {
            let _ = tx.send(res);
        })
        .map_err(|err| {
            CoreError::InvalidInput(format!("failed to create notes mirror watcher: {err}"))
        })?;
        watcher
            .watch(&self.mirror_dir, RecursiveMode::NonRecursive)
            .map_err(|err| {
                CoreError::InvalidInput(format!(
                    "failed to watch notes mirror dir {}: {err}",
                    self.mirror_dir.display()
                ))
            })?;
        tracing::info!(
            mirror_dir = %self.mirror_dir.display(),
            "started bidirectional obsidian notes mirror watcher"
        );
        Ok(watcher)
    }

    /// Processes a single `notify::Event`, syncing modified `.md` mirror files unless suppressed.
    pub fn handle_notify_event(
        &self,
        db: &mut Database,
        event: &Event,
    ) -> CoreResult<Vec<Uuid>> {
        let should_handle = matches!(
            event.kind,
            EventKind::Create(_)
                | EventKind::Modify(_)
                | EventKind::Access(AccessKind::Close(AccessMode::Write))
        );
        if !should_handle {
            return Ok(Vec::new());
        }

        let mut updated = Vec::new();
        for path in &event.paths {
            let is_md = path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("md"));
            if !is_md || self.guard.should_ignore_path(path) {
                continue;
            }
            if let Some(item_id) = sync_markdown_mirror_to_db(db, path)? {
                updated.push(item_id);
            }
        }
        Ok(updated)
    }
}
