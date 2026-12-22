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
