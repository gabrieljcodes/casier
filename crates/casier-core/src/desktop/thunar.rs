//! Safe, symlink-preserving Thunar `uca.xml` custom action manager (`quick-xml 0.41`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use casier_protocol::api::{ThunarActionMode, ThunarActionResult};
use quick_xml::Reader;
use quick_xml::events::Event;
use tempfile::NamedTempFile;

use crate::error::{CoreError, CoreResult};

/// Prefix identifying all custom actions managed by `casier`.
pub const CASIER_ACTION_PREFIX: &str = "casier-";

/// Canonical Thunar action IDs managed by `casier` CLI.
pub const CASIER_ACTION_IDS: &[&str] = &["casier-ingest", "casier-ingest-now", "casier-similar"];

/// Optional Thunar action ID opening the selected file directly in `casier-ui`.
pub const CASIER_UI_ACTION_ID: &str = "casier-inspect";

/// Inspection summary of `casier-*` actions in a Thunar `uca.xml` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ThunarInspectStatus {
    /// `uca.xml` does not exist yet.
    Missing,
    /// All expected `casier-*` actions are present.
    Installed {
        /// Number of `casier-*` actions found.
        count: usize,
    },
    /// Only a subset of expected `casier-*` actions is present.
    Partial {
        /// Number of canonical `casier-*` actions found.
        count: usize,
        /// Total expected canonical actions.
        expected: usize,
    },
    /// `uca.xml` exists and is valid, with zero `casier-*` actions installed.
    NoneInstalled,
    /// `uca.xml` could not be read or parsed.
    Error(String),
}

struct ActionSpec {
    unique_id: &'static str,
    name: &'static str,
    command_args: &'static str,
    description: &'static str,
    icon: &'static str,
    include_text: bool,
    include_other: bool,
}

const ACTION_SPECS: &[ActionSpec] = &[
    ActionSpec {
        unique_id: "casier-ingest",
        name: "Add to casier",
        command_args: "ingest %f",
        description: "Ingest selected file into casier (normal cooling period)",
        icon: "folder-saved-search",
        include_text: true,
        include_other: true,
    },
    ActionSpec {
        unique_id: "casier-ingest-now",
        name: "Organize with casier now",
        command_args: "ingest --now %f",
        description: "Ingest and immediately organize selected file with casier",
        icon: "system-run",
        include_text: true,
        include_other: true,
    },
    ActionSpec {
        unique_id: "casier-similar",
        name: "Find similar in casier",
        command_args: "similar %f",
        description: "Search casier for visually or semantically similar items",
        icon: "edit-find",
        include_text: true,
        include_other: true,
    },
];

const UI_INSPECT_SPEC: ActionSpec = ActionSpec {
    unique_id: CASIER_UI_ACTION_ID,
    name: "Inspect in casier",
    command_args: "--item %f",
    description: "Open and inspect selected file inside casier-ui",
    icon: "casier",
    include_text: true,
    include_other: true,
};

struct ResolvedTarget {
    uca_path: PathBuf,
    resolved_path: PathBuf,
    followed_symlink: bool,
    exists: bool,
}

struct ParsedActionSpan {
    unique_id: Option<String>,
    /// Start byte offset including optional leading horizontal whitespace/newline owned by this entry.
    remove_start: usize,
    /// Start byte offset of the `<action` token itself.
    tag_start: usize,
    /// Exclusive end byte offset immediately after `</action>`.
    tag_end: usize,
}

enum ParsedUca {
    Normal {
        actions: Vec<ParsedActionSpan>,
        close_tag_start: usize,
    },
    EmptyRoot {
        empty_start: usize,
        empty_end: usize,
    },
}

/// Returns the default Thunar custom actions file path (`$XDG_CONFIG_HOME/Thunar/uca.xml`
/// or `~/.config/Thunar/uca.xml`).
#[must_use]
pub fn default_uca_path() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME")
        && !xdg.is_empty()
    {
        return PathBuf::from(xdg).join("Thunar").join("uca.xml");
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.is_empty()
    {
        return PathBuf::from(home)
            .join(".config")
            .join("Thunar")
            .join("uca.xml");
    }
    PathBuf::from(".config/Thunar/uca.xml")
}

/// Inspects `uca_path` without modifying disk, reporting installation status for `casier-*` actions.
#[must_use]
pub fn inspect_thunar_actions(uca_path: &Path) -> ThunarInspectStatus {
    let target = match resolve_uca_target_readonly(uca_path) {
        Ok(target) => target,
        Err(err) => return ThunarInspectStatus::Error(err.to_string()),
    };
    if !target.exists {
        return ThunarInspectStatus::Missing;
    }

    let xml = match std::fs::read_to_string(&target.resolved_path) {
        Ok(content) => content,
        Err(err) => {
            return ThunarInspectStatus::Error(format!(
                "failed to read {}: {err}",
                target.resolved_path.display()
            ));
        }
    };
    let parsed = match parse_uca_xml(&xml) {
        Ok(parsed) => parsed,
        Err(err) => return ThunarInspectStatus::Error(err.to_string()),
    };
    let actions = match parsed {
        ParsedUca::Normal { actions, .. } => actions,
        ParsedUca::EmptyRoot { .. } => return ThunarInspectStatus::NoneInstalled,
    };

    let mut found_canonical = BTreeSet::new();
    let mut casier_total = 0_usize;
    for action in actions {
        if let Some(id) = action.unique_id
            && id.starts_with(CASIER_ACTION_PREFIX)
        {
            casier_total += 1;
            if CASIER_ACTION_IDS.contains(&id.as_str()) {
                found_canonical.insert(id);
            }
        }
    }

    let expected = CASIER_ACTION_IDS.len();
    if casier_total == 0 {
        ThunarInspectStatus::NoneInstalled
    } else if found_canonical.len() == expected {
        ThunarInspectStatus::Installed {
            count: casier_total,
        }
    } else {
        ThunarInspectStatus::Partial {
            count: found_canonical.len(),
            expected,
        }
    }
}

/// Installs or idempotently updates `casier-*` custom actions in Thunar's `uca.xml`.
///
/// Preserves symlinks (writing atomically to the resolved target), creates a timestamped
/// backup before modifying any existing file, and preserves all non-`casier-*` `<action>`
/// elements and XML comments verbatim.
pub fn install_thunar_actions(
    uca_path: &Path,
    casier_bin: &Path,
    dry_run: bool,
) -> CoreResult<ThunarActionResult> {
    install_thunar_actions_with_ui(uca_path, casier_bin, None, dry_run)
}

/// Installs or idempotently updates `casier-*` custom actions in Thunar's `uca.xml`,
/// optionally including the `casier-inspect` (`casier-ui --item %f`) GUI action when
/// `casier_ui_bin` is `Some(...)`.
pub fn install_thunar_actions_with_ui(
    uca_path: &Path,
    casier_bin: &Path,
    casier_ui_bin: Option<&Path>,
    dry_run: bool,
) -> CoreResult<ThunarActionResult> {
    let target = resolve_uca_target_writable(uca_path)?;
    let bin_str = casier_bin.to_string_lossy();
    let mut ordered_ids: Vec<&'static str> =
        ACTION_SPECS.iter().map(|spec| spec.unique_id).collect();
    let mut desired: BTreeMap<&'static str, String> = ACTION_SPECS
        .iter()
        .map(|spec| (spec.unique_id, render_action_block(spec, &bin_str)))
        .collect();

    if let Some(ui_bin) = casier_ui_bin {
        let ui_bin_str = ui_bin.to_string_lossy();
        ordered_ids.push(UI_INSPECT_SPEC.unique_id);
        desired.insert(
            UI_INSPECT_SPEC.unique_id,
            render_action_block(&UI_INSPECT_SPEC, &ui_bin_str),
        );
    }

    let (new_xml, actions_changed) = if target.exists {
        let existing = std::fs::read_to_string(&target.resolved_path)?;
        apply_install(&existing, &ordered_ids, &desired)?
    } else {
        let mut out = String::from("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<actions>\n");
        for id in &ordered_ids {
            out.push_str(&desired[id]);
            out.push('\n');
        }
        out.push_str("</actions>\n");
        (out, ordered_ids.len())
    };

    finalize_uca_write(
        ThunarActionMode::Install,
        &target,
        &new_xml,
        actions_changed,
        dry_run,
    )
}

/// Removes only `casier-*` custom actions from Thunar's `uca.xml`, preserving all
/// user-defined actions, comments, formatting, and symlinks verbatim.
pub fn uninstall_thunar_actions(uca_path: &Path, dry_run: bool) -> CoreResult<ThunarActionResult> {
    let target = resolve_uca_target_writable(uca_path)?;
    if !target.exists {
        return Ok(ThunarActionResult {
            mode: ThunarActionMode::Uninstall,
            uca_path: target.uca_path,
            resolved_path: target.resolved_path,
            followed_symlink: target.followed_symlink,
            backup_path: None,
            actions_changed: 0,
            dry_run,
            xml_preview: None,
        });
    }

    let existing = std::fs::read_to_string(&target.resolved_path)?;
    let (new_xml, actions_changed) = apply_uninstall(&existing)?;
    finalize_uca_write(
        ThunarActionMode::Uninstall,
        &target,
        &new_xml,
        actions_changed,
        dry_run,
    )
}

fn finalize_uca_write(
    mode: ThunarActionMode,
    target: &ResolvedTarget,
    new_xml: &str,
    actions_changed: usize,
    dry_run: bool,
) -> CoreResult<ThunarActionResult> {
    if dry_run {
        return Ok(ThunarActionResult {
            mode,
            uca_path: target.uca_path.clone(),
            resolved_path: target.resolved_path.clone(),
            followed_symlink: target.followed_symlink,
            backup_path: None,
            actions_changed,
            dry_run: true,
            xml_preview: Some(new_xml.to_owned()),
        });
    }

    if actions_changed == 0 {
        return Ok(ThunarActionResult {
            mode,
            uca_path: target.uca_path.clone(),
            resolved_path: target.resolved_path.clone(),
            followed_symlink: target.followed_symlink,
            backup_path: None,
            actions_changed: 0,
            dry_run: false,
            xml_preview: None,
        });
    }

    let parent = target.resolved_path.parent().ok_or_else(|| {
        CoreError::Validation(format!(
            "Thunar uca.xml path has no parent directory: {}",
            target.resolved_path.display()
        ))
    })?;
    std::fs::create_dir_all(parent)?;

    let backup_path = if target.exists {
        Some(create_timestamped_backup(&target.resolved_path)?)
    } else {
        None
    };

    write_file_atomic(parent, &target.resolved_path, new_xml.as_bytes())?;

    Ok(ThunarActionResult {
        mode,
        uca_path: target.uca_path.clone(),
        resolved_path: target.resolved_path.clone(),
        followed_symlink: target.followed_symlink,
        backup_path,
        actions_changed,
        dry_run: false,
        xml_preview: None,
    })
}

fn resolve_uca_target_readonly(uca_path: &Path) -> CoreResult<ResolvedTarget> {
    match std::fs::symlink_metadata(uca_path) {
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(ResolvedTarget {
            uca_path: uca_path.to_path_buf(),
            resolved_path: uca_path.to_path_buf(),
            followed_symlink: false,
            exists: false,
        }),
        Err(err) => Err(CoreError::Io(err)),
        Ok(meta) if meta.file_type().is_symlink() => {
            let resolved = std::fs::canonicalize(uca_path).map_err(|err| {
                CoreError::Validation(format!(
                    "dangling Thunar uca.xml symlink {}: {err}",
                    uca_path.display()
                ))
            })?;
            let resolved_meta = std::fs::metadata(&resolved)?;
            if !resolved_meta.is_file() {
                return Err(CoreError::Validation(format!(
                    "Thunar uca.xml symlink target is not a regular file: {}",
                    resolved.display()
                )));
            }
            Ok(ResolvedTarget {
                uca_path: uca_path.to_path_buf(),
                resolved_path: resolved,
                followed_symlink: true,
                exists: true,
            })
        }
        Ok(meta) if meta.file_type().is_file() => Ok(ResolvedTarget {
            uca_path: uca_path.to_path_buf(),
            resolved_path: uca_path.to_path_buf(),
            followed_symlink: false,
            exists: true,
        }),
        Ok(_) => Err(CoreError::Validation(format!(
            "Thunar uca.xml path is not a regular file or symlink: {}",
            uca_path.display()
        ))),
    }
}

fn resolve_uca_target_writable(uca_path: &Path) -> CoreResult<ResolvedTarget> {
    let target = resolve_uca_target_readonly(uca_path)?;
    if target.resolved_path.starts_with("/nix/store") {
        return Err(CoreError::Validation(format!(
            "refusing to modify read-only /nix/store path: {} (configure Thunar actions declaratively)",
            target.resolved_path.display()
        )));
    }
    if target.exists {
        let meta = std::fs::metadata(&target.resolved_path)?;
        if meta.permissions().readonly() {
            return Err(CoreError::Validation(format!(
                "refusing to modify read-only Thunar uca.xml target: {}",
                target.resolved_path.display()
            )));
        }
    }
    Ok(target)
}

struct XmlWalkState {
    depth: usize,
    saw_root: bool,
    actions: Vec<ParsedActionSpan>,
    close_tag_start: Option<usize>,
    in_action: bool,
    action_tag_start: usize,
    in_unique_id: bool,
    current_unique_id: Option<String>,
}

impl XmlWalkState {
    fn new() -> Self {
        Self {
            depth: 0,
            saw_root: false,
            actions: Vec::new(),
            close_tag_start: None,
            in_action: false,
            action_tag_start: 0,
            in_unique_id: false,
            current_unique_id: None,
        }
    }

    fn on_start(&mut self, name: &[u8], event_start: usize) -> CoreResult<()> {
        if self.depth == 0 {
            if name != b"actions" {
                return Err(CoreError::Validation(
                    "Thunar uca.xml root element must be <actions>".to_owned(),
                ));
            }
            self.saw_root = true;
        } else if self.depth == 1 && name == b"action" {
            self.in_action = true;
            self.action_tag_start = event_start;
            self.current_unique_id = None;
        } else if self.depth == 2 && self.in_action && name == b"unique-id" {
            self.in_unique_id = true;
            self.current_unique_id = Some(String::new());
        }
        self.depth += 1;
        Ok(())
    }

    fn on_end(
        &mut self,
        xml: &str,
        name: &[u8],
        event_start: usize,
        event_end: usize,
    ) -> CoreResult<()> {
        if self.depth == 0 {
            return Err(CoreError::Validation(
                "unexpected closing tag in Thunar uca.xml".to_owned(),
            ));
        }
        self.depth -= 1;
        if self.depth == 0 && name == b"actions" {
            self.close_tag_start = Some(event_start);
        } else if self.depth == 1 && self.in_action && name == b"action" {
            self.in_action = false;
            let unique_id = self
                .current_unique_id
                .take()
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty());
            let remove_start = expand_leading_indent(xml, self.action_tag_start);
            self.actions.push(ParsedActionSpan {
                unique_id,
                remove_start,
                tag_start: self.action_tag_start,
                tag_end: event_end,
            });
        } else if self.depth == 2 && self.in_unique_id && name == b"unique-id" {
            self.in_unique_id = false;
        }
        Ok(())
    }
}

fn parse_uca_xml(xml: &str) -> CoreResult<ParsedUca> {
    let mut reader = Reader::from_str(xml);
    reader.config_mut().trim_text(false);
    let mut state = XmlWalkState::new();

    loop {
        let event_start = usize::try_from(reader.buffer_position()).unwrap_or(xml.len());
        let event = reader.read_event().map_err(|err| {
            CoreError::Validation(format!("invalid Thunar uca.xml syntax: {err}"))
        })?;
        let event_end = usize::try_from(reader.buffer_position()).unwrap_or(xml.len());

        match event {
            Event::Eof => break,
            Event::Start(e) => state.on_start(e.name().as_ref(), event_start)?,
            Event::Empty(e) if state.depth == 0 && e.name().as_ref() == b"actions" => {
                return Ok(ParsedUca::EmptyRoot {
                    empty_start: event_start,
                    empty_end: event_end,
                });
            }
            Event::Text(e) if state.in_unique_id => {
                let decoded = e
                    .decode()
                    .map_err(|err| CoreError::Validation(format!("invalid XML text: {err}")))?;
                if let Some(ref mut buf) = state.current_unique_id {
                    buf.push_str(&unescape_xml_text(&decoded));
                }
            }
            Event::GeneralRef(e) if state.in_unique_id => {
                let name = e
                    .decode()
                    .map_err(|err| CoreError::Validation(format!("invalid XML entity: {err}")))?;
                if let Some(ref mut buf) = state.current_unique_id {
                    buf.push_str(&resolve_xml_entity(&name));
                }
            }
            Event::End(e) => state.on_end(xml, e.name().as_ref(), event_start, event_end)?,
            _ => {}
        }
    }

    if !state.saw_root {
        return Err(CoreError::Validation(
            "Thunar uca.xml is missing <actions> root element".to_owned(),
        ));
    }
    let Some(close_tag_start) = state.close_tag_start else {
        return Err(CoreError::Validation(
            "Thunar uca.xml is missing closing </actions> tag".to_owned(),
        ));
    };

    Ok(ParsedUca::Normal {
        actions: state.actions,
        close_tag_start,
    })
}

fn apply_install(
    xml: &str,
    ordered_ids: &[&'static str],
    desired: &BTreeMap<&'static str, String>,
) -> CoreResult<(String, usize)> {
    let parsed = parse_uca_xml(xml)?;
    let (actions, close_tag_start) = match parsed {
        ParsedUca::EmptyRoot {
            empty_start,
            empty_end,
        } => {
            let mut block = String::from("<actions>\n");
            for id in ordered_ids {
                block.push_str(&desired[id]);
                block.push('\n');
            }
            block.push_str("</actions>");
            let mut out = String::with_capacity(xml.len() + block.len());
            out.push_str(&xml[..empty_start]);
            out.push_str(&block);
            out.push_str(&xml[empty_end..]);
            return Ok((out, ordered_ids.len()));
        }
        ParsedUca::Normal {
            actions,
            close_tag_start,
        } => (actions, close_tag_start),
    };

    let mut seen = BTreeSet::new();
    let mut edits: Vec<(usize, usize, String)> = Vec::new();
    let mut changed = 0_usize;

    for action in &actions {
        let Some(ref id) = action.unique_id else {
            continue;
        };
        let Some(desired_block) = desired.get(id.as_str()) else {
            continue;
        };
        if seen.insert(id.clone()) {
            let current_slice = &xml[action.tag_start..action.tag_end];
            if current_slice != desired_block.as_str() {
                edits.push((action.tag_start, action.tag_end, desired_block.clone()));
                changed += 1;
            }
        } else {
            // Remove duplicate entry with identical casier-* unique-id.
            let end = consume_trailing_newline(xml, action.tag_end);
            edits.push((action.remove_start, end, String::new()));
            changed += 1;
        }
    }

    let mut missing = String::new();
    for id in ordered_ids {
        if !seen.contains(*id) {
            missing.push_str(&desired[id]);
            missing.push('\n');
            changed += 1;
        }
    }

    let mut out = apply_edits(xml, &edits, close_tag_start, &missing);
    if !out.ends_with('\n') {
        out.push('\n');
    }
    Ok((out, changed))
}

fn apply_uninstall(xml: &str) -> CoreResult<(String, usize)> {
    let parsed = parse_uca_xml(xml)?;
    let (actions, close_tag_start) = match parsed {
        ParsedUca::EmptyRoot { .. } => return Ok((xml.to_owned(), 0)),
        ParsedUca::Normal {
            actions,
            close_tag_start,
        } => (actions, close_tag_start),
    };

    let mut edits = Vec::new();
    let mut changed = 0_usize;
    for action in &actions {
        if action
            .unique_id
            .as_deref()
            .is_some_and(|id| id.starts_with(CASIER_ACTION_PREFIX))
        {
            let end = consume_trailing_newline(xml, action.tag_end);
            edits.push((action.remove_start, end, String::new()));
            changed += 1;
        }
    }

    if changed == 0 {
        return Ok((xml.to_owned(), 0));
    }
    let out = apply_edits(xml, &edits, close_tag_start, "");
    Ok((out, changed))
}

fn apply_edits(
    src: &str,
    edits: &[(usize, usize, String)],
    insert_pos: usize,
    insert_text: &str,
) -> String {
    let mut sorted = edits.to_vec();
    sorted.sort_by_key(|(start, _, _)| *start);

    let mut out = String::with_capacity(src.len() + insert_text.len() + 64);
    let mut cursor = 0_usize;
    let mut inserted = false;

    for (start, end, replacement) in sorted {
        if !inserted && insert_pos <= start {
            out.push_str(&src[cursor..insert_pos]);
            ensure_insertion_prefix(&mut out, insert_text);
            cursor = insert_pos;
            inserted = true;
        }
        out.push_str(&src[cursor..start]);
        out.push_str(&replacement);
        cursor = end;
    }

    if !inserted {
        out.push_str(&src[cursor..insert_pos]);
        ensure_insertion_prefix(&mut out, insert_text);
        cursor = insert_pos;
    }
    out.push_str(&src[cursor..]);
    out
}

fn ensure_insertion_prefix(out: &mut String, insert_text: &str) {
    if insert_text.is_empty() {
        return;
    }
    if !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }
    out.push_str(insert_text);
}

fn expand_leading_indent(xml: &str, tag_start: usize) -> usize {
    let bytes = xml.as_bytes();
    let mut idx = tag_start;
    while idx > 0 && matches!(bytes[idx - 1], b' ' | b'\t') {
        idx -= 1;
    }
    idx
}

fn consume_trailing_newline(xml: &str, tag_end: usize) -> usize {
    let bytes = xml.as_bytes();
    if tag_end < bytes.len() && bytes[tag_end] == b'\n' {
        tag_end + 1
    } else if tag_end + 1 < bytes.len() && bytes[tag_end] == b'\r' && bytes[tag_end + 1] == b'\n' {
        tag_end + 2
    } else {
        tag_end
    }
}

fn render_action_block(spec: &ActionSpec, casier_bin: &str) -> String {
    let cmd = format!(
        "{} {}",
        shell_quote_if_needed(casier_bin),
        spec.command_args
    );
    let mut out = String::new();
    out.push_str("<action>\n");
    out.push_str("\t<icon>");
    out.push_str(&escape_xml(spec.icon));
    out.push_str("</icon>\n");
    out.push_str("\t<name>");
    out.push_str(&escape_xml(spec.name));
    out.push_str("</name>\n");
    out.push_str("\t<submenu></submenu>\n");
    out.push_str("\t<unique-id>");
    out.push_str(&escape_xml(spec.unique_id));
    out.push_str("</unique-id>\n");
    out.push_str("\t<command>");
    out.push_str(&escape_xml(&cmd));
    out.push_str("</command>\n");
    out.push_str("\t<description>");
    out.push_str(&escape_xml(spec.description));
    out.push_str("</description>\n");
    out.push_str("\t<range>*</range>\n");
    out.push_str("\t<patterns>*</patterns>\n");
    if spec.include_other {
        out.push_str("\t<other-files/>\n");
    }
    out.push_str("\t<audio-files/>\n");
    out.push_str("\t<image-files/>\n");
    if spec.include_text {
        out.push_str("\t<text-files/>\n");
    }
    out.push_str("\t<video-files/>\n");
    out.push_str("</action>");
    out
}

fn shell_quote_if_needed(arg: &str) -> String {
    let is_safe = !arg.is_empty()
        && arg
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'/' | b'-' | b'_' | b'.' | b'+'));
    if is_safe {
        return arg.to_owned();
    }
    let escaped = arg.replace('\'', "'\\''");
    format!("'{escaped}'")
}

/// Escapes XML special characters (`&`, `<`, `>`, `"`, `'`).
#[must_use]
pub fn escape_xml(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            other => out.push(other),
        }
    }
    out
}

fn unescape_xml_text(input: &str) -> String {
    input
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&amp;", "&")
}

fn resolve_xml_entity(entity: &str) -> String {
    match entity {
        "amp" => "&".to_owned(),
        "lt" => "<".to_owned(),
        "gt" => ">".to_owned(),
        "quot" => "\"".to_owned(),
        "apos" => "'".to_owned(),
        other if other.starts_with("#x") || other.starts_with("#X") => {
            u32::from_str_radix(&other[2..], 16)
                .ok()
                .and_then(char::from_u32)
                .map_or_else(|| format!("&{other};"), |c| c.to_string())
        }
        other if other.starts_with('#') => other[1..]
            .parse::<u32>()
            .ok()
            .and_then(char::from_u32)
            .map_or_else(|| format!("&{other};"), |c| c.to_string()),
        other => format!("&{other};"),
    }
}

fn create_timestamped_backup(resolved_path: &Path) -> CoreResult<PathBuf> {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let file_name = resolved_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("uca.xml");

    let mut attempt = 0_u32;
    let backup_path = loop {
        let candidate_name = if attempt == 0 {
            format!("{file_name}.bak.{ts}")
        } else {
            format!("{file_name}.bak.{ts}.{attempt}")
        };
        let candidate = resolved_path.with_file_name(candidate_name);
        if !candidate.exists() {
            break candidate;
        }
        attempt += 1;
    };

    std::fs::copy(resolved_path, &backup_path)?;
    Ok(backup_path)
}

fn write_file_atomic(parent: &Path, dest: &Path, bytes: &[u8]) -> CoreResult<()> {
    let mut tmp = NamedTempFile::new_in(parent)?;
    tmp.write_all(bytes)?;
    tmp.as_file().sync_all()?;
    tmp.persist(dest).map_err(|err| CoreError::Io(err.error))?;
    if let Ok(dir) = File::open(parent) {
        let _ = dir.sync_all();
    }
    Ok(())
}
