//! Pure Swiss-minimalist monospace formatting helpers for `casier` CLI output.

use std::fmt::Write as _;

use casier_core::desktop::reveal::RevealOutcome;
use casier_protocol::{
    DoctorReport, DoctorStatus, DryRunResponse, GpuActionResponse, GpuTelemetry, InboxResponse,
    IngestResponse, ItemDetail, ItemSummary, ListItemsResponse, ModelStatusResponse, MoveResponse,
    PinResponse, SearchResponse, SseEvent, StatusResponse, ThunarActionResult, UndoResponse,
};
use uuid::Uuid;

/// Formats `GET /v1/status` output as clean key-value rows.
pub fn format_status(status: &StatusResponse) -> String {
    let mut out = String::new();
    let mode = if status.dry_run { "dry-run" } else { "active" };
    let watcher = if status.watcher_active {
        "active"
    } else {
        "inactive"
    };
    let _ = writeln!(out, "casierd  {}", status.version);
    let _ = writeln!(out, "mode     {mode}");
    let _ = writeln!(out, "watcher  {watcher}");
    let _ = writeln!(out, "uptime   {}", format_duration(status.uptime_secs));
    let _ = writeln!(
        out,
        "items    total={}  cooling={}  needs_review={}",
        status.total_items, status.cooling_items, status.needs_review_items
    );
    let _ = writeln!(
        out,
        "jobs     queued={}  running={}  failed={}",
        status.queued_jobs, status.running_jobs, status.failed_jobs
    );

    if let Some(ref cpu) = status.cpu_ai {
        let visual = if cpu.visual_loaded {
            "loaded"
        } else {
            "unloaded"
        };
        let text = if cpu.text_loaded {
            "loaded"
        } else {
            "unloaded"
        };
        let _ = writeln!(
            out,
            "cpu_ai   visual={visual} ({} vec)  text={text} ({} vec)",
            cpu.visual_vectors, cpu.text_vectors
        );
    }

    out.push_str(&format_gpu_status(&status.gpu));
    out
}

/// Formats detailed GPU and NVML telemetry for `casier gpu status` and `casier status`.
pub fn format_gpu_status(gpu: &GpuTelemetry) -> String {
    let mut out = String::new();
    let vram = match (gpu.free_vram_mib, gpu.total_vram_mib) {
        (Some(free), Some(total)) => format!("{free}/{total} MiB free"),
        (Some(free), None) => format!("{free} MiB free"),
        _ => "-".to_owned(),
    };
    let util = match (gpu.util_instant_pct, gpu.util_avg_pct) {
        (Some(inst), Some(avg)) => {
            format!("{inst}% inst / {avg:.1}% avg ({}s)", gpu.util_window_secs)
        }
        (Some(inst), None) => format!("{inst}% inst"),
        (None, Some(avg)) => format!("{avg:.1}% avg ({}s)", gpu.util_window_secs),
        (None, None) => "-".to_owned(),
    };
    let _ = writeln!(
        out,
        "gpu      {}  profile={}  vram={}  util={}  preemptions={}",
        gpu.state, gpu.active_profile, vram, util, gpu.preemptions
    );
    if let Some(ref device) = gpu.device_name {
        let _ = writeln!(out, "device   {device}");
    }
    if let Some(ref model) = gpu.loaded_model {
        let _ = writeln!(out, "model    {model}");
    }
    if let Some(pid) = gpu.child_pid {
        let _ = writeln!(out, "pid      {pid}");
    }
    if let Some(ref blocker) = gpu.blocked_by_process {
        let _ = writeln!(out, "blocked  {blocker}");
    }
    out.trim_end().to_owned()
}

/// Formats `POST /v1/gpu/drain` and `POST /v1/gpu/evict` responses.
pub fn format_gpu_action(action: &GpuActionResponse) -> String {
    format!("gpu      {}  {}", action.state, action.message)
}

/// Formats `GET /v1/search` hits as an aligned monospace table.
pub fn format_search(resp: &SearchResponse) -> String {
    if resp.hits.is_empty() {
        return format!("No hits for {:?} ({} ms).", resp.query, resp.took_ms);
    }

    let mut out = String::new();
    out.push_str("ID        SCORE  STATUS       CATEGORY           SRC            TITLE\n");
    for hit in &resp.hits {
        let sources = hit
            .sources
            .iter()
            .copied()
            .map(casier_protocol::SearchMatchSource::as_str)
            .collect::<Vec<_>>()
            .join("+");
        let category = hit.item.category_slug.as_deref().unwrap_or("-");
        let title = truncate_chars(&hit.item.title, 48);
        let _ = writeln!(
            out,
            "{:<8} {:>6.3}  {:<12} {:<18} {:<14} {}",
            short_uuid(hit.item.id),
            hit.score,
            hit.item.status.as_str(),
            truncate_chars(category, 18),
            truncate_chars(&sources, 14),
            title
        );
        if let Some(ref snippet) = hit.snippet {
            let trimmed = snippet.trim();
            if !trimmed.is_empty() {
                let _ = writeln!(out, "         {}", truncate_chars(trimmed, 80));
            }
        }
    }
    let _ = write!(
        out,
        "{} hit(s)  mode={}  took={}ms",
        resp.total_returned,
        resp.mode.as_str(),
        resp.took_ms
    );
    if let Some(ref cursor) = resp.next_cursor {
        let _ = write!(out, "  next={cursor}");
    }
    out
}

/// Formats `GET /v1/items` as an aligned monospace table.
pub fn format_item_list(resp: &ListItemsResponse) -> String {
    if resp.items.is_empty() {
        return "No items.".to_owned();
    }

    let mut out = String::new();
    append_item_table(&mut out, &resp.items);
    let _ = write!(out, "{} item(s)", resp.items.len());
    if let Some(ref cursor) = resp.next_cursor {
        let _ = write!(out, "  next={cursor}");
    }
    out
}

/// Formats `casier review` combining `cooling` and `needs_review` lists.
pub fn format_review(cooling: &[ItemSummary], needs_review: &[ItemSummary]) -> String {
    if cooling.is_empty() && needs_review.is_empty() {
        return "Review queue is empty.".to_owned();
    }

    let mut out = String::new();
    if !needs_review.is_empty() {
        let _ = writeln!(out, "needs_review ({})", needs_review.len());
        append_item_table(&mut out, needs_review);
        if !cooling.is_empty() {
            out.push('\n');
        }
    }
    if !cooling.is_empty() {
        let _ = writeln!(out, "cooling ({})", cooling.len());
        append_item_table(&mut out, cooling);
    }
    out.trim_end().to_owned()
}

/// Formats `GET /v1/items/{id}` with provenance, tags, vectors, relations, and ledger history.
pub fn format_item_detail(detail: &ItemDetail) -> String {
    let item = &detail.item;
    let mut out = String::new();
    let _ = writeln!(out, "id         {}", item.id);
    let _ = writeln!(out, "kind       {}", item.kind.as_str());
    let _ = writeln!(out, "status     {}", item.status.as_str());
    let _ = writeln!(out, "title      {}", item.title);
    let _ = writeln!(
        out,
        "category   {}",
        item.category_slug.as_deref().unwrap_or("-")
    );
    let _ = writeln!(out, "pinned     {}", if item.pinned { "yes" } else { "no" });
    if let Some(conf) = item.ai_confidence {
        let _ = writeln!(out, "confidence {conf:.3}");
    }
    if let Some(ref domain) = item.origin_domain {
        let _ = writeln!(out, "domain     {domain}");
    }
    if let Some(ref origin) = item.origin_url {
        let _ = writeln!(out, "origin     {origin}");
    }
    if let Some(ref referrer) = item.referrer_url {
        let _ = writeln!(out, "referrer   {referrer}");
    }
    if let Some(ref mirror) = item.mirror_md_path {
        let _ = writeln!(out, "mirror     {mirror}");
    }
    let _ = writeln!(
        out,
        "timestamps created={}  updated={}",
        item.created_at, item.updated_at
    );

    if let Some(ref file) = detail.file {
        append_file_section(&mut out, file);
    }

    if let Some(ref event) = detail.event {
        append_event_section(&mut out, event);
    }

    append_detail_extras(&mut out, detail);
    out.trim_end().to_owned()
}

fn append_file_section(out: &mut String, file: &casier_protocol::FileEntry) {
    let _ = writeln!(out, "\nfile");
    let _ = writeln!(out, "  original {}", file.original_filename);
    if let Some(ref suggested) = file.suggested_filename {
        let _ = writeln!(out, "  suggest  {suggested}");
    }
    let _ = writeln!(out, "  path     {}", file.current_path);
    if let Some(ref symlink) = file.recent_symlink_path {
        let _ = writeln!(out, "  recent   {symlink}");
    }
    let _ = writeln!(
        out,
        "  meta     mime={}  size={}B  ext={}",
        file.mime_type.as_deref().unwrap_or("-"),
        file.size_bytes,
        file.ext.as_deref().unwrap_or("-")
    );
    if let Some(ref blake3) = file.blake3 {
        let _ = writeln!(out, "  blake3   {blake3}");
    }
    if let Some(ref phash) = file.phash {
        let _ = writeln!(out, "  phash    {phash}");
    }
    if let (Some(dev), Some(ino)) = (file.dev_id, file.inode) {
        let _ = writeln!(out, "  inode    {dev}:{ino}");
    }
    if let Some(cooling_until) = file.cooling_until {
        let _ = writeln!(out, "  cooling  until={cooling_until}");
    }
    if let Some(archived_at) = file.archived_at {
        let _ = writeln!(out, "  archived at={archived_at}");
    }
}

fn append_event_section(out: &mut String, event: &casier_protocol::EventEntry) {
    let _ = writeln!(out, "\nevent");
    let _ = writeln!(out, "  start    {} ({})", event.dtstart_utc, event.timezone);
    if let Some(end) = event.dtend_utc {
        let _ = writeln!(out, "  end      {end}");
    }
    let _ = writeln!(
        out,
        "  all_day  {}",
        if event.all_day { "yes" } else { "no" }
    );
    if let Some(ref loc) = event.location {
        let _ = writeln!(out, "  location {loc}");
    }
    if let Some(ref ics) = event.ics_path {
        let _ = writeln!(out, "  ics      {ics}");
    }
}

fn append_detail_extras(out: &mut String, detail: &ItemDetail) {
    if !detail.tags.is_empty() {
        let formatted_tags = detail
            .tags
            .iter()
            .map(|t| format!("{}({})", t.slug, t.source.as_str()))
            .collect::<Vec<_>>()
            .join(", ");
        let _ = writeln!(out, "\ntags       {formatted_tags}");
    }

    if !detail.item.summary.trim().is_empty() {
        let _ = writeln!(out, "\nsummary\n  {}", detail.item.summary.trim());
    }

    if !detail.vectors.is_empty() {
        let _ = writeln!(out, "\nvectors ({})", detail.vectors.len());
        for vec_meta in &detail.vectors {
            let _ = writeln!(
                out,
                "  {:<16} sub={}  dims={}  model={}",
                vec_meta.space.as_str(),
                vec_meta.sub_index,
                vec_meta.dims,
                vec_meta.model_id
            );
        }
    }

    if !detail.relations.is_empty() {
        let _ = writeln!(out, "\nrelations ({})", detail.relations.len());
        for rel in &detail.relations {
            let _ = writeln!(
                out,
                "  {:<14} {}  score={:.3}",
                rel.relation.as_str(),
                short_uuid(rel.dst_item_id),
                rel.score
            );
        }
    }

    if !detail.ledger_ops.is_empty() {
        let _ = writeln!(out, "\nledger ({})", detail.ledger_ops.len());
        for op in &detail.ledger_ops {
            let state = if op.undone_at.is_some() {
                "undone"
            } else {
                "active"
            };
            let _ = writeln!(
                out,
                "  {:<8} {:<15} {:<6} {} -> {}",
                short_uuid(op.batch_id),
                op.op_kind.as_str(),
                state,
                op.src_path.as_deref().unwrap_or("-"),
                op.dst_path.as_deref().unwrap_or("-")
            );
        }
    }
}

/// Formats `POST /v1/inbox` output including mirror, `.ics`, related items, and warnings.
pub fn format_inbox_response(resp: &InboxResponse) -> String {
    let item = &resp.item.item;
    let mut out = String::new();
    let _ = writeln!(
        out,
        "added    id={}  kind={}  title={}",
        item.id,
        item.kind.as_str(),
        item.title
    );
    if !resp.item.tags.is_empty() {
        let tags = resp
            .item
            .tags
            .iter()
            .map(|t| t.slug.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        let _ = writeln!(out, "tags     {tags}");
    }
    if let Some(ref mirror) = item.mirror_md_path {
        let _ = writeln!(out, "mirror   {mirror}");
    }
    if let Some(ref ics_path) = resp.event_exported {
        let _ = writeln!(out, "ics      {}", ics_path.display());
    }
    if !resp.related.is_empty() {
        let _ = writeln!(out, "\nrelated ({})", resp.related.len());
        for rel in &resp.related {
            let domain = rel.origin_domain.as_deref().unwrap_or("-");
            let _ = writeln!(
                out,
                "  {:<8} {:>6.3}  {:<6} {:<20} {}",
                short_uuid(rel.item_id),
                rel.score,
                rel.kind.as_str(),
                truncate_chars(domain, 20),
                truncate_chars(&rel.title, 48)
            );
        }
    }
    if !resp.warnings.is_empty() {
        let _ = writeln!(out, "\nwarnings ({})", resp.warnings.len());
        for warning in &resp.warnings {
            let _ = writeln!(out, "  - {warning}");
        }
    }
    out.trim_end().to_owned()
}

/// Formats `POST /v1/ingest` output.
pub fn format_ingest(resp: &IngestResponse) -> String {
    let mut out = String::new();
    let mode = if resp.dry_run { "dry-run" } else { "ingested" };
    let _ = writeln!(
        out,
        "{mode}  id={}  status={}  category={}",
        resp.item.item.id,
        resp.item.item.status.as_str(),
        resp.item.item.category_slug.as_deref().unwrap_or("-")
    );
    if let Some(ref file) = resp.item.file {
        let _ = writeln!(out, "path      {}", file.current_path);
    }
    if let Some(dup_id) = resp.duplicate_of {
        let _ = writeln!(out, "duplicate of={dup_id}");
    }
    out.trim_end().to_owned()
}

/// Formats `GET /v1/dry-run` output.
pub fn format_dry_run(resp: &DryRunResponse) -> String {
    if resp.actions.is_empty() {
        return "No pending actions.".to_owned();
    }

    let mut out = String::new();
    out.push_str("ID       ACTION          SOURCE                               DESTINATION\n");
    for action in &resp.actions {
        let id = action.item_id.map_or_else(|| "-".to_owned(), short_uuid);
        let src = truncate_chars(&action.src_path.display().to_string(), 36);
        let dst = action.dst_path.display().to_string();
        let _ = writeln!(
            out,
            "{:<8} {:<15} {:<36} {}",
            id,
            action.action.as_str(),
            src,
            dst
        );
        let _ = writeln!(out, "         reason: {}", action.reason);
        if !action.sidecars.is_empty() {
            let sidecars = action
                .sidecars
                .iter()
                .map(|p| p.display().to_string())
                .collect::<Vec<_>>()
                .join(", ");
            let _ = writeln!(out, "         sidecars: {sidecars}");
        }
    }
    let _ = write!(out, "{} planned action(s)", resp.actions.len());
    out
}

/// Formats `POST /v1/items/{id}/move` output.
pub fn format_move(resp: &MoveResponse) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "moved    batch={}  id={}  category={}  ops={}",
        resp.batch_id,
        resp.item.item.id,
        resp.item.item.category_slug.as_deref().unwrap_or("-"),
        resp.moved.len()
    );
    for op in &resp.moved {
        let _ = writeln!(
            out,
            "  {:<15} {} -> {}",
            op.op_kind.as_str(),
            op.src_path.as_deref().unwrap_or("-"),
            op.dst_path.as_deref().unwrap_or("-")
        );
    }
    out.trim_end().to_owned()
}

/// Formats `POST /v1/items/{id}/pin` output.
pub fn format_pin(resp: &PinResponse) -> String {
    let state = if resp.pinned { "pinned" } else { "unpinned" };
    format!("{state}  id={}", resp.item_id)
}

/// Formats `POST /v1/undo` output.
pub fn format_undo(resp: &UndoResponse) -> String {
    let mut out = format!(
        "undone   batch={}  reverted_ops={}  items={}",
        resp.batch_id,
        resp.reverted_ops,
        resp.affected_items.len()
    );
    if !resp.affected_items.is_empty() {
        let ids = resp
            .affected_items
            .iter()
            .map(Uuid::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        let _ = write!(out, "\nitems    {ids}");
    }
    out
}

/// Formats a single [`SseEvent`] for `casier watch-events`.
pub fn format_sse_event(event: &SseEvent) -> String {
    match event {
        SseEvent::Connected { version } => format!("connected        version={version}"),
        SseEvent::ItemCreated { item_id, kind } => {
            format!("item_created     id={item_id}  kind={}", kind.as_str())
        }
        SseEvent::ItemUpdated { item_id, status } => {
            format!("item_updated     id={item_id}  status={}", status.as_str())
        }
        SseEvent::ItemDeleted { item_id } => format!("item_deleted     id={item_id}"),
        SseEvent::JobUpdated {
            job_id,
            item_id,
            kind,
            status,
        } => format!(
            "job_updated      job={job_id}  id={item_id}  kind={}  status={}",
            kind.as_str(),
            status.as_str()
        ),
        SseEvent::GpuStateChanged { telemetry } => format!(
            "gpu_state        state={}  profile={}  free_vram_mib={}",
            telemetry.state.as_str(),
            telemetry.active_profile,
            telemetry
                .free_vram_mib
                .map_or_else(|| "-".to_owned(), |v| v.to_string())
        ),
        SseEvent::LedgerExecuted {
            batch_id,
            ops_count,
        } => format!("ledger_executed  batch={batch_id}  ops={ops_count}"),
        SseEvent::LedgerUndone {
            batch_id,
            reverted_ops,
        } => format!("ledger_undone    batch={batch_id}  reverted_ops={reverted_ops}"),
        SseEvent::ConfigUpdated {
            active_profile,
            dry_run,
            locale,
        } => match locale {
            Some(loc) => format!("config_updated   profile={active_profile}  dry_run={dry_run}  locale={loc}"),
            None => format!("config_updated   profile={active_profile}  dry_run={dry_run}"),
        },
        SseEvent::Heartbeat { ts } => format!("heartbeat        ts={ts}"),
    }
}

/// Formats `POST /v1/retriage` (`casier retriage`) output.
pub fn format_retriage(resp: &casier_protocol::RetriageResponse) -> String {
    format!(
        "retriage enqueued={}  skipped_pinned={}",
        resp.enqueued, resp.skipped_pinned
    )
}

/// Formats `casier models list` output as an aligned monospace table.
pub fn format_models_status(resp: &ModelStatusResponse) -> String {
    if resp.models.is_empty() {
        return "No models configured.".to_owned();
    }

    let mut out = String::new();
    out.push_str("ID                         KIND   STATE      VERIFY           SIZE  FILE\n");
    for entry in &resp.models {
        let state = if entry.installed {
            "installed"
        } else {
            "missing"
        };
        let verify = if !entry.installed {
            "-"
        } else if entry.verified {
            "ok"
        } else if entry.expected_sha256.is_some() {
            "unverified"
        } else {
            "unpinned"
        };
        let size = format_model_size(entry.size_bytes, entry.size_hint_mib);
        let _ = writeln!(
            out,
            "{:<26} {:<6} {:<10} {:<10} {:>10}  {}",
            truncate_chars(&entry.id, 26),
            entry.kind.as_str(),
            state,
            verify,
            size,
            entry.filename
        );
    }
    let installed_count = resp.models.iter().filter(|m| m.installed).count();
    let _ = write!(
        out,
        "{installed_count}/{} model file(s) installed",
        resp.models.len()
    );
    out
}

/// Formats `casier doctor` output as an aligned Swiss monospace table.
pub fn format_doctor_report(report: &DoctorReport) -> String {
    let mut out = String::new();
    out.push_str("STATUS  CHECK             DETAIL\n");
    for check in &report.checks {
        let status = match check.status {
            DoctorStatus::Ok => "OK",
            DoctorStatus::Warn => "WARN",
            DoctorStatus::Fail => "FAIL",
        };
        let _ = writeln!(out, "{status:<6}  {:<16}  {}", check.name, check.detail);
        if let Some(ref hint) = check.hint {
            let trimmed = hint.trim();
            if !trimmed.is_empty() {
                let _ = writeln!(out, "                          hint: {trimmed}");
            }
        }
    }
    let _ = write!(
        out,
        "summary ok={}  warn={}  fail={}  exit={}",
        report.ok_count, report.warn_count, report.fail_count, report.exit_code
    );
    out
}

/// Formats `casier thunar install-actions` and `uninstall-actions` results.
pub fn format_thunar_result(result: &ThunarActionResult) -> String {
    let mut out = String::new();
    let mode_label = if result.dry_run {
        format!("dry-run {}", result.mode.as_str())
    } else {
        result.mode.as_str().to_owned()
    };
    let _ = writeln!(
        out,
        "thunar   {mode_label}  changed={}",
        result.actions_changed
    );
    let _ = writeln!(out, "path     {}", result.uca_path.display());
    if result.followed_symlink {
        let _ = writeln!(out, "target   {} (symlink)", result.resolved_path.display());
    }
    if let Some(ref backup) = result.backup_path {
        let _ = writeln!(out, "backup   {}", backup.display());
    }
    if let Some(ref preview) = result.xml_preview {
        out.push_str("\npreview\n");
        for line in preview.lines() {
            let _ = writeln!(out, "  {line}");
        }
    }
    out.trim_end().to_owned()
}

/// Formats `casier reveal` outcome cleanly (degrading gracefully when headless).
pub fn format_reveal_outcome(outcome: &RevealOutcome) -> String {
    match outcome {
        RevealOutcome::Shown { path, uri } => {
            format!("revealed path={}  uri={uri}", path.display())
        }
        RevealOutcome::Unavailable { path, reason } => {
            format!("{}\nreveal unavailable: {reason}", path.display())
        }
    }
}

pub fn format_model_size(size_bytes: Option<u64>, size_hint_mib: Option<u64>) -> String {
    if let Some(bytes) = size_bytes {
        if bytes >= 1_048_576 {
            #[allow(clippy::cast_precision_loss)]
            let mib = bytes as f64 / 1_048_576.0;
            return format!("{mib:.1} MiB");
        }
        if bytes >= 1024 {
            #[allow(clippy::cast_precision_loss)]
            let kib = bytes as f64 / 1024.0;
            return format!("{kib:.1} KiB");
        }
        return format!("{bytes} B");
    }
    if let Some(hint) = size_hint_mib {
        return format!("~{hint} MiB");
    }
    "-".to_owned()
}

fn append_item_table(out: &mut String, items: &[ItemSummary]) {
    out.push_str("ID       KIND   STATUS       CATEGORY           TAGS                 TITLE\n");
    for entry in items {
        let category = entry.item.category_slug.as_deref().unwrap_or("-");
        let tags = if entry.tags.is_empty() {
            "-".to_owned()
        } else {
            entry.tags.join(",")
        };
        let pin = if entry.item.pinned { "*" } else { "" };
        let title = format!("{pin}{}", entry.item.title);
        let _ = writeln!(
            out,
            "{:<8} {:<6} {:<12} {:<18} {:<20} {}",
            short_uuid(entry.item.id),
            entry.item.kind.as_str(),
            entry.item.status.as_str(),
            truncate_chars(category, 18),
            truncate_chars(&tags, 20),
            truncate_chars(&title, 44)
        );
    }
}

fn short_uuid(id: Uuid) -> String {
    let full = id.to_string();
    full.chars().take(8).collect()
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    let count = text.chars().count();
    if count <= max_chars {
        return text.to_owned();
    }
    if max_chars <= 3 {
        return text.chars().take(max_chars).collect();
    }
    let mut out: String = text.chars().take(max_chars - 3).collect();
    out.push_str("...");
    out
}

fn format_duration(total_secs: u64) -> String {
    let days = total_secs / 86_400;
    let hours = (total_secs % 86_400) / 3_600;
    let mins = (total_secs % 3_600) / 60;
    let secs = total_secs % 60;
    if days > 0 {
        format!("{days}d {hours:02}h {mins:02}m {secs:02}s")
    } else if hours > 0 {
        format!("{hours}h {mins:02}m {secs:02}s")
    } else if mins > 0 {
        format!("{mins}m {secs:02}s")
    } else {
        format!("{secs}s")
    }
}
