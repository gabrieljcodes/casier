//! Deterministic CPU PT-BR/EN event parser and strict RFC 5545 `.ics` writer.
//!
//! Runs entirely on CPU with zero GPU dependency so calendar captures return
//! immediately even while the local VLM is busy or preempted.

use std::io::Write;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

use casier_protocol::domain::{EventEntry, Item};
use chrono::{
    DateTime, Datelike, Duration, FixedOffset, Local, NaiveDate, NaiveDateTime, NaiveTime,
    TimeZone, Utc, Weekday,
};
use tempfile::NamedTempFile;
use uuid::Uuid;

use crate::error::CoreResult;
use crate::fs::guard::SelfWriteGuard;
use crate::fs::naming::validate_within_root;
use crate::inbox::mirror::sync_dir;

const RFC5545_MAX_OCTETS: usize = 75;
const DEFAULT_EVENT_DURATION_SECS: i64 = 3600;
const MAX_TITLE_CHARS: usize = 120;
const MAX_LOCATION_CHARS: usize = 80;

/// Structured event extracted deterministically from free-form PT-BR or EN text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedEvent {
    /// Derived event title.
    pub title: String,
    /// Start timestamp in Unix epoch seconds (UTC).
    pub dtstart_utc: i64,
    /// Optional end timestamp in Unix epoch seconds (UTC).
    pub dtend_utc: Option<i64>,
    /// IANA timezone name used to interpret local date/time tokens.
    pub timezone: String,
    /// `true` when only a date was present (`force_event = true`).
    pub all_day: bool,
    /// Optional location hint extracted conservatively.
    pub location: Option<String>,
}

/// Detects the host's local IANA timezone name, falling back to `"UTC"`.
#[must_use]
pub fn local_timezone_name() -> String {
    iana_time_zone::get_timezone().unwrap_or_else(|_| "UTC".to_owned())
}

/// Parses PT-BR and EN calendar cues deterministically on CPU.
///
/// Auto-detection (`force_event = false`) is conservative: returns `Some` only
/// when **both** a clear date/weekday cue and an explicit time cue are present.
/// When `force_event = true`, a date without a time produces an all-day event.
#[must_use]
pub fn detect_and_parse_event(
    text: &str,
    now_utc: DateTime<Utc>,
    tz_name: &str,
    force_event: bool,
) -> Option<ParsedEvent> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }

    let tz = if tz_name.trim().is_empty() {
        "UTC"
    } else {
        tz_name.trim()
    };
    let local_today = utc_to_local_date(now_utc, tz);
    let folded = fold_pt_ascii(&trimmed.to_lowercase());

    let parsed_date = parse_date_cue(&folded, local_today);
    let parsed_time = parse_time_cue(&folded);

    let (date, time_opt) = match (parsed_date, parsed_time) {
        (Some(d), Some(t)) => (d, Some(t)),
        (Some(d), None) if force_event => (d, None),
        _ => return None,
    };

    let (dtstart_utc, dtend_utc, all_day) = if let Some(time) = time_opt {
        let naive = NaiveDateTime::new(date, time);
        let start = local_naive_to_utc_secs(naive, tz);
        (start, Some(start + DEFAULT_EVENT_DURATION_SECS), false)
    } else {
        let start = NaiveDateTime::new(date, NaiveTime::MIN)
            .and_utc()
            .timestamp();
        let end = NaiveDateTime::new(date + Duration::days(1), NaiveTime::MIN)
            .and_utc()
            .timestamp();
        (start, Some(end), true)
    };

    let title = derive_event_title(trimmed);
    let location = extract_location_hint(trimmed);

    Some(ParsedEvent {
        title,
        dtstart_utc,
        dtend_utc,
        timezone: tz.to_owned(),
        all_day,
        location,
    })
}

/// Renders a strict RFC 5545 `VCALENDAR`/`VEVENT` payload:
/// - `\r\n` CRLF on every line
/// - `, ; \ \n` escaping in text values
/// - UTC `DTSTAMP`
/// - `VALUE=DATE` for `all_day` events
/// - UTF-8-safe line folding at `<= 75` octets (never splits multi-byte characters)
#[must_use]
pub fn render_ics(event: &EventEntry, item: &Item, now_utc: DateTime<Utc>) -> String {
    let mut raw_lines = vec![
        "BEGIN:VCALENDAR".to_owned(),
        "VERSION:2.0".to_owned(),
        "PRODID:-//casier//Chat-Inbox//EN".to_owned(),
        "CALSCALE:GREGORIAN".to_owned(),
        "BEGIN:VEVENT".to_owned(),
        format!("UID:{}@casier", item.id),
        format!("DTSTAMP:{}", format_ics_utc_datetime(now_utc)),
    ];

    if event.all_day {
        let start_dt =
            DateTime::<Utc>::from_timestamp(event.dtstart_utc, 0).unwrap_or(DateTime::UNIX_EPOCH);
        raw_lines.push(format!("DTSTART;VALUE=DATE:{}", start_dt.format("%Y%m%d")));
        let end_dt = event
            .dtend_utc
            .and_then(|ts| DateTime::<Utc>::from_timestamp(ts, 0))
            .unwrap_or_else(|| start_dt + Duration::days(1));
        raw_lines.push(format!("DTEND;VALUE=DATE:{}", end_dt.format("%Y%m%d")));
    } else {
        let start_dt =
            DateTime::<Utc>::from_timestamp(event.dtstart_utc, 0).unwrap_or(DateTime::UNIX_EPOCH);
        raw_lines.push(format!("DTSTART:{}", format_ics_utc_datetime(start_dt)));
        if let Some(end_ts) = event.dtend_utc
            && let Some(end_dt) = DateTime::<Utc>::from_timestamp(end_ts, 0)
        {
            raw_lines.push(format!("DTEND:{}", format_ics_utc_datetime(end_dt)));
        }
    }

    raw_lines.push(format!("SUMMARY:{}", escape_ics_text(&item.title)));

    let description = if item.body_text.trim().is_empty() {
        item.summary.trim()
    } else {
        item.body_text.trim()
    };
    if !description.is_empty() {
        raw_lines.push(format!("DESCRIPTION:{}", escape_ics_text(description)));
    }

    if let Some(location) = event.location.as_deref().filter(|s| !s.trim().is_empty()) {
        raw_lines.push(format!("LOCATION:{}", escape_ics_text(location.trim())));
    }

    if let Some(rrule) = event.rrule.as_deref().filter(|s| !s.trim().is_empty()) {
        let clean_rrule: String = rrule
            .trim()
            .chars()
            .filter(|c| !matches!(c, '\r' | '\n'))
            .collect();
        if !clean_rrule.is_empty() {
            raw_lines.push(format!("RRULE:{clean_rrule}"));
        }
    }

    raw_lines.push("END:VEVENT".to_owned());
    raw_lines.push("END:VCALENDAR".to_owned());

    let mut out = String::new();
    for line in raw_lines {
        out.push_str(&fold_ics_line(&line));
        out.push_str("\r\n");
    }
    out
}

/// Escapes RFC 5545 `TEXT` values (`\`, `;`, `,`, and newlines).
#[must_use]
pub fn escape_ics_text(raw: &str) -> String {
    let normalized = raw.replace("\r\n", "\n").replace('\r', "\n");
    let mut out = String::with_capacity(normalized.len());
    for ch in normalized.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            ';' => out.push_str("\\;"),
            ',' => out.push_str("\\,"),
            '\n' => out.push_str("\\n"),
            c if c.is_control() => {}
            c => out.push(c),
        }
    }
    out
}

/// Folds a single RFC 5545 content line at `<= 75` UTF-8 octets using `\r\n `
/// continuations without ever splitting inside a multi-byte UTF-8 sequence.
#[must_use]
pub fn fold_ics_line(line: &str) -> String {
    if line.len() <= RFC5545_MAX_OCTETS {
        return line.to_owned();
    }

    let mut out = String::with_capacity(line.len() + (line.len() / RFC5545_MAX_OCTETS) * 3);
    let mut cur_octets = 0_usize;
    for ch in line.chars() {
        let ch_len = ch.len_utf8();
        if cur_octets > 0 && cur_octets + ch_len > RFC5545_MAX_OCTETS {
            out.push_str("\r\n ");
            cur_octets = 1;
        }
        out.push(ch);
        cur_octets += ch_len;
    }
    out
}

/// Atomically writes `<events_dir>/<item_id>.ics` (`vdir` layout) via
/// `NamedTempFile` -> `sync_all()` -> `persist()` -> dir `sync_all()`,
/// validating root containment and suppressing watcher feedback via `SelfWriteGuard`.
pub fn write_ics_atomic(
    events_dir: &Path,
    item_id: Uuid,
    ics_content: &str,
    guard: &SelfWriteGuard,
) -> CoreResult<PathBuf> {
    std::fs::create_dir_all(events_dir)?;
    let dest = events_dir.join(format!("{item_id}.ics"));
    let safe_dest = validate_within_root(&dest, events_dir)?;

    let mut op = guard.begin_op([safe_dest.clone()], []);
    let mut tmp = NamedTempFile::new_in(events_dir)?;
    op.add_path(tmp.path());
    if let Ok(meta) = tmp.as_file().metadata() {
        op.add_dev_inode(meta.dev(), meta.ino());
    }

    tmp.write_all(ics_content.as_bytes())?;
    tmp.as_file().sync_all()?;

    let persisted = tmp.persist(&safe_dest).map_err(|err| err.error)?;
    if let Ok(meta) = persisted.metadata() {
        op.add_dev_inode(meta.dev(), meta.ino());
    }
    drop(persisted);
    sync_dir(events_dir)?;

    Ok(safe_dest)
}

fn format_ics_utc_datetime(dt: DateTime<Utc>) -> String {
    dt.format("%Y%m%dT%H%M%SZ").to_string()
}

fn fixed_offset_for_tz(tz_name: &str) -> Option<FixedOffset> {
    match tz_name {
        "UTC" | "Etc/UTC" | "GMT" => FixedOffset::east_opt(0),
        // Brazil abolished DST in 2019; fixed offsets keep offline tests deterministic.
        "America/Sao_Paulo"
        | "America/Fortaleza"
        | "America/Recife"
        | "America/Bahia"
        | "America/Belem"
        | "America/Maceio"
        | "America/Natal"
        | "America/Araguaina"
        | "America/Argentina/Buenos_Aires" => FixedOffset::west_opt(3 * 3600),
        "America/Manaus" | "America/Cuiaba" | "America/Porto_Velho" | "America/Boa_Vista" => {
            FixedOffset::west_opt(4 * 3600)
        }
        "America/Rio_Branco" => FixedOffset::west_opt(5 * 3600),
        "America/Noronha" => FixedOffset::west_opt(2 * 3600),
        _ => None,
    }
}

fn utc_to_local_date(now_utc: DateTime<Utc>, tz_name: &str) -> NaiveDate {
    if let Some(offset) = fixed_offset_for_tz(tz_name) {
        return now_utc.with_timezone(&offset).date_naive();
    }
    if iana_time_zone::get_timezone().ok().as_deref() == Some(tz_name) {
        return now_utc.with_timezone(&Local).date_naive();
    }
    now_utc.date_naive()
}

fn local_naive_to_utc_secs(naive: NaiveDateTime, tz_name: &str) -> i64 {
    if let Some(offset) = fixed_offset_for_tz(tz_name)
        && let Some(dt) = offset.from_local_datetime(&naive).earliest()
    {
        return dt.with_timezone(&Utc).timestamp();
    }
    if iana_time_zone::get_timezone().ok().as_deref() == Some(tz_name)
        && let Some(dt) = Local.from_local_datetime(&naive).earliest()
    {
        return dt.with_timezone(&Utc).timestamp();
    }
    naive.and_utc().timestamp()
}

fn fold_pt_ascii(s: &str) -> String {
    s.chars()
        .map(|ch| match ch {
            'á' | 'à' | 'ã' | 'â' | 'ä' => 'a',
            'é' | 'è' | 'ê' | 'ë' => 'e',
            'í' | 'ì' | 'î' | 'ï' => 'i',
            'ó' | 'ò' | 'õ' | 'ô' | 'ö' => 'o',
            'ú' | 'ù' | 'û' | 'ü' => 'u',
            'ç' => 'c',
            other => other,
        })
        .collect()
}

fn parse_date_cue(folded: &str, today: NaiveDate) -> Option<NaiveDate> {
    // 1. Explicit ISO YYYY-MM-DD
    if let Some(date) = parse_iso_date(folded) {
        return Some(date);
    }
    // 2. Numeric DD/MM/YYYY or DD/MM
    if let Some(date) = parse_slash_date(folded, today) {
        return Some(date);
    }
    // 3. PT-BR named month ("25 de dezembro", "5 de jan de 2027")
    if let Some(date) = parse_pt_named_date(folded, today) {
        return Some(date);
    }
    // 4. EN named month ("Dec 25", "December 25, 2027", "25 December")
    if let Some(date) = parse_en_named_date(folded, today) {
        return Some(date);
    }
    // 5. Relative words (longer phrases first)
    if contains_phrase(folded, "depois de amanha") || contains_phrase(folded, "day after tomorrow")
    {
        return Some(today + Duration::days(2));
    }
    if contains_word(folded, "amanha") || contains_word(folded, "tomorrow") {
        return Some(today + Duration::days(1));
    }
    if contains_word(folded, "hoje") || contains_word(folded, "today") {
        return Some(today);
    }
    // 6. Weekdays PT-BR and EN
    parse_weekday_date(folded, today)
}

fn parse_iso_date(s: &str) -> Option<NaiveDate> {
    let bytes = s.as_bytes();
    if bytes.len() < 10 {
        return None;
    }
    for i in 0..=bytes.len() - 10 {
        if i > 0 && bytes[i - 1].is_ascii_alphanumeric() {
            continue;
        }
        if i + 10 < bytes.len() && bytes[i + 10].is_ascii_alphanumeric() {
            continue;
        }
        let slice = &bytes[i..i + 10];
        if slice[4] == b'-'
            && slice[7] == b'-'
            && slice[0..4].iter().all(u8::is_ascii_digit)
            && slice[5..7].iter().all(u8::is_ascii_digit)
            && slice[8..10].iter().all(u8::is_ascii_digit)
        {
            let year = std::str::from_utf8(&slice[0..4])
                .ok()?
                .parse::<i32>()
                .ok()?;
            let month = std::str::from_utf8(&slice[5..7])
                .ok()?
                .parse::<u32>()
                .ok()?;
            let day = std::str::from_utf8(&slice[8..10])
                .ok()?
                .parse::<u32>()
                .ok()?;
            if let Some(date) = NaiveDate::from_ymd_opt(year, month, day) {
                return Some(date);
            }
        }
    }
    None
}

fn parse_slash_date(s: &str, today: NaiveDate) -> Option<NaiveDate> {
    for raw_tok in s.split(|c: char| !c.is_ascii_digit() && c != '/') {
        if raw_tok.is_empty() || !raw_tok.contains('/') {
            continue;
        }
        let parts: Vec<&str> = raw_tok.split('/').collect();
        if parts.len() == 3 {
            let day = parts[0].parse::<u32>().ok()?;
            let month = parts[1].parse::<u32>().ok()?;
            let year_raw = parts[2].parse::<i32>().ok()?;
            let year = if parts[2].len() == 2 {
                2000 + year_raw
            } else {
                year_raw
            };
            if let Some(date) = NaiveDate::from_ymd_opt(year, month, day) {
                return Some(date);
            }
        } else if parts.len() == 2 && !parts[0].is_empty() && !parts[1].is_empty() {
            let Ok(day) = parts[0].parse::<u32>() else {
                continue;
            };
            let Ok(month) = parts[1].parse::<u32>() else {
                continue;
            };
            if (1..=12).contains(&month)
                && (1..=31).contains(&day)
                && let Some(date) = resolve_month_day(today, month, day, None)
            {
                return Some(date);
            }
        }
    }
    None
}

fn parse_pt_named_date(s: &str, today: NaiveDate) -> Option<NaiveDate> {
    let tokens: Vec<&str> = s
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| !t.is_empty())
        .collect();
    for win in tokens.windows(3) {
        if win[1] != "de" {
            continue;
        }
        let Ok(day) = win[0].parse::<u32>() else {
            continue;
        };
        let Some(month) = month_from_pt(win[2]) else {
            continue;
        };
        if let Some(date) = resolve_month_day(today, month, day, None) {
            return Some(date);
        }
    }
    None
}

fn parse_en_named_date(s: &str, today: NaiveDate) -> Option<NaiveDate> {
    let tokens: Vec<&str> = s
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| !t.is_empty())
        .collect();
    for i in 0..tokens.len() {
        // "Dec 25" or "December 25 2027"
        if let Some(month) = month_from_en(tokens[i])
            && let Some(day_tok) = tokens.get(i + 1)
            && let Ok(day) = strip_ordinal_suffix(day_tok).parse::<u32>()
        {
            let year = tokens
                .get(i + 2)
                .filter(|t| t.len() == 4)
                .and_then(|t| t.parse::<i32>().ok());
            if let Some(date) = resolve_month_day(today, month, day, year) {
                return Some(date);
            }
        }
        // "25 December" or "25 Dec 2027"
        if let Ok(day) = strip_ordinal_suffix(tokens[i]).parse::<u32>()
            && let Some(month_tok) = tokens.get(i + 1)
            && let Some(month) = month_from_en(month_tok)
        {
            let year = tokens
                .get(i + 2)
                .filter(|t| t.len() == 4)
                .and_then(|t| t.parse::<i32>().ok());
            if let Some(date) = resolve_month_day(today, month, day, year) {
                return Some(date);
            }
        }
    }
    None
}

fn strip_ordinal_suffix(tok: &str) -> &str {
    for suffix in ["st", "nd", "rd", "th"] {
        if let Some(stripped) = tok.strip_suffix(suffix)
            && !stripped.is_empty()
            && stripped.bytes().all(|b| b.is_ascii_digit())
        {
            return stripped;
        }
    }
    tok
}

fn resolve_month_day(
    today: NaiveDate,
    month: u32,
    day: u32,
    explicit_year: Option<i32>,
) -> Option<NaiveDate> {
    if let Some(year) = explicit_year {
        return NaiveDate::from_ymd_opt(year, month, day);
    }
    let this_year = NaiveDate::from_ymd_opt(today.year(), month, day)?;
    if this_year >= today {
        Some(this_year)
    } else {
        NaiveDate::from_ymd_opt(today.year() + 1, month, day)
    }
}

fn month_from_pt(tok: &str) -> Option<u32> {
    match tok {
        "jan" | "janeiro" => Some(1),
        "fev" | "fevereiro" => Some(2),
        "mar" | "marco" => Some(3),
        "abr" | "abril" => Some(4),
        "mai" | "maio" => Some(5),
        "jun" | "junho" => Some(6),
        "jul" | "julho" => Some(7),
        "ago" | "agosto" => Some(8),
        "set" | "setembro" => Some(9),
        "out" | "outubro" => Some(10),
        "nov" | "novembro" => Some(11),
        "dez" | "dezembro" => Some(12),
        _ => None,
    }
}

fn month_from_en(tok: &str) -> Option<u32> {
    match tok {
        "jan" | "january" => Some(1),
        "feb" | "february" => Some(2),
        "mar" | "march" => Some(3),
        "apr" | "april" => Some(4),
        "may" => Some(5),
        "jun" | "june" => Some(6),
        "jul" | "july" => Some(7),
        "aug" | "august" => Some(8),
        "sep" | "sept" | "september" => Some(9),
        "oct" | "october" => Some(10),
        "nov" | "november" => Some(11),
        "dec" | "december" => Some(12),
        _ => None,
    }
}

fn parse_weekday_date(s: &str, today: NaiveDate) -> Option<NaiveDate> {
    let tokens: Vec<&str> = s
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '-')
        .filter(|t| !t.is_empty())
        .collect();
    for (idx, tok) in tokens.iter().enumerate() {
        let base = tok.strip_suffix("-feira").unwrap_or(tok);
        let Some(target) = weekday_from_token(base) else {
            continue;
        };
        let cur_num = i64::from(today.weekday().num_days_from_monday());
        let tgt_num = i64::from(target.num_days_from_monday());
        let mut delta = (tgt_num - cur_num).rem_euclid(7);
        if delta == 0 {
            delta = 7;
        }
        let _ = idx;
        return Some(today + Duration::days(delta));
    }
    None
}

fn weekday_from_token(tok: &str) -> Option<Weekday> {
    match tok {
        "segunda" | "monday" | "mon" => Some(Weekday::Mon),
        "terca" | "tuesday" | "tue" => Some(Weekday::Tue),
        "quarta" | "wednesday" | "wed" => Some(Weekday::Wed),
        "quinta" | "thursday" | "thu" => Some(Weekday::Thu),
        "sexta" | "friday" | "fri" => Some(Weekday::Fri),
        "sabado" | "saturday" | "sat" => Some(Weekday::Sat),
        "domingo" | "sunday" | "sun" => Some(Weekday::Sun),
        _ => None,
    }
}

fn parse_time_cue(folded: &str) -> Option<NaiveTime> {
    let tokens: Vec<&str> = folded
        .split(|c: char| c.is_whitespace() || matches!(c, ',' | ';' | '(' | ')' | '[' | ']'))
        .filter(|t| !t.is_empty())
        .map(|t| t.trim_end_matches(['.', '!', '?']))
        .collect();

    for (i, tok) in tokens.iter().enumerate() {
        let next_meridiem = tokens.get(i + 1).copied().and_then(parse_meridiem);

        // PT-BR "14h30" or "9h"
        if let Some((h, m)) = parse_h_time(tok) {
            return NaiveTime::from_hms_opt(h, m, 0);
        }
        // "14:30", "9:00am", "2:30 pm"
        if let Some((h, m)) = parse_colon_time(tok, next_meridiem) {
            return NaiveTime::from_hms_opt(h, m, 0);
        }
        // "9am", "2pm", "9 am"
        if let Some((h, m)) = parse_meridiem_hour(tok, next_meridiem) {
            return NaiveTime::from_hms_opt(h, m, 0);
        }
    }
    None
}

fn parse_h_time(tok: &str) -> Option<(u32, u32)> {
    let (h_str, m_str) = tok.split_once('h')?;
    if h_str.is_empty() || !h_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let hour = h_str.parse::<u32>().ok()?;
    let min = if m_str.is_empty() {
        0
    } else if m_str.len() == 2 && m_str.bytes().all(|b| b.is_ascii_digit()) {
        m_str.parse::<u32>().ok()?
    } else {
        return None;
    };
    if hour < 24 && min < 60 {
        Some((hour, min))
    } else {
        None
    }
}

fn parse_colon_time(tok: &str, next_meridiem: Option<bool>) -> Option<(u32, u32)> {
    let (h_str, rest) = tok.split_once(':')?;
    if h_str.is_empty() || !h_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let (min_str, inline_pm) = split_inline_meridiem(rest);
    if min_str.len() != 2 || !min_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let mut hour = h_str.parse::<u32>().ok()?;
    let min = min_str.parse::<u32>().ok()?;
    if min >= 60 {
        return None;
    }
    if let Some(is_pm) = inline_pm.or(next_meridiem) {
        if hour == 0 || hour > 12 {
            return None;
        }
        hour = apply_meridiem(hour, is_pm);
    }
    if hour < 24 { Some((hour, min)) } else { None }
}

fn parse_meridiem_hour(tok: &str, next_meridiem: Option<bool>) -> Option<(u32, u32)> {
    let (digits, inline_pm) = split_inline_meridiem(tok);
    let is_pm = inline_pm.or(next_meridiem)?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let hour = digits.parse::<u32>().ok()?;
    if hour == 0 || hour > 12 {
        return None;
    }
    Some((apply_meridiem(hour, is_pm), 0))
}

fn split_inline_meridiem(tok: &str) -> (&str, Option<bool>) {
    if let Some(s) = tok.strip_suffix("am") {
        (s, Some(false))
    } else if let Some(s) = tok.strip_suffix("pm") {
        (s, Some(true))
    } else {
        (tok, None)
    }
}

fn parse_meridiem(tok: &str) -> Option<bool> {
    match tok {
        "am" => Some(false),
        "pm" => Some(true),
        _ => None,
    }
}

const fn apply_meridiem(hour12: u32, is_pm: bool) -> u32 {
    match (hour12, is_pm) {
        (12, false) => 0,
        (12, true) => 12,
        (h, true) => h + 12,
        (h, false) => h,
    }
}

fn contains_word(haystack: &str, word: &str) -> bool {
    haystack
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|tok| tok == word)
}

fn contains_phrase(haystack: &str, phrase: &str) -> bool {
    haystack.contains(phrase)
}

fn derive_event_title(text: &str) -> String {
    let first_line = text
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or(text.trim());
    truncate_chars(first_line, MAX_TITLE_CHARS)
}

fn extract_location_hint(text: &str) -> Option<String> {
    let lower = text.to_lowercase();
    for marker in [" no ", " na ", " at "] {
        let mut search_from = 0_usize;
        while search_from < lower.len() && lower.is_char_boundary(search_from) {
            let Some(rel) = lower[search_from..].find(marker) else {
                break;
            };
            let start = search_from + rel + marker.len();
            search_from = start;
            if start >= text.len()
                || !text.is_char_boundary(start)
                || !lower.is_char_boundary(start)
            {
                break;
            }
            let tail = text[start..].trim_start();
            let raw_candidate = tail
                .split(['.', ',', ';', '\n', '!', '?'])
                .next()
                .unwrap_or("")
                .trim();
            let candidate = trim_location_time_tail(raw_candidate);
            if candidate.is_empty() {
                continue;
            }
            // Skip time expressions or temporal nouns like "at 14:30", "na próxima sexta", "no dia 25".
            let first_tok = fold_pt_ascii(
                &candidate
                    .split_whitespace()
                    .next()
                    .unwrap_or("")
                    .to_lowercase(),
            );
            let first_base = first_tok.strip_suffix("-feira").unwrap_or(&first_tok);
            if parse_h_time(&first_tok).is_some()
                || parse_colon_time(&first_tok, None).is_some()
                || parse_meridiem_hour(&first_tok, None).is_some()
                || first_tok.bytes().all(|b| b.is_ascii_digit())
                || weekday_from_token(first_base).is_some()
                || matches!(
                    first_tok.as_str(),
                    "dia"
                        | "proxima"
                        | "proximo"
                        | "next"
                        | "manha"
                        | "tarde"
                        | "noite"
                        | "hoje"
                        | "amanha"
                        | "today"
                        | "tomorrow"
                )
            {
                continue;
            }
            if candidate.chars().count() < 2 {
                continue;
            }
            return Some(truncate_chars(candidate, MAX_LOCATION_CHARS));
        }
    }
    None
}

fn trim_location_time_tail(raw: &str) -> &str {
    let lower = raw.to_lowercase();
    let mut cut = raw.len();
    for stop in [
        " às ",
        " as ",
        " at ",
        " hoje",
        " amanhã",
        " amanha",
        " today",
        " tomorrow",
    ] {
        if let Some(pos) = lower.find(stop)
            && pos < cut
            && raw.is_char_boundary(pos)
        {
            cut = pos;
        }
    }
    raw[..cut].trim()
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut chars = s.chars();
    let out: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        out.trim_end().to_owned()
    } else {
        out
    }
}
