use casier_protocol::domain::{Job, JobKind, JobStatus};
use rusqlite::types::Value;
use rusqlite::{Connection, OptionalExtension, Row, TransactionBehavior, params, params_from_iter};
use uuid::Uuid;

use crate::db::{parse_enum, parse_uuid};
use crate::error::{CoreError, CoreResult};

const SELECT_JOB_COLS: &str = "
    id, item_id, kind, status, priority, attempts, max_attempts,
    run_after, last_error, created_at, updated_at";

/// Parameters for idempotently enqueuing a background job.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EnqueueJob {
    /// Target item UUID.
    pub item_id: Uuid,
    /// Job kind (`UNIQUE (item_id, kind)`).
    pub kind: JobKind,
    /// Scheduling priority (higher runs first).
    pub priority: i64,
    /// Maximum attempts before transitioning to [`JobStatus::Failed`].
    pub max_attempts: i64,
    /// Earliest Unix epoch timestamp (seconds) when the job may run.
    pub run_after: i64,
}

/// Idempotently enqueues a job for `(item_id, kind)`.
///
/// If a row already exists for `(item_id, kind)`, the existing row is returned
/// unchanged.
///
/// # Errors
/// Returns `CoreError::InvalidInput` if `max_attempts <= 0`, or `CoreError::Sqlite`.
pub fn enqueue(conn: &Connection, req: &EnqueueJob, now_unix: i64) -> CoreResult<Job> {
    if req.max_attempts <= 0 {
        return Err(CoreError::InvalidInput(
            "job max_attempts must be greater than zero".to_owned(),
        ));
    }
    let item_id_str = req.item_id.to_string();
    conn.execute(
        "INSERT INTO jobs (
            item_id, kind, status, priority, attempts, max_attempts,
            run_after, last_error, created_at, updated_at
        ) VALUES (?1, ?2, ?3, ?4, 0, ?5, ?6, NULL, ?7, ?7)
        ON CONFLICT(item_id, kind) DO NOTHING",
        params![
            item_id_str,
            req.kind.as_str(),
            JobStatus::Queued.as_str(),
            req.priority,
            req.max_attempts,
            req.run_after,
            now_unix,
        ],
    )?;

    get_by_item_and_kind(conn, req.item_id, req.kind)?.ok_or_else(|| {
        CoreError::NotFound(format!(
            "job ({item_id_str}, {}) missing after enqueue",
            req.kind
        ))
    })
}

/// Fetches a job by primary key.
///
/// # Errors
/// Returns `CoreError::Sqlite` or decode errors on corrupted persisted values.
pub fn get(conn: &Connection, job_id: i64) -> CoreResult<Option<Job>> {
    let sql = format!("SELECT {SELECT_JOB_COLS} FROM jobs WHERE id = ?1");
    let row = conn
        .query_row(&sql, params![job_id], read_raw_job)
        .optional()?;
    row.map(map_raw_job).transpose()
}

/// Fetches a job by its unique `(item_id, kind)` key.
///
/// # Errors
/// Returns `CoreError::Sqlite` or decode errors on corrupted persisted values.
pub fn get_by_item_and_kind(
    conn: &Connection,
    item_id: Uuid,
    kind: JobKind,
) -> CoreResult<Option<Job>> {
    let sql = format!("SELECT {SELECT_JOB_COLS} FROM jobs WHERE item_id = ?1 AND kind = ?2");
    let row = conn
        .query_row(
            &sql,
            params![item_id.to_string(), kind.as_str()],
            read_raw_job,
        )
        .optional()?;
    row.map(map_raw_job).transpose()
}

/// Atomically claims the highest-priority eligible job using `BEGIN IMMEDIATE`.
///
/// # Errors
/// Returns `CoreError::Sqlite` on database failure or decode errors.
pub fn claim_next(
    conn: &mut Connection,
    kinds: &[JobKind],
    now_unix: i64,
) -> CoreResult<Option<Job>> {
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let claimed = claim_next_in_tx(&tx, kinds, now_unix)?;
    tx.commit()?;
    Ok(claimed)
}

/// Claims the highest-priority eligible job inside an active transaction.
///
/// Prefer [`claim_next`] when not already holding an `IMMEDIATE` transaction.
///
/// # Errors
/// Returns `CoreError::Sqlite` on database failure or decode errors.
pub fn claim_next_in_tx(
    conn: &Connection,
    kinds: &[JobKind],
    now_unix: i64,
) -> CoreResult<Option<Job>> {
    if kinds.is_empty() {
        return Ok(None);
    }

    let placeholders = std::iter::repeat_n("?", kinds.len())
        .collect::<Vec<_>>()
        .join(", ");
    let select_sql = format!(
        "SELECT id
         FROM jobs
         WHERE status = ?
           AND run_after <= ?
           AND kind IN ({placeholders})
         ORDER BY priority DESC, run_after ASC, id ASC
         LIMIT 1"
    );

    let mut bind: Vec<Value> = Vec::with_capacity(kinds.len() + 2);
    bind.push(Value::Text(JobStatus::Queued.as_str().to_owned()));
    bind.push(Value::Integer(now_unix));
    for kind in kinds {
        bind.push(Value::Text(kind.as_str().to_owned()));
    }

    let job_id: Option<i64> = conn
        .query_row(&select_sql, params_from_iter(bind), |row| row.get(0))
        .optional()?;
    let Some(id) = job_id else {
        return Ok(None);
    };

    let updated = conn.execute(
        "UPDATE jobs
         SET status = ?2,
             attempts = attempts + 1,
             updated_at = ?3
         WHERE id = ?1 AND status = ?4",
        params![
            id,
            JobStatus::Running.as_str(),
            now_unix,
            JobStatus::Queued.as_str(),
        ],
    )?;
    if updated == 0 {
        return Ok(None);
    }

    get(conn, id)
}

/// Marks a job as [`JobStatus::Done`] and clears `last_error`.
///
/// # Errors
/// Returns `CoreError::NotFound` if the job does not exist, or `CoreError::Sqlite`.
pub fn complete(conn: &Connection, job_id: i64, now_unix: i64) -> CoreResult<()> {
    let changed = conn.execute(
        "UPDATE jobs
         SET status = ?2, last_error = NULL, updated_at = ?3
         WHERE id = ?1",
        params![job_id, JobStatus::Done.as_str(), now_unix],
    )?;
    if changed == 0 {
        return Err(CoreError::NotFound(format!("job {job_id}")));
    }
    Ok(())
}

/// Records a failure for `job_id`, either re-queuing with backoff or marking
/// [`JobStatus::Failed`] once `attempts >= max_attempts`.
///
/// # Errors
/// Returns `CoreError::InvalidInput` if `backoff_secs < 0`, `CoreError::NotFound`
/// if the job does not exist, or `CoreError::Sqlite`.
pub fn fail_with_backoff(
    conn: &Connection,
    job_id: i64,
    error_msg: &str,
    backoff_secs: i64,
    now_unix: i64,
) -> CoreResult<Job> {
    if backoff_secs < 0 {
        return Err(CoreError::InvalidInput(
            "backoff_secs must be non-negative".to_owned(),
        ));
    }

    let current = get(conn, job_id)?.ok_or_else(|| CoreError::NotFound(format!("job {job_id}")))?;
    let next_status = if current.attempts >= current.max_attempts {
        JobStatus::Failed
    } else {
        JobStatus::Queued
    };
    let next_run_after = if next_status == JobStatus::Queued {
        now_unix.saturating_add(backoff_secs)
    } else {
        current.run_after
    };

    conn.execute(
        "UPDATE jobs
         SET status = ?2,
             run_after = ?3,
             last_error = ?4,
             updated_at = ?5
         WHERE id = ?1",
        params![
            job_id,
            next_status.as_str(),
            next_run_after,
            error_msg,
            now_unix
        ],
    )?;

    get(conn, job_id)?.ok_or_else(|| CoreError::NotFound(format!("job {job_id}")))
}

/// Resets any jobs left in [`JobStatus::Running`] back to [`JobStatus::Queued`]
/// during daemon boot recovery.
///
/// # Errors
/// Returns `CoreError::Sqlite` on database failure.
pub fn requeue_running_on_boot(conn: &Connection, now_unix: i64) -> CoreResult<usize> {
    let changed = conn.execute(
        "UPDATE jobs
         SET status = ?1, run_after = ?2, updated_at = ?2
         WHERE status = ?3",
        params![
            JobStatus::Queued.as_str(),
            now_unix,
            JobStatus::Running.as_str(),
        ],
    )?;
    Ok(changed)
}

/// Re-queues a job interrupted by GPU preemption with **zero net `attempts` change**.
///
/// Because [`claim_next`] increments `attempts` eagerly when transitioning
/// `queued -> running`, this decrements `attempts` by 1 (clamped at 0) when
/// called on a `running` job, making repeated preemption cycles idempotent and
/// preventing premature transition to [`JobStatus::Failed`].
///
/// # Errors
/// Returns `CoreError::NotFound` if `job_id` does not exist, or `CoreError::Sqlite`.
pub fn requeue_preempted(
    conn: &Connection,
    job_id: i64,
    run_after: i64,
    reason: &str,
) -> CoreResult<Job> {
    let now_unix = crate::db::migrations::now_unix_secs();
    let changed = conn.execute(
        "UPDATE jobs
         SET status = ?2,
             attempts = CASE WHEN status = ?3 THEN MAX(attempts - 1, 0) ELSE attempts END,
             run_after = ?4,
             last_error = ?5,
             updated_at = ?6
         WHERE id = ?1",
        params![
            job_id,
            JobStatus::Queued.as_str(),
            JobStatus::Running.as_str(),
            run_after,
            reason,
            now_unix,
        ],
    )?;
    if changed == 0 {
        return Err(CoreError::NotFound(format!("job {job_id}")));
    }
    get(conn, job_id)?.ok_or_else(|| CoreError::NotFound(format!("job {job_id}")))
}

/// Cancels a non-completed job.
///
/// # Errors
/// Returns `CoreError::NotFound` if the job does not exist, `CoreError::Conflict`
/// if it is already [`JobStatus::Done`], or `CoreError::Sqlite`.
pub fn cancel(conn: &Connection, job_id: i64, now_unix: i64) -> CoreResult<()> {
    let current = get(conn, job_id)?.ok_or_else(|| CoreError::NotFound(format!("job {job_id}")))?;
    if current.status == JobStatus::Done {
        return Err(CoreError::Conflict(format!(
            "cannot cancel completed job {job_id}"
        )));
    }
    conn.execute(
        "UPDATE jobs SET status = ?2, updated_at = ?3 WHERE id = ?1",
        params![job_id, JobStatus::Cancelled.as_str(), now_unix],
    )?;
    Ok(())
}

struct RawJob {
    id: i64,
    item_id: String,
    kind: String,
    status: String,
    priority: i64,
    attempts: i64,
    max_attempts: i64,
    run_after: i64,
    last_error: Option<String>,
    created_at: i64,
    updated_at: i64,
}

fn read_raw_job(row: &Row<'_>) -> rusqlite::Result<RawJob> {
    Ok(RawJob {
        id: row.get(0)?,
        item_id: row.get(1)?,
        kind: row.get(2)?,
        status: row.get(3)?,
        priority: row.get(4)?,
        attempts: row.get(5)?,
        max_attempts: row.get(6)?,
        run_after: row.get(7)?,
        last_error: row.get(8)?,
        created_at: row.get(9)?,
        updated_at: row.get(10)?,
    })
}

fn map_raw_job(raw: RawJob) -> CoreResult<Job> {
    Ok(Job {
        id: raw.id,
        item_id: parse_uuid(&raw.item_id)?,
        kind: parse_enum::<JobKind>(&raw.kind, "jobs.kind")?,
        status: parse_enum::<JobStatus>(&raw.status, "jobs.status")?,
        priority: raw.priority,
        attempts: raw.attempts,
        max_attempts: raw.max_attempts,
        run_after: raw.run_after,
        last_error: raw.last_error,
        created_at: raw.created_at,
        updated_at: raw.updated_at,
    })
}
