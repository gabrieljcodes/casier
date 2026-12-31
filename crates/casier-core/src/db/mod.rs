pub mod fts;
pub mod migrations;
pub mod repos;

use std::path::Path;
use std::str::FromStr;
use std::time::Duration;

use rusqlite::{Connection, Transaction, TransactionBehavior};
use uuid::Uuid;

use crate::error::{CoreError, CoreResult};

const BUSY_TIMEOUT: Duration = Duration::from_millis(5000);

/// SQLite database handle configured for `casier` (WAL on file DBs,
/// `foreign_keys = ON`, `busy_timeout = 5000ms`, versioned migrations applied).
#[derive(Debug)]
pub struct Database {
    conn: Connection,
}

impl Database {
    /// Opens (or creates) a SQLite database at `path`, creating parent directories
    /// as needed, configuring WAL + foreign keys + busy timeout, and running migrations.
    ///
    /// # Errors
    /// Returns `CoreError::Io`, `CoreError::Sqlite`, or migration errors.
    pub fn open<P: AsRef<Path>>(path: P) -> CoreResult<Self> {
        let path = path.as_ref();
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        let mut conn = Connection::open(path)?;
        configure_connection(&conn, true)?;
        migrations::run_migrations(&mut conn)?;
        Ok(Self { conn })
    }

    /// Opens an isolated in-memory SQLite database with foreign keys, busy timeout,
    /// and all migrations applied. WAL mode is skipped because SQLite memory DBs
    /// do not support persistent WAL.
    ///
    /// # Errors
    /// Returns `CoreError::Sqlite` if setup or migration fails.
    pub fn in_memory() -> CoreResult<Self> {
        let mut conn = Connection::open_in_memory()?;
        configure_connection(&conn, false)?;
        migrations::run_migrations(&mut conn)?;
        Ok(Self { conn })
    }

    /// Shared reference to the underlying `rusqlite::Connection`.
    #[must_use]
    pub fn conn(&self) -> &Connection {
        &self.conn
    }

    /// Mutable reference to the underlying `rusqlite::Connection`.
    pub fn conn_mut(&mut self) -> &mut Connection {
        &mut self.conn
    }

    /// Starts a deferred transaction.
    ///
    /// # Errors
    /// Returns `CoreError::Sqlite` if starting the transaction fails.
    pub fn transaction(&mut self) -> CoreResult<Transaction<'_>> {
        Ok(self.conn.transaction()?)
    }

    /// Starts an `IMMEDIATE` transaction for write-first atomic updates.
    ///
    /// # Errors
    /// Returns `CoreError::Sqlite` if starting the transaction fails.
    pub fn immediate_transaction(&mut self) -> CoreResult<Transaction<'_>> {
        Ok(self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?)
    }

    /// Executes `f` inside a transaction, committing on `Ok` and rolling back on `Err`.
    ///
    /// # Errors
    /// Propagates errors from opening/committing the transaction or from `f`.
    pub fn with_transaction<T, F>(&mut self, f: F) -> CoreResult<T>
    where
        F: FnOnce(&Transaction<'_>) -> CoreResult<T>,
    {
        let tx = self.conn.transaction()?;
        let out = f(&tx)?;
        tx.commit()?;
        Ok(out)
    }

    /// Executes `f` inside an `IMMEDIATE` transaction, committing on `Ok`.
    ///
    /// # Errors
    /// Propagates errors from opening/committing the transaction or from `f`.
    pub fn with_immediate_transaction<T, F>(&mut self, f: F) -> CoreResult<T>
    where
        F: FnOnce(&Transaction<'_>) -> CoreResult<T>,
    {
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let out = f(&tx)?;
        tx.commit()?;
        Ok(out)
    }

    /// Returns the active SQLite `journal_mode` (lowercased, e.g., `"wal"` or `"memory"`).
    ///
    /// # Errors
    /// Returns `CoreError::Sqlite` if querying the pragma fails.
    pub fn journal_mode(&self) -> CoreResult<String> {
        let mode: String = self
            .conn
            .query_row("PRAGMA journal_mode", [], |row| row.get(0))?;
        Ok(mode.to_ascii_lowercase())
    }

    /// Returns whether `PRAGMA foreign_keys` is currently enabled.
    ///
    /// # Errors
    /// Returns `CoreError::Sqlite` if querying the pragma fails.
    pub fn foreign_keys_enabled(&self) -> CoreResult<bool> {
        let enabled: i64 = self
            .conn
            .query_row("PRAGMA foreign_keys", [], |row| row.get(0))?;
        Ok(enabled != 0)
    }

    /// Returns the highest applied migration version from `schema_migrations`.
    ///
    /// # Errors
    /// Returns `CoreError::Sqlite` if querying the table fails.
    pub fn schema_version(&self) -> CoreResult<i64> {
        let version: i64 = self.conn.query_row(
            "SELECT COALESCE(MAX(version), 0) FROM schema_migrations",
            [],
            |row| row.get(0),
        )?;
        Ok(version)
    }

    /// Re-runs pending migrations idempotently on this connection.
    ///
    /// # Errors
    /// Returns `CoreError::Sqlite` if migration execution fails.
    pub fn migrate(&mut self) -> CoreResult<i64> {
        migrations::run_migrations(&mut self.conn)
    }

    /// Runs SQLite `PRAGMA quick_check;` and returns `"ok"` on a healthy database.
    ///
    /// Multiple diagnostic lines are joined with `"; "`.
    ///
    /// # Errors
    /// Returns `CoreError::Sqlite` if executing the pragma fails.
    pub fn quick_check(&self) -> CoreResult<String> {
        let mut stmt = self.conn.prepare("PRAGMA quick_check;")?;
        let rows = stmt.query_map([], |row| row.get::<_, String>(0))?;
        let mut messages = Vec::new();
        for row in rows {
            messages.push(row?);
        }
        Ok(messages.join("; "))
    }

    /// Executes `PRAGMA wal_checkpoint(TRUNCATE);` returning `(busy, log, checkpointed)`.
    ///
    /// On in-memory databases (where `journal_mode` is not `"wal"`), returns `(0, 0, 0)` safely.
    ///
    /// # Errors
    /// Returns `CoreError::Sqlite` if querying journal mode or checkpointing fails.
    pub fn wal_checkpoint_truncate(&self) -> CoreResult<(i64, i64, i64)> {
        if self.journal_mode()? != "wal" {
            return Ok((0, 0, 0));
        }
        let tuple = self
            .conn
            .query_row("PRAGMA wal_checkpoint(TRUNCATE);", [], |row| {
                Ok((
                    row.get::<_, i64>(0)?,
                    row.get::<_, i64>(1)?,
                    row.get::<_, i64>(2)?,
                ))
            })?;
        Ok(tuple)
    }
}

fn configure_connection(conn: &Connection, enable_wal: bool) -> CoreResult<()> {
    conn.busy_timeout(BUSY_TIMEOUT)?;
    if enable_wal {
        let mode: String = conn.query_row("PRAGMA journal_mode = WAL", [], |row| row.get(0))?;
        tracing::debug!(journal_mode = %mode, "configured sqlite journal mode");
        conn.execute_batch("PRAGMA synchronous = NORMAL;")?;
    }
    conn.execute_batch(
        "PRAGMA foreign_keys = ON; PRAGMA cache_size = -8000; PRAGMA temp_store = MEMORY;",
    )?;
    Ok(())
}

pub(crate) fn parse_uuid(raw: &str) -> CoreResult<Uuid> {
    Uuid::parse_str(raw)
        .map_err(|err| CoreError::InvalidInput(format!("invalid uuid '{raw}': {err}")))
}

pub(crate) fn parse_opt_uuid(raw: Option<&str>) -> CoreResult<Option<Uuid>> {
    raw.map(parse_uuid).transpose()
}

pub(crate) fn parse_enum<T>(raw: &str, field: &str) -> CoreResult<T>
where
    T: FromStr,
    T::Err: std::fmt::Display,
{
    raw.parse::<T>()
        .map_err(|err| CoreError::InvalidInput(format!("invalid {field} '{raw}': {err}")))
}

pub(crate) fn bool_to_i64(value: bool) -> i64 {
    i64::from(value)
}

pub(crate) fn i64_to_bool(value: i64) -> bool {
    value != 0
}
