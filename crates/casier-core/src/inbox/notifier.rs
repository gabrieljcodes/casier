//! Pure-Rust D-Bus desktop notification abstraction backed by `zbus` 5.
//!
//! Gracefully reports [`NotifyOutcome::Unavailable`] in headless environments
//! or when no `org.freedesktop.Notifications` service is present on the session bus.

use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use crate::error::CoreResult;

const NOTIFICATIONS_DEST: &str = "org.freedesktop.Notifications";
const NOTIFICATIONS_PATH: &str = "/org/freedesktop/Notifications";
const NOTIFICATIONS_IFACE: &str = "org.freedesktop.Notifications";
const NOTIFICATIONS_APP_NAME: &str = "casier";
const NOTIFICATIONS_ICON: &str = "dialog-information";
const DEFAULT_EXPIRE_TIMEOUT_MS: i32 = -1;

/// Outcome of attempting to deliver a desktop notification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NotifyOutcome {
    /// Notification was handed off to the session notification daemon.
    Sent,
    /// Session D-Bus or notification daemon was unavailable; callers should NOT
    /// mark an event as reminded so delivery can retry once available.
    Unavailable,
}

/// Boxed future returned by [`Notifier::notify`].
pub type NotifyFuture<'a> = Pin<Box<dyn Future<Output = CoreResult<NotifyOutcome>> + Send + 'a>>;

/// Desktop notification delivery trait enabling headless offline testing.
pub trait Notifier: Send + Sync {
    /// Sends a desktop notification with `summary` and `body`.
    fn notify<'a>(&'a self, summary: &'a str, body: &'a str) -> NotifyFuture<'a>;
}

/// Production [`Notifier`] calling `org.freedesktop.Notifications.Notify` directly
/// over the session bus via pure-Rust `zbus` 5.
#[derive(Debug, Default, Clone, Copy)]
pub struct ZbusNotifier;

impl ZbusNotifier {
    /// Creates a new D-Bus notifier.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl Notifier for ZbusNotifier {
    fn notify<'a>(&'a self, summary: &'a str, body: &'a str) -> NotifyFuture<'a> {
        Box::pin(async move {
            let conn = match zbus::Connection::session().await {
                Ok(conn) => conn,
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        "desktop notification skipped: session D-Bus unavailable"
                    );
                    return Ok(NotifyOutcome::Unavailable);
                }
            };

            let actions: Vec<&str> = Vec::new();
            let hints: HashMap<&str, zbus::zvariant::Value<'_>> = HashMap::new();
            let payload = (
                NOTIFICATIONS_APP_NAME,
                0_u32,
                NOTIFICATIONS_ICON,
                summary,
                body,
                actions,
                hints,
                DEFAULT_EXPIRE_TIMEOUT_MS,
            );

            match conn
                .call_method(
                    Some(NOTIFICATIONS_DEST),
                    NOTIFICATIONS_PATH,
                    Some(NOTIFICATIONS_IFACE),
                    "Notify",
                    &payload,
                )
                .await
            {
                Ok(_) => Ok(NotifyOutcome::Sent),
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        "desktop notification skipped: org.freedesktop.Notifications.Notify failed"
                    );
                    Ok(NotifyOutcome::Unavailable)
                }
            }
        })
    }
}

/// Deterministic in-memory [`Notifier`] for offline tests.
#[derive(Debug, Clone)]
pub struct MockNotifier {
    available: Arc<AtomicBool>,
    sent: Arc<Mutex<Vec<(String, String)>>>,
}

impl Default for MockNotifier {
    fn default() -> Self {
        Self::new()
    }
}

impl MockNotifier {
    /// Creates a mock notifier that succeeds and records every `(summary, body)`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            available: Arc::new(AtomicBool::new(true)),
            sent: Arc::new(Mutex::new(Vec::new())),
        }
    }

    /// Creates a mock notifier simulating a headless environment without D-Bus.
    #[must_use]
    pub fn unavailable() -> Self {
        Self {
            available: Arc::new(AtomicBool::new(false)),
            sent: Arc::new(Mutex::new(Vec::new())),
        }
    }

    /// Toggles whether [`Self::notify`] reports [`NotifyOutcome::Sent`] or [`NotifyOutcome::Unavailable`].
    pub fn set_available(&self, available: bool) {
        self.available.store(available, Ordering::SeqCst);
    }

    /// Returns all notifications recorded while available.
    #[must_use]
    pub fn recorded(&self) -> Vec<(String, String)> {
        self.sent
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Clears all recorded notifications.
    pub fn clear(&self) {
        self.sent
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
    }
}

impl Notifier for MockNotifier {
    fn notify<'a>(&'a self, summary: &'a str, body: &'a str) -> NotifyFuture<'a> {
        let available = self.available.load(Ordering::SeqCst);
        let sent = Arc::clone(&self.sent);
        let summary_owned = summary.to_owned();
        let body_owned = body.to_owned();
        Box::pin(async move {
            if !available {
                return Ok(NotifyOutcome::Unavailable);
            }
            sent.lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push((summary_owned, body_owned));
            Ok(NotifyOutcome::Sent)
        })
    }
}
