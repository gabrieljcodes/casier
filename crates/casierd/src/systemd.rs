//! Pure-Rust `sd_notify` client speaking directly over `$NOTIFY_SOCKET` Unix datagrams.
//!
//! Supports both filesystem socket paths and Linux abstract namespace sockets (`@...`)
//! with zero `libsystemd` C dependency.

use std::io::{self, ErrorKind};
use std::os::unix::net::UnixDatagram;

const NOTIFY_SOCKET_ENV: &str = "NOTIFY_SOCKET";

/// Sends a raw `sd_notify` state payload to `socket_spec`.
///
/// A leading `@` denotes a Linux abstract Unix socket address (mapped to a leading
/// NUL byte in `sun_path`).
pub fn notify_to_socket(socket_spec: &str, state: &str) -> io::Result<()> {
    if socket_spec.is_empty() {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            "NOTIFY_SOCKET cannot be empty",
        ));
    }
    if state.is_empty() {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            "sd_notify state payload cannot be empty",
        ));
    }

    let datagram = UnixDatagram::unbound()?;
    if let Some(abstract_name) = socket_spec.strip_prefix('@') {
        if abstract_name.is_empty() {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "abstract NOTIFY_SOCKET name cannot be empty",
            ));
        }
        send_abstract(&datagram, abstract_name.as_bytes(), state.as_bytes())?;
        return Ok(());
    }

    datagram.send_to(state.as_bytes(), socket_spec)?;
    Ok(())
}

#[cfg(target_os = "linux")]
fn send_abstract(datagram: &UnixDatagram, name: &[u8], payload: &[u8]) -> io::Result<()> {
    use std::os::linux::net::SocketAddrExt;
    use std::os::unix::net::SocketAddr;

    let addr = SocketAddr::from_abstract_name(name)?;
    datagram.send_to_addr(payload, &addr)?;
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn send_abstract(_datagram: &UnixDatagram, _name: &[u8], _payload: &[u8]) -> io::Result<()> {
    Err(io::Error::new(
        ErrorKind::Unsupported,
        "abstract Unix sockets are only supported on Linux",
    ))
}

/// Sends an `sd_notify` message to `$NOTIFY_SOCKET` if set.
///
/// Silent no-op when `$NOTIFY_SOCKET` is unset or empty; logs a warning on send failure.
pub fn notify(state: &str) {
    let Some(socket_spec) = std::env::var_os(NOTIFY_SOCKET_ENV) else {
        return;
    };
    let Some(socket_str) = socket_spec.to_str() else {
        tracing::warn!("NOTIFY_SOCKET is not valid UTF-8; skipping sd_notify");
        return;
    };
    if socket_str.is_empty() {
        return;
    }
    if let Err(err) = notify_to_socket(socket_str, state) {
        tracing::warn!(
            socket = socket_str,
            error = %err,
            "failed to send sd_notify datagram"
        );
    }
}

/// Signals service readiness (`READY=1`) to systemd when `$NOTIFY_SOCKET` is set.
pub fn notify_ready() {
    notify("READY=1");
}

/// Signals graceful shutdown start (`STOPPING=1`) to systemd when `$NOTIFY_SOCKET` is set.
pub fn notify_stopping() {
    notify("STOPPING=1");
}

/// Updates systemd's human-readable status line (`STATUS=...`) when `$NOTIFY_SOCKET` is set.
pub fn notify_status(message: &str) {
    let single_line = message.replace(['\r', '\n'], " ");
    notify(&format!("STATUS={single_line}"));
}
