//! Single-instance IPC protocol for `casier-ui` (`$XDG_RUNTIME_DIR/casier-ui.sock`).
//!
//! Ensures invocations such as `casier-ui --item <path-or-uuid>` from Thunar custom actions
//! focus and navigate the already-running Vulkan window rather than spawning a duplicate process.
//! Full listener/client wiring closes in Marco 10; the contract and socket path live here from M6.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// Control command sent by a secondary `casier-ui` invocation to the primary instance.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "cmd", content = "arg", rename_all = "snake_case")]
pub enum InstanceCommand {
    /// Raise and focus the existing main window.
    Focus,
    /// Focus the window and inspect/select an item by UUID or absolute filesystem path.
    InspectItem(String),
}

/// Resolves the owner-only control socket path (`$XDG_RUNTIME_DIR/casier-ui.sock`).
#[must_use]
pub fn default_ui_socket_path() -> PathBuf {
    default_ui_socket_path_with_lookup(|k| std::env::var(k).ok())
}

/// Deterministic helper for resolving the single-instance socket path in unit tests.
#[must_use]
pub fn default_ui_socket_path_with_lookup(lookup: impl Fn(&str) -> Option<String>) -> PathBuf {
    if let Some(runtime_dir) = lookup("XDG_RUNTIME_DIR").filter(|v| !v.is_empty()) {
        return PathBuf::from(runtime_dir).join("casier-ui.sock");
    }
    PathBuf::from("/tmp/casier-ui.sock")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn instance_command_roundtrips_json() {
        let cmd = InstanceCommand::InspectItem("/home/user/Biblioteca/ref.png".to_owned());
        let encoded = serde_json::to_string(&cmd).expect("encode");
        let decoded: InstanceCommand = serde_json::from_str(&encoded).expect("decode");
        assert_eq!(decoded, cmd);
    }

    #[test]
    fn socket_path_prefers_xdg_runtime_dir() {
        let p = default_ui_socket_path_with_lookup(|k| {
            (k == "XDG_RUNTIME_DIR").then(|| "/run/user/1000".to_owned())
        });
        assert_eq!(p, PathBuf::from("/run/user/1000/casier-ui.sock"));
    }
}
