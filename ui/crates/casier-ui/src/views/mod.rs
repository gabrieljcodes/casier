//! Top-level GPUI views composing the Swiss Brutalism shell for `casier-ui`.

pub mod grid;
pub mod inspector;
pub mod root;
pub mod sidebar;
pub mod statusbar;
pub mod topbar;

pub use grid::{GridView, GridViewEvent, compute_grid_columns};
pub use inspector::{InspectorView, InspectorViewEvent};
pub use root::{CasierShell, ShellCounters, register_shell_keybindings};
pub use sidebar::{SidebarEvent, SidebarView};
pub use statusbar::StatusBarView;
pub use topbar::{TopbarEvent, TopbarView};
