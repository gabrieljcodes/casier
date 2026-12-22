//! Desktop integration for Linux: RFC 3986 `file://` URIs, `FileManager1` reveal,
//! and symlink-safe Thunar `uca.xml` custom actions.

pub mod reveal;
pub mod thunar;
pub mod uri;

pub use reveal::{FileRevealer, MockFileRevealer, RevealFuture, RevealOutcome, ZbusFileRevealer};
pub use thunar::{
    CASIER_ACTION_IDS, CASIER_ACTION_PREFIX, ThunarInspectStatus, default_uca_path, escape_xml,
    inspect_thunar_actions, install_thunar_actions, uninstall_thunar_actions,
};
pub use uri::path_to_file_uri;
