//! Safe filesystem inspection, naming, sidecar grouping, atomic moves,
//! symlink collision/GC, self-write suppression, and organizer pipeline.

pub mod bundle_ops;
pub mod guard;
pub mod inspect;
pub mod mover;
pub mod naming;
pub mod pipeline;
pub mod sidecar;
pub mod symlinks;

pub use bundle_ops::{
    atomic_move_dir_no_replace, copy_dir_cross_fs_no_replace, find_processes_using_dir,
    path_is_inside_dir, resolve_non_colliding_dir_path,
};
pub use guard::{DEFAULT_GUARD_TTL, SelfWriteGuard, SelfWriteOp};
pub use inspect::{
    FileInspection, detect_mime, extract_origin_domain, hash_file_blake3, inspect_file, redact_url,
};
pub use mover::{
    MoveResult, atomic_move_no_replace, copy_cross_fs_no_replace, resolve_non_colliding_path,
};
pub use naming::{
    build_safe_filename, build_safe_filename_with_suffix, is_generic_filename, sanitize_stem,
    validate_within_root,
};
pub use pipeline::{IngestOptions, OrganizerService, build_item_detail, is_ignored_path};
pub use sidecar::{
    SIDECAR_EXTS, find_primary_for_sidecar, group_sidecars_in_dir, is_sidecar_ext, is_sidecar_path,
};
pub use symlinks::{
    GcStats, SymlinkOutcome, create_or_retarget_recent_symlink, gc_recent_symlinks,
    remove_recent_symlink_if_matches, retarget_existing_symlink,
};
