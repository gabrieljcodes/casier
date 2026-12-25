//! Isolated GPUI state entities for `casier-ui`.
//!
//! Strict entity isolation guarantees that high-frequency NVML telemetry updates
//! (`TelemetryEntity`) never trigger re-layout or re-render of the item grid or root shell.

pub mod catalog;
pub mod inspector;
pub mod nav;
pub mod telemetry;

pub use catalog::{
    CatalogEntity, CatalogEntry, CatalogQueryKind, build_list_query, build_search_query,
    calibrate_search_score_pct,
};
pub use inspector::{InspectorAction, InspectorEntity};
pub use nav::{
    BundleBrowseState, MosaicDensity, NavDestination, NavEntity, ReviewSubfilter, SimilarAnchor,
    SimilarSeed, ToastMessage, ViewLayoutMode,
};
pub use telemetry::{ConnectionState, GpuControlAction, TelemetryEntity};
