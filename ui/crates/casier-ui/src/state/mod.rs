//! Isolated GPUI state entities for `casier-ui`.
//!
//! Strict entity isolation guarantees that high-frequency NVML telemetry updates
//! (`TelemetryEntity`) never trigger re-layout or re-render of the item grid or root shell.

pub mod nav;
pub mod telemetry;

pub use nav::{NavDestination, NavEntity, ReviewSubfilter};
pub use telemetry::{ConnectionState, GpuControlAction, TelemetryEntity};
