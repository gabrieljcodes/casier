//! Error types for `casier-protocol`.

use thiserror::Error;

/// Errors returned when parsing, expanding, or validating protocol types and config.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum ProtocolError {
    /// Failed to parse a string into a strongly typed domain enum.
    #[error("invalid {enum_name} value: {value:?}")]
    InvalidEnumValue {
        /// Name of the target enum type.
        enum_name: &'static str,
        /// Unrecognized raw string value.
        value: String,
    },

    /// Failed to deserialize TOML configuration.
    #[error("failed to parse TOML config: {0}")]
    TomlParse(String),

    /// Failed to serialize TOML configuration.
    #[error("failed to serialize TOML config: {0}")]
    TomlSerialize(String),

    /// Configuration failed semantic validation.
    #[error("invalid configuration field `{field}`: {reason}")]
    Validation {
        /// Dotted configuration field path.
        field: String,
        /// Human-readable validation failure reason.
        reason: String,
    },

    /// Path expansion referenced an unset environment variable.
    #[error("missing environment variable `{var}` while expanding path `{path}`")]
    MissingEnvVar {
        /// Name of the missing variable.
        var: String,
        /// Original unexpanded path string.
        path: String,
    },

    /// Path contained malformed variable expansion syntax or invalid UTF-8.
    #[error("invalid path syntax in `{path}`: {reason}")]
    InvalidPath {
        /// Original path string.
        path: String,
        /// Reason expansion failed.
        reason: String,
    },
}

impl ProtocolError {
    pub(crate) fn validation(field: impl Into<String>, reason: impl Into<String>) -> Self {
        Self::Validation {
            field: field.into(),
            reason: reason.into(),
        }
    }
}
