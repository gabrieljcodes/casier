//! Strict RFC 3986 `file://` URI encoding for desktop `FileManager1` calls.

use std::fmt::Write as _;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

use crate::error::{CoreError, CoreResult};

/// Converts an absolute Unix filesystem path into a strict RFC 3986 `file://` URI.
///
/// Unreserved bytes (`A-Z`, `a-z`, `0-9`, `-`, `.`, `_`, `~`) and `/` path separators
/// are preserved; spaces, UTF-8 accents (e.g. `Referências Visuais`), `#`, `?`, `%`,
/// and all other bytes are percent-encoded in uppercase hex.
///
/// # Errors
/// Returns `CoreError::InvalidInput` if `path` is relative or empty.
pub fn path_to_file_uri(path: &Path) -> CoreResult<String> {
    if !path.is_absolute() {
        return Err(CoreError::InvalidInput(format!(
            "file URI requires an absolute path: {}",
            path.display()
        )));
    }
    let bytes = path.as_os_str().as_bytes();
    if bytes.is_empty() {
        return Err(CoreError::InvalidInput(
            "file URI path cannot be empty".to_owned(),
        ));
    }

    let mut out = String::with_capacity("file://".len() + bytes.len() + 16);
    out.push_str("file://");
    for &byte in bytes {
        if byte == b'/' || is_rfc3986_unreserved(byte) {
            out.push(char::from(byte));
        } else {
            let _ = write!(&mut out, "%{byte:02X}");
        }
    }
    Ok(out)
}

fn is_rfc3986_unreserved(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~')
}
