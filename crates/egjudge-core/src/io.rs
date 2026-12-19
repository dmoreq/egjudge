//! Read-only bounded I/O helpers shared by CLI, registry, and model loaders.

use std::io::{BufRead, Read};
use std::path::Path;

use crate::error::{CoreError, Result};

/// Read bytes from `reader` up to `delimiter` (or EOF when `None`), storing at
/// most `cap` payload bytes into `out`. Returns `(bytes_read, exceeded_cap)`.
pub fn read_bounded(
    reader: &mut impl BufRead,
    delimiter: Option<u8>,
    cap: usize,
    out: &mut Vec<u8>,
) -> std::io::Result<(usize, bool)> {
    let mut read = 0usize;
    let mut payload = 0usize;
    let mut exceeded = false;
    out.clear();
    loop {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            return Ok((read, exceeded));
        }
        let hit = delimiter.and_then(|d| available.iter().position(|&b| b == d));
        let chunk_len = hit.unwrap_or(available.len());
        let consume_len = hit.map_or(available.len(), |pos| pos + 1);
        read += consume_len;
        payload += chunk_len;
        if payload > cap {
            exceeded = true;
            if delimiter.is_none() {
                reader.consume(consume_len);
                return Ok((read, true));
            }
        } else if !exceeded {
            out.extend_from_slice(&available[..chunk_len]);
        }
        reader.consume(consume_len);
        if hit.is_some() {
            return Ok((read, exceeded));
        }
    }
}

/// Read a regular (non-symlink) file up to `cap` bytes as UTF-8.
pub fn read_regular_capped(path: &Path, cap: u64) -> Result<String> {
    let meta = std::fs::symlink_metadata(path)
        .map_err(|e| CoreError::Input(format!("{}: {e}", path.display())))?;
    if !meta.file_type().is_file() {
        return Err(CoreError::Input(format!(
            "{}: must be a regular file",
            path.display()
        )));
    }
    let file = std::fs::File::open(path)
        .map_err(|e| CoreError::Input(format!("{}: {e}", path.display())))?;
    let mut buf = Vec::new();
    file.take(cap + 1)
        .read_to_end(&mut buf)
        .map_err(|e| CoreError::Input(format!("{}: {e}", path.display())))?;
    if buf.len() as u64 > cap {
        return Err(CoreError::Input(format!(
            "{}: exceeds {cap}-byte cap",
            path.display()
        )));
    }
    String::from_utf8(buf).map_err(|e| CoreError::Input(format!("{}: {e}", path.display())))
}
