//! Error type shared across the core registry, veto, and inference layers.

use std::fmt;

pub type Result<T> = std::result::Result<T, CoreError>;

#[derive(Debug)]
pub enum CoreError {
    /// Caller supplied data we cannot interpret (stdin JSON, empty snippet, bad recipe).
    Input(String),
    /// Model directory, tokenizer, configuration or device failure.
    Model(String),
    /// Filesystem or JSON I/O failure.
    Io(String),
}

impl CoreError {
    pub fn exit_code(&self) -> i32 {
        match self {
            CoreError::Input(_) => 1,
            CoreError::Model(_) | CoreError::Io(_) => 6,
        }
    }
}

impl fmt::Display for CoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CoreError::Input(m) => write!(f, "invalid input: {m}"),
            CoreError::Model(m) => write!(f, "model error: {m}"),
            CoreError::Io(m) => write!(f, "i/o error: {m}"),
        }
    }
}

impl std::error::Error for CoreError {}

impl From<std::io::Error> for CoreError {
    fn from(value: std::io::Error) -> Self {
        CoreError::Io(value.to_string())
    }
}

impl From<serde_json::Error> for CoreError {
    fn from(value: serde_json::Error) -> Self {
        CoreError::Input(value.to_string())
    }
}
