//! Pure-Rust, zero-ML core for `engram-judge`.
//!
//! Provides IEEE-754 `f16` vector codecs, deterministic behavioral vetoing,
//! post-cosine syntax penalties, and local checkpoint registry discovery.

pub mod error;
pub mod f16;
pub mod io;
pub mod languages;
pub mod recipe;
pub mod syntax;
pub mod veto;

pub use error::{CoreError, Result};
