//! `eg-judge`: offline semantic judge for egindex (formerly engram) backed by a local bi-encoder checkpoint.

pub mod batch;
pub mod bi_encoder;
#[cfg(feature = "cli")]
pub mod cli;
pub mod config;
pub mod device;
pub mod embed_cache;
pub mod engine;
pub mod error;
pub mod model;
#[cfg(feature = "cli")]
pub mod run;
#[cfg(feature = "cli")]
pub mod serve;
pub mod tokenizer;

pub use bi_encoder::EmbedTask;
pub use egjudge_core::{f16, languages, recipe, syntax, veto};
pub use engine::{EngineOptions, JudgeEngine};
pub use error::{Error, Result};
