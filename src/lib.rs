//! `eg-judge`: offline semantic judge for engram backed by a local bi-encoder checkpoint.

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
pub use engine::{EngineOptions, JudgeEngine};
pub use engram_judge_core::{f16, languages, recipe, syntax, veto};
pub use error::{Error, Result};
