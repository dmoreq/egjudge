//! Command line surface.

use std::path::PathBuf;

use clap::{Parser, Subcommand, ValueEnum};
use engram_judge_core::veto::VetoMode;

use crate::device::DevicePreference;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum WeightDtype {
    F32,
    F16,
}

impl WeightDtype {
    pub fn to_candle(self) -> candle_core::DType {
        match self {
            Self::F32 => candle_core::DType::F32,
            Self::F16 => candle_core::DType::F16,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ValueEnum)]
pub enum CliVetoMode {
    Off,
    #[default]
    SingleSite,
    Structural,
}

impl From<CliVetoMode> for VetoMode {
    fn from(value: CliVetoMode) -> Self {
        match value {
            CliVetoMode::Off => VetoMode::Off,
            CliVetoMode::SingleSite => VetoMode::SingleSite,
            CliVetoMode::Structural => VetoMode::Structural,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ValueEnum)]
pub enum CliEmbedTask {
    #[default]
    Code,
    Query,
    Memory,
}

impl From<CliEmbedTask> for crate::bi_encoder::EmbedTask {
    fn from(value: CliEmbedTask) -> Self {
        match value {
            CliEmbedTask::Code => Self::Code,
            CliEmbedTask::Query => Self::Query,
            CliEmbedTask::Memory => Self::Memory,
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "eg-judge",
    version,
    about = "Offline semantic judge for engram anti-reinvention and memory verdicts"
)]
pub struct Cli {
    /// Model registry root (default: $EG_ENGRAM_MODELS, else ~/.engram/judge/models)
    #[arg(long, global = true, value_name = "DIR")]
    pub model: Option<PathBuf>,
    /// Execution device
    #[arg(long, global = true, value_enum, default_value_t = DevicePreference::Auto)]
    pub device: DevicePreference,
    /// Weight dtype: f16 halves resident memory, f32 keeps reference numerics
    #[arg(long, global = true, value_enum, default_value_t = WeightDtype::F16)]
    pub dtype: WeightDtype,
    /// Calibration recipe with "threshold"
    #[arg(long, global = true, value_name = "FILE")]
    pub recipe: Option<PathBuf>,
    /// Source language to serve (registry index default when omitted)
    #[arg(long, global = true, value_name = "LANG", env = "EG_ENGRAM_LANGUAGE")]
    pub language: Option<String>,
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Debug, Subcommand)]
pub enum Command {
    /// Compare two texts with a bi-encoder checkpoint (cosine similarity)
    Similarity {
        /// First text passed inline
        #[arg(long, value_name = "TEXT", conflicts_with = "text_a_file")]
        text_a: Option<String>,
        /// Second text passed inline
        #[arg(long, value_name = "TEXT", conflicts_with = "text_b_file")]
        text_b: Option<String>,
        /// Read the first text from a file
        #[arg(long, value_name = "FILE")]
        text_a_file: Option<PathBuf>,
        /// Read the second text from a file
        #[arg(long, value_name = "FILE")]
        text_b_file: Option<PathBuf>,
        /// Read NDJSON pairs from stdin (one pair per line)
        #[arg(
            long,
            conflicts_with_all = ["text_a", "text_b", "text_a_file", "text_b_file"]
        )]
        stdin: bool,
        /// Cosine threshold for the duplicate call
        #[arg(long, value_name = "P")]
        threshold: Option<f32>,
        /// Token cap per side (defaults to language config or 512)
        #[arg(long, value_name = "N")]
        max_len: Option<usize>,
        /// Disable deterministic behavioral veto (run raw P1 cosine * syntax_factor)
        #[arg(long)]
        no_veto: bool,
        /// Deterministic behavioral veto mode
        #[arg(long, value_enum, default_value_t = CliVetoMode::SingleSite, conflicts_with = "no_veto")]
        veto_mode: CliVetoMode,
        /// Disable in-process embedding cache (measure cold uncached inference)
        #[arg(long)]
        no_cache: bool,
    },
    /// Print the pooled, L2-normalised embedding of one text or an NDJSON --stdin batch
    Embed {
        /// Text passed inline
        #[arg(long, value_name = "TEXT", conflicts_with = "text_file")]
        text: Option<String>,
        /// Read the text from a file
        #[arg(long, value_name = "FILE")]
        text_file: Option<PathBuf>,
        /// Read NDJSON texts from stdin (one `{"text": "..."}` object per line)
        #[arg(long, conflicts_with_all = ["text", "text_file"])]
        stdin: bool,
        /// Token cap (defaults to language config or 512)
        #[arg(long, value_name = "N")]
        max_len: Option<usize>,
        /// Disable in-process embedding cache
        #[arg(long)]
        no_cache: bool,
        /// Task prefix selector for multi-task v4 checkpoints
        #[arg(long, value_enum, default_value_t = CliEmbedTask::Code)]
        task: CliEmbedTask,
    },
    /// Serve verdicts over a persistent stdio pipe (one request line, one
    /// verdict line, repeated until EOF)
    Serve {
        /// Token cap per side (defaults to each language's config or 512)
        #[arg(long, value_name = "N")]
        max_len: Option<usize>,
        /// Upper bound on simultaneously loaded checkpoints, evicted LRU-first
        #[arg(long, value_name = "N", default_value_t = 3)]
        max_loaded: usize,
        /// Preload the served language and run one forward pass before reading stdin
        #[arg(long)]
        warmup: bool,
        /// Disable deterministic behavioral veto (run raw P1 cosine * syntax_factor)
        #[arg(long)]
        no_veto: bool,
        /// Deterministic behavioral veto mode
        #[arg(long, value_enum, default_value_t = CliVetoMode::SingleSite, conflicts_with = "no_veto")]
        veto_mode: CliVetoMode,
        /// Disable in-process embedding cache
        #[arg(long)]
        no_cache: bool,
        /// Task prefix selector for multi-task v4 checkpoints
        #[arg(long, value_enum, default_value_t = CliEmbedTask::Code)]
        task: CliEmbedTask,
    },
    /// List installed languages, their checkpoints and thresholds
    Languages,
    /// Report the selected device and recipe without loading weights
    DeviceInfo,
}
