//! Subcommand execution: resolve inputs, load once, print one JSON line.
//!
//! The model directory is a language registry root: `index.json` maps a language to its
//! checkpoint. `--language` picks one, otherwise the registry default is served. A root without
//! `index.json` is a single checkpoint and answers as `python`.
//!
//! `--stdin` switches to an NDJSON batch: one pair or text per line, one
//! verdict line per item, a single model load for the whole batch.

use std::path::PathBuf;

use serde::Serialize;
use serde_json::json;

use crate::batch::{self, validate_pair, validate_text, PairPayload};
use crate::bi_encoder::BiEncoder;
use crate::cli::{Cli, Command};
use crate::device::DevicePreference;
use crate::error::{Error, Result};
use crate::languages::{round_threshold, Language, Registry};
use crate::recipe::Recipe;

pub const DEFAULT_THRESHOLD: f32 = 0.5;

pub fn resolve_threshold(override_t: Option<f32>, lang: Option<f32>, recipe: Option<f32>) -> f32 {
    override_t.or(lang).or(recipe).unwrap_or(DEFAULT_THRESHOLD)
}

pub fn resolve_max_len(cli: Option<usize>, lang: Option<usize>) -> usize {
    cli.or(lang)
        .unwrap_or(crate::bi_encoder::DEFAULT_BI_MAX_LEN)
}

#[derive(Serialize)]
struct TaggedVerdict<'a, T> {
    language: &'a str,
    #[serde(flatten)]
    body: &'a T,
}

struct LoadConfig {
    language: Language,
    preference: DevicePreference,
    dtype: candle_core::DType,
    threshold: Option<f32>,
    recipe_threshold: Option<f32>,
    max_len: usize,
}

impl LoadConfig {
    fn load_encoder(&self, override_threshold: Option<f32>) -> Result<BiEncoder> {
        let effective =
            resolve_threshold(override_threshold, self.threshold, self.recipe_threshold);
        BiEncoder::load(
            &self.language.dir,
            self.preference,
            self.dtype,
            effective,
            self.max_len,
        )
    }
}

pub fn run(cli: Cli) -> Result<()> {
    let root = resolve_model_dir(cli.model.clone())?;
    let registry = Registry::load(&root)?;
    let recipe = match cli.recipe.as_deref() {
        Some(path) => Recipe::load(path)?,
        None => Recipe::default(),
    };
    if let Command::Languages = cli.command {
        return emit(&serde_json::to_string(&registry.describe())?);
    }
    let language = registry.resolve(cli.language.as_deref())?;
    let cli_max_len = command_max_len(&cli.command);
    let max_len = resolve_max_len(cli_max_len, language.max_len);
    let cfg = LoadConfig {
        threshold: language.threshold,
        recipe_threshold: recipe.threshold,
        language,
        preference: cli.device,
        dtype: cli.dtype.to_candle(),
        max_len,
    };
    dispatch(&cfg, &registry, &cli, cli_max_len)
}

fn command_max_len(command: &Command) -> Option<usize> {
    match command {
        Command::Similarity { max_len, .. }
        | Command::Embed { max_len, .. }
        | Command::Serve { max_len, .. } => *max_len,
        Command::Languages | Command::DeviceInfo => None,
    }
}

fn dispatch(
    cfg: &LoadConfig,
    registry: &Registry,
    cli: &Cli,
    cli_max_len: Option<usize>,
) -> Result<()> {
    match &cli.command {
        Command::DeviceInfo => device_info(cfg),
        Command::Languages => unreachable!("languages short-circuits before model resolution"),
        Command::Similarity { .. } => similarity_command(cfg, &cli.command),
        Command::Embed { .. } => embed_command(cfg, &cli.command),
        Command::Serve {
            max_loaded, warmup, ..
        } => crate::serve::run(
            registry.clone(),
            ServeOptions {
                language: cli.language.clone(),
                preference: cfg.preference,
                dtype: cfg.dtype,
                recipe_threshold: cfg.recipe_threshold,
                max_len: cli_max_len,
                max_loaded: *max_loaded,
                warmup: *warmup,
            },
        ),
    }
}

/// Everything `serve` needs to build an encoder per requested language.
pub struct ServeOptions {
    pub language: Option<String>,
    pub preference: DevicePreference,
    pub dtype: candle_core::DType,
    pub recipe_threshold: Option<f32>,
    pub max_len: Option<usize>,
    /// Simultaneously loaded checkpoints; older entries are evicted first.
    pub max_loaded: usize,
    /// Preload the served language and run one forward pass before reading stdin.
    pub warmup: bool,
}

fn similarity_command(cfg: &LoadConfig, command: &Command) -> Result<()> {
    let Command::Similarity {
        text_a,
        text_b,
        text_a_file,
        text_b_file,
        stdin,
        threshold,
        max_len: _,
    } = command
    else {
        unreachable!("similarity_command called with another subcommand")
    };
    if *stdin {
        let pairs = batch::read_stdin_pairs()?;
        let mut encoder = cfg.load_encoder(*threshold)?;
        let multi = pairs.len() > 1;
        for (index, pair) in pairs.iter().enumerate() {
            let mut verdict = encoder.similarity(&pair.text_a, &pair.text_b)?;
            if multi {
                verdict.index = Some(index);
            }
            print_verdict(cfg, &verdict)?;
        }
        return Ok(());
    }
    let pair = read_pair(text_a, text_b, text_a_file, text_b_file)?;
    validate_pair(&pair.text_a, &pair.text_b)?;
    let mut encoder = cfg.load_encoder(*threshold)?;
    let verdict = encoder.similarity(&pair.text_a, &pair.text_b)?;
    print_verdict(cfg, &verdict)
}

fn embed_command(cfg: &LoadConfig, command: &Command) -> Result<()> {
    let Command::Embed {
        text,
        text_file,
        stdin,
        max_len: _,
    } = command
    else {
        unreachable!("embed_command called with another subcommand")
    };
    if *stdin {
        let texts = batch::read_stdin_texts()?;
        let mut encoder = cfg.load_encoder(None)?;
        let multi = texts.len() > 1;
        let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
        let embeddings = encoder.embed_batch(&refs)?;
        for (index, embedding) in embeddings.into_iter().enumerate() {
            let verdict = crate::bi_encoder::EmbedVerdict {
                dim: embedding.len(),
                device: encoder.device_name(),
                checkpoint: encoder.checkpoint().to_string(),
                embedding,
                index: multi.then_some(index),
            };
            print_verdict(cfg, &verdict)?;
        }
        return Ok(());
    }
    let value = read_one(text, text_file, "text")?;
    validate_text(&value)?;
    let mut encoder = cfg.load_encoder(None)?;
    let verdict = encoder.embed_verdict(&value, None)?;
    print_verdict(cfg, &verdict)
}

/// Write one NDJSON line and flush it.
///
/// A consumer that closes the pipe must surface as `Error::Io` (exit 6), not as a `println!`
/// panic with exit 101, which is outside the documented contract.
fn emit(line: &str) -> Result<()> {
    use std::io::Write;
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    writeln!(out, "{line}")?;
    out.flush()?;
    Ok(())
}

fn print_verdict<T: serde::Serialize>(cfg: &LoadConfig, verdict: &T) -> Result<()> {
    let tagged = TaggedVerdict {
        language: &cfg.language.name,
        body: verdict,
    };
    emit(&serde_json::to_string(&tagged)?)
}

fn device_info(cfg: &LoadConfig) -> Result<()> {
    let choice = crate::device::DeviceChoice::select(cfg.preference)?;
    // `recipe_threshold` keeps its historical meaning: the first threshold in the precedence chain
    // (registry, else recipe). `effective_threshold` is the value the encoder actually receives
    // when no `--threshold` override is given, so a registry threshold that outranks `--recipe`
    // shows up there instead of being hidden.
    let effective = resolve_threshold(None, cfg.threshold, cfg.recipe_threshold);
    emit(
        &json!({
            "device": choice.name,
            "language": cfg.language.name,
            "model": cfg.language.dir.display().to_string(),
            "checkpoint": cfg.language.checkpoint,
            "recipe_threshold": cfg.threshold.or(cfg.recipe_threshold).map(round_threshold),
            "effective_threshold": round_threshold(effective),
            "max_len": cfg.max_len,
        })
        .to_string(),
    )
}

fn resolve_model_dir(explicit: Option<PathBuf>) -> Result<PathBuf> {
    if let Some(dir) = explicit {
        return Ok(dir);
    }
    if let Some(dir) = env_path("EG_ENGRAM_MODELS") {
        return Ok(dir);
    }
    let default_root = home()?.join(".engram").join("judge").join("models");
    // `symlink_metadata` (not `exists`) so a corrupt registry entry keeps `default_root` selected
    // and fails its own load, instead of silently falling back to the legacy single checkpoint.
    if std::fs::symlink_metadata(default_root.join("index.json")).is_ok() {
        return Ok(default_root);
    }
    // Legacy single-checkpoint override, only until a registry is installed.
    if let Some(dir) = env_path("EG_JUDGE_MODEL") {
        return Ok(dir);
    }
    Ok(default_root)
}

fn env_path(name: &str) -> Option<PathBuf> {
    match std::env::var(name) {
        Ok(value) if !value.is_empty() => Some(PathBuf::from(value)),
        _ => None,
    }
}

fn home() -> Result<PathBuf> {
    std::env::var("HOME")
        .map(PathBuf::from)
        .map_err(|_| Error::Input("HOME is unset; pass --model".to_string()))
}

/// Resolve inline flags, `*-file` flags, or (as the last resort) a single JSON
/// pair on stdin. `--stdin` batches go through `batch::read_stdin_pairs`.
fn read_pair(
    text_a: &Option<String>,
    text_b: &Option<String>,
    text_a_file: &Option<PathBuf>,
    text_b_file: &Option<PathBuf>,
) -> Result<PairPayload> {
    if text_a.is_none() && text_b.is_none() && text_a_file.is_none() && text_b_file.is_none() {
        let buffer = batch::read_stdin_capped()?;
        if buffer.trim().is_empty() {
            return Err(Error::Input(
                "no input: pass --text-a/--text-b, their *-file forms, or JSON on stdin"
                    .to_string(),
            ));
        }
        return Ok(serde_json::from_str(&buffer)?);
    }
    let text_a = read_one(text_a, text_a_file, "first text")?;
    let text_b = read_one(text_b, text_b_file, "second text")?;
    Ok(PairPayload { text_a, text_b })
}

fn read_one(inline: &Option<String>, file: &Option<PathBuf>, label: &str) -> Result<String> {
    if let Some(text) = inline {
        return Ok(text.clone());
    }
    if let Some(path) = file {
        return crate::batch::read_regular_capped(path, 1024 * 1024);
    }

    Err(Error::Input(format!(
        "missing {label}: pass the inline flag or its *-file form"
    )))
}
