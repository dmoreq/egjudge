//! Subcommand execution: resolve inputs, load once, print one JSON line.

use std::path::PathBuf;

use engram_judge_core::languages::{round_threshold, Language, Registry};
use engram_judge_core::recipe::Recipe;
use engram_judge_core::veto::VetoMode;
use serde::Serialize;
use serde_json::json;

use crate::batch::{self, validate_pair, validate_text, PairPayload};
use crate::bi_encoder::BiEncoder;
use crate::cli::{Cli, CliVetoMode, Command};
use crate::device::DevicePreference;
use crate::engine::{resolve_max_len, resolve_threshold, DEFAULT_THRESHOLD};
use crate::error::{Error, Result};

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

fn resolve_veto(no_veto: bool, mode: CliVetoMode) -> VetoMode {
    if no_veto {
        VetoMode::Off
    } else {
        mode.into()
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
            max_loaded,
            warmup,
            no_veto,
            veto_mode,
            no_cache,
            task,
            ..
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
                veto_mode: resolve_veto(*no_veto, *veto_mode),
                cache_capacity: if *no_cache { 0 } else { 2048 },
                task: crate::bi_encoder::EmbedTask::from(*task),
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
    /// Behavioral veto mode for similarity verdicts.
    pub veto_mode: VetoMode,
    /// Embedding cache capacity (`0` disables caching).
    pub cache_capacity: usize,
    /// Task prefix selector for `embed` / `embed_batch` requests.
    pub task: crate::bi_encoder::EmbedTask,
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
        no_veto,
        veto_mode,
        no_cache,
    } = command
    else {
        unreachable!("similarity_command called with another subcommand")
    };
    let effective_veto = resolve_veto(*no_veto, *veto_mode);
    if *stdin {
        let pairs = batch::read_stdin_pairs()?;
        let mut encoder = cfg.load_encoder(*threshold)?;
        if *no_cache {
            encoder.set_cache_capacity(0);
        }
        let multi = pairs.len() > 1;
        let refs: Vec<(&str, &str)> = pairs
            .iter()
            .map(|p| (p.text_a.as_str(), p.text_b.as_str()))
            .collect();
        let verdicts = encoder.similarity_batch(&cfg.language.name, &refs, effective_veto)?;
        for (index, mut verdict) in verdicts.into_iter().enumerate() {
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
    if *no_cache {
        encoder.set_cache_capacity(0);
    }
    let verdict = encoder.similarity_with_veto(
        &cfg.language.name,
        &pair.text_a,
        &pair.text_b,
        effective_veto,
    )?;
    print_verdict(cfg, &verdict)
}

fn embed_command(cfg: &LoadConfig, command: &Command) -> Result<()> {
    let Command::Embed {
        text,
        text_file,
        stdin,
        max_len: _,
        no_cache,
        task,
    } = command
    else {
        unreachable!("embed_command called with another subcommand")
    };
    let embed_task = crate::bi_encoder::EmbedTask::from(*task);
    if *stdin {
        let texts = batch::read_stdin_texts()?;
        let mut encoder = cfg.load_encoder(None)?;
        if *no_cache {
            encoder.set_cache_capacity(0);
        }
        let multi = texts.len() > 1;
        let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
        let batch = encoder.embed_batch_tracked(embed_task, &refs)?;
        for (index, (embedding, truncated)) in batch
            .embeddings
            .into_iter()
            .zip(batch.truncated)
            .enumerate()
        {
            let verdict = crate::bi_encoder::EmbedVerdict {
                dim: embedding.len(),
                device: encoder.device_name(),
                checkpoint: encoder.checkpoint().to_string(),
                embedding,
                truncated,
                index: multi.then_some(index),
            };
            print_verdict(cfg, &verdict)?;
        }
        return Ok(());
    }
    let value = read_one(text, text_file, "text")?;
    validate_text(&value)?;
    let mut encoder = cfg.load_encoder(None)?;
    if *no_cache {
        encoder.set_cache_capacity(0);
    }
    let verdict = encoder.embed_verdict_with_task(embed_task, &value, None)?;
    print_verdict(cfg, &verdict)
}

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
    let effective = resolve_threshold(None, cfg.threshold, cfg.recipe_threshold);
    let _ = DEFAULT_THRESHOLD;
    emit(
        &json!({
            "device": choice.name,
            "fallback_reason": choice.fallback_reason,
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
    engram_judge_core::languages::resolve_model_dir(explicit).map_err(Error::from)
}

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
        return crate::batch::read_regular_capped(path, 1024 * 1024).map_err(Error::from);
    }

    Err(Error::Input(format!(
        "missing {label}: pass the inline flag or its *-file form"
    )))
}
