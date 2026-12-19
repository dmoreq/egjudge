//! Language registry: one checkpoint per source language.

use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};
use std::time::UNIX_EPOCH;

use serde::{Deserialize, Serialize};

use crate::error::{CoreError, Result};
use crate::io::read_regular_capped;
use crate::syntax::DEFAULT_BI_MAX_LEN;

/// Language served when the registry has no `index.json`.
pub const FALLBACK_LANGUAGE: &str = "python";

/// Default calibrated similarity threshold for a known language.
pub fn default_language_threshold(lang: &str) -> f32 {
    match lang {
        "typescript" | "javascript" => 0.65,
        _ => 0.5,
    }
}

/// Default bi-encoder token budget for a known language.
pub fn default_language_max_len(lang: &str) -> usize {
    match lang {
        "typescript" | "javascript" => 1024,
        _ => DEFAULT_BI_MAX_LEN,
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct LanguageSpec {
    pub dir: String,
    #[serde(default)]
    pub checkpoint: Option<String>,
    #[serde(default)]
    pub threshold: Option<f32>,
    #[serde(default)]
    pub max_len: Option<usize>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Index {
    #[serde(default = "default_schema")]
    pub schema: u32,
    #[serde(default)]
    pub default: Option<String>,
    #[serde(default)]
    pub languages: BTreeMap<String, LanguageSpec>,
}

fn default_schema() -> u32 {
    1
}

#[derive(Debug, Clone)]
pub struct Registry {
    root: PathBuf,
    index: Index,
    has_index: bool,
    index_stamp: String,
}

#[derive(Debug, Serialize)]
pub struct RegistryDescription<'a> {
    pub schema: u32,
    pub root: String,
    pub default: &'a str,
    pub languages: Vec<LanguageDescription<'a>>,
}

#[derive(Debug, Serialize)]
pub struct LanguageDescription<'a> {
    pub language: &'a str,
    pub dir: &'a str,
    pub checkpoint: Option<&'a str>,
    pub threshold: Option<f64>,
    pub max_len: usize,
    pub default: bool,
}

impl Registry {
    /// Discover the model registry root from `$EG_ENGRAM_MODELS`, `~/.engram/judge/models`,
    /// or `$EG_JUDGE_MODEL` (single-checkpoint fallback).
    pub fn discover() -> Result<Self> {
        let root = resolve_model_dir(None)?;
        Self::load(&root)
    }

    /// Load a registry root. Without `index.json` the root is a single checkpoint.
    pub fn load(root: &Path) -> Result<Self> {
        let path = root.join("index.json");
        match std::fs::symlink_metadata(&path) {
            Ok(_) => {}
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return Ok(Self {
                    root: root.to_path_buf(),
                    index: Index {
                        schema: 1,
                        default: Some(FALLBACK_LANGUAGE.to_string()),
                        languages: BTreeMap::from([(
                            FALLBACK_LANGUAGE.to_string(),
                            LanguageSpec {
                                dir: ".".to_string(),
                                checkpoint: None,
                                threshold: None,
                                max_len: None,
                            },
                        )]),
                    },
                    has_index: false,
                    index_stamp: "0-0".to_string(),
                });
            }
            Err(err) => return Err(CoreError::Input(format!("{}: {err}", path.display()))),
        }
        let canon_root = std::fs::canonicalize(root)
            .map_err(|e| CoreError::Input(format!("{}: {e}", root.display())))?;
        let text = read_regular_capped(&path, 256 * 1024)?;
        let mut index: Index = serde_json::from_str(&text)
            .map_err(|e| CoreError::Input(format!("{}: {e}", path.display())))?;
        validate_index(&path, &canon_root, &mut index)?;
        let index_stamp = file_stamp(&path);
        Ok(Self {
            root: canon_root,
            index,
            has_index: true,
            index_stamp,
        })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn default_language(&self) -> &str {
        self.index.default.as_deref().unwrap_or(FALLBACK_LANGUAGE)
    }

    pub fn contains(&self, lang: &str) -> bool {
        self.index.languages.contains_key(lang)
    }

    /// Resolve the language to serve: the requested one, else the registry default.
    pub fn resolve(&self, requested: Option<&str>) -> Result<Language> {
        let name = requested.unwrap_or_else(|| self.default_language());
        let spec = self.index.languages.get(name).ok_or_else(|| {
            CoreError::Input(format!(
                "language {name:?} is not installed; available: {}",
                self.names().join(", ")
            ))
        })?;
        let dir = if self.has_index {
            validate_relative_dir(&self.root, &spec.dir)
                .map_err(|msg| CoreError::Input(format!("{name}.dir: {msg}")))?
        } else {
            self.root.join(&spec.dir)
        };
        let ckpt = spec.checkpoint.as_deref().unwrap_or(spec.dir.as_str());
        let thresh = spec
            .threshold
            .unwrap_or_else(|| default_language_threshold(name));
        let mlen = spec
            .max_len
            .unwrap_or_else(|| default_language_max_len(name));
        let weights_stamp = file_stamp(&dir.join("model.safetensors"));
        let lazy_stamp = file_stamp(&dir.join("lazy.json"));
        let model_stamp = format!(
            "{name}|{ckpt}|{thresh:.4}|{mlen}|{}|{weights_stamp}|{lazy_stamp}",
            self.index_stamp
        );
        Ok(Language {
            name: name.to_string(),
            dir,
            checkpoint: spec.checkpoint.clone(),
            threshold: spec.threshold,
            max_len: spec.max_len,
            model_stamp,
        })
    }

    pub fn names(&self) -> Vec<String> {
        self.index.languages.keys().cloned().collect()
    }

    pub fn stamps_differ(&self, other: &Self) -> bool {
        if self.root != other.root || self.index.languages.len() != other.index.languages.len() {
            return true;
        }
        self.index.languages.keys().any(|name| {
            let a = self.resolve(Some(name)).ok().map(|l| l.model_stamp);
            let b = other.resolve(Some(name)).ok().map(|l| l.model_stamp);
            a != b
        })
    }

    pub fn describe(&self) -> RegistryDescription<'_> {
        let default = self.default_language();
        let languages = self
            .index
            .languages
            .iter()
            .map(|(name, spec)| LanguageDescription {
                language: name.as_str(),
                dir: spec.dir.as_str(),
                checkpoint: spec.checkpoint.as_deref(),
                threshold: spec.threshold.map(round_threshold),
                max_len: spec
                    .max_len
                    .unwrap_or_else(|| default_language_max_len(name.as_str())),
                default: name.as_str() == default,
            })
            .collect();
        RegistryDescription {
            schema: self.index.schema,
            root: self.root.display().to_string(),
            default,
            languages,
        }
    }
}

/// Resolve the model registry directory from explicit CLI override or environment.
pub fn resolve_model_dir(explicit: Option<PathBuf>) -> Result<PathBuf> {
    if let Some(dir) = explicit {
        return Ok(dir);
    }
    if let Some(dir) = env_path("EG_ENGRAM_MODELS") {
        return Ok(dir);
    }
    let Ok(home) = std::env::var("HOME").map(PathBuf::from) else {
        return env_path("EG_JUDGE_MODEL")
            .ok_or_else(|| CoreError::Input("HOME is unset; pass --model".to_string()));
    };
    let default_root = home.join(".engram").join("judge").join("models");
    if std::fs::symlink_metadata(default_root.join("index.json")).is_ok() {
        return Ok(default_root);
    }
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

/// Round an `f32` threshold to the 4 decimals the JSON surface publishes.
pub fn round_threshold(value: f32) -> f64 {
    (f64::from(value) * 10_000.0).round() / 10_000.0
}

fn file_stamp(path: &Path) -> String {
    std::fs::symlink_metadata(path)
        .ok()
        .filter(|meta| meta.file_type().is_file())
        .map(|meta| {
            let mtime = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            format!("{}-{mtime}", meta.len())
        })
        .unwrap_or_else(|| "0-0".to_string())
}

fn validate_index(path: &Path, canon_root: &Path, index: &mut Index) -> Result<()> {
    if index.schema != 1 {
        return Err(CoreError::Input(format!(
            "{}: unsupported schema {} (expected 1)",
            path.display(),
            index.schema
        )));
    }
    if index.languages.is_empty() {
        return Err(CoreError::Input(format!(
            "{}: languages is empty",
            path.display()
        )));
    }
    for (name, spec) in &index.languages {
        validate_relative_dir(canon_root, &spec.dir)
            .map_err(|msg| CoreError::Input(format!("{}: {name}.dir: {msg}", path.display())))?;
        if let Some(threshold) = spec.threshold {
            if !(0.0..=1.0).contains(&threshold) {
                return Err(CoreError::Input(format!(
                    "{}: {name}.threshold must be in [0, 1], got {threshold}",
                    path.display()
                )));
            }
        }
    }
    let default = index.default.clone().unwrap_or_else(|| {
        index
            .languages
            .keys()
            .next()
            .cloned()
            .unwrap_or_else(|| FALLBACK_LANGUAGE.to_string())
    });
    if !index.languages.contains_key(&default) {
        return Err(CoreError::Input(format!(
            "{}: default language {default:?} is not listed",
            path.display()
        )));
    }
    index.default = Some(default);
    Ok(())
}

fn validate_relative_dir(canon_root: &Path, raw: &str) -> std::result::Result<PathBuf, String> {
    if raw.is_empty() || raw.contains('\\') {
        return Err("must be a non-empty forward-slash relative path".to_string());
    }
    let rel = Path::new(raw);
    if rel.is_absolute() {
        return Err("absolute paths are forbidden".to_string());
    }
    for component in rel.components() {
        if !matches!(component, Component::Normal(_) | Component::CurDir) {
            return Err("parent or root path traversal is forbidden".to_string());
        }
    }
    let joined = canon_root.join(rel);
    let canon = std::fs::canonicalize(&joined).map_err(|e| format!("{}: {e}", joined.display()))?;
    if !canon.starts_with(canon_root) {
        return Err("symlink escapes registry root".to_string());
    }
    Ok(canon)
}

/// One resolved language: where its checkpoint lives and how to decide.
#[derive(Debug, Clone)]
pub struct Language {
    pub name: String,
    pub dir: PathBuf,
    pub checkpoint: Option<String>,
    pub threshold: Option<f32>,
    pub max_len: Option<usize>,
    pub model_stamp: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bare_checkpoint_root_serves_python() {
        let registry = Registry::load(Path::new("/nonexistent/checkpoint")).unwrap();
        assert_eq!(registry.default_language(), FALLBACK_LANGUAGE);
        let language = registry.resolve(None).unwrap();
        assert_eq!(language.name, "python");
        assert_eq!(language.dir, PathBuf::from("/nonexistent/checkpoint"));
    }

    #[test]
    fn unknown_language_lists_available_names() {
        let registry = Registry::load(Path::new("/nonexistent/checkpoint")).unwrap();
        let err = registry.resolve(Some("rust")).unwrap_err().to_string();
        assert!(err.contains("not installed"), "{err}");
        assert!(err.contains("python"), "{err}");
    }

    #[test]
    fn index_parses_optional_per_language_max_len() {
        let index: Index = serde_json::from_str(
            r#"{"schema":1,"default":"python","languages":{
                "python":{"dir":"python-6l","threshold":0.52},
                "rust":{"dir":"rust-6l","threshold":0.53,"max_len":2048}
            }}"#,
        )
        .unwrap();
        assert_eq!(index.languages["python"].max_len, None);
        assert_eq!(index.languages["rust"].max_len, Some(2048));
    }
}
