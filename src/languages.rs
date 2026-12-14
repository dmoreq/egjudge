//! Language registry: one checkpoint per source language.
//!
//! `engram-judge` ships a model per language. A registry root holds an `index.json` that names the
//! default language and maps each language to its checkpoint directory and decision threshold:
//!
//! ```json
//! {"schema": 1, "default": "python",
//!  "languages": {"python": {"dir": "python", "checkpoint": "python-6l", "threshold": 0.52}}}
//! ```
//!
//! A root without `index.json` is still accepted: the root itself is one checkpoint and serves a
//! single language (`python`) at the recipe threshold. That keeps `--model DIR` working for a bare
//! checkpoint and for every existing caller.

use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

/// Language served when the registry has no `index.json`.
pub const FALLBACK_LANGUAGE: &str = "python";

#[derive(Debug, Clone, Deserialize)]
pub struct LanguageSpec {
    /// Checkpoint directory, relative to the registry root.
    pub dir: String,
    /// Checkpoint label metadata (registry description); EmbedVerdict echoes lazy.json checkpoint.
    #[serde(default)]
    pub checkpoint: Option<String>,
    /// Decision threshold fitted on that language's dev slice.
    #[serde(default)]
    pub threshold: Option<f32>,
    /// Default token cap for this language when `--max-len` is omitted.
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
    /// Load a registry root. Without `index.json` the root is a single checkpoint.
    pub fn load(root: &Path) -> Result<Self> {
        let path = root.join("index.json");
        // Only a missing `index.json` means "bare checkpoint". A broken symlink, a directory, or
        // an oversized file is a corrupt install and must fail loudly instead of silently serving
        // the root as a bare `python` checkpoint.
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
                });
            }
            Err(err) => return Err(Error::Input(format!("{}: {err}", path.display()))),
        }
        let canon_root = std::fs::canonicalize(root)
            .map_err(|e| Error::Input(format!("{}: {e}", root.display())))?;
        let text = crate::batch::read_regular_capped(&path, 256 * 1024)?;
        let mut index: Index = serde_json::from_str(&text)
            .map_err(|e| Error::Input(format!("{}: {e}", path.display())))?;
        validate_index(&path, &canon_root, &mut index)?;
        Ok(Self {
            root: canon_root,
            index,
            has_index: true,
        })
    }

    pub fn default_language(&self) -> &str {
        self.index.default.as_deref().unwrap_or(FALLBACK_LANGUAGE)
    }

    /// Resolve the language to serve: the requested one, else the registry default.
    pub fn resolve(&self, requested: Option<&str>) -> Result<Language> {
        let name = requested.unwrap_or_else(|| self.default_language());
        let spec = self.index.languages.get(name).ok_or_else(|| {
            Error::Input(format!(
                "language {name:?} is not installed; available: {}",
                self.names().join(", ")
            ))
        })?;
        let dir = if self.has_index {
            validate_relative_dir(&self.root, &spec.dir)
                .map_err(|msg| Error::Input(format!("{name}.dir: {msg}")))?
        } else {
            self.root.join(&spec.dir)
        };
        Ok(Language {
            name: name.to_string(),
            dir,
            checkpoint: spec.checkpoint.clone(),
            threshold: spec.threshold,
            max_len: spec.max_len,
        })
    }

    pub fn names(&self) -> Vec<String> {
        self.index.languages.keys().cloned().collect()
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
                    .unwrap_or(crate::bi_encoder::DEFAULT_BI_MAX_LEN),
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

/// Round an `f32` threshold to the 4 decimals the JSON surface publishes, so `0.61f32` prints as
/// `0.61` instead of `0.6100000143051147`.
pub(crate) fn round_threshold(value: f32) -> f64 {
    (f64::from(value) * 10_000.0).round() / 10_000.0
}

fn validate_index(path: &Path, canon_root: &Path, index: &mut Index) -> Result<()> {
    if index.schema != 1 {
        return Err(Error::Input(format!(
            "{}: unsupported schema {} (expected 1)",
            path.display(),
            index.schema
        )));
    }
    if index.languages.is_empty() {
        return Err(Error::Input(format!(
            "{}: languages is empty",
            path.display()
        )));
    }
    for (name, spec) in &index.languages {
        validate_relative_dir(canon_root, &spec.dir)
            .map_err(|msg| Error::Input(format!("{}: {name}.dir: {msg}", path.display())))?;
        if let Some(threshold) = spec.threshold {
            if !(0.0..=1.0).contains(&threshold) {
                return Err(Error::Input(format!(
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
        return Err(Error::Input(format!(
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
