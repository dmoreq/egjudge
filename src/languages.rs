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
use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::error::{Error, Result};

/// Language served when the registry has no `index.json`.
pub const FALLBACK_LANGUAGE: &str = "python";

#[derive(Debug, Clone, Deserialize)]
pub struct LanguageSpec {
    /// Checkpoint directory, relative to the registry root.
    pub dir: String,
    /// Checkpoint label echoed in verdicts.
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
}

impl Registry {
    /// Load a registry root. Without `index.json` the root is a single checkpoint.
    pub fn load(root: &Path) -> Result<Self> {
        let path = root.join("index.json");
        if !path.exists() {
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
            });
        }
        let text = std::fs::read_to_string(&path)
            .map_err(|e| Error::Input(format!("{}: {e}", path.display())))?;
        let index: Index = serde_json::from_str(&text)
            .map_err(|e| Error::Input(format!("{}: {e}", path.display())))?;
        if index.languages.is_empty() {
            return Err(Error::Input(format!(
                "{}: languages is empty",
                path.display()
            )));
        }
        for (name, spec) in &index.languages {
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
        Ok(Self {
            root: root.to_path_buf(),
            index,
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
        Ok(Language {
            name: name.to_string(),
            dir: self.root.join(&spec.dir),
            checkpoint: spec.checkpoint.clone(),
            threshold: spec.threshold,
            max_len: spec.max_len,
        })
    }

    pub fn names(&self) -> Vec<String> {
        self.index.languages.keys().cloned().collect()
    }

    pub fn describe(&self) -> serde_json::Value {
        let mut entries = Vec::new();
        for (name, spec) in &self.index.languages {
            entries.push(serde_json::json!({
                "language": name,
                "dir": spec.dir,
                "checkpoint": spec.checkpoint,
                "threshold": spec.threshold.map(|t| (f64::from(t) * 10_000.0).round() / 10_000.0),
                "default": Some(name.as_str()) == self.index.default.as_deref(),
            }));
        }
        serde_json::json!({
            "schema": self.index.schema,
            "root": self.root.display().to_string(),
            "default": self.default_language(),
            "languages": entries,
        })
    }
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
