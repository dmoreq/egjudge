//! Bi-encoder path: one pooled vector per text, compared with cosine similarity.
//!
//! This is the shape a sentence-encoder clone detector (for example a fine-tuned ModernBERT)
//! ships in. It also matches how an agent compares a new snippet against an index: encode the
//! new side once, then compare against cached vectors.

use std::path::Path;
use std::time::Instant;

use serde::Serialize;

use crate::device::{DeviceChoice, DevicePreference};
use crate::embed_cache::EmbedCache;
use crate::error::{Error, Result};
use crate::model::EncoderModel;
use crate::tokenizer::PromptTokenizer;

pub const DEFAULT_BI_MAX_LEN: usize = 512;
pub const MAX_BI_MAX_LEN: usize = 8192;

const LENGTH_PENALTY_TIERS: &[(usize, f32)] = &[(8, 0.72), (16, 0.88), (32, 0.96)];
const DIVERSITY_PENALTY_TIERS: &[(f32, f32)] = &[(0.55, 0.85), (0.75, 0.94)];

#[derive(Debug, Serialize)]
pub struct EmbedVerdict {
    pub dim: usize,
    pub device: &'static str,
    pub checkpoint: String,
    pub embedding: Vec<f32>,
    /// Position in a `--stdin` NDJSON batch; absent for a single text or `serve`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub index: Option<usize>,
}

#[derive(Debug, Serialize)]
pub struct SimilarityVerdict {
    pub decision: &'static str,
    pub similarity: f32,
    pub threshold: f32,
    pub latency_ms: f64,
    pub device: &'static str,
    /// Position in a `--stdin` NDJSON batch; absent for a single pair.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub index: Option<usize>,
}

pub struct BiEncoder {
    model: EncoderModel,
    tokenizer: PromptTokenizer,
    cache: EmbedCache,
    threshold: f32,
    max_len: usize,
}

impl BiEncoder {
    pub fn load(
        model_dir: &Path,
        preference: DevicePreference,
        dtype: candle_core::DType,
        threshold: f32,
        max_len: usize,
    ) -> Result<Self> {
        let choice = DeviceChoice::select(preference)?;
        Self::load_on_device(
            model_dir,
            choice.device,
            choice.name,
            dtype,
            threshold,
            max_len,
        )
    }

    pub fn load_on_device(
        model_dir: &Path,
        device: candle_core::Device,
        device_name: &'static str,
        dtype: candle_core::DType,
        threshold: f32,
        max_len: usize,
    ) -> Result<Self> {
        if !(0.0..=1.0).contains(&threshold) {
            return Err(Error::Input(format!(
                "threshold must be in [0, 1], got {threshold}"
            )));
        }
        let model = EncoderModel::load(model_dir, device, device_name, dtype)?;
        let tokenizer = PromptTokenizer::load(model_dir, &model.config().encoder)?;
        Ok(Self {
            model,
            tokenizer,
            cache: EmbedCache::default(),
            threshold,
            max_len: max_len.clamp(8, MAX_BI_MAX_LEN),
        })
    }

    pub fn device_name(&self) -> &'static str {
        self.model.device_name()
    }

    pub fn checkpoint(&self) -> &str {
        self.model.checkpoint()
    }

    pub fn threshold(&self) -> f32 {
        self.threshold
    }

    pub fn embed(&mut self, text: &str) -> Result<Vec<f32>> {
        if let Some(cached) = self.cache.get(text, self.max_len) {
            return Ok(cached);
        }
        let ids = self.tokenizer.encode_with_specials(text, self.max_len)?;
        let vec = self.model.embed(&ids)?;
        self.cache.insert(text, self.max_len, vec.clone());
        Ok(vec)
    }

    pub fn embed_verdict(&mut self, text: &str, index: Option<usize>) -> Result<EmbedVerdict> {
        let embedding = self.embed(text)?;
        Ok(EmbedVerdict {
            dim: embedding.len(),
            device: self.device_name(),
            checkpoint: self.checkpoint().to_string(),
            embedding,
            index,
        })
    }

    pub fn embed_batch(&mut self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let mut results: Vec<Option<Vec<f32>>> = vec![None; texts.len()];
        let mut miss_indices = Vec::new();
        let mut miss_seqs = Vec::new();
        for (i, &text) in texts.iter().enumerate() {
            if let Some(cached) = self.cache.get(text, self.max_len) {
                results[i] = Some(cached);
            } else {
                miss_seqs.push(self.tokenizer.encode_with_specials(text, self.max_len)?);
                miss_indices.push(i);
            }
        }
        if !miss_seqs.is_empty() {
            let computed = self.model.embed_batch(miss_seqs)?;
            for (idx, vec) in miss_indices.into_iter().zip(computed) {
                self.cache.insert(texts[idx], self.max_len, vec.clone());
                results[idx] = Some(vec);
            }
        }
        Ok(results.into_iter().map(|v| v.expect("filled")).collect())
    }

    pub fn similarity(&mut self, first: &str, second: &str) -> Result<SimilarityVerdict> {
        let started = Instant::now();
        let left = self.embed(first)?;
        let right = self.embed(second)?;
        let raw = cosine(&left, &right);
        // The decision uses the syntax-adjusted similarity: short snippets and
        // boilerplate-heavy code sit on an inflated cosine baseline, so the
        // raw cosine alone cannot separate them from real clones.
        let similarity = raw * syntax_factor(first, second);
        let latency_ms = started.elapsed().as_secs_f64() * 1000.0;
        Ok(SimilarityVerdict {
            decision: if similarity >= self.threshold {
                "duplicate"
            } else {
                "distinct"
            },
            similarity: (f64::from(similarity) * 1000.0).round() as f32 / 1000.0,
            threshold: self.threshold,
            latency_ms: (latency_ms * 10.0).round() / 10.0,
            device: self.model.device_name(),
            index: None,
        })
    }
}

/// One lowercase alphanumeric word token; the cheap stand-in for tokenizer
/// ids the penalty needs (the real tokenizer must not run on the raw text
/// twice).
fn word_tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    for c in text.chars() {
        if c.is_ascii_alphanumeric() || c == '_' {
            current.push(c.to_ascii_lowercase());
        } else if !current.is_empty() {
            out.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        out.push(current);
    }
    out
}

/// Deterministic post-cosine syntax penalty. Unrelated short snippets share
/// the language's boilerplate frame (`fn`, braces, `let`, loop keywords), which
/// puts their cosine baseline near 0.7 — above any usable clone threshold. Two
/// measurable shape signals separate that frame from real clones:
///
/// - length: a true clone carries the same logic in both snippets; boilerplate
///   one-liners have almost nothing else, so very short pairs are penalised;
/// - repetition: loop/accumulator boilerplate repeats the same few keywords,
///   lowering the distinct-token ratio of the pair.
///
/// The factors are multiplicative and never inflate the similarity: every
/// factor is <= 1.0, so a high raw cosine can only move down, never up.
pub fn syntax_factor(first: &str, second: &str) -> f32 {
    let left = word_tokens(first);
    let right = word_tokens(second);
    let shorter = left.len().min(right.len());
    let len_factor = LENGTH_PENALTY_TIERS
        .iter()
        .find(|(limit, _)| shorter < *limit)
        .map_or(1.0, |(_, f)| *f);
    let diversity = |tokens: &[String]| -> f32 {
        if tokens.is_empty() {
            return 1.0;
        }
        let mut seen = tokens.to_vec();
        seen.sort();
        seen.dedup();
        seen.len() as f32 / tokens.len() as f32
    };
    let repetition = diversity(&left).min(diversity(&right));
    let div_factor = DIVERSITY_PENALTY_TIERS
        .iter()
        .find(|(limit, _)| repetition < *limit)
        .map_or(1.0, |(_, f)| *f);
    len_factor * div_factor
}

/// Cosine similarity for already L2-normalised vectors is a dot product; clamp to [-1, 1].
pub fn cosine(left: &[f32], right: &[f32]) -> f32 {
    if left.len() != right.len() {
        return 0.0;
    }
    let dot: f32 = left.iter().zip(right).map(|(a, b)| a * b).sum();
    dot.clamp(-1.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::{cosine, syntax_factor, word_tokens};

    #[test]
    fn cosine_of_identical_vectors_is_one() {
        let v = vec![0.6, 0.8];
        assert!((cosine(&v, &v) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn cosine_of_orthogonal_vectors_is_zero() {
        assert!(cosine(&[1.0, 0.0], &[0.0, 1.0]).abs() < 1e-6);
    }

    #[test]
    fn length_mismatch_is_zero_not_a_panic() {
        assert_eq!(cosine(&[1.0], &[1.0, 2.0]), 0.0);
    }

    #[test]
    fn word_tokens_are_lowercase_alphanumeric_runs() {
        let tokens = word_tokens("fn foo_Bar() { 1 + 1 }");
        assert_eq!(tokens, vec!["fn", "foo_bar", "1", "1"]);
    }

    #[test]
    fn one_liner_pairs_are_penalised_hard() {
        // The plan's acceptance pair: two tiny unrelated snippets must land
        // far below the calibrated threshold even on a 0.69 raw cosine.
        let factor = syntax_factor("fn foo() { 1 + 1 }", "fn bar() { println!(\"hello\"); }");
        assert!((factor - 0.72).abs() < 1e-6, "{factor}");
        assert!(
            (0.69 * factor) < 0.55,
            "adjusted {} must stay distinct",
            0.69 * factor
        );
    }

    #[test]
    fn full_function_pairs_keep_their_similarity() {
        let a = "fn total(xs: &[u32]) -> u32 {\n    let mut acc = 0;\n    for x in xs { acc += *x; }\n    acc\n}";
        let b = "fn sum_all(values: &[u32]) -> u32 {\n    let mut total = 0;\n    for value in values { total += *value; }\n    total\n}";
        let factor = syntax_factor(a, b);
        assert!(
            factor > 0.85,
            "real clones must keep most of their signal: {factor}"
        );
    }

    #[test]
    fn repetitive_boilerplate_is_penalised() {
        // Heavy keyword repetition (diversity < 0.55) stacks the repetition
        // tier on the length tier.
        let a = "for x in xs {\n    for x in xs {\n        for x in xs {\n        }\n    }\n}";
        let b = "for i in is {\n    for i in is {\n        for i in is {\n        }\n    }\n}";
        let factor = syntax_factor(a, b);
        assert!(
            factor < 0.80,
            "repetitive boilerplate must be penalised: {factor}"
        );
    }

    #[test]
    fn moderate_repetition_is_penalised_lightly() {
        let a = "for x in xs {\n    let mut acc = 0;\n    acc += x;\n}";
        let b = "for i in is {\n    let mut sum = 0;\n    sum += i;\n}";
        let factor = syntax_factor(a, b);
        assert!(
            (0.80..=0.95).contains(&factor),
            "moderate repetition: {factor}"
        );
    }

    #[test]
    fn penalty_never_inflates_similarity() {
        let factor = syntax_factor(
            "fn a() { long enough body here }",
            "fn b() { long enough body here }",
        );
        assert!(factor <= 1.0);
    }
}
