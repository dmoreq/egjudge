//! Bi-encoder path: one pooled vector per text, compared with cosine similarity.

use std::borrow::Cow;
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use engram_judge_core::veto::{check_veto, VetoMode};
use serde::Serialize;

use crate::device::{DeviceChoice, DevicePreference};
use crate::embed_cache::EmbedCache;
use crate::error::{Error, Result};
use crate::model::EncoderModel;
use crate::tokenizer::PromptTokenizer;

pub use engram_judge_core::syntax::{cosine, syntax_factor, DEFAULT_BI_MAX_LEN, MAX_BI_MAX_LEN};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EmbedTask {
    #[default]
    Code,
    Query,
    Memory,
}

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
    pub vetoed: bool,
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

    pub fn set_cache_capacity(&mut self, capacity: usize) {
        self.cache = EmbedCache::new(capacity);
    }

    fn apply_task_prefix<'a>(&self, task: EmbedTask, text: &'a str) -> Cow<'a, str> {
        let prefixes = &self.model.config().meta.task_prefixes;
        let prefix = match task {
            EmbedTask::Code => prefixes.code.as_str(),
            EmbedTask::Query => prefixes.query.as_str(),
            EmbedTask::Memory => prefixes.memory.as_str(),
        };
        if prefix.is_empty() {
            Cow::Borrowed(text)
        } else {
            Cow::Owned(format!("{prefix}{text}"))
        }
    }

    pub fn embed(&mut self, text: &str) -> Result<Vec<f32>> {
        self.embed_with_task(EmbedTask::Code, text)
    }

    pub fn embed_with_task(&mut self, task: EmbedTask, text: &str) -> Result<Vec<f32>> {
        let effective = self.apply_task_prefix(task, text);
        if let Some(cached) = self.cache.get(&effective, self.max_len) {
            return Ok(cached);
        }
        let ids = self
            .tokenizer
            .encode_with_specials(&effective, self.max_len)?;
        let vec = self.model.embed(&ids)?;
        self.cache.insert(&effective, self.max_len, vec.clone());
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
        self.embed_batch_with_task(EmbedTask::Code, texts)
    }

    pub fn embed_batch_with_task(
        &mut self,
        task: EmbedTask,
        texts: &[&str],
    ) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let effective: Vec<Cow<'_, str>> = texts
            .iter()
            .map(|t| self.apply_task_prefix(task, t))
            .collect();
        let mut results: Vec<Option<Vec<f32>>> = vec![None; texts.len()];
        let mut miss_indices = Vec::new();
        let mut miss_seqs = Vec::new();
        for (i, text) in effective.iter().enumerate() {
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
                self.cache
                    .insert(&effective[idx], self.max_len, vec.clone());
                results[idx] = Some(vec);
            }
        }
        Ok(results.into_iter().map(|v| v.expect("filled")).collect())
    }

    pub fn similarity(&mut self, first: &str, second: &str) -> Result<SimilarityVerdict> {
        self.similarity_with_veto("python", first, second, VetoMode::Off)
    }

    pub fn similarity_with_veto(
        &mut self,
        lang: &str,
        first: &str,
        second: &str,
        veto_mode: VetoMode,
    ) -> Result<SimilarityVerdict> {
        let started = Instant::now();
        if check_veto(first, second, lang, veto_mode).is_vetoed() {
            return Ok(build_vetoed_verdict(
                self.threshold,
                self.device_name(),
                started,
            ));
        }
        let left = self.embed(first)?;
        let right = self.embed(second)?;
        Ok(score_vectors(
            &left,
            &right,
            first,
            second,
            self.threshold,
            self.device_name(),
            started,
        ))
    }

    /// Score a batch of pairs: pre-checks veto, runs one deduplicated `embed_batch`,
    /// then scores all non-vetoed pairs.
    pub fn similarity_batch(
        &mut self,
        lang: &str,
        pairs: &[(&str, &str)],
        veto_mode: VetoMode,
    ) -> Result<Vec<SimilarityVerdict>> {
        if pairs.is_empty() {
            return Ok(Vec::new());
        }
        let started = Instant::now();
        let mut vetoed = vec![false; pairs.len()];
        let mut unique_texts: Vec<&str> = Vec::new();
        let mut seen: HashMap<&str, usize> = HashMap::new();
        let mut pair_slots: Vec<Option<(usize, usize)>> = Vec::with_capacity(pairs.len());
        for (i, &(a, b)) in pairs.iter().enumerate() {
            if check_veto(a, b, lang, veto_mode).is_vetoed() {
                vetoed[i] = true;
                pair_slots.push(None);
                continue;
            }
            let ia = *seen.entry(a).or_insert_with(|| {
                unique_texts.push(a);
                unique_texts.len() - 1
            });
            let ib = *seen.entry(b).or_insert_with(|| {
                unique_texts.push(b);
                unique_texts.len() - 1
            });
            pair_slots.push(Some((ia, ib)));
        }
        let vecs = self.embed_batch(&unique_texts)?;
        let mut out = Vec::with_capacity(pairs.len());
        for (i, &(a, b)) in pairs.iter().enumerate() {
            if vetoed[i] {
                out.push(build_vetoed_verdict(
                    self.threshold,
                    self.device_name(),
                    started,
                ));
            } else {
                let (ia, ib) = pair_slots[i].expect("non-vetoed pair");
                out.push(score_vectors(
                    &vecs[ia],
                    &vecs[ib],
                    a,
                    b,
                    self.threshold,
                    self.device_name(),
                    started,
                ));
            }
        }
        Ok(out)
    }
}

fn build_vetoed_verdict(
    threshold: f32,
    device: &'static str,
    started: Instant,
) -> SimilarityVerdict {
    let latency_ms = started.elapsed().as_secs_f64() * 1000.0;
    SimilarityVerdict {
        decision: "distinct",
        similarity: 0.0,
        threshold,
        latency_ms: (latency_ms * 10.0).round() / 10.0,
        device,
        vetoed: true,
        index: None,
    }
}

fn score_vectors(
    left: &[f32],
    right: &[f32],
    first: &str,
    second: &str,
    threshold: f32,
    device: &'static str,
    started: Instant,
) -> SimilarityVerdict {
    let raw = cosine(left, right);
    let similarity = raw * syntax_factor(first, second);
    let latency_ms = started.elapsed().as_secs_f64() * 1000.0;
    SimilarityVerdict {
        decision: if similarity >= threshold {
            "duplicate"
        } else {
            "distinct"
        },
        similarity: (f64::from(similarity) * 1000.0).round() as f32 / 1000.0,
        threshold,
        latency_ms: (latency_ms * 10.0).round() / 10.0,
        device,
        vetoed: false,
        index: None,
    }
}
