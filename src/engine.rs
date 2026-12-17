//! In-process multi-language inference engine with bounded LRU checkpoint caching.

use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::time::Instant;

use engram_judge_core::languages::Registry;
use engram_judge_core::syntax::{syntax_factor, DEFAULT_BI_MAX_LEN};
use engram_judge_core::veto::{check_veto_reason, VetoMode};
use serde::Serialize;

use crate::bi_encoder::{BiEncoder, EmbedTask, EmbedVerdict, SimilarityVerdict};
use crate::device::{DeviceChoice, DevicePreference};
use crate::embed_cache::CacheStats;
use crate::error::{Error, Result};

pub const DEFAULT_THRESHOLD: f32 = 0.5;

pub fn resolve_threshold(override_t: Option<f32>, lang: Option<f32>, recipe: Option<f32>) -> f32 {
    override_t.or(lang).or(recipe).unwrap_or(DEFAULT_THRESHOLD)
}

pub fn resolve_max_len(cli: Option<usize>, lang: Option<usize>) -> usize {
    cli.or(lang).unwrap_or(DEFAULT_BI_MAX_LEN)
}

#[derive(Debug, Clone)]
pub struct EngineOptions {
    pub preference: DevicePreference,
    pub dtype: candle_core::DType,
    pub max_loaded: usize,
    pub recipe_threshold: Option<f32>,
    pub max_len: Option<usize>,
    pub veto_mode: VetoMode,
    pub cache_capacity: usize,
    pub task: EmbedTask,
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self {
            preference: DevicePreference::Auto,
            dtype: candle_core::DType::F16,
            max_loaded: 3,
            recipe_threshold: None,
            max_len: None,
            veto_mode: VetoMode::SingleSite,
            cache_capacity: 2048,
            task: EmbedTask::Code,
        }
    }
}

#[derive(Debug, Serialize)]
pub struct EngineStats {
    pub device: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fallback_reason: Option<String>,
    pub max_loaded: usize,
    pub loaded_languages: Vec<String>,
    pub loads: u64,
    pub evictions: u64,
    pub total_load_ms: f64,
    pub load_ms: HashMap<String, f64>,
    pub cache: CacheStats,
}

/// Key bookkeeping for the encoder cache. `load` happens before eviction, so peak
/// residency is `max + 1`; that keeps a warm encoder alive when a replacement load fails.
struct Lru {
    max: usize,
    order: VecDeque<String>,
}

impl Lru {
    fn new(max: usize) -> Self {
        Self {
            max,
            order: VecDeque::new(),
        }
    }

    fn touch(&mut self, name: &str) -> Option<String> {
        self.order.retain(|key| key != name);
        self.order.push_back(name.to_string());
        if self.order.len() > self.max {
            self.order.pop_front()
        } else {
            None
        }
    }
}

fn admit<V>(loaded: &mut HashMap<String, V>, lru: &mut Lru, name: &str) -> bool {
    if let Some(evict) = lru.touch(name) {
        loaded.remove(&evict);
        return true;
    }
    false
}

pub struct JudgeEngine {
    registry: Registry,
    options: EngineOptions,
    device: Option<DeviceChoice>,
    loaded: HashMap<String, BiEncoder>,
    lru: Lru,
    loads: u64,
    evictions: u64,
    load_ms: HashMap<String, f64>,
    total_load_ms: f64,
}

impl JudgeEngine {
    pub fn discover(options: EngineOptions) -> Result<Self> {
        let registry = Registry::discover()?;
        Self::from_registry(registry, options)
    }

    pub fn load(root: &Path, options: EngineOptions) -> Result<Self> {
        let registry = Registry::load(root)?;
        Self::from_registry(registry, options)
    }

    pub fn from_registry(registry: Registry, options: EngineOptions) -> Result<Self> {
        if options.max_loaded == 0 {
            return Err(Error::Input("--max-loaded must be at least 1".into()));
        }
        let lru = Lru::new(options.max_loaded);
        Ok(Self {
            registry,
            options,
            device: None,
            loaded: HashMap::new(),
            lru,
            loads: 0,
            evictions: 0,
            load_ms: HashMap::new(),
            total_load_ms: 0.0,
        })
    }

    pub fn registry(&self) -> &Registry {
        &self.registry
    }

    pub fn options(&self) -> &EngineOptions {
        &self.options
    }

    /// Release all loaded `BiEncoder` instances to reclaim Metal/CPU memory when idle.
    pub fn reap_loaded(&mut self) {
        self.loaded.clear();
        self.lru.order.clear();
    }

    /// Preload one language and run one forward pass so Metal kernel compilation lands in startup.
    pub fn warmup(&mut self, language: Option<&str>) -> Result<()> {
        let (_, encoder) = self.encoder_for(language)?;
        encoder.embed_verdict("warmup", None)?;
        Ok(())
    }

    fn encoder_for(&mut self, requested: Option<&str>) -> Result<(String, &mut BiEncoder)> {
        let language = self.registry.resolve(requested)?;
        let name = language.name.clone();
        if !self.loaded.contains_key(&name) {
            let started = Instant::now();
            if self.device.is_none() {
                self.device = Some(DeviceChoice::select(self.options.preference)?);
            }
            let choice = self.device.as_ref().expect("just initialized");
            let threshold =
                resolve_threshold(None, language.threshold, self.options.recipe_threshold);
            let max_len = resolve_max_len(self.options.max_len, language.max_len);
            let mut encoder = BiEncoder::load_on_device(
                &language.dir,
                choice.device.clone(),
                choice.name,
                self.options.dtype,
                threshold,
                max_len,
            )?;
            encoder.set_cache_capacity(self.options.cache_capacity);
            let elapsed_ms = ((started.elapsed().as_secs_f64() * 1000.0) * 10.0).round() / 10.0;
            self.total_load_ms = ((self.total_load_ms + elapsed_ms) * 10.0).round() / 10.0;
            self.load_ms.insert(name.clone(), elapsed_ms);
            self.loads += 1;
            self.loaded.insert(name.clone(), encoder);
        }
        if admit(&mut self.loaded, &mut self.lru, &name) {
            self.evictions += 1;
        }
        let encoder = self.loaded.get_mut(&name).expect("just inserted");
        Ok((name, encoder))
    }

    pub fn stats(&self) -> EngineStats {
        let mut cache = CacheStats {
            capacity: self.options.cache_capacity,
            ..CacheStats::default()
        };
        for encoder in self.loaded.values() {
            let s = encoder.cache_stats();
            cache.hits += s.hits;
            cache.misses += s.misses;
            cache.evictions += s.evictions;
            cache.entries += s.entries;
        }
        EngineStats {
            device: self.device.as_ref().map(|d| d.name),
            fallback_reason: self.device.as_ref().and_then(|d| d.fallback_reason.clone()),
            max_loaded: self.options.max_loaded,
            loaded_languages: self.lru.order.iter().cloned().collect(),
            loads: self.loads,
            evictions: self.evictions,
            total_load_ms: self.total_load_ms,
            load_ms: self.load_ms.clone(),
            cache,
        }
    }

    pub fn embed(&mut self, lang: Option<&str>, text: &str) -> Result<(String, EmbedVerdict)> {
        let task = self.options.task;
        let (name, encoder) = self.encoder_for(lang)?;
        let verdict = encoder.embed_verdict_with_task(task, text, None)?;
        Ok((name, verdict))
    }

    pub fn embed_with_task(
        &mut self,
        lang: Option<&str>,
        task: EmbedTask,
        text: &str,
    ) -> Result<Vec<f32>> {
        let (_, encoder) = self.encoder_for(lang)?;
        encoder.embed_with_task(task, text)
    }

    pub fn embed_batch(
        &mut self,
        lang: Option<&str>,
        texts: &[&str],
    ) -> Result<(String, Vec<Vec<f32>>)> {
        let task = self.options.task;
        let (name, encoder) = self.encoder_for(lang)?;
        let vecs = encoder.embed_batch_with_task(task, texts)?;
        Ok((name, vecs))
    }

    pub fn embed_batch_with_task(
        &mut self,
        lang: Option<&str>,
        task: EmbedTask,
        texts: &[&str],
    ) -> Result<Vec<Vec<f32>>> {
        let (_, encoder) = self.encoder_for(lang)?;
        encoder.embed_batch_with_task(task, texts)
    }

    pub fn similarity(
        &mut self,
        lang: Option<&str>,
        a: &str,
        b: &str,
    ) -> Result<(String, SimilarityVerdict)> {
        let veto_mode = self.options.veto_mode;
        let (name, encoder) = self.encoder_for(lang)?;
        let verdict = encoder.similarity_with_veto(&name, a, b, veto_mode)?;
        Ok((name, verdict))
    }

    pub fn similarity_batch(
        &mut self,
        lang: Option<&str>,
        pairs: &[(&str, &str)],
    ) -> Result<(String, Vec<SimilarityVerdict>)> {
        let veto_mode = self.options.veto_mode;
        let (name, encoder) = self.encoder_for(lang)?;
        let verdicts = encoder.similarity_batch(&name, pairs, veto_mode)?;
        Ok((name, verdicts))
    }

    /// Score a pair using a precomputed raw cosine (e.g. from SQLite `symbol_embeddings`),
    /// running behavioral veto + `syntax_factor` without touching the transformer.
    pub fn score_precomputed(
        &self,
        lang: Option<&str>,
        raw_cosine: f32,
        a: &str,
        b: &str,
    ) -> Result<(String, SimilarityVerdict)> {
        if !raw_cosine.is_finite() {
            return Err(Error::Input(format!(
                "raw_cosine must be finite, got {raw_cosine}"
            )));
        }
        let language = self.registry.resolve(lang)?;
        let threshold = resolve_threshold(None, language.threshold, self.options.recipe_threshold);
        let reason = check_veto_reason(a, b, &language.name, self.options.veto_mode);
        if reason.is_vetoed() {
            return Ok((
                language.name,
                SimilarityVerdict {
                    decision: "distinct",
                    similarity: 0.0,
                    threshold,
                    latency_ms: 0.0,
                    device: "precomputed",
                    vetoed: true,
                    raw_cosine: None,
                    syntax_factor: None,
                    veto_reason: Some(reason.as_str()),
                    truncated_count: 0,
                    index: None,
                },
            ));
        }
        let raw = raw_cosine.clamp(-1.0, 1.0);
        let sf = syntax_factor(a, b);
        let similarity = raw * sf;
        Ok((
            language.name,
            SimilarityVerdict {
                decision: if similarity >= threshold {
                    "duplicate"
                } else {
                    "distinct"
                },
                similarity: (f64::from(similarity) * 1000.0).round() as f32 / 1000.0,
                threshold,
                latency_ms: 0.0,
                device: "precomputed",
                vetoed: false,
                raw_cosine: Some((f64::from(raw) * 1000.0).round() as f32 / 1000.0),
                syntax_factor: Some((f64::from(sf) * 1000.0).round() as f32 / 1000.0),
                veto_reason: None,
                truncated_count: 0,
                index: None,
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lru_evicts_the_least_recently_used_key() {
        let mut lru = Lru::new(2);
        assert_eq!(lru.touch("python"), None);
        assert_eq!(lru.touch("rust"), None);
        assert_eq!(lru.touch("python"), None, "a hit must not evict");
        assert_eq!(lru.touch("go"), Some("rust".to_string()));
        assert_eq!(lru.order.len(), 2);
    }

    #[test]
    fn lru_with_bound_one_never_keeps_two_keys() {
        let mut lru = Lru::new(1);
        assert_eq!(lru.touch("python"), None);
        assert_eq!(lru.touch("rust"), Some("python".to_string()));
        assert_eq!(lru.touch("python"), Some("rust".to_string()));
        assert_eq!(lru.order.len(), 1);
        assert_eq!(lru.order.front().map(String::as_str), Some("python"));
    }

    #[test]
    fn admit_drops_the_evicted_key_from_the_cache_map() {
        let mut loaded: HashMap<String, u8> = HashMap::new();
        let mut lru = Lru::new(1);
        for (key, value) in [("python", 1u8), ("rust", 2), ("python", 3)] {
            loaded.insert(key.to_string(), value);
            admit(&mut loaded, &mut lru, key);
            assert!(loaded.len() <= 1, "{key}: {loaded:?}");
        }
        assert_eq!(
            loaded.keys().map(String::as_str).collect::<Vec<_>>(),
            ["python"]
        );
        assert_eq!(loaded["python"], 3);
    }
}
