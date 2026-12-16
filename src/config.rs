//! Checkpoint configuration: the encoder block of `encoder/config.json` plus `lazy.json`.
//!
//! The runtime never reads the Hub. Every field it needs is either in the HuggingFace encoder
//! config shipped next to the weights or in the small `lazy.json` metadata file.

use std::path::Path;

use serde::Deserialize;

use crate::error::{Error, Result};

#[derive(Debug, Clone, Deserialize)]
pub struct EncoderConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub global_attn_every_n_layers: usize,
    #[serde(default = "default_local_attention")]
    pub local_attention: usize,
    #[serde(default = "default_layernorm_eps")]
    pub layer_norm_eps: f64,
    #[serde(default)]
    pub global_rope_theta: Option<f64>,
    #[serde(default)]
    pub local_rope_theta: Option<f64>,
    #[serde(default)]
    pub rope_parameters: Option<RopeParameters>,
    #[serde(default)]
    pub cls_token_id: Option<u32>,
    #[serde(default)]
    pub sep_token_id: Option<u32>,
    /// Per-layer attention kind from the HF checkpoint, e.g. `["full_attention",
    /// "sliding_attention", ...]`. A pruned model can keep an uneven set of layers, so the
    /// `global_attn_every_n_layers` modulo rule cannot reconstruct it; when this array is present
    /// it is authoritative, which keeps PyTorch and Rust in agreement.
    #[serde(default)]
    pub layer_types: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RopeParameters {
    #[serde(default)]
    pub full_attention: Option<RopeVariant>,
    #[serde(default)]
    pub sliding_attention: Option<RopeVariant>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RopeVariant {
    pub rope_theta: f64,
}

fn default_local_attention() -> usize {
    128
}

fn default_layernorm_eps() -> f64 {
    1e-5
}

impl EncoderConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    /// Inclusive sliding-window radius. `local_attention` is the full window (129 positions
    /// for the default 128), so the band is half of it on each side.
    pub fn local_radius(&self) -> usize {
        (self.local_attention / 2).max(1)
    }

    pub fn global_theta(&self) -> f64 {
        self.global_rope_theta
            .or_else(|| {
                self.rope_parameters
                    .as_ref()
                    .and_then(|p| p.full_attention.as_ref())
                    .map(|v| v.rope_theta)
            })
            .unwrap_or(160_000.0)
    }

    pub fn local_theta(&self) -> f64 {
        self.local_rope_theta
            .or_else(|| {
                self.rope_parameters
                    .as_ref()
                    .and_then(|p| p.sliding_attention.as_ref())
                    .map(|v| v.rope_theta)
            })
            .unwrap_or(160_000.0)
    }

    pub fn is_global_layer(&self, index: usize) -> bool {
        // The checkpoint's explicit per-layer list wins when present: a pruned model keeps an
        // uneven layer set, and the modulo fallback would misclassify it and break parity.
        if let Some(kind) = self.layer_types.get(index) {
            return kind == "full_attention";
        }
        self.global_attn_every_n_layers == 0
            || index.is_multiple_of(self.global_attn_every_n_layers)
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct TaskPrefixes {
    #[serde(default)]
    pub code: String,
    #[serde(default)]
    pub query: String,
    #[serde(default)]
    pub memory: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct LazyMeta {
    pub checkpoint: String,
    /// Weight prefix in `model.safetensors`: `encoder` or `model` for ModernBERT.
    #[serde(default)]
    pub weight_prefix: Option<String>,
    /// `cls` or `mean` pooling for the bi-encoder path.
    #[serde(default)]
    pub pooling: Option<String>,
    /// Optional task-specific prefixes for multi-task v4 checkpoints.
    #[serde(default)]
    pub task_prefixes: TaskPrefixes,
    /// Optional Matryoshka truncation dimensions supported by this checkpoint.
    #[serde(default)]
    pub matryoshka_dims: Vec<usize>,
}

#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub encoder: EncoderConfig,
    pub meta: LazyMeta,
}

impl ModelConfig {
    pub fn load(dir: &Path) -> Result<Self> {
        let encoder_path = dir.join("encoder").join("config.json");
        let meta_path = dir.join("lazy.json");
        let encoder_text = crate::batch::read_regular_capped(&encoder_path, 256 * 1024)
            .map_err(|e| Error::Model(e.to_string()))?;
        let meta_text = crate::batch::read_regular_capped(&meta_path, 256 * 1024)
            .map_err(|e| Error::Model(e.to_string()))?;
        let encoder: EncoderConfig = serde_json::from_str(&encoder_text)
            .map_err(|e| Error::Model(format!("{}: {e}", encoder_path.display())))?;
        let meta: LazyMeta = serde_json::from_str(&meta_text)
            .map_err(|e| Error::Model(format!("{}: {e}", meta_path.display())))?;
        validate_encoder(&encoder)?;
        Ok(Self { encoder, meta })
    }

    pub fn prefix(&self) -> &str {
        self.meta.weight_prefix.as_deref().unwrap_or("encoder")
    }
}

fn validate_encoder(encoder: &EncoderConfig) -> Result<()> {
    if encoder.vocab_size == 0
        || encoder.hidden_size == 0
        || encoder.num_attention_heads == 0
        || encoder.num_hidden_layers > 256
        || encoder.hidden_size.checked_mul(3).is_none()
        || encoder.intermediate_size.checked_mul(2).is_none()
    {
        return Err(Error::Model(
            "invalid encoder dimensions or layer count".to_string(),
        ));
    }
    if !encoder
        .hidden_size
        .is_multiple_of(encoder.num_attention_heads)
    {
        return Err(Error::Model(format!(
            "hidden_size {} is not divisible by num_attention_heads {}",
            encoder.hidden_size, encoder.num_attention_heads
        )));
    }
    let head_dim = encoder.head_dim();
    if head_dim < 2 || !head_dim.is_multiple_of(2) {
        return Err(Error::Model(format!(
            "head_dim {head_dim} must be even and >= 2"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::EncoderConfig;

    fn parse(layer_types: &str) -> EncoderConfig {
        let json = format!(
            r#"{{"vocab_size": 1, "hidden_size": 4, "num_hidden_layers": 4,
                "num_attention_heads": 1, "intermediate_size": 8,
                "global_attn_every_n_layers": 3, "layer_types": {layer_types}}}"#
        );
        serde_json::from_str(&json).unwrap()
    }

    #[test]
    fn explicit_layer_types_override_the_modulo_rule() {
        // A pruned model keeps an uneven layer set; the modulo rule would call index 2 global.
        let cfg = parse(
            r#"["full_attention", "sliding_attention", "sliding_attention", "full_attention"]"#,
        );
        assert!(cfg.is_global_layer(0));
        assert!(!cfg.is_global_layer(1));
        assert!(!cfg.is_global_layer(2));
        assert!(cfg.is_global_layer(3));
    }

    #[test]
    fn absent_layer_types_fall_back_to_the_modulo_rule() {
        let json = r#"{"vocab_size": 1, "hidden_size": 4, "num_hidden_layers": 4,
                       "num_attention_heads": 1, "intermediate_size": 8,
                       "global_attn_every_n_layers": 3}"#;
        let cfg: EncoderConfig = serde_json::from_str(json).unwrap();
        assert!(cfg.is_global_layer(0));
        assert!(!cfg.is_global_layer(1));
        assert!(!cfg.is_global_layer(2));
        assert!(cfg.is_global_layer(3));
    }

    #[test]
    fn validate_encoder_rejects_zero_dims_and_huge_layers() {
        let mut cfg = parse(r#"["full_attention"]"#);
        cfg.hidden_size = 0;
        cfg.num_attention_heads = 0;
        assert!(super::validate_encoder(&cfg).is_err());

        let mut huge = parse(r#"["full_attention"]"#);
        huge.num_hidden_layers = 1_000_000;
        assert!(super::validate_encoder(&huge).is_err());
    }
}
