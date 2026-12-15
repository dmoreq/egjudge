//! Checkpoint loader and the single forward pass `eg-judge` needs.

pub mod attention;
pub mod batch;
pub mod encoder;
pub mod norm;
mod rope;

use std::collections::HashMap;
use std::path::Path;

use candle_core::{DType, Device, Module, Result as CResult, Tensor};
use candle_nn::{Embedding, VarBuilder};

use crate::config::{EncoderConfig, ModelConfig};
use crate::error::{Error, Result};
use encoder::Encoder;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pooling {
    Cls,
    Mean,
}

/// Token embedding table: dense floating-point or on-the-fly dequantised INT8.
///
/// Keeping `tok_embeddings` in INT8 on device avoids materialising the 38.7 MB F16 table at load
/// and dequantises only the `<= 2048` rows looked up per forward pass.
pub enum TokEmbeddings {
    Dense(Embedding),
    Int8 { q8: Tensor, scale: Tensor },
}

impl TokEmbeddings {
    pub fn load(vb: &VarBuilder, cfg: &EncoderConfig, prefix: &str, dtype: DType) -> CResult<Self> {
        let name = qualify(prefix, "embeddings.tok_embeddings");
        let weight_pp = vb.pp(&name).pp("weight");
        if weight_pp.contains_tensor("q8") && weight_pp.contains_tensor("scale") {
            let q8 = weight_pp.get_unchecked_dtype("q8", DType::U8)?;
            let scale_raw = weight_pp.get_unchecked_dtype("scale", dtype)?;
            // A truncated or transposed export would otherwise load and then either panic in
            // `index_select` or silently read a wrong row, so fail at the asset boundary.
            let dims = q8.dims2()?;
            if dims != (cfg.vocab_size, cfg.hidden_size) {
                return Err(candle_core::Error::Msg(format!(
                    "{name}.weight.q8: expected shape ({}, {}), got ({}, {})",
                    cfg.vocab_size, cfg.hidden_size, dims.0, dims.1
                )));
            }
            let scales = scale_raw.elem_count();
            if scales != cfg.vocab_size {
                return Err(candle_core::Error::Msg(format!(
                    "{name}.weight.scale: expected {} elements, got {scales}",
                    cfg.vocab_size
                )));
            }
            let scale = scale_raw.reshape((cfg.vocab_size, 1))?;
            return Ok(Self::Int8 { q8, scale });
        }
        let emb = candle_nn::embedding(cfg.vocab_size, cfg.hidden_size, vb.pp(&name))?;
        Ok(Self::Dense(emb))
    }

    pub fn forward(&self, ids: &Tensor) -> CResult<Tensor> {
        match self {
            Self::Dense(emb) => emb.forward(ids),
            Self::Int8 { q8, scale } => {
                let (b, seq) = ids.dims2()?;
                let flat = ids.flatten_all()?;
                let rows = q8.index_select(&flat, 0)?;
                let row_scales = scale.index_select(&flat, 0)?;
                let hidden = dequant_u8_rows(&rows, &row_scales)?;
                let dim = hidden.dim(1)?;
                hidden.reshape((b, seq, dim))
            }
        }
    }
}

/// Convert U8-stored signed INT8 rows `(n, cols)` and `(n, 1)` scales into `scale.dtype()`.
fn dequant_u8_rows(rows: &Tensor, scale: &Tensor) -> CResult<Tensor> {
    let dtype = scale.dtype();
    let negative = rows.ge(128u8)?.to_dtype(dtype)?;
    let signed = (rows.to_dtype(dtype)? - (negative * 256.0)?)?;
    signed.broadcast_mul(scale)
}

pub struct EncoderModel {
    pub(super) encoder: Encoder,
    config: ModelConfig,
    pub(super) device: Device,
    device_name: &'static str,
}

impl EncoderModel {
    pub fn load(
        dir: &Path,
        device: Device,
        device_name: &'static str,
        dtype: DType,
    ) -> Result<Self> {
        let config = ModelConfig::load(dir)?;
        let weights = dir.join("model.safetensors");
        if !weights.exists() {
            return Err(Error::Model(format!("{} not found", weights.display())));
        }
        // `from_mmaped_safetensors` is unsafe in candle; load through the safe reader and
        // hand the tensor map to `from_tensors` instead.
        let raw = candle_core::safetensors::load(&weights, &device)
            .map_err(|e| Error::Model(format!("{}: {e}", weights.display())))?;
        let embed_key = qualify(config.prefix(), "embeddings.tok_embeddings.weight");
        let tensors = load_tensors(raw, dtype, &embed_key)?;
        let vb = VarBuilder::from_tensors(tensors, dtype, &device);
        let encoder = Encoder::load(vb, &config.encoder, config.prefix())?;
        Ok(Self {
            encoder,
            config,
            device,
            device_name,
        })
    }

    pub fn device_name(&self) -> &'static str {
        self.device_name
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    pub fn checkpoint(&self) -> &str {
        &self.config.meta.checkpoint
    }

    pub fn pooling(&self) -> Pooling {
        match self.config.meta.pooling.as_deref() {
            Some("mean") => Pooling::Mean,
            _ => Pooling::Cls,
        }
    }

    /// Pooled, L2-normalised sentence vector for the bi-encoder path.
    pub fn embed(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        if ids.is_empty() {
            return Err(Error::Input("empty token sequence".to_string()));
        }
        let token_ids = Tensor::from_slice(ids, (1, ids.len()), &self.device)?;
        let hidden = self.encoder.forward(&token_ids)?;
        let batch = hidden.get(0)?;
        let pooled = match self.pooling() {
            Pooling::Cls => batch.get(0)?,
            Pooling::Mean => batch.mean(0)?,
        };
        let pooled = pooled.to_dtype(DType::F32)?.to_vec1::<f32>()?;
        l2_normalize(&pooled)
    }

    /// Batched, deduplicated embedding path for `embed --stdin` and `serve`.
    pub fn embed_batch(&mut self, sequences: Vec<Vec<u32>>) -> Result<Vec<Vec<f32>>> {
        batch::embed_unique_sequences(self, sequences)
    }
}

fn l2_normalize(pooled: &[f32]) -> Result<Vec<f32>> {
    if !pooled.iter().all(|v| v.is_finite()) {
        return Err(Error::Model("non-finite embedding values".into()));
    }
    let norm = pooled.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
    Ok(pooled.iter().map(|v| v / norm).collect())
}

pub(super) fn qualify(prefix: &str, suffix: &str) -> String {
    if prefix.is_empty() {
        suffix.to_string()
    } else {
        format!("{prefix}.{suffix}")
    }
}

/// Additive band mask: `0` inside `|i - j| <= radius`, `-inf` outside.
pub(super) fn band_mask(
    seq: usize,
    radius: usize,
    device: &Device,
    dtype: DType,
) -> CResult<Tensor> {
    let mut values = vec![0f32; seq * seq];
    for i in 0..seq {
        for j in 0..seq {
            if i.abs_diff(j) > radius {
                values[i * seq + j] = f32::NEG_INFINITY;
            }
        }
    }
    Tensor::from_vec(values, (seq, seq), device)?.to_dtype(dtype)
}

/// Rebuild dense tensors from `.q8` + `.scale` pairs in one pass into `dtype`.
///
/// `tok_embeddings` (identified by `embed_key`) stays INT8 on device when stored as `.q8`, avoiding
/// a 38.7 MB F16 allocation at load; `TokEmbeddings` dequantises only the looked-up rows.
fn load_tensors(
    raw: HashMap<String, Tensor>,
    dtype: DType,
    embed_key: &str,
) -> Result<HashMap<String, Tensor>> {
    // Scale tensors are one-dimensional and small; copy them out first so the weight map can be
    // consumed by value without holding raw + expanded + cast maps simultaneously.
    let scales: HashMap<String, Tensor> = raw
        .iter()
        .filter(|(name, _)| name.ends_with(".scale"))
        .map(|(name, tensor)| (name.clone(), tensor.clone()))
        .collect();
    let embed_q8 = format!("{embed_key}.q8");
    let mut out = HashMap::with_capacity(raw.len());
    for (name, tensor) in raw {
        if name.ends_with(".scale") {
            continue;
        }
        if name == embed_q8 {
            let scale = scales
                .get(&format!("{embed_key}.scale"))
                .ok_or_else(|| Error::Model(format!("{embed_key}: q8 without scale")))?;
            out.insert(name, tensor);
            out.insert(format!("{embed_key}.scale"), scale.to_dtype(dtype)?);
            continue;
        }
        if let Some(base) = name.strip_suffix(".q8") {
            let scale = scales
                .get(&format!("{base}.scale"))
                .ok_or_else(|| Error::Model(format!("{base}: q8 without scale")))?;
            out.insert(base.to_string(), unpack_int8(&tensor, scale, dtype)?);
            continue;
        }
        out.insert(name, tensor.to_dtype(dtype)?);
    }
    Ok(out)
}

/// Signed INT8 per-row dequantisation on device into `dtype`.
fn unpack_int8(quantised: &Tensor, scale: &Tensor, dtype: DType) -> Result<Tensor> {
    let rows = quantised.dim(0)?;
    let scales = scale.elem_count();
    if scales != rows {
        return Err(Error::Model(format!(
            "int8 weight: expected {rows} row scales, got {scales}"
        )));
    }
    let scale = scale.to_dtype(dtype)?.reshape((rows, 1))?;
    Ok(dequant_u8_rows(quantised, &scale)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_cfg() -> EncoderConfig {
        EncoderConfig {
            vocab_size: 3,
            hidden_size: 2,
            num_hidden_layers: 0,
            num_attention_heads: 1,
            intermediate_size: 4,
            global_attn_every_n_layers: 1,
            local_attention: 128,
            layer_norm_eps: 1e-5,
            global_rope_theta: None,
            local_rope_theta: None,
            rope_parameters: None,
            cls_token_id: None,
            sep_token_id: None,
            layer_types: vec![],
        }
    }

    fn builder(q8_shape: (usize, usize), scales: usize) -> VarBuilder<'static> {
        let device = Device::Cpu;
        let mut raw = HashMap::new();
        raw.insert(
            "embeddings.tok_embeddings.weight.q8".to_string(),
            Tensor::zeros(q8_shape, DType::U8, &device).unwrap(),
        );
        raw.insert(
            "embeddings.tok_embeddings.weight.scale".to_string(),
            Tensor::ones(scales, DType::F32, &device).unwrap(),
        );
        VarBuilder::from_tensors(raw, DType::F32, &device)
    }

    #[test]
    fn int8_embedding_rejects_wrong_row_width() {
        let vb = builder((3, 4), 3);
        let err = TokEmbeddings::load(&vb, &tiny_cfg(), "", DType::F32)
            .err()
            .expect("wrong row width must fail");
        assert!(
            err.to_string()
                .contains("expected shape (3, 2), got (3, 4)"),
            "{err}"
        );
    }

    #[test]
    fn int8_embedding_rejects_wrong_scale_count() {
        let vb = builder((3, 2), 2);
        let err = TokEmbeddings::load(&vb, &tiny_cfg(), "", DType::F32)
            .err()
            .expect("wrong scale count must fail");
        assert!(
            err.to_string()
                .contains("weight.scale: expected 3 elements, got 2"),
            "{err}"
        );
    }

    #[test]
    fn int8_embedding_accepts_exact_dimensions() {
        let vb = builder((3, 2), 3);
        let loaded = TokEmbeddings::load(&vb, &tiny_cfg(), "", DType::F32).unwrap();
        assert!(matches!(loaded, TokEmbeddings::Int8 { .. }));
    }

    #[test]
    fn unpack_int8_recovers_signed_rows() {
        let device = Device::Cpu;
        // Signed [-127, -1, 0, 127] stored as U8 [129, 255, 0, 127].
        let q = Tensor::from_vec(vec![129u8, 255, 0, 127], (2, 2), &device).unwrap();
        let s = Tensor::from_vec(vec![0.5f32, 0.25], (2,), &device).unwrap();
        let out = unpack_int8(&q, &s, DType::F32).unwrap();
        let vals = out.to_vec2::<f32>().unwrap();
        assert!((vals[0][0] - (-63.5)).abs() < 1e-5);
        assert!((vals[0][1] - (-0.5)).abs() < 1e-5);
        assert!((vals[1][0] - 0.0).abs() < 1e-5);
        assert!((vals[1][1] - 31.75).abs() < 1e-5);
    }

    #[test]
    fn lazy_int8_embeddings_match_dense_lookup() {
        let device = Device::Cpu;
        let q = Tensor::from_vec(vec![129u8, 255, 10, 20, 0, 127], (3, 2), &device).unwrap();
        let s = Tensor::from_vec(vec![0.5f32, 0.1, 0.25], (3,), &device).unwrap();
        let mut raw = HashMap::new();
        raw.insert("embeddings.tok_embeddings.weight.q8".to_string(), q);
        raw.insert("embeddings.tok_embeddings.weight.scale".to_string(), s);
        let tensors = load_tensors(raw, DType::F32, "embeddings.tok_embeddings.weight").unwrap();
        assert!(tensors.contains_key("embeddings.tok_embeddings.weight.q8"));
        let dense = unpack_int8(
            tensors.get("embeddings.tok_embeddings.weight.q8").unwrap(),
            tensors
                .get("embeddings.tok_embeddings.weight.scale")
                .unwrap(),
            DType::F32,
        )
        .unwrap();
        let vb = VarBuilder::from_tensors(tensors, DType::F32, &device);
        let cfg = tiny_cfg();
        let emb = TokEmbeddings::load(&vb, &cfg, "", DType::F32).unwrap();
        let ids = Tensor::from_vec(vec![2u32, 0], (1, 2), &device).unwrap();
        let got = emb.forward(&ids).unwrap().squeeze(0).unwrap();
        let want = dense
            .index_select(&Tensor::from_vec(vec![2u32, 0], (2,), &device).unwrap(), 0)
            .unwrap();
        let max = (&got - &want)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(max < 1e-5, "max |delta| {max}");
    }

    #[test]
    fn q8_with_the_wrong_scale_count_names_both_sides() {
        let device = Device::Cpu;
        let q = Tensor::zeros((4, 2), DType::U8, &device).unwrap();
        let s = Tensor::ones(3, DType::F32, &device).unwrap();
        let err = unpack_int8(&q, &s, DType::F32).expect_err("mismatched scale count must fail");
        assert!(
            err.to_string().contains("expected 4 row scales, got 3"),
            "{err}"
        );
    }

    #[test]
    fn q8_without_scale_is_an_error() {
        let mut raw = HashMap::new();
        raw.insert(
            "layer.weight.q8".to_string(),
            Tensor::zeros((2, 2), DType::U8, &Device::Cpu).unwrap(),
        );
        let err = load_tensors(raw, DType::F32, "embeddings.tok_embeddings.weight").unwrap_err();
        assert!(err.to_string().contains("q8 without scale"), "{err}");
    }

    #[test]
    fn l2_normalize_rejects_non_finite_values() {
        assert!(l2_normalize(&[1.0, f32::NAN]).is_err());
        assert!(l2_normalize(&[f32::INFINITY, 0.0]).is_err());
        let ok = l2_normalize(&[3.0, 4.0]).unwrap();
        assert!((ok[0] - 0.6).abs() < 1e-6);
        assert!((ok[1] - 0.8).abs() < 1e-6);
    }

    #[test]
    fn unpack_int8_f16_handles_signed_min_128() {
        let device = Device::Cpu;
        let q = Tensor::from_vec(vec![128u8, 127], (1, 2), &device).unwrap();
        let s = Tensor::from_vec(vec![0.5f32], (1,), &device).unwrap();
        let out = unpack_int8(&q, &s, DType::F16)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();
        assert!((out[0][0] - (-64.0)).abs() < 1e-3);
        assert!((out[0][1] - 63.5).abs() < 1e-3);
    }

    #[test]
    fn band_mask_allows_radius_and_rejects_beyond() {
        let device = Device::Cpu;
        let mask = band_mask(5, 1, &device, DType::F32).unwrap();
        let values = mask.to_vec2::<f32>().unwrap();
        assert_eq!(values[0][0], 0.0);
        assert_eq!(values[0][1], 0.0);
        assert!(values[0][2].is_infinite() && values[0][2] < 0.0);
        assert_eq!(values[4][3], 0.0);
        assert!(values[4][2].is_infinite());
    }

    #[test]
    fn band_mask_narrow_matches_exact_length() {
        let device = Device::Cpu;
        let big = band_mask(64, 4, &device, DType::F32).unwrap();
        let narrowed = big.narrow(0, 0, 17).unwrap().narrow(1, 0, 17).unwrap();
        let exact = band_mask(17, 4, &device, DType::F32).unwrap();
        assert_eq!(
            narrowed.to_vec2::<f32>().unwrap(),
            exact.to_vec2::<f32>().unwrap()
        );
    }
}
