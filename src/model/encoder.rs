//! ModernBERT encoder forward pass (mmBERT-base / ModernBERT-large compatible).
//!
//! Scope: batch of one, no padding. `eg-judge` judges a single pair per call, so the global
//! mask is always all-ones and only the sliding-window band is materialised. That keeps the
//! kernel path identical for every layer count and avoids a `(seq, seq)` mask for the 22
//! layers whose attention is global.
//!
//! Weight names are the ones the HuggingFace checkpoint ships:
//! `encoder.embeddings.tok_embeddings`, `encoder.embeddings.norm`, `encoder.layers.N.attn.Wqkv`,
//! `encoder.layers.N.attn.Wo`, `encoder.layers.N.attn_norm`, `encoder.layers.N.mlp.Wi`,
//! `encoder.layers.N.mlp.Wo`, `encoder.layers.N.mlp_norm`, `encoder.final_norm`.

use std::sync::Arc;

use candle_core::{DType, Device, Result as CResult, Tensor, D};
use candle_nn::{Linear, VarBuilder};

use super::attention::ChunkedSwa;
use super::norm::FusedNorm;
use super::TokEmbeddings;

use crate::config::EncoderConfig;

/// `(cos, sin)` RoPE tables for one sequence length, shared by every layer.
type RopeTables = Arc<(Tensor, Tensor)>;
/// Cached tables plus the `(capacity, theta)` they were built for.
type RopeCache = Option<(usize, f64, RopeTables)>;

/// Smallest RoPE allocation. Tables are grown to at least this length so the common 200-2048
/// token snippet reuses one pair instead of rebuilding it on every distinct sequence length.
const ROPE_FLOOR: usize = 2048;

pub struct Encoder {
    embeddings: TokEmbeddings,
    embed_norm: FusedNorm,
    layers: Vec<EncoderLayer>,
    final_norm: FusedNorm,
    local_mask: Option<Arc<Tensor>>,
    swa: Option<ChunkedSwa>,
    /// Cached RoPE tables per attention kind: local and global stay independent
    /// even when their theta values differ.
    local_rope: RopeCache,
    global_rope: RopeCache,
    local_radius: usize,
    head_dim: usize,
    n_heads: usize,
    local_theta: f64,
    global_theta: f64,
    dtype: DType,
}

struct EncoderLayer {
    attn: Attention,
    mlp: Mlp,
    attn_norm: Option<FusedNorm>,
    mlp_norm: FusedNorm,
    local: bool,
}

struct Attention {
    qkv: Linear,
    proj: Linear,
    n_heads: usize,
    head_dim: usize,
}

struct Mlp {
    gate: Linear,
    up: Linear,
    wo: Linear,
}

impl Encoder {
    pub fn load(vb: VarBuilder, cfg: &EncoderConfig, prefix: &str) -> CResult<Self> {
        let embeddings = TokEmbeddings::load(&vb, cfg, prefix, vb.dtype())?;
        let embed_norm = FusedNorm::load(
            vb.clone(),
            &qualify(prefix, "embeddings.norm"),
            cfg.hidden_size,
            cfg.layer_norm_eps,
        )?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for index in 0..cfg.num_hidden_layers {
            layers.push(EncoderLayer::load(&vb, cfg, prefix, index)?);
        }
        let final_norm = FusedNorm::load(
            vb.clone(),
            &qualify(prefix, "final_norm"),
            cfg.hidden_size,
            cfg.layer_norm_eps,
        )?;
        Ok(Self {
            embeddings,
            embed_norm,
            layers,
            final_norm,
            local_mask: None,
            swa: None,
            local_rope: None,
            global_rope: None,
            local_radius: cfg.local_radius(),
            head_dim: cfg.head_dim(),
            n_heads: cfg.num_attention_heads,
            local_theta: cfg.local_theta(),
            global_theta: cfg.global_theta(),
            dtype: vb.dtype(),
        })
    }

    fn resolve_local_mask(
        &mut self,
        seq: usize,
        needs_local: bool,
        device: &Device,
    ) -> CResult<Option<Arc<Tensor>>> {
        if !needs_local {
            return Ok(None);
        }
        if let Some(mask) = &self.local_mask {
            let cap = mask.dim(0)?;
            if cap == seq {
                return Ok(Some(Arc::clone(mask)));
            }
            if cap > seq {
                return Ok(Some(Arc::new(mask.narrow(0, 0, seq)?.narrow(1, 0, seq)?)));
            }
        }
        let mask = Arc::new(super::band_mask(
            seq,
            self.local_radius,
            device,
            self.dtype,
        )?);
        self.local_mask = Some(Arc::clone(&mask));
        Ok(Some(mask))
    }

    fn resolve_ropes(
        &mut self,
        seq: usize,
        needs_local: bool,
        needs_global: bool,
        device: &Device,
    ) -> CResult<(Option<RopeTables>, Option<RopeTables>)> {
        let shared_theta = self.local_theta == self.global_theta;
        let capacity = seq.max(ROPE_FLOOR);
        let local_rope = if needs_local {
            Some(resolve_rope_slot(
                &mut self.local_rope,
                capacity,
                self.head_dim,
                self.local_theta,
                device,
                self.dtype,
            )?)
        } else {
            None
        };
        let global_rope = if !needs_global {
            None
        } else if shared_theta && local_rope.is_some() {
            local_rope.clone()
        } else {
            Some(resolve_rope_slot(
                &mut self.global_rope,
                capacity,
                self.head_dim,
                self.global_theta,
                device,
                self.dtype,
            )?)
        };
        Ok((local_rope, global_rope))
    }

    /// Whether the chunked sliding-window path applies. When it does, the dense `(seq, seq)` band
    /// mask is neither built nor uploaded: the static chunk masks replace it.
    fn swa_eligible(&self, seq: usize, needs_local: bool, device: &Device) -> bool {
        needs_local
            && device.is_metal()
            && self.local_radius <= super::attention::BLOCK
            && seq > 2 * super::attention::BLOCK
    }

    fn ensure_swa(&mut self, device: &Device) -> CResult<()> {
        if self.swa.is_none() {
            self.swa = Some(ChunkedSwa::new(
                self.n_heads,
                self.local_radius,
                device,
                self.dtype,
            )?);
        }
        Ok(())
    }

    /// `ids`: `(1, seq)` u32. Returns `(1, seq, hidden)`.
    pub fn forward(&mut self, ids: &Tensor) -> CResult<Tensor> {
        let seq = ids.dim(1)?;
        let device = ids.device();
        let needs_local = self.layers.iter().any(|l| l.local);
        let needs_global = self.layers.iter().any(|l| !l.local);
        let use_swa = self.swa_eligible(seq, needs_local, device);
        let local_mask = if use_swa {
            None
        } else {
            self.resolve_local_mask(seq, needs_local, device)?
        };
        let (local_rope, global_rope) =
            self.resolve_ropes(seq, needs_local, needs_global, device)?;
        if use_swa {
            self.ensure_swa(device)?;
        }
        let mut hidden = self.embeddings.forward(ids)?;
        hidden = self.embed_norm.forward(&hidden)?;
        for layer in &self.layers {
            let (mask, rope, swa) = if layer.local {
                (
                    local_mask.as_deref(),
                    local_rope.as_ref().expect("local_rope"),
                    if use_swa { self.swa.as_ref() } else { None },
                )
            } else {
                (None, global_rope.as_ref().expect("global_rope"), None)
            };
            hidden = layer.forward(&hidden, mask, (&rope.0, &rope.1), swa)?;
        }
        self.final_norm.forward(&hidden)
    }
}

impl EncoderLayer {
    fn load(vb: &VarBuilder, cfg: &EncoderConfig, prefix: &str, index: usize) -> CResult<Self> {
        let layer_vb = vb.pp(qualify(prefix, &format!("layers.{index}")));
        let hidden = cfg.hidden_size;
        let eps = cfg.layer_norm_eps;
        let attn_norm_name = qualify(prefix, &format!("layers.{index}.attn_norm"));
        // ModernBERT keeps one post-norm layer: layer 0 ships no `attn_norm` tensor.
        let attn_norm = if index == 0 && !vb.contains_tensor(&format!("{attn_norm_name}.weight")) {
            None
        } else {
            Some(FusedNorm::load(vb.clone(), &attn_norm_name, hidden, eps)?)
        };
        Ok(Self {
            attn: Attention::load(&layer_vb.pp("attn"), cfg)?,
            mlp: Mlp::load(&layer_vb.pp("mlp"), cfg)?,
            attn_norm,
            mlp_norm: FusedNorm::load(
                vb.clone(),
                &qualify(prefix, &format!("layers.{index}.mlp_norm")),
                hidden,
                eps,
            )?,
            local: !cfg.is_global_layer(index),
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        local_mask: Option<&Tensor>,
        rope: (&Tensor, &Tensor),
        swa: Option<&ChunkedSwa>,
    ) -> CResult<Tensor> {
        let residual = xs.clone();
        let input = match &self.attn_norm {
            Some(norm) => norm.forward(xs)?,
            None => xs.clone(),
        };
        let attended = self.attn.forward(&input, local_mask, rope, swa)?;
        let xs = (attended + residual)?;
        let normalized = self.mlp_norm.forward(&xs)?;
        let mlp = self.mlp.forward(&normalized)?;
        &xs + mlp
    }
}

impl Attention {
    fn load(vb: &VarBuilder, cfg: &EncoderConfig) -> CResult<Self> {
        Ok(Self {
            qkv: candle_nn::linear_no_bias(cfg.hidden_size, cfg.hidden_size * 3, vb.pp("Wqkv"))?,
            proj: candle_nn::linear_no_bias(cfg.hidden_size, cfg.hidden_size, vb.pp("Wo"))?,
            n_heads: cfg.num_attention_heads,
            head_dim: cfg.head_dim(),
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        local_mask: Option<&Tensor>,
        (cos, sin): (&Tensor, &Tensor),
        swa: Option<&ChunkedSwa>,
    ) -> CResult<Tensor> {
        let (b, seq, d) = xs.dims3()?;
        let qkv = xs
            .apply(&self.qkv)?
            .reshape((b, seq, 3, self.n_heads, self.head_dim))?
            .permute((2, 0, 3, 1, 4))?;
        // `candle_nn::rotary_emb::rope` is the fused `rotate_half` rotation, replacing the seven
        // strided ops of the previous hand-written version. `qkv` is a permuted view, so each
        // `contiguous()` materialises one projection once, and the rotation then runs in place.
        let q = candle_nn::rotary_emb::rope(&qkv.get(0)?.contiguous()?, cos, sin)?;
        let k = candle_nn::rotary_emb::rope(&qkv.get(1)?.contiguous()?, cos, sin)?;
        let v = qkv.get(2)?.contiguous()?;
        let scale = (self.head_dim as f64).powf(-0.5);
        let out = if let Some(swa) = swa {
            swa.forward(&q, &k, &v, scale as f32)?
        } else if xs.device().is_metal() && local_mask.is_none() {
            candle_nn::ops::sdpa(&q, &k, &v, None, false, scale as f32, 1.0)?
        } else {
            dense_attention(&q, &k, &v, local_mask, scale)?
        };
        let out = out.transpose(1, 2)?.reshape((b, seq, d))?;
        out.apply(&self.proj)
    }
}

fn dense_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    local_mask: Option<&Tensor>,
    scale: f64,
) -> CResult<Tensor> {
    let att = (q * scale)?.matmul(&k.transpose(D::Minus2, D::Minus1)?)?;
    let att = match local_mask {
        Some(mask) => att.broadcast_add(mask)?,
        None => att,
    };
    let att = candle_nn::ops::softmax_last_dim(&att)?;
    att.matmul(v)
}

impl Mlp {
    /// `Wi` ships as one `(2 * intermediate, hidden)` matrix whose halves are the gate and the up
    /// projection. Splitting it at load gives two dense GEMMs with contiguous operands instead of
    /// strided halves of one result, which is what the elementwise `gelu`/`mul` would otherwise
    /// consume.
    fn load(vb: &VarBuilder, cfg: &EncoderConfig) -> CResult<Self> {
        let weight = vb
            .pp("Wi")
            .get((cfg.intermediate_size * 2, cfg.hidden_size), "weight")?;
        let gate = weight.narrow(0, 0, cfg.intermediate_size)?.contiguous()?;
        let up = weight
            .narrow(0, cfg.intermediate_size, cfg.intermediate_size)?
            .contiguous()?;
        Ok(Self {
            gate: Linear::new(gate, None),
            up: Linear::new(up, None),
            wo: candle_nn::linear_no_bias(cfg.intermediate_size, cfg.hidden_size, vb.pp("Wo"))?,
        })
    }

    fn forward(&self, xs: &Tensor) -> CResult<Tensor> {
        let gate = xs.apply(&self.gate)?.gelu_erf()?;
        let up = xs.apply(&self.up)?;
        (&gate * &up)?.apply(&self.wo)
    }
}

use super::qualify;

fn resolve_rope_slot(
    slot: &mut RopeCache,
    capacity: usize,
    head_dim: usize,
    theta: f64,
    device: &Device,
    dtype: DType,
) -> CResult<RopeTables> {
    if let Some((cached, cached_theta, tables)) = slot {
        if *cached >= capacity && *cached_theta == theta {
            return Ok(Arc::clone(tables));
        }
    }
    let table = Arc::new(rope_tables(capacity, head_dim, theta, device, dtype)?);
    *slot = Some((capacity, theta, Arc::clone(&table)));
    Ok(table)
}

/// RoPE tables for `seq` positions: `(cos, sin)` of shape `(seq, head_dim / 2)`.
fn rope_tables(
    seq: usize,
    head_dim: usize,
    theta: f64,
    device: &Device,
    dtype: DType,
) -> CResult<(Tensor, Tensor)> {
    let half = head_dim / 2;
    let inv: Vec<f32> = (0..half)
        .map(|i| (1.0f64 / theta.powf(2.0 * i as f64 / head_dim as f64)) as f32)
        .collect();
    let inv = Tensor::from_vec(inv, (1, half), device)?;
    let positions = Tensor::arange(0u32, seq as u32, device)?
        .to_dtype(DType::F32)?
        .reshape((seq, 1))?;
    let freqs = positions.matmul(&inv)?;
    Ok((freqs.cos()?.to_dtype(dtype)?, freqs.sin()?.to_dtype(dtype)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reference `rotate_half` rotation in the HF convention, kept to pin the fused kernel.
    fn reference_rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> CResult<Tensor> {
        let half = x.dim(D::Minus1)? / 2;
        let x1 = x.narrow(D::Minus1, 0, half)?;
        let x2 = x.narrow(D::Minus1, half, half)?;
        let cos = cos.unsqueeze(0)?.unsqueeze(0)?;
        let sin = sin.unsqueeze(0)?.unsqueeze(0)?;
        let out1 = (x1.broadcast_mul(&cos)? - x2.broadcast_mul(&sin)?)?;
        let out2 = (x1.broadcast_mul(&sin)? + x2.broadcast_mul(&cos)?)?;
        Tensor::cat(&[&out1, &out2], D::Minus1)
    }

    #[test]
    fn fused_rope_matches_rotate_half() {
        let device = Device::Cpu;
        let shape = (1, 2, 5, 8);
        let x = Tensor::rand(-1f32, 1f32, shape, &device)
            .unwrap()
            .contiguous()
            .unwrap();
        let (cos, sin) = rope_tables(5, 8, 10_000.0, &device, DType::F32).unwrap();
        let want = reference_rope(&x, &cos, &sin).unwrap();
        let got = candle_nn::rotary_emb::rope(&x, &cos, &sin).unwrap();
        let max = (&got - &want)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(max < 1e-5, "fused rope vs rotate_half: max |delta| {max}");
    }

    #[test]
    fn rope_tables_longer_than_the_sequence_are_accepted() {
        // The runtime caches `ROPE_FLOOR` positions and hands the same table to shorter calls.
        let device = Device::Cpu;
        let x = Tensor::rand(-1f32, 1f32, (1, 2, 7, 8), &device)
            .unwrap()
            .contiguous()
            .unwrap();
        let (cos, sin) = rope_tables(64, 8, 10_000.0, &device, DType::F32).unwrap();
        let got = candle_nn::rotary_emb::rope(&x, &cos, &sin).unwrap();
        // The reference op needs exactly one row per position; the fused kernel tolerates the slack.
        let short_cos = cos.narrow(0, 0, 7).unwrap();
        let short_sin = sin.narrow(0, 0, 7).unwrap();
        let want = reference_rope(&x, &short_cos, &short_sin).unwrap();
        let max = (&got - &want)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(
            max < 1e-5,
            "short sequence with a long table: max |delta| {max}"
        );
    }

    #[test]
    fn resolve_rope_slot_reuses_same_arc_for_shorter_seq() {
        let device = Device::Cpu;
        let mut slot: RopeCache = None;
        let first = resolve_rope_slot(&mut slot, 64, 8, 10_000.0, &device, DType::F32).unwrap();
        let second = resolve_rope_slot(&mut slot, 32, 8, 10_000.0, &device, DType::F32).unwrap();
        assert!(Arc::ptr_eq(&first, &second));
    }

    #[test]
    fn layer_one_missing_attn_norm_returns_err() {
        let device = Device::Cpu;
        let vb = VarBuilder::from_tensors(std::collections::HashMap::new(), DType::F32, &device);
        let cfg = EncoderConfig {
            vocab_size: 4,
            hidden_size: 4,
            num_hidden_layers: 2,
            num_attention_heads: 1,
            intermediate_size: 8,
            global_attn_every_n_layers: 2,
            local_attention: 4,
            layer_norm_eps: 1e-5,
            global_rope_theta: None,
            local_rope_theta: None,
            rope_parameters: None,
            cls_token_id: None,
            sep_token_id: None,
            layer_types: vec![],
        };
        assert!(EncoderLayer::load(&vb, &cfg, "", 1).is_err());
    }
}
