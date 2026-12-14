//! Cached RoPE tables shared by every encoder layer.
//!
//! Local and global attention keep independent slots: their theta can differ, and rebuilding a
//! `(seq, head_dim / 2)` table per forward pass costs a matmul the model cannot reuse.

use std::sync::Arc;

use candle_core::{DType, Device, Result as CResult, Tensor};

/// `(cos, sin)` RoPE tables for one sequence length, shared by every layer.
pub(super) type RopeTables = Arc<(Tensor, Tensor)>;
/// Cached tables plus the `(capacity, theta)` they were built for.
pub(super) type RopeCache = Option<(usize, f64, RopeTables)>;

/// Smallest RoPE allocation. Tables are grown to at least this length so the common 200-2048
/// token snippet reuses one pair instead of rebuilding it on every distinct sequence length.
pub(super) const ROPE_FLOOR: usize = 2048;

pub(super) fn resolve_rope_slot(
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
        let half = x.dim(candle_core::D::Minus1)? / 2;
        let x1 = x.narrow(candle_core::D::Minus1, 0, half)?;
        let x2 = x.narrow(candle_core::D::Minus1, half, half)?;
        let cos = cos.unsqueeze(0)?.unsqueeze(0)?;
        let sin = sin.unsqueeze(0)?.unsqueeze(0)?;
        let out1 = (x1.broadcast_mul(&cos)? - x2.broadcast_mul(&sin)?)?;
        let out2 = (x1.broadcast_mul(&sin)? + x2.broadcast_mul(&cos)?)?;
        Tensor::cat(&[&out1, &out2], candle_core::D::Minus1)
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
}
