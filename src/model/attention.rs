//! Exact chunked sliding-window attention for Metal.
//!
//! Sliding-window layers need each query to see only keys within `|i - j| <= radius`. The dense
//! path materialises a `(seq, seq)` additive mask and pays `O(seq^2)` attention on every local
//! layer, which dominates the forward pass on long Rust snippets (a 1,779-token pair spends
//! `703.8 ms` in a 10-layer model against `64.3 ms` for one layer).
//!
//! This module computes the same result in `O(seq * radius)` FLOPs. Keys are zero-padded by
//! `radius` on the left and `radius + block` on the right, so every block reads a contiguous key
//! window of `block + 2 * radius` positions. The additive mask is static and shared across calls:
//! it encodes `i <= j <= i + 2 * radius` (the band after the `radius` left shift) and, for the
//! first block, the leading pad exclusion.
//!
//! Blocks whose full key window exists are *interior*: they share one mask and one key-window
//! shape, so they are stacked along the batch axis and served by a single fused
//! `candle_nn::ops::sdpa` call. The first block and the tail keep their own call because the first
//! needs the leading-pad exclusion and the tail a shorter key window.
//!
//! Attention runs in the model dtype (F16 for the shipped checkpoints); the dense reference used
//! by the tests is F32. `chunked_matches_dense_band` pins the chunk geometry in F32 and the shipped
//! F16 rounding separately.

use candle_core::{DType, Device, Result as CResult, Tensor, D};

/// Query block size. A multiple of the Metal SDPA tile (`BQ = 32`) so each block maps to four
/// tiles, and at least `radius` so no block before the first can start below key 0.
pub const BLOCK: usize = 128;

pub struct ChunkedSwa {
    block: usize,
    radius: usize,
    heads: usize,
    mask_first: Tensor,
    mask_interior: Tensor,
}

impl ChunkedSwa {
    /// Build the two static masks for `heads` attention heads and a sliding window of `radius`.
    ///
    /// `mask_interior[i][j] = 0` when `i <= j <= i + 2 * radius`, `-inf` otherwise.
    /// `mask_first` additionally rejects the `radius` leading pad keys (`j < radius`).
    pub fn new(heads: usize, radius: usize, device: &Device, dtype: DType) -> CResult<Self> {
        let block = BLOCK;
        if radius > block {
            // Blocks before the first would start below key 0 and admit left pad keys.
            return Err(candle_core::Error::Msg(format!(
                "chunked swa: radius {radius} exceeds block {block}"
            )));
        }
        let window = block + 2 * radius;
        let mut interior = vec![f32::NEG_INFINITY; block * window];
        let mut first = vec![f32::NEG_INFINITY; block * window];
        for i in 0..block {
            for j in 0..window {
                if i <= j && j <= i + 2 * radius {
                    interior[i * window + j] = 0.0;
                    if j >= radius {
                        first[i * window + j] = 0.0;
                    }
                }
            }
        }
        let shape = (1, 1, block, window);
        // Masks take the runtime dtype (F16 for shipped checkpoints) and broadcast across heads.
        Ok(Self {
            block,
            radius,
            heads,
            mask_first: Tensor::from_vec(first, shape, device)?.to_dtype(dtype)?,
            mask_interior: Tensor::from_vec(interior, shape, device)?.to_dtype(dtype)?,
        })
    }

    /// `q`, `k`, `v`: `(1, heads, seq, head_dim)` contiguous. Returns `(1, heads, seq, head_dim)`.
    pub fn forward(&self, q: &Tensor, k: &Tensor, v: &Tensor, scale: f32) -> CResult<Tensor> {
        let (_, heads, seq, _) = q.dims4()?;
        if heads != self.heads {
            return Err(candle_core::Error::Msg(format!(
                "chunked swa: {heads} heads, masks built for {}",
                self.heads
            )));
        }
        let out_dtype = q.dtype();
        let k_pad = pad_seq(k, self.radius, self.radius + self.block)?;
        let v_pad = pad_seq(v, self.radius, self.radius + self.block)?;
        let (interior, edge) = self.partition_blocks(seq);
        let mut outs = Vec::with_capacity(edge.len() + 1);
        self.forward_interior(q, &k_pad, &v_pad, &interior, scale, &mut outs)?;
        for offset in edge {
            outs.push((
                offset,
                self.forward_edge(q, k, v, &k_pad, &v_pad, seq, offset, scale)?,
            ));
        }
        outs.sort_by_key(|(offset, _)| *offset);
        let refs: Vec<&Tensor> = outs.iter().map(|(_, tensor)| tensor).collect();
        Tensor::cat(&refs, 2)?.to_dtype(out_dtype)
    }

    fn partition_blocks(&self, seq: usize) -> (Vec<usize>, Vec<usize>) {
        let mut interior = Vec::new();
        let mut edge = Vec::new();
        let mut start = 0;
        while start < seq {
            let take = (seq - start).min(self.block);
            if take == 1 || start == 0 || start + self.block + self.radius > seq {
                edge.push(start);
            } else {
                interior.push(start);
            }
            start += self.block;
        }
        (interior, edge)
    }

    fn forward_interior(
        &self,
        q: &Tensor,
        k_pad: &Tensor,
        v_pad: &Tensor,
        interior: &[usize],
        scale: f32,
        outs: &mut Vec<(usize, Tensor)>,
    ) -> CResult<()> {
        if interior.is_empty() {
            return Ok(());
        }
        let window = self.block + 2 * self.radius;
        let q_batch = stack_slices(q, interior, self.block)?;
        let k_batch = stack_slices(k_pad, interior, window)?;
        let v_batch = stack_slices(v_pad, interior, window)?;
        let mask =
            self.mask_interior
                .broadcast_as((interior.len(), self.heads, self.block, window))?;
        let out =
            candle_nn::ops::sdpa(&q_batch, &k_batch, &v_batch, Some(&mask), false, scale, 1.0)?;
        for (index, &offset) in interior.iter().enumerate() {
            outs.push((offset, out.narrow(0, index, 1)?.contiguous()?));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_edge(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        k_pad: &Tensor,
        v_pad: &Tensor,
        seq: usize,
        offset: usize,
        scale: f32,
    ) -> CResult<Tensor> {
        let take = (seq - offset).min(self.block);
        if take == 1 {
            return self.single_row(q, k, v, offset, scale);
        }
        let window = self.block + 2 * self.radius;
        let key_len = (seq - offset + self.radius).min(window);
        let base = if offset == 0 {
            &self.mask_first
        } else {
            &self.mask_interior
        };
        let mask = base
            .narrow(2, 0, take)?
            .narrow(3, 0, key_len)?
            .broadcast_as((1, self.heads, take, key_len))?
            .contiguous()?;
        candle_nn::ops::sdpa(
            &q.narrow(2, offset, take)?.contiguous()?,
            &k_pad.narrow(2, offset, key_len)?.contiguous()?,
            &v_pad.narrow(2, offset, key_len)?.contiguous()?,
            Some(&mask),
            false,
            scale,
            1.0,
        )
    }

    /// Dense attention for a single query row against exactly its band `[start - radius, start]`.
    fn single_row(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        start: usize,
        scale: f32,
    ) -> CResult<Tensor> {
        let lo = start.saturating_sub(self.radius);
        let len = start - lo + 1;
        let q_row = q.narrow(2, start, 1)?;
        let k_band = k.narrow(2, lo, len)?;
        let v_band = v.narrow(2, lo, len)?;
        let att = (q_row.matmul(&k_band.transpose(D::Minus2, D::Minus1)?)? * f64::from(scale))?;
        let att = candle_nn::ops::softmax_last_dim(&att)?;
        att.matmul(&v_band)
    }
}

fn stack_slices(x: &Tensor, offsets: &[usize], len: usize) -> CResult<Tensor> {
    let parts = offsets
        .iter()
        .map(|&offset| x.narrow(2, offset, len))
        .collect::<CResult<Vec<_>>>()?;
    let refs: Vec<&Tensor> = parts.iter().collect();
    Tensor::cat(&refs, 0)
}

/// Zero-pad a `(1, heads, seq, dim)` tensor along the sequence dimension.
fn pad_seq(x: &Tensor, left: usize, right: usize) -> CResult<Tensor> {
    let (b, heads, seq, dim) = x.dims4()?;
    if left == 0 && right == 0 {
        return x.contiguous();
    }
    let device = x.device();
    let left_pad = Tensor::zeros((b, heads, left, dim), x.dtype(), device)?;
    let right_pad = Tensor::zeros((b, heads, right, dim), x.dtype(), device)?;
    let padded = Tensor::cat(&[&left_pad, x, &right_pad], 2)?;
    debug_assert_eq!(padded.dim(2)?, seq + left + right);
    padded.contiguous()
}

/// Dense reference for tests and the CPU fallback: `softmax(q k^T * scale + band) v`.
pub fn dense_band_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    radius: usize,
    scale: f32,
) -> CResult<Tensor> {
    let seq = q.dim(D::Minus2)?;
    let att = q.matmul(&k.transpose(D::Minus2, D::Minus1)?)?;
    let att = (att * f64::from(scale))?;
    let mask = super::band_mask(seq, radius, q.device(), q.dtype())?.reshape((1, 1, seq, seq))?;
    let att = att.broadcast_add(&mask)?;
    let att = candle_nn::ops::softmax_last_dim(&att)?;
    att.matmul(v)
}

#[cfg(all(test, target_os = "macos"))]
mod metal_tests {
    use super::{dense_band_attention, ChunkedSwa};
    use candle_core::{DType, Device, Tensor};

    fn check(seq: usize, heads: usize, dim: usize, radius: usize, dtype: DType, tolerance: f32) {
        let Ok(device) = Device::new_metal(0) else {
            return;
        };
        let shape = (1, heads, seq, dim);
        let make = || {
            Tensor::rand(-1f32, 1f32, shape, &device)
                .unwrap()
                .to_dtype(dtype)
                .unwrap()
                .contiguous()
                .unwrap()
        };
        let (q, k, v) = (make(), make(), make());
        let scale = (dim as f32).powf(-0.5);
        let swa = ChunkedSwa::new(heads, radius, &device, dtype).unwrap();
        let got = swa.forward(&q, &k, &v, scale).unwrap();
        let want = dense_band_attention(&q, &k, &v, radius, scale).unwrap();
        let delta = (&got - &want)
            .unwrap()
            .abs()
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();
        let max = delta.max(0).unwrap().to_scalar::<f32>().unwrap();
        assert!(
            max < tolerance,
            "seq {seq} radius {radius} {dtype:?}: max |delta| {max}"
        );
    }

    #[test]
    fn chunked_matches_dense_band() {
        // F32 keeps this case about the chunk geometry, not F16 rounding. Covers a single short
        // block, exact block boundaries, a 1-query tail (the vector-kernel trap), a
        // no-interior-block shape (300), and multi-block batches (512, 766, 1024).
        for seq in [63usize, 64, 65, 128, 129, 256, 257, 300, 512, 766, 1024] {
            check(seq, 6, 64, 64, DType::F32, 2e-4);
        }
    }

    #[test]
    fn chunked_matches_dense_band_f16() {
        // The shipped checkpoints run F16, so the batched path is pinned in the dtype it ships in.
        for seq in [300usize, 512, 766, 1024] {
            check(seq, 6, 64, 64, DType::F16, 1e-3);
        }
    }
}
