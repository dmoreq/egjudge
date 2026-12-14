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
//! F16 rounding separately, and `scripts/exp/rust_parity_check.py` gates the F16 runtime against the
//! PyTorch F32 reference (`max |delta| 1.381e-3`, AUC identical, allowance `2e-3`).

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
        let mut interior = vec![f32::NEG_INFINITY; heads * block * window];
        let mut first = vec![f32::NEG_INFINITY; heads * block * window];
        for h in 0..heads {
            for i in 0..block {
                for j in 0..window {
                    if i <= j && j <= i + 2 * radius {
                        interior[(h * block + i) * window + j] = 0.0;
                        if j >= radius {
                            first[(h * block + i) * window + j] = 0.0;
                        }
                    }
                }
            }
        }
        let shape = (1, heads, block, window);
        // Masks take the runtime dtype. F16 is kept because it is measurably faster in the batched
        // call and passes the parity gate: `max |delta| 1.381e-3` vs the PyTorch F32 reference and
        // an identical AUC, against the `2e-3` allowance. `rust_parity_check.py` is the guard.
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
        let radius = self.radius;
        let block = self.block;
        let window = block + 2 * radius;
        // Left pad `radius`, right pad `radius + block` so every full block's key window fits and
        // the last block can shrink to `tail + radius`.
        let k_pad = pad_seq(k, radius, radius + block)?;
        let v_pad = pad_seq(v, radius, radius + block)?;

        // Classify the blocks: interior ones can be batched, edge ones need their own call.
        let mut interior: Vec<usize> = Vec::new();
        let mut edge: Vec<usize> = Vec::new();
        let mut start = 0;
        while start < seq {
            let take = (seq - start).min(block);
            // `take == 1` hits the vector kernel, which ignores the mask; `start == 0` needs the
            // leading-pad exclusion; a short key window needs the tail slice.
            if take == 1 || start == 0 || start + block + radius > seq {
                edge.push(start);
            } else {
                interior.push(start);
            }
            start += block;
        }

        let mut outs: Vec<(usize, Tensor)> = Vec::with_capacity(edge.len() + 1);
        if !interior.is_empty() {
            let batch = interior.len();
            let stacked = |x: &Tensor, len: usize| -> CResult<Tensor> {
                let parts = interior
                    .iter()
                    .map(|&offset| x.narrow(2, offset, len))
                    .collect::<CResult<Vec<_>>>()?;
                let refs: Vec<&Tensor> = parts.iter().collect();
                Tensor::cat(&refs, 0)
            };
            let q_batch = stacked(q, block)?;
            let k_batch = stacked(&k_pad, window)?;
            let v_batch = stacked(&v_pad, window)?;
            // A batch stride of 0 keeps one physical mask for every block, so batching adds no
            // mask memory. `start_offset` stays 0 on every mask passed to `sdpa`.
            let mask = self
                .mask_interior
                .broadcast_as((batch, self.heads, block, window))?;
            let out =
                candle_nn::ops::sdpa(&q_batch, &k_batch, &v_batch, Some(&mask), false, scale, 1.0)?;
            for (index, &offset) in interior.iter().enumerate() {
                outs.push((offset, out.narrow(0, index, 1)?.contiguous()?));
            }
        }
        for &offset in &edge {
            let take = (seq - offset).min(block);
            if take == 1 {
                // Candle's Metal SDPA takes a single-query "vector" kernel that ignores the mask,
                // so a one-row block would attend to the whole key window. Compute that row against
                // exactly its band instead.
                outs.push((offset, self.single_row(q, k, v, offset, scale)?));
                continue;
            }
            // Never let a block read past the last real key: a block whose queries end within
            // `radius` of the sequence end would otherwise see zero-padded tail keys that the band
            // still admits.
            let key_len = (seq - offset + radius).min(window);
            debug_assert!(key_len <= window && take <= key_len);
            let base = if offset == 0 {
                &self.mask_first
            } else {
                &self.mask_interior
            };
            let mask = base
                .narrow(2, 0, take)?
                .narrow(3, 0, key_len)?
                .contiguous()?;
            outs.push((
                offset,
                candle_nn::ops::sdpa(
                    &q.narrow(2, offset, take)?.contiguous()?,
                    &k_pad.narrow(2, offset, key_len)?.contiguous()?,
                    &v_pad.narrow(2, offset, key_len)?.contiguous()?,
                    Some(&mask),
                    false,
                    scale,
                    1.0,
                )?,
            ));
        }
        outs.sort_by_key(|(offset, _)| *offset);
        let refs: Vec<&Tensor> = outs.iter().map(|(_, tensor)| tensor).collect();
        Tensor::cat(&refs, 2)?.to_dtype(out_dtype)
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
    let mask = band_mask(seq, radius, q.device(), q.dtype())?;
    let att = att.broadcast_add(&mask)?;
    let att = candle_nn::ops::softmax_last_dim(&att)?;
    att.matmul(v)
}

/// `0` inside `|i - j| <= radius`, `-inf` outside, shape `(1, 1, seq, seq)`.
fn band_mask(seq: usize, radius: usize, device: &Device, dtype: DType) -> CResult<Tensor> {
    let mut values = vec![0f32; seq * seq];
    for i in 0..seq {
        for j in 0..seq {
            if i.abs_diff(j) > radius {
                values[i * seq + j] = f32::NEG_INFINITY;
            }
        }
    }
    Tensor::from_vec(values, (1, 1, seq, seq), device)?.to_dtype(dtype)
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
