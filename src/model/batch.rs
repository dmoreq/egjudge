//! Deduplicated embedding batch helper for `embed --stdin` and `serve`.
//!
//! Padded `B > 1` `dense_attention` was benchmarked on Apple M3 Metal (`0.47x`
//! slower than `B = 1` `ChunkedSwa`) and CPU (`4.5x` Peak RSS spike from
//! materialising `(B, heads, seq, seq)` masks), so each unique sequence runs
//! through the unpadded `B = 1` `ChunkedSwa` fast path while deduplicating
//! repeated inputs within the batch.

use std::collections::HashMap;

use candle_core::Tensor;

use super::{EncoderModel, Pooling};
use crate::error::Result;

/// Deduplicate identical tokenised sequences and embed each unique sequence via `B = 1`.
pub(super) fn embed_unique_sequences(
    model: &mut EncoderModel,
    sequences: Vec<Vec<u32>>,
) -> Result<Vec<Vec<f32>>> {
    if sequences.is_empty() {
        return Ok(Vec::new());
    }
    let mut unique: Vec<Vec<u32>> = Vec::new();
    let mut seen: HashMap<Vec<u32>, usize> = HashMap::new();
    let mut remap = Vec::with_capacity(sequences.len());
    for seq in sequences {
        if let Some(&u_idx) = seen.get(&seq) {
            remap.push(u_idx);
        } else {
            let u_idx = unique.len();
            seen.insert(seq.clone(), u_idx);
            unique.push(seq);
            remap.push(u_idx);
        }
    }
    let pooling = model.pooling();
    let device = model.device.clone();
    let mut unique_vecs = Vec::with_capacity(unique.len());
    for ids in &unique {
        let token_ids = Tensor::from_slice(ids, (1, ids.len()), &device)?;
        let hidden = model.encoder.forward(&token_ids)?;
        let batch = hidden.get(0)?;
        let pooled = match pooling {
            Pooling::Cls => batch.get(0)?,
            Pooling::Mean => batch.mean(0)?,
        };
        let vec = pooled.to_dtype(candle_core::DType::F32)?.to_vec1::<f32>()?;
        unique_vecs.push(super::l2_normalize(&vec)?);
    }
    Ok(remap.into_iter().map(|i| unique_vecs[i].clone()).collect())
}
