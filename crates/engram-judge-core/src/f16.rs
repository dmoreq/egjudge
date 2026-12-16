//! Pure-Rust IEEE-754 binary16 (`f16`) codec, dot products, and Matryoshka truncation.

#[inline]
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let exp_unbiased = exp - 127 + 15;
    if exp_unbiased >= 31 {
        return sign | 0x7c00;
    }
    if exp_unbiased <= 0 {
        if exp_unbiased < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (14 - exp_unbiased);
        return sign | (m as u16);
    }
    let half_exp = (exp_unbiased as u16) << 10;
    let half_mant = (mant >> 13) as u16;
    let round_bit = (mant >> 12) & 1;
    sign | (half_exp + half_mant + round_bit as u16)
}

#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x03ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = 127 - 15 + 1;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        return f32::from_bits(sign | (e << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
    }
    let exp_f32 = exp + (127 - 15);
    f32::from_bits(sign | (exp_f32 << 23) | (mant << 13))
}

pub fn encode_f16_le(vec: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vec.len() * 2);
    for &v in vec {
        out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
    }
    out
}

pub fn decode_f16_le(bytes: &[u8]) -> Vec<f32> {
    if !bytes.len().is_multiple_of(2) {
        return Vec::new();
    }
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| f16_to_f32(u16::from_le_bytes(*c)))
        .collect()
}

pub fn dot_f32_f16_le(a: &[f32], b: &[u8]) -> f32 {
    if !b.len().is_multiple_of(2) || a.len() != b.len() / 2 {
        return 0.0;
    }
    let mut sum = 0.0f32;
    for (&va, cb) in a.iter().zip(b.as_chunks::<2>().0) {
        let vb = f16_to_f32(u16::from_le_bytes(*cb));
        if !va.is_finite() || !vb.is_finite() {
            return 0.0;
        }
        sum += va * vb;
    }
    if sum.is_finite() {
        sum
    } else {
        0.0
    }
}

pub fn dot_f16_le(a: &[u8], b: &[u8]) -> f32 {
    if a.len() != b.len() || !a.len().is_multiple_of(2) {
        return 0.0;
    }
    let mut sum = 0.0f32;
    for (ca, cb) in a.as_chunks::<2>().0.iter().zip(b.as_chunks::<2>().0.iter()) {
        let va = f16_to_f32(u16::from_le_bytes(*ca));
        let vb = f16_to_f32(u16::from_le_bytes(*cb));
        if !va.is_finite() || !vb.is_finite() {
            return 0.0;
        }
        sum += va * vb;
    }
    if sum.is_finite() {
        sum
    } else {
        0.0
    }
}

/// Truncate a Matryoshka embedding to `target_dim` and re-normalize to unit L2 norm.
pub fn truncate_and_renorm(vec: &[f32], target_dim: usize) -> Option<Vec<f32>> {
    if target_dim == 0 || target_dim > vec.len() {
        return None;
    }
    let slice = &vec[..target_dim];
    if !slice.iter().all(|v| v.is_finite()) {
        return None;
    }
    let norm = slice.iter().map(|v| v * v).sum::<f32>().sqrt();
    if !norm.is_finite() || norm <= 1e-12 {
        return None;
    }
    Some(slice.iter().map(|v| v / norm).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_roundtrip_cosine_stays_within_1e3() {
        let mut a: Vec<f32> = (0..384).map(|i| (i as f32 * 0.13).sin()).collect();
        let mut b: Vec<f32> = (0..384).map(|i| (i as f32 * 0.17).cos()).collect();
        let norm_a = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let norm_b = b.iter().map(|x| x * x).sum::<f32>().sqrt();
        for x in &mut a {
            *x /= norm_a;
        }
        for x in &mut b {
            *x /= norm_b;
        }
        let exact: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        let enc_a = encode_f16_le(&a);
        let enc_b = encode_f16_le(&b);
        assert_eq!(enc_a.len(), 768);
        let approx = dot_f16_le(&enc_a, &enc_b);
        assert!(
            (exact - approx).abs() < 1e-3,
            "exact={exact} approx={approx}"
        );
    }

    #[test]
    fn truncate_and_renorm_handles_valid_and_invalid_inputs() {
        let v = vec![0.3, 0.4, 0.5, 0.6];
        let trunc = truncate_and_renorm(&v, 2).unwrap();
        assert_eq!(trunc.len(), 2);
        let norm = trunc.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-6);
        assert!((trunc[0] - 0.6).abs() < 1e-6);
        assert!((trunc[1] - 0.8).abs() < 1e-6);

        assert!(truncate_and_renorm(&v, 0).is_none());
        assert!(truncate_and_renorm(&v, 5).is_none());
        assert!(truncate_and_renorm(&[0.0, 0.0, 1.0], 2).is_none());
        assert!(truncate_and_renorm(&[f32::NAN, 1.0], 2).is_none());
    }
}
