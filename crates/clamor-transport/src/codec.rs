//! Activation codecs. f16 halves traffic versus f32; symmetric per-frame int8 quarters it.
//! The loss is small for hidden states but not zero: planners should treat int8 as an opt-in
//! for slow links, and the engine should validate perplexity before enabling it by default.

use half::f16;

pub fn f32_to_f16(x: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(x.len() * 2);
    for &v in x {
        out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
    }
    out
}

pub fn f16_to_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(2).map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32()).collect()
}

/// Largest value sent unscaled in f16. f16 tops out at 65504, and some models' hidden states go
/// past it (Gemma 3 4B in its middle layers): unscaled, those became infinity on the wire, then
/// NaN, and the next device wrote <pad> (shown as nothing) until the context was full.
const F16_SAFE: f32 = 32768.0;

/// f16 with a frame scale: returns (bytes, scale) where value ~= f16 * scale. The scale is 1.0
/// unless the frame holds values past f16's range; then a power of two, which keeps every value's
/// f16 precision (only values below ~1e-4 times the scale lose some).
pub fn f32_to_f16_scaled(x: &[f32]) -> (Vec<u8>, f32) {
    let max = x.iter().filter(|v| v.is_finite()).fold(0.0f32, |m, v| m.max(v.abs()));
    if max <= F16_SAFE {
        return (f32_to_f16(x), 1.0);
    }
    let scale = (max / F16_SAFE).log2().ceil().exp2();
    let y: Vec<f32> = x.iter().map(|v| v / scale).collect();
    (f32_to_f16(&y), scale)
}

/// The inverse of `f32_to_f16_scaled`. Senders before 0.9.9 always sent 1.0 (anything not a
/// positive finite number is taken as 1.0).
pub fn f16_to_f32_scaled(b: &[u8], scale: f32) -> Vec<f32> {
    let y = f16_to_f32(b);
    if scale == 1.0 || !(scale.is_finite() && scale > 0.0) {
        return y;
    }
    y.into_iter().map(|v| v * scale).collect()
}

/// Returns (int8 bytes, scale) where value ~= byte as i8 * scale.
pub fn quantize_i8(x: &[f32]) -> (Vec<u8>, f32) {
    let max = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let scale = if max == 0.0 { 1.0 } else { max / 127.0 };
    let q = x.iter().map(|v| ((v / scale).round().clamp(-127.0, 127.0) as i8) as u8).collect();
    (q, scale)
}

/// The largest |value| in an activation frame's data (f16 or int8, times its scale), without
/// converting the whole frame: f16's magnitude bits order like the values. Not-a-number counts
/// as infinite.
pub fn largest_value(dtype: crate::frame::DType, data: &[u8], scale: f32) -> f32 {
    let scale = if scale.is_finite() && scale > 0.0 { scale } else { 1.0 };
    match dtype {
        crate::frame::DType::F16 => {
            let bits = data.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]]) & 0x7fff).max().unwrap_or(0);
            let v = f16::from_bits(bits).to_f32();
            if v.is_nan() { f32::INFINITY } else { v * scale }
        }
        crate::frame::DType::I8 => data.iter().map(|&b| (b as i8).unsigned_abs()).max().unwrap_or(0) as f32 * scale,
        crate::frame::DType::None => 0.0,
    }
}

pub fn dequantize_i8(b: &[u8], scale: f32) -> Vec<f32> {
    b.iter().map(|&v| (v as i8) as f32 * scale).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn largest_value_of_a_frame() {
        let x = [1.5f32, -300.0, 2.0, 70000.0];
        let (b, sc) = f32_to_f16_scaled(&x);
        let m = largest_value(crate::frame::DType::F16, &b, sc);
        assert!((m - 70000.0).abs() / 70000.0 < 1e-3, "{m}");
        let (q, s) = quantize_i8(&x);
        assert!((largest_value(crate::frame::DType::I8, &q, s) - 70000.0).abs() < 1.0);
        assert_eq!(largest_value(crate::frame::DType::F16, &f32_to_f16(&[f32::NAN, 1.0]), 1.0), f32::INFINITY);
    }

    fn sample() -> Vec<f32> {
        (0..512).map(|i| ((i as f32) * 0.37).sin() * 3.0).collect()
    }

    #[test]
    fn f16_roundtrip_is_close() {
        let x = sample();
        let y = f16_to_f32(&f32_to_f16(&x));
        for (a, b) in x.iter().zip(&y) {
            assert!((a - b).abs() <= a.abs() * 1e-3 + 1e-4, "{a} vs {b}");
        }
    }

    /// Gemma 3's hidden states pass 65504 (f16's largest): they must arrive as numbers, not
    /// infinity, with f16's usual precision.
    #[test]
    fn f16_frames_past_its_range_arrive_finite() {
        let mut x = sample();
        x.extend([65504.0, -70000.0, 123456.7, 1.5e6, 0.0, -2.25]);
        assert!(f16_to_f32(&f32_to_f16(&x)).iter().any(|v| v.is_infinite()), "unscaled f16 overflows");
        let (b, scale) = f32_to_f16_scaled(&x);
        assert!(scale > 1.0 && scale.log2().fract() == 0.0, "a power of two: {scale}");
        let y = f16_to_f32_scaled(&b, scale);
        for (a, b) in x.iter().zip(&y) {
            assert!(b.is_finite() && (a - b).abs() <= a.abs() * 1e-3 + 1e-4 * scale, "{a} vs {b}");
        }
        // In range: unchanged, scale 1 (what every sender before 0.9.9 sent).
        let (b, scale) = f32_to_f16_scaled(&sample());
        assert_eq!((b, scale), (f32_to_f16(&sample()), 1.0));
        assert_eq!(f16_to_f32_scaled(&f32_to_f16(&[3.0]), 0.0), vec![3.0], "a missing scale reads as 1");
    }

    #[test]
    fn i8_error_is_within_half_a_step() {
        let x = sample();
        let (q, s) = quantize_i8(&x);
        assert_eq!(q.len(), x.len());
        let y = dequantize_i8(&q, s);
        for (a, b) in x.iter().zip(&y) {
            assert!((a - b).abs() <= s / 2.0 + 1e-6);
        }
    }

    #[test]
    fn zeros_survive() {
        let (q, s) = quantize_i8(&[0.0; 8]);
        assert!(dequantize_i8(&q, s).iter().all(|&v| v == 0.0));
    }

    #[test]
    fn sizes_shrink() {
        let x = sample();
        assert_eq!(f32_to_f16(&x).len(), x.len() * 2);
        assert_eq!(quantize_i8(&x).0.len(), x.len());
    }
}
