//! AArch64 reference dequantization. The weights' F32 values are exactly the
//! scalar affine decoder's values; matvec's activation precision and summation
//! order are unchanged. This path is safe for reference CPU RPC.

use super::{GgmlType, h, scale_min_k4};
use std::arch::aarch64::*;

fn available() -> bool {
    static AVAILABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *AVAILABLE.get_or_init(|| std::arch::is_aarch64_feature_detected!("neon")
        && std::env::var_os("STRATA_SCALAR").is_none())
}

pub(super) fn row(ty: GgmlType, src: &[u8], dst: &mut [f32]) -> bool {
    let kernel: unsafe fn(&[u8], &mut [f32]) = match ty {
        GgmlType::Q4K => q4k,
        GgmlType::Q6K => q6k,
        GgmlType::Q4_0 => q4::<false>,
        GgmlType::Q4_1 => q4::<true>,
        GgmlType::Q8_0 => q8,
        _ => return false,
    };
    if !available() { return false; }
    for (b, y) in src.chunks_exact(ty.block_bytes()).zip(dst.chunks_exact_mut(ty.block_elems())) {
        // Nonfinite coefficients are unusual for real weights. Preserve the
        // scalar handling and NaN payloads even for malformed inputs.
        let scale_at = if ty == GgmlType::Q6K { 208 } else { 0 };
        if !h(b, scale_at).is_finite()
            || (matches!(ty, GgmlType::Q4K | GgmlType::Q4_1) && !h(b, 2).is_finite())
        {
            super::dequant_row_scalar(ty, b, y);
        } else {
            // Byte and destination lengths are checked by the exact chunks
            // above, and NEON is available on the running CPU.
            unsafe { kernel(b, y) };
        }
    }
    true
}

/// Convert 16 signed codes into affine values. Deliberately avoid fused
/// multiply/add, and skip an offset of either signed zero just like affine_value.
#[target_feature(enable = "neon")]
unsafe fn write16(codes: int8x16_t, scale: f32, offset: f32, dst: *mut f32) {
    unsafe {
        let lo = vmovl_s8(vget_low_s8(codes));
        let hi = vmovl_s8(vget_high_s8(codes));
        let quads = [vget_low_s16(lo), vget_high_s16(lo), vget_low_s16(hi), vget_high_s16(hi)];
        for (i, quad) in quads.into_iter().enumerate() {
            let val = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(quad)), scale);
            let val = if offset == 0.0 { val } else { vaddq_f32(val, vdupq_n_f32(offset)) };
            vst1q_f32(dst.add(i * 4), val);
        }
    }
}

#[target_feature(enable = "neon")]
unsafe fn q4<const OFFSET: bool>(b: &[u8], y: &mut [f32]) {
    unsafe {
        let start = if OFFSET { 4 } else { 2 };
        let d = h(b, 0);
        let m = if OFFSET { h(b, 2) } else { 0.0 };
        let q = vld1q_u8(b.as_ptr().add(start));
        let mask = vdupq_n_u8(15);
        let zero = vdupq_n_u8(if OFFSET { 0 } else { 8 });
        let lo = vreinterpretq_s8_u8(vsubq_u8(vandq_u8(q, mask), zero));
        let hi = vreinterpretq_s8_u8(vsubq_u8(vshrq_n_u8::<4>(q), zero));
        write16(lo, d, m, y.as_mut_ptr());
        write16(hi, d, m, y.as_mut_ptr().add(16));
    }
}

#[target_feature(enable = "neon")]
unsafe fn q8(b: &[u8], y: &mut [f32]) {
    unsafe {
        let d = h(b, 0);
        for i in 0..2 {
            let q = vld1q_s8(b.as_ptr().add(2 + 16 * i).cast());
            write16(q, d, 0.0, y.as_mut_ptr().add(16 * i));
        }
    }
}

#[target_feature(enable = "neon")]
unsafe fn q4k(b: &[u8], y: &mut [f32]) {
    unsafe {
        let (d, min, sc) = (h(b, 0), h(b, 2), &b[4..16]);
        let mask = vdupq_n_u8(15);
        for j in 0..4 {
            let (s1, m1) = scale_min_k4(2 * j, sc);
            let (s2, m2) = scale_min_k4(2 * j + 1, sc);
            let (d1, m1, d2, m2) = (d * s1 as f32, min * m1 as f32, d * s2 as f32, min * m2 as f32);
            for i in 0..2 {
                let q = vld1q_u8(b.as_ptr().add(16 + 32 * j + 16 * i));
                write16(vreinterpretq_s8_u8(vandq_u8(q, mask)), d1, -m1, y.as_mut_ptr().add(64 * j + 16 * i));
                write16(vreinterpretq_s8_u8(vshrq_n_u8::<4>(q)), d2, -m2, y.as_mut_ptr().add(64 * j + 32 + 16 * i));
            }
        }
    }
}

#[target_feature(enable = "neon")]
unsafe fn q6k(b: &[u8], y: &mut [f32]) {
    unsafe {
        let d = h(b, 208);
        let mask = vdupq_n_u8(15);
        let upper = vdupq_n_u8(3);
        let zero = vdupq_n_u8(32);
        for n in 0..2 {
            for l in 0..2 {
                let ql = vld1q_u8(b.as_ptr().add(64 * n + l * 16));
                let qr = vld1q_u8(b.as_ptr().add(64 * n + l * 16 + 32));
                let qh = vld1q_u8(b.as_ptr().add(128 + 32 * n + l * 16));
                let codes = [
                    vorrq_u8(vandq_u8(ql, mask), vshlq_n_u8::<4>(vandq_u8(qh, upper))),
                    vorrq_u8(vandq_u8(qr, mask), vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<2>(qh), upper))),
                    vorrq_u8(vshrq_n_u8::<4>(ql), vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<4>(qh), upper))),
                    vorrq_u8(vshrq_n_u8::<4>(qr), vshlq_n_u8::<4>(vshrq_n_u8::<6>(qh))),
                ];
                for (j, code) in codes.into_iter().enumerate() {
                    let scale = d * b[192 + 8 * n + l + 2 * j] as i8 as f32;
                    write16(vreinterpretq_s8_u8(vsubq_u8(code, zero)), scale, 0.0,
                        y.as_mut_ptr().add(128 * n + 16 * l + 32 * j));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reference_rows_bit_exact() {
        if !available() { return; }
        let mut r = 0x12345678abcdefu64;
        let mut next = || { r ^= r << 13; r ^= r >> 7; r ^= r << 17; r as u8 };
        for ty in [GgmlType::Q4K, GgmlType::Q6K, GgmlType::Q4_0, GgmlType::Q4_1, GgmlType::Q8_0] {
            let mut bytes = vec![0; ty.block_bytes() * 4];
            let mut expect = vec![0.0; ty.block_elems() * 4];
            let mut got = expect.clone();
            for i in 0..256 {
                bytes.iter_mut().for_each(|v| *v = next());
                for (j, block) in bytes.chunks_exact_mut(ty.block_bytes()).enumerate() {
                    let scale = [0x0000u16, 0x8000, 0x0001, 0x7bff, 0xfbff, 0x7e00, 0x7c00, 0x3c00, 0xbc00][(i+j)%9];
                    let at = if ty == GgmlType::Q6K { 208 } else { 0 };
                    block[at..at+2].copy_from_slice(&scale.to_le_bytes());
                    if matches!(ty, GgmlType::Q4K | GgmlType::Q4_1) {
                        let min = [0x8000u16, 0x0000, 0x0001, 0x3c00, 0xbc00, 0x7c00][(i+j)%6];
                        block[2..4].copy_from_slice(&min.to_le_bytes());
                    }
                }
                super::super::dequant_row_scalar(ty, &bytes, &mut expect);
                assert!(row(ty, &bytes, &mut got));
                for (j, (&a, &b)) in got.iter().zip(&expect).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "{ty:?} row {i}, element {j}");
                }
            }
        }
    }
}
