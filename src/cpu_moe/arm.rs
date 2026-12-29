//! ARM64 integer group dots, preserving the grouped affine kernel's scale,
//! offset and accumulation order. No architecture-specific GGUF repacking.

use std::arch::aarch64::*;

type Dot16 = unsafe fn(&[i16], &[i8]) -> i32;

/// Runtime HWCAP discovery (including Android) prevents executing optional
/// instructions on older Cortex cores. I8MM is opt-in until measured on a
/// representative phone: SMMLA computes two unused cross-products for a
/// single dot and can be slower than SDOT.
pub(super) fn available() -> bool {
    std::arch::is_aarch64_feature_detected!("neon")
        && std::env::var_os("STRATA_SCALAR").is_none()
}

fn choose() -> Dot16 {
    if std::env::var("STRATA_ARM_I8MM").as_deref() == Ok("1")
        && std::arch::is_aarch64_feature_detected!("i8mm")
    {
        i8mm
    } else if std::arch::is_aarch64_feature_detected!("dotprod") {
        dotprod
    } else {
        neon
    }
}

pub(super) fn signed_codes_dot(w: &[i16], q: &[i8]) -> i32 {
    static KERNEL: std::sync::OnceLock<Dot16> = std::sync::OnceLock::new();
    // Called only when NEON was detected; the other grouped affine callers
    // continue using the scalar implementation.
    if !std::arch::is_aarch64_feature_detected!("neon") {
        return super::signed_codes_dot(w, q);
    }
    let kernel = *KERNEL.get_or_init(choose);
    let mut sum = 0;
    let mut ws = w.chunks_exact(16);
    let mut qs = q.chunks_exact(16);
    for (a, b) in ws.by_ref().zip(qs.by_ref()) {
        // Both chunks contain 16 initialized elements.
        sum += unsafe { kernel(a, b) };
    }
    sum + super::signed_codes_dot(ws.remainder(), qs.remainder())
}

/// Multiply in i32 (never saturating or overflowing i16 products).
#[target_feature(enable = "neon")]
unsafe fn neon(w: &[i16], q: &[i8]) -> i32 {
    unsafe {
        let a = vld1q_s16(w.as_ptr());
        let b = vld1q_s16(w.as_ptr().add(8));
        let x = vld1q_s8(q.as_ptr());
        let lo = vmovl_s8(vget_low_s8(x));
        let hi = vmovl_s8(vget_high_s8(x));
        let r = vmull_s16(vget_low_s16(a), vget_low_s16(lo));
        let r = vmlal_s16(r, vget_high_s16(a), vget_high_s16(lo));
        let r = vmlal_s16(r, vget_low_s16(b), vget_low_s16(hi));
        let r = vmlal_s16(r, vget_high_s16(b), vget_high_s16(hi));
        vaddvq_s32(r)
    }
}

/// Return exact narrow codes, or a fallback indication for a wider format.
/// Q4/Q6/Q8 always satisfy this, but generic affine callers may not.
#[target_feature(enable = "neon")]
unsafe fn narrow(w: &[i16]) -> Option<int8x16_t> {
    unsafe {
        let lo = vld1q_s16(w.as_ptr());
        let hi = vld1q_s16(w.as_ptr().add(8));
        if vminvq_s16(vminq_s16(lo, hi)) < -128 || vmaxvq_s16(vmaxq_s16(lo, hi)) > 127 {
            return None;
        }
        Some(vcombine_s8(vmovn_s16(lo), vmovn_s16(hi)))
    }
}

#[target_feature(enable = "neon,dotprod")]
unsafe fn dotprod(w: &[i16], q: &[i8]) -> i32 {
    unsafe {
        let Some(a) = narrow(w) else { return neon(w, q); };
        let b = vld1q_s8(q.as_ptr());
        let mut acc = vdupq_n_s32(0);
        // SDOT: four 4-element signed integer dots, then exact i32 sum.
        std::arch::asm!("sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
            acc = inout(vreg) acc, a = in(vreg) a, b = in(vreg) b,
            options(pure, nomem, nostack));
        vaddvq_s32(acc)
    }
}

#[target_feature(enable = "neon,i8mm")]
unsafe fn i8mm(w: &[i16], q: &[i8]) -> i32 {
    unsafe {
        let Some(a) = narrow(w) else { return neon(w, q); };
        let b = vld1q_s8(q.as_ptr());
        let mut acc = vdupq_n_s32(0);
        // SMMLA: A rows and B columns are consecutive 8-element vectors.
        // Diagonal lanes are dot(w[0..8],q[0..8]) and dot(w[8..16],q[8..16]).
        std::arch::asm!("smmla {acc:v}.4s, {a:v}.16b, {b:v}.16b",
            acc = inout(vreg) acc, a = in(vreg) a, b = in(vreg) b,
            options(pure, nomem, nostack));
        vgetq_lane_s32::<0>(acc) + vgetq_lane_s32::<3>(acc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runtime_dispatch_preserves_tail_and_wide_codes() {
        for n in [8usize, 16, 24, 32, 40, 64, 128, 256] {
            let w: Vec<_> = (0..n).map(|i| ((i * 37) % 256) as i16 - 128).collect();
            let q: Vec<_> = (0..n).map(|i| ((i * 13) % 255) as i16 as i8).collect();
            assert_eq!(signed_codes_dot(&w, &q), super::super::signed_codes_dot(&w, &q));
            let w: Vec<_> = w.into_iter().map(|v| v * 17).collect();
            assert_eq!(signed_codes_dot(&w, &q), super::super::signed_codes_dot(&w, &q));
        }
    }

    #[test]
    fn feature_kernels_match_scalar_extremes_and_random_groups() {
        if !std::arch::is_aarch64_feature_detected!("neon") { return; }
        let mut kernels: Vec<Dot16> = vec![neon];
        if std::arch::is_aarch64_feature_detected!("dotprod") { kernels.push(dotprod); }
        if std::arch::is_aarch64_feature_detected!("i8mm") { kernels.push(i8mm); }
        let mut r = 1234567u64;
        for i in 0..1024 {
            let mut next = || { r ^= r << 13; r ^= r >> 7; r ^= r << 17; r };
            let w: [i16; 16] = std::array::from_fn(|_| match i % 4 {
                0 => -128, 1 => next() as i8 as i16, 2 => next() as i16, _ => 127,
            });
            let q: [i8; 16] = std::array::from_fn(|_| next() as i8);
            let expected = super::super::signed_codes_dot(&w, &q);
            for &kernel in &kernels {
                assert_eq!(unsafe { kernel(&w, &q) }, expected);
            }
        }
    }
}
