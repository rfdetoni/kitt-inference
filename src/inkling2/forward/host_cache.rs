//! Native CPU cache rows: the existing F16 path or opt-in Q8 blocks.
//! Q8 is not the vendor's Fermion-KV layout and does not claim equivalent logits.
use half::{f16, slice::HalfFloatSliceExt};

const BLOCK: usize = 32;

#[derive(Clone)]
pub(super) struct Q8Block {
    scale: f32,
    values: [i8; BLOCK],
}

impl Q8Block {
    fn pack(x: &[f32]) -> Self {
        let peak = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let scale = peak / 127.0;
        let mut values = [0; BLOCK];
        if scale.is_finite() && scale > 0.0 {
            for (q, &v) in values.iter_mut().zip(x) {
                *q = (v / scale).round().clamp(-127.0, 127.0) as i8;
            }
        }
        Self { scale, values }
    }
    fn dot(&self, x: &[f32]) -> f32 {
        self.scale * self.values.iter().zip(x).map(|(&q, &v)| q as f32 * v).sum::<f32>()
    }
    fn axpy(&self, out: &mut [f32], weight: f32) {
        let d = self.scale * weight;
        for (o, &q) in out.iter_mut().zip(&self.values) { *o += d * q as f32; }
    }
}

#[derive(Clone)]
pub(super) enum Rows {
    F16(Vec<f16>),
    Q8(Vec<Q8Block>),
}
impl Rows {
    pub(super) fn new(q8: bool) -> Self {
        if q8 { Self::Q8(vec![]) } else { Self::F16(vec![]) }
    }
    pub(super) fn len(&self) -> usize {
        match self { Self::F16(v) => v.len(), Self::Q8(v) => v.len() * BLOCK }
    }
    pub(super) fn drop_prefix(&mut self, elements: usize) {
        match self {
            Self::F16(v) => { v.drain(..elements); }
            Self::Q8(v) => { assert_eq!(elements % BLOCK, 0); v.drain(..elements / BLOCK); }
        }
    }
    pub(super) fn append(&mut self, head: &[f32]) {
        match self {
            Self::F16(v) => { let at = v.len(); v.resize(at + head.len(), f16::ZERO); v[at..].convert_from_f32_slice(head); }
            Self::Q8(v) => {
                assert_eq!(head.len() % BLOCK, 0);
                v.extend(head.chunks_exact(BLOCK).map(Q8Block::pack));
            }
        }
    }
    pub(super) fn f16_rows(&self) -> &[f16] {
        match self { Self::F16(v) => v, Self::Q8(_) => unreachable!("CPU-only Q8 cache has no device mirror") }
    }
    pub(super) fn extend_f16(&mut self, v: &[f16]) {
        match self { Self::F16(rows) => rows.extend_from_slice(v), Self::Q8(_) => unreachable!("CPU-only Q8 cache has no device mirror") }
    }
    pub(super) fn scores(&self, out: &mut [f32], scale: f32, query: &[f32], hd: usize, first: usize, end: usize) {
        let n = end - first;
        match self {
            Self::F16(v) => super::dots_h(out, scale, &v[first * hd..end * hd], query, n),
            Self::Q8(v) => {
                let blocks = hd / BLOCK;
                for (a, row) in v[first * blocks..end * blocks].chunks_exact(blocks).enumerate() {
                    for (j, q) in query.chunks_exact(hd).enumerate() {
                        let d: f32 = row.iter().zip(q.chunks_exact(BLOCK)).map(|(w, x)| w.dot(x)).sum();
                        out[j * n + a] += scale * d;
                    }
                }
            }
        }
    }
    pub(super) fn mix(&self, out: &mut [f32], weights: &[f32], hd: usize, first: usize, end: usize) {
        let n = end - first;
        match self {
            Self::F16(v) => super::mix_h(out, weights, &v[first * hd..end * hd], n),
            Self::Q8(v) => {
                let blocks = hd / BLOCK;
                for (a, row) in v[first * blocks..end * blocks].chunks_exact(blocks).enumerate() {
                    for (j, o) in out.chunks_exact_mut(hd).enumerate() {
                        for (b, ob) in row.iter().zip(o.chunks_exact_mut(BLOCK)) { b.axpy(ob, weights[j * n + a]); }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn q8_payload_and_attention_reference() {
        assert_eq!(std::mem::size_of::<Q8Block>(), 36);
        let hd = 64;
        let source: Vec<f32> = (0..5*hd).map(|i| ((i*19 % 113) as f32 - 56.0) / 13.0).collect();
        let query: Vec<f32> = (0..2*hd).map(|i| ((i*5 % 11) as f32 - 5.0) / 13.0).collect();
        let mut c = Rows::new(true);
        let mut base = Rows::new(false);
        for row in source.chunks_exact(hd) { c.append(row); base.append(row); }
        let Rows::Q8(v) = &c else { panic!("expected Q8"); };
        assert_eq!(v.len() * std::mem::size_of::<Q8Block>(), 5 * hd / BLOCK * 36);
        assert_eq!(c.len(), 5*hd);
        let (mut sc, mut ref_sc) = (vec![0.0; 6], vec![0.0;6]);
        let scale = 1.0 / (hd as f32).sqrt();
        c.scores(&mut sc, scale, &query, hd, 2, 5);
        base.scores(&mut ref_sc, scale, &query, hd, 2, 5);
        for (x, y) in sc.iter().zip(&ref_sc) { assert!((x-y).abs() < 0.02, "{x} != {y}"); }
        let weights = [0.2,0.35,0.45,0.5,0.4,0.1];
        let (mut out, mut ref_out) = (vec![0.0; 2*hd], vec![0.0;2*hd]);
        c.mix(&mut out, &weights, hd, 2, 5);
        base.mix(&mut ref_out, &weights, hd, 2, 5);
        for (x, y) in out.iter().zip(ref_out) { assert!((x-y).abs() < 0.03, "{x} != {y}"); }
        let mut ckpt = c.clone();
        c.drop_prefix(2*hd);
        let mut after = vec![0.0;6];
        c.scores(&mut after, scale, &query, hd, 0, 3);
        assert_eq!(after, sc);
        ckpt.drop_prefix(2*hd);
        assert_eq!(ckpt.len(), c.len());
    }
}
