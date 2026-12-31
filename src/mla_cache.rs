//! Shared latent KV storage. Each token owns one compressed row [latent, RoPE]
//! rather than one reconstructed K/V pair for every query head.
use anyhow::{Context, ensure};
use half::f16;
use rayon::prelude::*;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MlaPrecision { F32, F16, Q8, Wht4, Wht3 }

enum Rows {
    F32(Vec<f32>),
    F16(Vec<u16>),
    Q8 { values: Vec<i8>, scales: Vec<f32> },
    Wht { codes: Vec<u8>, scales: Vec<f32>, rope: Vec<u16>, bits: usize },
    Tiered(crate::horizon_kv::Pages),
}

const Q8_BLOCK: usize = 32;

pub struct MlaCache {
    ctx: usize,
    rank: usize,
    width: usize,
    len: usize,
    rows: Rows,
    identity: std::sync::Arc<()>,
    revision: u64,
}

fn reserve<T>(cap: usize) -> anyhow::Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(cap).context("MLA cache allocation failed")?;
    Ok(v)
}

impl MlaCache {
    /// Payload capacity in bytes (excludes small Vec headers and temporary attention scratch).
    pub fn bytes_for(ctx: usize, rank: usize, rope: usize, precision: MlaPrecision) -> Option<usize> {
        if ctx == 0 || rank == 0 || rope == 0 { return None; }
        let w = rank.checked_add(rope)?;
        let row = match precision {
            MlaPrecision::F32 => w.checked_mul(4)?,
            MlaPrecision::F16 => w.checked_mul(2)?,
            MlaPrecision::Q8 => w.checked_add(w.div_ceil(Q8_BLOCK).checked_mul(4)?)?,
            MlaPrecision::Wht4 | MlaPrecision::Wht3 => {
                if rank % 128 != 0 { return None; }
                let bytes = if precision == MlaPrecision::Wht4 { 64 } else { 48 };
                (rank / 128).checked_mul(bytes + 4)?.checked_add(rope.checked_mul(2)?)?
            },
        };
        row.checked_mul(ctx)
    }

    pub fn new(ctx: usize, rank: usize, rope: usize, precision: MlaPrecision) -> anyhow::Result<Self> {
        Self::bytes_for(ctx, rank, rope, precision).context("invalid MLA cache geometry")?;
        let width = rank + rope;
        let rows = match precision {
            MlaPrecision::F32 => Rows::F32(reserve(ctx * width)?),
            MlaPrecision::F16 => Rows::F16(reserve(ctx * width)?),
            MlaPrecision::Q8 => Rows::Q8 {
                values: reserve(ctx * width)?,
                scales: reserve(ctx * width.div_ceil(Q8_BLOCK))?,
            },
            MlaPrecision::Wht4 | MlaPrecision::Wht3 => {
                let bits = if precision == MlaPrecision::Wht4 { 4 } else { 3 };
                Rows::Wht { codes: reserve(ctx * (rank / 128) * bits * 16)?,
                    scales: reserve(ctx * (rank / 128))?, rope: reserve(ctx * rope)?, bits }
            },
        };
        Ok(Self { ctx, rank, width, len: 0, rows, identity: std::sync::Arc::new(()), revision: 0 })
    }

    pub fn new_tiered(ctx: usize, rank: usize, rope: usize, config: &crate::horizon_kv::Config) -> anyhow::Result<Self> {
        Self::bytes_for(ctx,rank,rope,MlaPrecision::F16).context("invalid HKV geometry")?;
        let width = rank + rope;
        Ok(Self { ctx, rank, width, len:0, rows:Rows::Tiered(crate::horizon_kv::Pages::new(width,ctx,config)?),
            identity:std::sync::Arc::new(()), revision:0 })
    }

    pub fn len(&self) -> usize { self.len }
    pub fn is_empty(&self) -> bool { self.len == 0 }
    pub fn reset(&mut self) { let _ = self.truncate(0); }

    pub fn truncate(&mut self, len: usize) -> anyhow::Result<()> {
        ensure!(len <= self.len, "cannot extend MLA cache by truncation");
        match &mut self.rows {
            Rows::F32(v) => v.truncate(len * self.width),
            Rows::F16(v) => v.truncate(len * self.width),
            Rows::Tiered(pages) => pages.truncate(len)?,
            Rows::Wht { codes, scales, rope, bits } => {
                codes.truncate(len * (self.rank / 128) * *bits * 16);
                scales.truncate(len * (self.rank / 128));
                rope.truncate(len * (self.width-self.rank));
            },
            Rows::Q8 { values, scales } => {
                values.truncate(len * self.width);
                scales.truncate(len * self.width.div_ceil(Q8_BLOCK));
            }
        }
        if len != self.len { self.revision = self.revision.wrapping_add(1); }
        self.len = len;
        Ok(())
    }

    pub fn append(&mut self, latent: &[f32], rope: &[f32]) -> anyhow::Result<()> {
        ensure!(latent.len() == self.rank && rope.len() == self.width-self.rank, "MLA row shape mismatch");
        ensure!(self.len < self.ctx, "MLA cache context exhausted");
        ensure!(latent.iter().chain(rope).all(|x| x.is_finite()), "nonfinite MLA row");
        match &mut self.rows {
            Rows::F32(v) => { v.extend_from_slice(latent); v.extend_from_slice(rope); }
            Rows::F16(v) => {
                ensure!(latent.iter().chain(rope).all(|x| x.abs() <= 65504.), "MLA F16 cache overflow");
                v.extend(latent.iter().chain(rope).map(|&x| f16::from_f32(x).to_bits()));
            }
            Rows::Tiered(pages) => {
                ensure!(latent.iter().chain(rope).all(|x| x.abs() <= 65504.), "MLA F16 cache overflow");
                pages.push(latent.iter().chain(rope).map(|x| f16::from_f32(*x).to_bits()))?;
            },
            Rows::Wht { codes, scales, rope: stored_rope, bits } => {
                use crate::kv_turbo as tq;
                ensure!(latent.iter().chain(rope).all(|x| x.abs() <= 65504.), "MLA WHT cache overflow");
                for block in latent.chunks_exact(128) {
                    tq::pack_cpu_block(block,*bits,codes,scales);
                }
                stored_rope.extend(rope.iter().map(|x|f16::from_f32(*x).to_bits()));
            },
            Rows::Q8 { values, scales } => {
                let mut it = latent.iter().chain(rope).copied();
                let mut block = [0f32; Q8_BLOCK];
                loop {
                    let mut n = 0;
                    for x in &mut block {
                        let Some(y) = it.next() else { break };
                        *x = y; n += 1;
                    }
                    if n == 0 { break; }
                    let max = block[..n].iter().fold(0f32, |a,b| a.max(b.abs()));
                    // Avoid a zero scale for subnormal nonzero values.
                    let s = (max / 127.).max(f32::MIN_POSITIVE);
                    scales.push(s);
                    values.extend(block[..n].iter().map(|x| (x/s).round().clamp(-127.,127.) as i8));
                }
            }
        }
        self.len += 1;
        Ok(())
    }

    fn row<'a>(&'a self, i: usize, scratch: &'a mut [f32]) -> &'a [f32] {
        let start = i * self.width;
        match &self.rows {
            Rows::F32(v) => &v[start .. start+self.width],
            Rows::F16(v) => {
                for (o,&x) in scratch.iter_mut().zip(&v[start .. start+self.width]) { *o = f16::from_bits(x).to_f32(); }
                scratch
            }
            Rows::Tiered(_) => unreachable!("tiered pages use block attention"),
            Rows::Wht { codes, scales, rope, bits } => {
                use crate::kv_turbo as tq;
                let n = self.rank/128; let rb = *bits*16;
                for (j,dst) in scratch[..self.rank].chunks_exact_mut(128).enumerate() {
                    let b=i*n+j; let c=&codes[b*rb..(b+1)*rb]; let s=scales[b];
                    dst.copy_from_slice(&tq::unpack_cpu_block(c,s,*bits));
                }
                let d=self.width-self.rank;
                for (o,&r) in scratch[self.rank..].iter_mut().zip(&rope[i*d..(i+1)*d]) { *o=f16::from_bits(r).to_f32(); }
                scratch
            },
            Rows::Q8 { values, scales } => {
                let n = self.width.div_ceil(Q8_BLOCK);
                for ((dst,src),&s) in scratch.chunks_mut(Q8_BLOCK).zip(values[start .. start+self.width].chunks(Q8_BLOCK)).zip(&scales[i*n..(i+1)*n]) {
                    for (d,&v) in dst.iter_mut().zip(src) { *d = v as f32 * s; }
                }
                scratch
            }
        }
    }

    /// q is head-major, queries have already absorbed each head's K up-projection
    /// and have their rotary component appended. Scale is the *original* key
    /// head scale, not 1/sqrt(latent width). Return the head-major weighted latent.
    pub fn attend(&self, q: &[f32], heads: usize, scale: f32) -> anyhow::Result<Vec<f32>> {
        self.validate_attention(q, heads, scale)?;
        if let Rows::Tiered(pages) = &self.rows {
            if let Some(out)=pages.residual(q,self.rank,scale)? { return Ok(out); }
            return self.attend_tiered(pages,q,heads,scale);
        }
        let rotated = if matches!(self.rows, Rows::Wht {..}) {
            let mut rotated=q.to_vec();
            for h in rotated.chunks_exact_mut(self.width) { crate::kv_turbo::rotate_cpu(&mut h[..self.rank],false); }
            Some(rotated)
        } else { None };
        let q=rotated.as_deref().unwrap_or(q);
        let fast = avx2_available();
        let mut out = vec![0f32; heads*self.rank];
        // Dequantize each compressed row once per four query heads, rather
        // than once per head; keep independent groups for CPU parallelism.
        let group = if matches!(self.rows,Rows::F32(_)) {1} else {4};
        let run = |(dst, q): (&mut [f32], &[f32])| self.head_group(q, dst, scale, fast);
        if self.len >= 128 && heads > group {
            out.par_chunks_mut(self.rank*group).zip(q.par_chunks(self.width*group)).try_for_each(run)?;
        } else {
            out.chunks_mut(self.rank*group).zip(q.chunks(self.width*group)).try_for_each(run)?;
        }
        if rotated.is_some() { for h in out.chunks_exact_mut(self.rank) { crate::kv_turbo::rotate_cpu(h,true); } }
        Ok(out)
    }

    fn attend_tiered(&self, pages: &crate::horizon_kv::Pages, q:&[f32], heads:usize, scale:f32) -> anyhow::Result<Vec<f32>> {
        use crate::horizon_kv::PAGE_TOKENS as TILE;
        let fast=avx2_available();
        let mut out=vec![0f32;heads*self.rank];
        let mut scratch=vec![0f32;self.width];
        let mut max=vec![f32::NEG_INFINITY;heads];
        let mut sum=vec![0f32;heads];
        let mut scores=vec![[0f32;TILE];heads];
        pages.for_pages(|page| {
            let n=page.len()/self.width;
            for (i,row) in page.chunks_exact(self.width).enumerate() {
                for (d,&v) in scratch.iter_mut().zip(row) { *d=f16::from_bits(v).to_f32(); }
                for (h,q) in q.chunks_exact(self.width).enumerate() {
                    let s=dot(q,&scratch,fast)*scale;
                    ensure!(s.is_finite(),"nonfinite HKV attention score"); scores[h][i]=s;
                }
            }
            for (h,dst) in out.chunks_exact_mut(self.rank).enumerate() {
                let next=scores[h][..n].iter().fold(max[h],|m,&s|m.max(s));
                let old=(max[h]-next).exp(); for d in dst {*d*=old;} sum[h]*=old; max[h]=next;
            }
            for (i,row) in page.chunks_exact(self.width).enumerate() {
                for (d,&v) in scratch[..self.rank].iter_mut().zip(row) {*d=f16::from_bits(v).to_f32();}
                for (h,dst) in out.chunks_exact_mut(self.rank).enumerate() {
                    let p=(scores[h][i]-max[h]).exp(); sum[h]+=p; add(dst,&scratch[..self.rank],p,fast);
                }
            }
            Ok(())
        })?;
        for (h,dst) in out.chunks_exact_mut(self.rank).enumerate() {
            ensure!(sum[h]>0. && sum[h].is_finite(),"invalid HKV softmax normalization");
            for x in dst { *x/=sum[h]; ensure!(x.is_finite(),"invalid HKV attention output"); }
        }
        Ok(out)
    }

    fn validate_attention(&self, q: &[f32], heads: usize, scale: f32) -> anyhow::Result<()> {
        ensure!(self.len > 0 && heads > 0 && heads.checked_mul(self.width) == Some(q.len()), "invalid MLA attention query shape");
        ensure!(scale.is_finite() && scale > 0. && q.iter().all(|x| x.is_finite()), "invalid MLA attention scale/query");
        Ok(())
    }

    fn head_group(&self, q: &[f32], dst: &mut [f32], scale: f32, fast: bool) -> anyhow::Result<()> {
        // Blockwise online softmax, bounded scratch independent of context.
        const TILE: usize = 32;
        let heads = q.len()/self.width;
        let mut scratch = vec![0f32; self.width];
        let mut max = [f32::NEG_INFINITY;4];
        let mut sum = [0f32;4];
        let mut scores = [[0f32;TILE];4];
        for start in (0..self.len).step_by(TILE) {
            let n = TILE.min(self.len-start);
            for i in 0..n {
                let row = self.row(start+i,&mut scratch);
                for (h,q) in q.chunks_exact(self.width).enumerate() {
                    let s = dot(q,row,fast)*scale;
                    ensure!(s.is_finite(),"nonfinite MLA attention score");
                    scores[h][i]=s;
                }
            }
            for (h,dst) in dst.chunks_mut(self.rank).enumerate() {
                let next = scores[h][..n].iter().fold(max[h], |m,&s| m.max(s));
                let old = (max[h]-next).exp();
                for d in dst { *d *= old; }
                sum[h] *= old;
                max[h] = next;
            }
            for i in 0..n {
                let row = &self.row(start+i,&mut scratch)[..self.rank];
                for (h,dst) in dst.chunks_mut(self.rank).enumerate() {
                    let p = (scores[h][i]-max[h]).exp();
                    sum[h] += p;
                    add(dst,row,p,fast);
                }
            }
        }
        for (h,dst) in dst.chunks_mut(self.rank).enumerate() {
            ensure!(h < heads && sum[h] > 0. && sum[h].is_finite(), "invalid MLA softmax normalization");
            for x in dst { *x /= sum[h]; ensure!(x.is_finite(), "invalid MLA output"); }
        }
        Ok(())
    }

}

/// Experimental CUDA F16 mirror. Reuses the existing absorbed MLA SIMT
/// kernel (also used by GigaChat). Host storage remains authoritative for
/// reset/truncate; only the new suffix is uploaded between calls.
pub struct MlaGpuCache {
    rows: crate::backend::Buf,
    query: crate::backend::Buf,
    output: crate::backend::Buf,
    count: crate::backend::Buf,
    ctx: usize,
    width: usize,
    rank: usize,
    heads: usize,
    identity: Option<std::sync::Arc<()>>,
    revision: u64,
    uploaded: usize,
}

impl MlaGpuCache {
    /// The existing CUDA kernel uses four heads per block and no tensor-core
    /// path for the 16-head Youtu geometry. None means insufficient budget;
    /// driver/kernel errors are propagated instead of hiding an invalid GPU.
    pub fn new(be: &dyn crate::backend::Backend, ctx: usize, rank: usize, rope: usize, heads: usize,
               margin: usize) -> anyhow::Result<Option<Self>> {
        ensure!(be.name() == "cuda", "latent GPU cache requires CUDA");
        ensure!((rank,rope,heads)==(512,64,16) && ctx <= i32::MAX as usize, "unqualified CUDA MLA geometry");
        let w = rank+rope;
        let rows_bytes = MlaCache::bytes_for(ctx,rank,rope,MlaPrecision::F16).context("invalid CUDA MLA cache geometry")?;
        let q_bytes = heads*w*4;
        let o_bytes = heads*rank*4;
        // One shared grow-only split workspace in the backend; bound it by
        // ceil(ctx/128) splits (the kernel's own maximum) plus driver reserve.
        let partial = ctx.div_ceil(128).checked_mul(heads*(rank+2)*4).context("CUDA MLA scratch overflow")?;
        let reserve = margin.max(512<<20).checked_add(128<<20).and_then(|n|n.checked_add(partial)).context("CUDA MLA margin overflow")?;
        let required = rows_bytes.checked_add(q_bytes+o_bytes+4).context("CUDA MLA allocation overflow")?;
        if required > be.mem_info()?.0.saturating_sub(reserve) { return Ok(None); }
        let cache = Self { rows:be.alloc(rows_bytes)?, query:be.alloc(q_bytes)?, output:be.alloc(o_bytes)?,
            count:be.alloc(4)?, ctx,width:w,rank,heads, identity:None,revision:0,uploaded:0 };
        be.sync()?;
        ensure!(be.mem_info()?.0 >= reserve, "CUDA MLA allocation fell below reserved margin");
        Ok(Some(cache))
    }

    pub fn bytes(&self) -> usize { self.rows.len()+self.query.len()+self.output.len()+self.count.len() }

    pub fn attend(&mut self, be: &dyn crate::backend::Backend, cache:&MlaCache, q:&[f32], heads:usize,
                  scale:f32) -> anyhow::Result<Vec<f32>> {
        cache.validate_attention(q,heads,scale)?;
        ensure!(cache.ctx == self.ctx && cache.rank == self.rank && cache.width == self.width && heads == self.heads,
            "CUDA MLA cache geometry mismatch");
        let Rows::F16(rows) = &cache.rows else { anyhow::bail!("CUDA MLA requires F16 host cache"); };
        if self.identity.as_ref().is_none_or(|id|!std::sync::Arc::ptr_eq(id,&cache.identity)) || self.revision != cache.revision {
            self.uploaded=0;
        }
        // Do not advance the receipt until every driver operation succeeds.
        let start=self.uploaded*self.width;
        let mut scaled=q.to_vec();
        for x in &mut scaled { *x *= scale; ensure!(x.is_finite(), "CUDA MLA scaled query overflow"); }
        if start < rows.len() { be.put(&rows[start..], &self.rows, start)?; }
        be.put(&scaled,&self.query,0)?;
        be.put(&[cache.len as i32], &self.count,0)?;
        be.mla_attn(self.query.addr(),self.rows.addr(),0,self.count.addr(),self.output.addr(),1,heads,self.width,self.rank,0,cache.len,0,0,1.)?;
        be.sync()?;
        let y=be.get::<f32>(&self.output,0,heads*self.rank)?;
        ensure!(y.iter().all(|v|v.is_finite()), "CUDA MLA returned nonfinite output");
        self.uploaded=cache.len; self.revision=cache.revision; self.identity=Some(cache.identity.clone());
        Ok(y)
    }
}

fn avx2_available() -> bool {
    #[cfg(target_arch="x86_64")]
    { std::is_x86_feature_detected!("avx2") }
    #[cfg(not(target_arch="x86_64"))]
    { false }
}

#[inline(always)]
fn dot(a: &[f32], b: &[f32], fast: bool) -> f32 {
    #[cfg(target_arch="x86_64")]
    if fast { return unsafe { avx_dot(a,b) }; }
    let _ = fast;
    scalar_dot(a,b)
}

fn scalar_dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a,b)| a*b).sum()
}

// Target-feature dispatch enables LLVM vectorization even for a portable build.
// Independent accumulators avoid a serial reduction dependency on the hot path.
#[cfg(target_arch="x86_64")]
#[target_feature(enable="avx2")]
fn avx_dot(a: &[f32], b: &[f32]) -> f32 {
    let mut s = [0f32; 8];
    for (x,y) in a.chunks_exact(8).zip(b.chunks_exact(8)) {
        for i in 0..8 { s[i] += x[i]*y[i]; }
    }
    let n = a.len()/8*8;
    s.iter().sum::<f32>() + scalar_dot(&a[n..],&b[n..])
}

#[inline(always)]
fn add(dst: &mut [f32], src: &[f32], scale: f32, fast: bool) {
    #[cfg(target_arch="x86_64")]
    if fast { unsafe { avx_add(dst,src,scale) }; return; }
    let _ = fast;
    for (d,&s) in dst.iter_mut().zip(src) { *d += scale*s; }
}

#[cfg(target_arch="x86_64")]
#[target_feature(enable="avx2")]
fn avx_add(dst: &mut [f32], src: &[f32], scale: f32) {
    for (d,&s) in dst.iter_mut().zip(src) { *d += scale*s; }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn absorbed_equals_independently_expanded() {
        let mut c = MlaCache::new(3,2,1,MlaPrecision::F32).unwrap();
        let rows = [[1.,2.,0.5],[-2.,1.,0.2],[0.3,1.2,-0.7]];
        for r in rows { c.append(&r[..2],&r[2..]).unwrap(); }
        let wk = [[1.,-2.],[0.3,1.1]];
        let wv = [2.,0.5];
        let q = [0.8,-0.2];
        let qr = 0.6;
        let scale = 0.5;
        let abs = [wk[0][0]*q[0]+wk[1][0]*q[1],wk[0][1]*q[0]+wk[1][1]*q[1],qr];
        let got = c.attend(&abs,1,scale).unwrap();
        let mut num = 0.;
        let mut den = 0.;
        for [a,b,r] in rows {
            let k = [wk[0][0]*a+wk[0][1]*b,wk[1][0]*a+wk[1][1]*b];
            let v = wv[0]*a+wv[1]*b;
            let p = ((k[0]*q[0]+k[1]*q[1]+qr*r)*scale).exp();
            num += p*v; den += p;
        }
        assert!((wv[0]*got[0]+wv[1]*got[1]-num/den).abs()<1e-6);
    }
    #[test]
    fn quantized_and_context_lifecycle() {
        let mut caches = [MlaPrecision::F32,MlaPrecision::F16,MlaPrecision::Q8].map(|p| MlaCache::new(65,35,13,p).unwrap());
        for i in 0..65 {
            let row: Vec<_> = (0..48).map(|j| ((i*17+j*13) as f32).sin()).collect();
            for c in &mut caches { c.append(&row[..35],&row[35..]).unwrap(); }
        }
        let q = vec![0.125;96];
        let base = caches[0].attend(&q,2,0.25).unwrap();
        for (i,c) in caches[1..].iter().enumerate() {
            let actual = c.attend(&q,2,0.25).unwrap();
            let err = actual.iter().zip(&base).map(|(x,y)| (x-y).abs()).fold(0f32,f32::max);
            assert!(err < if i==0 {0.001} else {0.01}, "attention error {err}");
        }
        for c in &mut caches {
            assert!(c.append(&[0.;35],&[0.;13]).is_err());
            assert!(c.truncate(66).is_err());
            c.truncate(1).unwrap();
            assert_eq!(c.len(),1);
            c.reset(); assert!(c.is_empty());
            assert!(c.attend(&q,2,1.).is_err());
            assert!(c.append(&[f32::NAN;35],&[0.;13]).is_err());
            c.append(&[1.;35],&[0.;13]).unwrap();
            assert!(c.attend(&q,2,1.).unwrap().iter().all(|x| (*x-1.).abs()<1e-6));
        }
    }
    #[test]
    fn capacity_and_avx_reference() {
        assert_eq!(MlaCache::bytes_for(32768,512,64,MlaPrecision::F16),Some(36*1024*1024));
        assert_eq!(MlaCache::bytes_for(32768,512,64,MlaPrecision::Q8),Some(648*32768));
        assert_eq!(MlaCache::bytes_for(usize::MAX,512,64,MlaPrecision::F32),None);
        let a:Vec<_> = (0..577).map(|x|(x as f32).sin()).collect();
        let b:Vec<_> = (0..577).map(|x|(x as f32*0.73).cos()).collect();
        assert!((dot(&a,&b,avx2_available())-scalar_dot(&a,&b)).abs()<1e-4);
    }
    #[test]
    fn parallel_heads_and_stable_softmax() {
        let mut c=MlaCache::new(257,2,1,MlaPrecision::F32).unwrap();
        for i in 0..257 { c.append(&[i as f32,-(i as f32)],&[0.1]).unwrap(); }
        let out=c.attend(&[100.,0.,0.,-100.,0.,0.],2,1.).unwrap();
        // The first head selects the newest token, the second the oldest.
        assert!((out[0]-256.).abs()<1e-6 && (out[1]+256.).abs()<1e-6);
        assert!(out[2].abs()<1e-6 && out[3].abs()<1e-6);
        assert!(c.attend(&[1.;4],2,1.).is_err());
        assert!(c.attend(&[1.;6],2,0.).is_err());
    }
    #[test]
    #[ignore = "requires CUDA device supporting MLA SIMT geometry"]
    fn cuda_f16_suffix_and_rewind_match_cpu() {
        let be = crate::backend::open(Some("cuda"),0).unwrap();
        let mut c = MlaCache::new(512,512,64,MlaPrecision::F16).unwrap();
        let mut gpu = MlaGpuCache::new(&*be,512,512,64,16,512<<20).unwrap().expect("budget for test GPU cache");
        let q:Vec<_>=(0..16*576).map(|i|(i as f32*0.031).sin()).collect();
        let append = |i:usize,c:&mut MlaCache| {
            let row:Vec<_>=(0..576).map(|j|((i*37+j) as f32*0.17).cos()).collect();
            c.append(&row[..512],&row[512..]).unwrap();
        };
        let check = |c:&MlaCache,gpu:&mut MlaGpuCache| {
            let scale = 1./192f32.sqrt();
            let a=c.attend(&q,16,scale).unwrap();
            let b=gpu.attend(&*be,c,&q,16,scale).unwrap();
            let err=a.iter().zip(b).map(|(a,b)|(a-b).abs()).fold(0f32,f32::max);
            assert!(err<1e-3,"CUDA MLA error {err}");
        };
        for i in 0..129 { append(i,&mut c); }
        check(&c,&mut gpu);
        for i in 129..257 { append(i,&mut c); }
        check(&c,&mut gpu);
        c.truncate(127).unwrap(); append(777,&mut c); check(&c,&mut gpu);
        c.reset(); append(999,&mut c); check(&c,&mut gpu);
    }

}

#[cfg(test)]
mod hkv_tests {
    use super::*;
    #[test]
    fn tiered_exact_matches_contiguous_across_cold_prefetch_and_rewrite() {
        let config=crate::horizon_kv::Config {directory:std::env::temp_dir(),hot_tokens:32,disk_bytes:16<<20,prefetch:true,epsilon:None};
        let mut a=MlaCache::new(400,32,16,MlaPrecision::F16).unwrap();
        let mut b=MlaCache::new_tiered(400,32,16,&config).unwrap();
        let row=|i:usize| (0..48).map(|j|((i*17+j*13) as f32*0.03).sin()).collect::<Vec<_>>();
        let q=(0..48*8).map(|j|(j as f32*0.13).cos()).collect::<Vec<_>>();
        for i in 0..320 {
            let r=row(i); a.append(&r[..32],&r[32..]).unwrap(); b.append(&r[..32],&r[32..]).unwrap();
        }
        assert_eq!(a.attend(&q,8,0.2).unwrap(),b.attend(&q,8,0.2).unwrap());
        a.truncate(17).unwrap(); b.truncate(17).unwrap();
        for i in 500..610 {
            let r=row(i); a.append(&r[..32],&r[32..]).unwrap(); b.append(&r[..32],&r[32..]).unwrap();
        }
        assert_eq!(a.attend(&q,8,0.2).unwrap(),b.attend(&q,8,0.2).unwrap());
    }

    #[test]
    fn wht_mla_rotates_only_latent_and_reduces_payload() {
        assert_eq!(MlaCache::bytes_for(1,512,64,MlaPrecision::Wht4),Some(400));
        assert_eq!(MlaCache::bytes_for(1,512,64,MlaPrecision::Wht3),Some(336));
        let mut a=MlaCache::new(96,128,64,MlaPrecision::F16).unwrap();
        let mut b=MlaCache::new(96,128,64,MlaPrecision::Wht4).unwrap();
        let mut c=MlaCache::new(96,128,64,MlaPrecision::Wht3).unwrap();
        for i in 0..96 { let r=(0..192).map(|j|((i*17+j*13) as f32*0.03).sin()).collect::<Vec<_>>();
            for cache in [&mut a,&mut b,&mut c] { cache.append(&r[..128],&r[128..]).unwrap(); }
        }
        let q=(0..192*4).map(|j|(j as f32*0.13).cos()).collect::<Vec<_>>();
        let exact=a.attend(&q,4,0.08).unwrap();
        for cache in [&b,&c] {
            let got=cache.attend(&q,4,0.08).unwrap();
            let rmse=(got.iter().zip(&exact).map(|(x,y)|(x-y).powi(2)).sum::<f32>()/exact.len() as f32).sqrt();
            assert!(rmse<0.12,"WHT synthetic RMSE {rmse}");
        }
        assert!(MlaCache::new(1,127,64,MlaPrecision::Wht4).is_err());
    }
}
