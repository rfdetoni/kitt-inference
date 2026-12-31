//! Dense Youtu-LLM-2B using absorbed MLA (one latent + one rotated key per token).
//! GGUF layout is the split DeepSeek2 layout; other DeepSeek architectures are
//! deliberately rejected. Reference: llama.cpp conversion/deepseek.py and
//! src/models/deepseek2.cpp.
use crate::{
    gguf::Gguf,
    mla_cache::{MlaCache, MlaGpuCache, MlaPrecision},
    ops,
    quant::GgmlType,
    weights::Tensor,
};
use anyhow::{Context, ensure};
use rayon::prelude::*;
use std::sync::{Arc, Mutex};

pub const ARCH: &str = "deepseek2";

pub fn is_youtu(g: &Gguf) -> bool {
    g.meta.get("general.architecture").and_then(|v| v.as_str()) == Some(ARCH)
        && g.meta.get("deepseek2.block_count").and_then(|v| v.as_u64()) == Some(32)
        && g.meta
            .get("deepseek2.embedding_length")
            .and_then(|v| v.as_u64())
            == Some(2048)
        && g.meta
            .get("deepseek2.leading_dense_block_count")
            .and_then(|v| v.as_u64())
            == Some(32)
}

#[derive(Debug, Clone)]
pub struct MlaConfig {
    pub n_ctx: usize,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_vocab: usize,
    pub n_head: usize,
    pub q_rank: usize,
    pub kv_rank: usize,
    pub rope: usize,
    pub nope: usize,
    pub v_dim: usize,
    pub n_ff: usize,
    pub eps: f32,
    pub rope_base: f32,
}
impl MlaConfig {
    pub fn from_gguf(g: &Gguf) -> anyhow::Result<Self> {
        ensure!(
            is_youtu(g),
            "unsupported MLA architecture; expected dense Youtu GGUF"
        );
        let u = |key: &str| -> anyhow::Result<usize> {
            usize::try_from(
                g.get(&format!("{ARCH}.{key}"))?
                    .as_u64()
                    .with_context(|| format!("invalid {ARCH}.{key}"))?,
            )
            .context("MLA dimension overflow")
        };
        let f = |key: &str| -> anyhow::Result<f32> {
            g.get(&format!("{ARCH}.{key}"))?
                .as_f32()
                .with_context(|| format!("invalid {ARCH}.{key}"))
        };
        let rope = u("rope.dimension_count")?;
        let nope = u("attention.key_length_mla")?
            .checked_sub(rope)
            .context("invalid MLA key dimensions")?;
        let c = Self {
            n_ctx: u("context_length")?,
            n_layer: u("block_count")?,
            n_embd: u("embedding_length")?,
            n_vocab: u("vocab_size")?,
            n_head: u("attention.head_count")?,
            q_rank: u("attention.q_lora_rank")?,
            kv_rank: u("attention.kv_lora_rank")?,
            rope,
            nope,
            v_dim: u("attention.value_length_mla")?,
            n_ff: u("feed_forward_length")?,
            eps: f("attention.layer_norm_rms_epsilon")?,
            rope_base: f("rope.freq_base")?,
        };
        ensure!(
            (1..=131072).contains(&c.n_ctx)
                && c.n_vocab == 128256
                && (
                    c.n_head, c.q_rank, c.kv_rank, c.rope, c.nope, c.v_dim, c.n_ff
                ) == (16, 1536, 512, 64, 128, 128, 6144)
                && c.eps == 1e-6
                && c.rope_base == 1_600_000.0
                && u("attention.head_count_kv")? == 1
                && u("attention.key_length")? == 576
                && u("attention.value_length")? == 512
                && u("expert_shared_count")? == 0
                && u("expert_feed_forward_length")? == c.n_ff,
            "unsupported Youtu MLA geometry"
        );
        for key in [
            "expert_count",
            "expert_used_count",
            "expert_group_count",
            "attention.sliding_window",
            "nextn_predict_layers",
        ] {
            ensure!(
                g.meta
                    .get(&format!("{ARCH}.{key}"))
                    .is_none_or(|v| v.as_u64() == Some(0)),
                "unsupported Youtu {key}"
            );
        }
        ensure!(
            g.meta
                .get("deepseek2.rope.scaling.type")
                .is_none_or(|v| v.as_str() == Some("none")),
            "unsupported Youtu RoPE scaling"
        );
        Ok(c)
    }
    pub fn ram_estimate(&self, ctx: usize, precision: MlaPrecision) -> Option<usize> {
        if ctx == 0 || ctx > self.n_ctx {
            return None;
        }
        let cache = MlaCache::bytes_for(ctx, self.kv_rank, self.rope, precision)?
            .checked_mul(self.n_layer)?;
        cache.checked_add(cache / 12)?.checked_add(64 << 20)
    }
}

fn tensor<'a>(g: &'a Gguf, name: &str, dims: &[usize]) -> anyhow::Result<Tensor<'a>> {
    let t = g
        .tensors
        .get(name)
        .with_context(|| format!("missing MLA tensor {name}"))?;
    ensure!(
        t.dims.len() >= dims.len()
            && t.dims.iter().zip(dims).all(|(&a, &b)| a == b as u64)
            && t.dims[dims.len()..].iter().all(|&a| a == 1),
        "invalid MLA tensor geometry {name}: {:?}",
        t.dims
    );
    let ty = GgmlType::from_u32(t.ty)?;
    ensure!(
        dims[0].is_multiple_of(ty.block_elems()),
        "unaligned MLA tensor {name}"
    );
    let rows = dims[1..].iter().product::<usize>();
    let len = ty
        .row_bytes(dims[0] as u64)
        .checked_mul(rows)
        .context("MLA tensor size overflow")?;
    if let Some(stem) = name.strip_suffix(".weight") {
        ensure!(
            !g.tensors.contains_key(&format!("{stem}.scale")),
            "unsupported MLA tensor scale {name}"
        );
    }
    Ok(Tensor {
        ty,
        cols: dims[0],
        rows,
        data: g.raw_bytes(t, len)?,
        scale: 1.,
    })
}
fn norm(g: &Gguf, name: &str, n: usize) -> anyhow::Result<Vec<f32>> {
    let t = tensor(g, name, &[n])?;
    ensure!(
        matches!(t.ty, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16),
        "invalid MLA norm {name}"
    );
    let v = t.to_f32();
    ensure!(v.iter().all(|x| x.is_finite()), "nonfinite MLA norm {name}");
    Ok(v)
}

// Legacy Q5_0/Q8_0 GGML projections use per-32 symmetric Q8_0
// activation blocks (F16 scale), not K-quant's 256-element Q8_K block.
// Preserve the high-precision scalar path for independent diagnosis.
struct Q8Block {
    scale: f32,
    values: [i8; 32],
}
fn quant32(x: &[f32]) -> Vec<Q8Block> {
    x.chunks_exact(32)
        .map(|b| {
            let amax = b.iter().fold(0f32, |a, &v| a.max(v.abs()));
            let d = amax / 127.;
            let inv = if d == 0. { 0. } else { 1. / d };
            Q8Block {
                scale: half::f16::from_f32(d).to_f32(),
                values: std::array::from_fn(|i| {
                    (b[i] * inv).round_ties_even().clamp(-127., 127.) as i8
                }),
            }
        })
        .collect()
}
#[derive(Clone, Copy)]
enum LegacyKind {
    Q5,
    Q8,
}
impl LegacyKind {
    fn from_type(ty: GgmlType) -> Option<Self> {
        match ty {
            GgmlType::Q5_0 => Some(Self::Q5),
            GgmlType::Q8_0 => Some(Self::Q8),
            _ => None,
        }
    }
    fn kernel(self) -> fn(Self, &[u8], &[Q8Block]) -> f32 {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        if std::env::var_os("STRATA_SCALAR").is_none() {
            return Self::row_dot_avx2;
        }
        Self::row_dot
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    fn row_dot_avx2(self, row: &[u8], xs: &[Q8Block]) -> f32 {
        use std::arch::x86_64::*;
        let block_bytes = match self {
            Self::Q5 => 22,
            Self::Q8 => 34,
        };
        // Every load stays within one complete packed weight/activation block;
        // AVX2 is guaranteed by the compile-time target feature.
        unsafe {
            let mut acc = _mm256_setzero_ps();
            let mask4 = _mm_set1_epi8(15);
            let ones = _mm256_set1_epi16(1);
            for (b, x) in row.chunks_exact(block_bytes).zip(xs) {
                let weights = match self {
                    Self::Q8 => _mm256_loadu_si256(b[2..34].as_ptr().cast()),
                    Self::Q5 => {
                        let w = _mm_loadu_si128(b[6..22].as_ptr().cast());
                        let n = _mm256_set_m128i(
                            _mm_and_si128(_mm_srli_epi16(w, 4), mask4),
                            _mm_and_si128(w, mask4),
                        );
                        let h = i32::from_le_bytes([b[2], b[3], b[4], b[5]]);
                        let broadcast = _mm256_shuffle_epi8(
                            _mm256_set1_epi32(h),
                            _mm256_set_epi64x(
                                0x0303030303030303,
                                0x0202020202020202,
                                0x0101010101010101,
                                0,
                            ),
                        );
                        let bit = _mm256_cmpeq_epi8(
                            _mm256_or_si256(broadcast, _mm256_set1_epi64x(0x7fbfdfeff7fbfdfe)),
                            _mm256_set1_epi8(-1),
                        );
                        _mm256_sub_epi8(
                            _mm256_or_si256(n, _mm256_and_si256(bit, _mm256_set1_epi8(16))),
                            _mm256_set1_epi8(16),
                        )
                    }
                };
                let q = _mm256_loadu_si256(x.values.as_ptr().cast());
                // Absolute weight is unsigned; activation is bounded to [-127,127],
                // so two products cannot overflow the intermediate i16 pair sum.
                let pair =
                    _mm256_maddubs_epi16(_mm256_abs_epi8(weights), _mm256_sign_epi8(q, weights));
                let dots = _mm256_cvtepi32_ps(_mm256_madd_epi16(pair, ones));
                let scale =
                    _mm256_set1_ps(half::f16::from_le_bytes([b[0], b[1]]).to_f32() * x.scale);
                #[cfg(target_feature = "fma")]
                {
                    acc = _mm256_fmadd_ps(dots, scale, acc);
                }
                #[cfg(not(target_feature = "fma"))]
                {
                    acc = _mm256_add_ps(acc, _mm256_mul_ps(dots, scale));
                }
            }
            let sum = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps::<1>(acc));
            let sum = _mm_hadd_ps(sum, sum);
            _mm_cvtss_f32(_mm_hadd_ps(sum, sum))
        }
    }
    fn row_dot(self, row: &[u8], xs: &[Q8Block]) -> f32 {
        let mut sum = 0.;
        let block_bytes = match self {
            Self::Q5 => 22,
            Self::Q8 => 34,
        };
        for (b, x) in row.chunks_exact(block_bytes).zip(xs) {
            let d = half::f16::from_le_bytes([b[0], b[1]]).to_f32();
            let dot: i32 = match self {
                Self::Q8 => b[2..34]
                    .iter()
                    .zip(x.values)
                    .map(|(&w, v)| (w as i8 as i32) * (v as i32))
                    .sum(),
                Self::Q5 => {
                    let h = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
                    (0..16)
                        .map(|i| {
                            let q = b[i + 6];
                            let lo = (q & 15) as i32 + 16 * ((h >> i) & 1) as i32 - 16;
                            let hi = (q >> 4) as i32 + 16 * ((h >> (i + 16)) & 1) as i32 - 16;
                            lo * x.values[i] as i32 + hi * x.values[i + 16] as i32
                        })
                        .sum()
                }
            };
            sum += d * x.scale * dot as f32;
        }
        sum
    }
}
fn legacy_projection(kind: LegacyKind, t: Tensor<'_>, x: &[f32], y: &mut [f32]) {
    let q = quant32(x);
    let dot = kind.kernel();
    let rb = t.row_bytes();
    y.par_chunks_mut(32).enumerate().for_each(|(ci, ys)| {
        for (k, v) in ys.iter_mut().enumerate() {
            let r = ci * 32 + k;
            *v = dot(kind, &t.data[r * rb..(r + 1) * rb], &q) * t.scale;
        }
    });
}

struct Layer<'a> {
    attn_norm: Vec<f32>,
    q_norm: Vec<f32>,
    kv_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    qa: Tensor<'a>,
    qb: Tensor<'a>,
    k_a: Tensor<'a>,
    kb: Tensor<'a>,
    vb: Tensor<'a>,
    o: Tensor<'a>,
    gate: Tensor<'a>,
    up: Tensor<'a>,
    down: Tensor<'a>,
}

pub struct MlaState {
    ctx: usize,
    len: usize,
    layers: Vec<MlaCache>,
    gpu_layers: Vec<Option<MlaGpuCache>>,
    identity: Arc<()>,
}
impl MlaState {
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn gpu_layers(&self) -> usize {
        self.gpu_layers.iter().filter(|g| g.is_some()).count()
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn reset(&mut self) {
        self.len = 0;
        for l in &mut self.layers {
            l.reset();
        }
    }
    pub fn truncate(&mut self, len: usize) -> anyhow::Result<()> {
        ensure!(len <= self.len, "cannot grow MLA state by truncation");
        for l in &mut self.layers {
            if let Err(e) = l.truncate(len) {
                self.reset();
                return Err(e);
            }
        }
        self.len = len;
        Ok(())
    }
}

pub struct MlaModel<'a> {
    pub cfg: MlaConfig,
    embed: Tensor<'a>,
    output: Tensor<'a>,
    output_norm: Vec<f32>,
    layers: Vec<Layer<'a>>,
    precision: MlaPrecision,
    hkv: Option<crate::horizon_kv::Config>,
    fast_cpu: bool,
    identity: Arc<()>,
    offload: Mutex<Option<crate::matrix_offload::Offload>>,
    offload_margin: std::sync::atomic::AtomicUsize,
    inv_freq: Vec<f64>,
}
impl<'a> MlaModel<'a> {
    pub fn load(g: &'a Gguf) -> anyhow::Result<Self> {
        let cfg = MlaConfig::from_gguf(g)?;
        let c = &cfg;
        let w = c.n_embd;
        let embed = tensor(g, "token_embd.weight", &[w, c.n_vocab])?;
        let output = if g.tensors.contains_key("output.weight") {
            tensor(g, "output.weight", &[w, c.n_vocab])?
        } else {
            embed
        };
        let output_norm = norm(g, "output_norm.weight", w)?;
        let mut layers = Vec::with_capacity(c.n_layer);
        for i in 0..c.n_layer {
            let t = |name, dims: &[usize]| tensor(g, &format!("blk.{i}.{name}"), dims);
            let n = |name, width| norm(g, &format!("blk.{i}.{name}"), width);
            layers.push(Layer {
                attn_norm: n("attn_norm.weight", w)?,
                q_norm: n("attn_q_a_norm.weight", c.q_rank)?,
                kv_norm: n("attn_kv_a_norm.weight", c.kv_rank)?,
                ffn_norm: n("ffn_norm.weight", w)?,
                qa: t("attn_q_a.weight", &[w, c.q_rank])?,
                qb: t("attn_q_b.weight", &[c.q_rank, c.n_head * (c.nope + c.rope)])?,
                k_a: t("attn_kv_a_mqa.weight", &[w, c.kv_rank + c.rope])?,
                kb: t("attn_k_b.weight", &[c.nope, c.kv_rank, c.n_head])?,
                vb: t("attn_v_b.weight", &[c.kv_rank, c.v_dim, c.n_head])?,
                o: t("attn_output.weight", &[c.n_head * c.v_dim, w])?,
                gate: t("ffn_gate.weight", &[w, c.n_ff])?,
                up: t("ffn_up.weight", &[w, c.n_ff])?,
                down: t("ffn_down.weight", &[c.n_ff, w])?,
            });
        }
        ensure!(
            g.tensors.len()
                == 2 + c.n_layer * 13 + usize::from(g.tensors.contains_key("output.weight")),
            "unsupported additional Youtu tensors: {}",
            g.tensors.len()
        );
        let inv_freq = (0..c.rope / 2)
            .map(|i| (c.rope_base as f64).powf(-2. * i as f64 / c.rope as f64))
            .collect();
        Ok(Self {
            cfg,
            embed,
            output,
            output_norm,
            layers,
            precision: MlaPrecision::F32,
            hkv: None,
            fast_cpu: false,
            identity: Arc::new(()),
            offload: Mutex::new(None),
            offload_margin: std::sync::atomic::AtomicUsize::new(0),
            inv_freq,
        })
    }
    pub fn set_cache_precision(&mut self, p: MlaPrecision) {
        self.precision = p;
    }
    pub fn set_hkv(&mut self, config: crate::horizon_kv::Config) -> anyhow::Result<()> {
        ensure!(self.precision == MlaPrecision::F16, "HKV exact archive requires F16");
        self.hkv = Some(config);
        Ok(())
    }
    pub fn has_private_archive(&self) -> bool { self.hkv.is_some() }
    pub fn cache_precision(&self) -> MlaPrecision {
        self.precision
    }
    pub fn enable_fast_cpu(&mut self) {
        self.fast_cpu = true;
    }
    pub fn new_state(&self, ctx: usize) -> anyhow::Result<MlaState> {
        self.cfg
            .ram_estimate(ctx, self.precision)
            .context("invalid Youtu context")?;
        let mut layers = Vec::with_capacity(self.cfg.n_layer);
        if let Some(config) = &self.hkv {
            ensure!(self.precision == MlaPrecision::F16, "HKV exact archive requires F16");
            config.estimate(ctx,self.cfg.kv_rank+self.cfg.rope,self.cfg.n_layer).context("HKV aggregate disk budget exceeded")?;
        }
        for _ in 0..self.cfg.n_layer {
            layers.push(if let Some(config) = &self.hkv {
                MlaCache::new_tiered(ctx,self.cfg.kv_rank,self.cfg.rope,config)?
            } else { MlaCache::new(ctx,self.cfg.kv_rank,self.cfg.rope,self.precision)? });
        }
        let guard = self
            .offload
            .lock()
            .map_err(|_| anyhow::anyhow!("Youtu offload lock poisoned"))?;
        let try_gpu = self.hkv.is_none() && matches!(self.precision, MlaPrecision::F16)
            && std::env::var("KITT_INFERENCE_EXPERIMENTAL_MLA_CUDA").as_deref() == Ok("1");
        let mut gpu_layers = Vec::with_capacity(self.cfg.n_layer);
        let mut fit = try_gpu;
        for _ in 0..self.cfg.n_layer {
            let layer = if fit {
                if let Some(gpu) = guard.as_ref() {
                    MlaGpuCache::new(
                        gpu.backend(),
                        ctx,
                        self.cfg.kv_rank,
                        self.cfg.rope,
                        self.cfg.n_head,
                        self.offload_margin
                            .load(std::sync::atomic::Ordering::Relaxed),
                    )?
                } else {
                    None
                }
            } else {
                None
            };
            fit = layer.is_some();
            gpu_layers.push(layer);
        }
        Ok(MlaState {
            ctx,
            len: 0,
            layers,
            gpu_layers,
            identity: self.identity.clone(),
        })
    }
    pub fn matrices(&self) -> Vec<Tensor<'a>> {
        let mut out = vec![self.output];
        for l in &self.layers {
            out.extend([l.qa, l.qb, l.k_a, l.o, l.gate, l.up, l.down]);
            // Small K/V head-specific products remain CPU to avoid hundreds of GPU round-trips.
        }
        out
    }
    pub fn enable_matrix_offload(
        &self,
        devices: Vec<Box<dyn crate::backend::Backend>>,
        margins: &[usize],
    ) -> anyhow::Result<usize> {
        let mut lock = self
            .offload
            .lock()
            .map_err(|_| anyhow::anyhow!("Youtu offload lock poisoned"))?;
        ensure!(lock.is_none(), "Youtu offload already enabled");
        let gpu = crate::matrix_offload::Offload::load_matrices(self.matrices(), devices, margins)?;
        let bytes = gpu.bytes;
        self.offload_margin.store(
            margins[0].max(512 << 20),
            std::sync::atomic::Ordering::Relaxed,
        );
        *lock = Some(gpu);
        Ok(bytes)
    }
    pub fn matrix_device(&self) -> Option<(&'static str, String)> {
        self.offload.lock().ok()?.as_ref().map(|x| x.names())
    }
    pub fn matrix_offload_bytes(&self) -> usize {
        self.offload
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(|x| x.bytes))
            .unwrap_or(0)
    }
    fn mm(&self, t: Tensor<'a>, x: &[f32]) -> anyhow::Result<Vec<f32>> {
        let guard = self
            .offload
            .lock()
            .map_err(|_| anyhow::anyhow!("Youtu offload lock poisoned"))?;
        if let Some(g) = guard.as_ref() {
            if let Some(y) = g.matvec(&t, x)? {
                return Ok(y);
            }
        }
        drop(guard);
        let mut y = vec![0.; t.rows];
        if let Some(kind) = LegacyKind::from_type(t.ty).filter(|_| self.fast_cpu) {
            legacy_projection(kind, t, x, &mut y);
        } else if self.fast_cpu && t.cols.is_multiple_of(256) {
            crate::cpu_moe::matvec(&t, x, &mut y);
        } else {
            t.matvec(x, &mut y);
        }
        Ok(y)
    }
    /// Head-local projections share one Rayon dispatch and quantize each input once.
    /// The qualified 128-wide Q5_0/Q8_0 use native per-32 Q8_0 activations.
    fn head_project(&self, t: Tensor<'a>, x: &[f32]) -> Vec<f32> {
        let nh = self.cfg.n_head;
        let rows = t.rows / nh;
        let mut out = vec![0.; t.rows];
        let legacy = LegacyKind::from_type(t.ty)
            .filter(|_| self.fast_cpu)
            .map(|kind| (kind, kind.kernel()));
        let dot = if self.fast_cpu && legacy.is_none() && t.cols.is_multiple_of(256) {
            crate::cpu_moe::int_dot(t.ty)
        } else {
            None
        };
        out.par_chunks_mut(rows)
            .zip(x.par_chunks_exact(t.cols))
            .enumerate()
            .for_each(|(h, (y, x))| {
                let tm = t.expert(h, nh);
                if let Some((kind, dot)) = legacy {
                    let q = quant32(x);
                    for (y, b) in y.iter_mut().zip(tm.data.chunks_exact(tm.row_bytes())) {
                        *y = dot(kind, b, &q) * tm.scale;
                    }
                } else if let Some(dot) = dot {
                    let q = crate::cpu_moe::quantize_q8k(x);
                    for (y, b) in y.iter_mut().zip(tm.data.chunks_exact(tm.row_bytes())) {
                        *y = dot(b, &q) * tm.scale;
                    }
                } else {
                    let mut row = vec![0.; tm.cols];
                    for (r, y) in y.iter_mut().enumerate() {
                        tm.row(r, &mut row);
                        *y = row.iter().zip(x).map(|(a, b)| a * b).sum();
                    }
                }
            });
        out
    }
    fn validate(&self, token: u32, state: &MlaState) -> anyhow::Result<()> {
        ensure!(
            Arc::ptr_eq(&state.identity, &self.identity),
            "MLA state belongs to another model"
        );
        ensure!(
            (token as usize) < self.cfg.n_vocab && state.len < state.ctx,
            "MLA token/context out of range"
        );
        Ok(())
    }
    pub fn forward(&self, token: u32, state: &mut MlaState) -> anyhow::Result<Vec<f32>> {
        self.validate(token, state)?;
        let r = self.inner(token, state, true);
        if r.is_err() {
            state.reset();
        }
        r
    }
    pub fn advance(&self, token: u32, state: &mut MlaState) -> anyhow::Result<()> {
        self.validate(token, state)?;
        let r = self.inner(token, state, false);
        if r.is_err() {
            state.reset();
        }
        r.map(|_| ())
    }
    /// Actual host prefill tile; reference and hybrid execution remain serial.
    pub fn prefill_chunk(&self) -> usize {
        if self.fast_cpu
            && self.matrix_device().is_none()
            && std::env::var("KITT_MLA_TOKENWISE").as_deref() != Ok("1")
        {
            16
        } else {
            1
        }
    }
    pub fn prefill(&self, tokens: &[u32], state: &mut MlaState) -> anyhow::Result<Vec<f32>> {
        let (last, prefix) = tokens.split_last().context("empty MLA prefill")?;
        ensure!(
            tokens.len() <= state.ctx - state.len
                && tokens.iter().all(|&t| (t as usize) < self.cfg.n_vocab),
            "MLA prefill exceeds context/token range"
        );
        self.validate(tokens[0], state)?;
        let chunk = self.prefill_chunk();
        if chunk > 1 && tokens.len() > 1 {
            let mut result = Vec::new();
            for (i, tile) in tokens.chunks(chunk).enumerate() {
                let logits = (i + 1) * chunk >= tokens.len();
                match self.prefill_tile(tile, state, logits) {
                    Ok(v) => result = v,
                    Err(e) => {
                        state.reset();
                        return Err(e);
                    }
                }
            }
            return Ok(result);
        }
        for &t in prefix {
            self.advance(t, state)?;
        }
        self.forward(*last, state)
    }
    fn attention(
        &self,
        l: &Layer<'a>,
        cache: &mut MlaCache,
        gc: Option<&mut MlaGpuCache>,
        q: &[f32],
        kv: &mut [f32],
        pos: usize,
    ) -> anyhow::Result<Vec<f32>> {
        let c = &self.cfg;
        let (latent, rope) = kv.split_at_mut(c.kv_rank);
        ops::rms_norm_inplace(latent, Some(&l.kv_norm), c.eps);
        ops::rope_adjacent(rope, pos, &self.inv_freq);
        cache.append(latent, rope)?;
        let nope = q
            .chunks_exact(c.nope + c.rope)
            .flat_map(|qh| qh[..c.nope].iter().copied())
            .collect::<Vec<_>>();
        let q_abs = self.head_project(l.kb, &nope);
        let mut absorbed = Vec::with_capacity(c.n_head * (c.kv_rank + c.rope));
        for (qh, qa) in q
            .chunks_exact(c.nope + c.rope)
            .zip(q_abs.chunks_exact(c.kv_rank))
        {
            absorbed.extend_from_slice(qa);
            let mut r = qh[c.nope..].to_vec();
            ops::rope_adjacent(&mut r, pos, &self.inv_freq);
            absorbed.extend(r);
        }
        let scale = 1. / ((c.nope + c.rope) as f32).sqrt();
        let a = if let Some(gc) = gc {
            let guard = self
                .offload
                .lock()
                .map_err(|_| anyhow::anyhow!("Youtu offload lock poisoned"))?;
            let gpu = guard.as_ref().context("missing Youtu GPU cache backend")?;
            gc.attend(gpu.backend(), cache, &absorbed, c.n_head, scale)?
        } else {
            cache.attend(&absorbed, c.n_head, scale)?
        };
        Ok(self.head_project(l.vb, &a))
    }

    /// Bounded host prefill: load each projection once per token tile; never
    /// materialize a full prompt-sized attention matrix or batch vocab logits.
    fn mm_batch(&self, t: Tensor<'a>, x: &[Vec<f32>]) -> anyhow::Result<Vec<Vec<f32>>> {
        let nt = x.len();
        if nt == 1 {
            return Ok(vec![self.mm(t, &x[0])?]);
        }
        if let Some(kind) = LegacyKind::from_type(t.ty) {
            let inputs = x.iter().map(|row| quant32(row)).collect::<Vec<_>>();
            let dot = kind.kernel();
            let rb = t.row_bytes();
            let mut rows = vec![0.; t.rows * nt];
            rows.par_chunks_mut(32 * nt)
                .enumerate()
                .for_each(|(tile, ys)| {
                    for (r, y) in ys.chunks_exact_mut(nt).enumerate() {
                        let offset = (tile * 32 + r) * rb;
                        let w = &t.data[offset..offset + rb];
                        for (v, q) in y.iter_mut().zip(&inputs) {
                            *v = dot(kind, w, q) * t.scale;
                        }
                    }
                });
            return Ok((0..nt)
                .map(|j| (0..t.rows).map(|r| rows[r * nt + j]).collect())
                .collect());
        }
        if t.cols.is_multiple_of(256)
            && let Some(dot) = crate::cpu_moe::int_dot(t.ty)
        {
            let inputs = x
                .iter()
                .map(|row| crate::cpu_moe::quantize_q8k(row))
                .collect::<Vec<_>>();
            return Ok(crate::cpu_moe::matmul_q8k(&t, &inputs, dot));
        }
        // For floating-point projections preserve the reference summation order.
        x.iter().map(|row| self.mm(t, row)).collect()
    }

    fn prefill_tile(
        &self,
        tokens: &[u32],
        state: &mut MlaState,
        logits: bool,
    ) -> anyhow::Result<Vec<f32>> {
        let c = &self.cfg;
        let nt = tokens.len();
        let mut x = tokens
            .iter()
            .map(|&token| {
                let mut e = vec![0.; c.n_embd];
                self.embed.row(token as usize, &mut e);
                e
            })
            .collect::<Vec<_>>();
        let mut n = vec![vec![0.; c.n_embd]; nt];
        for (l, cache) in self.layers.iter().zip(&mut state.layers) {
            for (x, n) in x.iter().zip(&mut n) {
                ops::rms_norm(x, &l.attn_norm, c.eps, n);
            }
            let mut qa = self.mm_batch(l.qa, &n)?;
            for qa in &mut qa {
                ops::rms_norm_inplace(qa, Some(&l.q_norm), c.eps);
            }
            let q = self.mm_batch(l.qb, &qa)?;
            drop(qa);
            let mut kv = self.mm_batch(l.k_a, &n)?;
            let mut values = Vec::with_capacity(nt);
            // Append each row immediately before that token's attention, never
            // allowing a token in the same tile to see future latent states.
            for (j, (q, kv)) in q.iter().zip(&mut kv).enumerate() {
                values.push(self.attention(l, cache, None, q, kv, state.len + j)?);
            }
            drop((q, kv));
            for (x, y) in x.iter_mut().zip(self.mm_batch(l.o, &values)?) {
                for (x, y) in x.iter_mut().zip(y) {
                    *x += y;
                }
            }
            drop(values);
            for (x, n) in x.iter().zip(&mut n) {
                ops::rms_norm(x, &l.ffn_norm, c.eps, n);
            }
            let mut gate = self.mm_batch(l.gate, &n)?;
            for (g, u) in gate.iter_mut().zip(self.mm_batch(l.up, &n)?) {
                for (g, u) in g.iter_mut().zip(u) {
                    *g = ops::silu(*g) * u;
                }
            }
            for (x, y) in x.iter_mut().zip(self.mm_batch(l.down, &gate)?) {
                for (x, y) in x.iter_mut().zip(y) {
                    *x += y;
                }
            }
        }
        ensure!(
            x.iter().flatten().all(|v| v.is_finite()),
            "nonfinite MLA prefill hidden state"
        );
        let out = if logits {
            let last = x.last().context("empty MLA prefill tile")?;
            ops::rms_norm(last, &self.output_norm, c.eps, &mut n[0]);
            let l = self.mm(self.output, &n[0])?;
            ensure!(l.iter().all(|x| x.is_finite()), "nonfinite MLA logits");
            l
        } else {
            Vec::new()
        };
        state.len += nt;
        Ok(out)
    }
    fn inner(&self, token: u32, state: &mut MlaState, logits: bool) -> anyhow::Result<Vec<f32>> {
        let c = &self.cfg;
        let mut x = vec![0.; c.n_embd];
        self.embed.row(token as usize, &mut x);
        let mut n = vec![0.; c.n_embd];
        for ((l, cache), gc) in self
            .layers
            .iter()
            .zip(&mut state.layers)
            .zip(&mut state.gpu_layers)
        {
            ops::rms_norm(&x, &l.attn_norm, c.eps, &mut n);
            let mut qa = self.mm(l.qa, &n)?;
            ops::rms_norm_inplace(&mut qa, Some(&l.q_norm), c.eps);
            let q = self.mm(l.qb, &qa)?;
            let mut kv = self.mm(l.k_a, &n)?;
            let values = self.attention(l, cache, gc.as_mut(), &q, &mut kv, state.len)?;
            for (a, b) in x.iter_mut().zip(self.mm(l.o, &values)?) {
                *a += b;
            }
            ops::rms_norm(&x, &l.ffn_norm, c.eps, &mut n);
            let mut gate = self.mm(l.gate, &n)?;
            let up = self.mm(l.up, &n)?;
            for (g, u) in gate.iter_mut().zip(up) {
                *g = ops::silu(*g) * u;
            }
            for (a, b) in x.iter_mut().zip(self.mm(l.down, &gate)?) {
                *a += b;
            }
        }
        ensure!(
            x.iter().all(|x| x.is_finite()),
            "nonfinite MLA hidden state"
        );
        let out = if logits {
            ops::rms_norm(&x, &self.output_norm, c.eps, &mut n);
            let l = self.mm(self.output, &n)?;
            ensure!(l.iter().all(|x| x.is_finite()), "nonfinite MLA logits");
            l
        } else {
            Vec::new()
        };
        state.len += 1;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn per32_projection_matches_independent_dequantized_arithmetic() {
        for (ty, kind) in [
            (GgmlType::Q5_0, LegacyKind::Q5),
            (GgmlType::Q8_0, LegacyKind::Q8),
        ] {
            let cols = 128;
            let rb = ty.row_bytes(cols);
            let mut bytes = vec![0u8; rb];
            for (i, b) in bytes.chunks_exact_mut(ty.block_bytes()).enumerate() {
                b[..2].copy_from_slice(&half::f16::from_f32(0.02 * (i + 1) as f32).to_le_bytes());
                for (j, v) in b[2..].iter_mut().enumerate() {
                    *v = ((j * 137 + i * 29) % 256) as u8;
                }
            }
            let x = (0..cols as usize)
                .map(|i| (i as f32 * 0.21).sin() * (i as f32 / 32. + 1.))
                .collect::<Vec<_>>();
            let q = quant32(&x);
            let qx = q
                .iter()
                .flat_map(|q| q.values.iter().map(|&v| v as f32 * q.scale))
                .collect::<Vec<_>>();
            let mut w = vec![0.; cols as usize];
            crate::quant::dequant_row(ty, &bytes, &mut w);
            let independent = w
                .iter()
                .zip(qx)
                .map(|(a, b)| (*a as f64) * (b as f64))
                .sum::<f64>() as f32;
            for kernel in [LegacyKind::row_dot, kind.kernel()] {
                let actual = kernel(kind, &bytes, &q);
                assert!(
                    (actual - independent).abs() < 1e-4,
                    "{ty:?}: {actual} != {independent}"
                );
            }
        }
    }

    #[test]
    #[ignore = "requires pinned Youtu GGUF"]
    fn fast_batched_prefill_and_continuation_equal_tokenwise() -> anyhow::Result<()> {
        let path = std::env::var("KITT_MLA_GGUF")?;
        let g = Gguf::open(std::path::Path::new(&path))?;
        let mut m = MlaModel::load(&g)?;
        m.enable_fast_cpu();
        let ids = [128000, 17, 605, 220, 17, 313, 342, 819];
        let mut batch = m.new_state(32)?;
        let mut serial = m.new_state(32)?;
        // Prefix already present before tile.
        m.advance(ids[0], &mut batch)?;
        m.advance(ids[0], &mut serial)?;
        let start = std::time::Instant::now();
        let b = m.prefill_tile(&ids[1..], &mut batch, true)?;
        let batched_time = start.elapsed();
        let start = std::time::Instant::now();
        for &t in &ids[1..ids.len() - 1] {
            m.advance(t, &mut serial)?;
        }
        let a = m.forward(ids[ids.len() - 1], &mut serial)?;
        let serial_time = start.elapsed();
        let max = a
            .iter()
            .zip(&b)
            .map(|(a, b)| (a - b).abs())
            .fold(0., f32::max);
        eprintln!("batched {batched_time:?}, tokenwise {serial_time:?}, max logit diff {max}");
        assert_eq!(batch.len(), serial.len());
        assert_eq!(a, b, "fast batch must match tokenwise logits");
        assert_eq!(m.forward(42, &mut batch)?, m.forward(42, &mut serial)?);
        batch.truncate(2)?;
        serial.truncate(2)?;
        assert_eq!(
            m.prefill_tile(&ids[2..], &mut batch, true)?,
            m.prefill_tile(&ids[2..], &mut serial, true)?
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires verified Youtu GGUF for representative projection shapes"]
    fn real_head_projection_matches_sequential() -> anyhow::Result<()> {
        let path = std::env::var("KITT_MLA_GGUF")?;
        let g = Gguf::open(std::path::Path::new(&path))?;
        let mut m = MlaModel::load(&g)?;
        for fast in [false, true] {
            m.fast_cpu = fast;
            for t in [m.layers[0].kb, m.layers[0].vb] {
                let nh = m.cfg.n_head;
                let x = (0..nh * t.cols)
                    .map(|i| (i as f32 * 0.13).sin())
                    .collect::<Vec<_>>();
                let sequential = || {
                    let mut y = vec![0.; t.rows];
                    for (h, (xx, yy)) in x
                        .chunks_exact(t.cols)
                        .zip(y.chunks_exact_mut(t.rows / nh))
                        .enumerate()
                    {
                        let e = t.expert(h, nh);
                        if let Some(kind) = LegacyKind::from_type(e.ty).filter(|_| fast) {
                            legacy_projection(kind, e, xx, yy);
                        } else if fast {
                            crate::cpu_moe::matvec(&e, xx, yy);
                        } else {
                            e.matvec(xx, yy);
                        }
                    }
                    y
                };
                let actual = m.head_project(t, &x);
                let expected = sequential();
                let err = expected
                    .iter()
                    .zip(&actual)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0., f32::max);
                assert!(err <= 1e-4, "combined head projection differs: {err}");
                let measure = |combined: bool| {
                    let start = std::time::Instant::now();
                    for _ in 0..20 {
                        std::hint::black_box(if combined {
                            m.head_project(t, &x)
                        } else {
                            sequential()
                        });
                    }
                    start.elapsed().as_secs_f64() * 50.
                };
                let old = measure(false);
                let new = measure(true);
                eprintln!(
                    "head projection {:?} {}x{} fast={fast}: sequential {old:.3} ms, grouped {new:.3} ms, maxerr {err}",
                    t.ty, t.rows, t.cols
                );
            }
        }
        Ok(())
    }
}
