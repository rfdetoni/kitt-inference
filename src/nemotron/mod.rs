//! Nemotron-H MoE Cascade 3. The reference recurrence follows the NVIDIA
//! Nemotron-H model; GGUF tensor names/shapes follow llama.cpp nemotron-h.cpp.
//! Attention is NoPE (the GGUF carries RoPE metadata even though it is unused).
use anyhow::{Context, ensure};
use crate::{gguf::Gguf, ops, quant::GgmlType, weights::Tensor};
use rayon::prelude::*;
use std::sync::{Arc,Mutex};

pub const ARCH: &str = "nemotron_h_moe";
const PATTERN: &str = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME";

#[derive(Clone, Debug)]
pub struct NemotronConfig {
    pub n_ctx: usize, pub n_layer: usize, pub n_embd: usize, pub n_vocab: usize,
    pub n_head: usize, pub n_head_kv: usize, pub head_dim: usize,
    pub n_expert: usize, pub n_used: usize, pub n_ff: usize, pub n_shared_ff: usize,
    pub inner: usize, pub heads: usize, pub groups: usize, pub state_size: usize,
    pub conv: usize, pub eps: f32, pub expert_scale: f32,
}
impl NemotronConfig {
    pub fn from_gguf(g: &Gguf) -> anyhow::Result<Self> {
        ensure!(g.get("general.architecture")?.as_str() == Some(ARCH), "expected {ARCH}");
        let v = |s: &str| g.get(&format!("{ARCH}.{s}"));
        let u = |s: &str| -> anyhow::Result<usize> {
            usize::try_from(v(s)?.as_u64().with_context(|| format!("{ARCH}.{s}"))?)
                .with_context(|| format!("{ARCH}.{s} out of range"))
        };
        let f = |s: &str| -> anyhow::Result<f32> {
            v(s)?.as_f32().with_context(|| format!("{ARCH}.{s}"))
        };
        let c = Self {
            n_ctx: u("context_length")?, n_layer: u("block_count")?,
            n_embd: u("embedding_length")?, n_vocab: u("vocab_size")?,
            n_head: u("attention.head_count")?, n_head_kv: 2,
            head_dim: u("attention.key_length")?,
            n_expert: u("expert_count")?, n_used: u("expert_used_count")?,
            n_ff: u("expert_feed_forward_length")?, n_shared_ff: u("expert_shared_feed_forward_length")?,
            inner: u("ssm.inner_size")?, heads: u("ssm.time_step_rank")?, groups: u("ssm.group_count")?,
            state_size: u("ssm.state_size")?, conv: u("ssm.conv_kernel")?,
            eps: f("attention.layer_norm_rms_epsilon")?, expert_scale: f("expert_weights_scale")?,
        };
        // This implementation deliberately qualifies the exact Cascade-3 geometry,
        // not unrelated heterogeneous or latent-MoE variants with the same label.
        ensure!(c.n_layer == PATTERN.len() && c.n_embd == 2688 && c.n_vocab == 131072
            && c.n_head == 32 && c.head_dim == 128 && u("attention.value_length")? == 128
            && (1..=1048576).contains(&c.n_ctx)
            && (c.n_expert,c.n_used,c.n_ff,c.n_shared_ff) == (128,6,1856,3712)
            && (c.inner,c.heads,c.groups,c.state_size,c.conv) == (4096,64,8,128,4)
            && c.eps == 1e-5 && c.expert_scale == 2.5
            && u("expert_shared_count")? == 1 && u("expert_group_count")? == 1
            && u("expert_group_used_count")? == 1 && u("expert_weights_norm")? == 1,
            "unsupported Nemotron-H Cascade geometry or routing");
        for (key, kind) in [("feed_forward_length", b'E'), ("attention.head_count_kv", b'*')] {
            let a = v(key)?.as_arr().context("Nemotron per-layer metadata must be an array")?;
            ensure!(a.len() == c.n_layer, "invalid Nemotron {key} length");
            for (p, n) in PATTERN.bytes().zip(a) {
                let expected = if p == kind { if kind == b'E' {c.n_ff} else {c.n_head_kv} } else {0};
                ensure!(n.as_u64() == Some(expected as u64), "unsupported Nemotron {key} layer pattern");
            }
        }
        Ok(c)
    }
    fn conv_width(&self) -> usize { self.inner + 2*self.groups*self.state_size }
    /// Conservative host state/scratch budget; model mappings are not counted.
    pub fn ram_estimate(&self, ctx: usize) -> Option<usize> {
        if ctx == 0 || ctx > self.n_ctx { return None; }
        let recur = self.inner.checked_mul(self.state_size)?
            .checked_add(self.conv_width().checked_mul(self.conv)?)?.checked_mul(23)?.checked_mul(4)?;
        let kv = ctx.checked_mul(self.n_head_kv)?.checked_mul(self.head_dim)?
            .checked_mul(2*6*4)?;
        // Scratch incl. vocabulary logits and parallel row conversion.
        recur.checked_add(kv)?.checked_add(kv/12)?.checked_add(64<<20)
    }
}

// Enforce exact dimensionality while accepting standard singleton-padded GGUF
// metadata. Borrow tensor bytes from the existing mmap; never copy expert weights.
fn tensor<'a>(g: &'a Gguf, name: &str, dims: &[usize]) -> anyhow::Result<Tensor<'a>> {
    let t = g.tensors.get(name).with_context(|| format!("missing tensor {name}"))?;
    ensure!(t.dims.len() >= dims.len() && t.dims.iter().zip(dims).all(|(&a,&b)| a == b as u64)
        && t.dims[dims.len()..].iter().all(|&a| a == 1), "invalid tensor geometry {name}: {:?}", t.dims);
    let ty = GgmlType::from_u32(t.ty)?;
    ensure!(dims[0] % ty.block_elems() == 0, "unaligned quantized row: {name}");
    let rows = dims[1..].iter().product::<usize>();
    let len = ty.row_bytes(dims[0] as u64).checked_mul(rows).context("tensor byte count overflow")?;
    let data = g.raw_bytes(t, len)?;
    // No dynamic quantization scales in the qualified GGUF variants.
    if let Some(stem) = name.strip_suffix(".weight") {
        ensure!(!g.tensors.contains_key(&format!("{stem}.scale")), "unsupported per-tensor scale {name}");
    }
    Ok(Tensor { ty, cols: dims[0], rows, data, scale: 1. })
}
fn float_vector(g: &Gguf, name: &str, dims: &[usize]) -> anyhow::Result<Vec<f32>> {
    let t = tensor(g,name,dims)?;
    ensure!(matches!(t.ty,GgmlType::F32|GgmlType::F16|GgmlType::BF16), "invalid recurrent/norm tensor type {name}");
    let data = t.to_f32();
    ensure!(data.iter().all(|x| x.is_finite()), "nonfinite parameter {name}");
    Ok(data)
}

struct Mamba<'a> {
    input: Tensor<'a>, output: Tensor<'a>,
    conv_w: Vec<f32>, conv_b: Vec<f32>, a: Vec<f32>, d: Vec<f32>, dt: Vec<f32>, norm: Vec<f32>,
}
struct Moe<'a> {
    router: Tensor<'a>, bias: Vec<f32>, up: Tensor<'a>, down: Tensor<'a>,
    shared_up: Tensor<'a>, shared_down: Tensor<'a>,
}
struct Attention<'a> { q: Tensor<'a>, k: Tensor<'a>, v: Tensor<'a>, o: Tensor<'a> }
enum Mixer<'a> { M(Mamba<'a>), E(Moe<'a>), A(Attention<'a>) }
struct Layer<'a> { norm: Vec<f32>, mixer: Mixer<'a> }
enum Memory { M { conv: Vec<f32>, s: Vec<f32> }, E, A { k: Vec<f32>, v: Vec<f32> } }
pub struct NemotronState { ctx: usize, len: usize, layers: Vec<Memory>, identity: Arc<()> }
impl NemotronState {
    pub fn len(&self) -> usize { self.len }
    pub fn is_empty(&self) -> bool { self.len == 0 }
    pub fn reset(&mut self) {
        self.len = 0;
        for layer in &mut self.layers {
            match layer {
                Memory::M {conv,s} => { conv.fill(0.); s.fill(0.); }
                Memory::A {k,v} => { k.clear(); v.clear(); }
                Memory::E => {}
            }
        }
    }
}
pub struct NemotronModel<'a> {
    pub cfg: NemotronConfig,
    embed: Tensor<'a>, output: Tensor<'a>, output_norm: Vec<f32>,
    layers: Vec<Layer<'a>>,
    offload: Mutex<Option<crate::matrix_offload::Offload>>,
    fast_cpu: bool,
    identity: Arc<()>,
}
impl<'a> NemotronModel<'a> {
    pub fn load(g: &'a Gguf) -> anyhow::Result<Self> {
        let cfg = NemotronConfig::from_gguf(g)?;
        let c = &cfg;
        let w = c.n_embd;
        let embed = tensor(g,"token_embd.weight",&[w,c.n_vocab])?;
        let output = tensor(g,"output.weight",&[w,c.n_vocab])?;
        let output_norm = float_vector(g,"output_norm.weight",&[w])?;
        let mut layers = Vec::with_capacity(c.n_layer);
        for (i, kind) in PATTERN.bytes().enumerate() {
            let name = |suffix| format!("blk.{i}.{suffix}");
            let t = |suffix,dims:&[usize]| tensor(g,&name(suffix),dims);
            let f = |suffix,dims:&[usize]| float_vector(g,&name(suffix),dims);
            let norm = f("attn_norm.weight",&[w])?;
            let cw = c.conv_width();
            let mixer = match kind {
                b'M' => {
                    let a = f("ssm_a",&[1,c.heads])?;
                    ensure!(a.iter().all(|&v| v <= 0.), "ssm_a must hold transformed negative A, not A_log");
                    Mixer::M(Mamba {
                        input: t("ssm_in.weight",&[w,c.inner+cw+c.heads])?,
                        output: t("ssm_out.weight",&[c.inner,w])?,
                        conv_w: f("ssm_conv1d.weight",&[c.conv,cw])?,
                        conv_b: f("ssm_conv1d.bias",&[cw])?,
                        a, d:f("ssm_d",&[1,c.heads])?, dt:f("ssm_dt.bias",&[c.heads])?,
                        norm:f("ssm_norm.weight",&[c.inner/c.groups,c.groups])?,
                    })
                }
                b'E' => Mixer::E(Moe {
                    router:t("ffn_gate_inp.weight",&[w,c.n_expert])?,
                    bias:f("exp_probs_b.bias",&[c.n_expert])?,
                    up:t("ffn_up_exps.weight",&[w,c.n_ff,c.n_expert])?,
                    down:t("ffn_down_exps.weight",&[c.n_ff,w,c.n_expert])?,
                    shared_up:t("ffn_up_shexp.weight",&[w,c.n_shared_ff])?,
                    shared_down:t("ffn_down_shexp.weight",&[c.n_shared_ff,w])?,
                }),
                b'*' => Mixer::A(Attention {
                    q:t("attn_q.weight",&[w,c.n_head*c.head_dim])?,
                    k:t("attn_k.weight",&[w,c.n_head_kv*c.head_dim])?,
                    v:t("attn_v.weight",&[w,c.n_head_kv*c.head_dim])?,
                    o:t("attn_output.weight",&[c.n_head*c.head_dim,w])?,
                }),
                _ => unreachable!(),
            };
            layers.push(Layer {norm,mixer});
        }
        // Reject extra weights (unsupported biases, nextn, latent variants, etc.)
        ensure!(g.tensors.len() == 401, "unsupported additional Nemotron tensors: {}",g.tensors.len());
        Ok(Self {cfg,embed,output,output_norm,layers,offload:Mutex::new(None),fast_cpu:false,identity:Arc::new(())})
    }
    pub fn new_state(&self, ctx:usize) -> anyhow::Result<NemotronState> {
        let c = &self.cfg;
        c.ram_estimate(ctx).context("invalid Nemotron context")?;
        let mut layers = Vec::with_capacity(c.n_layer);
        for layer in &self.layers {
            layers.push(match &layer.mixer {
                Mixer::M(_) => Memory::M {conv:zeroed(c.conv_width()*c.conv)?,s:zeroed(c.inner*c.state_size)?},
                Mixer::E(_) => Memory::E,
                Mixer::A(_) => {
                    let cap=ctx*c.n_head_kv*c.head_dim;
                    let mut k=Vec::new();let mut v=Vec::new();
                    k.try_reserve_exact(cap).context("Nemotron key cache allocation failed")?;
                    v.try_reserve_exact(cap).context("Nemotron value cache allocation failed")?;
                    Memory::A {k,v}
                },
            });
        }
        Ok(NemotronState {ctx,len:0,layers,identity:self.identity.clone()})
    }
    pub fn enable_fast_cpu(&mut self) { self.fast_cpu=true; }
    pub fn matrix_device(&self) -> Option<(&'static str, String)> {
        self.offload.lock().ok()?.as_ref().map(|offload| offload.names())
    }
    pub fn matrix_offload_bytes(&self) -> usize {
        self.offload.lock().ok().and_then(|v| v.as_ref().map(|g| g.bytes)).unwrap_or(0)
    }
    pub fn matrices(&self) -> Vec<Tensor<'a>> {
        let mut out = vec![self.output];
        // Resident trunk and shared projections ahead of routed slices.
        for l in &self.layers {
            match &l.mixer {
                Mixer::M(m) => out.extend([m.input,m.output]),
                Mixer::E(m) => out.extend([m.router,m.shared_up,m.shared_down]),
                Mixer::A(m) => out.extend([m.q,m.k,m.v,m.o]),
            }
        }
        for l in &self.layers {
            if let Mixer::E(m) = &l.mixer {
                for e in 0..self.cfg.n_expert {
                    out.extend([m.up.expert(e,self.cfg.n_expert),m.down.expert(e,self.cfg.n_expert)]);
                }
            }
        }
        out
    }
    pub fn enable_matrix_offload(&self, devices: Vec<Box<dyn crate::backend::Backend>>, margins: &[usize]) -> anyhow::Result<usize> {
        let mut slot = self.offload.lock().map_err(|_|anyhow::anyhow!("Nemotron offload lock poisoned"))?;
        ensure!(slot.is_none(), "Nemotron matrix offload already enabled");
        let gpu = crate::matrix_offload::Offload::load_matrices(self.matrices(),devices,margins)?;
        let bytes = gpu.bytes;
        *slot=Some(gpu);
        Ok(bytes)
    }
    fn mm(&self, t:Tensor<'a>, x:&[f32]) -> anyhow::Result<Vec<f32>> {
        let guard = self.offload.lock().map_err(|_|anyhow::anyhow!("Nemotron offload lock poisoned"))?;
        if let Some(gpu) = guard.as_ref() {
            if let Some(y)=gpu.matvec(&t,x)? { return Ok(y); }
        }
        drop(guard);
        let mut y=vec![0.;t.rows];
        // Reference fidelity on arbitrary 32-wide expert rows: no assumption
        // that cols are multiples of 256, or quantization of activations.
        if self.fast_cpu { crate::cpu_moe::matvec(&t,x,&mut y); } else { t.matvec(x,&mut y); }
        Ok(y)
    }
    fn relu2(&self, up:Tensor<'a>, down:Tensor<'a>, x:&[f32]) -> anyhow::Result<Vec<f32>> {
        let mut h=self.mm(up,x)?;
        for v in &mut h { *v=v.max(0.).powi(2); }
        self.mm(down,&h)
    }
    pub fn forward(&self, token:u32, state:&mut NemotronState) -> anyhow::Result<Vec<f32>> {
        ensure!((token as usize) < self.cfg.n_vocab && state.len < state.ctx, "Nemotron token/context out of range");
        ensure!(Arc::ptr_eq(&state.identity,&self.identity),"Nemotron state belongs to a different model");
        let result=self.forward_inner(token,state,true);
        if result.is_err() { state.reset(); } // never expose partially updated state
        result
    }
    /// Update recurrent/KV state without materializing a vocabulary projection.
    pub fn advance(&self, token:u32, state:&mut NemotronState)->anyhow::Result<()> {
        ensure!((token as usize) < self.cfg.n_vocab && state.len < state.ctx, "Nemotron token/context out of range");
        ensure!(Arc::ptr_eq(&state.identity,&self.identity),"Nemotron state belongs to a different model");
        let result=self.forward_inner(token,state,false);
        if result.is_err() {state.reset();}
        result.map(|_|())
    }
    pub fn prefill(&self, tokens:&[u32], state:&mut NemotronState)->anyhow::Result<Vec<f32>> {
        let (last, prefix)=tokens.split_last().context("empty Nemotron prefill")?;
        ensure!(tokens.len()<=state.ctx-state.len && tokens.iter().all(|&t|(t as usize)<self.cfg.n_vocab),"Nemotron prefill exceeds context/token range");
        for &t in prefix {self.advance(t,state)?;}
        self.forward(*last,state)
    }
    fn forward_inner(&self, token:u32, state:&mut NemotronState, produce_logits:bool)->anyhow::Result<Vec<f32>> {
        let c=&self.cfg;
        let mut x=vec![0.;c.n_embd];
        self.embed.row(token as usize,&mut x);
        let mut norm=vec![0.;c.n_embd];
        for (l,mem) in self.layers.iter().zip(&mut state.layers) {
            ops::rms_norm(&x,&l.norm,c.eps,&mut norm);
            let y=match (&l.mixer,mem) {
                (Mixer::M(m),Memory::M{conv,s}) => {
                    let p=self.mm(m.input,&norm)?;
                    let mut h=mamba_step(c,m,&p,conv,s);
                    for (group, weight) in h.chunks_exact_mut(c.inner/c.groups).zip(m.norm.chunks_exact(c.inner/c.groups)) {
                        ops::rms_norm_inplace(group,Some(weight),c.eps);
                    }
                    self.mm(m.output,&h)?
                }
                (Mixer::E(m),Memory::E) => {
                    let p=self.mm(m.router,&norm)?;
                    let chosen=select(&p,&m.bias,c.n_used,c.expert_scale);
                    let mut y=self.relu2(m.shared_up,m.shared_down,&norm)?;
                    for (e,weight) in chosen {
                        let b=self.relu2(m.up.expert(e,c.n_expert),m.down.expert(e,c.n_expert),&norm)?;
                        for (o,v) in y.iter_mut().zip(b) { *o += weight*v; }
                    }
                    y
                }
                (Mixer::A(m),Memory::A{k,v}) => {
                    let q=self.mm(m.q,&norm)?;
                    let limit = state.ctx*c.n_head_kv*c.head_dim;
                    append_cache(k, &self.mm(m.k,&norm)?,limit)?;
                    append_cache(v, &self.mm(m.v,&norm)?,limit)?;
                    let h=attention(c,&q,k,v,state.len+1);
                    self.mm(m.o,&h)?
                }
                _ => anyhow::bail!("Nemotron state does not match model"),
            };
            for (a,b) in x.iter_mut().zip(y) { *a+=b; }
        }
        ensure!(x.iter().all(|x|x.is_finite()),"nonfinite Nemotron hidden state");
        if !produce_logits {state.len+=1;return Ok(Vec::new());}
        ops::rms_norm(&x,&self.output_norm,c.eps,&mut norm);
        let logits=self.mm(self.output,&norm)?;
        ensure!(logits.iter().all(|x| x.is_finite()),"nonfinite Nemotron logits");
        state.len+=1;
        Ok(logits)
    }
}

fn zeroed(len:usize)->anyhow::Result<Vec<f32>> {
    let mut v=Vec::new();
    v.try_reserve_exact(len).context("Nemotron recurrent allocation failed")?;
    v.resize(len,0.);
    Ok(v)
}
// Geometric growth capped at the requested context, so the RAM estimate is
// not defeated by an allocation just above a power-of-two capacity.
fn append_cache(cache:&mut Vec<f32>, row:&[f32],limit:usize)->anyhow::Result<()> {
    let next=cache.len().checked_add(row.len()).context("KV capacity overflow")?;
    ensure!(next<=limit,"Nemotron KV context exhausted");
    if next>cache.capacity() {
        let cap=cache.capacity().saturating_mul(2).max(next).min(limit);
        cache.try_reserve_exact(cap-cache.len()).context("Nemotron KV allocation failed")?;
    }
    cache.extend_from_slice(row);
    Ok(())
}

fn select(logits:&[f32],bias:&[f32],used:usize,scale:f32)->Vec<(usize,f32)> {
    let p:Vec<_>=logits.iter().map(|&v|ops::sigmoid(v)).collect();
    let rank:Vec<_>=p.iter().zip(bias).map(|(v,b)|v+b).collect();
    let top=ops::top_k(&rank,used);
    let sum=top.iter().map(|&i|p[i]).sum::<f32>()+1e-20;
    top.into_iter().map(|i|(i,p[i]/sum*scale)).collect()
}

// Ordered grouped depthwise causal convolution, shift oldest first.
fn conv_step(history:&mut [f32], input:&[f32], w:&[f32], b:&[f32], kernel:usize)->Vec<f32> {
    history.par_chunks_exact_mut(kernel).enumerate().map(|(i,h)| {
        h.rotate_left(1);
        h[kernel-1]=input[i];
        let acc=h.iter().zip(&w[i*kernel..(i+1)*kernel]).map(|(a,b)|a*b).sum::<f32>();
        ops::silu(acc+b[i])
    }).collect()
}
fn recur_step(c:&NemotronConfig, s:&mut [f32], x:&[f32], b:&[f32], cc:&[f32], dt:&[f32], a:&[f32], d:&[f32])->Vec<f32> {
    let hd=c.inner/c.heads;
    let hpg=c.heads/c.groups;
    let n=c.state_size;
    let mut out=vec![0.;c.inner];
    s.par_chunks_exact_mut(hd*n).zip(out.par_chunks_exact_mut(hd)).enumerate().for_each(|(h,(state,y))| {
        let group=h/hpg;
        let bg=&b[group*n..(group+1)*n];
        let cg=&cc[group*n..(group+1)*n];
        let decay=(dt[h]*a[h]).exp();
        for (p,(row,o)) in state.chunks_exact_mut(n).zip(y).enumerate() {
            let xv=x[h*hd+p];
            let bx=dt[h]*xv;
            let mut acc=0.;
            for j in 0..n {
                row[j]=row[j]*decay+bx*bg[j];
                acc+=row[j]*cg[j];
            }
            *o=acc+d[h]*xv;
        }
    });
    out
}
fn mamba_step(c:&NemotronConfig,m:&Mamba<'_>,p:&[f32],conv:&mut [f32],s:&mut [f32])->Vec<f32> {
    let gate=&p[..c.inner];
    let conv_end=c.inner+c.conv_width();
    let u=conv_step(conv,&p[c.inner..conv_end],&m.conv_w,&m.conv_b,c.conv);
    let b_end=c.inner+c.groups*c.state_size;
    let dt:Vec<_>=p[conv_end..].iter().zip(&m.dt).map(|(x,b)|ops::softplus(x+b)).collect();
    let mut y=recur_step(c,s,&u[..c.inner],&u[c.inner..b_end],&u[b_end..],&dt,&m.a,&m.d);
    for (v,&z) in y.iter_mut().zip(gate) { *v *= ops::silu(z); }
    y
}
fn attention(c:&NemotronConfig,q:&[f32],k:&[f32],v:&[f32],len:usize)->Vec<f32> {
    let hd=c.head_dim;
    let stride=c.n_head_kv*hd;
    let rep=c.n_head/c.n_head_kv;
    let scale=1./(hd as f32).sqrt();
    let mut output=vec![0.;c.n_head*hd];
    output.par_chunks_exact_mut(hd).enumerate().for_each(|(h,out)| {
        let q=&q[h*hd..(h+1)*hd];
        let kv=h/rep*hd;
        // Online stable softmax; only one head's weighted result, no context-sized scratch.
        let mut max=f32::NEG_INFINITY;
        let mut sum=0.;
        for t in 0..len {
            let p=t*stride+kv;
            let score=q.iter().zip(&k[p..p+hd]).map(|(a,b)|a*b).sum::<f32>()*scale;
            let new_max=max.max(score);
            let decay=(max-new_max).exp();
            let weight=(score-new_max).exp();
            for (y,&val) in out.iter_mut().zip(&v[p..p+hd]) { *y=*y*decay+val*weight; }
            sum=sum*decay+weight; max=new_max;
        }
        for y in out { *y/=sum; }
    });
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    fn tiny()->NemotronConfig {
        NemotronConfig{n_ctx:4,n_layer:3,n_embd:2,n_vocab:3,n_head:2,n_head_kv:1,head_dim:1,n_expert:2,n_used:1,
            n_ff:2,n_shared_ff:2,inner:2,heads:2,groups:1,state_size:2,conv:2,eps:1e-5,expert_scale:2.5}
    }
    #[test]
    fn two_step_recurrence_matches_hand_calculation() {
        let c=tiny(); let mut s=vec![0.;4];
        let a=[-2f32.ln();2];
        let y=recur_step(&c,&mut s,&[2.,3.],&[4.,5.],&[1.,2.],&[1.,1.],&a,&[1.,1.]);
        assert_eq!(s,[8.,10.,12.,15.]); assert_eq!(y,[30.,45.]);
        let y=recur_step(&c,&mut s,&[1.,2.],&[2.,3.],&[2.,1.],&[1.,1.],&a,&[1.,1.]);
        assert_eq!(s,[6.,8.,10.,13.5]); assert_eq!(y,[21.,35.5]);
    }
    #[test]
    fn causal_conv_and_reset_match_hand_calculation() {
        let mut h=vec![0.;4];
        let w=[2.,3.,4.,5.]; let b=[1.,-1.];
        let first=conv_step(&mut h,&[1.,2.],&w,&b,2);
        let second=conv_step(&mut h,&[2.,3.],&w,&b,2);
        assert_eq!(first,[ops::silu(4.),ops::silu(9.)]);
        assert_eq!(second,[ops::silu(9.),ops::silu(22.)]);
        h.fill(0.);
        assert_eq!(conv_step(&mut h,&[1.,2.],&w,&b,2),first);
    }
    #[test]
    fn router_bias_only_changes_selection_not_weights() {
        let chosen=select(&[0.,1.,-1.],&[1.,0.,0.],2,2.5);
        assert_eq!(chosen.iter().map(|x|x.0).collect::<Vec<_>>(),[0,1]);
        assert!((chosen[0].1+chosen[1].1-2.5).abs()<1e-6);
        assert!(chosen[0].1<chosen[1].1);
    }
    #[test]
    fn grouped_nope_attention_matches_softmax() {
        let c=tiny();
        let output=attention(&c,&[1.,-1.],&[1.,2.],&[3.,5.],2);
        let e=1f32.exp();
        assert!((output[0]-(3.+5.*e)/(1.+e)).abs()<1e-6);
        assert!((output[1]-(3.*e+5.)/(1.+e)).abs()<1e-6);
    }
    // Full mixed-layer forward compared with an independent scalar double
    // implementation of the original equations over the same toy parameters.
    #[test]
    fn mixed_three_token_reference_and_reset() {
        fn bytes(rows:usize,cols:usize,k:usize)->Vec<u8> {
            (0..rows*cols).flat_map(|i| ((((i+k)%7) as f32-3.)*0.1).to_le_bytes()).collect()
        }
        fn t(b:&[u8],cols:usize)->Tensor<'_> {
            Tensor{ty:GgmlType::F32,cols,rows:b.len()/4/cols,data:b,scale:1.}
        }
        let eb=bytes(3,2,1); let ob=bytes(3,2,6);
        let mi=bytes(10,2,2); let mo=bytes(2,2,3);
        let router=bytes(2,2,4);
        let su=bytes(2,2,5); let sd=bytes(2,2,6);
        let up=bytes(4,2,0);let down=bytes(4,2,1);
        let q=bytes(2,2,2);let k=bytes(1,2,3);let v=bytes(1,2,4);let o=bytes(2,2,5);
        let model=NemotronModel{cfg:tiny(),embed:t(&eb,2),output:t(&ob,2),output_norm:vec![1.;2],
            layers:vec![
                Layer{norm:vec![1.;2],mixer:Mixer::M(Mamba{input:t(&mi,2),output:t(&mo,2),
                    conv_w:[0.2,-0.3].repeat(6),conv_b:vec![0.1;6],a:vec![-0.5;2],d:vec![0.7;2],dt:vec![0.1;2],norm:vec![1.;2]})},
                Layer{norm:vec![1.;2],mixer:Mixer::E(Moe{router:t(&router,2),bias:vec![0.1,-0.1],up:t(&up,2),down:t(&down,2),
                    shared_up:t(&su,2),shared_down:t(&sd,2)})},
                Layer{norm:vec![1.;2],mixer:Mixer::A(Attention{q:t(&q,2),k:t(&k,2),v:t(&v,2),o:t(&o,2)})}
            ],offload:Mutex::new(None),fast_cpu:false,identity:Arc::new(())};
        let expected=[[-0.5354199,0.22457056,0.044125344],[-0.11312822,-0.27575092,0.11705658],[-0.01607738,-0.29720706,0.10264177]];
        let mut state=model.new_state(3).unwrap();
        if let Memory::A {k,v}=&state.layers[2] {
            assert!(k.capacity()>=3 && v.capacity()>=3 && k.is_empty() && v.is_empty());
        } else {panic!("expected attention cache");}
        let mut foreign=NemotronState{identity:Arc::new(()),..model.new_state(3).unwrap()};
        assert!(model.forward(0,&mut foreign).is_err());
        assert!(foreign.is_empty());
        assert!(model.new_state(5).is_err());
        for _ in 0..2 {
            for (token,row) in expected.iter().enumerate() {
                let logits=model.forward(token as u32,&mut state).unwrap();
                for (got,want) in logits.iter().zip(row) {assert!((got-want).abs()<1e-5,"{got} vs {want}");}
            }
            assert_eq!(state.len(),3);
            assert!(model.forward(0,&mut state).is_err());
            state.reset();
        }
        let logits=model.prefill(&[0,1,2],&mut state).unwrap();
        for (got,want) in logits.iter().zip(expected[2]) {assert!((got-want).abs()<1e-5);}
        assert_eq!(state.len(),3);
    }
    #[test]
    #[ignore = "requires a local GGUF header and sparse tensor-offset fixture (not model inference)"]
    fn pinned_geometry_fixture_loads() {
        let p=std::env::var("KITT_NEMOTRON_GEOMETRY_FIXTURE").unwrap();
        let g=Gguf::head(std::path::Path::new(&p)).unwrap();
        let model=NemotronModel::load(&g).unwrap();
        assert_eq!(model.cfg.n_layer,52);
        assert_eq!(model.cfg.n_vocab,131072);
        let state=model.new_state(8).unwrap();
        assert!(state.is_empty());
    }

    #[test]
    fn opt_in_integer_kernels_support_actual_widths() {
        use crate::quant::GgmlType::{Q2_0,IQ4NL,Q8_0};
        for cols in [2688usize,1856,3712] {
            for ty in [Q2_0,IQ4NL,Q8_0] {
                let mut data=vec![0u8;ty.row_bytes(cols as u64)*2];
                // Valid finite F16 block scale, nonzero codes. The tail is
                // intentionally nonzero and width is not a multiple of 256.
                for (i,b) in data.chunks_exact_mut(ty.block_bytes()).enumerate() {
                    b[..2].copy_from_slice(&half::f16::from_f32(0.5).to_bits().to_le_bytes());
                    for (j,v) in b[2..].iter_mut().enumerate() {*v=((i+j)%19+16) as u8;}
                }
                let t=Tensor{ty,cols,rows:2,data:&data,scale:1.};
                let x:Vec<_>=(0..cols).map(|i|if i%2==0{0.5}else{-0.5}).collect();
                let mut reference=[0.;2]; let mut fast=[0.;2];
                t.matvec(&x,&mut reference);
                crate::cpu_moe::matvec(&t,&x,&mut fast);
                for (a,b) in reference.into_iter().zip(fast) {
                    assert!(a.is_finite()&&b.is_finite()&&(a-b).abs()<0.02*(1.+a.abs()),"{ty:?} {cols}: {a} vs {b}");
                }
            }
        }
    }

}
