//! Measured, offline K/V precision and CUDA attention-dispatch qualification.
//! A fresh process owns each arm: no cache reuse, implicit backend fallback,
//! or ambient changes to the running server's precision.
use anyhow::{Context, bail, ensure};
use clap::{Args, ValueEnum};
use kitt_inference::{
    backend::Backend, cuda::Gpu, gguf::Gguf, gpu_model::GpuModel, model::Model, ops, reference,
    tokenizer::Tokenizer, xkv_layout::XkvProfile,
};
use serde::{Deserialize, Serialize};
use std::{
    fmt,
    fs::{self, File, OpenOptions},
    io::{BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
    process::Command,
    str::FromStr,
    time::Instant,
};

const MAX_TRACE: usize = 256 << 20;
const MAX_PROMPTS: usize = 8;
const MAX_TOKENS: usize = 64;
const MAX_PANEL_TOKENS: usize = 65_536;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Arm {
    k: &'static str,
    v: &'static str,
    attention: Attention,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Attention {
    Auto,
    Head,
    Grouped,
}

impl Attention {
    fn cutoff(self) -> String {
        match self {
            Self::Auto => kitt_inference::backend::ATT_GQA_MIN,
            Self::Head => i32::MAX,
            Self::Grouped => 0,
        }
        .to_string()
    }
    fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Head => "head",
            Self::Grouped => "grouped",
        }
    }
}
const BASE: Arm = Arm {
    k: "f16",
    v: "f16",
    attention: Attention::Auto,
};
fn modes(key: &str) -> Option<(&'static str, u32)> {
    ["f16", "q8", "q4", "q2", "turbo4", "turbo3", "turbo2", "q5"]
        .iter()
        .enumerate()
        .find(|&(_, &name)| name == key)
        .map(|(id, &name)| (name, id as u32))
}
impl FromStr for Arm {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let invalid = || {
            "candidate must be K:V[@auto|head|grouped] (f16/q8/q5/q4/q2/turbo4/turbo3/turbo2)"
                .to_string()
        };
        let (formats, attention) = s.split_once('@').unwrap_or((s, "auto"));
        let attention = match attention {
            "auto" => Attention::Auto,
            "head" => Attention::Head,
            "grouped" => Attention::Grouped,
            _ => return Err(invalid()),
        };
        let (k, v) = formats.split_once(':').ok_or_else(invalid)?;
        Ok(Self {
            k: modes(k).ok_or_else(invalid)?.0,
            v: modes(v).ok_or_else(invalid)?.0,
            attention,
        })
    }
}
impl fmt::Display for Arm {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(out, "{}:{}@{}", self.k, self.v, self.attention.name())
    }
}

/// Placement changes where K/V tensors reside; weights and precision remain fixed.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Placement { Gpu, Hybrid, Host }
impl Placement {
    fn host_layers(self, layers: usize) -> usize {
        match self { Self::Gpu => 0, Self::Hybrid => layers / 2, Self::Host => layers }
    }
    fn env(self, layers: usize) -> String {
        match self { Self::Gpu => String::new(), Self::Hybrid => (layers - self.host_layers(layers)).to_string(), Self::Host => "all".into() }
    }
}

#[derive(Args)]
pub(crate) struct Settings {
    /// Existing local dense Qwen3 GGUF (first shard for split checkpoints).
    #[arg(long)]
    model: PathBuf,
    /// Local JSON {"prompts":[[raw,ids],...],"max_tokens":N}. No network requests.
    #[arg(long)]
    panel: Option<PathBuf>,
    /// Compare GPU, half-host and all-host K/V at unchanged precision.
    #[arg(long)]
    placement: bool,
    /// Same K and V precision for placement qualification (never changes quality).
    #[arg(long, default_value = "f16", value_parser = ["f16", "q8"])]
    kv: String,
    /// Persist a qualified winner for the built-in placement panel.
    #[arg(long, requires = "placement")]
    persist: bool,
    #[arg(long, default_value_t = 0)]
    device: usize,
    #[arg(long, default_value_t = 4096)]
    ctx: usize,
    #[arg(long)]
    chunk: Option<usize>,
    #[arg(long, default_value_t = 128)]
    vram_margin_mib: usize,
    #[arg(long, default_value_t = 3)]
    reps: usize,
    /// Repeat K:V[@auto|head|grouped], up to eight. Default f16:q8, q8:f16, q8:q8.
    #[arg(long)]
    candidate: Vec<Arm>,
    /// Maximum full-vocabulary F16-to-candidate KL divergence, per measured position.
    #[arg(long, default_value_t = 0.01)]
    max_kl: f64,
    /// Maximum absolute raw logit delta at any compared position.
    #[arg(long, default_value_t = 0.5)]
    max_logit_error: f64,
    /// Largest acceptable prefill or decode slowdown per prompt (percentage).
    #[arg(long, default_value_t = 5.0)]
    max_slowdown_pct: f64,
    /// Time limit per cold process, in seconds.
    #[arg(long, default_value_t = 300)]
    timeout: u64,
}

impl Settings {
    fn chunk(&self) -> usize { self.chunk.unwrap_or_else(|| if self.placement { self.ctx.min(4096) } else { self.ctx.min(256) }) }
}
#[derive(Args)]
pub(crate) struct Probe {
    #[arg(long)]
    model: PathBuf,
    #[arg(long)]
    panel: PathBuf,
    #[arg(long)]
    arm: Arm,
    #[arg(long)]
    trace: PathBuf,
    #[arg(long)]
    baseline: bool,
    #[arg(long, value_enum)]
    placement: Option<Placement>,
    #[arg(long)]
    device: usize,
    #[arg(long)]
    ctx: usize,
    #[arg(long)]
    chunk: usize,
    #[arg(long)]
    vram_margin_mib: usize,
    #[arg(long)]
    reps: usize,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Panel {
    prompts: Vec<Vec<u32>>,
    max_tokens: usize,
}
impl Panel {
    fn load(path: &Path, ctx: usize, vocab: usize) -> anyhow::Result<Self> {
        let p: Self = serde_json::from_slice(&reference::read_bounded(File::open(path)?)?)?;
        p.validate(ctx, Some(vocab))?;
        Ok(p)
    }

    fn quick(ctx: usize, tok: &Tokenizer) -> anyhow::Result<Self> {
        ensure!((64..=32768).contains(&ctx), "placement calibration needs 64..32768 context tokens");
        // Two fixed natural-language raw token workloads, no external data or sampling.
        // Cap the long panel at 4096 tokens to keep the quick run bounded.
        let mut prompts = Vec::new();
        for (text, length) in [
            ("Inspect the source, locate the bug and explain the smallest safe change. ", (ctx / 8).clamp(16, 128)),
            ("The implementation processes a list of inputs and returns a deterministic result. Review each branch, compare the expected output and verify the tests. ", (ctx * 3 / 4).min(4096)),
        ] {
            let ids = tok.encode(text)?;
            ensure!(!ids.is_empty(), "empty built-in prompt");
            prompts.push(ids.into_iter().cycle().take(length).collect());
        }
        let panel = Self { prompts, max_tokens: 8 };
        panel.validate(ctx, Some(tok.vocab_size()))?;
        Ok(panel)
    }

    fn validate(&self, ctx: usize, vocab: Option<usize>) -> anyhow::Result<()> {
        ensure!(
            (2..=MAX_PROMPTS).contains(&self.prompts.len())
                && (2..=MAX_TOKENS).contains(&self.max_tokens),
            "panel needs 2–8 prompts and 2–64 generation tokens"
        );
        let mut total = 0usize;
        for (i, ids) in self.prompts.iter().enumerate() {
            ensure!(
                !ids.is_empty()
                    && ids
                        .len()
                        .checked_add(self.max_tokens)
                        .is_some_and(|n| n <= ctx)
                    && vocab.is_none_or(|v| ids.iter().all(|&t| (t as usize) < v)),
                "panel prompt {i} has invalid IDs or exceeds context"
            );
            ensure!(!self.prompts[..i].contains(ids), "duplicate panel prompts");
            total = total
                .checked_add(ids.len())
                .context("panel token count overflow")?;
            ensure!(total <= MAX_PANEL_TOKENS, "total panel input too long");
        }
        ensure!(
            vocab.is_none_or(|v| v > 0
                && v.checked_mul(4 * self.prompts.len() * self.max_tokens)
                    .is_some_and(|n| n <= MAX_TRACE)),
            "full-logit trace would exceed the 256 MiB cap"
        );
        Ok(())
    }
}
fn validate_shape(ctx: usize, chunk: usize, reps: usize, vram: usize, placement: bool) -> anyhow::Result<()> {
    let max_chunk = if placement { 4096 } else { 2048 };
    ensure!(
        (16..=32768).contains(&ctx)
            && (1..=max_chunk).contains(&chunk)
            && chunk <= ctx
            && (3..=7).contains(&reps)
            && (128..=65536).contains(&vram),
        "expected ctx=16..32768, chunk=1..min(ctx,{max_chunk}), reps=3..7, vram margin=128..65536 MiB"
    );
    Ok(())
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
struct Identity {
    sha256: String,
    gpu: String,
    sm: (i32, i32),
    uuid: Option<[u8; 16]>,
    total_vram: usize,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
struct Sample {
    tokens: usize,
    prefill_ms: f64,
    decode_ms: f64,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
struct Measurement {
    identity: Identity,
    arm: String,
    kv_bytes: usize,
    #[serde(default)]
    host_kv_bytes: usize,
    #[serde(default)]
    placement: Option<Placement>,
    rows: usize,
    token_mismatches: usize,
    max_abs_logit_error: f64,
    max_kl: f64,
    samples: Vec<Sample>,
}
fn drift(reference: &[f32], candidate: &[f32]) -> anyhow::Result<(f64, f64)> {
    ensure!(
        reference.len() == candidate.len() && !reference.is_empty(),
        "logit shape mismatch"
    );
    ensure!(
        reference.iter().chain(candidate).all(|x| x.is_finite()),
        "nonfinite logits"
    );
    let lse = |xs: &[f32]| {
        let max = f64::from(xs[ops::argmax(xs)]);
        max + xs
            .iter()
            .map(|&x| (f64::from(x) - max).exp())
            .sum::<f64>()
            .ln()
    };
    let (r_lse, c_lse) = (lse(reference), lse(candidate));
    let (mut max_delta, mut kl) = (0f64, 0f64);
    for (&r, &c) in reference.iter().zip(candidate) {
        let (r, c) = (f64::from(r), f64::from(c));
        max_delta = max_delta.max((r - c).abs());
        let log_p = r - r_lse;
        kl += log_p.exp() * (log_p - (c - c_lse));
    }
    Ok((max_delta, kl.max(0.)))
}
fn median(xs: &mut [f64]) -> f64 {
    xs.sort_by(f64::total_cmp);
    let mid = xs.len() / 2;
    if xs.len() % 2 == 0 {
        (xs[mid - 1] + xs[mid]) / 2.
    } else {
        xs[mid]
    }
}

enum TraceIo {
    Write(BufWriter<File>),
    Read(BufReader<File>),
}
struct Trace {
    io: TraceIo,
    bytes: Vec<u8>,
    reference: Vec<f32>,
}
impl Trace {
    fn new(io: TraceIo, vocab: usize) -> Self {
        Self {
            io,
            bytes: vec![0; vocab * 4],
            reference: vec![0.; vocab],
        }
    }

    fn score(
        &mut self,
        logits: &[f32],
        gpu_id: Option<u32>,
        m: &mut Measurement,
    ) -> anyhow::Result<u32> {
        ensure!(
            logits.len() == self.reference.len() && logits.iter().all(|v| v.is_finite()),
            "invalid native logits"
        );
        let (delta, kl) = match &mut self.io {
            TraceIo::Write(w) => {
                self.reference.copy_from_slice(logits);
                for (p, v) in self.bytes.chunks_exact_mut(4).zip(logits) {
                    p.copy_from_slice(&v.to_le_bytes());
                }
                w.write_all(&self.bytes)?;
                (0., 0.)
            }
            TraceIo::Read(r) => {
                r.read_exact(&mut self.bytes)?;
                for (p, v) in self.bytes.chunks_exact(4).zip(&mut self.reference) {
                    *v = f32::from_le_bytes([p[0], p[1], p[2], p[3]]);
                }
                drift(&self.reference, logits)?
            }
        };
        let expected = ops::argmax(&self.reference) as u32;
        m.rows += 1;
        m.token_mismatches += usize::from(
            ops::argmax(logits) as u32 != expected || gpu_id.is_some_and(|id| id != expected),
        );
        m.max_abs_logit_error = m.max_abs_logit_error.max(delta);
        m.max_kl = m.max_kl.max(kl);
        Ok(expected)
    }

    fn continuation(
        &mut self,
        prefill: Vec<f32>,
        max_tokens: usize,
        eos: &[u32],
        mut step: impl FnMut(u32) -> anyhow::Result<(u32, Vec<f32>)>,
        m: &mut Measurement,
    ) -> anyhow::Result<Vec<u32>> {
        let (mut gpu_id, mut logits) = (None, prefill);
        let mut output = Vec::new();
        for i in 0..max_tokens {
            let expected = self.score(&logits, gpu_id, m)?;
            output.push(expected);
            if eos.contains(&expected) || i + 1 == max_tokens {
                break;
            }
            // Continue on the existing prefill cache; both arms score identical raw prefixes.
            let (id, row) = step(expected)?;
            gpu_id = Some(id);
            logits = row;
        }
        Ok(output)
    }

    fn finish(self) -> anyhow::Result<()> {
        match self.io {
            TraceIo::Write(mut w) => w.flush()?,
            TraceIo::Read(mut r) => {
                ensure!(r.read(&mut [0])? == 0, "trailing F16 trace data");
            }
        }
        Ok(())
    }
}

pub(crate) fn probe(p: Probe) -> anyhow::Result<()> {
    if p.placement.is_some() && let Some(n) = super::physical_cores() { super::global_pool(n); }
    validate_shape(p.ctx, p.chunk, p.reps, p.vram_margin_mib, p.placement.is_some())?;
    if p.placement.is_none() {
        ensure!(p.baseline == (p.arm == BASE), "F16 baseline must be the only precision trace writer");
    } else {
        ensure!(p.arm.k == p.arm.v && matches!(p.arm.k, "f16" | "q8") && p.arm.attention == Attention::Auto,
            "placement needs equal supported K/V formats and default attention dispatch");
    }
    // Never let a caller's ambient settings make the written trace look like a different arm.
    let expected = (
        modes(p.arm.k).context("unknown K")?.1,
        modes(p.arm.v).context("unknown V")?.1,
    );
    ensure!(
        (
            kitt_inference::cuda::kv_k_mode(),
            kitt_inference::cuda::kv_v_mode()
        ) == expected
            && kitt_inference::backend::att_gqa_min().to_string() == p.arm.attention.cutoff(),
        "probe arm environment mismatch"
    );
    // Ask the actual driver for the architecture; backend fallback is never allowed.
    let gpu = Gpu::new(p.device).context("CUDA required for K/V calibration")?;
    let sm = gpu.ctx.compute_capability()?;
    ensure!(
        p.arm.attention != Attention::Grouped || sm >= (7, 5),
        "explicit grouped dispatch is qualified only on CUDA SM 7.5 or newer"
    );
    let gguf = Gguf::open(&p.model)?;
    let model = Model::load(&gguf)?;
    let profile = XkvProfile::for_model(&model)
        .context("precision qualification requires plain dense Qwen3")?;
    ensure!(
        p.arm.attention != Attention::Grouped || model.cfg.n_head > model.cfg.n_head_kv,
        "explicit grouped dispatch requires a model with grouped-query attention"
    );
    ensure!(
        ![p.arm.k, p.arm.v].iter().any(|m| m.starts_with("turbo")) || profile.head_dim % 128 == 0,
        "Turbo KV requires a head dimension divisible by 128"
    );
    let tok = Tokenizer::from_gguf(&gguf)?;
    let vocab = tok.vocab_size();
    ensure!(
        vocab == profile.vocab_size,
        "model and tokenizer disagree on vocabulary"
    );
    let eos = tok.eos_ids();
    let panel = Panel::load(&p.panel, p.ctx, vocab)?;
    let identity = Identity {
        sha256: profile.checkpoint_sha256,
        gpu: gpu.device(),
        sm,
        uuid: kitt_inference::cuda::device_uuids()
            .get(p.device)
            .copied()
            .flatten(),
        total_vram: gpu.mem_info()?.1,
    };
    if let Some(place) = p.placement {
        ensure!(profile.n_layer >= 2, "placement qualification requires at least two layers");
        // The parent fixes the placement in the child environment before any
        // CUDA or Rayon thread exists; do not mutate process-global settings.
        ensure!(std::env::var("STRATA_KV_HOST").ok().as_deref() == Some(place.env(profile.n_layer).as_str()),
            "probe placement environment mismatch");
    }
    kitt_inference::backend::set_margin_floor(true);
    let mut g = GpuModel::load(
        &model,
        Box::new(gpu),
        p.ctx,
        p.chunk,
        p.vram_margin_mib << 20,
        0,
    )?;
    ensure!(
        g.gpu.cache_layout_modes() == Some(expected),
        "backend did not install requested K/V formats"
    );
    if p.placement.is_some() {
        ensure!(g.ctx() == p.ctx && g.pf_chunk() == p.chunk, "placement probe changed context or prefill chunk");
    }
    let io = if p.baseline {
        TraceIo::Write(BufWriter::new(private_file(&p.trace)?))
    } else {
        ensure!(
            fs::metadata(&p.trace)?.len() <= MAX_TRACE as u64,
            "reference trace too large"
        );
        TraceIo::Read(BufReader::new(File::open(&p.trace)?))
    };
    let mut trace = Trace::new(io, vocab);
    let mut m = Measurement {
        identity,
        arm: p.arm.to_string(),
        kv_bytes: 0,
        host_kv_bytes: 0, placement: p.placement,
        rows: 0,
        token_mismatches: 0,
        max_abs_logit_error: 0.,
        max_kl: 0.,
        samples: Vec::new(),
    };
    for prompt in &panel.prompts {
        // Measure logits from the exact prefill and greedy forward used by the timed path.
        // Logit transfer and trace I/O are kept out of the timing samples.
        g.reset()?;
        let prefill = g.prefill(prompt)?;
        let output = trace.continuation(
            prefill,
            panel.max_tokens,
            &eos,
            |id| g.step_greedy_with_logits(id),
            &mut m,
        )?;
        ensure!(
            !g.slot_shifted(0),
            "a calibration arm changed the context window"
        );

        // Precision qualification also checks serial prefill. Placement keeps precision
        // unchanged and verifies the exact batched-prefill/scalar-decode path above;
        // serializing thousands of prompt tokens would defeat the quick panel.
        if p.placement.is_none() {
            g.reset()?;
            let mut logits = Vec::new();
            for &t in prompt {
                logits = g.step(t)?;
            }
            for (i, &expected) in output.iter().enumerate() {
                ensure!(
                    logits.len() == vocab && logits.iter().all(|v| v.is_finite()),
                    "invalid serial logits"
                );
                m.token_mismatches += usize::from(ops::argmax(&logits) as u32 != expected);
                if i + 1 < output.len() {
                    logits = g.step(expected)?;
                }
            }
            ensure!(
                !g.slot_shifted(0),
                "a calibration arm changed the context window"
            );
        }
        // Warm the dispatch/graph once, then independently time batched prefill
        // and the real scalar GPU greedy path, not logit transfer or tracing.
        let (mut prefill, mut decode) = (Vec::new(), Vec::new());
        for rep in 0..=p.reps {
            g.reset()?;
            g.gpu.sync()?;
            let start = Instant::now();
            let logits = g.prefill(prompt)?;
            g.gpu.sync()?;
            let pp = start.elapsed().as_secs_f64() * 1e3;
            ensure!(
                logits.len() == vocab && logits.iter().all(|v| v.is_finite()),
                "invalid prefill logits"
            );
            m.token_mismatches += usize::from(ops::argmax(&logits) as u32 != output[0]);
            let start = Instant::now();
            for pair in output.windows(2) {
                m.token_mismatches += usize::from(g.step_greedy(pair[0])? != pair[1]);
            }
            g.gpu.sync()?;
            let tg = start.elapsed().as_secs_f64() * 1e3;
            if rep > 0 {
                prefill.push(pp);
                decode.push(tg);
            }
        }
        ensure!(
            !g.slot_shifted(0),
            "a calibration arm changed the context window"
        );
        if let Some(place) = p.placement {
            let (vram, host) = g.placement_calibration_kv_bytes(place.host_layers(profile.n_layer))?;
            m.host_kv_bytes = m.host_kv_bytes.max(host);
            m.kv_bytes = m.kv_bytes.max(vram.checked_add(host).context("KV size overflow")?);
        } else {
            m.kv_bytes = m.kv_bytes.max(g.contiguous_calibration_kv_bytes()?);
        }
        m.samples.push(Sample {
            tokens: output.len(),
            prefill_ms: median(&mut prefill),
            decode_ms: median(&mut decode),
        });
    }
    trace.finish()?;
    println!("{}", serde_json::to_string(&m)?);
    Ok(())
}

fn private_file(path: &Path) -> std::io::Result<File> {
    let mut opts = OpenOptions::new();
    opts.create_new(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    opts.open(path)
}

struct Scratch(PathBuf);
impl Scratch {
    fn new() -> anyhow::Result<Self> {
        let mut id = [0u8; 16];
        getrandom::getrandom(&mut id)
            .map_err(|err| anyhow::anyhow!("scratch random source: {err}"))?;
        let path = std::env::temp_dir().join(format!("kitt-kv-{:032x}", u128::from_le_bytes(id)));
        let mut dir = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            dir.mode(0o700);
        }
        dir.create(&path)?;
        Ok(Self(path))
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn measure(s: &Settings, arm: Arm, dir: &Path, id: usize, placement: Option<(Placement, usize)>, baseline: bool) -> anyhow::Result<Measurement> {
    let mut c = Command::new(std::env::current_exe()?);
    c.arg("kv-probe")
        .arg("--model")
        .arg(&s.model)
        .arg("--panel")
        .arg(dir.join("panel.json"))
        .arg("--trace")
        .arg(dir.join("reference.bin"))
        .args(["--arm", &arm.to_string()])
        .args([
            "--device",
            &s.device.to_string(),
            "--ctx",
            &s.ctx.to_string(),
            "--chunk",
            &s.chunk().to_string(),
            "--vram-margin-mib",
            &s.vram_margin_mib.to_string(),
            "--reps",
            &s.reps.to_string(),
        ]);
    if baseline { c.arg("--baseline"); }
    if let Some((place, _)) = placement {
        c.args(["--placement", match place { Placement::Gpu => "gpu", Placement::Hybrid => "hybrid", Placement::Host => "host" }]);
    }
    c.env("STRATA_KV_K", arm.k)
        .env("STRATA_KV_V", arm.v)
        .env("STRATA_ATT_GQA_MIN", arm.attention.cutoff())
        .env("STRATA_FIXED_EXPERTS", "1")
        .env_remove("STRATA_KV")
        .env_remove("STRATA_KV_Q8")
        .env("STRATA_KV_HOST", placement.map_or_else(String::new, |(place, layers)| place.env(layers)))
        .env_remove("STRATA_KV_WINDOW")
        .env_remove("STRATA_KV_GROW_MOE")
        .env_remove("KITT_CUDA_PAGED_KV")
        .env_remove("STRATA_SPEC_SNAP")
        .env_remove("STRATA_PLE")
        .env_remove("STRATA_LLAMA_NUMERICS")
        .env_remove("STRATA_HA_MAILBOX");
    let out = super::run_capped(c, s.timeout, dir, id)?;
    if !out.status.success() {
        // Logs in the private child may contain filenames, but always stay local.
        bail!(
            "{}: {}",
            arm,
            super::bench_failure(
                &format!("{}\n{}", out.stdout, out.stderr),
                &out.status.to_string()
            )
        );
    }
    serde_json::from_str(&out.stdout).context("invalid KV probe report")
}

fn gate(base: &Measurement, candidate: &Measurement, s: &Settings) -> Result<f64, &'static str> {
    if candidate.identity != base.identity
        || candidate.rows != base.rows
        || candidate.samples.len() != base.samples.len()
    {
        return Err("unmatched checkpoint, device or workload");
    }
    if candidate.token_mismatches > 0 {
        return Err("raw token parity failed");
    }
    if !candidate.max_abs_logit_error.is_finite()
        || !candidate.max_kl.is_finite()
        || candidate.max_abs_logit_error < 0.
        || candidate.max_kl < 0.
        || candidate.max_abs_logit_error > s.max_logit_error
        || candidate.max_kl > s.max_kl
    {
        return Err("full-logit drift exceeds tolerance");
    }
    if candidate.kv_bytes == 0 || candidate.kv_bytes > base.kv_bytes {
        return Err("allocated KV memory regressed");
    }
    let mut relative = Vec::new();
    let allowance = 1. + s.max_slowdown_pct / 100.;
    for (b, c) in base.samples.iter().zip(&candidate.samples) {
        if b.tokens != c.tokens || b.tokens < 2 {
            return Err("unmatched or too-short decode");
        }
        for (reference, measured) in [(b.prefill_ms, c.prefill_ms), (b.decode_ms, c.decode_ms)] {
            if !reference.is_finite() || !measured.is_finite() || reference <= 0. || measured <= 0.
            {
                return Err("invalid timing");
            }
            if measured > reference * allowance {
                return Err("latency regressed on a workload");
            }
        }
        relative.push((c.prefill_ms + c.decode_ms) / (b.prefill_ms + b.decode_ms));
    }
    let ratio = median(&mut relative);
    if candidate.kv_bytes == base.kv_bytes && ratio > 0.95 {
        return Err("no measured memory saving or 5% latency improvement");
    }
    Ok(ratio)
}

// Keep placement results independent of the existing chunk/spec calibration profile.
const PLACEMENT_PANEL: &str = "quick-placement/1";
#[derive(Serialize, Deserialize)]
struct PlacementProfile {
    schema: String,
    engine_version: String,
    build_revision: Option<String>,
    identity: Identity,
    cpu: String,
    ctx: usize,
    chunk: usize,
    margin: usize,
    kv: String,
    panel: String,
    panel_sha256: String,
    winner: Placement,
    host_layers: usize,
    thresholds: [f64; 3],
    gpu_baseline_unavailable: bool,
    measurements: Vec<Measurement>,
}

fn cpu_identity() -> String {
    #[cfg(target_os = "linux")]
    let name = fs::read_to_string("/proc/cpuinfo").ok().and_then(|v| v.lines()
        .find_map(|line| line.strip_prefix("model name").and_then(|r| r.split_once(':')).map(|(_, name)| name.trim().to_string())));
    #[cfg(not(target_os = "linux"))]
    let name = std::env::var("PROCESSOR_IDENTIFIER").ok();
    format!("{}|{}|{}|workers={}|avx2={}", std::env::consts::ARCH, name.unwrap_or_default(),
        std::thread::available_parallelism().map_or(0, |v| v.get()), rayon::current_num_threads(), cfg!(target_feature = "avx2"))
}

/// Do not transfer results to custom kernel, host-attention, window, or
/// speculation settings. K/V format variables are resolved separately.
fn placement_environment_supported() -> bool {
    !std::env::vars_os().any(|(name, _)| {
        let name = name.to_string_lossy();
        name.starts_with("STRATA_") && !matches!(name.as_ref(), "STRATA_KV" | "STRATA_KV_K" | "STRATA_KV_V" | "STRATA_KV_Q8" | "STRATA_FIXED_EXPERTS")
        || matches!(name.as_ref(), "KITT_CUDA_PAGED_KV" | "KITT_INFERENCE_NVRTC_OPTS" | "KITT_CPU_IQ4XS_PACKED")
    })
}

fn placement_profile_path(model: &Path, device: usize, ctx: usize, chunk: usize, margin: usize, kv: &str) -> PathBuf {
    let canonical = fs::canonicalize(model).unwrap_or_else(|_| model.to_owned());
    let hash = kitt_inference::gguf::fnv1a64(canonical.as_os_str().as_encoded_bytes());
    kitt_inference::expert_cache::cache_dir().join(format!(
        "kitt-kv-placement-{hash:016x}-dev{device}-{ctx}-{chunk}-{margin}-{kv}.json"))
}

fn digest(bytes: &[u8]) -> String {
    let mut h = kitt_inference::identity::Sha256::new();
    h.update(bytes);
    h.finish_hex()
}

fn profile_matches(p: &PlacementProfile, gpu_name: &str, uuid: Option<[u8; 16]>,
    total_vram: usize, cpu: &str, ctx: usize, chunk: usize, margin: usize, kv: &str) -> bool {
    p.schema == "kitt-kv-placement/1" && p.panel == PLACEMENT_PANEL
        && p.engine_version == env!("CARGO_PKG_VERSION")
        && p.build_revision.as_deref() == option_env!("KITT_INFERENCE_BUILD_REVISION")
        && uuid.is_some() && p.identity.uuid == uuid && p.identity.gpu == gpu_name
        && p.identity.total_vram == total_vram && p.cpu == cpu
        && (p.ctx, p.chunk, p.margin, p.kv.as_str()) == (ctx, chunk, margin, kv)
}

/// Read a previously qualified local profile only on an exact matching shape.
/// No disk/weight hashing without an existing profile. Explicit placement
/// and the existing calibration rollback variable always win.
pub(crate) fn recommended_host_layers(model: &Path, m: &Model<'_>, gpu: &dyn Backend,
    device: usize, ctx: usize, chunk: usize, margin: usize) -> Option<usize> {
    if gpu.name() != "cuda" || std::env::var_os("STRATA_KV_HOST").is_some()
        || std::env::var("KITT_INFERENCE_IGNORE_CALIBRATION").as_deref() == Ok("1")
        || !placement_environment_supported() { return None; }
    let kv = match gpu.cache_layout_modes()? { (0, 0) => "f16", (1, 1) => "q8", _ => return None };
    let path = placement_profile_path(model, device, ctx, chunk, margin, kv);
    let file = File::open(path).ok()?;
    // Bound the read before deserializing a local cache record.
    let mut bytes = Vec::new();
    file.take(16_385).read_to_end(&mut bytes).ok()?;
    if bytes.len() > 16_384 { return None; }
    let p: PlacementProfile = serde_json::from_slice(&bytes).ok()?;
    // A GPU winner changes nothing; never hash checkpoint weights for a no-op.
    if p.winner == Placement::Gpu || p.host_layers == 0 { return None; }
    let uuid = kitt_inference::cuda::device_uuids().get(device).copied().flatten();
    if !profile_matches(&p, &gpu.device(), uuid, gpu.mem_info().ok()?.1, &cpu_identity(), ctx, chunk, margin, kv) {
        return None;
    }
    let profile = XkvProfile::for_model(m).ok()?;
    if profile.checkpoint_sha256 != p.identity.sha256
        || p.host_layers != p.winner.host_layers(profile.n_layer) { return None; }
    let panel = Panel::quick(ctx, &Tokenizer::from_gguf(m.w.g).ok()?).ok()?;
    if digest(&serde_json::to_vec(&panel).ok()?) != p.panel_sha256 { return None; }
    let [max_kl, max_logit_error, max_slowdown_pct] = p.thresholds;
    if !(0. ..=0.01).contains(&max_kl) || !(0. ..=0.5).contains(&max_logit_error)
        || !(0. ..=5.).contains(&max_slowdown_pct) { return None; }
    let policy = Settings { model: model.to_owned(), panel: None, placement: true, kv: kv.into(), persist: false,
        device, ctx, chunk: Some(chunk), vram_margin_mib: margin >> 20, reps: 3, candidate: vec![],
        max_kl, max_logit_error, max_slowdown_pct, timeout: 300 };
    let valid_evidence = match p.measurements.as_slice() {
        [base, hybrid, host] if !p.gpu_baseline_unavailable =>
            base.identity == p.identity && base.placement == Some(Placement::Gpu)
                && hybrid.placement == Some(Placement::Hybrid) && host.placement == Some(Placement::Host)
                && placement_comparable(base, hybrid, &policy) && placement_comparable(base, host, &policy)
                && placement_choice(base, Some(hybrid), Some(host), &policy) == p.winner,
        [base, host] if p.gpu_baseline_unavailable =>
            base.identity == p.identity && base.placement == Some(Placement::Hybrid)
                && host.placement == Some(Placement::Host) && placement_comparable(base, host, &policy)
                && p.winner == Placement::Host && placement_choice(base, None, Some(host), &policy) == Placement::Host,
        _ => false,
    };
    valid_evidence.then_some(p.host_layers)
}

fn baseline_valid(base: &Measurement) -> bool {
    base.token_mismatches == 0 && base.rows > 0 && base.kv_bytes > 0 &&
        !base.samples.is_empty() && base.samples.iter().all(|p| p.tokens >= 2
        && [p.prefill_ms, p.decode_ms].into_iter().all(|v| v.is_finite() && v > 0.))
}

/// Placement must preserve the exact allocation size and raw IDs. Never
/// trade speed for a hidden quality loss or choose 100% by fewer VRAM bytes.
fn placement_gate(base: &Measurement, candidate: &Measurement, s: &Settings) -> Result<f64, &'static str> {
    if !baseline_valid(base) || candidate.kv_bytes != base.kv_bytes || candidate.arm != base.arm
        || candidate.placement == base.placement || candidate.placement.is_none()
        || !placement_bytes_match(base) || !placement_bytes_match(candidate) {
        return Err("unmatched placement or allocation");
    }
    let ratio = gate(base, candidate, s)?;
    for (b, c) in base.samples.iter().zip(&candidate.samples) {
        if c.prefill_ms + c.decode_ms > (b.prefill_ms + b.decode_ms) * 0.95 {
            return Err("not at least 5% faster on every workload");
        }
    }
    Ok(ratio)
}

fn placement_bytes_match(m: &Measurement) -> bool {
    match m.placement {
        Some(Placement::Gpu) => m.host_kv_bytes == 0,
        Some(Placement::Hybrid) => m.host_kv_bytes > 0 && m.host_kv_bytes < m.kv_bytes,
        Some(Placement::Host) => m.host_kv_bytes == m.kv_bytes,
        None => false,
    }
}
fn placement_comparable(base: &Measurement, m: &Measurement, s: &Settings) -> bool {
    baseline_valid(base) && placement_bytes_match(base) && placement_bytes_match(m)
        && m.identity == base.identity && m.arm == base.arm
        && m.rows == base.rows && m.kv_bytes == base.kv_bytes
        && baseline_valid(m) && (0. ..=s.max_kl).contains(&m.max_kl)
        && (0. ..=s.max_logit_error).contains(&m.max_abs_logit_error)
        && m.samples.len() == base.samples.len()
        && m.samples.iter().zip(&base.samples).all(|(a,b)| a.tokens == b.tokens)
}
fn placement_choice(base: &Measurement, hybrid: Option<&Measurement>, host: Option<&Measurement>, s: &Settings) -> Placement {
    let hybrid_faster = hybrid.is_some_and(|m| placement_gate(base, m, s).is_ok());
    let full_faster = host.is_some_and(|m| placement_gate(base, m, s).is_ok()
        && (base.placement == Some(Placement::Hybrid) || hybrid.is_some_and(|h|
            placement_comparable(base, h, s) && placement_gate(h, m, s).is_ok())));
    if full_faster { Placement::Host }
    else if hybrid_faster || base.placement == Some(Placement::Hybrid) { Placement::Hybrid }
    else { Placement::Gpu }
}

fn run_placement(s: &Settings) -> anyhow::Result<()> {
    ensure!(s.candidate.is_empty(), "--candidate changes precision/dispatch; not allowed with --placement");
    ensure!(placement_environment_supported(), "placement calibration requires default kernel/host-attention settings");
    ensure!(!s.persist || (s.panel.is_none() && s.max_kl <= 0.01 && s.max_logit_error <= 0.5
        && s.max_slowdown_pct <= 5.), "--persist requires the built-in panel and strict default-or-tighter thresholds");
    if let Some(n) = super::physical_cores() { super::global_pool(n); }
    let (kv, _) = modes(&s.kv).context("invalid KV format")?;
    let arm = Arm { k: kv, v: kv, attention: Attention::Auto };
    // Generate once from the exact local tokenizer; each fresh process reads
    // identical raw IDs, no server, model downloads or prompt-cache reuse.
    let layers;
    let raw = {
        let gguf = Gguf::open(&s.model)?;
        layers = gguf.get("qwen3.block_count")?.as_u64().context("dense Qwen3 layer count")? as usize;
        ensure!(layers >= 2, "placement qualification requires at least two layers");
        if let Some(path) = &s.panel {
            reference::read_bounded(File::open(path)?)?
        } else {
            let tok = Tokenizer::from_gguf(&gguf)?;
            serde_json::to_vec(&Panel::quick(s.ctx, &tok)?)?
        }
    };
    let panel: Panel = serde_json::from_slice(&raw)?;
    panel.validate(s.ctx, None)?;
    let work = Scratch::new()?;
    private_file(&work.0.join("panel.json"))?.write_all(&raw)?;

    let mut gpu_failure = None;
    let baseline = match measure(s, arm, &work.0, 0, Some((Placement::Gpu, layers)), true) {
        Ok(m) => m,
        Err(err) if super::vram_short(&err) => {
            gpu_failure = Some(format!("{err:#}"));
            // No GPU trace exists to make a quality or speed claim against.
            let trace = work.0.join("reference.bin");
            if trace.exists() { fs::remove_file(&trace)?; }
            match measure(s, arm, &work.0, 1, Some((Placement::Hybrid, layers)), true) {
                Ok(m) => m,
                Err(hybrid_error) if super::vram_short(&hybrid_error) => {
                    if trace.exists() { fs::remove_file(&trace)?; }
                    let host = measure(s, arm, &work.0, 2, Some((Placement::Host, layers)), true)
                        .context("GPU and half-host KV did not fit; full-host probe also failed")?;
                    ensure!(baseline_valid(&host), "all-host-only probe failed its own parity/timing check");
                    println!("{}", serde_json::to_string_pretty(&serde_json::json!({
                        "schema":"kitt-kv-placement/1", "engine_version":env!("CARGO_PKG_VERSION"),
                        "backend":"cuda", "device":s.device, "ctx":s.ctx, "chunk":s.chunk(), "kv":kv, "reps":s.reps,
                        "workload":{"panel_sha256":digest(&raw),"prompt_lengths":panel.prompts.iter().map(Vec::len).collect::<Vec<_>>(),
                            "max_tokens":panel.max_tokens},
                        "gpu_baseline_failure":gpu_failure, "hybrid_baseline_failure":format!("{hybrid_error:#}"),
                        "host_probe":host, "qualification":"fit_only", "recommendation":null,
                        "reason":"no comparable GPU or half-host reference; no speed or cross-placement parity claim",
                        "profile":null
                    }))?);
                    return Ok(());
                },
                Err(err) => return Err(err).context("full GPU KV did not fit, and half-host reference failed"),
            }
        },
        Err(err) => return Err(err).context("full GPU KV reference failed"),
    };
    ensure!(baseline_valid(&baseline), "reference parity or timing failed");
    let mut reports = Vec::new();
    let hybrid = if baseline.placement == Some(Placement::Gpu) {
        match measure(s, arm, &work.0, 2, Some((Placement::Hybrid, layers)), false) {
            Ok(m) => Some(m),
            Err(err) => {
                reports.push(serde_json::json!({"placement":"hybrid","eligible":false,"reason":format!("{err:#}")}));
                None
            }
        }
    } else { None };
    let host = match measure(s, arm, &work.0, 3, Some((Placement::Host, layers)), false) {
        Ok(m) => Some(m),
        Err(err) => {
            reports.push(serde_json::json!({"placement":"host","eligible":false,"reason":format!("{err:#}")}));
            None
        }
    };
    let hybrid_ok = hybrid.as_ref().map(|m| placement_gate(&baseline, m, s));
    let host_ok = host.as_ref().map(|m| placement_gate(&baseline, m, s));
    // Full host must outrun both measured alternatives. A hybrid-only reference
    // gives a recovery recommendation, not a verified speed win over GPU.
    let winner = placement_choice(&baseline, hybrid.as_ref(), host.as_ref(), s);
    let host_selection_reason = if winner == Placement::Host { "qualified speed win" }
        else if host.is_none() { "host probe failed" }
        else if let Some(Err(reason)) = host_ok { reason }
        else if hybrid.is_none() && baseline.placement == Some(Placement::Gpu) { "no comparable hybrid reference" }
        else { "host did not exceed the comparable hybrid's performance/parity gate" };
    for (m, gate_result) in [(&hybrid, &hybrid_ok), (&host, &host_ok)] {
        if let (Some(m), Some(result)) = (m, gate_result) {
            reports.push(serde_json::json!({"measurement":m, "eligible":result.is_ok(), "median_relative_latency":result.as_ref().ok(),
                "reason":result.as_ref().err()}));
        }
    }
    let mut saved: Option<PathBuf> = None;
    // If GPU KV failed specifically for VRAM, a measured win over the
    // feasible hybrid baseline is sufficient; record the weaker comparison.
    // Never publish a mere fit result or an incomplete/invalid comparison.
    let qualified_measurements = match (gpu_failure.is_some(), hybrid.as_ref(), host.as_ref()) {
        (false, Some(h), Some(a)) if placement_comparable(&baseline, h, s) && placement_comparable(&baseline, a, s) =>
            Some(vec![baseline.clone(), h.clone(), a.clone()]),
        (true, None, Some(a)) if winner == Placement::Host && placement_comparable(&baseline, a, s) =>
            Some(vec![baseline.clone(), a.clone()]),
        _ => None,
    };
    if s.persist && baseline.identity.uuid.is_some() && let Some(measurements) = qualified_measurements {
        let path = placement_profile_path(&s.model, s.device, s.ctx, s.chunk(), s.vram_margin_mib << 20, kv);
        let profile = PlacementProfile {
            schema: "kitt-kv-placement/1".into(), engine_version: env!("CARGO_PKG_VERSION").into(),
            build_revision: option_env!("KITT_INFERENCE_BUILD_REVISION").map(str::to_owned),
            identity: baseline.identity.clone(), cpu: cpu_identity(), ctx: s.ctx, chunk: s.chunk(),
            margin: s.vram_margin_mib << 20, kv: kv.into(), panel: PLACEMENT_PANEL.into(),
            panel_sha256: digest(&raw), winner, host_layers: winner.host_layers(layers),
            thresholds: [s.max_kl, s.max_logit_error, s.max_slowdown_pct],
            gpu_baseline_unavailable: gpu_failure.is_some(), measurements,
        };
        fs::create_dir_all(path.parent().context("profile parent")?)?;
        super::commit_calibration(&path, &serde_json::to_value(profile)?)?;
        saved = Some(path);
    }
    // Keep diagnostics explicit, including GPU allocation failure and the
    // actual logical K/V bytes in each placement. Weights remain on the GPU.
    println!("{}", serde_json::to_string_pretty(&serde_json::json!({
        "schema":"kitt-kv-placement/1", "engine_version":env!("CARGO_PKG_VERSION"),
        "backend":"cuda", "device":s.device, "ctx":s.ctx, "chunk":s.chunk(), "kv":kv, "reps":s.reps,
        "workload":{"panel_sha256":digest(&raw), "prompt_lengths":panel.prompts.iter().map(Vec::len).collect::<Vec<_>>(), "max_tokens":panel.max_tokens},
        "gpu_baseline_failure":gpu_failure, "baseline":baseline, "candidates":reports,
        "recommendation":winner, "host_layers":winner.host_layers(layers),
        "host_selection_reason":host_selection_reason,
        "full_gpu_speed_comparison":gpu_failure.is_none(), "profile":saved
    }))?);
    Ok(())
}

pub(crate) fn run(s: Settings) -> anyhow::Result<()> {
    validate_shape(s.ctx, s.chunk(), s.reps, s.vram_margin_mib, s.placement)?;
    ensure!(
        (1..=900).contains(&s.timeout)
            && (0. ..=1.).contains(&s.max_kl)
            && (0. ..=10.).contains(&s.max_logit_error)
            && (0. ..=20.).contains(&s.max_slowdown_pct),
        "invalid calibration bounds"
    );
    if s.placement { return run_placement(&s); }
    ensure!(s.kv == "f16", "--kv is only used with --placement");
    let mut candidates = if s.candidate.is_empty() {
        [("f16", "q8"), ("q8", "f16"), ("q8", "q8")]
            .into_iter()
            .map(|(k, v)| Arm {
                k,
                v,
                attention: Attention::Auto,
            })
            .collect()
    } else {
        s.candidate.clone()
    };
    ensure!(
        (1..=8).contains(&candidates.len()),
        "expected 1–8 distinct candidates"
    );
    ensure!(
        !candidates.contains(&BASE),
        "the f16:f16@auto baseline is measured automatically"
    );
    candidates.sort_by_key(|arm| arm.to_string());
    ensure!(
        !candidates.windows(2).any(|p| p[0] == p[1]),
        "duplicate candidate"
    );
    let raw = reference::read_bounded(File::open(s.panel.as_ref().context("--panel is required for precision calibration")?)?)?;
    let panel: Panel = serde_json::from_slice(&raw)?;
    panel.validate(s.ctx, None)?;
    let work = Scratch::new()?;
    private_file(&work.0.join("panel.json"))?.write_all(&raw)?;
    let baseline =
        measure(&s, BASE, &work.0, 0, None, true).context("independent cold f16 reference failed")?;
    ensure!(
        baseline.token_mismatches == 0
            && baseline.rows > 0
            && baseline.kv_bytes > 0
            && baseline.samples.iter().all(|p| p.tokens >= 2),
        "f16 batch/serial parity failed or some prompts ended before two decoded tokens"
    );
    let mut winner: Option<(usize, f64, Arm)> = None;
    let mut reports = Vec::new();
    for (i, arm) in candidates.into_iter().enumerate() {
        match measure(&s, arm, &work.0, i + 1, None, false) {
            Ok(m) => match gate(&baseline, &m, &s) {
                Ok(ratio) => {
                    if winner.is_none_or(|(b, r, _)| m.kv_bytes < b || m.kv_bytes == b && ratio < r)
                    {
                        winner = Some((m.kv_bytes, ratio, arm));
                    }
                    reports.push(serde_json::json!({"measurement":m,"eligible":true,"median_relative_latency":ratio}));
                }
                Err(reason) => reports
                    .push(serde_json::json!({"measurement":m,"eligible":false,"reason":reason})),
            },
            Err(err) => {
                kitt_inference::say!("calibrate-kv candidate {} failed: {err:#}", arm);
                reports.push(serde_json::json!({"arm":arm.to_string(),"eligible":false,"reason":"native probe failed"}));
            }
        }
    }
    let recommended = winner.map(|(_, _, a)| {
        serde_json::json!({"k":a.k,"v":a.v,"attention":a.attention.name(),
        "strata_att_gqa_min":a.attention.cutoff()})
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({"schema":"kitt-kv-calibration/1",
        "engine_version":env!("CARGO_PKG_VERSION"),"backend":"cuda","device":s.device,"ctx":s.ctx,"chunk":s.chunk(),
        "reps":s.reps,"thresholds":{"max_abs_logit_error":s.max_logit_error,"max_kl":s.max_kl,"max_slowdown_pct":s.max_slowdown_pct},
        "baseline":baseline,"candidates":reports,"recommendation":recommended,"applied":false}))?
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    fn settings() -> Settings {
        Settings {
            model: "unused.gguf".into(),
            panel: Some("unused.json".into()),
            placement: false, kv: "f16".into(), persist: false,
            device: 0,
            ctx: 4096,
            chunk: Some(256),
            vram_margin_mib: 128,
            reps: 3,
            candidate: vec![],
            max_kl: 0.01,
            max_logit_error: 0.5,
            max_slowdown_pct: 5.,
            timeout: 300,
        }
    }
    fn measurement(bytes: usize, prefill: f64, decode: f64) -> Measurement {
        Measurement {
            identity: Identity {
                sha256: "a".repeat(64),
                gpu: "model fixture".into(),
                sm: (7, 5),
                uuid: None,
                total_vram: 8 << 30,
            },
            arm: "f16:q8@auto".into(),
            kv_bytes: bytes,
            host_kv_bytes: 0, placement: None,
            rows: 3,
            token_mismatches: 0,
            max_abs_logit_error: 0.,
            max_kl: 0.,
            samples: vec![Sample {
                tokens: 3,
                prefill_ms: prefill,
                decode_ms: decode,
            }],
        }
    }

    #[test]
    fn placement_only_selects_full_host_when_it_beats_every_valid_reference() {
        let mut s = settings();
        s.placement = true;
        let mut base = measurement(100, 10., 10.);
        base.placement = Some(Placement::Gpu);
        let mut hybrid = base.clone();
        hybrid.placement = Some(Placement::Hybrid);
        hybrid.host_kv_bytes = 50;
        hybrid.samples[0].decode_ms = 9.;
        hybrid.samples[0].prefill_ms = 9.;
        let mut host = hybrid.clone();
        host.placement = Some(Placement::Host);
        host.host_kv_bytes = 100;
        // Faster than VRAM baseline but slower than hybrid.
        host.samples[0].prefill_ms = 9.5;
        assert_eq!(placement_choice(&base, Some(&hybrid), Some(&host), &s), Placement::Hybrid);
        host.samples[0].prefill_ms = 8.;
        host.samples[0].decode_ms = 8.;
        assert_eq!(placement_choice(&base, Some(&hybrid), Some(&host), &s), Placement::Host);
        assert_eq!(placement_choice(&hybrid, None, Some(&host), &s), Placement::Host);
        assert_eq!(placement_choice(&base, None, Some(&host), &s), Placement::Gpu);
        host.token_mismatches = 1;
        assert_eq!(placement_choice(&base, Some(&hybrid), Some(&host), &s), Placement::Hybrid);
        host.token_mismatches = 0;
        host.samples[0].decode_ms = f64::NAN;
        assert_eq!(placement_choice(&hybrid, None, Some(&host), &s), Placement::Hybrid);
    }

    #[test]
    fn placement_cli_and_profile_binding() {
        assert!(super::super::Cli::try_parse_from(["kitt-inference", "calibrate-kv",
            "--model", "model.gguf", "--placement", "--kv", "q8", "--persist"]).is_ok());
        assert!(super::super::Cli::try_parse_from(["kitt-inference", "calibrate-kv",
            "--model", "model.gguf", "--placement", "--kv", "q4"]).is_err());
        assert!(validate_shape(4096, 4096, 3, 128, true).is_ok());
        assert!(validate_shape(4096, 4096, 3, 128, false).is_err());
        assert!(validate_shape(usize::MAX, 4096, 3, 128, true).is_err());
        let mut m = measurement(100, 1., 2.);
        m.identity.uuid = Some([1;16]);
        let profile = PlacementProfile {
            schema:"kitt-kv-placement/1".into(), engine_version:env!("CARGO_PKG_VERSION").into(),
            build_revision: option_env!("KITT_INFERENCE_BUILD_REVISION").map(str::to_owned),
            identity:m.identity.clone(), cpu:"cpu1".into(), ctx:4096, chunk:4096, margin:128<<20,
            kv:"q8".into(), panel:PLACEMENT_PANEL.into(), panel_sha256:"a".repeat(64),
            winner: Placement::Host, host_layers: 32, thresholds:[0.01,0.5,5.],
            gpu_baseline_unavailable:false, measurements:vec![m],
        };
        let matches = |uuid, cpu, ctx, kv| profile_matches(&profile, "model fixture", uuid, 8<<30, cpu, ctx, 4096, 128<<20, kv);
        assert!(matches(Some([1;16]), "cpu1", 4096, "q8"));
        assert!(!matches(None, "cpu1", 4096, "q8"));
        assert!(!matches(Some([2;16]), "cpu1", 4096, "q8"));
        assert!(!matches(Some([1;16]), "cpu2", 4096, "q8"));
        assert!(!matches(Some([1;16]), "cpu1", 8192, "q8"));
        assert!(!matches(Some([1;16]), "cpu1", 4096, "f16"));
    }

    #[test]
    fn independent_modes_and_dispatch_are_closed_whitelist() {
        assert_eq!(
            "q8:f16@grouped".parse::<Arm>().unwrap(),
            Arm {
                k: "q8",
                v: "f16",
                attention: Attention::Grouped
            }
        );
        assert_eq!(Attention::Head.cutoff(), i32::MAX.to_string());
        for invalid in [
            "q8",
            "q8:f16:xx",
            "q8:f16@custom",
            "q8:command",
            "f16:q8@head@grouped",
        ] {
            assert!(invalid.parse::<Arm>().is_err());
        }
        assert!(
            super::super::Cli::try_parse_from([
                "kitt-inference",
                "calibrate-kv",
                "--model",
                "foo.gguf",
                "--panel",
                "p.json",
                "--candidate",
                "q8:f16@grouped"
            ])
            .is_ok()
        );
    }

    #[test]
    fn full_logit_gate_distinguishes_constant_shift_and_missing_logits() {
        let (delta, kl) = drift(&[0., 2., 3.], &[2., 4., 5.]).unwrap();
        assert_eq!(delta, 2.);
        assert!(kl < 1e-12);
        assert!(drift(&[0., 2., 3.], &[0., 2., 0.]).unwrap().1 > 0.1);
        assert!(drift(&[0.], &[f32::NAN]).is_err());
        assert!(drift(&[0., 2.], &[0.]).is_err());
    }

    #[test]
    fn selection_requires_memory_or_speed_without_hiding_any_regression() {
        let s = settings();
        let base = measurement(100, 1., 2.);
        let mut c = measurement(75, 1., 2.);
        let encoded = serde_json::to_vec(&c).unwrap();
        assert_eq!(
            gate(&base, &serde_json::from_slice(&encoded).unwrap(), &s),
            Ok(1.)
        );
        assert!(serde_json::from_slice::<Measurement>(b"{\"kv_bytes\": 10}").is_err());
        c.token_mismatches = 1;
        assert_eq!(gate(&base, &c, &s), Err("raw token parity failed"));
        c.token_mismatches = 0;
        c.max_kl = 0.02;
        assert_eq!(
            gate(&base, &c, &s),
            Err("full-logit drift exceeds tolerance")
        );
        c.max_kl = 0.;
        c.samples[0].prefill_ms = 1.06;
        c.samples[0].decode_ms = 1.;
        assert_eq!(gate(&base, &c, &s), Err("latency regressed on a workload"));
        assert_eq!(
            gate(&base, &measurement(100, 1., 2.), &s),
            Err("no measured memory saving or 5% latency improvement")
        );
        assert!(gate(&base, &measurement(100, 1., 1.7), &s).is_ok());
        c.identity.sm = (8, 0);
        assert_eq!(
            gate(&base, &c, &s),
            Err("unmatched checkpoint, device or workload")
        );
    }

    #[test]
    fn production_path_blocks_logit_drift_even_when_all_ids_match() {
        let dir = Scratch::new().unwrap();
        let path = dir.0.join("forward");
        let mut base = measurement(100, 1., 2.);
        let mut reference = Trace::new(
            TraceIo::Write(BufWriter::new(private_file(&path).unwrap())),
            3,
        );
        let expected = reference
            .continuation(
                vec![0., 2., 1.],
                3,
                &[2],
                |input| {
                    assert_eq!(input, 1);
                    Ok((2, vec![0., 1., 2.]))
                },
                &mut base,
            )
            .unwrap();
        assert_eq!(expected, [1, 2]);
        reference.finish().unwrap();

        for (prefill, decode) in [
            (vec![0., 2., -3.], vec![0., 1., 2.]),
            (vec![0., 2., 1.], vec![-3., 1., 2.]),
        ] {
            let mut c = measurement(75, 1., 2.);
            let mut observed =
                Trace::new(TraceIo::Read(BufReader::new(File::open(&path).unwrap())), 3);
            assert_eq!(
                observed
                    .continuation(
                        prefill,
                        3,
                        &[2],
                        |input| {
                            assert_eq!(input, 1);
                            Ok((2, decode.clone()))
                        },
                        &mut c
                    )
                    .unwrap(),
                expected
            );
            observed.finish().unwrap();
            assert_eq!(c.token_mismatches, 0);
            assert_eq!(
                gate(&base, &c, &settings()),
                Err("full-logit drift exceeds tolerance")
            );
        }

        let mut c = measurement(75, 1., 2.);
        let mut observed = Trace::new(TraceIo::Read(BufReader::new(File::open(&path).unwrap())), 3);
        observed
            .continuation(
                vec![0., 2., 1.],
                3,
                &[2],
                |input| {
                    assert_eq!(input, 1);
                    Ok((0, vec![0., 1., 2.]))
                },
                &mut c,
            )
            .unwrap();
        observed.finish().unwrap();
        assert_eq!(gate(&base, &c, &settings()), Err("raw token parity failed"));
    }

    #[test]
    fn private_trace_is_exact_and_rejects_truncation() {
        let dir = Scratch::new().unwrap();
        let path = dir.0.join("probe");
        let mut m = measurement(75, 1., 2.);
        let mut trace = Trace::new(
            TraceIo::Write(BufWriter::new(private_file(&path).unwrap())),
            3,
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                fs::metadata(&dir.0).unwrap().permissions().mode() & 0o777,
                0o700
            );
            assert_eq!(
                fs::metadata(&path).unwrap().permissions().mode() & 0o777,
                0o600
            );
        }
        assert_eq!(trace.score(&[0., 2., 1.], None, &mut m).unwrap(), 1);
        trace.finish().unwrap();
        let mut read = Trace::new(TraceIo::Read(BufReader::new(File::open(&path).unwrap())), 3);
        assert_eq!(read.score(&[2., 1., 0.], None, &mut m).unwrap(), 1);
        assert_eq!(m.token_mismatches, 1);
        read.finish().unwrap();
        OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(11)
            .unwrap();
        let mut truncated =
            Trace::new(TraceIo::Read(BufReader::new(File::open(&path).unwrap())), 3);
        assert!(truncated.score(&[0.; 3], None, &mut m).is_err());
        drop(truncated);
        drop(dir);
        assert!(!path.exists());
    }
}
