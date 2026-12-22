//! Measured, offline K/V precision and CUDA attention-dispatch qualification.
//! A fresh process owns each arm: no cache reuse, implicit backend fallback,
//! or ambient changes to the running server's precision.
use anyhow::{Context, bail, ensure};
use clap::Args;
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

#[derive(Args)]
pub(crate) struct Settings {
    /// Existing local dense Qwen3 GGUF (first shard for split checkpoints).
    #[arg(long)]
    model: PathBuf,
    /// Local JSON {"prompts":[[raw,ids],...],"max_tokens":N}. No network requests.
    #[arg(long)]
    panel: PathBuf,
    #[arg(long, default_value_t = 0)]
    device: usize,
    #[arg(long, default_value_t = 4096)]
    ctx: usize,
    #[arg(long, default_value_t = 256)]
    chunk: usize,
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

#[derive(Deserialize)]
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
fn validate_shape(ctx: usize, chunk: usize, reps: usize, vram: usize) -> anyhow::Result<()> {
    ensure!(
        (16..=32768).contains(&ctx)
            && (1..=2048).contains(&chunk)
            && chunk <= ctx
            && (3..=7).contains(&reps)
            && (128..=65536).contains(&vram),
        "expected ctx=16..32768, chunk=1..min(ctx,2048), reps=3..7, vram margin=128..65536 MiB"
    );
    Ok(())
}

#[derive(Debug, Deserialize, Serialize, PartialEq)]
struct Identity {
    sha256: String,
    gpu: String,
    sm: (i32, i32),
    uuid: Option<[u8; 16]>,
    total_vram: usize,
}
#[derive(Debug, Deserialize, Serialize)]
struct Sample {
    tokens: usize,
    prefill_ms: f64,
    decode_ms: f64,
}
#[derive(Debug, Deserialize, Serialize)]
struct Measurement {
    identity: Identity,
    arm: String,
    kv_bytes: usize,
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
    validate_shape(p.ctx, p.chunk, p.reps, p.vram_margin_mib)?;
    ensure!(
        p.baseline == (p.arm == BASE),
        "F16 baseline must be the only trace writer"
    );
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

        // The serial `step` path (used for very short prompts) must also preserve raw IDs.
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
        m.kv_bytes = m.kv_bytes.max(g.contiguous_calibration_kv_bytes()?);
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

fn measure(s: &Settings, arm: Arm, dir: &Path, id: usize) -> anyhow::Result<Measurement> {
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
            &s.chunk.to_string(),
            "--vram-margin-mib",
            &s.vram_margin_mib.to_string(),
            "--reps",
            &s.reps.to_string(),
        ]);
    if arm == BASE {
        c.arg("--baseline");
    }
    c.env("STRATA_KV_K", arm.k)
        .env("STRATA_KV_V", arm.v)
        .env("STRATA_ATT_GQA_MIN", arm.attention.cutoff())
        .env("STRATA_FIXED_EXPERTS", "1")
        .env_remove("STRATA_KV")
        .env_remove("STRATA_KV_Q8")
        .env_remove("STRATA_KV_HOST")
        .env_remove("STRATA_KV_WINDOW")
        .env_remove("STRATA_KV_GROW_MOE")
        .env_remove("KITT_CUDA_PAGED_KV")
        .env_remove("STRATA_SPEC_SNAP")
        .env_remove("STRATA_PLE")
        .env_remove("STRATA_LLAMA_NUMERICS");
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

pub(crate) fn run(s: Settings) -> anyhow::Result<()> {
    validate_shape(s.ctx, s.chunk, s.reps, s.vram_margin_mib)?;
    ensure!(
        (1..=900).contains(&s.timeout)
            && (0. ..=1.).contains(&s.max_kl)
            && (0. ..=10.).contains(&s.max_logit_error)
            && (0. ..=20.).contains(&s.max_slowdown_pct),
        "invalid calibration bounds"
    );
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
    let raw = reference::read_bounded(File::open(&s.panel)?)?;
    let panel: Panel = serde_json::from_slice(&raw)?;
    panel.validate(s.ctx, None)?;
    let work = Scratch::new()?;
    private_file(&work.0.join("panel.json"))?.write_all(&raw)?;
    let baseline =
        measure(&s, BASE, &work.0, 0).context("independent cold f16 reference failed")?;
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
        match measure(&s, arm, &work.0, i + 1) {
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
        "engine_version":env!("CARGO_PKG_VERSION"),"backend":"cuda","device":s.device,"ctx":s.ctx,"chunk":s.chunk,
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
            panel: "unused.json".into(),
            device: 0,
            ctx: 4096,
            chunk: 256,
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
