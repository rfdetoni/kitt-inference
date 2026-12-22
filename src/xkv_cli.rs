//! Explicit offline XKV1 export/import. This is not a network service or OECP level.
use super::{Engine, Runner, effective_kv};
use anyhow::{Context, ensure};
use clap::{Args, Subcommand};
use kitt_inference::{
    gpu_model::handoff_prefix_sha256,
    memory,
    model::{CpuKvType, State},
    reference, serve,
    tokenizer::Tokenizer,
    xkv,
    xkv_layout::{self, XkvProfile},
};
use serde_json::json;
use std::{
    fs::{File, OpenOptions},
    io::{BufReader, BufWriter, Write},
    path::{Path, PathBuf},
};

#[derive(Subcommand)]
pub(crate) enum Action {
    /// Validate a bounded XKV1 file without loading a model or printing its contents.
    Inspect {
        #[arg(long)]
        state: PathBuf,
        #[arg(long, default_value_t = 32)]
        max_state_mib: usize,
    },
    /// Prefill exact raw IDs and create a private XKV1 file (never overwrite).
    Export {
        #[command(flatten)]
        common: Common,
        #[arg(long)]
        output: PathBuf,
        /// Overlap layer staging and encoding/writes (bounded two-layer pipeline).
        #[arg(long)]
        pipeline: bool,
    },
    /// Continue from a trusted XKV1 file; verify exact prefix and checkpoint before import.
    Decode {
        #[command(flatten)]
        common: Common,
        #[arg(long)]
        state: PathBuf,
        /// Independently regenerate from the prompt with the same backend and f16 KV.
        #[arg(long)]
        verify: bool,
    },
}

#[derive(Args)]
pub(crate) struct Common {
    #[arg(long)]
    model: PathBuf,
    /// JSON {"prompt":[IDs],"max_tokens":N}; "-" reads stdin.
    #[arg(long)]
    input: String,
    /// Explicit external alias, if both engines use the same independently verified checkpoint.
    #[arg(long)]
    model_id: Option<String>,
    #[arg(long, default_value_t = 32)]
    max_state_mib: usize,
    #[command(flatten)]
    engine: Engine,
}

fn requested_limit(mib: usize) -> anyhow::Result<usize> {
    ensure!((1..=512).contains(&mib), "--max-state-mib must be 1..=512");
    Ok(mib << 20)
}

fn state_limits(mib: usize) -> anyhow::Result<xkv::Limits> {
    let cap = requested_limit(mib)?
        .min(memory::available_ram().map_or(32 << 20, |b| (b / 4).min(usize::MAX as u64) as usize));
    ensure!(cap > 0, "no available state memory budget");
    Ok(xkv::Limits {
        max_state_bytes: cap,
        ..Default::default()
    })
}

fn read_state(path: &Path, limits: xkv::Limits) -> anyhow::Result<BufReader<File>> {
    ensure!(
        std::fs::symlink_metadata(path)?.is_file(),
        "XKV input must be a regular file"
    );
    let f = File::open(path)?;
    let meta = f.metadata()?;
    // Logical KV plus fixed upper bounds on descriptor, TOKENS and frame headers.
    let max_wire = limits
        .max_state_bytes
        .saturating_add(1 << 20)
        .saturating_add(limits.max_tokens.saturating_mul(4))
        .saturating_add((limits.max_frames as usize).saturating_mul(40));
    ensure!(
        meta.is_file() && meta.len() <= max_wire as u64,
        "XKV file exceeds wire budget"
    );
    Ok(BufReader::with_capacity(64 << 10, f))
}

fn write_private(
    path: &Path,
    write: impl FnOnce(&mut BufWriter<File>) -> anyhow::Result<()>,
) -> anyhow::Result<u64> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    // create_new prevents symlink destinations and accidental replacement.
    let mut writer = BufWriter::with_capacity(64 << 10, options.open(path)?);
    let result = (|| {
        write(&mut writer)?;
        writer.flush()?;
        writer.get_ref().sync_all()?;
        Ok(writer.get_ref().metadata()?.len())
    })();
    drop(writer);
    if result.is_err() {
        let _ = std::fs::remove_file(path);
    }
    result
}

fn greedy(logits: Vec<f32>, vocab: usize) -> anyhow::Result<u32> {
    // Use the same validation and selection rule as the independent serial oracle.
    let generated = reference::decode_from_logits(logits, 1, vocab, &[], |_| {
        anyhow::bail!("unexpected advance")
    })?;
    generated
        .token_ids
        .first()
        .copied()
        .context("missing first token")
}

fn prepare(engine: &mut Engine) -> anyhow::Result<()> {
    ensure!(
        engine.rpc.is_empty() && engine.device.len() == 1 && engine.parallel <= 1,
        "XKV requires a local single-device, single-sequence runner"
    );
    ensure!(
        engine.mtp.unwrap_or(0) == 0
            && engine.aux_model_path().is_none()
            && engine.spec_type == "none"
            && engine.lookup_cache_static.is_none()
            && engine.lookup_cache_dynamic.is_none()
            && engine.prompt_cache.is_none()
            && engine.tail_skip == 0
            && engine.lora.is_empty()
            && !engine.fast_cpu,
        "XKV refuses drafts, adapters, approximate CPU math and persistent cache settings"
    );
    let (k, v) = effective_kv(&engine.kv, engine.k.as_deref(), engine.v.as_deref())?;
    ensure!(k == "f16" && v == "f16", "XKV requires dense f16 K and V");
    engine.mtp = Some(0);
    engine.cpu_fallback = false;
    engine.fixed_experts = true;
    Ok(())
}

pub(crate) fn run(action: Action) -> anyhow::Result<()> {
    match action {
        Action::Inspect {
            state,
            max_state_mib,
        } => {
            let limits = xkv::Limits {
                max_state_bytes: requested_limit(max_state_mib)?,
                ..Default::default()
            };
            let inspection = xkv::inspect(read_state(&state, limits)?, limits)?;
            let d = &inspection.descriptor;
            println!(
                "{}",
                json!({"schema":"kitt-xkv-inspect/1", "format":"XKV1", "frames_validated":true,
                "model_identity_present":d.extra.kitt_identity.is_some(), "tokens_present":inspection.tokens_present,
                "prefix_tokens":d.n_tokens, "layers":d.n_layer, "kv_heads":d.n_head_kv, "head_dim":d.head_dim,
                "head_dim_v":d.head_dim_v, "k_encoding":d.k.encoding, "v_encoding":d.v.encoding,
                "kv_bytes":d.validate(limits)?, "engine_compatibility_verified":false})
            );
            Ok(())
        }
        Action::Export { common, output, pipeline } => transfer(common, Mode::Export(output, pipeline)),
        Action::Decode {
            common,
            state,
            verify,
        } => transfer(common, Mode::Decode(state, verify)),
    }
}

enum Mode {
    Export(PathBuf, bool),
    Decode(PathBuf, bool),
}

fn transfer(common: Common, mode: Mode) -> anyhow::Result<()> {
    let Common {
        model,
        input,
        model_id,
        max_state_mib,
        mut engine,
    } = common;
    prepare(&mut engine)?;
    let raw = if input == "-" {
        reference::read_bounded(std::io::stdin().lock())?
    } else {
        reference::read_bounded(File::open(&input)?)?
    };
    let request: reference::Request = serde_json::from_slice(&raw)?;
    let mut limits = state_limits(max_state_mib)?;
    ensure!(
        request.prompt.len() <= limits.max_tokens,
        "XKV prompt exceeds token cap"
    );
    request.validate(engine.ctx, usize::MAX)?;
    let gguf = engine.open_model(&model)?;
    let m = engine.load_inference_model(&gguf, None)?;
    let tok = Tokenizer::from_gguf(&gguf)?;
    let vocab = tok.vocab_size();
    ensure!(
        vocab == m.cfg.n_vocab,
        "XKV tokenizer/model vocabulary mismatch"
    );
    request.validate(engine.ctx, vocab)?;
    let profile = XkvProfile::for_model(&m)?;
    limits.max_state_bytes = limits
        .max_state_bytes
        .min(state_limits(max_state_mib)?.max_state_bytes);
    let model_id = model_id.unwrap_or_else(|| format!("sha256:{}", profile.checkpoint_sha256));
    let fingerprint =
        serve::oecp::tokenizer_descriptor(&tok).context("tokenizer identity unavailable")?;
    let vocab_fingerprint = fingerprint["vocab_fingerprint"]
        .as_str()
        .context("tokenizer identity unavailable")?;
    let prefix = handoff_prefix_sha256(&request.prompt);
    // The decoded state can expand by the requested generation. Check both sizes before first allocation.
    ensure!(
        profile.state_bytes(request.prompt.len() + request.max_tokens)? <= limits.max_state_bytes,
        "XKV prompt and decode exceed state memory budget"
    );
    if engine.gpu && engine.cache_ram.is_none() {
        engine.cache_ram = Some((limits.max_state_bytes >> 20).saturating_mul(2).max(2));
    }
    let mut runner = engine.runner(&m, &model)?;
    ensure!(
        matches!(&runner, Runner::Cpu(..) | Runner::Gpu(_))
            && (!engine.gpu || matches!(&runner, Runner::Gpu(_))),
        "requested XKV runner unavailable; no CPU fallback"
    );
    limits.max_state_bytes = limits
        .max_state_bytes
        .min(state_limits(max_state_mib)?.max_state_bytes);
    ensure!(
        profile.state_bytes(request.prompt.len() + request.max_tokens)? <= limits.max_state_bytes,
        "loaded model leaves insufficient XKV state memory"
    );
    let backend = runner.backend_name();
    let eos = tok.eos_ids();
    if let Runner::Cpu(_, st) = &mut runner {
        *st = State::with_kv(&m.cfg, CpuKvType::F16, CpuKvType::F16);
    }
    match mode {
        Mode::Export(output, pipeline) => {
            let (bytes, next) = match &mut runner {
                Runner::Cpu(_, st) => {
                    let mut logits = Vec::new();
                    for &token in &request.prompt {
                        logits = m.step(st, token);
                    }
                    let next = greedy(logits, vocab)?;
                    let source = xkv_layout::cpu_xkv_source(
                        &m,
                        st,
                        &model_id,
                        vocab_fingerprint,
                        &request.prompt,
                        next,
                        limits.max_state_bytes,
                    )?;
                    (
                        write_private(&output, |out| {
                            if pipeline { source.write_pipelined(out, limits) }
                            else { source.write(out, limits) }
                        })?,
                        next,
                    )
                }
                Runner::Gpu(g) => {
                    let logits = g.prefill_xkv(&request.prompt, limits.max_state_bytes)?;
                    let next = greedy(logits, vocab)?;
                    let source = g.xkv_source_with_readback(
                        &model_id,
                        vocab_fingerprint,
                        &prefix,
                        next,
                        limits.max_state_bytes,
                        pipeline,
                    )?;
                    (
                        write_private(&output, |out| {
                            if pipeline { source.write_pipelined(out, limits) }
                            else { source.write(out, limits) }
                        })?,
                        next,
                    )
                }
                _ => anyhow::bail!("unsupported XKV runner"),
            };
            println!(
                "{}",
                json!({"schema":"kitt-xkv-export/1", "backend":backend, "prefix_tokens":request.prompt.len(),
                "prefix_sha256":prefix, "wire_bytes":bytes, "next_token":next})
            );
        }
        Mode::Decode(path, verify) => {
            let input = read_state(&path, limits)?;
            let imported = match &mut runner {
                Runner::Cpu(_, st) => {
                    let (state, imported) = xkv_layout::import_cpu_xkv_stream(
                        &m,
                        &model_id,
                        vocab_fingerprint,
                        &request.prompt,
                        input,
                        engine.ctx,
                        limits,
                    )?;
                    *st = state;
                    imported
                }
                Runner::Gpu(g) => g.import_xkv_stream(
                    &model_id,
                    vocab_fingerprint,
                    &request.prompt,
                    input,
                    limits,
                )?,
                _ => anyhow::bail!("unsupported XKV runner"),
            };
            let next = imported.next_token;
            ensure!(
                imported.tokens == request.prompt.len() && (next as usize) < vocab,
                "invalid imported prefix/next token"
            );
            let mut ids = vec![next];
            let mut reused = 0;
            let mut finish = if eos.contains(&next) { "eos" } else { "length" };
            if finish != "eos" && request.max_tokens > 1 {
                let logits = match &mut runner {
                    Runner::Cpu(_, st) => {
                        ensure!(st.pos == imported.tokens, "XKV CPU state position mismatch");
                        reused = st.pos;
                        m.step(st, next)
                    }
                    Runner::Gpu(g) => {
                        let mut prompt = request.prompt.clone();
                        prompt.push(next);
                        ensure!(
                            g.cached_image_prefix(&prompt, imported.tokens) == imported.tokens,
                            "XKV required prefix not resident"
                        );
                        let (logits, actual) = g.prefill_cached(&prompt, 0, imported.tokens)?;
                        ensure!(
                            actual == imported.tokens,
                            "XKV required prefix was not restored"
                        );
                        reused = actual;
                        logits
                    }
                    _ => anyhow::bail!("unsupported XKV runner"),
                };
                let tail = reference::decode_from_logits(
                    logits,
                    request.max_tokens - 1,
                    vocab,
                    &eos,
                    |t| runner.step(t),
                )?;
                ids.extend(tail.token_ids);
                finish = tail.finish_reason;
            }
            // Do not claim exact parity from a CRC, layout check or successful import alone.
            if verify {
                runner.reset()?;
                let cold = reference::generate(&request, vocab, &eos, |t| runner.step(t))?;
                ensure!(
                    cold.token_ids == ids && cold.finish_reason == finish,
                    "XKV independent cold reference token parity mismatch"
                );
            }
            println!(
                "{}",
                json!({"schema":"kitt-xkv-decode/1", "backend":backend, "prefix_sha256":prefix,
                "imported_tokens":imported.tokens, "reused_tokens":reused, "token_ids":ids,
                "finish_reason":finish, "reference_parity_verified":verify})
            );
        }
    }
    Ok(())
}
