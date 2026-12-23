//! Audited dense Qwen3 F16 adapter for XKV1. The wire is head-major
//! [H,T,D]; KITT CPU/GPU caches are token-major [T,H,D]. K is post-RoPE
//! (unscaled split halves) and V is unrotated; both use HF head-dim order.
//! A lossless transpose does not certify continuation parity across engines.

use crate::config::LayerKind;
use crate::gpu_model::handoff_prefix_sha256;
use crate::identity::Sha256;
use crate::model::{CpuKv, CpuKvType, LayerState, Model, State};
use crate::xkv::{
    self, Descriptor, DimOrder, Identity, Layer, Limits, RopeStyle, Sequence, TensorFormat,
};
use anyhow::{Context, ensure};
use half::f16;

/// Full byte identity across all GGUF shards, including tokenizer tables.
/// Uses the same framing as the KITT prompt-cache checkpoint identity.
pub(crate) fn checkpoint_digest(model: &Model<'_>) -> String {
    let Some(aux) = model.w.aux_g else {
        return model.w.g.standalone_checkpoint_identity().to_owned();
    };
    let mut hash = Sha256::new();
    hash.update(b"kitt-checkpoint/1");
    model.w.g.hash_checkpoint(&mut hash);
    hash.update(b"aux");
    aux.hash_checkpoint(&mut hash);
    hash.finish_hex()
}

/// Verified architecture/geometry, not a claim of cross-engine numerical parity.
#[derive(Debug, Clone, PartialEq)]
pub struct XkvProfile {
    pub checkpoint_sha256: String,
    pub n_layer: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub rope_theta: f64,
    pub vocab_size: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct XkvImported {
    pub tokens: usize,
    pub next_token: u32,
}

impl XkvProfile {
    pub fn for_model(model: &Model<'_>) -> anyhow::Result<Self> {
        Self::with_checkpoint(model, || checkpoint_digest(model))
    }

    pub(crate) fn with_checkpoint(
        model: &Model<'_>,
        checkpoint: impl FnOnce() -> String,
    ) -> anyhow::Result<Self> {
        let c = &model.cfg;
        ensure!(
            c.arch == "qwen3"
                && c.n_layer > 0
                && c.layers.len() == c.n_layer
                && c.layers.iter().all(|&kind| kind == LayerKind::Attn)
                && c.phys_layer.iter().copied().eq(0..c.n_layer)
                && c.n_nextn == 0
                && c.n_expert == 0
                && c.n_embd_ple == 0
                && c.hc_n == 0
                && c.mhc_streams == 0
                && c.idx_n_head == 0
                && c.n_swa == 0
                && !c.swa.contains(&true)
                && !c.attn_sinks
                && !c.q_gate
                && c.hadamard.is_none()
                && c.mrope_sections.is_none()
                && c.rope_layer.len() == c.n_layer
                && !c.rope_layer.contains(&false)
                && c.n_rot == c.head_dim
                && c.head_dim > 0
                && c.head_dim % 2 == 0
                && c.n_head_kv > 0
                && c.n_head >= c.n_head_kv
                && c.n_head % c.n_head_kv == 0
                && c.rope_base.is_finite()
                && c.rope_base > 0.0
                && c.n_vocab > 0
                && model.loras.is_empty()
                && model.w.aux_g.is_none()
                && model.draft_model.is_none()
                && model.matrix_device().is_none(),
            "XKV requires a plain, unscaled dense Qwen3 model"
        );
        // Do not silently label YaRN, partial rotary, custom frequency
        // tensors, or differing value widths as ordinary split-half RoPE.
        ensure!(
            model
                .w
                .g
                .meta
                .iter()
                .all(|(key, value)| match key.strip_prefix("qwen3.rope.") {
                    None | Some("freq_base" | "dimension_count") => true,
                    Some("scaling.type") => value.as_str() == Some("none"),
                    _ => false,
                })
                && !model
                    .w
                    .g
                    .tensors
                    .keys()
                    .any(|name| name.contains("rope_freq") || name.contains("rope_factor"))
                && model
                    .w
                    .g
                    .meta
                    .get("qwen3.attention.value_length")
                    .is_none_or(|value| value.as_u64() == Some(c.head_dim as u64)),
            "unsupported XKV RoPE or value dimension metadata"
        );
        Ok(Self {
            checkpoint_sha256: checkpoint(),
            n_layer: c.n_layer,
            n_head_kv: c.n_head_kv,
            head_dim: c.head_dim,
            rope_theta: f64::from(c.rope_base),
            vocab_size: c.n_vocab,
        })
    }

    pub fn model_id(&self) -> String {
        format!("sha256:{}", self.checkpoint_sha256)
    }

    /// Includes both K/V tensors and the exact token IDs, not wire headers.
    pub fn state_bytes(&self, tokens: usize) -> anyhow::Result<usize> {
        let layout = Layout::new(self.n_head_kv, tokens, self.head_dim)?;
        layout
            .bytes
            .checked_mul(2)
            .and_then(|n| n.checked_mul(self.n_layer))
            .and_then(|n| tokens.checked_mul(4).and_then(|ids| n.checked_add(ids)))
            .context("XKV state size overflow")
    }

    pub(crate) fn layout(
        &self,
        tokens: usize,
        max_ctx: usize,
        cap: usize,
    ) -> anyhow::Result<Layout> {
        ensure!(
            tokens > 0 && tokens < max_ctx,
            "XKV prefix leaves no context for continuation"
        );
        ensure!(
            self.state_bytes(tokens)? <= cap,
            "XKV state exceeds configured memory budget"
        );
        Layout::new(self.n_head_kv, tokens, self.head_dim)
    }

    pub(crate) fn validate_ids(&self, tokens: &[u32], next_token: u32) -> anyhow::Result<()> {
        ensure!(
            tokens
                .iter()
                .chain(std::iter::once(&next_token))
                .all(|&id| (id as usize) < self.vocab_size),
            "XKV token outside model vocabulary"
        );
        Ok(())
    }

    fn identity(&self, vocab_fingerprint: &str) -> anyhow::Result<Identity> {
        ensure!(
            vocab_fingerprint
                .strip_prefix("0x")
                .is_some_and(|v| v.len() == 16
                    && v.bytes()
                        .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))),
            "invalid XKV tokenizer fingerprint"
        );
        Ok(Identity {
            model_sha256: self.checkpoint_sha256.clone(),
            rope_dim: self.head_dim.try_into()?,
            vocab_fingerprint: vocab_fingerprint.to_owned(),
            vocab_size: self.vocab_size.try_into()?,
        })
    }

    pub(crate) fn descriptor(
        &self,
        model_id: &str,
        vocab_fingerprint: &str,
        tokens: &[u32],
        next_token: u32,
    ) -> anyhow::Result<Descriptor> {
        self.validate_ids(tokens, next_token)?;
        let dim = self.head_dim.try_into()?;
        let mut descriptor = Descriptor::dense_f16(
            if model_id.is_empty() {
                self.model_id()
            } else {
                model_id.into()
            },
            self.n_layer.try_into()?,
            self.n_head_kv.try_into()?,
            [dim, dim],
            tokens.len().try_into()?,
            (RopeStyle::SplitHalf, self.rope_theta),
        );
        descriptor.extra.kitt_identity = Some(self.identity(vocab_fingerprint)?);
        descriptor.next_token = i64::from(next_token);
        Ok(descriptor)
    }

    /// Check the model, geometry, context and budget before allocating tensors.
    /// Can be passed as the guard for `xkv::read_checked`.
    pub fn validate_descriptor(
        &self,
        model_id: &str,
        vocab_fingerprint: &str,
        d: &Descriptor,
        max_ctx: usize,
        cap: usize,
    ) -> anyhow::Result<()> {
        let expected_id = if model_id.is_empty() {
            self.model_id()
        } else {
            model_id.into()
        };
        ensure!(d.model_id == expected_id, "XKV model ID mismatch");
        d.require_identity(&self.identity(vocab_fingerprint)?)?;
        ensure!(
            d.n_layer as usize == self.n_layer
                && d.n_head_kv as usize == self.n_head_kv
                && d.head_dim as usize == self.head_dim
                && d.head_dim_v as usize == self.head_dim
                && d.rope_style == RopeStyle::SplitHalf
                && d.rope_theta.to_bits() == self.rope_theta.to_bits()
                && d.k == TensorFormat::f16(DimOrder::Hf)
                && d.v == d.k,
            "XKV cache format, RoPE, or geometry does not match the model"
        );
        self.layout(d.n_tokens as usize, max_ctx, cap)?;
        d.validate(Limits {
            max_state_bytes: cap,
            max_tokens: max_ctx,
            max_layers: self.n_layer,
            ..Limits::default()
        })?;
        let next_token = u32::try_from(d.next_token).context("XKV requires a next token")?;
        self.validate_ids(&[], next_token)
    }

    pub(crate) fn validate_sequence(
        &self,
        model_id: &str,
        vocab_fingerprint: &str,
        expected_prefix: &str,
        sequence: &Sequence,
        max_ctx: usize,
        cap: usize,
    ) -> anyhow::Result<(Layout, XkvImported)> {
        let d = &sequence.descriptor;
        self.validate_descriptor(model_id, vocab_fingerprint, d, max_ctx, cap)?;
        let tokens = sequence
            .tokens
            .as_deref()
            .context("XKV requires exact TOKENS for runtime import")?;
        ensure!(
            tokens.len() == d.n_tokens as usize,
            "XKV TOKENS count mismatch"
        );
        let layout = self.layout(tokens.len(), max_ctx, cap)?;
        let next_token = u32::try_from(d.next_token).context("XKV requires a next token")?;
        self.validate_ids(tokens, next_token)?;
        ensure!(
            handoff_prefix_sha256(tokens) == expected_prefix,
            "XKV token prefix mismatch"
        );
        ensure!(
            sequence.layers.len() == self.n_layer
                && sequence
                    .layers
                    .iter()
                    .all(|layer| layer.k.len() == layout.bytes && layer.v.len() == layout.bytes),
            "XKV layer payload size mismatch"
        );
        Ok((
            layout,
            XkvImported {
                tokens: tokens.len(),
                next_token,
            },
        ))
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Layout {
    heads: usize,
    tokens: usize,
    dim: usize,
    pub(crate) bytes: usize,
}

impl Layout {
    fn new(heads: usize, tokens: usize, dim: usize) -> anyhow::Result<Self> {
        ensure!(
            heads > 0 && tokens > 0 && dim > 0,
            "empty XKV tensor geometry"
        );
        let bytes = heads
            .checked_mul(tokens)
            .and_then(|n| n.checked_mul(dim))
            .and_then(|n| n.checked_mul(2))
            .context("XKV tensor size overflow")?;
        Ok(Self {
            heads,
            tokens,
            dim,
            bytes,
        })
    }

    fn heads_rows(self) -> impl Iterator<Item = (usize, usize)> {
        (0..self.heads).flat_map(move |h| {
            (0..self.tokens).map(move |t| {
                let native = (t * self.heads + h) * self.dim;
                let wire = (h * self.tokens + t) * self.dim;
                (native, wire)
            })
        })
    }

    pub(crate) fn transpose(self, data: Vec<u8>, to_wire: bool) -> anyhow::Result<Vec<u8>> {
        ensure!(data.len() == self.bytes, "unexpected XKV tensor length");
        if self.heads == 1 || self.tokens == 1 {
            return Ok(data);
        }
        self.transpose_borrowed(&data, to_wire)
    }

    pub(crate) fn transpose_borrowed(self, data: &[u8], to_wire: bool) -> anyhow::Result<Vec<u8>> {
        ensure!(data.len() == self.bytes, "unexpected XKV tensor length");
        let mut out = reserved(self.bytes, 0u8)?;
        if self.heads == 1 || self.tokens == 1 {
            out.copy_from_slice(data);
            return Ok(out);
        }
        let width = self.dim * 2;
        for (native, wire) in self.heads_rows() {
            let (src, dst) = if to_wire {
                (native * 2, wire * 2)
            } else {
                (wire * 2, native * 2)
            };
            out[dst..dst + width].copy_from_slice(&data[src..src + width]);
        }
        Ok(out)
    }

    fn export_cpu(self, data: &CpuKv) -> anyhow::Result<Vec<u8>> {
        let CpuKv::Half(values) = data else {
            anyhow::bail!("CPU XKV requires F16 KV");
        };
        ensure!(values.len() == self.bytes / 2, "unexpected CPU KV length");
        let mut out = reserved(self.bytes, 0u8)?;
        for (native, wire) in self.heads_rows() {
            for (value, dst) in values[native..native + self.dim]
                .iter()
                .zip(out[wire * 2..(wire + self.dim) * 2].chunks_exact_mut(2))
            {
                dst.copy_from_slice(&value.to_le_bytes());
            }
        }
        Ok(out)
    }

    fn import_cpu(self, data: &[u8]) -> anyhow::Result<CpuKv> {
        ensure!(data.len() == self.bytes, "unexpected XKV tensor length");
        let mut values = reserved(self.bytes / 2, f16::ZERO)?;
        for (native, wire) in self.heads_rows() {
            for (dst, bytes) in values[native..native + self.dim]
                .iter_mut()
                .zip(data[wire * 2..(wire + self.dim) * 2].chunks_exact(2))
            {
                *dst = f16::from_le_bytes([bytes[0], bytes[1]]);
            }
        }
        Ok(CpuKv::Half(values))
    }
}

fn reserved<T: Clone>(size: usize, value: T) -> anyhow::Result<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(size)
        .context("cannot reserve XKV tensor")?;
    out.resize(size, value);
    Ok(out)
}

/// A validated source with enough metadata to serialize each layer independently.
pub struct XkvSource<'a, F> {
    pub(crate) descriptor: Descriptor,
    pub(crate) tokens: &'a [u32],
    pub(crate) produce: F,
}

impl<F: FnMut(usize) -> anyhow::Result<Layer>> XkvSource<'_, F> {
    pub fn write(self, out: impl std::io::Write, limits: Limits) -> anyhow::Result<()> {
        xkv::write_layers(
            out,
            &self.descriptor,
            Some(self.tokens),
            limits,
            self.produce,
        )
    }

    /// Overlap layer staging on the model thread with wire encoding and output.
    pub fn write_pipelined(self, out: impl std::io::Write + Send, limits: Limits) -> anyhow::Result<()> {
        xkv::write_layers_pipelined(out, &self.descriptor, Some(self.tokens), limits, self.produce)
    }

    pub(crate) fn collect(self) -> anyhow::Result<Sequence> {
        let layers = (0..self.descriptor.n_layer as usize)
            .map(self.produce)
            .collect::<anyhow::Result<_>>()?;
        Ok(Sequence {
            descriptor: self.descriptor,
            tokens: Some(self.tokens.to_vec()),
            layers,
        })
    }
}

/// Stream a fresh, text-only F16 CPU state created from precisely `tokens`.
/// The caller supplies the sampled next token, not a token already in the state.
pub fn cpu_xkv_source<'a>(
    model: &Model<'_>,
    state: &'a State,
    model_id: &str,
    vocab_fingerprint: &str,
    tokens: &'a [u32],
    next_token: u32,
    cap: usize,
) -> anyhow::Result<XkvSource<'a, impl FnMut(usize) -> anyhow::Result<Layer> + 'a>> {
    let profile = XkvProfile::for_model(model)?;
    let layout = profile.layout(tokens.len(), i32::MAX as usize, cap)?;
    let descriptor = profile.descriptor(model_id, vocab_fingerprint, tokens, next_token)?;
    ensure!(
        state.kv_types == (CpuKvType::F16, CpuKvType::F16)
            && state.pos == tokens.len()
            && state.rope_pos == [state.pos as i32; 4]
            && state.layers.len() == profile.n_layer
            && state.ple_hist.is_empty()
            && state.ple_prev == [-1; 2],
        "CPU state is not the exact contiguous F16 text prefix"
    );
    let produce = move |i: usize| {
        let Some(LayerState::Attn { k, v, ik }) = state.layers.get(i) else {
            anyhow::bail!("non-attention CPU layer");
        };
        ensure!(ik.is_empty(), "CPU XKV cannot transfer a sparse index");
        Ok(Layer {
            k: layout.export_cpu(k)?,
            v: layout.export_cpu(v)?,
        })
    };
    Ok(XkvSource {
        descriptor,
        tokens,
        produce,
    })
}

pub fn export_cpu_xkv(
    model: &Model<'_>,
    state: &State,
    model_id: &str,
    vocab_fingerprint: &str,
    tokens: &[u32],
    next_token: u32,
    cap: usize,
) -> anyhow::Result<Sequence> {
    cpu_xkv_source(
        model,
        state,
        model_id,
        vocab_fingerprint,
        tokens,
        next_token,
        cap,
    )?
    .collect()
}

// Stages a complete runtime image with at most four unfinished wire layers.
// Consumers do not see the staged image unless the descriptor, every frame,
// terminal END, EOF and the exact caller-supplied token IDs are valid.
impl XkvProfile {
    pub(crate) fn read_staged<T>(
        &self,
        input: impl std::io::Read,
        model_id: &str,
        vocab_fingerprint: &str,
        expected_ids: &[u32],
        max_ctx: usize,
        limits: Limits,
        mut convert: impl FnMut(Layout, Layer) -> anyhow::Result<T>,
    ) -> anyhow::Result<(Vec<T>, Vec<u32>, XkvImported)> {
        let layout = self.layout(expected_ids.len(), max_ctx, limits.max_state_bytes)?;
        let mut staged = Vec::new();
        staged
            .try_reserve_exact(self.n_layer)
            .context("cannot reserve XKV runtime layer table")?;
        let received = xkv::read_layers(
            input,
            limits,
            4,
            Some(expected_ids),
            |d| {
                self.validate_descriptor(
                    model_id,
                    vocab_fingerprint,
                    d,
                    max_ctx,
                    limits.max_state_bytes,
                )
                .map_err(|_| xkv::Error::Mismatch("checkpoint, geometry or tokenizer"))
            },
            |index, layer| {
                let layer = convert(layout, layer)
                    .map_err(|_| xkv::Error::Capacity("runtime layer staging"))?;
                staged.push((index, layer));
                Ok(())
            },
        )?;
        let ids = received
            .tokens
            .context("XKV requires exact TOKENS for runtime import")?;
        let next_token = u32::try_from(received.descriptor.next_token)?;
        staged.sort_unstable_by_key(|(index, _)| *index);
        Ok((
            staged.into_iter().map(|(_, layer)| layer).collect(),
            ids,
            XkvImported {
                tokens: expected_ids.len(),
                next_token,
            },
        ))
    }
}

pub fn import_cpu_xkv_stream(
    model: &Model<'_>,
    model_id: &str,
    vocab_fingerprint: &str,
    expected_ids: &[u32],
    input: impl std::io::Read,
    max_ctx: usize,
    limits: Limits,
) -> anyhow::Result<(State, XkvImported)> {
    let profile = XkvProfile::for_model(model)?;
    let (layers, _, info) = profile.read_staged(
        input,
        model_id,
        vocab_fingerprint,
        expected_ids,
        max_ctx.min(i32::MAX as usize),
        limits,
        cpu_layer,
    )?;
    Ok((cpu_state(layers, info.tokens), info))
}

fn cpu_layer(layout: Layout, layer: Layer) -> anyhow::Result<LayerState> {
    Ok(LayerState::Attn {
        k: layout.import_cpu(&layer.k)?,
        v: layout.import_cpu(&layer.v)?,
        ik: Vec::new(),
    })
}

fn cpu_state(layers: Vec<LayerState>, tokens: usize) -> State {
    State {
        layers,
        pos: tokens,
        kv_types: (CpuKvType::F16, CpuKvType::F16),
        context_limit: None,
        rope_pos: [tokens as i32; 4],
        ple_hist: Vec::new(),
        ple_prev: [-1; 2],
    }
}

/// Build a new CPU state without modifying a live sequence. The next call to
/// `Model::step` must feed the returned next token at the imported position.
pub fn import_cpu_xkv(
    model: &Model<'_>,
    model_id: &str,
    vocab_fingerprint: &str,
    expected_prefix: &str,
    sequence: Sequence,
    max_ctx: usize,
    cap: usize,
) -> anyhow::Result<(State, XkvImported)> {
    let profile = XkvProfile::for_model(model)?;
    let (layout, info) = profile.validate_sequence(
        model_id,
        vocab_fingerprint,
        expected_prefix,
        &sequence,
        max_ctx.min(i32::MAX as usize),
        cap,
    )?;
    let layers = sequence
        .layers
        .into_iter()
        .map(|layer| cpu_layer(layout, layer))
        .collect::<anyhow::Result<_>>()?;
    Ok((cpu_state(layers, info.tokens), info))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{gguf::Gguf, reference, testutil::make_qwen3};

    #[test]
    fn dense_mult_head_transpose_preserves_every_bit_and_is_reversible() {
        let layout = Layout::new(2, 3, 2).unwrap();
        let source: Vec<u8> = [0x8000u16, 0x7e02, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        let expected: Vec<u8> = [0x8000u16, 0x7e02, 5, 6, 9, 10, 3, 4, 7, 8, 11, 12]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        assert_eq!(layout.transpose(source.clone(), true).unwrap(), expected);
        assert_eq!(layout.transpose(expected.clone(), false).unwrap(), source);
        let cpu = layout.import_cpu(&expected).unwrap();
        assert_eq!(layout.export_cpu(&cpu).unwrap(), expected);
        assert!(
            layout
                .transpose(source[..source.len() - 1].to_vec(), true)
                .is_err()
        );
        assert!(Layout::new(usize::MAX, 3, 2).is_err());
    }

    #[test]
    fn xkv_cpu_qwen3_f16_import_continues_exactly_and_checks_model_and_prefix() {
        let dir = std::env::temp_dir().join(format!("kitt-xkv-cpu-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("tiny.gguf");
        let changed = dir.join("changed.gguf");
        make_qwen3(&file, 0);
        make_qwen3(&changed, 1);
        let g = Gguf::open(&file).unwrap();
        let g2 = Gguf::open(&changed).unwrap();
        let model = Model::load(&g).unwrap();
        let different = Model::load(&g2).unwrap();
        assert_ne!(
            XkvProfile::for_model(&model).unwrap().checkpoint_sha256,
            XkvProfile::for_model(&different).unwrap().checkpoint_sha256
        );
        let req = reference::Request {
            prompt: vec![1, 2, 3, 4, 5],
            max_tokens: 8,
        };
        let fingerprint = "0xdeadbeef01234567"; // Raw fixture has no tokenizer metadata.
        let prefix = handoff_prefix_sha256(&req.prompt);
        let fresh = || State::with_kv(&model.cfg, CpuKvType::F16, CpuKvType::F16);
        let vocab = model.cfg.n_vocab;
        let mut cold = fresh();
        let expected =
            reference::generate(&req, vocab, &[], |token| Ok(model.step(&mut cold, token)))
                .unwrap();
        let mut source = fresh();
        let mut logits = Vec::new();
        for &token in &req.prompt {
            logits = model.step(&mut source, token);
        }
        let next = crate::ops::argmax(&logits) as u32;
        assert_eq!(next, expected.token_ids[0]);
        let sequence =
            export_cpu_xkv(&model, &source, "", fingerprint, &req.prompt, next, 1 << 20).unwrap();
        let mut bytes = Vec::new();
        crate::xkv::write(&mut bytes, &sequence, Limits::default()).unwrap();
        let parse = || crate::xkv::read(bytes.as_slice(), Limits::default()).unwrap();
        assert!(
            import_cpu_xkv(&different, "", fingerprint, &prefix, parse(), 128, 1 << 20).is_err()
        );
        assert!(import_cpu_xkv(&model, "", fingerprint, "wrong", parse(), 128, 1 << 20).is_err());
        assert!(
            import_cpu_xkv(
                &model,
                "",
                "0x0000000000000000",
                &prefix,
                parse(),
                128,
                1 << 20
            )
            .is_err()
        );
        assert!(import_cpu_xkv(&model, "", fingerprint, &prefix, parse(), 128, 8).is_err());
        assert!(
            import_cpu_xkv(
                &model,
                "",
                fingerprint,
                &prefix,
                parse(),
                req.prompt.len(),
                1 << 20
            )
            .is_err()
        );
        let (mut state, restored) =
            import_cpu_xkv(&model, "", fingerprint, &prefix, parse(), 128, 1 << 20).unwrap();
        assert_eq!(
            restored,
            XkvImported {
                tokens: req.prompt.len(),
                next_token: next
            }
        );
        let logits = model.step(&mut state, restored.next_token);
        let tail = reference::decode_from_logits(logits, req.max_tokens - 1, vocab, &[], |token| {
            Ok(model.step(&mut state, token))
        })
        .unwrap();
        let mut actual = vec![restored.next_token];
        actual.extend(tail.token_ids);
        assert_eq!(actual, expected.token_ids);
        drop(different);
        drop(model);
        drop(g2);
        drop(g);
        std::fs::remove_dir_all(&dir).ok();
    }
}
