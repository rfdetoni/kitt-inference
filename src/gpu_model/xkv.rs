//! Restricted GPU adapter for the canonical XKV1 F16 format.
//! CUDA/HIP/Vulkan's general-attention F16 stores use [T,H,D] with
//! per-position contiguous rows. Model-level checks independently require
//! Qwen3's unscaled split-half RoPE and checkpoint head-dimension order.

use super::{GpuModel, KvCopy, Parked, PartCopy, handoff_prefix_sha256};
use crate::xkv::{Layer, Limits, Sequence};
use crate::xkv_layout::{XkvImported, XkvProfile, XkvSource};
use anyhow::{Context, ensure};

impl GpuModel<'_> {
    pub fn xkv_profile(&self) -> anyhow::Result<XkvProfile> {
        ensure!(
            cfg!(target_endian = "little")
                && self.handoff_supported()
                && self.cur == 0
                && self.first == 0
                && self.next.is_none()
                && self.prompt_cache_path.is_none()
                && !self.kv_host.iter().any(|&host| host)
                && self.slot_lens().is_empty()
                && matches!(self.gpu.name(), "cuda" | "hip" | "vulkan")
                && self.gpu.cache_layout_modes() == Some((0, 0)),
            "XKV requires a single resident unquantized F16 GPU KV cache"
        );
        let profile =
            XkvProfile::with_checkpoint(self.m, || self.checkpoint_identity().to_owned())?;
        let row_bytes = profile
            .n_head_kv
            .checked_mul(profile.head_dim)
            .and_then(|n| n.checked_mul(2))
            .context("XKV row size overflow")?;
        let bufs = self.kv_bufs();
        ensure!(
            bufs.len()
                == profile
                    .n_layer
                    .checked_mul(2)
                    .context("XKV layer count overflow")?
                && bufs
                    .iter()
                    .all(|(buf, rows)| *rows > 0 && rows.checked_mul(row_bytes) == Some(buf.len())),
            "XKV GPU buffer geometry is not dense F16"
        );
        Ok(profile)
    }

    /// Compute the exact text prefix and keep its unshifted KV. The caller
    /// samples the next token from the returned logits, without a second pass.
    pub fn prefill_xkv(&mut self, tokens: &[u32], cap: usize) -> anyhow::Result<Vec<f32>> {
        let profile = self.xkv_profile()?;
        profile.layout(tokens.len(), self.ctx, self.handoff_max_bytes(cap))?;
        profile.validate_ids(tokens, 0)?;
        ensure!(
            self.saved_ids.is_empty() || self.saved_owner == 0,
            "slot belongs to another owner"
        );
        self.owner = 0;
        self.reset()?;
        let result = (|| {
            let logits = self.prefill(tokens)?;
            ensure!(
                self.pos == tokens.len() && !self.slot_shifted(0),
                "XKV prefill shifted the prefix"
            );
            self.save_state()?;
            self.saved_ids = tokens.to_vec();
            self.saved_owner = 0;
            Ok(logits)
        })();
        if result.is_err() {
            let _ = self.reset();
        }
        result
    }

    /// Copy only the administrator's unshifted saved text state. An external
    /// caller must bind the next ID to the logits from the same prefix.
    pub fn xkv_source(
        &self,
        model_id: &str,
        vocab_fingerprint: &str,
        expected_prefix: &str,
        next_token: u32,
        cap: usize,
    ) -> anyhow::Result<XkvSource<'_, impl FnMut(usize) -> anyhow::Result<Layer> + '_>> {
        self.xkv_source_with_readback(model_id, vocab_fingerprint, expected_prefix, next_token, cap, false)
    }

    /// Enable optional pinned device staging for a pipelined export.
    pub fn xkv_source_with_readback(
        &self,
        model_id: &str,
        vocab_fingerprint: &str,
        expected_prefix: &str,
        next_token: u32,
        cap: usize,
        pipeline: bool,
    ) -> anyhow::Result<XkvSource<'_, impl FnMut(usize) -> anyhow::Result<Layer> + '_>> {
        let profile = self.xkv_profile()?;
        let tokens = &self.saved_ids;
        let layout = profile.layout(tokens.len(), self.ctx, self.handoff_max_bytes(cap))?;
        ensure!(
            self.saved_owner == 0
                && self.saved_pos == tokens.len()
                && !self.slot_shifted(0)
                && self.kv_rows() >= tokens.len()
                && handoff_prefix_sha256(tokens) == expected_prefix,
            "XKV source prefix is not the exact saved admin text state"
        );
        let descriptor = profile.descriptor(model_id, vocab_fingerprint, tokens, next_token)?;
        let buffers = self.kv_bufs();
        // Pin at most 16 MiB per export, and reserve the rest for wire
        // layers and transposition. Short prefixes keep pageable copies.
        let mut readback = if pipeline && layout.bytes <= self.handoff_max_bytes(cap) / 8 {
            self.gpu.xkv_readback(layout.bytes)?
        } else { None };
        if readback.is_some() { crate::detail!("XKV export: reusable pinned CUDA staging"); }
        let produce = move |i: usize| {
            let (k, v) = (buffers[2 * i].0, buffers[2 * i + 1].0);
            if let Some(staging) = readback.as_mut() {
                let (key, value) = staging.read_pair(k, v)?;
                return Ok(Layer {
                    k: layout.transpose_borrowed(key, true)?,
                    v: layout.transpose_borrowed(value, true)?,
                });
            }
            Ok(Layer {
                k: layout.transpose(self.gpu.get::<u8>(k, 0, layout.bytes)?, true)?,
                v: layout.transpose(self.gpu.get::<u8>(v, 0, layout.bytes)?, true)?,
            })
        };
        Ok(XkvSource {
            descriptor,
            tokens,
            produce,
        })
    }

    pub fn export_xkv(
        &self,
        model_id: &str,
        vocab_fingerprint: &str,
        expected_prefix: &str,
        next_token: u32,
        cap: usize,
    ) -> anyhow::Result<Sequence> {
        self.xkv_source(
            model_id,
            vocab_fingerprint,
            expected_prefix,
            next_token,
            cap,
        )?
        .collect()
    }

    pub fn import_xkv_stream(
        &mut self,
        model_id: &str,
        vocab_fingerprint: &str,
        expected_ids: &[u32],
        input: impl std::io::Read,
        mut limits: Limits,
    ) -> anyhow::Result<XkvImported> {
        let profile = self.xkv_profile()?;
        ensure!(
            !self.slot_shifted(0),
            "XKV target is an image or windowed slot"
        );
        limits.max_state_bytes = self.handoff_max_bytes(limits.max_state_bytes);
        let (layers, ids, imported) = profile.read_staged(
            input,
            model_id,
            vocab_fingerprint,
            expected_ids,
            self.ctx,
            limits,
            |layout, layer| {
                Ok([
                    layout.transpose(layer.k, false)?.into(),
                    layout.transpose(layer.v, false)?.into(),
                ])
            },
        )?;
        self.publish_xkv(ids, layers.into_iter().flatten().collect())?;
        Ok(imported)
    }

    /// Validate compatibility, all dimensions, exact IDs and budget before
    /// transposing. Publish only after completing every layer, as parked
    /// admin state; no GPU slot is overwritten by an invalid stream.
    pub fn import_xkv(
        &mut self,
        model_id: &str,
        vocab_fingerprint: &str,
        expected_prefix: &str,
        sequence: Sequence,
        cap: usize,
    ) -> anyhow::Result<XkvImported> {
        let profile = self.xkv_profile()?;
        ensure!(
            !self.slot_shifted(0),
            "XKV target is an image or windowed slot"
        );
        let (layout, info) = profile.validate_sequence(
            model_id,
            vocab_fingerprint,
            expected_prefix,
            &sequence,
            self.ctx,
            self.handoff_max_bytes(cap),
        )?;
        let ids = sequence.tokens.context("XKV requires exact token IDs")?;
        let mut kv = Vec::with_capacity(profile.n_layer * 2);
        for layer in sequence.layers {
            kv.push(layout.transpose(layer.k, false)?.into());
            kv.push(layout.transpose(layer.v, false)?.into());
        }
        self.publish_xkv(ids, kv)?;
        Ok(info)
    }

    fn publish_xkv(&mut self, ids: Vec<u32>, kv: Vec<KvCopy>) -> anyhow::Result<()> {
        self.publish_handoff(Parked {
            ids,
            owner: 0,
            parts: vec![PartCopy {
                ple_prev: [-1; 2],
                slot: Vec::new(),
                kv,
            }],
            sys: false,
        })?;
        Ok(())
    }
}
