//! GPU matrix residency for the shared CPU forward. Matrices that do not fit
//! remain on the host; attention and KV stay on CPU. CUDA can stage host weights for batched prefill.

use anyhow::{Context, ensure};
use crate::weights::Tensor;

// Expert zero starts at the parent tensor's first byte. The pointer alone
// cannot distinguish an expert view from that whole tensor or another shape.
type MatrixKey = (usize, usize, usize, u32, u32);
fn matrix_key(t: &Tensor<'_>) -> MatrixKey {
    (t.data.as_ptr() as usize, t.rows, t.cols, t.ty as u32, t.scale.to_bits())
}

const DRIVER_RESERVE: usize = 128 << 20;

fn upload_size(t: &Tensor<'_>) -> anyhow::Result<usize> {
    let ty = crate::backend::upload_type(t.ty);
    ensure!(t.cols > 0 && t.rows > 0 && t.cols.is_multiple_of(t.ty.block_elems()), "invalid matrix geometry");
    let source = t.cols.checked_div(t.ty.block_elems()).and_then(|n| n.checked_mul(t.ty.block_bytes()))
        .and_then(|n| n.checked_mul(t.rows)).context("matrix bytes overflow")?;
    ensure!(source == t.data.len() && t.scale.is_finite(), "invalid matrix data/scale");
    t.cols.checked_div(ty.block_elems()).and_then(|n| n.checked_mul(ty.block_bytes()))
        .and_then(|n| n.checked_mul(t.rows)).context("GPU matrix bytes overflow")
}

fn has_budget(free: usize, margin: usize, size: usize) -> bool {
    size <= free.saturating_sub(margin).saturating_sub(DRIVER_RESERVE)
}

fn cuda_eligible(t: &Tensor<'_>) -> bool {
    let ty = crate::backend::upload_type(t.ty);
    ty.gpu("cuda") && t.cols.is_multiple_of(ty.block_elems().max(32))
        && t.rows <= i32::MAX as usize && t.cols <= i32::MAX as usize
}

/// Each device owns its weights and two reusable activation buffers.
pub(crate) struct Offload {
    parts: Vec<Part>,
    index: std::collections::HashMap<MatrixKey, usize>,
    pub(crate) bytes: usize,
}

struct Part {
    weights: std::collections::HashMap<MatrixKey, crate::backend::GpuTensor>,
    x: crate::backend::Buf,
    y: crate::backend::Buf,
    remaining: usize,
    staging: Option<crate::backend::Buf>,
    gpu: Box<dyn crate::backend::Backend>,
}

impl Offload {
    const BATCH: usize = 4;
    const CUDA_BATCH: usize = 128;
    const STAGE_MIN_ROWS: usize = 16;

    pub(crate) fn load(m: &crate::model::Model<'_>, devices: Vec<Box<dyn crate::backend::Backend>>, margins: &[usize]) -> anyhow::Result<Self> {
        let c = &m.cfg;
        let mut matrices = vec![m.w.get("output.weight").or_else(|_| m.w.get("token_embd.weight"))?];
        for il in 0..c.n_layer {
            // Dense recurrent and full-attention blocks have different projections.
            for suffix in ["attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_qkv.weight", "attn_gate.weight",
                "attn_output.weight", "ssm_out.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"] {
                if let Ok(t) = m.w.layer(il, suffix) { matrices.push(t); }
            }
        }
        Self::load_views(matrices, devices, margins, c.is_muse(), false)
    }

    /// Experimental CUDA single-device hybrid: actual validated projection /
    /// expert views in priority order. State and attention remain on host.
    /// A tensor not resident due to budget or unavailable kernel is explicitly
    /// evaluated by the caller on CPU; a device error is never a CPU fallback.
    pub(crate) fn load_matrices(
        matrices: Vec<Tensor<'_>>, devices: Vec<Box<dyn crate::backend::Backend>>, margins: &[usize],
    ) -> anyhow::Result<Self> {
        ensure!(devices.len() == 1 && devices[0].name() == "cuda", "matrix offload requires a single CUDA device");
        Self::load_views(matrices, devices, margins, false, true)
    }

    fn load_views(
        mut matrices: Vec<Tensor<'_>>, devices: Vec<Box<dyn crate::backend::Backend>>, margins: &[usize],
        allow_staging: bool, cuda_single_token: bool,
    ) -> anyhow::Result<Self> {
        use crate::backend::upload_type;
        ensure!(!devices.is_empty() && devices.len() == margins.len(), "matrix offload device/margin mismatch");
        // Validate before allocating or invoking any driver call. CUDA GEMV
        // requires widths divisible by max(32, block width), e.g. Nemotron's
        // 2688, 1856 and 3712 columns work with the 32-wide quants.
        if cuda_single_token {
            for t in &matrices { upload_size(t)?; }
            matrices.retain(cuda_eligible);
        }
        // Allocate only the maximum actual matrix widths (including recurrent QKV).
        let max_in = matrices.iter().map(|t| t.cols).max().context("no matrices")?;
        let max_out = matrices.iter().map(|t| t.rows).max().context("no matrices")?;
        let mut parts = Vec::new();
        let single_cuda = allow_staging && devices.len() == 1 && devices[0].name() == "cuda";
        let stage_bytes = if single_cuda {
            matrices[1..].iter().filter(|t| Self::stage_type(t.ty)).map(|t| t.data.len()).max().unwrap_or(0)
        } else { 0 };
        let batch_out = matrices.get(1..).unwrap_or(&[]).iter().map(|t| t.rows).max().unwrap_or(0);
        for (gpu, &margin) in devices.into_iter().zip(margins) {
            gpu.set_vram_margin(margin);
            let (free, _) = gpu.mem_info()?;
            let batch = if cuda_single_token { 1 } else { Self::BATCH };
            let scratch = max_in.checked_add(max_out).and_then(|n| n.checked_mul(batch * 4))
                .context("matrix activation scratch overflow")?;
            let budget = free.saturating_sub(margin).saturating_sub(DRIVER_RESERVE);
            ensure!(budget >= scratch, "insufficient VRAM for matrix activation scratch and margin");
            let batch_scratch = (max_in * Self::CUDA_BATCH + max_out.max(batch_out * Self::CUDA_BATCH)) * 4;
            // Keep at least the vocabulary head's worth of VRAM available for resident matrices.
            let staging = if stage_bytes > 0 && budget >= stage_bytes + batch_scratch + matrices[0].data.len() {
                gpu.alloc(stage_bytes).ok()
            } else { None };
            let (in_rows, out_els) = if staging.is_some() {
                (Self::CUDA_BATCH, max_out.max(batch_out * Self::CUDA_BATCH))
            } else {
                (batch, max_out * batch)
            };
            let x = gpu.alloc(max_in * in_rows * 4)?;
            let y = gpu.alloc(out_els * 4)?;
            let reserved = staging.as_ref().map_or(scratch, |buf| batch_scratch + buf.len());
            let remaining = budget.saturating_sub(reserved);
            parts.push(Part { weights: Default::default(), x, y, remaining, staging, gpu });
        }
        let mut index = std::collections::HashMap::new();
        let mut bytes = 0usize;
        for t in matrices {
            let key = matrix_key(&t);
            if index.contains_key(&key) { continue; }
            let ty = upload_type(t.ty);
            let size = upload_size(&t)?;
            let Some(i) = parts.iter().position(|p| p.remaining >= size && ty.gpu(p.gpu.name())) else { continue; };
            let p = &mut parts[i];
            // Budget before each upload; a device's driver may have taken memory since the initial query.
            if !has_budget(p.gpu.mem_info()?.0, margins[i], size) { p.remaining = 0; continue; }
            let w = p.gpu.upload(&t)?;
            p.remaining -= size;
            ensure!(w.bytes() == size, "matrix upload size mismatch");
            bytes = bytes.checked_add(size).context("resident matrix bytes overflow")?;
            index.insert(key,i);
            p.weights.insert(key,w);
        }
        ensure!(!index.is_empty(), "no model matrix fits the selected GPU budget");
        for (p, &margin) in parts.iter().zip(margins) {
            p.gpu.sync()?;
            if cuda_single_token {
                ensure!(p.gpu.mem_info()?.0 >= margin.saturating_add(DRIVER_RESERVE),
                    "GPU free memory fell below reserved offload margin");
            }
        }
        if let Some(staging) = &parts[0].staging {
            crate::say!("CUDA matrix prefill: {}-token batches, {} MiB weight staging", Self::CUDA_BATCH, staging.len() >> 20);
        }
        Ok(Self { parts, index, bytes })
    }

    /// The single-device hybrid model can dispatch attention on the same device
    /// as resident weights. Call only after single-CUDA-device validation.
    pub(crate) fn backend(&self) -> &dyn crate::backend::Backend {
        &*self.parts[0].gpu
    }

    pub(crate) fn names(&self) -> (&'static str, String) {
        (self.parts[0].gpu.name(), self.parts.iter().map(|p| p.gpu.device()).collect::<Vec<_>>().join(" + "))
    }

    pub(crate) fn prefill_chunk(&self) -> Option<usize> {
        self.parts[0].staging.as_ref().map(|_| Self::CUDA_BATCH)
    }

    fn stage_type(ty: crate::quant::GgmlType) -> bool {
        use crate::quant::GgmlType::*;
        matches!(ty, Q4K | Q5K | Q6K)
    }

    /// One-token matrix-vector product with strict device error propagation.
    pub(crate) fn matvec(&self, t: &Tensor<'_>, x: &[f32]) -> anyhow::Result<Option<Vec<f32>>> {
        ensure!(x.len() == t.cols, "matrix input width mismatch");
        let key = matrix_key(t);
        let Some(&i) = self.index.get(&key) else { return Ok(None); };
        let p = &self.parts[i];
        let w = p.weights.get(&key).context("missing resident matrix")?;
        ensure!(x.len() <= p.x.len() / 4 && w.rows <= p.y.len() / 4, "matrix activation exceeds reserved scratch");
        p.gpu.put(x, &p.x, 0)?;
        p.gpu.gemv(w, p.x.addr(), p.y.addr())?;
        p.gpu.sync()?;
        Ok(Some(p.gpu.get::<f32>(&p.y, 0, w.rows)?))
    }

    pub(crate) fn matmul(&self, t: &crate::weights::Tensor<'_>, xs: &[&[f32]]) -> anyhow::Result<Option<Vec<Vec<f32>>>> {
        let key = matrix_key(t);
        let staged;
        let (p, w) = if let Some(&i) = self.index.get(&key) {
            let p = &self.parts[i];
            (p, p.weights.get(&key).context("missing resident matrix")?)
        } else {
            let p = &self.parts[0];
            let Some(buf) = p.staging.as_ref().filter(|buf|
                xs.len() >= Self::STAGE_MIN_ROWS && Self::stage_type(t.ty) && t.data.len() <= buf.len())
            else { return Ok(None); };
            p.gpu.htod(t.data, buf, 0)?;
            staged = crate::backend::GpuTensor::new(t.ty, t.rows, t.cols, buf.clone()).with_scale(t.scale);
            (p, &staged)
        };
        let batch = if p.staging.is_some() {
            Self::CUDA_BATCH.min(p.y.len() / (4 * w.rows))
        } else { Self::BATCH };
        let mut result = Vec::with_capacity(xs.len());
        for group in xs.chunks(batch) {
            let input: Vec<f32> = group.iter().flat_map(|v| v.iter().copied()).collect();
            p.gpu.put(&input, &p.x, 0)?;
            if group.len() == 1 {
                p.gpu.gemv(w, p.x.addr(), p.y.addr())?;
            } else if p.staging.is_some() && group.len() >= Self::STAGE_MIN_ROWS && w.cols.is_multiple_of(64) {
                p.gpu.gemm_dense(w, group.len(), p.x.addr(), w.cols, p.y.addr(), w.rows, 0)?;
            } else {
                p.gpu.gemvn(w, p.x.addr(), w.cols, p.y.addr(), w.rows, group.len())?;
            }
            if p.staging.is_none() { p.gpu.sync()?; }
            let ys = p.gpu.get::<f32>(&p.y,0,w.rows * group.len())?;
            result.extend(ys.chunks_exact(w.rows).map(<[f32]>::to_vec));
        }
        Ok(Some(result))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::GgmlType;

    #[test]
    fn expert_view_keys_cannot_reuse_different_resident_shapes() {
        let data = [0u8; 4 * 32 * 4];
        let parent = Tensor { ty: GgmlType::F32, cols: 32, rows: 4, data: &data, scale: 1.0 };
        let first = parent.expert(0, 2);
        assert_eq!(first.data.as_ptr(), parent.data.as_ptr());
        assert_ne!(matrix_key(&first), matrix_key(&parent));
        assert_ne!(matrix_key(&first), matrix_key(&parent.expert(1, 2)));
        assert_ne!(matrix_key(&first), matrix_key(&Tensor { scale: 2.0, ..first }));
    }

    #[test]
    fn nemotron_relative_widths_and_expansion_are_budgeted_exactly() {
        for cols in [2688, 1856, 3712] {
            for ty in [GgmlType::Q4_0, GgmlType::Q5_0, GgmlType::Q8_0, GgmlType::IQ4NL, GgmlType::F16] {
                let rows = 2;
                let data = vec![0u8; ty.row_bytes(cols as u64) * rows];
                let t = Tensor { ty, cols, rows, data: &data, scale: 1.0 };
                assert!(cuda_eligible(&t), "{ty:?} at {cols}");
                let expected = if ty == GgmlType::F16 { cols * rows * 4 } else { data.len() };
                assert_eq!(upload_size(&t).unwrap(), expected);
                assert!(upload_size(&Tensor { data: &data[..data.len() - 1], ..t }).is_err());
            }
        }
        let t = Tensor { ty: GgmlType::F32, cols: 33, rows: 1, data: &[0u8;132], scale: 1.0 };
        assert!(!cuda_eligible(&t));
    }

    #[test]
    fn six_gib_device_margin_and_driver_reserve_never_overcommit() {
        let free = 6usize << 30;
        let margin = 512 << 20;
        let capacity = free - margin - DRIVER_RESERVE;
        assert!(has_budget(free, margin, capacity));
        assert!(!has_budget(free, margin, capacity + 1));
        assert!(!has_budget(margin - 1, margin, 1));
    }

    #[test]
    #[ignore = "requires physical CUDA driver and hardware; no simulated pass"]
    fn cuda_expert_shape_and_missing_residency_matvec() -> anyhow::Result<()> {
        let data = (0..(2 * 32)).flat_map(|i| ((i % 7) as f32 * 0.125).to_le_bytes()).collect::<Vec<_>>();
        let t = Tensor { ty: GgmlType::F32, cols: 32, rows: 2, data: &data, scale: 1.0 };
        let first = t.expert(0, 2);
        let second = t.expert(1, 2);
        let gpu = crate::backend::open(Some("cuda"), 0)?;
        let o = Offload::load_matrices(vec![first], vec![gpu], &[512 << 20])?;
        let x = vec![0.5;32];
        let mut expected = vec![0.0];
        first.matvec(&x, &mut expected);
        let actual = o.matvec(&first, &x)?.context("expected resident expert")?;
        assert!((actual[0] - expected[0]).abs() < 1e-5);
        assert!(o.matvec(&t, &x)?.is_none());
        assert!(o.matvec(&second, &x)?.is_none());
        assert!(o.matvec(&first, &x[..31]).is_err());
        Ok(())
    }
}
