//! GPU matrix residency for the shared CPU forward. Matrices that do not fit
//! remain on the host; attention and KV stay on CPU.

use anyhow::{Context, ensure};

/// Each device owns its weights and two reusable activation buffers.
pub(crate) struct Offload {
    parts: Vec<Part>,
    index: std::collections::HashMap<usize, usize>,
    pub(crate) bytes: usize,
}

struct Part {
    weights: std::collections::HashMap<usize, crate::backend::GpuTensor>,
    x: crate::backend::Buf,
    y: crate::backend::Buf,
    remaining: usize,
    gpu: Box<dyn crate::backend::Backend>,
}

impl Offload {
    const BATCH: usize = 4;

    pub(crate) fn load(m: &crate::model::Model<'_>, devices: Vec<Box<dyn crate::backend::Backend>>, margins: &[usize]) -> anyhow::Result<Self> {
        use crate::backend::upload_type;
        ensure!(!devices.is_empty() && devices.len() == margins.len(), "matrix offload device/margin mismatch");
        let c = &m.cfg;
        let mut matrices = vec![m.w.get("output.weight").or_else(|_| m.w.get("token_embd.weight"))?];
        for il in 0..c.n_layer {
            // Dense recurrent and full-attention blocks have different projections.
            for suffix in ["attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_qkv.weight", "attn_gate.weight",
                "attn_output.weight", "ssm_out.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"] {
                if let Ok(t) = m.w.layer(il, suffix) { matrices.push(t); }
            }
        }
        // Allocate only the maximum actual matrix widths (including recurrent QKV).
        let max_in = matrices.iter().map(|t| t.cols).max().context("no matrices")?;
        let max_out = matrices.iter().map(|t| t.rows).max().context("no matrices")?;
        let mut parts = Vec::new();
        for (gpu, &margin) in devices.into_iter().zip(margins) {
            gpu.set_vram_margin(margin);
            let (free, _) = gpu.mem_info()?;
            let scratch = (max_in + max_out) * Self::BATCH * 4;
            // Leave room for driver and kernel scratch, in addition to the requested margin.
            let remaining = free.saturating_sub(margin).saturating_sub(scratch + (128 << 20));
            let x = gpu.alloc(max_in * Self::BATCH * 4)?;
            let y = gpu.alloc(max_out * Self::BATCH * 4)?;
            parts.push(Part { weights: Default::default(), x, y, remaining, gpu });
        }
        let mut index = std::collections::HashMap::new();
        let mut bytes = 0;
        for t in matrices {
            let key = t.data.as_ptr() as usize;
            if index.contains_key(&key) { continue; }
            let ty = upload_type(t.ty);
            let size = ty.row_bytes(t.cols as u64) * t.rows;
            let Some(i) = parts.iter().position(|p| p.remaining >= size && ty.gpu(p.gpu.name())) else { continue; };
            let p = &mut parts[i];
            // Budget before each upload; a device's driver may have taken memory since the initial query.
            if p.gpu.mem_info()?.0 < size + (128 << 20) + margins[i] { p.remaining = 0; continue; }
            let w = p.gpu.upload(&t)?;
            p.remaining -= size;
            bytes += w.bytes();
            index.insert(key,i);
            p.weights.insert(key,w);
        }
        ensure!(!index.is_empty(), "no model matrix fits the selected GPU budget");
        for p in &parts { p.gpu.sync()?; }
        Ok(Self { parts, index, bytes })
    }

    pub(crate) fn names(&self) -> (&'static str, String) {
        (self.parts[0].gpu.name(), self.parts.iter().map(|p| p.gpu.device()).collect::<Vec<_>>().join(" + "))
    }

    pub(crate) fn matmul(&self, t: &crate::weights::Tensor<'_>, xs: &[&[f32]]) -> anyhow::Result<Option<Vec<Vec<f32>>>> {
        let key = t.data.as_ptr() as usize;
        let Some(&i) = self.index.get(&key) else { return Ok(None); };
        let p = &self.parts[i];
        let w = p.weights.get(&key).context("missing resident matrix")?;
        let mut result = Vec::with_capacity(xs.len());
        for group in xs.chunks(Self::BATCH) {
            let input: Vec<f32> = group.iter().flat_map(|v| v.iter().copied()).collect();
            p.gpu.put(&input, &p.x, 0)?;
            if group.len() == 1 {
                p.gpu.gemv(w,p.x.addr(),p.y.addr())?;
            } else {
                p.gpu.gemvn(w,p.x.addr(),w.cols,p.y.addr(),w.rows,group.len())?;
            }
            p.gpu.sync()?;
            let ys = p.gpu.get::<f32>(&p.y,0,w.rows * group.len())?;
            result.extend(ys.chunks_exact(w.rows).map(<[f32]>::to_vec));
        }
        Ok(Some(result))
    }
}
