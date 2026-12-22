//! Experimental CUDA VMM integration for plain dense Qwen3 F16 KV.
//! The capability gate keeps all legacy and incompatible paths unchanged.
use super::{Buf, GpuModel, Mixer, LayerKind};
use crate::{backend::Backend, cuda::paged_kv as vmm, model::Model};
use anyhow::{Result, ensure};
use std::ops::Range;

const OPT_IN: &str = "KITT_CUDA_PAGED_KV";
const MAX_MAPPINGS: usize = 131_072;

pub(super) fn load_page(m: &Model<'_>, g: &dyn Backend, ctx: usize, k: usize,
    range: &Range<usize>, slots: usize, host_cache: bool, host_weight_budget: usize) -> usize
{
    if std::env::var_os(OPT_IN).is_none_or(|v| v != "1") { return 0; }
    let c = &m.cfg;
    let off = |name| std::env::var_os(name).is_none_or(|v| v == "0");
    let plain = g.name() == "cuda" && g.cache_layout_modes() == Some((0, 0))
        && c.arch == "qwen3" && !c.is_moe() && !c.separate_attention_gate()
        && c.layers.iter().all(|&layer| layer == LayerKind::Attn)
        && c.hc_n == 0 && c.mhc_streams == 0 && c.idx_top_k == 0 && c.n_swa == 0
        && !c.swa.contains(&true) && !c.attn_sinks && c.hadamard.is_none()
        && c.mrope_sections.is_none() && c.n_embd_ple == 0
        && c.n_nextn == 0 && c.dflash.is_none() && c.eagle3.is_none() && k == 0
        && m.loras.is_empty() && m.draft_model.is_none() && m.w.aux_g.is_none()
        && range.start == 0 && range.end == c.n_layer
        && ctx > 0 && !host_cache && host_weight_budget == 0
        && off("STRATA_KV_WINDOW");
    let row = c.n_head_kv.checked_mul(c.head_dim).and_then(|n| n.checked_mul(2));
    let admissible = |page| row.is_some_and(|r| r > 0 && page % r == 0
        && r.checked_mul(ctx).is_some_and(|n| n.div_ceil(page) <= 4096)
        && (r * ctx.min(super::KV_START)).div_ceil(page)
            .saturating_mul(2).saturating_mul(c.n_layer).saturating_mul(slots) <= MAX_MAPPINGS);
    if plain && let Some(page) = g.kv_page_bytes().filter(|&p| admissible(p)) {
        return page;
    }
    crate::say!("CUDA paged KV: unsupported configuration; using contiguous KV");
    0
}

fn matching_rows(src: &[u32], target: &[u32], page_rows: usize) -> usize {
    src.iter().zip(target).take_while(|(a,b)| a == b).count() / page_rows * page_rows
}

impl GpuModel<'_> {
    fn paged_row_bytes(&self) -> usize { 2 * self.m.cfg.n_head_kv * self.m.cfg.head_dim }
    fn paged_page_rows(&self) -> usize { self.kv_page / self.paged_row_bytes() }

    pub(super) fn paged_tensors(&self, s: usize) -> Vec<&Buf> {
        self.layers.iter().filter_map(|l| match &l.mixer {
            Mixer::Attn { kc, vc, .. } => Some([&kc[s], &vc[s]]),
            _ => None,
        }).flatten().collect()
    }

    /// Bytes of virtual mappings vs unique physical allocations (rounded to
    /// device pages), not total GPU allocator memory.
    pub fn paged_kv_bytes(&self) -> Option<(usize, usize)> {
        (self.kv_page > 0).then(|| {
            let tensors = (0..self.slots()).flat_map(|s| self.paged_tensors(s)).collect::<Vec<_>>();
            vmm::resident(&tensors)
        })
    }

    fn paged_bound(&self, slot: usize, cap: usize) -> Result<()> {
        let maps = self.kv_cap.iter().enumerate().map(|(i,n)| if i == slot { cap } else { *n })
            .map(|n| n.div_ceil(self.paged_page_rows())).sum::<usize>();
        ensure!(maps.saturating_mul(2 * self.layers.len()) <= MAX_MAPPINGS, "CUDA paged KV mapping limit reached");
        Ok(())
    }

    fn paged_commit(&mut self, s: usize, cap: usize, fresh: Vec<Option<Buf>>) -> Result<()> {
        if fresh.iter().all(Option::is_none) { return Ok(()); }
        ensure!(fresh.len() == 2 * self.layers.len(), "paged KV tensor count changed");
        // The model owner is the only writer. No previously submitted
        // forward or recorded GPU graph may retain an old pointer.
        self.gpu.sync_freed()?;
        self.gpu.graph_clear()?;
        let mut staged = fresh.into_iter();
        for layer in &mut self.layers {
            let Mixer::Attn { kc, vc, .. } = &mut layer.mixer else { unreachable!("paged KV layers are attention-only") };
            for b in [&mut kc[s], &mut vc[s]] {
                if let Some(new) = staged.next().flatten() {
                    vmm::retire(b);
                    *b = new;
                }
            }
        }
        self.kv_cap[s] = cap;
        Ok(())
    }

    pub(super) fn paged_prepare(&mut self, s: usize, start: usize, end: usize) -> Result<()> {
        ensure!(start <= end && end <= self.ctx, "paged KV write exceeds context");
        let old = self.kv_cap[s];
        if end <= old && start >= self.kv_shared[s] { return Ok(()); }
        // Amortize virtual remapping without doubling physical memory. COW
        // alone does not grow the tensor.
        let cap = if end > old {
            end.max(old.saturating_add(old / 4)).next_multiple_of(self.paged_page_rows()).min(self.ctx)
        } else { old };
        self.paged_bound(s, cap)?;
        let row = self.paged_row_bytes();
        let fresh = self.paged_tensors(s).into_iter()
            .map(|b| vmm::writable(b, cap * row, start * row..end * row))
            .collect::<Result<Vec<_>>>()?;
        self.paged_commit(s, cap, fresh)
    }

    pub(super) fn paged_reset(&mut self, s: usize) -> Result<()> {
        let cap = self.kv0;
        if self.kv_cap[s] != cap || self.kv_shared[s] > 0 {
            let row = self.paged_row_bytes();
            let fresh = self.paged_tensors(s).into_iter()
                .map(|b| vmm::clear(b, cap * row).map(Some)).collect::<Result<Vec<_>>>()?;
            self.paged_commit(s, cap, fresh)?;
            self.kv_shared[s] = 0;
        }
        Ok(())
    }

    pub(super) fn paged_owner_changes(&self, owner: u64) -> bool {
        self.kv_page > 0 && self.kv_shared[self.cur] > 0 && self.saved_owner != owner
    }

    /// A shorter parked state from a different owner must not inherit any
    /// inactive aliases. Stage the restored prefix and detach shared tail
    /// pages without copying the previous owner's data into their replacements.
    pub(super) fn paged_unpark_owner(&mut self, i: usize) -> Result<()> {
        let p = &self.parked[i];
        let n = p.ids.len();
        ensure!(n <= self.ctx && self.parked_fits(p), "saved state does not fit this CUDA paged KV model");
        let s = self.cur;
        let cap = self.kv_cap[s].max(n);
        self.paged_bound(s, cap)?;
        let row = self.paged_row_bytes();
        let fresh = self.paged_tensors(s).into_iter().zip(&p.parts[0].kv).map(|(buf, data)| {
            let dst = vmm::reassign(buf, cap * row, n * row)?;
            let mut offset = 0;
            for bytes in data.chunks() {
                self.gpu.put(bytes, &dst, offset)?;
                offset += bytes.len();
            }
            Ok(Some(dst))
        }).collect::<Result<Vec<_>>>()?;

        // Snapshot the preceding owner's usable prefix before publishing
        // replacement mappings; retain the incoming cache entry on failure.
        if self.reply_on_stash() { self.unstash()?; }
        let old = self.snapshot_saved(self.park_snapshot_budget())?;
        self.paged_commit(s, cap, fresh)?;
        let p = self.parked.remove(i);
        self.kv_shared[s] = 0;
        (self.saved_pos, self.saved_ple_prev, self.saved_ids, self.saved_owner) = (n, p.parts[0].ple_prev, p.ids, p.owner);
        (self.pos, self.ple_prev) = (self.saved_pos, self.saved_ple_prev);
        self.reply_kept = false;
        self.sys = None;
        if let Some(pk) = old { self.park_snapshot(pk); }
        Ok(())
    }

    /// Use only complete, already initialized pages of the same model and
    /// authenticated cache owner. Do not call from batched prompt admission:
    /// that path can reserve a future saved prefix before its KV is filled.
    pub(super) fn paged_prefix(&mut self, ids: &[u32], available: usize) -> Result<Option<usize>> {
        if self.kv_page == 0 || self.slots() < 2 || ids.len() <= available || self.slot_shifted(self.cur)
            || ids.iter().any(|&t| t as usize >= self.m.cfg.n_vocab) { return Ok(None); }
        let s = self.cur;
        let page_rows = self.paged_page_rows();
        let candidate = (0..self.slots()).filter_map(|i| {
            if i == s || self.slot_shifted(i) { return None; }
            let q = &self.seqs[i];
            if q.saved_owner != self.owner || q.saved_pos != q.saved_ids.len() || q.pos < q.saved_pos
                || q.saved_ids.iter().any(|&t| t as usize >= self.m.cfg.n_vocab) { return None; }
            let n = matching_rows(&q.saved_ids, ids, page_rows);
            (n > available).then_some((n, i))
        }).max();
        let Some((n, src)) = candidate else { return Ok(None); };
        let cap = self.kv_cap[s].max(n);
        if self.paged_bound(s, cap).is_err() { return Ok(None); }
        let row = self.paged_row_bytes();
        let staged = self.paged_tensors(src).into_iter().zip(self.paged_tensors(s))
            .map(|(a,b)| vmm::fork(a, b, cap * row, n * row).map(Some)).collect::<Result<Vec<_>>>();
        let staged = match staged {
            Ok(v) => v,
            Err(e) => {
                // No live mapping was changed. Let established cache lookup
                // or ordinary prefill do the exact work instead.
                crate::detail!("CUDA paged KV prefix declined: {e:#}");
                return Ok(None);
            }
        };
        if self.reply_on_stash() { self.unstash()?; }
        self.park()?;
        self.paged_commit(s, cap, staged)?;
        self.kv_shared[src] = self.kv_shared[src].max(n);
        self.kv_shared[s] = n;
        self.pos = n;
        self.saved_pos = n;
        self.saved_ids = ids[..n].to_vec();
        self.saved_owner = self.owner;
        self.sys = None;
        crate::detail!("CUDA paged KV: reused {n} same-owner rows from slot {src} in slot {s}");
        Ok(Some(n))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires physical CUDA VMM and KITT_CUDA_PAGED_KV=1"]
    fn cuda_paged_kv_owner_cow_and_raw_greedy_parity() -> Result<()> {
        use crate::{gguf::Gguf, ops};
        ensure!(std::env::var_os(OPT_IN).is_some_and(|v| v == "1"), "set {OPT_IN}=1 before this isolated test");
        let gpu = crate::backend::open(Some("cuda"), 0)?;
        let page = gpu.kv_page_bytes().ok_or_else(|| anyhow::anyhow!("physical CUDA VMM is required"))?;
        let dir = std::env::temp_dir().join(format!("kitt-cuda-paged-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        struct Cleanup(std::path::PathBuf);
        impl Drop for Cleanup { fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); } }
        let _cleanup = Cleanup(dir.clone());
        let path = dir.join("tiny.gguf");
        crate::testutil::make_qwen3(&path, 0);
        let gguf = Gguf::open(&path)?;
        let m = Model::load(&gguf)?;
        let prefix = 2 * page / (2 * m.cfg.n_head_kv * m.cfg.head_dim);
        let mut g = GpuModel::load_slots(&m, gpu, prefix + 24, 128, 0, 3)?;
        ensure!(g.slots() == 3 && g.kv_page == page, "CUDA paged KV not selected for the fixture");
        let mut ids = (0..prefix).map(|i| (i % 7) as u32).collect::<Vec<_>>();
        ids.push(2);
        g.owner = 41;
        assert_eq!(g.prefill_cached(&ids, 0, prefix)?.1, 0);

        // An alternate continuation of a live same-owner prefix uses the
        // actual memory mappings rather than copying or recomputing the stem.
        g.use_slot(1);
        g.owner = 41;
        ids[prefix] = 3;
        let (warm, reused) = g.prefill_cached(&ids, 0, prefix)?;
        assert_eq!(reused, prefix);
        let (mapped, resident) = g.paged_kv_bytes().unwrap();
        assert_eq!(mapped - resident, 4 * page * g.layers.len());

        g.use_slot(2);
        g.owner = 99;
        let (cold, reused) = g.prefill_cached(&ids, 0, prefix)?;
        assert_eq!(reused, 0, "a different owner must never alias the prefix");
        let greedy = |g: &mut GpuModel<'_>, mut logits: Vec<f32>| -> Result<Vec<usize>> {
            let mut ids = vec![];
            for _ in 0..6 {
                let t = ops::argmax(&logits);
                ids.push(t);
                logits = g.step(t as u32)?;
            }
            Ok(ids)
        };
        let cold = greedy(&mut g, cold)?;
        g.use_slot(1);
        g.owner = 41;
        assert_eq!(greedy(&mut g, warm)?, cold);

        // A different owner's short parked state abandons even shared pages
        // outside its logical prefix. In-place COW alone misses that tail.
        g.use_slot(2);
        g.owner = 99;
        let other = [4, 5, 6];
        let (other_cold, _) = g.prefill_cached(&other, 0, 2)?;
        g.cache_ram = 64 << 20;
        g.park()?;
        g.use_slot(1);
        let read_source = |g: &GpuModel<'_>| -> Result<Vec<Vec<u8>>> {
            g.paged_tensors(0).iter().map(|b| g.gpu.get(b, 0, 2 * page)).collect()
        };
        let before = read_source(&g)?;
        g.owner = 99;
        let (other_warm, reused) = g.prefill_cached(&other, 0, 2)?;
        assert_eq!(reused, 2);
        assert_eq!(other_warm, other_cold);
        assert_eq!(read_source(&g)?, before);
        let (mapped, resident) = g.paged_kv_bytes().unwrap();
        assert_eq!(mapped, resident, "reassigning the owner detached both shared prefix pages");

        // Explicit rewind exercises a write inside an already-aliased page.
        // COW must retain the original source bytes even after this forward.
        // Suppress the retained host copy so this admission uses the live
        // source's pages, just as the first same-owner admission did.
        g.parked.clear();
        g.cache_ram = 0;
        g.owner = 41;
        assert_eq!(g.prefill_cached(&ids, 0, prefix)?.1, prefix);
        g.pos = 0;
        g.step(7)?;
        assert_eq!(read_source(&g)?, before);
        let (mapped, resident) = g.paged_kv_bytes().unwrap();
        assert_eq!(mapped - resident, 2 * page * g.layers.len(), "the rewind privatized only the touched pages");
        Ok(())
    }

    #[test]
    fn only_complete_exact_prefix_pages_are_shared() {
        assert_eq!(matching_rows(&[1,2,3,4,5], &[1,2,3,8,5], 2), 2);
        assert_eq!(matching_rows(&[1,2,3], &[1,2], 4), 0);
        assert_eq!(matching_rows(&[1,2,3,4], &[1,2,3,4,5], 2), 4);
    }
}
