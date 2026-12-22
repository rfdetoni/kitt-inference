//! Physically paged CUDA KV. The driver maps separate VRAM pages into a
//! virtual tensor so existing attention kernels keep their exact numerics.
//! Replacements are prepared at a new address; a failed plan never unmaps
//! the live tensor. Page handles are reference-counted across slots.
use crate::backend::Buf;
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaContext, CudaStream, result, sys as cu};
use std::{ops::Range, ptr, sync::{Arc, atomic::{AtomicBool, Ordering::Relaxed}}};

const MAX_PAGES: usize = 4096;

fn location(device: i32) -> cu::CUmemLocation {
    cu::CUmemLocation { type_: cu::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE, id: device }
}

fn properties(device: i32) -> cu::CUmemAllocationProp {
    cu::CUmemAllocationProp {
        type_: cu::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED,
        requestedHandleTypes: cu::CUmemAllocationHandleType::CU_MEM_HANDLE_TYPE_NONE,
        location: location(device),
        win32HandleMetaData: ptr::null_mut(),
        allocFlags: cu::CUmemAllocationProp_st__bindgen_ty_1 {
            compressionType: 0, gpuDirectRDMACapable: 0, usage: 0, reserved: [0; 4],
        },
    }
}

pub(crate) fn page_bytes(ctx: &CudaContext) -> Result<usize> {
    ensure!(ctx.attribute(cu::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED)? != 0,
        "CUDA virtual memory management is unavailable");
    ctx.bind_to_thread()?;
    let dev = result::device::get(i32::try_from(ctx.ordinal())?)?;
    let mut bytes = 0;
    // The attribute is checked before resolving VMM driver symbols.
    unsafe { cu::cuMemGetAllocationGranularity(&mut bytes, &properties(dev),
        cu::CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_MINIMUM).result()?; }
    ensure!(bytes.is_power_of_two() && (4096..=2 << 20).contains(&bytes), "unsupported CUDA KV page size {bytes}");
    Ok(bytes)
}

struct Page {
    ctx: Arc<CudaContext>,
    handle: cu::CUmemGenericAllocationHandle,
}
impl Drop for Page {
    fn drop(&mut self) {
        if self.ctx.bind_to_thread().is_ok() {
            let _ = unsafe { cu::cuMemRelease(self.handle) };
        }
    }
}

struct Region {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    addr: u64,
    page: usize,
    bytes: usize,
    pages: Vec<Arc<Page>>,
    margin: usize,
    // Unretired regions may still be referenced by queued graph launches.
    retired: AtomicBool,
}
impl Drop for Region {
    fn drop(&mut self) {
        if self.ctx.bind_to_thread().is_err() { return; }
        if !self.retired.load(Relaxed) { let _ = self.ctx.synchronize(); }
        // Each mapping corresponds to a complete physical allocation.
        for i in 0..self.pages.len() {
            let _ = unsafe { cu::cuMemUnmap(self.addr + (i * self.page) as u64, self.page) };
        }
        // Release only our references after unmapping. A physical allocation
        // still mapped by another slot retains that slot's handle reference.
        self.pages.clear();
        let _ = unsafe { cu::cuMemAddressFree(self.addr, self.bytes) };
    }
}

fn page_count(bytes: usize, page: usize) -> Result<usize> {
    ensure!(bytes > 0 && page.is_power_of_two(), "invalid paged KV geometry");
    let n = bytes.div_ceil(page);
    ensure!(n <= MAX_PAGES && n.checked_mul(page).is_some(), "paged KV mapping exceeds capacity");
    Ok(n)
}

fn range_pages(range: Range<usize>, page: usize) -> Range<usize> {
    let first = range.start / page;
    first..if range.is_empty() { first } else { range.end.div_ceil(page) }
}

enum Backing {
    Keep(Arc<Page>),
    Blank,
    Copy(u64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WritePage { Keep, Zero, Cow }

fn write_page(exists: bool, shared: bool, writes: bool) -> WritePage {
    if !exists { WritePage::Zero }
    else if shared && writes { WritePage::Cow }
    else { WritePage::Keep }
}

fn build(ctx: &Arc<CudaContext>, stream: &Arc<CudaStream>, len: usize, page: usize, margin: usize,
    mut backing: impl FnMut(usize) -> Backing) -> Result<Buf>
{
    let count = page_count(len, page)?;
    let plan = (0..count).map(&mut backing).collect::<Vec<_>>();
    let need = plan.iter().filter(|p| !matches!(p, Backing::Keep(_))).count() * page;
    ctx.bind_to_thread()?;
    if need > 0 {
        // VMM allocations cannot borrow unused memory from CUDA's async pool.
        let (free, _) = ctx.mem_get_info()?;
        if margin > 0 { crate::backend::check_margin(need, free, margin)?; }
        ensure!(need <= free, "paged KV needs {need} physical bytes with {free} free");
    }
    let bytes = count * page;
    let dev = result::device::get(i32::try_from(ctx.ordinal())?)?;
    let prop = properties(dev);
    let mut addr = 0;
    // Alignment 0 lets CUDA select the correct power-of-two device alignment.
    unsafe { cu::cuMemAddressReserve(&mut addr, bytes, 0, 0, 0).result().context("reserve paged KV address")?; }
    let mut region = Region { ctx: ctx.clone(), stream: stream.clone(), addr, page, bytes,
        pages: Vec::with_capacity(count), margin, retired: AtomicBool::new(false) };
    for (i, slot) in plan.iter().enumerate() {
        let physical = if let Backing::Keep(p) = slot {
            ensure!(Arc::ptr_eq(&p.ctx, ctx), "cross-context paged KV mapping refused");
            p.clone()
        } else {
            let mut handle = 0;
            unsafe { cu::cuMemCreate(&mut handle, page, &prop, 0).result().context("allocate paged KV page")?; }
            Arc::new(Page { ctx: ctx.clone(), handle })
        };
        let va = addr + (i * page) as u64;
        unsafe { cu::cuMemMap(va, page, 0, physical.handle, 0).result().context("map paged KV page")?; }
        region.pages.push(physical); // Drop will unmap even if cuMemSetAccess fails.
    }
    let access = cu::CUmemAccessDesc { location: location(dev), flags: cu::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE };
    unsafe { cu::cuMemSetAccess(addr, bytes, &access, 1).result().context("set paged KV access")?; }
    // Queue all initialization on the tensor's normal stream. The model waits
    // before publishing a changed mapping and releasing graph references.
    for (i, slot) in plan.into_iter().enumerate() {
        let va = addr + (i * page) as u64;
        match slot {
            Backing::Keep(_) => {},
            Backing::Blank => unsafe { result::memset_d8_async(va, 0, page, stream.cu_stream())?; },
            Backing::Copy(src) => unsafe { result::memcpy_dtod_async(va, src, page, stream.cu_stream())?; },
        }
    }
    Ok(Buf::new(addr, len, region))
}

pub(crate) fn fresh(ctx: &Arc<CudaContext>, stream: &Arc<CudaStream>, bytes: usize, page: usize, margin: usize) -> Result<Buf> {
    build(ctx, stream, bytes, page, margin, |_| Backing::Blank)
}

fn region(b: &Buf) -> Result<&Region> { b.owner::<Region>().context("expected CUDA paged KV tensor") }

/// Grow without physical copies, or privately copy only shared pages that
/// overlap a write. Fresh pages are zeroed; untouched shared pages remain.
pub(crate) fn writable(b: &Buf, len: usize, write: Range<usize>) -> Result<Option<Buf>> {
    let r = region(b)?;
    ensure!(len >= b.len() && write.start <= write.end && write.end <= len, "paged KV write outside tensor");
    let writes = range_pages(write, r.page);
    let shared = |i| r.pages.get(i).is_some_and(|p| Arc::strong_count(p) > 1);
    if len == b.len() && !writes.clone().any(shared) { return Ok(None); }
    build(&r.ctx, &r.stream, len, r.page, r.margin, |i| {
        match write_page(i < r.pages.len(), shared(i), writes.contains(&i)) {
            WritePage::Cow => Backing::Copy(r.addr + (i * r.page) as u64),
            WritePage::Keep => Backing::Keep(r.pages[i].clone()),
            WritePage::Zero => Backing::Blank,
        }
    }).map(Some)
}

/// Forget a slot without writing into pages still mapped by another slot.
pub(crate) fn clear(b: &Buf, len: usize) -> Result<Buf> {
    let r = region(b)?;
    ensure!(len <= b.len(), "cannot grow while clearing paged KV");
    let replacement = build(&r.ctx, &r.stream, len, r.page, r.margin, |i| {
        r.pages.get(i).filter(|p| Arc::strong_count(p) == 1).map_or(Backing::Blank, |p| Backing::Keep(p.clone()))
    })?;
    // Retained private pages need not be cleared until after the model has
    // prepared all layers: it calls its normal memset after committing.
    Ok(replacement)
}

fn can_keep_on_owner_change(shared: bool, overwritten: bool) -> bool { !shared && !overwritten }

/// Stage another owner's restored prefix without overwriting the live slot.
/// Never retain aliases, including those beyond the new logical position.
pub(crate) fn reassign(b: &Buf, len: usize, prefix: usize) -> Result<Buf> {
    let r = region(b)?;
    ensure!(prefix <= len, "restored KV prefix exceeds tensor");
    let overwritten = prefix.div_ceil(r.page);
    build(&r.ctx, &r.stream, len, r.page, r.margin, |i| {
        if let Some(p) = r.pages.get(i).filter(|p| can_keep_on_owner_change(Arc::strong_count(p) > 1, i < overwritten)) {
            return Backing::Keep(p.clone());
        }
        Backing::Blank
    })
}

/// Only caller-verified initialized full pages may be aliased. Unused
/// destination pages are either private to the destination or new zeros.
pub(crate) fn fork(src: &Buf, dst: &Buf, len: usize, prefix: usize) -> Result<Buf> {
    let (s, d) = (region(src)?, region(dst)?);
    ensure!(Arc::ptr_eq(&s.ctx, &d.ctx) && s.page == d.page && prefix > 0 && prefix % d.page == 0
        && prefix <= src.len() && prefix <= len, "invalid CUDA paged KV prefix");
    let shared = prefix / d.page;
    build(&d.ctx, &d.stream, len, d.page, d.margin, |i| {
        if i < shared { return Backing::Keep(s.pages[i].clone()); }
        d.pages.get(i).filter(|p| Arc::strong_count(p) == 1).map_or(Backing::Blank, |p| Backing::Keep(p.clone()))
    })
}

/// Called only after the model has synchronized every stream and destroyed
/// recorded graphs, immediately before replacing a live address.
pub(crate) fn retire(b: &Buf) {
    if let Some(r) = b.owner::<Region>() { r.retired.store(true, Relaxed); }
}

pub(crate) fn resident(backings: &[&Buf]) -> (usize, usize) {
    let mut pages = std::collections::HashSet::new();
    let (mut logical, mut physical) = (0usize, 0usize);
    for b in backings {
        if let Ok(r) = region(b) {
            logical = logical.saturating_add(r.bytes);
            for p in &r.pages {
                if pages.insert(Arc::as_ptr(p)) { physical = physical.saturating_add(r.page); }
            }
        }
    }
    (logical, physical)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn software_page_plan_matches_contiguous_bytes_through_growth_and_cow() {
        let page = 8;
        let source = (0..3).map(|i| Arc::new([i as u8 + 1; 8])).collect::<Vec<_>>();
        let mut target = vec![source[0].clone(), source[1].clone(), Arc::new([0; 8])];
        let mut contiguous = target.iter().flat_map(|p| p.iter()).copied().collect::<Vec<_>>();
        let original = source.iter().flat_map(|p| p.iter()).copied().collect::<Vec<_>>();
        let write = 12..27;
        let touched = range_pages(write.clone(), page);
        for i in 0..page_count(write.end, page).unwrap() {
            let exists = i < target.len();
            let shared = target.get(i).is_some_and(|p| Arc::strong_count(p) > 1);
            match write_page(exists, shared, touched.contains(&i)) {
                WritePage::Keep => {},
                WritePage::Cow => { target[i] = Arc::new(*target[i]); },
                WritePage::Zero => { target.push(Arc::new([0; 8])); },
            }
        }
        contiguous.resize(target.len() * page, 0);
        contiguous[write.clone()].fill(9);
        for i in write {
            Arc::get_mut(&mut target[i / page]).unwrap()[i % page] = 9;
        }
        assert!(Arc::ptr_eq(&source[0], &target[0]));
        assert!(!Arc::ptr_eq(&source[1], &target[1]));
        assert_eq!(target.iter().flat_map(|p| p.iter()).copied().collect::<Vec<_>>(), contiguous);
        assert_eq!(source.iter().flat_map(|p| p.iter()).copied().collect::<Vec<_>>(), original);
    }

    #[test]
    fn address_ranges_cover_exact_write_pages_and_cap_geometry() {
        let page = 65536;
        assert_eq!(page_count(page + 1, page).unwrap(), 2);
        assert!(page_count((MAX_PAGES + 1) * page, page).is_err());
        assert!(page_count(0, page).is_err());
        assert_eq!(range_pages(page - 1..page + 1, page), 0..2);
        assert_eq!(range_pages(page..page * 2, page), 1..2);
        assert_eq!(range_pages(page + 1..page + 1, page), 1..1);
    }

    #[test]
    fn owner_reassignment_detaches_inactive_aliases_before_a_short_restore() {
        let past = [Arc::new([7; 8]), Arc::new([8; 8])];
        let mut old = past.to_vec();
        old.push(Arc::new([9; 8]));
        let mut replacement = (0..4).map(|i| {
            if let Some(p) = old.get(i).filter(|p| can_keep_on_owner_change(Arc::strong_count(p) > 1, i == 0)) {
                p.clone()
            } else { Arc::new([0; 8]) }
        }).collect::<Vec<_>>();
        Arc::get_mut(&mut replacement[0]).unwrap()[..2].copy_from_slice(&[3, 4]);
        assert_eq!(*replacement[0], [3, 4, 0, 0, 0, 0, 0, 0]);
        assert_eq!(*replacement[1], [0; 8]);
        assert!(Arc::ptr_eq(&replacement[2], &old[2]));
        assert_eq!(*replacement[3], [0; 8]);
        assert!(Arc::ptr_eq(&old[0], &past[0]) && Arc::ptr_eq(&old[1], &past[1]));
        assert_eq!(*past[0], [7; 8]);
        assert!(!can_keep_on_owner_change(false, true), "even private live restore pages remain untouched until commit");
    }
}
