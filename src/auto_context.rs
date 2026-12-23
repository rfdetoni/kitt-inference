//! Choose the largest context whose conservative allocation estimate satisfies
//! all independent memory budgets. No hardware is opened by this pure search.
pub fn largest_fitting(trained: usize, mut fits: impl FnMut(usize) -> bool) -> Option<usize> {
    let mut lo = 0;
    let mut hi = trained.min(i32::MAX as usize);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if fits(mid) { lo = mid; } else { hi = mid - 1; }
    }
    (lo > 0).then_some(lo)
}

/// Host budget after margin and non-reclaimable/model working-set reserves.
/// Unknown observations do not authorize an automatic context.
pub fn host_budget(available: Option<u64>, cap: Option<u64>, margin: u64, reserve: u64) -> Option<usize> {
    let room = available?.checked_sub(margin)?.min(cap?);
    usize::try_from(room.checked_sub(reserve)?).ok()
}

/// CPU append-only K/V vectors grow geometrically; account for full
/// allocated capacity, transient old vector during reallocation and attention
/// cells/scores. No sliding-window reduction unless the storage actually rings.
pub fn cpu_kv_bytes(ctx: usize, layers: usize, row_bytes: usize) -> Option<usize> {
    ctx.checked_next_power_of_two()?.checked_mul(row_bytes)?.checked_mul(2)?.checked_mul(layers)
}

/// Include transient old vector and attention cells/scores in addition to
/// the full-depth persistent storage. row_bytes is one K or V token row.
pub fn cpu_attention_bytes(ctx: usize, layers: usize, row_bytes: usize) -> Option<usize> {
    let vector = ctx.checked_next_power_of_two()?.checked_mul(row_bytes)?;
    cpu_kv_bytes(ctx, layers, row_bytes)?.checked_add(vector / 2)?.checked_add(ctx.checked_mul(16)?)
}

/// Separate physical allocations for a device-resident KV cache, explicit
/// CUDA host layers, their optional prefill staging, and shared-memory GPUs.
pub fn gpu_footprint(fixed: usize, key: usize, value: usize, attention_layers: usize,
    host_layers: usize, staged: bool, shared_heap: bool) -> Option<(usize, usize)>
{
    let device_layers = attention_layers.checked_sub(host_layers)?;
    let row = key.checked_add(value)?;
    let stage = if host_layers > 0 && staged { row } else { 0 };
    let device = fixed.checked_add(row.checked_mul(device_layers)?)?.checked_add(stage)?;
    let pinned = if host_layers == 0 { 0 } else {
        let round = |n: usize| n.checked_add((2 << 20)-1).map(|v| v & !((2<<20)-1));
        round(key)?.checked_add(round(value)?)?.checked_mul(host_layers)?
    };
    let host = pinned.checked_add(if shared_heap { device } else { 0 })?;
    Some((device, host))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn largest_context_never_exceeds_train_or_budget() {
        assert_eq!(largest_fitting(524288, |n| n <= 12345), Some(12345));
        assert_eq!(largest_fitting(4096, |_| true), Some(4096));
        assert_eq!(largest_fitting(4096, |_| false), None);
        assert_eq!(largest_fitting(0, |_| true), None);
    }
    #[test]
    fn allocation_rounding_and_transient_memory() {
        let bytes = cpu_attention_bytes(512, 24, 512*4).unwrap();
        assert!(bytes > 512 * 24 * 512 * 8);
        assert!(cpu_attention_bytes(513, 24, 512*4).unwrap() > 2 * bytes - 8192);
        assert_eq!(largest_fitting(65536, |n| cpu_attention_bytes(n,24,512*4).is_some_and(|b| b <= bytes)), Some(512));
        assert!(cpu_attention_bytes(usize::MAX,24,512*4).is_none());
    }
    #[test]
    fn ouro_full_logical_depth_and_explicit_f16() {
        let layers = 96;
        let width = 2048; // 16 KV heads times 128 dimensions
        assert_eq!(cpu_kv_bytes(4096, layers, width*4), Some(6144 << 20));
        assert_eq!(cpu_kv_bytes(4096, layers, width*2), Some(3072 << 20));
        assert_eq!(cpu_kv_bytes(513, layers, width*2), Some(768 << 20));
        let budget = cpu_attention_bytes(4096, layers, width*2).unwrap();
        assert_eq!(largest_fitting(65536, |n| cpu_attention_bytes(n, layers, width*2).is_some_and(|v| v <= budget)), Some(4096));
        assert_eq!(largest_fitting(65536, |n| cpu_attention_bytes(n, layers, width*4).is_some_and(|v| v <= budget)), Some(2048));
    }
    #[test]
    fn gpu_and_host_memory_are_not_pooled() {
        let mib = 1 << 20;
        // 24 attention layers, eight pinned on host. Each K/V
        // tensor's 3 MiB rounds to 4 MiB on CUDA.
        let (gpu, host) = gpu_footprint(100*mib, 3*mib, 3*mib, 24, 8, true, false).unwrap();
        assert_eq!((gpu, host), (202*mib, 64*mib));
        assert_eq!(gpu_footprint(100*mib,3*mib,3*mib,24,8,true,true),Some((gpu, gpu+host)));
        assert_eq!(gpu_footprint(100*mib,3*mib,3*mib,24,0,true,false),Some((244*mib,0)));
        assert!(gpu_footprint(0,usize::MAX,1,24,0,false,false).is_none());
        assert!(gpu_footprint(0,1,1,24,25,false,false).is_none());
    }
    #[test]
    fn physical_and_configured_headroom_are_independent() {
        assert_eq!(host_budget(Some(1000), Some(800), 100, 200), Some(600));
        assert_eq!(host_budget(Some(1000), Some(2000), 100, 200), Some(700));
        assert_eq!(host_budget(None, Some(2000),100,200), None);
        assert_eq!(host_budget(Some(99), Some(2000),100,200), None);
    }
}
