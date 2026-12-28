//! Host RAM cap: `total physical RAM - margin`, or an explicit ceiling.
//!
//! The cap bounds memory the process owns outright (baked tensors, LoRA factors, parked conversation states). The
//! mmapped GGUF is page cache the OS can evict, so a model larger than RAM still loads and streams.

/// Total physical RAM in bytes, or `None` if undetectable. On Linux the memory limit of the process's cgroup when it
/// is lower: a container sees the host's MemTotal (issue #132), and its page cache counts toward the limit.
pub fn total_ram() -> Option<u64> {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        let m = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
        let kb = m.lines().find_map(|l| l.strip_prefix("MemTotal:")?.trim().strip_suffix("kB")?.trim().parse::<u64>().ok());
        if let Some(k) = kb {
            return Some(cgroup_limit().map_or(k << 10, |c| c.min(k << 10)));
        }
    }
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemStatus {
            len: u32,
            load: u32,
            total: u64,
            avail: u64,
            rest: [u64; 5],
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GlobalMemoryStatusEx(m: *mut MemStatus) -> i32;
        }
        let mut m = MemStatus { len: size_of::<MemStatus>() as u32, load: 0, total: 0, avail: 0, rest: [0; 5] };
        if unsafe { GlobalMemoryStatusEx(&mut m) } != 0 && m.total > 0 {
            return Some(m.total);
        }
    }
    None
}

/// RAM that programs can still take (Linux MemAvailable bounded by cgroup headroom, or
/// Windows ullAvailPhys), or `None`. Cgroup headroom conservatively excludes reclaimable file cache.
pub fn available_ram() -> Option<u64> {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        let m = std::fs::read_to_string("/proc/meminfo").ok()?;
        let host = m.lines().find_map(|l| l.strip_prefix("MemAvailable:")?.trim().strip_suffix("kB")?.trim().parse::<u64>().ok()).and_then(|k| k.checked_mul(1024));
        return minimum(host, cgroup_memory(true));
    }
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemStatus {
            len: u32,
            load: u32,
            total: u64,
            avail: u64,
            rest: [u64; 5],
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GlobalMemoryStatusEx(m: *mut MemStatus) -> i32;
        }
        let mut m = MemStatus { len: size_of::<MemStatus>() as u32, load: 0, total: 0, avail: 0, rest: [0; 5] };
        if unsafe { GlobalMemoryStatusEx(&mut m) } != 0 && m.avail > 0 {
            return Some(m.avail);
        }
    }
    #[allow(unreachable_code)]
    None
}

/// Keep the tighter of two measured bounds, without interpreting a missing observation as zero.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn minimum(a: Option<u64>, b: Option<u64>) -> Option<u64> {
    match (a, b) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    }
}

/// Bounds of this process's cgroup and all its v2 ancestors, or the v1 memory controller.
/// A headroom bound requires a finite limit and a measured current allocation at the same level.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn cgroup_memory(headroom: bool) -> Option<u64> {
    let own = std::fs::read_to_string("/proc/self/cgroup").ok()
        .and_then(|c| c.lines().find_map(|l| l.strip_prefix("0::").map(str::to_owned)));
    let read = |p: std::path::PathBuf| std::fs::read_to_string(p).ok()?.trim().parse::<u64>().ok();
    let limit_at = |dir: &std::path::Path, limit: &str, usage: &str| {
        let limit = read(dir.join(limit))?;
        if headroom { Some(limit.saturating_sub(read(dir.join(usage))?)) } else { Some(limit) }
    };
    let root = std::path::Path::new("/sys/fs/cgroup");
    if let Some(own) = own {
        let rel = std::path::Path::new(own.trim_start_matches('/'));
        if rel.components().any(|c| !matches!(c, std::path::Component::Normal(_))) { return None; }
        let mut dir = root.join(rel);
        let mut bound = None;
        loop {
            bound = minimum(bound, limit_at(&dir, "memory.max", "memory.current"));
            if dir == root || !dir.pop() { break; }
        }
        bound
    } else {
        limit_at(&root.join("memory"), "memory.limit_in_bytes", "memory.usage_in_bytes")
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn cgroup_limit() -> Option<u64> { cgroup_memory(false) }

/// Usable cap in bytes: `max_ram` if nonzero, else `total - margin`. `None` means unlimited (RAM undetectable).
pub fn ram_cap(margin: u64, max_ram: u64) -> Option<u64> {
    if max_ram > 0 {
        return Some(max_ram);
    }
    Some(total_ram()?.saturating_sub(margin))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_max_ram_wins() {
        assert_eq!(ram_cap(512 << 20, 8 << 30), Some(8 << 30));
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn cgroup_limit_caps_total() {
        if let (Some(t), Some(c)) = (total_ram(), cgroup_limit()) { assert!(t <= c); }
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    #[test]
    fn tighter_bound_preserves_exhausted_or_unknown() {
        assert_eq!(minimum(Some(100), Some(0)), Some(0));
        assert_eq!(minimum(Some(100), Some(50)), Some(50));
        assert_eq!(minimum(Some(100), None), Some(100));
        assert_eq!(minimum(None, None), None);
    }

    #[test]
    fn margin_is_subtracted() {
        if let Some(t) = total_ram() {
            assert_eq!(ram_cap(1 << 30, 0), Some(t.saturating_sub(1 << 30)));
        }
    }
}
