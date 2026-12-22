//! Advisory host-memory sampling for optional parked KV snapshots.
//!
//! Reads OS counters outside inference. The decode path never waits for the
//! sampler; stale or missing advice preserves the configured cache ceiling.

use std::sync::{Arc, OnceLock, RwLock, atomic::{AtomicBool, AtomicU64, Ordering::Relaxed}};
use std::time::{Duration, Instant};

const SAMPLE_INTERVAL: Duration = Duration::from_secs(2);
const MAX_SAMPLE_AGE: Duration = Duration::from_secs(6);
type Sample = (Instant, Option<u64>, Option<u8>);
static HOST: OnceLock<Arc<RwLock<Sample>>> = OnceLock::new();
static COLLECT: AtomicBool = AtomicBool::new(false);
static ROUNDS: AtomicU64 = AtomicU64::new(0);
static OFFERED: AtomicU64 = AtomicU64::new(0);
static ACCEPTED: AtomicU64 = AtomicU64::new(0);
static EXPENSIVE: AtomicU64 = AtomicU64::new(0);

/// Aggregate only numeric counts across the short sampling window. No prompts,
/// model tokens, identifiers or per-round allocation. Advisory statistics may
/// straddle a window boundary and are clamped before being passed to Core ML.
pub(crate) fn observe_lookup(offered: usize, accepted: usize, expensive: bool) {
    if !COLLECT.load(Relaxed) || offered == 0 { return; }
    OFFERED.fetch_add(offered.min(16) as u64, Relaxed);
    ACCEPTED.fetch_add(accepted.min(offered).min(16) as u64, Relaxed);
    EXPENSIVE.fetch_add(u64::from(expensive), Relaxed);
    ROUNDS.fetch_add(1, Relaxed);
}

fn features(pressure: Option<u8>) -> Option<[f32; 4]> {
    let rounds = ROUNDS.swap(0, Relaxed);
    let offered = OFFERED.swap(0, Relaxed);
    let accepted = ACCEPTED.swap(0, Relaxed);
    let expensive = EXPENSIVE.swap(0, Relaxed);
    if rounds == 0 || offered == 0 { return None; }
    Some([(accepted as f32 / offered as f32).min(1.0),
          (offered as f32 / rounds as f32 / 16.0).min(1.0),
          (expensive as f32 / rounds as f32).min(1.0),
          pressure.map_or(0.0, |n| 1.0 - n as f32 / 16.0)])
}

fn tighter(a: Option<u8>, b: Option<u8>) -> Option<u8> {
    match (a, b) { (Some(a), Some(b)) => Some(a.min(b)), (a, b) => a.or(b) }
}

/// Tighten immediately, then require three consecutive less restrictive samples.
#[derive(Default)]
struct PressureLatch {
    limit: Option<u8>,
    recovery: Option<u8>,
    samples: u8,
}

impl PressureLatch {
    fn observe(&mut self, observed: Option<u8>) -> Option<u8> {
        if observed.unwrap_or(u8::MAX) <= self.limit.unwrap_or(u8::MAX) {
            self.limit = observed;
            self.samples = 0;
            self.recovery = None;
        } else {
            self.recovery = tighter(self.recovery, observed);
            self.samples += 1;
            if self.samples == 3 {
                self.limit = self.recovery.take();
                self.samples = 0;
            }
        }
        self.limit
    }
}

fn ram_pressure(total: Option<u64>, available: Option<u64>) -> Option<u8> {
    // Keep the reserve proportional on small hosts and bounded on large ones.
    let warning = (total.filter(|&n| n > 0)? / 20).clamp(64 << 20, 512 << 20);
    let remaining = available?;
    if remaining <= warning / 2 { Some(1) }
    else if remaining <= warning { Some(2) }
    else { None }
}

/// Runtime adaptation never changes the model, KV format, or sampler quality.
pub fn runtime_adaptive() -> bool {
    std::env::var_os("KITT_INFERENCE_RUNTIME_ADAPT").is_some_and(|value| value == "1")
}

/// A Linux thermal limit is only inferred from a CPU/SoC zone with a measured
/// hot/passive/critical trip threshold. Battery restriction is explicit opt-in.
#[cfg(target_os = "linux")]
fn pressure() -> Option<u8> {
    use std::fs::{read_dir, read_to_string};
    let mut cap = None;
    if let Ok(zones) = read_dir("/sys/class/thermal") {
        for zone in zones.take(64).flatten() {
            if !zone.file_name().to_string_lossy().starts_with("thermal_zone") { continue; }
            let path = zone.path();
            let ty = read_to_string(path.join("type")).unwrap_or_default().to_ascii_lowercase();
            if !["cpu", "soc", "x86_pkg", "acpitz"].iter().any(|type_| ty.contains(type_)) { continue; }
            let Some(temp) = read_to_string(path.join("temp")).ok().and_then(|v| v.trim().parse::<i64>().ok()) else { continue };
            if !(0..=180_000).contains(&temp) { continue; }
            for i in 0..16 {
                let Ok(kind) = read_to_string(path.join(format!("trip_point_{i}_type"))) else { continue };
                let Some(trip) = read_to_string(path.join(format!("trip_point_{i}_temp"))).ok().and_then(|v| v.trim().parse::<i64>().ok()) else { continue };
                if !(20_000..=180_000).contains(&trip) || temp < trip { continue; }
                cap = tighter(cap, match kind.trim() { "critical" | "hot" => Some(1), "passive" => Some(2), _ => None });
            }
        }
    }
    if std::env::var_os("KITT_HOST_BATTERY_POLICY").is_some_and(|v| v == "1")
        && let Ok(supplies) = read_dir("/sys/class/power_supply") {
        for supply in supplies.take(32).flatten() {
            let path = supply.path();
            if read_to_string(path.join("type")).is_ok_and(|v| v.trim() == "Battery")
                && read_to_string(path.join("status")).is_ok_and(|v| v.trim() == "Discharging") {
                cap = tighter(cap, Some(2));
                break;
            }
        }
    }
    cap
}

#[cfg(not(target_os = "linux"))]
fn pressure() -> Option<u8> { None }


/// Start once, at model setup. Seed with the already measured startup headroom.
/// A failed sampler spawn leaves only the initial sample, which expires.
pub fn start(initial_available: Option<u64>) {
    let state = HOST.get_or_init(|| {
        let sample = Arc::new(RwLock::new((Instant::now(), initial_available, None)));
        let worker = Arc::clone(&sample);
        let _ = std::thread::Builder::new().name("kitt-host-advisor".into()).spawn(move || {
            let mut helper = crate::accelerator_advisor::Helper::configured();
            COLLECT.store(helper.is_some(), Relaxed);
            let adaptive = runtime_adaptive();
            let total = adaptive.then(crate::memory::total_ram).flatten();
            let mut latch = PressureLatch::default();
            loop {
                std::thread::sleep(SAMPLE_INTERVAL);
                let sampled_at = Instant::now();
                let available = crate::memory::available_ram();
                let thermal = pressure();
                let host_cap = if adaptive { latch.observe(tighter(thermal, ram_pressure(total, available))) }
                    else { thermal };
                let mut cap = host_cap;
                if let Some(backend) = helper.as_mut()
                    && let Some(input) = features(host_cap) {
                    match backend.advise(input) {
                        Ok(model_cap) => cap = tighter(cap, model_cap),
                        Err(()) => { helper = None; COLLECT.store(false, Relaxed); }
                    }
                }
                if let Ok(mut state) = worker.write() { *state = (sampled_at, available, cap); }
            }
        });
        sample
    });
    // A subsequent model load may have consumed substantial RAM. Its fresh
    // setup measurement supersedes the previous model's sample when available.
    if let Ok(mut observed) = state.try_write() {
        *observed = (Instant::now(), initial_available, None);
    }
}

/// Fresh available host memory, never waits for sampling or takes a blocking lock.
fn available() -> Option<u64> {
    let state = HOST.get()?.try_read().ok()?;
    fresh_sample(*state, Instant::now())
}

fn fresh_sample(sample: Sample, now: Instant) -> Option<u64> {
    if now.saturating_duration_since(sample.0) <= MAX_SAMPLE_AGE { sample.1 } else { None }
}

/// Advisory ceiling cannot raise the existing calibrated/acceptance-based
/// limit. Missing, busy or expired advice leaves the native controller alone.
pub(crate) fn lookup_ceiling(cap: usize) -> usize {
    let Some(state) = HOST.get().and_then(|state| state.try_read().ok()) else { return cap; };
    if state.0.elapsed() > MAX_SAMPLE_AGE { return cap; }
    state.2.map_or(cap, |n| cap.min(usize::from(n)))
}

/// Bound a new optional host allocation by the configured ceiling and current
/// headroom after reserve. When unknown, keep the existing static policy.
pub fn snapshot_budget(configured: usize, reserve: usize) -> usize {
    budget(configured, reserve, available())
}

fn budget(configured: usize, reserve: usize, available: Option<u64>) -> usize {
    available.map_or(configured, |bytes| {
        let room = usize::try_from(bytes).unwrap_or(usize::MAX).saturating_sub(reserve);
        configured.min(room)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn advice_never_expands_the_configured_cache() {
        assert_eq!(budget(100, 10, Some(200)), 100);
        assert_eq!(budget(100, 10, Some(90)), 80);
        assert_eq!(budget(100, 10, Some(10)), 0);
        assert_eq!(budget(100, 10, Some(5)), 0);
        assert_eq!(budget(0, 0, Some(100)), 0);
    }

    #[test]
    fn stale_observation_is_ignored() {
        let now = Instant::now();
        let sample = (now, Some(100), None);
        assert_eq!(fresh_sample(sample, now), Some(100));
        assert_eq!(fresh_sample(sample, now + MAX_SAMPLE_AGE + Duration::from_secs(1)), None);
    }

    #[test]
    fn restrictions_only_tighten_native_limits() {
        assert_eq!(tighter(Some(2), Some(8)), Some(2));
        assert_eq!(tighter(Some(8), Some(0)), Some(0));
        assert_eq!(tighter(None, Some(4)), Some(4));
        assert_eq!(tighter(None, None), None);
    }

    #[test]
    fn runtime_adaptation_holds_pressure_until_three_recovery_samples() {
        let mut latch = PressureLatch::default();
        assert_eq!(latch.observe(None), None);
        assert_eq!(latch.observe(Some(2)), Some(2));
        assert_eq!(latch.observe(Some(1)), Some(1));
        assert_eq!(latch.observe(None), Some(1));
        assert_eq!(latch.observe(Some(2)), Some(1));
        assert_eq!(latch.observe(None), Some(2));
        assert_eq!(latch.observe(None), Some(2));
        assert_eq!(latch.observe(Some(1)), Some(1));
        for expected in [Some(1), Some(1), None] { assert_eq!(latch.observe(None), expected); }
    }

    #[test]
    fn runtime_adaptation_respects_measured_headroom_and_missing_sensors() {
        let total = Some(8 << 30);
        assert_eq!(ram_pressure(total, Some(1 << 30)), None);
        assert_eq!(ram_pressure(total, Some(300 << 20)), Some(2));
        assert_eq!(ram_pressure(total, Some(128 << 20)), Some(1));
        assert_eq!(ram_pressure(total, None), None);
        assert_eq!(ram_pressure(None, Some(0)), None);
    }

    #[test]
    fn missing_observation_is_not_an_exhausted_host() {
        assert_eq!(budget(100, 10, None), 100);
    }
}
